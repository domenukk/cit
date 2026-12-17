//! Live host handles ([`LuaUserData`], [`LuaTableRef`], [`LuaFunctionRef`]) plus `FnMut`
//! callbacks and warning inspection methods on [`super::Lua`].

use core::any::Any;
use core::fmt::{self, Display};
use std::sync::Arc;

use parking_lot::{MappedMutexGuard, MutexGuard};

use super::gc::freeze_live_strings;
use super::runtime_state::{check_ctx_error, extract_call_returns_as};
use super::Lua;
use crate::jit::mutator_jit::general::fast_types::{exact_f64_to_i64, TBL_FLAG_READONLY};
use crate::jit::mutator_jit::general::metatables::{
    maybe_register_finalizable_table, raw_table_get_by_bytes,
};
use crate::jit::mutator_jit::general::runtime::{
    jit_gen_table_get, jit_gen_table_set, jit_gen_unary,
};
use crate::jit::mutator_jit::general::vm_meta::WeakUserDataCell;
use crate::jit::mutator_jit::general::{
    decode_tag, make_tagged, JitTableKey, DYN_NIL, KIND_CLOSURE, KIND_TABLE, KIND_USERDATA,
};
use crate::jit::mutator_jit::JitMutatorError;
use crate::lua::convert::{FromLua, FromLuaMulti, IntoLua, IntoLuaMulti};
use crate::lua::host::marshal_ret_into_arena;
use crate::lua::table::{LuaError, LuaTable};
use crate::lua::{LuaHostCall, LuaValue};

/// Handle to a GC-managed Rust userdata value inside a [`Lua`] VM (`type(ud) == "userdata"`).
///
/// Holding a [`LuaUserData`] never pins the underlying Lua value against garbage collection;
/// if Lua drops all references and GC collects the userdata, [`Self::is_alive`] becomes `false`
/// and [`Self::borrow`] / [`Self::with`] cleanly return an error.
#[derive(Clone)]
pub struct LuaUserData {
    pub(crate) id: u32,
    pub(crate) generation: u32,
    pub(crate) cell: WeakUserDataCell,
}

/// Alias for [`LuaUserData`].
pub type LuaUserDataRef = LuaUserData;

impl PartialEq for LuaUserData {
    #[inline]
    fn eq(&self, other: &Self) -> bool {
        self.id == other.id
            && self.generation == other.generation
            && std::sync::Weak::ptr_eq(&self.cell, &other.cell)
    }
}

impl Eq for LuaUserData {}

impl fmt::Debug for LuaUserData {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("LuaUserData")
            .field("id", &self.id)
            .field("generation", &self.generation)
            .field("alive", &self.is_alive())
            .finish()
    }
}

impl LuaUserData {
    /// Arena slot index of this userdata.
    #[inline]
    #[must_use]
    pub const fn id(&self) -> u32 {
        self.id
    }

    /// Allocation generation preventing ABA reuse after garbage collection.
    #[inline]
    #[must_use]
    pub const fn generation(&self) -> u32 {
        self.generation
    }

    /// Return `true` if this userdata is still alive in its [`Lua`] VM.
    #[inline]
    #[must_use]
    pub fn is_alive(&self) -> bool {
        self.cell.strong_count() > 0
    }

    /// Return `true` if this userdata is alive and holds a Rust value of concrete type `T`.
    #[must_use]
    pub fn is<T: Any + Send + 'static>(&self) -> bool {
        let Some(arc) = self.cell.upgrade() else {
            return false;
        };
        let guard = arc.lock();
        guard.is::<T>()
    }

    /// Immutably inspect the underlying Rust payload `T` without needing `&Lua` (usable inside
    /// host callbacks).
    pub fn with<T: Any + Send + 'static, R>(&self, f: impl FnOnce(&T) -> R) -> Result<R, LuaError> {
        let arc = self.cell.upgrade().ok_or_else(|| {
            JitMutatorError::RuntimeError(String::from("userdata has been garbage collected"))
        })?;
        let guard = arc.lock();
        let typed = guard.downcast_ref::<T>().ok_or_else(|| {
            JitMutatorError::RuntimeError(format!(
                "userdata type mismatch: expected {}",
                core::any::type_name::<T>()
            ))
        })?;
        Ok(f(typed))
    }

    /// Mutably access the underlying Rust payload `T` without needing `&Lua` (usable inside
    /// host callbacks).
    pub fn with_mut<T: Any + Send + 'static, R>(
        &self,
        f: impl FnOnce(&mut T) -> R,
    ) -> Result<R, LuaError> {
        let arc = self.cell.upgrade().ok_or_else(|| {
            JitMutatorError::RuntimeError(String::from("userdata has been garbage collected"))
        })?;
        let mut guard = arc.lock();
        let typed = guard.downcast_mut::<T>().ok_or_else(|| {
            JitMutatorError::RuntimeError(format!(
                "userdata type mismatch: expected {}",
                core::any::type_name::<T>()
            ))
        })?;
        Ok(f(typed))
    }

    /// Return `true` iff `self` refers to the exact live slot inside `arena` (rejecting
    /// garbage-collected, recycled, and foreign-VM handles).
    #[inline]
    pub(crate) fn matches_arena(
        &self,
        arena: &crate::jit::mutator_jit::general::GeneralHostArena,
    ) -> bool {
        arena.userdata.get(self.id as usize).is_some_and(|u| {
            u.alive
                && u.generation == self.generation
                && u.data
                    .as_ref()
                    .is_some_and(|arc| core::ptr::eq(Arc::as_ptr(arc), self.cell.as_ptr()))
        })
    }

    /// Immutably borrow the underlying Rust value `T` directly from `lua`'s arena slot.
    pub fn borrow<'a, T: Any + Send + 'static>(
        &self,
        lua: &'a Lua,
    ) -> Result<MappedMutexGuard<'a, T>, LuaError> {
        if !self.matches_arena(&lua.arena) {
            return Err(JitMutatorError::RuntimeError(String::from(
                "userdata has been garbage collected",
            )));
        }
        let slot = lua.arena.userdata.get(self.id as usize).ok_or_else(|| {
            JitMutatorError::RuntimeError(String::from("userdata has been garbage collected"))
        })?;
        let cell = slot.data.as_ref().ok_or_else(|| {
            JitMutatorError::RuntimeError(String::from("userdata has been garbage collected"))
        })?;
        let guard = cell.lock();
        MutexGuard::try_map(guard, |boxed| boxed.downcast_mut::<T>()).map_err(|_| {
            JitMutatorError::RuntimeError(format!(
                "userdata type mismatch: expected {}",
                core::any::type_name::<T>()
            ))
        })
    }

    /// Mutably borrow the underlying Rust value `T` directly from `lua`'s arena slot.
    pub fn borrow_mut<'a, T: Any + Send + 'static>(
        &self,
        lua: &'a Lua,
    ) -> Result<MappedMutexGuard<'a, T>, LuaError> {
        self.borrow::<T>(lua)
    }
}

/// Live, GC-rooted handle to an in-VM Lua table that survives [`Lua::gc`] compaction.
///
/// Mutating through [`LuaTableRef::set`] updates the live table observed by Lua scripts, and
/// reading through [`LuaTableRef::get`] observes mutations made by Lua scripts (honoring
/// `__index`, `__newindex`, and `__len` metamethods).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct LuaTableRef {
    pub(crate) handle_id: u32,
}

impl LuaTableRef {
    /// Read `t[key]` (honoring `__index` metamethods) and convert the result to `T`.
    pub fn get<T: FromLua>(&self, lua: &mut Lua, key: impl IntoLua) -> Result<T, LuaError> {
        let tbl_val = lua.resolve_host_table_handle(self.handle_id)?;
        let key_lv = key.into_lua()?;
        let fuel = lua.config.default_fuel;
        let (out, next_seed) = {
            let mut call_guard = lua.runtime_state.begin_call(
                &mut lua.arena,
                Some(&lua.host),
                lua.seed,
                lua.slow_call_mask,
                fuel,
            );
            let k_dyn = {
                let (ctx, arena) = call_guard.ctx_and_arena_mut();
                let k = marshal_ret_into_arena(&key_lv, arena, 0)
                    .map_err(|m| JitMutatorError::RuntimeError(m.to_string()))?;
                ctx.sync_arena_descriptors(arena);
                k
            };
            let raw = jit_gen_table_get(call_guard.ctx_ptr(), tbl_val, k_dyn);
            let res = {
                let (ctx, arena) = call_guard.ctx_and_arena_mut();
                check_ctx_error(ctx, arena, fuel)
                    .and_then(|()| LuaValue::try_from_arena_val(arena, raw, 0))
                    .and_then(T::from_lua)
            };
            (res, call_guard.ctx().seed)
        };
        lua.seed = next_seed;
        lua.sync_after_dynamic_loads();
        freeze_live_strings(&mut lua.arena);
        out
    }

    /// Write `t[key] = val` (honoring `__newindex` metamethods).
    pub fn set(&self, lua: &mut Lua, key: impl IntoLua, val: impl IntoLua) -> Result<(), LuaError> {
        let tbl_val = lua.resolve_host_table_handle(self.handle_id)?;
        let key_lv = key.into_lua()?;
        let val_lv = val.into_lua()?;
        let fuel = lua.config.default_fuel;
        let (out, next_seed) = {
            let mut call_guard = lua.runtime_state.begin_call(
                &mut lua.arena,
                Some(&lua.host),
                lua.seed,
                lua.slow_call_mask,
                fuel,
            );
            let (k_dyn, v_dyn) = {
                let (ctx, arena) = call_guard.ctx_and_arena_mut();
                let k = marshal_ret_into_arena(&key_lv, arena, 0)
                    .map_err(|m| JitMutatorError::RuntimeError(m.to_string()))?;
                let v = marshal_ret_into_arena(&val_lv, arena, 0)
                    .map_err(|m| JitMutatorError::RuntimeError(m.to_string()))?;
                ctx.sync_arena_descriptors(arena);
                (k, v)
            };
            jit_gen_table_set(call_guard.ctx_ptr(), tbl_val, k_dyn, v_dyn);
            let res = {
                let (ctx, arena) = call_guard.ctx_and_arena_mut();
                check_ctx_error(ctx, arena, fuel)
            };
            (res, call_guard.ctx().seed)
        };
        lua.seed = next_seed;
        lua.sync_after_dynamic_loads();
        freeze_live_strings(&mut lua.arena);
        out
    }

    /// Bypass metamethods and read `rawget(t, key)` directly from `lua`'s arena.
    pub fn raw_get<T: FromLua>(&self, lua: &Lua, key: impl IntoLua) -> Result<T, LuaError> {
        let tbl_val = lua.resolve_host_table_handle(self.handle_id)?;
        let Some((KIND_TABLE, tid)) = decode_tag(tbl_val) else {
            return Err(JitMutatorError::RuntimeError(String::from("released LuaTableRef")));
        };
        let key_lv = key.into_lua()?;
        let raw = match key_lv {
            LuaValue::Nil => DYN_NIL,
            LuaValue::Int(i) => lua.arena.table_get_int_key(tid, i),
            LuaValue::Float(f) if f.is_nan() => DYN_NIL,
            LuaValue::Float(f) => {
                if let Some(i) = exact_f64_to_i64(f) {
                    lua.arena.table_get_int_key(tid, i)
                } else {
                    let bits = if f == 0.0 { 0.0f64.to_bits() } else { f.to_bits() };
                    lua.arena.table_map_get(tid, JitTableKey::FloatBits(bits))
                }
            }
            LuaValue::Bool(b) => lua.arena.table_map_get(tid, JitTableKey::Bool(b)),
            LuaValue::Bytes(b) => lua.arena.table_map_get_by_bytes(tid, &b),
            LuaValue::UserData(ud) => {
                if ud.matches_arena(&lua.arena) {
                    lua.arena.table_map_get(tid, JitTableKey::UserData(ud.id))
                } else {
                    DYN_NIL
                }
            }
            LuaValue::TableRef(r) => {
                let kv = lua.resolve_host_table_handle(r.handle_id)?;
                if let Some((KIND_TABLE, ktid)) = decode_tag(kv) {
                    lua.arena.table_map_get(tid, JitTableKey::Table(ktid))
                } else {
                    DYN_NIL
                }
            }
            LuaValue::Table { .. } => DYN_NIL,
        };
        T::from_lua(LuaValue::try_from_arena_val(&lua.arena, raw, 0)?)
    }

    /// Bypass metamethods and write `rawset(t, key, val)` directly into `lua`'s arena.
    pub fn raw_set(
        &self,
        lua: &mut Lua,
        key: impl IntoLua,
        val: impl IntoLua,
    ) -> Result<(), LuaError> {
        let tbl_val = lua.resolve_host_table_handle(self.handle_id)?;
        let Some((KIND_TABLE, tid)) = decode_tag(tbl_val) else {
            return Err(JitMutatorError::RuntimeError(String::from("released LuaTableRef")));
        };
        if (lua.arena.tables[tid as usize].flags & TBL_FLAG_READONLY) != 0 {
            return Err(JitMutatorError::RuntimeError(String::from(
                "attempt to modify a read-only table",
            )));
        }
        let key_lv = key.into_lua()?;
        let val_lv = val.into_lua()?;
        let k_dyn = marshal_ret_into_arena(&key_lv, &mut lua.arena, 0)
            .map_err(|m| JitMutatorError::RuntimeError(m.to_string()))?;
        let v_dyn = marshal_ret_into_arena(&val_lv, &mut lua.arena, 0)
            .map_err(|m| JitMutatorError::RuntimeError(m.to_string()))?;
        let tk = crate::jit::mutator_jit::general::runtime::val_to_table_key(&lua.arena, k_dyn)
            .ok_or_else(|| JitMutatorError::RuntimeError(String::from("invalid table key")))?;
        if let JitTableKey::Int(idx) = tk {
            let mut handled_array = false;
            if let Some(seq) = crate::lua::seq_index::LuaSeqIndex::from_1based(idx) {
                let u_idx = seq.zero_based();
                let alen = lua.arena.tables[tid as usize].array.len();
                if u_idx < alen {
                    lua.arena.write_table_array_elem(tid, u_idx, v_dyn);
                    handled_array = true;
                } else if u_idx == alen && v_dyn != DYN_NIL {
                    let _ = lua.arena.table_map_remove_int_key(tid, idx);
                    lua.arena.tables[tid as usize].array.push(v_dyn);
                    lua.arena.update_table_dense_len_on_write(tid, u_idx, v_dyn);
                    while let Some(next_idx) =
                        i64::try_from(lua.arena.tables[tid as usize].array.len())
                            .ok()
                            .and_then(|l| l.checked_add(1))
                    {
                        let Some(mv) = lua.arena.table_map_remove_int_key(tid, next_idx) else {
                            break;
                        };
                        let pu = lua.arena.tables[tid as usize].array.len();
                        lua.arena.tables[tid as usize].array.push(mv);
                        lua.arena.update_table_dense_len_on_write(tid, pu, mv);
                    }
                    handled_array = true;
                }
            }
            if !handled_array {
                lua.arena.table_map_set(tid, JitTableKey::Int(idx), v_dyn);
            }
        } else {
            lua.arena.table_map_set(tid, tk, v_dyn);
            if let JitTableKey::Str(sid) = tk {
                lua.arena.update_table_mm_cache(tid, sid, v_dyn);
            }
        }
        crate::jit::mutator_jit::general::runtime_builtins::env_and_loader::mark_env_table_dirty_arena(
            &mut lua.arena,
            tid,
            tk,
        );
        lua.arena.sync_table_header(tid);
        freeze_live_strings(&mut lua.arena);
        Ok(())
    }

    /// Compute the Lua 5.4 length `#t` (honoring `__len` metamethods).
    pub fn len(&self, lua: &mut Lua) -> Result<i64, LuaError> {
        let tbl_val = lua.resolve_host_table_handle(self.handle_id)?;
        let fuel = lua.config.default_fuel;
        let (out, next_seed) = {
            let mut call_guard = lua.runtime_state.begin_call(
                &mut lua.arena,
                Some(&lua.host),
                lua.seed,
                lua.slow_call_mask,
                fuel,
            );
            let raw = jit_gen_unary(call_guard.ctx_ptr(), 2, tbl_val);
            let res = {
                let (ctx, arena) = call_guard.ctx_and_arena_mut();
                check_ctx_error(ctx, arena, fuel)
                    .and_then(|()| LuaValue::try_from_arena_val(arena, raw, 0))
                    .and_then(i64::from_lua)
            };
            (res, call_guard.ctx().seed)
        };
        lua.seed = next_seed;
        lua.sync_after_dynamic_loads();
        freeze_live_strings(&mut lua.arena);
        out
    }

    /// Attach or remove `metatable` on this live table (registering `__gc` if present).
    pub fn set_metatable(&self, lua: &mut Lua, mt: Option<Self>) -> Result<(), LuaError> {
        let tbl_val = lua.resolve_host_table_handle(self.handle_id)?;
        let Some((KIND_TABLE, tid)) = decode_tag(tbl_val) else {
            return Err(JitMutatorError::RuntimeError(String::from("released LuaTableRef")));
        };
        let mt_id = match mt {
            None => None,
            Some(mref) => {
                let mv = lua.resolve_host_table_handle(mref.handle_id)?;
                let Some((KIND_TABLE, id)) = decode_tag(mv) else {
                    return Err(JitMutatorError::RuntimeError(String::from(
                        "released metatable LuaTableRef",
                    )));
                };
                lua.arena.mark_table_as_metatable(id);
                Some(id)
            }
        };
        lua.arena.tables[tid as usize].metatable = mt_id;
        lua.arena.sync_table_header(tid);
        if let Some(id) = mt_id {
            maybe_register_finalizable_table(&mut lua.arena, tid, id);
        }
        Ok(())
    }

    /// Export a cycle-checked owned [`LuaTable`] snapshot of this live table.
    pub fn to_owned_table(&self, lua: &Lua) -> Result<LuaTable, LuaError> {
        let tbl_val = lua.resolve_host_table_handle(self.handle_id)?;
        let val = LuaValue::try_from_arena_val(&lua.arena, tbl_val, 0)?;
        val.into_table()
            .ok_or_else(|| JitMutatorError::RuntimeError(String::from("handle is not a table")))
    }

    /// Unpin this handle slot so GC can collect the table once Lua drops all references.
    pub fn release(self, lua: &mut Lua) {
        lua.arena.release_host_handle(self.handle_id);
    }
}

/// Live, GC-rooted handle to an in-VM Lua function, closure, or callable table.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct LuaFunctionRef {
    pub(crate) handle_id: u32,
}

/// Alias for [`LuaFunctionRef`] used by typed scalar fast-call entrypoints.
pub type LuaFuncRef = LuaFunctionRef;

impl LuaFunctionRef {
    /// Invoke this live Lua callable with `args` using `lua`'s default fuel budget.
    pub fn call<R: FromLuaMulti>(
        &self,
        lua: &mut Lua,
        args: impl IntoLuaMulti,
    ) -> Result<R, LuaError> {
        self.call_with_fuel(lua, args, lua.config.default_fuel)
    }

    /// Invoke this live Lua callable with `args` and an explicit `fuel` budget.
    pub fn call_with_fuel<R: FromLuaMulti>(
        &self,
        lua: &mut Lua,
        args: impl IntoLuaMulti,
        fuel: u32,
    ) -> Result<R, LuaError> {
        let callee = lua.resolve_host_handle_any(self.handle_id)?;
        let arg_vals = args.into_lua_multi()?;
        lua.run_callable_in_vm_with(callee, &arg_vals, fuel, extract_call_returns_as::<R>)
    }

    /// Unpin this handle slot so GC can collect the callable once Lua drops all references.
    pub fn release(self, lua: &mut Lua) {
        lua.arena.release_host_handle(self.handle_id);
    }
}

impl Lua {
    pub(super) fn resolve_host_handle_any(&self, handle_id: u32) -> Result<u64, LuaError> {
        self.arena
            .host_handles
            .get(handle_id as usize)
            .copied()
            .filter(|&v| v != DYN_NIL)
            .ok_or_else(|| {
                JitMutatorError::RuntimeError(String::from("live Lua handle has been released"))
            })
    }

    pub(super) fn resolve_host_table_handle(&self, handle_id: u32) -> Result<u64, LuaError> {
        let val = self.resolve_host_handle_any(handle_id)?;
        if matches!(decode_tag(val), Some((KIND_TABLE, _))) {
            Ok(val)
        } else {
            Err(JitMutatorError::RuntimeError(String::from("handle does not refer to a table")))
        }
    }

    /// Allocate a GC-managed Rust userdata value inside this [`Lua`] VM (`type(ud) == "userdata"`).
    pub fn create_userdata<T: Any + Send + 'static>(
        &mut self,
        val: T,
    ) -> Result<LuaUserData, LuaError> {
        let (id, generation, _, cell) = self
            .arena
            .alloc_userdata(val, None)
            .ok_or_else(|| JitMutatorError::RuntimeError(String::from("not enough memory")))?;
        Ok(LuaUserData { id, generation, cell })
    }

    /// Allocate a GC-managed Rust userdata value with an attached live `metatable`
    /// (supporting `__index`, `__newindex`, `__call`, `__len`, `__tostring`, `__close`, `__gc`,
    /// arithmetic/comparison metamethods, etc.).
    pub fn create_userdata_with_metatable<T: Any + Send + 'static>(
        &mut self,
        val: T,
        metatable: LuaTableRef,
    ) -> Result<LuaUserData, LuaError> {
        let mt_val = self.resolve_host_table_handle(metatable.handle_id)?;
        let Some((KIND_TABLE, mt_id)) = decode_tag(mt_val) else {
            return Err(JitMutatorError::RuntimeError(String::from(
                "metatable handle is not a table",
            )));
        };
        let (id, generation, _, cell) = self
            .arena
            .alloc_userdata(val, Some(mt_id))
            .ok_or_else(|| JitMutatorError::RuntimeError(String::from("not enough memory")))?;
        Ok(LuaUserData { id, generation, cell })
    }

    /// Attach or detach a live `metatable` on an existing [`LuaUserData`] (registering `__gc`
    /// finalization if `__gc` is present in the metatable).
    pub fn set_userdata_metatable(
        &mut self,
        ud: &LuaUserData,
        metatable: Option<LuaTableRef>,
    ) -> Result<(), LuaError> {
        let mt_id = match metatable {
            None => None,
            Some(mref) => {
                let mv = self.resolve_host_table_handle(mref.handle_id)?;
                let Some((KIND_TABLE, id)) = decode_tag(mv) else {
                    return Err(JitMutatorError::RuntimeError(String::from(
                        "metatable handle is not a table",
                    )));
                };
                self.arena.mark_table_as_metatable(id);
                Some(id)
            }
        };
        if !ud.matches_arena(&self.arena) {
            return Err(JitMutatorError::RuntimeError(String::from(
                "userdata has been garbage collected",
            )));
        }
        let slot = self.arena.userdata.get_mut(ud.id as usize).ok_or_else(|| {
            JitMutatorError::RuntimeError(String::from("userdata has been garbage collected"))
        })?;
        slot.metatable = mt_id;
        let should_reg = !slot.finalizable;
        if let Some(id) = mt_id {
            if should_reg && raw_table_get_by_bytes(&self.arena, id, b"__gc") != DYN_NIL {
                self.arena.userdata[ud.id as usize].finalizable = true;
                self.arena.finalizable_objs.push(make_tagged(KIND_USERDATA, ud.id));
            }
        }
        Ok(())
    }

    /// Create a fresh empty Lua table and return a live, GC-rooted [`LuaTableRef`] to it.
    pub fn create_table_ref(&mut self) -> Result<LuaTableRef, LuaError> {
        let (_, t_val) = self.arena.alloc_table();
        if t_val == DYN_NIL || self.arena.oom_raised {
            self.arena.oom_raised = false;
            return Err(JitMutatorError::RuntimeError(String::from("not enough memory")));
        }
        let handle_id = self.arena.alloc_host_handle(t_val);
        Ok(LuaTableRef { handle_id })
    }

    /// Obtain a live, GC-rooted [`LuaTableRef`] to an existing global or dotted-path Lua table
    /// (e.g. `"state"` or `"game.players"`).
    pub fn get_table_ref(&mut self, path: &str) -> Result<LuaTableRef, LuaError> {
        let Some(val) = self.peek_dotted_global(path) else {
            return Err(JitMutatorError::RuntimeError(format!("global table '{path}' not found")));
        };
        if !matches!(decode_tag(val), Some((KIND_TABLE, _))) {
            return Err(JitMutatorError::RuntimeError(format!("global '{path}' is not a table")));
        }
        let handle_id = self.arena.alloc_host_handle(val);
        Ok(LuaTableRef { handle_id })
    }

    /// Obtain a live, GC-rooted [`LuaFunctionRef`] to a global or dotted-path Lua callable.
    pub fn get_function_ref(&mut self, path: &str) -> Result<LuaFunctionRef, LuaError> {
        let Some(val) = self.peek_dotted_global(path) else {
            return Err(JitMutatorError::RuntimeError(format!(
                "global function '{path}' not found"
            )));
        };
        let is_callable = match decode_tag(val) {
            Some((KIND_CLOSURE, _)) => true,
            Some((KIND_TABLE, tid)) => self
                .arena
                .tables
                .get(tid as usize)
                .and_then(|t| t.metatable)
                .is_some_and(|mt| self.arena.table_map_get_by_bytes(mt, b"__call") != DYN_NIL),
            _ => false,
        };
        if !is_callable {
            return Err(JitMutatorError::RuntimeError(format!("global '{path}' is not callable")));
        }
        let handle_id = self.arena.alloc_host_handle(val);
        Ok(LuaFunctionRef { handle_id })
    }

    /// Register a mutable (`FnMut`) infallible global Rust callback `name(...)` without requiring
    /// manual `Arc<Mutex<_>>` boilerplate.
    pub fn register_fn_mut<A, R, F>(
        &mut self,
        name: &str,
        mut func: F,
    ) -> Result<&mut Self, LuaError>
    where
        A: FromLuaMulti,
        R: IntoLuaMulti,
        F: FnMut(A) -> R + Send + 'static,
    {
        self.register_raw_fn_mut(name, move |_call, args| {
            let typed = A::from_lua_multi(args).map_err(|e| e.to_string())?;
            func(typed).into_lua_multi().map_err(|e| e.to_string())
        })
    }

    /// Register a mutable (`FnMut`) fallible global Rust callback `name(...)`.
    pub fn register_try_fn_mut<A, R, E, F>(
        &mut self,
        name: &str,
        mut func: F,
    ) -> Result<&mut Self, LuaError>
    where
        A: FromLuaMulti,
        R: IntoLuaMulti,
        E: Display,
        F: FnMut(A) -> Result<R, E> + Send + 'static,
    {
        self.register_raw_fn_mut(name, move |_call, args| {
            let typed = A::from_lua_multi(args).map_err(|e| e.to_string())?;
            let ret = func(typed).map_err(|e| e.to_string())?;
            ret.into_lua_multi().map_err(|e| e.to_string())
        })
    }

    /// Register a mutable (`FnMut`) namespaced Rust callback `module.name(...)`.
    pub fn register_module_fn_mut<A, R, F>(
        &mut self,
        module: &str,
        name: &str,
        mut func: F,
    ) -> Result<&mut Self, LuaError>
    where
        A: FromLuaMulti,
        R: IntoLuaMulti,
        F: FnMut(A) -> R + Send + 'static,
    {
        self.register_raw_module_fn_mut(module, name, move |_call, args| {
            let typed = A::from_lua_multi(args).map_err(|e| e.to_string())?;
            func(typed).into_lua_multi().map_err(|e| e.to_string())
        })
    }

    /// Register a mutable (`FnMut`) global callback with direct [`LuaHostCall`] access.
    pub fn register_raw_fn_mut<F>(&mut self, name: &str, func: F) -> Result<&mut Self, LuaError>
    where
        F: FnMut(&mut LuaHostCall<'_>, &[LuaValue]) -> Result<Vec<LuaValue>, String>
            + Send
            + 'static,
    {
        if self.registered_modules.contains_key(name) {
            return Err(JitMutatorError::SyntaxError(format!(
                "global host function '{name}' collides with registered host module '{name}'"
            )));
        }
        let fn_id = self.host.upsert_vm_fn_mut(None, name, func)?;
        if !self.registered_globals.iter().any(|(n, _)| n == name) {
            self.registered_globals.push((name.to_string(), fn_id));
        }
        self.bind_global_host_closure(name, fn_id);
        freeze_live_strings(&mut self.arena);
        Ok(self)
    }

    /// Register a mutable (`FnMut`) module callback `module.name(...)` with [`LuaHostCall`] access.
    pub fn register_raw_module_fn_mut<F>(
        &mut self,
        module: &str,
        name: &str,
        func: F,
    ) -> Result<&mut Self, LuaError>
    where
        F: FnMut(&mut LuaHostCall<'_>, &[LuaValue]) -> Result<Vec<LuaValue>, String>
            + Send
            + 'static,
    {
        if self.registered_globals.iter().any(|(g, _)| g == module) {
            return Err(JitMutatorError::SyntaxError(format!(
                "host module '{module}' collides with registered global host function '{module}'"
            )));
        }
        let fn_id = self.host.upsert_vm_fn_mut(Some(module), name, func)?;
        let members = self.registered_modules.entry(module.to_string()).or_default();
        if !members.iter().any(|(n, _)| n == name) {
            members.push((name.to_string(), fn_id));
        }
        self.bind_module_host_closure(module, name, fn_id);
        freeze_live_strings(&mut self.arena);
        Ok(self)
    }

    /// Install a custom callback invoked whenever Lua emits a `warn(...)` or `__gc` error warning.
    pub fn on_warn<F>(&mut self, handler: F) -> &mut Self
    where
        F: Fn(&str) + Send + Sync + 'static,
    {
        let cb: Arc<dyn Fn(&str) + Send + Sync> = Arc::new(handler);
        self.config.on_warn = Some(Arc::clone(&cb));
        self.apply_warn_sink();
        self
    }

    /// Enable or disable Lua 5.4 `warn(...)` delivery (mirrors `warn("@on")` / `warn("@off")`).
    pub fn set_warnings_enabled(&mut self, enabled: bool) -> &mut Self {
        self.config.warnings_enabled = enabled;
        self.arena.gc_state.warnings_enabled = enabled;
        self
    }

    /// Return a snapshot of all captured Lua warnings without clearing them.
    #[must_use]
    pub fn warnings(&self) -> Vec<String> {
        self.warn_buf.lock().clone()
    }

    /// Drain and return all captured Lua warnings.
    #[must_use]
    pub fn take_warnings(&mut self) -> Vec<String> {
        core::mem::take(&mut *self.warn_buf.lock())
    }

    /// Clear all captured Lua warnings.
    pub fn clear_warnings(&mut self) {
        self.warn_buf.lock().clear();
    }

    pub(super) fn apply_warn_sink(&mut self) {
        let buf = Arc::clone(&self.warn_buf);
        let custom = self.config.on_warn.clone();
        let max_bytes = self.config.max_output_bytes;
        self.host.on_warn(move |msg| {
            {
                let mut g = buf.lock();
                let cur_bytes: usize = g.iter().map(String::len).sum();
                let max_entries = (max_bytes / 16).max(64);
                if g.len() < max_entries && cur_bytes < max_bytes {
                    let room = max_bytes - cur_bytes;
                    if msg.len() <= room {
                        g.push(msg.to_string());
                    } else {
                        let cut = msg.floor_char_boundary(room);
                        g.push(msg[..cut].to_string());
                    }
                }
            }
            if let Some(ref f) = custom {
                f(msg);
            }
        });
    }

    /// Execute a Lua chunk with an explicit Lua chunk name (e.g. `"@script.lua"` or `"=repl"`)
    /// so runtime errors and `debug.traceback` / `debug.getinfo` report that source name.
    pub fn exec_named(&mut self, chunk: &str, name: &str) -> Result<(), LuaError> {
        let expanded = self.expand_modules(chunk)?;
        let stmts = crate::jit::mutator_jit::lua_parser::parse_lua_chunk_stmts_lined(&expanded)?;
        self.eval_or_exec_stmts(stmts, name, self.config.default_fuel, |_, _, _| Ok(()))
    }

    /// Evaluate a Lua expression or chunk with an explicit Lua chunk name (`"@file.lua"`, `"=name"`).
    pub fn eval_named<R: FromLuaMulti>(
        &mut self,
        chunk_or_expr: &str,
        name: &str,
    ) -> Result<R, LuaError> {
        let expanded = self.expand_modules(chunk_or_expr)?;
        let stmts = super::parse_eval_stmts(&expanded)?;
        self.eval_or_exec_stmts(stmts, name, self.config.default_fuel, extract_call_returns_as::<R>)
    }

    /// Precompile a Lua chunk with an explicit chunk name (`"@file.lua"`, `"=name"`).
    pub fn load_chunk_named(
        &mut self,
        chunk: &str,
        name: &str,
    ) -> Result<super::LuaChunkId, LuaError> {
        let expanded = self.expand_modules(chunk)?;
        let stmts = crate::jit::mutator_jit::lua_parser::parse_lua_chunk_stmts_lined(&expanded)?;
        self.compile_chunk_stmts(stmts, name)
    }

    /// Compile and execute raw Lua 5.4 chunk bytes (may contain non-UTF-8 literals/comments).
    pub fn exec_bytes(&mut self, chunk: &[u8]) -> Result<(), LuaError> {
        let name = String::from_utf8_lossy(chunk).into_owned();
        self.exec_named_bytes(chunk, &name)
    }

    /// Compile and execute raw Lua 5.4 chunk bytes with an explicit chunk name (`"@file.lua"`).
    pub fn exec_named_bytes(&mut self, chunk: &[u8], name: &str) -> Result<(), LuaError> {
        crate::jit::mutator_jit::lua_module_loader::check_lua_source_bytes_size(chunk)?;
        let stmts = crate::jit::mutator_jit::lua_parser::parse_lua_chunk_stmts_lined_bytes(chunk)?;
        self.eval_or_exec_stmts(stmts, name, self.config.default_fuel, |_, _, _| Ok(()))
    }

    /// Evaluate a raw-byte Lua 5.4 expression or chunk, returning converted values `R`.
    pub fn eval_bytes<R: FromLuaMulti>(&mut self, chunk_or_expr: &[u8]) -> Result<R, LuaError> {
        let name = String::from_utf8_lossy(chunk_or_expr).into_owned();
        self.eval_named_bytes(chunk_or_expr, &name)
    }

    /// Evaluate a raw-byte Lua 5.4 expression or chunk with an explicit chunk name.
    pub fn eval_named_bytes<R: FromLuaMulti>(
        &mut self,
        chunk_or_expr: &[u8],
        name: &str,
    ) -> Result<R, LuaError> {
        crate::jit::mutator_jit::lua_module_loader::check_lua_source_bytes_size(chunk_or_expr)?;
        let stmts = super::parse_eval_stmts_bytes(chunk_or_expr)?;
        self.eval_or_exec_stmts(stmts, name, self.config.default_fuel, extract_call_returns_as::<R>)
    }

    /// Precompile raw Lua 5.4 chunk bytes without executing yet, returning a [`super::LuaChunkId`].
    pub fn load_chunk_bytes(&mut self, chunk: &[u8]) -> Result<super::LuaChunkId, LuaError> {
        let name = String::from_utf8_lossy(chunk).into_owned();
        self.load_chunk_named_bytes(chunk, &name)
    }

    /// Precompile raw Lua 5.4 chunk bytes with an explicit chunk name.
    pub fn load_chunk_named_bytes(
        &mut self,
        chunk: &[u8],
        name: &str,
    ) -> Result<super::LuaChunkId, LuaError> {
        crate::jit::mutator_jit::lua_module_loader::check_lua_source_bytes_size(chunk)?;
        let stmts = crate::jit::mutator_jit::lua_parser::parse_lua_chunk_stmts_lined_bytes(chunk)?;
        self.compile_chunk_stmts(stmts, name)
    }

    /// Run a reverse-ordered batch of `__gc` finalizers inside a guarded VM context.
    pub(super) fn run_finalizers(&mut self, to_finalize: Vec<u64>) {
        if to_finalize.is_empty() {
            return;
        }
        let fuel = self.config.default_fuel;
        let next_seed = {
            let mut call_guard = self.runtime_state.begin_call(
                &mut self.arena,
                Some(&self.host),
                self.seed,
                self.slow_call_mask,
                fuel,
            );
            crate::jit::mutator_jit::general::runtime_builtins::debug_gc::run_finalizers_in_vm(
                call_guard.ctx_ptr(),
                to_finalize,
            );
            call_guard.ctx().seed
        };
        self.seed = next_seed;
        self.sync_after_dynamic_loads();
        freeze_live_strings(&mut self.arena);
    }
}
