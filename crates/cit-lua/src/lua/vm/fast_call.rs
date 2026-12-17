//! Zero-allocation typed scalar fast-call entrypoints on [`super::Lua`] for hot embedded host
//! callbacks (virtual MMIO peripherals, instruction/memory hooks, and conditional breakpoints).
//!
//! Arguments (`0..=3` `i64` scalars) pass directly in registers through `jit_gen_call_reg` with
//! zero `Vec<LuaValue>` heap allocation and zero `FromLuaMulti`/`IntoLuaMulti` marshaling, while
//! preserving full `jit_threshold` native Cranelift promotion, boxed 64-bit integer precision,
//! deterministic fuel accounting, error unwinding, and automatic GC invariants.

use super::gc::freeze_live_strings;
use super::{Lua, LuaFuncRef};
use crate::jit::mutator_jit::general::{
    decode_dyn, DecodedDynVal, GeneralHostArena, KIND_BOOL, KIND_BOXED_INT, KIND_CLOSURE, KIND_NIL,
    KIND_STR, KIND_TABLE, KIND_USERDATA,
};
use crate::jit::mutator_jit::JitMutatorError;
use crate::lua::table::{lua_type_error, LuaError};

#[inline]
fn dyn_type_name(val: u64) -> &'static str {
    match decode_dyn(val) {
        DecodedDynVal::Int48(_) | DecodedDynVal::Tag(KIND_BOXED_INT, _) => "integer",
        DecodedDynVal::Float(_) => "float",
        DecodedDynVal::Tag(KIND_NIL, _) => "nil",
        DecodedDynVal::Tag(KIND_BOOL, _) => "boolean",
        DecodedDynVal::Tag(KIND_STR, _) => "string",
        DecodedDynVal::Tag(KIND_TABLE, _) => "table",
        DecodedDynVal::Tag(KIND_CLOSURE, _) => "function",
        DecodedDynVal::Tag(KIND_USERDATA, _) => "userdata",
        DecodedDynVal::Tag(_, _) => "unknown",
    }
}

#[inline]
fn decode_dyn_i64(arena: &GeneralHostArena, val: u64) -> Result<i64, LuaError> {
    match decode_dyn(val) {
        DecodedDynVal::Int48(i) => Ok(i),
        DecodedDynVal::Tag(KIND_BOXED_INT, idx) => {
            arena.boxed_ints.get(idx as usize).copied().ok_or_else(|| {
                JitMutatorError::RuntimeError(String::from("corrupt boxed integer handle"))
            })
        }
        _ => Err(lua_type_error("i64", dyn_type_name(val))),
    }
}

#[inline]
fn decode_dyn_bool(val: u64) -> Result<bool, LuaError> {
    match decode_dyn(val) {
        DecodedDynVal::Tag(KIND_BOOL, payload) => Ok(payload != 0),
        _ => Err(lua_type_error("boolean", dyn_type_name(val))),
    }
}

impl Lua {
    /// Invoke a pre-resolved [`LuaFuncRef`] with exactly 3 `i64` scalar arguments (`a0, a1, a2`)
    /// and an `i64` return value, bypassing per-call global lookup and `Vec<LuaValue>` allocation.
    #[inline]
    pub fn call_ref_i64_3(
        &mut self,
        func: LuaFuncRef,
        a0: i64,
        a1: i64,
        a2: i64,
    ) -> Result<i64, LuaError> {
        self.call_ref_i64_3_with_fuel(func, a0, a1, a2, self.config.default_fuel)
    }

    /// Invoke a pre-resolved [`LuaFuncRef`] with 3 `i64` scalar arguments and explicit `fuel`.
    #[inline]
    pub fn call_ref_i64_3_with_fuel(
        &mut self,
        func: LuaFuncRef,
        a0: i64,
        a1: i64,
        a2: i64,
        fuel: u32,
    ) -> Result<i64, LuaError> {
        self.call_ref_i64_fast_with_fuel(func, &[a0, a1, a2], fuel)
    }

    /// Invoke a pre-resolved [`LuaFuncRef`] with `i64` scalar arguments (`0..=3` stay entirely in
    /// registers with zero heap allocation) and decode the first return value as `i64`.
    #[inline]
    pub fn call_ref_i64_fast(&mut self, func: LuaFuncRef, args: &[i64]) -> Result<i64, LuaError> {
        self.call_ref_i64_fast_with_fuel(func, args, self.config.default_fuel)
    }

    /// Invoke a pre-resolved [`LuaFuncRef`] with `i64` scalar arguments and explicit `fuel`.
    #[inline]
    pub fn call_ref_i64_fast_with_fuel(
        &mut self,
        func: LuaFuncRef,
        args: &[i64],
        fuel: u32,
    ) -> Result<i64, LuaError> {
        let callee = self.resolve_host_handle_any(func.handle_id)?;
        self.run_i64_callable_fast(callee, args, fuel, decode_dyn_i64)
    }

    /// Invoke a pre-resolved [`LuaFuncRef`] with `i64` scalar arguments and strictly decode the
    /// first return value as `bool` (ideal for conditional breakpoint predicates).
    #[inline]
    pub fn call_ref_bool_fast(&mut self, func: LuaFuncRef, args: &[i64]) -> Result<bool, LuaError> {
        self.call_ref_bool_fast_with_fuel(func, args, self.config.default_fuel)
    }

    /// Invoke a pre-resolved [`LuaFuncRef`] with `i64` scalar arguments and explicit `fuel`,
    /// decoding the first return value strictly as `bool`.
    #[inline]
    pub fn call_ref_bool_fast_with_fuel(
        &mut self,
        func: LuaFuncRef,
        args: &[i64],
        fuel: u32,
    ) -> Result<bool, LuaError> {
        let callee = self.resolve_host_handle_any(func.handle_id)?;
        self.run_i64_callable_fast(callee, args, fuel, |_, v| decode_dyn_bool(v))
    }

    /// Call a global or dotted-path Lua function with `i64` scalar arguments (`0..=3` in
    /// registers, zero `Vec<LuaValue>` heap allocation) and decode the first return as `i64`.
    #[inline]
    pub fn call_global_i64_fast(&mut self, func_path: &str, args: &[i64]) -> Result<i64, LuaError> {
        self.call_global_i64_fast_with_fuel(func_path, args, self.config.default_fuel)
    }

    /// Call a global or dotted-path Lua function with `i64` scalar arguments and explicit `fuel`.
    #[inline]
    pub fn call_global_i64_fast_with_fuel(
        &mut self,
        func_path: &str,
        args: &[i64],
        fuel: u32,
    ) -> Result<i64, LuaError> {
        let (callee, remaining_fuel, resolve_fuel_used) =
            self.resolve_callable_path(func_path, fuel)?;
        if remaining_fuel == 0 {
            self.last_fuel_used = resolve_fuel_used;
            return Err(JitMutatorError::Timeout { max_fuel: fuel });
        }
        let res = self.run_i64_callable_fast(callee, args, remaining_fuel, decode_dyn_i64);
        self.last_fuel_used = resolve_fuel_used.saturating_add(self.last_fuel_used);
        res
    }

    fn run_i64_callable_fast<R>(
        &mut self,
        callee: u64,
        args: &[i64],
        fuel: u32,
        decode: impl FnOnce(&GeneralHostArena, u64) -> Result<R, LuaError>,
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
            let res = call_guard.invoke_i64_callable(callee, args, fuel);
            let next_seed = call_guard.ctx().seed;
            let remaining_fuel = call_guard.ctx().fuel;
            let out = res.and_then(|first| decode(call_guard.arena(), first));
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
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::LuaConfig;

    #[test]
    fn fast_i64_ref_and_global_cover_inline_and_boxed_ints_plus_jit_promotion() {
        let mut lua = Lua::with_config(LuaConfig::default().with_jit_threshold(4));
        lua.exec(
            r#"
            dev = {}
            local acc = 0
            function dev.on_write(off, val, width)
                acc = acc ~ (val + off * width)
                return acc
            end
            function sum4(a, b, c, d)
                return a + b + c + d
            end
            function hit_cond(pc, reg)
                return (pc == 0x401000) and (reg > 10)
            end
            function ret_float()
                return 1.5
            end
            "#,
        )
        .expect("exec dev");
        let wref: LuaFuncRef = lua.get_function_ref("dev.on_write").expect("ref");
        let mut expected = 0_i64;
        for i in 0_i64..10 {
            let val = if i == 5 { i64::MAX - 20 } else { i * 3 + 1 };
            expected ^= val.wrapping_add(i.wrapping_mul(4));
            let got = lua.call_ref_i64_3(wref, i, val, 4).expect("call_ref_i64_3");
            assert_eq!(got, expected);
        }
        #[cfg(all(feature = "jit", not(target_family = "wasm")))]
        assert!(
            lua.compiled_code_slots() >= 1,
            "expected native JIT promotion after crossing jit_threshold=4"
        );
        expected ^= 7_i64.wrapping_add(9_i64.wrapping_mul(8));
        assert_eq!(lua.call_global_i64_fast("dev.on_write", &[9, 7, 8]).expect("global"), expected);

        let sum4 = lua.get_function_ref("sum4").expect("sum4");
        assert_eq!(lua.call_ref_i64_fast(sum4, &[1, 2, 3, i64::MIN]).expect("sum4"), i64::MIN + 6);

        let cond = lua.get_function_ref("hit_cond").expect("cond");
        assert!(!lua.call_ref_bool_fast(cond, &[0x401000, 10]).expect("false"));
        assert!(lua.call_ref_bool_fast(cond, &[0x401000, 11]).expect("true"));
        assert!(lua.call_ref_i64_fast(cond, &[0x401000, 11]).is_err());

        let rf = lua.get_function_ref("ret_float").expect("rf");
        assert!(lua.call_ref_i64_fast(rf, &[]).is_err());
        assert!(lua.call_global_i64_fast("dev.missing", &[]).is_err());

        wref.release(&mut lua);
        assert!(lua.call_ref_i64_3(wref, 0, 0, 0).is_err());
    }

    #[test]
    fn fast_i64_enforces_fuel_timeout() {
        let mut lua = Lua::with_config(LuaConfig::default().with_fuel(50));
        lua.exec(
            r#"
            function spin(n, _, _)
                local s = 0
                for i = 1, n do s = s + i end
                return s
            end
            "#,
        )
        .expect("exec spin");
        let spin = lua.get_function_ref("spin").expect("spin ref");
        let err = lua.call_ref_i64_3_with_fuel(spin, 10_000, 0, 0, 50).expect_err("timeout");
        assert!(matches!(err, JitMutatorError::Timeout { max_fuel: 50 }));
    }

    #[test]
    fn fast_i64_dedups_repeated_boxed_ints_and_handles_stateless_closures() {
        let mut lua = Lua::with_config(LuaConfig::default().with_jit_threshold(2));
        lua.exec(
            r#"
            cfg = { offset = 13 }
            function pure_mmio(addr, val, width)
                return addr + val + width + cfg.offset
            end
            function ret_arg(addr, _, _)
                return addr
            end
            "#,
        )
        .expect("exec pure_mmio");
        let mmio = lua.get_function_ref("pure_mmio").expect("mmio ref");
        let ret_arg = lua.get_function_ref("ret_arg").expect("ret_arg ref");
        let base_addr = i64::MAX - 1024;
        for _ in 0..64 {
            let got = lua.call_ref_i64_3(mmio, base_addr, 5, 4).expect("pure_mmio call");
            assert_eq!(got, base_addr + 22);
        }
        let before = lua.arena.boxed_ints.len();
        for _ in 0..64 {
            assert_eq!(lua.call_ref_i64_3(ret_arg, base_addr, 0, 0).expect("ret_arg"), base_addr);
        }
        assert_eq!(
            lua.arena.boxed_ints.len(),
            before,
            "repeated 64-bit arg should reuse boxed_int_arg_slots across all 64 calls"
        );
    }
}
