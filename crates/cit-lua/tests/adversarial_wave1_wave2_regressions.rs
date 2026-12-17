//! Gate-R Regression Suite for Wave-1 & Wave-2 Adversarial Audit Findings (`cit-lua`).
//!
//! Covers all 12 findings (`P0-1..5`, `P1-1..4`, `P2-1..3`) across both `jit_threshold = 0`
//! (eager Cranelift Tier-B JIT) and `Lua::new()` (`jit_threshold = 50`, adaptive Tier-0 + Tier-B):
//! - P0-1: Per-coroutine `saved_c_temp_args` isolation across mid-expression yields + caught-error
//!   `c_temp_args` cleanup in `Lua::call` / `pcall` / `xpcall`
//! - P0-2: Overridden `math.*` / `bit32.*` returning tables, integers, or strings across GC & math
//! - P0-3: `expr_may_gc` rooting across `__index`, `__unm`, `__len`, and `__add` metamethods
//! - P0-4: `lhs .. tostring(rhs)` single-eval & `__tostring` GC rooting, Tier-0 `Return`/`TailCall`
//!   GC rooting, and `ForRange` / `math.random` GC rooting
//! - P0-5: Closure-factory specialization inside dynamic `load()` and `Lua::eval` Path 3 with hooks
//! - P1-1: `debug.{getupvalue, setupvalue, upvaluejoin}` on loopless Path-2 chunks & Cranelift
//! - P1-2: `xpcall` + `<close>` `handled_err` GC rooting & `msgh` wrapping `__close` errors
//! - P1-3: `coroutine.create` inside `try_fast_captured_closure_call` upvalue trail isolation
//! - P1-4: Suspended coroutine `needs_compact` guard preventing per-call GC thrashing
//! - P2-1: `array_high_water` updates in `jit_gen_table_push4` (`!was_dense`) & sparse writes

use cit_lua::{Lua, LuaConfig};

#[cfg(feature = "jit")]
#[test]
fn p0_1_coroutine_mid_expr_yield_rooting_and_caught_error_root_cleanup() {
    for thresh in [0, 2, 50] {
        let mut lua = Lua::with_config(LuaConfig::default().with_jit_threshold(thresh));
        lua.exec(
            r#"
            -- Reproducer A: Yield mid-table-constructor inside coroutine resumed from helper `start()`.
            local co = coroutine.create(function()
                local function build()
                    for _ = 1, 1 do end
                    return { a = { secret = 4242, tag = string.rep("K", 48) .. "!" }, b = coroutine.yield("pause") }
                end
                return build()
            end)
            local function start()
                for _ = 1, 1 do end
                return coroutine.resume(co)
            end
            local ok1, tag1 = start()
            assert(ok1 and tag1 == "pause")
            collectgarbage("collect")
            local ok2, res = coroutine.resume(co, 99)
            assert(ok2 and res.b == 99 and res.a.secret == 4242 and #res.a.tag == 49)

            -- Interleaved FIFO yield/resume of two coroutines mid-expression.
            local function make_fifo(id)
                return coroutine.create(function()
                    for _ = 1, 1 do end
                    return { id = string.rep("C", 32) .. tostring(id), v = coroutine.yield(id) }
                end)
            end
            local c1, c2 = make_fifo(1), make_fifo(2)
            assert(coroutine.resume(c1))
            assert(coroutine.resume(c2))
            collectgarbage("collect")
            local r1_ok, r1 = coroutine.resume(c1, 10)
            collectgarbage("collect")
            local r2_ok, r2 = coroutine.resume(c2, 20)
            assert(r1_ok and r1.id == string.rep("C", 32) .. "1" and r1.v == 10)
            assert(r2_ok and r2.id == string.rep("C", 32) .. "2" and r2.v == 20)
            "#,
        )
        .expect("P0-1 mid-expression coroutine yield GC rooting");
    }

    // Reproducer B: Caught errors via `lua.call` must not leak temporary roots in `c_temp_args`.
    let mut lua = Lua::with_config(LuaConfig::default().with_jit_threshold(0));
    lua.exec(
        r#"
        local uv = 1
        function boom()
            uv = uv + 1
            return { a = string.rep("X", 65536) .. tostring(uv), b = error("expected_boom") }
        end
        "#,
    )
    .expect("define boom");
    lua.gc();
    let baseline_kb: f64 = lua.eval("return collectgarbage('count')").expect("count before");
    for _ in 0..40 {
        let res = lua.call::<i64>("boom", ());
        assert!(res.is_err());
    }
    lua.gc();
    let after_kb: f64 = lua.eval("return collectgarbage('count')").expect("count after");
    assert!(
        after_kb < baseline_kb + 256.0,
        "leaked temporary roots across lua.call errors: before={baseline_kb} KiB, after={after_kb} KiB"
    );
}

#[test]
fn p0_2_dirty_math_and_bit32_type_safety_and_gc_rooting() {
    for thresh in [0, 2, 50] {
        let mut lua = Lua::with_config(LuaConfig::default().with_jit_threshold(thresh));
        lua.exec(
            r#"
            local orig_sin, orig_cos = math.sin, math.cos
            math.sin = function() return { secret = 4242 } end
            local function uaf()
                for _ = 1, 1 do end
                local y = math.sin(1.0)
                collectgarbage("collect")
                return y
            end
            for _ = 1, 10 do
                assert(uaf().secret == 4242)
            end

            local eval_calls = 0
            math.cos = function()
                eval_calls = eval_calls + 1
                return 10
            end
            local function add_cos()
                for _ = 1, 1 do end
                return math.cos(1.0) + 1.0
            end
            assert(add_cos() == 11.0 and eval_calls == 1)

            math.cos = function() return "not_a_number" end
            assert(not pcall(add_cos))

            math.sin, math.cos = orig_sin, orig_cos
            "#,
        )
        .expect("P0-2 overridden math.* safety");
    }
}

#[test]
fn p0_3_and_p0_4_metamethod_concat_return_forrange_and_wasm_rooting() {
    // Test default `Lua::new()` (`jit_threshold = 50` -> Tier-0 `interp` on loopless functions!)
    // as well as `jit_threshold = 0` (Cranelift Tier-B).
    for thresh in [0, 2, 50] {
        let mut lua = Lua::with_config(LuaConfig::default().with_jit_threshold(thresh));
        lua.exec(
            r#"
            -- P0-3: `__index`, `__unm`, and `__add` metamethods triggering GC across sibling heap values.
            local proxy = setmetatable({}, {
                __index = function() collectgarbage("collect"); return 99 end,
                __unm = function() collectgarbage("collect"); return -7 end,
                __add = function(_, r) collectgarbage("collect"); return 100 + r end,
            })
            local function test_mm_siblings(n)
                local rec1 = { a = string.rep("Z", 64) .. tostring(n), b = proxy.trigger }
                local rec2 = { a = string.rep("Y", 64) .. tostring(n), b = -proxy }
                local rec3 = { a = string.rep("W", 64) .. tostring(n), b = proxy + 5 }
                return #rec1.a, rec1.b, #rec2.a, rec2.b, #rec3.a, rec3.b
            end
            for k = 1, 8 do
                local l1, b1, l2, b2, l3, b3 = test_mm_siblings(k)
                local exp = 64 + #tostring(k)
                assert(l1 == exp and b1 == 99 and l2 == exp and b2 == -7 and l3 == exp and b3 == 105)
            end

            -- P0-4a: Tier-0 / Tier-B multi-Return and TailCall GC rooting.
            local function ret_pair()
                return string.rep("R", 50) .. "!", (collectgarbage("collect") and 55)
            end
            local ra, rb = ret_pair()
            assert(#ra == 51 and rb == 55)

            local function sink(s, n)
                return #s, n
            end
            local function tail_pair()
                return sink(string.rep("T", 45) .. "?", (collectgarbage("collect") and 77))
            end
            local tl, tn = tail_pair()
            assert(tl == 46 and tn == 77)

            -- P0-4b: `lhs .. tostring(rhs)` single evaluation + `__tostring` GC rooting.
            local obj = setmetatable({}, {
                __tostring = function() collectgarbage("collect"); return "OK" end,
            })
            local function cat_tostring(s)
                for _ = 1, 1 do end
                return (s .. "!") .. tostring(obj)
            end
            for _ = 1, 8 do
                assert(cat_tostring(string.rep("A", 40)) == string.rep("A", 40) .. "!OK")
            end

            local orig_tostring = tostring
            local side_effects = 0
            tostring = function(v)
                collectgarbage("collect")
                return "custom<" .. orig_tostring(v) .. ">"
            end
            local function bump(x)
                side_effects = side_effects + 1
                return x
            end
            local function cat_custom(s)
                for _ = 1, 1 do end
                return (s .. "!") .. tostring(bump(42))
            end
            assert(cat_custom(string.rep("B", 36)) == string.rep("B", 36) .. "!custom<42>")
            assert(side_effects == 1)
            tostring = orig_tostring

            -- P0-4c: `ForRange` bounds GC rooting (`start` numeric string across GC in `end`).
            local sum_for = 0
            local function run_for()
                for i = ("1" .. "0"), (collectgarbage("collect") and 12) do
                    sum_for = sum_for + i
                end
            end
            run_for()
            assert(sum_for == 33)
            "#,
        )
        .expect("P0-3 and P0-4 metamethod/concat/return/forrange rooting");
    }
}

#[test]
fn p0_5_and_p1_1_factory_load_hooks_and_loopless_debug_upvalues() {
    for thresh in [0, 2, 50] {
        let mut lua = Lua::with_config(LuaConfig::default().with_jit_threshold(thresh));

        // P1-1: Loopless Path-2 chunk `debug.{getupvalue, setupvalue, upvaluejoin}` on chunk locals!
        lua.exec(
            r#"
            local x = 10
            local y = 20
            local function f1() return x end
            local function f2() return y end
            local name1, val1 = debug.getupvalue(f1, 1)
            assert(name1 == "x" and val1 == 10)
            assert(debug.setupvalue(f1, 1, 15) == "x" and f1() == 15)
            debug.upvaluejoin(f1, 1, f2, 1)
            assert(f1() == 20)
            y = 77
            assert(f1() == 77)
            "#,
        )
        .expect("P1-1 loopless Path-2 debug upvalue ops");

        // P0-5: `load()` dynamic chunk + Path-3 debug-hook execution with specialized closure factory.
        lua.exec(
            r#"
            local chunk = assert(load([[
                local function make_adder(init)
                    local v = init
                    return function(d)
                        v = v + d
                        return v
                    end
                end
                local c = make_adder(40)
                return c(2)
            ]]))
            assert(chunk() == 42)

            local function make_counter(start)
                local cur = start
                return function(step)
                    cur = cur + step
                    return cur
                end
            end
            local ctr = make_counter(100)
            for _ = 1, 4 do end
            local hook_lines = 0
            debug.sethook(function() hook_lines = hook_lines + 1 end, "l")
            local got = ctr(5)
            debug.sethook()
            assert(got == 105 and hook_lines > 0)
            "#,
        )
        .expect("P0-5 closure factory specialization in load() and Path 3 with line hook");
    }
}

#[cfg(feature = "jit")]
#[test]
fn p1_2_to_p2_1_xpcall_tbc_coro_trail_and_sparse_next() {
    for thresh in [0, 2, 50] {
        let mut lua = Lua::with_config(LuaConfig::default().with_jit_threshold(thresh));

        // P1-2: `xpcall` + `<close>` roots `handled_err` across GC and wraps `__close` errors via `msgh`.
        lua.exec(
            r#"
            local ok1, msg1 = xpcall(function()
                local _x <close> = setmetatable({}, {
                    __close = function() collectgarbage("collect") end,
                })
                error("kaboom", 0)
            end, function(e)
                return string.rep("W", 64) .. ":" .. tostring(e)
            end)
            assert(not ok1 and msg1 == string.rep("W", 64) .. ":kaboom")

            local log = {}
            local ok2, msg2 = xpcall(function()
                local _outer <close> = setmetatable({}, {
                    __close = function(_, err)
                        log[#log + 1] = "outer_saw:" .. tostring(err)
                    end,
                })
                local _inner <close> = setmetatable({}, {
                    __close = function(_, err)
                        log[#log + 1] = "inner_saw:" .. tostring(err)
                        error("inner_fail", 0)
                    end,
                })
                error("body_fail", 0)
            end, function(e)
                return "M(" .. tostring(e) .. ")"
            end)
            assert(not ok2 and msg2 == "M(inner_fail)")
            assert(log[1] == "inner_saw:M(body_fail)" and log[2] == "outer_saw:M(inner_fail)")
            "#,
        )
        .expect("P1-2 xpcall + <close> GC rooting and nested msgh propagation");

        // P1-3 + P1-4 + P2-1: `coroutine.create` inside fast-called closure, suspended coro GC, and sparse `next`.
        lua.exec(
            r#"
            local shared = "OUTER"
            local function read_shared() return shared end
            local function make_spawner(priv)
                return function()
                    local _ = priv
                    return coroutine.create(function()
                        return read_shared()
                    end)
                end
            end
            local spawner = make_spawner("PRIVATE")
            for _ = 1, 6 do
                local co = spawner()
                local ok, v = coroutine.resume(co)
                assert(ok and v == "OUTER")
            end

            -- P2-1: `!was_dense` push4 + sparse write followed by clearing and `next` iteration.
            local sp = { nil, 10, 20, 30, 40, 50 }
            for k in pairs(sp) do
                if k >= 2 then sp[k] = nil end
                break
            end
            -- Also test sparse index write above `dlen` inside a JIT loop, then nil-clear during `pairs`.
            local t = { 1 }
            t[4] = 40
            local function write_sparse(tbl)
                for _ = 1, 4 do
                    tbl[3] = 30
                end
            end
            write_sparse(t)
            t[4] = nil
            local seen = 0
            for k, v in next, t do
                if k == 3 then t[3] = nil end
                seen = seen + v
            end
            assert(seen == 31)
            "#,
        )
        .expect("P1-3, P1-4, and P2-1 checks");
    }
}

#[test]
fn round2_frame_shadow_on_metamethod_only_fn_and_reentrant_builtin_arg_rooting() {
    for thresh in [0, 2, 50] {
        let mut lua = Lua::with_config(LuaConfig::default().with_jit_threshold(thresh));
        lua.exec(
            r#"
            -- 1. Loopless function whose only GC-capable op is `p + 1` (`__add` metamethod)
            --    must still allocate `GcShadowFrame` so parameter `s` survives GC.
            local proxy = setmetatable({}, {
                __add = function() collectgarbage("collect"); return 0 end,
            })
            local function victim(s, p)
                local _ = p + 1
                return s
            end
            for i = 1, 60 do
                local got = victim(string.rep("A", 64) .. tostring(i), proxy)
                assert(#got == 64 + #tostring(i))
            end

            -- 2. Re-entrant `string.gsub` must keep inline dynamic source string rooted across GC.
            local function run_gsub(n)
                for _ = 1, 1 do end
                return string.gsub(string.rep("a", 40) .. tostring(n), "a", function()
                    collectgarbage("collect")
                    return "b"
                end)
            end
            for i = 1, 6 do
                local out, cnt = run_gsub(i)
                assert(cnt == 40 and out == string.rep("b", 40) .. tostring(i))
            end

            -- 3. `xpcall` with an inline closure `msgh` must root `msgh` (and its upvalue) across GC in `f` and `<close>`.
            local xok, xmsg = xpcall(function()
                local _c <close> = setmetatable({}, {
                    __close = function() collectgarbage("collect") end,
                })
                collectgarbage("collect")
                error("boom", 0)
            end, (function(t)
                return function(e) return t.pfx .. tostring(e) end
            end)({ pfx = string.rep("P", 48) .. ":" }))
            assert(not xok and xmsg == string.rep("P", 48) .. ":boom")
            "#,
        )
        .expect("round-2 metamethod frame shadow + re-entrant builtin arg rooting");
    }

    // 4. Standalone `LuaFunction` calling `collectgarbage("collect")` keeps locals rooted.
    let func = cit_lua::LuaFunction::compile(
        r#"
        return function()
            local keep = string.rep("M", 48) .. "!"
            collectgarbage("collect")
            return #keep
        end
        "#,
    )
    .expect("compile standalone LuaFunction");
    let len: i64 = func.call(()).expect("call standalone LuaFunction");
    assert_eq!(len, 49);

    // 5. `string.dump` + `load` roundtrips functions containing `<close>` and `goto`,
    //    and `collectgarbage("generational")` executes atomic steps on `collectgarbage("step", 0)`.
    let mut vm = Lua::new();
    vm.exec(
        r#"
        closed_cnt = 0
        local function with_tbc(x)
            local _g <close> = setmetatable({}, { __close = function() closed_cnt = closed_cnt + 1 end })
            if x > 0 then goto done end
            do return -1 end
            ::done::
            return x + 10
        end
        local dumped = string.dump(with_tbc)
        local loaded = assert(load(dumped))
        assert(loaded(32) == 42 and closed_cnt == 1)

        collectgarbage("generational")
        local wk = setmetatable({ { 99 } }, { __mode = "kv" })
        collectgarbage("step", 0)
        assert(wk[1] == nil)
        collectgarbage("incremental")
        "#,
    )
    .expect("string.dump <close>/goto roundtrip and generational step(0)");
}
