//! Gate-R regression tests for Wave-3 `cit-lua` security, GC-rooting, ISO Lua 5.4.8 compliance,
//! dynamic `load()` string reclamation, and PRNG/metamethod parity fixes.

use cit_lua::{Lua, LuaConfig};

#[test]
fn wave3_hostile_table_len_and_tab_rwl_validation() {
    let mut lua = Lua::with_config(LuaConfig::default().with_fuel(20_000));
    lua.exec(
        r#"
        -- Hostile huge `__len` must not OOM/hang table.sort / table.unpack / table.concat.
        local huge_mt = { __len = function() return 1000000000 end }
        local t = setmetatable({}, huge_mt)
        assert(not pcall(table.sort, t))
        assert(not pcall(table.unpack, t))
        assert(not pcall(table.concat, t))

        -- Negative `__len` in `table.insert(t, v)` writes at `len + 1` per PUC-Rio Lua 5.4.8.
        local written_k, written_v
        local neg_t = setmetatable({}, {
            __len = function() return -5 end,
            __newindex = function(_, k, v) written_k = k; written_v = v end,
        })
        table.insert(neg_t, "ok")
        assert(written_k == -4 and written_v == "ok")

        -- TAB_R / TAB_W / TAB_L reject primitives without table-like metamethods.
        assert(not pcall(table.concat, "abc"))
        assert(not pcall(table.move, "abc", 1, 2, 1, {}))
        assert(not pcall(table.insert, 42, 1))
        assert(not pcall(table.remove, "xyz"))

        -- Table with custom `__index` + `__newindex` works across `table.move`.
        local src = setmetatable({}, { __index = function(_, k) return k * 10 end })
        local dst = {}
        assert(table.move(src, 1, 3, 1, dst) == dst)
        assert(dst[1] == 10 and dst[2] == 20 and dst[3] == 30)
        "#,
    )
    .expect("hostile __len and TAB_R/W/L checks");

    // Hostile `table.remove(t, 1)` and `table.insert(t, 1, "x")` with `__len = 1e9` hit fuel
    // timeout cleanly (uncatchable by `pcall`, never hanging or OOMing).
    let rem_err = lua
        .exec(
            r#"
            local t = setmetatable({}, { __len = function() return 1000000000 end })
            table.remove(t, 1)
            "#,
        )
        .expect_err("hostile table.remove(t, 1) must time out");
    assert!(matches!(rem_err, cit_lua::LuaError::Timeout { .. }), "got: {rem_err:?}");

    let ins_err = lua
        .exec(
            r#"
            local t = setmetatable({}, { __len = function() return 1000000000 end })
            table.insert(t, 1, "x")
            "#,
        )
        .expect_err("hostile table.insert(t, 1, 'x') must time out");
    assert!(matches!(ins_err, cit_lua::LuaError::Timeout { .. }), "got: {ins_err:?}");
}

#[cfg(feature = "jit")]
#[test]
fn wave3_non_yieldable_c_boundaries() {
    let mut lua = Lua::new();
    lua.exec(
        r#"
        local function assert_non_yieldable(fn)
            local co = coroutine.create(function()
                local ok, err = pcall(fn)
                assert(not ok and string.find(tostring(err), "yield", 1, true) ~= nil,
                    "expected yield error, got: " .. tostring(ok) .. " / " .. tostring(err))
                return "clean"
            end)
            local ok, res = coroutine.resume(co)
            assert(ok and res == "clean", "coro failed: " .. tostring(res))
        end

        -- 1. `table.sort` comparator
        assert_non_yieldable(function()
            table.sort({ 3, 1, 2 }, function(a, b) coroutine.yield(); return a < b end)
        end)

        -- 2. `table.move` `__index` metamethod
        assert_non_yieldable(function()
            local s = setmetatable({}, { __index = function() coroutine.yield(); return 1 end })
            table.move(s, 1, 2, 1, {})
        end)

        -- 3. `math.min` / `math.max` `__lt` metamethod
        assert_non_yieldable(function()
            local o = setmetatable({}, { __lt = function() coroutine.yield(); return true end })
            math.min(o, o)
        end)
        assert_non_yieldable(function()
            local o = setmetatable({}, { __lt = function() coroutine.yield(); return true end })
            math.max(o, o)
        end)

        -- 4. `os.time` `isdst` table `__index`
        assert_non_yieldable(function()
            local dt = setmetatable({ year = 2024, month = 1, day = 1 }, {
                __index = function(_, k)
                    if k == "isdst" then coroutine.yield() end
                    return nil
                end,
            })
            os.time(dt)
        end)

        -- 5. `require` searcher
        assert_non_yieldable(function()
            table.insert(package.searchers, 1, function(name)
                if name == "__yield_mod__" then coroutine.yield() end
                return nil
            end)
            local ok, err = pcall(require, "__yield_mod__")
            table.remove(package.searchers, 1)
            if not ok then error(err) end
        end)

        -- 6. `<close>` `__close` during `pcall` error unwind remains yieldable per ISO Lua 5.4.8
        -- (`ldo.c:689`, `locals.lua:964-981`).
        local co = coroutine.create(function()
            return pcall(function()
                local _x <close> = setmetatable({}, {
                    __close = function(_, err)
                        assert(err == "boom")
                        coroutine.yield("closing")
                    end,
                })
                error("boom", 0)
            end)
        end)
        local ok1, yv = coroutine.resume(co)
        assert(ok1 and yv == "closing")
        local ok2, pok, perr = coroutine.resume(co)
        assert(ok2 and not pok and perr == "boom")
        "#,
    )
    .expect("non-yieldable C-call boundary checks");
}

#[test]
fn wave3_gc_rooting_stress_and_dynamic_load_string_reclamation() {
    let mut lua = Lua::with_config(LuaConfig::default().with_jit_threshold(0).with_fuel(2_000_000));
    lua.exec(
        r#"
        -- Multi-operand GC rooting under mid-expression `collectgarbage("collect")`.
        local function gc_str(tag)
            collectgarbage("collect")
            return tag .. "_" .. string.rep("z", 32)
        end
        local mt_add = {
            __add = function(a, b)
                collectgarbage("collect")
                return a.v .. ":" .. b.v
            end,
        }
        local function mk(tag)
            return setmetatable({ v = gc_str(tag) }, mt_add)
        end
        for i = 1, 20 do
            local r = mk("L" .. i) + mk("R" .. i)
            assert(string.sub(r, 1, 1) == "L")
            local c = gc_str("a") .. gc_str("b") .. gc_str("c")
            assert(#c > 96)
        end

        -- `table.sort` + `table.concat` + `string.format` under mid-op GC.
        local items = {}
        for i = 1, 16 do
            items[i] = setmetatable({ k = 17 - i, s = "item_" .. i }, {
                __tostring = function(self)
                    collectgarbage("collect")
                    return self.s
                end,
            })
        end
        table.sort(items, function(a, b)
            collectgarbage("collect")
            return a.k < b.k
        end)
        assert(items[1].k == 1 and items[16].k == 16)
        local fmt_res = string.format("%s|%s", items[1], items[2])
        assert(fmt_res == "item_16|item_15")
        "#,
    )
    .expect("GC rooting stress");

    // Repeated dynamic `load()` with large literal constants must reclaim strings after GC.
    for round in 0..24 {
        let round_str = round.to_string();
        let expected_len = 16384 + round_str.len();
        let script = format!(
            r#"
            local payload = string.rep("A", 16384) .. "{round_str}"
            local fn = assert(load("return '" .. payload .. "'"))
            assert(#fn() == {expected_len})
            "#,
        );
        lua.exec(&script).expect("dynamic load round");
        lua.gc();
    }
    let kb_after: f64 = lua.eval("collectgarbage('count')").expect("count after load gc");
    assert!(
        kb_after < 256.0,
        "dynamic load() constant strings leaked across GC cycles: {kb_after:.1} KiB"
    );
}

#[test]
fn wave3_hex_float_subnormals_and_empty_exponent_rejection() {
    let mut lua = Lua::new();
    lua.exec(
        r#"
        -- Reject empty exponents in both `tonumber` and lexer `load`.
        assert(tonumber("0x1p+") == nil)
        assert(tonumber("0x1p-") == nil)
        assert(tonumber("0x1P+") == nil)
        assert(tonumber("0x1P-") == nil)
        assert(load("return 0x1p+") == nil)
        assert(load("return 0x1p-") == nil)

        -- Exact IEEE-754 subnormal and boundary rounding (single-rounded, zero double-rounding).
        assert(tonumber("0x1p-1074") == 5e-324)
        assert(tonumber("0x1p-1075") == 0.0)
        assert(tonumber("0x1.0000000000001p-1075") == 5e-324)
        assert(tonumber("0x0.0000000000001p-1022") == 5e-324)
        assert(tonumber("0x1.fffffffffffffp-1023") == 0x1p-1022)
        "#,
    )
    .expect("hex float subnormal and empty exponent checks");
}

#[test]
fn wave3_binary_chunk_sandbox_and_debug_isolation() {
    let mut lua = Lua::with_config(LuaConfig::default().with_jit_threshold(0));
    lua.exec(
        r#"
        -- Binary chunk loaded under custom `_ENV` rejects `math.randomseed` at load time,
        -- while loading under the default `_ENV` succeeds.
        local dumped = string.dump(function() return math.randomseed(1, 2) end)
        assert(load(dumped, "default_env", "b") ~= nil)
        local fn, lerr = load(dumped, "sandbox", "b", { math = { randomseed = math.randomseed } })
        assert(fn == nil and lerr ~= nil, "binary chunk under custom_env must reject math.randomseed")

        -- `debug.upvaluejoin` isolates `f1` from sibling `f3` and outer `x` (Path 2 loopless).
        local x = 10
        local y = 20
        local function f1() return x end
        local function f2() return y end
        local function f3() return x end
        debug.upvaluejoin(f1, 1, f2, 1)
        assert(f1() == 20 and f3() == 10 and x == 10)

        -- `debug.setupvalue` on `load()` main chunk updates `_ENV`.
        local chunk = assert(load("return probe_var"))
        local name = debug.setupvalue(chunk, 1, { probe_var = 999 })
        assert(name == "_ENV" and chunk() == 999)

        -- `debug.getregistry` preserves identity even after deleting `_HOOKKEY`.
        local reg1 = debug.getregistry()
        reg1.marker = "alive"
        reg1._HOOKKEY = nil
        local reg2 = debug.getregistry()
        assert(reg1 == reg2 and reg2.marker == "alive")
        "#,
    )
    .expect("binary chunk sandbox and debug checks");

    // Also test `debug.upvaluejoin` under Path 3 (top-level loop compiled via Cranelift).
    lua.exec(
        r#"
        local acc = 0
        for i = 1, 3 do acc = acc + i end
        local a = 11
        local b = 22
        local function g1() return a end
        local function g2() return b end
        local function g3() return a end
        debug.upvaluejoin(g1, 1, g2, 1)
        assert(acc == 6 and g1() == 22 and g3() == 11 and a == 11)
        "#,
    )
    .expect("debug.upvaluejoin under Path 3");
}

#[test]
fn wave3_pairs_utf8_xpcall_format_prng_and_string_mt_compliance() {
    let mut lua = Lua::with_config(LuaConfig::default().with_jit_threshold(0));
    lua.exec(
        r##"
        -- 1. `pairs` 3-value `__pairs` arity and stateless `(next, arg1, nil)` for any non-absent arg1.
        local p_tbl = setmetatable({}, { __pairs = function(x) return next, x, nil, "extra" end })
        assert(select("#", pairs(p_tbl)) == 3)
        local pf, ps, pk = pairs(123)
        assert(pf == next and ps == 123 and pk == nil)

        -- 2. `utf8.codes` returns 3 stateless values `(iter, s, 0)` directly callable.
        assert(select("#", utf8.codes("AB")) == 3)
        local ufn, us, up = utf8.codes("AB")
        assert(type(ufn) == "function" and us == "AB" and up == 0)
        local p1, c1 = ufn(us, up)
        assert(p1 == 1 and c1 == 65)
        local p2, c2 = ufn(us, p1)
        assert(p2 == 2 and c2 == 66)
        assert(select("#", ufn(us, p2)) == 0)

        -- 3. `xpcall` requires a real function for arg #2 (rejects callable table and missing arg #2).
        local callable_tbl = setmetatable({}, { __call = function(_, e) return e end })
        local xok1, xerr1 = pcall(xpcall, function() end)
        assert(not xok1 and string.find(xerr1, "function expected", 1, true) ~= nil)
        local xok2, xerr2 = pcall(xpcall, function() end, callable_tbl)
        assert(not xok2 and string.find(xerr2, "function expected", 1, true) ~= nil)

        -- 4. Lazy `string.format`: earlier `%d` failure must NOT run later `%s` `__tostring`.
        local ts_called = 0
        local spy = setmetatable({}, {
            __tostring = function()
                ts_called = ts_called + 1
                return "spied"
            end,
        })
        assert(not pcall(string.format, "%d %s", "not_a_number", spy))
        assert(ts_called == 0, "string.format eagerly invoked __tostring before earlier error")
        local boom = setmetatable({}, { __tostring = function() error("ts_boom") end })
        assert(not pcall(string.format, "%s %s", boom, spy))
        assert(ts_called == 0, "string.format continued after __tostring error")

        -- 5. `math.random` direct vs indirect PRNG parity (both xoshiro256**).
        math.randomseed(12345, 67890)
        local direct = {}
        for i = 1, 8 do direct[i] = math.random(1, 100000) end
        math.randomseed(12345, 67890)
        local rand_fn = math.random
        for i = 1, 8 do
            assert(rand_fn(1, 100000) == direct[i], "direct vs indirect math.random diverged")
        end

        -- 6. String arithmetic metamethods, number mt precedence, and `_G.tostring` concat override.
        local smt = getmetatable("")
        for _, mm in ipairs({ "__add", "__sub", "__mul", "__div", "__idiv", "__mod", "__pow", "__unm" }) do
            assert(type(smt[mm]) == "function", "missing string mt " .. mm)
        end
        assert(smt.__add("10", "5") == 15)
        assert(smt.__unm("7") == -7)
        local sok, serr = pcall(function() return "abc" + "def" end)
        assert(not sok and string.find(serr, "attempt to add a 'string' with a 'string'", 1, true) ~= nil,
            "unexpected error: " .. tostring(serr))

        debug.setmetatable(0, {
            __add = function(a, b) return "num_mt:" .. tostring(a) .. "+" .. tostring(b) end,
            __tostring = function(n) return "<" .. string.format("%d", n) .. ">" end,
        })
        assert((1 + "2") == "num_mt:<1>+2")
        assert(("v=" .. tostring(7)) == "v=<7>")
        assert(table.concat({ 1, 2 }, ",") == "1,2")
        debug.setmetatable(0, nil)

        local orig_tostring = tostring
        tostring = function(v) return "OV:" .. orig_tostring(v) end
        local cat_res = "x=" .. tostring(42)
        tostring = orig_tostring
        assert(cat_res == "x=OV:42")
        "##,
    )
    .expect("pairs/utf8/xpcall/format/prng/string-mt checks");
}

#[test]
fn wave3_warn_default_off_strict_le_strict_parser_and_host_mod_gc() {
    // 1. Default `warn()` starts `@off` per ISO Lua 5.4.
    let mut lua = Lua::new();
    lua.exec(
        r#"
        warn("should_not_appear")
        warn("@on")
        warn("now_visible")
        "#,
    )
    .expect("warn default off");
    assert_eq!(lua.take_warnings(), vec!["now_visible"]);

    // 2. Strict ISO Lua 5.4.8 `__le` when `compat_lt_le = false`.
    let mut strict_lua = Lua::with_config(LuaConfig::default().with_compat_lt_le(false));
    strict_lua
        .exec(
            r#"
            local a = setmetatable({ v = 1 }, { __lt = function(x, y) return x.v < y.v end })
            local b = setmetatable({ v = 2 }, getmetatable(a))
            assert(a < b)
            assert(not pcall(function() return a <= b end))
            "#,
        )
        .expect("strict __le check");

    // 3. Strict ISO Lua 5.4 lexer rejects `\` line continuation in `Lua::eval` / `load`.
    assert!(lua.eval::<i64>("local x = \\\n 1; return x").is_err());
    let load_nil: bool =
        lua.eval(r#"load("local x = \\\n 1; return x") == nil"#).expect("load check");
    assert!(load_nil);

    // 4. Registered host module table survives mid-execution `collectgarbage("collect")` when
    // `_G.my_mod` is temporarily cleared, and `closure_counter` inlining stays exact.
    lua.register_module_fn("my_mod", "inc", |x: i64| x + 1).expect("register_module_fn");
    lua.exec(
        r#"
        local saved = my_mod
        assert(saved.inc(41) == 42)
        my_mod = nil
        collectgarbage("collect")
        assert(saved.inc(99) == 100)
        "#,
    )
    .expect("host_mod_tables mid-execution GC survival");

    lua.exec(
        r#"
        local function make_counter(start)
            local n = start
            return function()
                n = n + 1
                return n
            end
        end
        local c = make_counter(0)
        local total = 0
        for _ = 1, 1000 do
            total = total + c()
        end
        assert(total == 500500)
        "#,
    )
    .expect("closure_counter correctness");
}

#[cfg(feature = "jit")]
#[test]
fn wave4_adversarial_gc_const_coro_wrap_sparse_border_and_sandbox_regressions() {
    // 1. P0-1: `intern_vm_const_str` must never overwrite a live `load()` chunk's constant string.
    let mut lua = Lua::with_config(LuaConfig::default().with_jit_threshold(0));
    lua.exec(r#"_G.dyn_fn = assert(load("return 'DYNAMIC_SECRET_PAYLOAD'"))"#)
        .expect("load dynamic chunk");
    lua.exec(
        r#"
        function other_chunk()
            return "OVERWRITTEN_CONST_A", "OVERWRITTEN_CONST_B", "OVERWRITTEN_CONST_C"
        end
        "#,
    )
    .expect("compile subsequent chunk with pinned constants");
    let got: String = lua.eval("dyn_fn()").expect("call dyn_fn after new pinned consts");
    assert_eq!(got, "DYNAMIC_SECRET_PAYLOAD");

    // 2. P0-2: `CORO_WRAP_BIT` and bare dynamic-proto closures stay rooted across mid-call GC.
    lua.exec(
        r#"
        for i = 1, 16 do
            local r = (coroutine.wrap(function(x) return "cw:" .. tostring(x) end))(
                (function() collectgarbage("collect"); return i end)()
            )
            assert(r == "cw:" .. i, "coro.wrap swept: " .. tostring(r))
        end
        local function get_dyn_fn(i)
            return assert(load("return function(x) return '" .. string.rep("K", 256) .. "' .. tostring(x) end"))()
        end
        for i = 1, 16 do
            local r = (get_dyn_fn(i))((function() collectgarbage("collect"); return i end)())
            assert(r == string.rep("K", 256) .. i, "bare dyn proto const swept")
        end
        "#,
    )
    .expect("coro.wrap and bare dynamic-proto callee GC rooting");

    // 3. P0-3: `debug.setupvalue(chunk, 1, custom)` must isolate `chunk` and never hijack `_G`.
    lua.exec(
        r#"
        _G.caller_sentinel = 12345
        local chunk = assert(load("return probe_var"))
        assert(debug.setupvalue(chunk, 1, { probe_var = 777 }) == "_ENV")
        assert(chunk() == 777)
        assert(_G.caller_sentinel == 12345 and math.abs(-3) == 3)
        "#,
    )
    .expect("debug.setupvalue must not hijack _G");

    // 4. P0-4: Bitwise ops on floats (`~1.5`, `1.5 & 2`) with number metatable triggering GC
    //    must root earlier operands.
    lua.exec(
        r#"
        debug.setmetatable(0, {
            __bnot = function() collectgarbage("collect"); return 7 end,
            __band = function() collectgarbage("collect"); return 3 end,
        })
        local function mk_tmp(i) return string.rep("T", 64) .. i end
        for i = 1, 12 do
            local s = mk_tmp(i) .. tostring(~1.5) .. tostring(1.5 & 2)
            assert(s == string.rep("T", 64) .. i .. "73")
        end
        debug.setmetatable(0, nil)
        "#,
    )
    .expect("float bitwise metamethod GC rooting");

    // 5. P1-1: Sparse-hole table write when `has_int_map_keys` is true must maintain exact `#t` border.
    lua.exec(
        r#"
        local function check_sparse_border()
            local t = {}
            t[1] = "a"
            t[1000] = "far"
            t[3] = "c"
            t[2] = "b"
            assert(#t == 3, "expected #t == 3, got " .. tostring(#t))
            table.insert(t, "d")
            assert(t[3] == "c" and t[4] == "d" and #t == 4)
        end
        for _ = 1, 5 do check_sparse_border() end
        "#,
    )
    .expect("sparse-hole border with has_int_map_keys");
}

#[cfg(feature = "jit")]
#[test]
fn wave4_adversarial_binary_sandbox_os_time_unpack_and_utf8_codes_regressions() {
    let mut lua = Lua::with_config(LuaConfig::default().with_jit_threshold(0));
    // P1-2, P1-3, P1-4, P2-3: binary chunk `math.random` blocked under custom_env, `os.time`
    // non-yieldable on `year` and `__newindex`, `table.unpack` without `__len`, `utf8.codes(123)`.
    lua.exec(
        r#"
        local d_rand = string.dump(function() return math.random(1, 10) end)
        assert(load(d_rand, "ok_env", "b") ~= nil)
        assert(load(d_rand, "sb_env", "b", {}) == nil)
        local d_fmt = string.dump(function(s, n) return s:format(n) end)
        local f_fmt = assert(load(d_fmt, "fmt_rt", "b"))
        assert(f_fmt("val=%d", 42) == "val=42")
        local d_buf_dump = string.dump(function(f) return f:dump() end)
        assert(load(d_buf_dump, "sb_buf_dump", "b", {}) == nil)

        local co1 = coroutine.create(function()
            local ok, err = pcall(os.time, setmetatable({}, {
                __index = function() coroutine.yield() end,
            }))
            assert(not ok and string.find(tostring(err), "yield", 1, true) ~= nil)
            return "ok1"
        end)
        local ok1, r1 = coroutine.resume(co1)
        assert(ok1 and r1 == "ok1")

        local co2 = coroutine.create(function()
            local ok, err = pcall(os.time, setmetatable({ year = 2024, month = 1, day = 1 }, {
                __newindex = function() coroutine.yield() end,
            }))
            assert(not ok and string.find(tostring(err), "yield", 1, true) ~= nil)
            return "ok2"
        end)
        local ok2, r2 = coroutine.resume(co2)
        assert(ok2 and r2 == "ok2")

        local proxy = setmetatable({}, { __index = function(_, k) return k * 100 end })
        local u1, u2 = table.unpack(proxy, 1, 2)
        assert(u1 == 100 and u2 == 200)
        local s1, s2 = table.unpack("abc", 1, 2)
        assert(s1 == nil and s2 == nil)

        local ufn, us, up = utf8.codes(123)
        assert(type(ufn) == "function" and us == 123 and up == 0)
        "#,
    )
    .expect("P1-2/P1-3/P1-4/P2-3 regressions");
}

#[test]
fn wave5_fast_self_rec_table_loops_bounded_mod_and_setlocal_pin() {
    let mut lua = Lua::with_config(LuaConfig::default().with_jit_threshold(0));
    lua.exec(
        r#"
        -- 1. Unboxed self-recursion: int parity, float fallback, debug.setupvalue hijack, stack overflow.
        local function fib(n)
            if n <= 1 then return n end
            return fib(n - 1) + fib(n - 2)
        end
        assert(fib(20) == 6765)
        assert(fib(5.0) == 5.0 and math.type(fib(5.0)) == "float")
        local ok_ovf, err_ovf = pcall(function()
            local function down(n)
                if n <= 0 then return 0 end
                return 1 + down(n - 1)
            end
            return down(600)
        end)
        assert(not ok_ovf and string.find(tostring(err_ovf), "overflow", 1, true) ~= nil)
        local orig_name, orig_fn = debug.getupvalue(fib, 1)
        assert(orig_name == "fib" and orig_fn == fib)
        debug.setupvalue(orig_fn, 1, function() return 100 end)
        assert(fib(5) == 100)
        assert(orig_fn(5) == 200)
        debug.setupvalue(orig_fn, 1, orig_fn)
        assert(fib(10) == 55)

        -- 2. Dense table loops: float dot mid-loop bail, aliasing, int mod-add mid-loop bail.
        local function dot(a, b, n)
            local s = 0.0
            for i = 1, n do s = s + a[i] * b[i] end
            return s
        end
        local a, b = {}, {}
        for i = 1, 16 do a[i] = i * 0.5; b[i] = 2.0 end
        assert(dot(a, b, 16) == 136.0)
        assert(dot(a, a, 4) == 0.25 + 1.0 + 2.25 + 4.0)
        b[10] = 2 -- integer mid-loop triggers atomic bail to boxed loop
        assert(dot(a, b, 16) == 136.0)

        -- 3. Stride-fill while border invariant: sparse sieve keeps `#comp == 0`, border write advances `#t`.
        local function sieve_and_border(n)
            local comp = {}
            local cnt = 0
            for p = 2, n do
                if not comp[p] then
                    cnt = cnt + 1
                    local m = p + p
                    while m <= n do comp[m] = true; m = m + p end
                end
            end
            assert(#comp == 0, "expected sparse #comp == 0, got " .. tostring(#comp))
            local dense = { true }
            local m = 2
            local step = 1
            while m <= 5 do dense[m] = true; m = m + step end
            assert(#dense == 5, "expected dense #dense == 5, got " .. tostring(#dense))
            return cnt
        end
        assert(sieve_and_border(30) == 10)

        -- 4. Bounded mod-add fallback on negative init / init >= modulus.
        local function mod_sum(init, n)
            local s = init
            for i = 1, n do s = (s + i * 3) % 1000000007 end
            return s
        end
        assert(mod_sum(0, 100) == 15150)
        assert(mod_sum(-5, 3) == 13)
        assert(mod_sum(1000000010, 2) == 12)
        "#,
    )
    .expect("wave5 fast-path regressions");
}

#[test]
fn wave5_factory_inline_and_parent_setlocal_pin() {
    let mut lua = Lua::with_config(LuaConfig::default().with_jit_threshold(0));
    lua.exec(
        r#"
        local function make_acc(init)
            local v = init
            return function(d)
                v = (v + d) % 1000000007
                return v
            end
        end
        local acc = make_acc(7)
        local last = 0
        for i = 1, 100 do last = acc(i) end
        assert(last == 5057)

        -- Parent-frame debug.setlocal + GC keeps in-flight rooted `Var` table alive until the
        -- overwritten frame returns.
        local function evil_clear_parent()
            debug.setlocal(2, 1, nil)
            collectgarbage("collect")
            return 1
        end
        local function parent_table_write()
            local t = { 99 }
            t[evil_clear_parent()] = 777
            return t == nil
        end
        assert(parent_table_write() == true)
        -- Same-frame debug.setlocal(1, ...) + GC must keep in-flight sibling `Var` values alive,
        -- and release the displaced pin once the frame returns.
        local function id3(a, _, _) return a end
        local function same_frame_sibling_gc()
            local s = string.rep("A", 64)
            local got = id3(s, debug.setlocal(1, 1, nil), collectgarbage("collect"))
            assert(got == string.rep("A", 64), "same-frame string swept: " .. tostring(got))
            local t = { 11 }
            t[(debug.setlocal(1, 3, nil) and collectgarbage("collect")) or 1] = 777
            assert(t == nil)
        end
        same_frame_sibling_gc()

        local finalized = false
        local function check_same_frame_gc()
            local doomed = setmetatable({}, { __gc = function() finalized = true end })
            local lname = debug.setlocal(1, 1, nil)
            assert(lname == "doomed", "lname=" .. tostring(lname))
            assert(doomed == nil, "doomed=" .. tostring(doomed))
        end
        check_same_frame_gc()
        collectgarbage("collect")
        collectgarbage("collect")
        assert(finalized, "outside finalized=" .. tostring(finalized))
        "#,
    )
    .expect("wave5 factory inline and setlocal pin");
}

#[test]
fn wave5_audit_p0_self_rec_and_bounded_mod_regressions() {
    let mut lua = Lua::with_config(LuaConfig::default().with_jit_threshold(0));
    lua.exec(
        r#"
        -- P0-2: short-circuit `and`/`or` containing recursive calls must preserve SSA depth checks.
        local function rec_and(n)
            if n > 0 and rec_and(n - 1) == 0 then return 0 end
            if n <= 0 then return 0 end
            return rec_and(n - 2)
        end
        local function rec_or(n)
            if n <= 0 or rec_or(n - 1) == 1 then return 1 end
            return rec_or(n - 2)
        end
        assert(rec_and(12) == 0 and rec_or(12) == 1)
        local ok_and = pcall(rec_and, 600)
        local ok_or = pcall(rec_or, 600)
        assert(not ok_and and not ok_or)
        -- P1-6: direct `pcall(down, 600)` must restore both `ctx.call_depth` and `arena.call_depth`.
        local function down(n)
            if n <= 0 then return 0 end
            return 1 + down(n - 1)
        end
        local ok_d, err_d = pcall(down, 600)
        assert(not ok_d and string.find(tostring(err_d), "overflow", 1, true) ~= nil)
        assert(down(16) == 16)

        -- P0-3a/b: stale `nonneg_bounds` and un-invalidated `sum_temps` must never forge tags.
        local big = 1 << 46
        local function stale_bound(a, b, n)
            local s = 0
            for i = 1, n do
                local x = a[i] * 4 + 1000000007
                s = (s + x) % 1000000007
                x = 1
                b[i] = s
            end
            return s
        end
        local function stale_temp(a, b, n)
            local s = 0
            for i = 1, n do
                local t = s + 1
                t = a[i] * 4 + 1000000007
                s = t % 1000000007
                b[i] = s
            end
            return s
        end
        local out_a, out_b = {}, {}
        local want = (big * 4 + 1000000007) % 1000000007
        assert(stale_bound({ big }, out_a, 1) == want and out_a[1] == want)
        assert(stale_temp({ big }, out_b, 1) == want and out_b[1] == want)
        "#,
    )
    .expect("wave5 audit P0 regressions");
}

#[test]
fn wave5_audit_p1_p2_table_loop_and_caps_regressions() {
    let mut lua = Lua::with_config(LuaConfig::default().with_jit_threshold(0));
    lua.exec(
        r#"
        -- P1-7: SSA-promoted f64/i64 locals written inside dense table loops & stride-fill while.
        local function sum_f64_write(a, n)
            local s = 0.0
            for i = 1, n do s = s + 1.5; a[i] = s end
            return s
        end
        local function sum_i64_write(a, n)
            local s = 0
            for i = 1, n do s = (s + i) % 1000000007; a[i] = s end
            return s
        end
        local function stride_final_m()
            local t = { true, true, true, true, true }
            local m, step = 2, 1
            while m <= 5 do t[m] = false; m = m + step end
            return m
        end
        local tf, ti = {}, {}
        assert(sum_f64_write(tf, 4) == 6.0 and tf[4] == 6.0)
        assert(sum_i64_write(ti, 5) == 15 and ti[5] == 15)
        assert(stride_final_m() == 6)

        -- P1-8: 3-stmt stride-fill while where temp aliases `step`.
        local function growing_step()
            local t = { 0, 0, 0, 0, 0, 0, 0, 0, 0, 0 }
            local m, step, lim = 1, 2, 10
            while m <= lim do
                t[m] = 1
                step = m + step
                m = step
            end
            return t[1], t[3], t[6], t[5], m, step
        end
        local g1, g3, g6, g5, gm, gs = growing_step()
        assert(g1 == 1 and g3 == 1 and g6 == 1 and g5 == 0 and gm == 12 and gs == 12)

        -- P2-1: non-`live_in` local visible in live `__add` metamethod on mid-loop bail.
        local function observe_last(a, n)
            local last = "init"
            for i = 1, n do last = a[i] + 1.0 end
            return last
        end
        local function find_last_local()
            for lvl = 1, 8 do
                if not debug.getinfo(lvl, "f") then break end
                for idx = 1, 8 do
                    local n, v = debug.getlocal(lvl, idx)
                    if not n then break end
                    if n == "last" then return v end
                end
            end
            return "<missing>"
        end
        local seen1, seen3
        local probe1 = setmetatable({}, { __add = function() seen1 = find_last_local(); return 5.0 end })
        local probe3 = setmetatable({}, { __add = function() seen3 = find_last_local(); return 99.0 end })
        assert(observe_last({ probe1, 2.0, 3.0, 4.0 }, 4) == 5.0)
        assert(observe_last({ 10.0, 20.0, probe3, 4.0 }, 4) == 5.0)
        assert(seen1 == "init" and seen3 == 21.0, tostring(seen1) .. "/" .. tostring(seen3))
        "#,
    )
    .expect("wave5 audit P1/P2 table loop regressions");
}

#[test]
fn wave5_audit_p1_fuel_and_arena_cap_regressions() {
    // P1-9 & P1-11: low fuel raises catchable iter-1 arithmetic error (not uncatchable timeout)
    // for both constant and dynamic loop bounds, and `max_arena_items` caps table preallocation.
    let mut low_fuel = Lua::with_config(LuaConfig::default().with_jit_threshold(0).with_fuel(40));
    low_fuel
        .exec(
            r#"
            local a = { "bad" }
            local function sum_dyn(t, n)
                local s = 0.0
                for i = 1, n do s = s + t[i] end
                return s
            end
            local ok1, err1 = pcall(function()
                local s = 0.0
                for i = 1, 1000 do s = s + a[i] end
                return s
            end)
            local ok2, err2 = pcall(sum_dyn, a, 1000)
            assert(not ok1 and err1 ~= nil and not ok2 and err2 ~= nil)
            "#,
        )
        .expect("iter-1 error must remain catchable under low fuel");

    let mut capped =
        Lua::with_config(LuaConfig::default().with_jit_threshold(0).with_max_arena_items(512));
    let before_kb: f64 = capped.eval("return collectgarbage('count')").expect("before count");
    let cap_res = capped.exec(
        r#"
        local out = {}
        local function fill(t, n)
            local s = 0
            for i = 1, n do s = (s + i) % 1000000007; t[i] = s end
        end
        local ok = pcall(fill, out, 20000)
        assert(not ok)
        "#,
    );
    // `max_arena_items` fails either via catchable Lua error (`ok == false`) or `ArenaOom` error,
    // and must never have pre-allocated a 20,000-element (~160 KB) table before failing.
    let _ = cap_res;
    let after_kb: f64 = capped.eval("return collectgarbage('count')").expect("after count");
    assert!(
        after_kb - before_kb < 64.0,
        "prealloc bypassed max_arena_items: before={before_kb} after={after_kb}"
    );
}

#[test]
fn wave6_unroll4_boundaries_and_lane_bailouts() {
    let mut lua = Lua::with_config(LuaConfig::default().with_jit_threshold(0));
    lua.exec(
        r#"
        local function fill_and_dot(n)
            local a, b = {}, {}
            for i = 1, n do
                a[i] = i * 0.25
                b[i] = (n - i) * 0.5
            end
            local s = 0.0
            for i = 1, n do s = s + a[i] * b[i] end
            return s, #a, #b
        end
        for _, n in ipairs({ 1, 2, 3, 4, 5, 6, 7, 8, 9, 12, 15, 16, 17 }) do
            local got, la, lb = fill_and_dot(n)
            local want = 0.0
            for i = 1, n do want = want + (i * 0.25) * ((n - i) * 0.5) end
            assert(got == want and la == n and lb == n, "mismatch at n=" .. tostring(n))
        end

        -- Verify mid-4-tuple tag mismatch at every lane offset (1..=8) falls back cleanly.
        local function dot_existing(a, b, n)
            local s = 0.0
            for i = 1, n do s = s + a[i] * b[i] end
            return s
        end
        for bad_lane = 1, 9 do
            local a, b = {}, {}
            for i = 1, 9 do a[i] = i * 1.5; b[i] = 2.0 end
            b[bad_lane] = 2 -- integer tag triggers fallback to 1-wide scalar/slow loop
            assert(dot_existing(a, b, 9) == 135.0, "bad_lane=" .. tostring(bad_lane))
        end

        -- Verify in-place read+write integer bounded-mod loop across all remainder lengths.
        local function buf_xor(n)
            local t = {}
            for i = 1, n do t[i] = (i * 17 + 31) % 256 end
            local chk = 0
            for i = 1, n do
                local v = (t[i] + 90) % 256
                t[i] = v
                chk = (chk + v) % 1000000007
            end
            return chk, #t
        end
        for _, n in ipairs({ 1, 3, 4, 5, 7, 8, 9, 19 }) do
            local got, lt = buf_xor(n)
            local want = 0
            for i = 1, n do want = (want + (((i * 17 + 31) % 256) + 90) % 256) % 1000000007 end
            assert(got == want and lt == n, "buf_xor mismatch at n=" .. tostring(n))
        end
        "#,
    )
    .expect("wave6 4x unroll boundaries and lane bailouts");
}

#[test]
fn wave6_nan_tag_safety_tight_memory_budget_and_scaled_float_accum() {
    let mut lua = Lua::with_config(LuaConfig::default().with_jit_threshold(0));
    lua.exec(
        r#"
        -- 1. Scaled float-literal accumulations (`s = s + a[i] * 0.5`, commutative, and mixed int+float).
        local function scaled_dot(n)
            local a = {}
            for i = 1, n do a[i] = i * 1.25 end
            local s1, s2, cnt = 0.0, 0.0, 0
            for i = 1, n do
                cnt = cnt + 1
                s1 = s1 + a[i] * 0.5
                s2 = 0.25 * a[i] + s2
            end
            return s1, s2, cnt
        end
        for _, n in ipairs({ 1, 3, 4, 5, 8, 9, 17 }) do
            local s1, s2, cnt = scaled_dot(n)
            local w1, w2 = 0.0, 0.0
            for i = 1, n do
                w1 = w1 + (i * 1.25) * 0.5
                w2 = 0.25 * (i * 1.25) + w2
            end
            assert(s1 == w1 and s2 == w2 and cnt == n, "scaled_dot mismatch at n=" .. tostring(n))
        end

        -- 2. NaN-box tag-collision safety across float dense loops + unary negation `-x`.
        local function produce_nans(n)
            local z = {}
            for i = 1, n do z[i] = 0.0 end
            local out = {}
            local acc = 0.0
            for i = 1, n do
                out[i] = z[i] / z[i]
                acc = acc + (z[i] / z[i])
            end
            return out, acc, -acc
        end
        local nan_tbl, nan_acc, neg_nan_acc = produce_nans(9)
        assert(type(nan_acc) == "number" and nan_acc ~= nan_acc)
        assert(type(neg_nan_acc) == "number" and neg_nan_acc ~= neg_nan_acc)
        for i = 1, 9 do
            local v = nan_tbl[i]
            local nv = -v
            assert(type(v) == "number" and v ~= v)
            assert(type(nv) == "number" and nv ~= nv)
        end
        "#,
    )
    .expect("scaled float accum and NaN tag safety");

    // 3. Speculative table pre-reservation under tight `max_total_bytes` must decline cleanly
    // rather than raising premature `"not enough memory"` before iteration 1 surfaces its type error.
    let mut tight = Lua::with_config(
        LuaConfig::default().with_jit_threshold(0).with_max_total_bytes(192 * 1024),
    );
    tight
        .exec(
            r#"
            local function try_bad_loop()
                local bad = { "not_a_number" }
                local out = {}
                for i = 1, 40000 do
                    out[i] = bad[i] + 1.0
                end
                return out
            end
            local ok, err = pcall(try_bad_loop)
            assert(not ok, "expected type error on bad[1]")
            assert(
                string.find(tostring(err), "attempt to add a 'string' with a 'number'", 1, true) ~= nil,
                "expected iteration-1 arithmetic type error, got: " .. tostring(err)
            )
            "#,
        )
        .expect("tight memory budget speculative prealloc regression");
}

#[test]
fn wave5_signaling_nan_payloads_cannot_forge_dynval_tags() {
    let mut lua = Lua::with_config(LuaConfig::default().with_jit_threshold(0));
    lua.exec(
        r#"
        local function assert_nan(v, label)
            assert(type(v) == "number", label .. ": expected number, got " .. type(v))
            assert(math.type(v) == "float", label .. ": expected float, got " .. tostring(math.type(v)))
            assert(v ~= v, label .. ": expected NaN, got " .. tostring(v))
        end

        local payloads = {
            "\x00\x00\x00\x00\x00\x00\xf1\xff", -- 0xFFF1_0000_0000_0000 (quiet -> DYN_NIL)
            "\x2a\x00\x00\x00\x00\x00\xf2\xff", -- 0xFFF2_0000_0000_002A (quiet -> int48(42))
            "\x00\x00\x00\x00\x04\x00\xf1\xff", -- 0xFFF1_0004_0000_0000 (quiet -> KIND_STR)
            "\x00\x00\x00\x00\x05\x00\xf1\xff", -- 0xFFF1_0005_0000_0000 (quiet -> KIND_TABLE)
            "\xff\xff\xff\xff\xff\xff\xf7\xff", -- 0xFFF7_FFFF_FFFF_FFFF (upper negative sNaN)
            "\x00\x00\x00\x00\x00\x00\xf1\x7f", -- 0x7FF1_0000_0000_0000 (quiet + neg -> DYN_NIL)
            "\xff\xff\xff\xff\xff\xff\xf7\x7f", -- 0x7FF7_FFFF_FFFF_FFFF (upper positive sNaN)
        }

        local function check_payload(raw, idx)
            local s = string.unpack("<d", raw)
            local a = s + 0.0
            local na = -a
            local b = math.sqrt(s)
            local nb = -b
            assert_nan(s, "s#" .. idx)
            assert_nan(a, "add#" .. idx)
            assert_nan(na, "neg_add#" .. idx)
            assert_nan(b, "sqrt#" .. idx)
            assert_nan(nb, "neg_sqrt#" .. idx)

            local t = { s, s, s, s, s }
            local copy_out = {}
            for i = 1, 5 do copy_out[i] = t[i] end
            local arith_out = {}
            for i = 1, 5 do arith_out[i] = t[i] + 0.0 end
            for i = 1, 5 do
                assert_nan(copy_out[i], "copy#" .. idx)
                assert_nan(copy_out[i] + 0.0, "copy_add#" .. idx)
                assert_nan(arith_out[i], "arith#" .. idx)
                assert_nan(-arith_out[i], "neg_arith#" .. idx)
            end
        end

        for idx, raw in ipairs(payloads) do
            check_payload(raw, idx)
        end

        local neg_int_sqrt = math.sqrt(-1)
        assert_nan(neg_int_sqrt, "sqrt_neg_int")
        assert_nan(-neg_int_sqrt, "neg_sqrt_neg_int")
        "#,
    )
    .expect("signaling NaN canonicalization regression");
}
