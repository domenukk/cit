//! Wave C1 Red-Before-Green verification suite for core Lua 5.4 semantics:
//! 1. Exact 0-return ABI (`select('#', ...)`, `table.pack`, `pcall`, `xpcall`, `{ f() }`, `coroutine.resume`).
//! 2. Proper tail calls (`return f(...)`), raised call/coro/arena ceilings, iterator slot recycling,
//!    and zero silent string truncations (explicit `"resulting string too large"` errors).
//! 3. Lexical `_ENV`, mutable per-VM `_G`/stdlib tables, runtime `require` + `package.*`, and `load()`.
//! 4. 32-capture Lua 5.4 pattern engine, strict malformed pattern errors, and `string.gsub` validation.

use cit_lua::{Lua, LuaConfig};
#[cfg(feature = "jit")]
use cit_lua::{LuaError, LuaMultiValue};

#[cfg(feature = "jit")]
#[test]
fn pillar1_exact_zero_return_abi_jit_and_interp() {
    for jit_threshold in [0_u32, 100_u32] {
        let mut lua = Lua::with_config(LuaConfig::default().with_jit_threshold(jit_threshold));
        let ok: bool = lua
            .eval(
                r##"
                local function empty_fallthrough() end
                local function empty_return() return end
                local function one_nil() return nil end
                local function pass(...) return ... end
                local function count_args(...) return select("#", ...) end
                local function prefix_empty() return 10, empty_fallthrough() end
                local function prefix2_empty() return 10, 20, empty_return() end
                local function prefix_nil() return 10, one_nil() end

                assert(select("#", empty_fallthrough()) == 0, "empty fallthrough select #")
                assert(select("#", empty_return()) == 0, "empty return select #")
                assert(select("#", one_nil()) == 1, "one nil select #")
                assert(select("#", (empty_fallthrough())) == 1, "parens adjust to 1")
                assert(select("#", pass()) == 0, "vararg 0 pass")
                assert(select("#", pass(nil)) == 1, "vararg 1 nil pass")

                local p0 = table.pack(empty_fallthrough())
                assert(p0.n == 0, "table.pack empty n == 0")
                local p1 = table.pack(one_nil())
                assert(p1.n == 1, "table.pack nil n == 1")

                assert(select("#", pcall(empty_fallthrough)) == 1, "pcall empty returns 1 val")
                assert(select("#", pcall(one_nil)) == 2, "pcall nil returns 2 vals")
                assert(select("#", xpcall(empty_return, tostring)) == 1, "xpcall empty returns 1 val")
                assert(select("#", xpcall(one_nil, tostring)) == 2, "xpcall nil returns 2 vals")

                local t0 = { empty_fallthrough() }
                assert(#t0 == 0, "{ empty() } len 0")
                local t1 = { 1, empty_return() }
                assert(#t1 == 1 and t1[1] == 1 and t1[2] == nil, "{ 1, empty() } len 1")

                assert(count_args(empty_fallthrough()) == 0, "f(empty()) passes 0 args")
                assert(count_args(one_nil()) == 1, "f(one_nil()) passes 1 arg")
                assert(count_args(1, empty_return()) == 1, "f(1, empty()) passes 1 arg")

                assert(select("#", prefix_empty()) == 1 and prefix_empty() == 10, "return 10, empty()")
                assert(select("#", prefix2_empty()) == 2, "return 10, 20, empty()")
                assert(select("#", prefix_nil()) == 2, "return 10, one_nil()")

                assert(select("#", table.unpack({})) == 0, "table.unpack empty")
                assert(select("#", string.byte("")) == 0, "string.byte empty")
                assert(select("#", select(5, "a", "b")) == 0, "select oob")
                assert(select("#", print()) == 0, "print returns 0 vals")

                local co_empty = coroutine.create(function() end)
                assert(select("#", coroutine.resume(co_empty)) == 1, "coroutine.resume empty == (true)")
                local co_nil = coroutine.create(function() return nil end)
                assert(select("#", coroutine.resume(co_nil)) == 2, "coroutine.resume nil == (true, nil)")
                local co_yield0 = coroutine.create(function()
                    local n = select("#", coroutine.yield())
                    return n
                end)
                assert(select("#", coroutine.resume(co_yield0)) == 1, "yield 0 vals")
                local ok_y, n_resumed = coroutine.resume(co_yield0)
                assert(ok_y and n_resumed == 0, "resume 0 args -> yield returns 0 vals")

                return true
                "##,
            )
            .unwrap_or_else(|e| panic!("0-return ABI failed (jit_threshold={jit_threshold}): {e}"));
        assert!(ok);

        let mv0: LuaMultiValue = lua.eval("return (function() end)()").expect("eval 0 returns");
        assert_eq!(mv0.len(), 0, "LuaMultiValue must report 0 returns");
        let mv1: LuaMultiValue =
            lua.eval("return (function() return nil end)()").expect("eval nil");
        assert_eq!(mv1.len(), 1, "LuaMultiValue must report 1 nil return");
    }
}

#[cfg(feature = "jit")]
#[test]
fn pillar2_proper_tail_calls_depth_coro_stack_and_iter_recycling() {
    for jit_threshold in [0_u32, 100_u32] {
        let mut lua = Lua::with_config(
            LuaConfig::default().with_fuel(2_000_000).with_jit_threshold(jit_threshold),
        );
        // Direct 50,000-deep tail recursion + 50,000-deep mutual tail recursion + >3-arg tail call.
        let (direct, mut_even, multi_arg, close_log): (i64, bool, i64, String) = lua
            .eval(
                r#"
                local function countdown(n)
                    if n == 0 then return 42 end
                    return countdown(n - 1)
                end

                local is_even, is_odd
                function is_even(n)
                    if n == 0 then return true end
                    return is_odd(n - 1)
                end
                function is_odd(n)
                    if n == 0 then return false end
                    return is_even(n - 1)
                end

                local function sum_tail(n, acc, a, b, c)
                    if n == 0 then return acc + a + b + c end
                    return sum_tail(n - 1, acc + 1, a, b, c)
                end

                -- Active <close> disables PTC and runs __close after callee returns.
                local log = {}
                local function inner_val()
                    log[#log + 1] = "inner"
                    return 7
                end
                local function with_close()
                    local g <close> = setmetatable({}, {
                        __close = function() log[#log + 1] = "closed" end
                    })
                    return inner_val()
                end
                assert(with_close() == 7)

                return countdown(50000), is_even(50000), sum_tail(50000, 0, 10, 20, 30), table.concat(log, ",")
                "#,
            )
            .unwrap_or_else(|e| panic!("PTC failed (jit_threshold={jit_threshold}): {e}"));
        assert_eq!((direct, mut_even, multi_arg), (42, true, 50_060));
        assert_eq!(close_log, "inner,closed");

        // Infinite tail recursion terminates cleanly on fuel exhaustion, NOT stack overflow.
        let inf_res =
            lua.eval_with_fuel::<i64>("local function inf() return inf() end; return inf()", 5_000);
        assert!(
            matches!(inf_res, Err(LuaError::Timeout { max_fuel: 5_000 })),
            "infinite tail recursion must hit Timeout, got {inf_res:?}"
        );

        // Non-tail recursion up to depth 200 succeeds (> old 64 cap!), including inside a coroutine.
        let (deep_main, deep_coro): (i64, i64) = lua
            .eval(
                r#"
                local function sum_nontail(n)
                    if n == 0 then return 0 end
                    return n + sum_nontail(n - 1)
                end
                local co = coroutine.create(function()
                    return sum_nontail(180)
                end)
                local ok, cv = coroutine.resume(co)
                assert(ok)
                return sum_nontail(200), cv
                "#,
            )
            .expect("depth 200 non-tail recursion");
        assert_eq!((deep_main, deep_coro), (200 * 201 / 2, 180 * 181 / 2));

        // 100,000-iteration pairs(t) loop (both full and early break) recycles iterator slots with zero OOM.
        let (full_sum, break_sum): (i64, i64) = lua
            .eval_with_fuel(
                r#"
                local t = { a = 1, b = 2 }
                local s1 = 0
                for i = 1, 100000 do
                    for _, v in pairs(t) do
                        s1 = s1 + v
                    end
                end
                local s2 = 0
                for i = 1, 100000 do
                    for _, v in pairs(t) do
                        s2 = s2 + v
                        break
                    end
                end
                return s1, s2
                "#,
                5_000_000,
            )
            .expect("100k pairs loops must recycle iterator slots without OOM");
        assert_eq!(full_sum, 300_000);
        assert!(break_sum >= 100_000);
    }
}

#[test]
fn pillar2_large_strings_zero_silent_truncation_and_explicit_limit_errors() {
    let mut lua = Lua::with_config(LuaConfig::default().with_fuel(2_000_000));
    let lens: (i64, i64, i64, i64, i64, i64) = lua
        .eval(
            r#"
            -- 1. string.rep > 1 MiB
            local big_rep = string.rep("abcd", 300000) -- 1,200,000 bytes
            -- 2. table.concat > 1 MiB
            local parts = {}
            local chunk = string.rep("X", 10000)
            for i = 1, 120 do parts[i] = chunk end
            local big_concat = table.concat(parts, "") -- 1,200,000 bytes
            -- 3. string.format > 1 MiB
            local big_fmt = string.format("%s|%s", big_rep, "END") -- 1,200,004 bytes
            -- 4. string.gsub > 1 MiB (both plain/pattern string and function replacement)
            local big_gsub = string.gsub(string.rep("a", 600000), "a", "XY") -- 1,200,000 bytes
            -- 5. string.pack > 1 MiB
            local big_pack = string.pack("s4", big_rep) -- 1,200,004 bytes
            -- 6. `..` operator > 1 MiB (both direct and loop builder)
            local big_dotdot = big_rep .. "!"
            return #big_rep, #big_concat, #big_fmt, #big_gsub, #big_pack, #big_dotdot
            "#,
        )
        .expect("> 1 MiB strings across all string ops");
    assert_eq!(lens, (1_200_000, 1_200_000, 1_200_004, 1_200_000, 1_200_004, 1_200_001));

    // Exceeding configured max_string_bytes MUST raise an explicit runtime error, NEVER truncate!
    let mut tight = Lua::with_config(LuaConfig::default().with_max_string_bytes(1024));
    let all_err: bool = tight
        .eval(
            r#"
            local half = string.rep("A", 600)
            local ok_rep, e_rep = pcall(string.rep, "A", 2000)
            local ok_cat, e_cat = pcall(table.concat, { half, half })
            local ok_fmt, e_fmt = pcall(string.format, "%s%s", half, half)
            local ok_gsub, e_gsub = pcall(string.gsub, half, "A", "BB")
            local ok_gsub_fn, e_gsub_fn = pcall(string.gsub, half, "A", function() return "BB" end)
            local ok_pack, e_pack = pcall(string.pack, "c2000", "x")
            local ok_dd, e_dd = pcall(function() return half .. half end)
            local ok_loop, e_loop = pcall(function()
                local s = ""
                for i = 1, 200 do s = s .. "0123456789" end
                return s
            end)
            assert(not ok_rep and not ok_cat and not ok_fmt and not ok_gsub)
            assert(not ok_gsub_fn and not ok_pack and not ok_dd and not ok_loop)
            for _, msg in ipairs({ e_rep, e_cat, e_fmt, e_gsub, e_gsub_fn, e_pack, e_dd, e_loop }) do
                assert(
                    string.find(msg, "too large", 1, true) or string.find(msg, "memory", 1, true),
                    "expected explicit size/memory error, got: " .. tostring(msg)
                )
            end
            return true
            "#,
        )
        .expect("max_string_bytes errors");
    assert!(all_err);
}

#[test]
fn pillar3_lexical_env_and_mutable_stdlib_jit_and_interp() {
    for jit_threshold in [0_u32, 100_u32] {
        let mut lua = Lua::with_config(LuaConfig::default().with_jit_threshold(jit_threshold));
        let env_ok: bool = lua
            .eval(
                r#"
                -- Identity equality for globals & stdlib functions.
                assert(print == _G.print, "print == _G.print")
                assert(tostring == _G.tostring, "tostring == _G.tostring")
                assert(math == _G.math, "math == _G.math")
                assert(string.sub == _G.string.sub, "string.sub == _G.string.sub")

                -- Local _ENV shadowing + closure capture + parameter _ENV.
                local function test_local_env()
                    local _ENV = { x = 42, y = 0 }
                    local function read_x() return x end
                    y = x + 8
                    return read_x(), y
                end
                local rx, ry = test_local_env()
                assert(rx == 42 and ry == 50)

                local function with_param_env(_ENV)
                    return a * b
                end
                assert(with_param_env({ a = 6, b = 7 }) == 42)

                -- Reassigning global `print`, `math.abs`, `type`, `tonumber`, `ipairs` redirects calls!
                local captured = {}
                local orig_print = print
                local function helper_printer(msg)
                    print("H:" .. msg)
                end
                print = function(x) captured[#captured + 1] = x end
                print("direct")
                helper_printer("via_fn")
                print = orig_print
                assert(captured[1] == "direct" and captured[2] == "H:via_fn")

                local orig_abs = math.abs
                local function call_abs(v) return math.abs(v) end
                math.abs = function(v) return orig_abs(v) + 100 end
                assert(call_abs(-5) == 105)
                math.abs = orig_abs

                local orig_type = type
                local function is_num(v) return type(v) == "custom_num" end
                type = function() return "custom_num" end
                assert(is_num(1))
                type = orig_type

                -- Mutable per-VM stdlib tables (`table`, `math`, `string`).
                table.my_custom_add = function(a, b) return a + b end
                assert(table.my_custom_add(19, 23) == 42)
                math.tau = math.pi * 2
                assert(math.tau > 6.28 and math.tau < 6.29)
                return true
                "#,
            )
            .expect("lexical _ENV and mutable stdlib");
        assert!(env_ok);

        // Custom host module tables remain read-only in Lua VM.
        lua.register_module_fn("hostmod", "ping", |(): ()| 7_i64).expect("register hostmod");
        let ro_ok: bool = lua
            .eval("return hostmod.ping() == 7 and not pcall(function() hostmod.ping = nil end)")
            .expect("hostmod remains read-only");
        assert!(ro_ok);
    }
}

#[test]
fn pillar3_runtime_require_package_and_sandbox() {
    let mut lua = Lua::new();
    let tmp_dir = std::env::temp_dir().join(format!("cit_lua_c1_mods_{}", std::process::id()));
    let outside_file =
        std::env::temp_dir().join(format!("cit_lua_c1_secret_{}.lua", std::process::id()));
    let _ = std::fs::remove_dir_all(&tmp_dir);
    std::fs::create_dir_all(tmp_dir.join("pl")).expect("create pl dir");
    std::fs::create_dir_all(tmp_dir.join("pkg")).expect("create pkg dir");
    std::fs::write(&outside_file, "return { leaked = true }").expect("write outside file");
    #[cfg(unix)]
    {
        let _ = std::os::unix::fs::symlink(&outside_file, tmp_dir.join("escape.lua"));
    }
    std::fs::write(
        tmp_dir.join("pl").join("tablex.lua"),
        r#"
        local function helper(v) return v * 10 end
        local M = {}
        function M:scale(x) return helper(x) + self.bias end
        M.bias = 5
        return M
        "#,
    )
    .expect("write pl/tablex.lua");
    std::fs::write(
        tmp_dir.join("pkg").join("init.lua"),
        "local function helper(v) return v + 1 end\nreturn { bump = helper }\n",
    )
    .expect("write pkg/init.lua");
    lua.set_module_dir(&tmp_dir);
    lua.add_module(
        "mem.alpha",
        "local function helper() return 'from_alpha' end\nreturn { tag = helper }",
    );
    lua.add_module(
        "mem.beta",
        "local function helper() return 'from_beta' end\nreturn { tag = helper }",
    );

    let req_ok: bool = lua
        .eval(
            r#"
            assert(type(package) == "table" and type(package.loaded) == "table")
            assert(type(package.preload) == "table" and type(package.searchers) == "table")
            assert(type(package.path) == "string" and type(package.config) == "string")
            assert(package.loaded.string == string and package.loaded.math == math)

            -- Dotted filesystem module with method call + isolated local helper().
            local tx = require("pl.tablex")
            assert(tx:scale(4) == 45)
            assert(require("pl.tablex") == tx, "package.loaded caches module")

            -- init.lua + duplicate `local function helper()` across modules!
            local pkg = require("pkg")
            assert(pkg.bump(41) == 42)
            local a = require("mem.alpha")
            local b = require("mem.beta")
            assert(a.tag() == "from_alpha" and b.tag() == "from_beta")

            -- package.preload
            package.preload["pre.mod"] = function(name) return { loaded_name = name } end
            local pm = require("pre.mod")
            assert(pm.loaded_name == "pre.mod")

            -- pcall(require, "missing"), path traversal, and symlink escape rejection.
            local ok_miss, err_miss = pcall(require, "nonexistent.mod")
            assert(not ok_miss and string.find(err_miss, "not found", 1, true))
            assert(not pcall(require, "../etc/passwd"))
            assert(not pcall(require, "escape"))

            -- package.searchpath
            local sp = package.searchpath("pl.tablex", package.path)
            assert(type(sp) == "string" and string.find(sp, "tablex.lua", 1, true))
            local sp_nil, sp_err = package.searchpath("nope.missing", package.path)
            assert(sp_nil == nil and type(sp_err) == "string")
            return true
            "#,
        )
        .expect("runtime require and package.*");
    assert!(req_ok);
    let _ = std::fs::remove_dir_all(&tmp_dir);
    let _ = std::fs::remove_file(&outside_file);
}

#[test]
fn pillar3_runtime_load_and_custom_env() {
    let mut lua = Lua::new();
    let load_ok: bool = lua
        .eval(
            r#"
            local f1 = assert(load("return x + 1", "=custom", "t", { x = 98 }))
            assert(f1() == 99)

            -- Varargs passed to loaded chunk.
            local f_va = assert(load("local a, b = ...; return a * b"))
            assert(f_va(6, 7) == 42)

            -- Reader function chunk.
            local chunks = { "local s = 0; ", "for i = 1, 10 do s = s + i end; ", "return s" }
            local idx = 0
            local f_rdr = assert(load(function()
                idx = idx + 1
                return chunks[idx]
            end))
            assert(f_rdr() == 55)

            -- Syntax error returns (nil, err) without throwing!
            local bad_fn, bad_err = load("if then ???")
            assert(bad_fn == nil and type(bad_err) == "string")

            -- Mode 'b' rejects text chunk cleanly without throwing.
            local bin_fn, bin_err = load("return 1", "t", "b")
            assert(bin_fn == nil and type(bin_err) == "string")

            -- Loaded closure captures custom _ENV even when returned!
            local make_fn = assert(load("return function() return secret end", nil, "t", { secret = 777 }))
            local inner = make_fn()
            assert(inner() == 777)
            return true
            "#,
        )
        .expect("runtime load()");
    assert!(load_ok);
}

#[test]
fn pillar4_32_captures_strict_pattern_errors_and_gsub_validation() {
    let mut lua = Lua::new();
    let pat_ok: bool = lua
        .eval(
            r##"
            -- 1. 32 captures in string.match, string.find, and string.gsub!
            local hay32 = "abcdefghijklmnopqrstuvwxyzABCDEF"
            local pat32 = string.rep("(.)", 32)
            local m = table.pack(string.match(hay32, pat32))
            assert(m.n == 32 and m[1] == "a" and m[10] == "j" and m[32] == "F", "32 captures in match")

            local f = table.pack(string.find(hay32, pat32))
            assert(f.n == 34 and f[1] == 1 and f[2] == 32 and f[3] == "a" and f[34] == "F", "32 captures in find")

            local seen_n = 0
            local last_cap = ""
            local g32 = string.gsub(hay32, pat32, function(...)
                seen_n = select("#", ...)
                last_cap = select(32, ...)
                return select(1, ...) .. ":" .. last_cap
            end)
            assert(seen_n == 32 and last_cap == "F" and g32 == "a:F", "32 captures in gsub fn")

            -- 2. All strict Lua 5.4 malformed pattern errors!
            local cases = {
                { "abc", "abc%", "malformed pattern (ends with '%')" },
                { "abc", "[abc", "malformed pattern (missing ']')" },
                { "abc", "[]", "malformed pattern (missing ']')" },
                { "abc", "(abc", "unfinished capture" },
                { "abc", "abc)", "invalid pattern capture" },
                { "abc", "%1", "invalid capture index" },
                { "abc", "%0", "invalid capture index" },
                { "abc", "%fa", "missing '[' after '%f' in pattern" },
                { "abc", "%b(", "malformed pattern (missing arguments to '%b')" },
                { string.rep("a", 33), string.rep("(.)", 33), "too many captures" },
                { string.rep("a", 40) .. "b", "a*a*a*a*a*a*a*a*a*a*a*a*c", "pattern too complex" },
            }
            for _, c in ipairs(cases) do
                local ok, err = pcall(string.find, c[1], c[2])
                assert(not ok, "expected error for pattern: " .. c[2])
                assert(
                    string.find(err, c[3], 1, true),
                    "pattern " .. c[2] .. ": expected '" .. c[3] .. "', got: " .. tostring(err)
                )
            end

            -- 3. string.gsub replacement validation & error propagation!
            local ok_b, err_b = pcall(string.gsub, "abc", "a", function() return true end)
            assert(not ok_b and string.find(err_b, "invalid replacement value (a boolean)", 1, true))
            local ok_t, err_t = pcall(string.gsub, "abc", "a", { a = {} })
            assert(not ok_t and string.find(err_t, "invalid replacement value (a table)", 1, true))
            local ok_pct, err_pct = pcall(string.gsub, "abc", "(a)", "%x")
            assert(not ok_pct and string.find(err_pct, "invalid use of '%'", 1, true))
            local ok_ci, err_ci = pcall(string.gsub, "abc", "(a)", "%2")
            assert(not ok_ci and string.find(err_ci, "invalid capture index", 1, true))
            local ok_prop, err_prop = pcall(string.gsub, "abc", "a", function() error("boom_in_gsub") end)
            assert(not ok_prop and string.find(err_prop, "boom_in_gsub", 1, true))
            local mt_err = setmetatable({}, { __index = function() error("boom_in_index") end })
            local ok_mt, err_mt = pcall(string.gsub, "abc", "a", mt_err)
            assert(not ok_mt and string.find(err_mt, "boom_in_index", 1, true))

            -- false / nil keeps original match!
            assert(string.gsub("abc", "a", function() return false end) == "abc")
            assert(string.gsub("abc", "a", function() end) == "abc")
            return true
            "##,
        )
        .expect("pillar 4 pattern engine");
    assert!(pat_ok);
}
