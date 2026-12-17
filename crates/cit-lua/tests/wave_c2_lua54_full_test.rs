//! Wave C2 comprehensive Lua 5.4 compliance & Rust host embedding test suite.
//!
//! Exercises all 5 Wave C2 pillars across both native Cranelift JIT (`jit_threshold = 0`) and the
//! portable IR interpreter (`jit_threshold = 100`):
//! 1. Complete `<close>` (`__close`) semantics & 4th generic-`for` closer variable.
//! 2. `__gc` finalizers (reverse order, resurrection, error->warn, `Lua::drop`) & `__mode` weak
//!    tables (`"k"`, `"v"`, `"kv"`, ephemeron fixpoint).
//! 3. Strict Lua 5.4 type checking (`math.*`, `string.*`, `string.format`, `utf8.*`, bitwise ops)
//!    & `table.*` metamethods (`__len`, `__index`, `__newindex`).
//! 4. `_VERSION`, safe pure-Rust `os.*`, `warn`, `collectgarbage`, safe `debug.*`, and `file:line`
//!    error traces + multi-frame stack tracebacks.
//! 5. Rich Rust Host API: cyclic table export error, `LuaUserData`, live `LuaTableRef` /
//!    `LuaFunctionRef`, `Lua::register_fn_mut`, and coroutine-safe re-entrant host callbacks.

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;

use cit_lua::{Lua, LuaConfig, LuaUserData, LuaValue};
use parking_lot::Mutex;

fn make_vm(jit_threshold: u32) -> Lua {
    Lua::with_config(LuaConfig::default().with_jit_threshold(jit_threshold))
}

fn run_tbc_core_checks(jit_threshold: u32) {
    let mut lua = make_vm(jit_threshold);
    lua.exec(
        r#"
        local function mk(log, tag, err_to_throw)
            return setmetatable({ tag = tag }, {
                __close = function(self, err)
                    log[#log + 1] = self.tag .. ":" .. (err and tostring(err) or "ok")
                    if err_to_throw then error(err_to_throw, 0) end
                end
            })
        end

        -- 1. Declaration-time non-closable validation.
        local ok1, e1 = pcall(function() local bad <close> = 42 end)
        assert(not ok1 and string.find(e1, "variable 'bad' got a non-closable value", 1, true), e1)
        local ok2, e2 = pcall(function() local tbl <close> = {} end)
        assert(not ok2 and string.find(e2, "variable 'tbl' got a non-closable value", 1, true), e2)
        local ok3, e3 = pcall(function()
            local nc <close> = setmetatable({}, { __close = 99 })
        end)
        assert(not ok3 and string.find(e3, "metamethod 'close'", 1, true), e3)
        local ok4, e4 = pcall(function()
            local rm <close> = setmetatable({}, { __close = function() end })
            getmetatable(rm).__close = nil
        end)
        assert(not ok4 and string.find(e4, "metamethod 'close'", 1, true), e4)

        -- nil and false are valid no-op closables; callable table __close works.
        local called = 0
        do
            local a <close> = nil
            local b <close> = false
            local ct = setmetatable({}, { __call = function(_, self, err) called = called + 1 end })
            local c <close> = setmetatable({}, { __close = ct })
        end
        assert(called == 1)

        -- 2. Reverse LIFO order on normal block exit, break, goto, and multi-return.
        local log = {}
        do
            local a <close> = mk(log, "A")
            local b <close> = mk(log, "B")
        end
        assert(table.concat(log, ",") == "B:ok,A:ok", table.concat(log, ","))

        log = {}
        for i = 1, 5 do
            local x <close> = mk(log, "L" .. i)
            if i == 2 then break end
        end
        assert(table.concat(log, ",") == "L1:ok,L2:ok", table.concat(log, ","))

        log = {}
        do
            local g1 <close> = mk(log, "G1")
            do
                local g2 <close> = mk(log, "G2")
                goto escaped
            end
            ::escaped::
            log[#log + 1] = "mid"
        end
        assert(table.concat(log, ",") == "G2:ok,mid,G1:ok", table.concat(log, ","))

        log = {}
        local function multi_ret()
            local r1 <close> = mk(log, "R1")
            local r2 <close> = mk(log, "R2")
            return 10, 20, 30
        end
        local x, y, z = multi_ret()
        assert(x == 10 and y == 20 and z == 30)
        assert(table.concat(log, ",") == "R2:ok,R1:ok", table.concat(log, ","))
        "#,
    )
    .expect("tbc core checks");
}

#[cfg(feature = "jit")]
fn run_tbc_error_coro_and_for_in_checks(jit_threshold: u32) {
    let mut lua = make_vm(jit_threshold);
    lua.exec(
        r#"
        local function mk(log, tag, rethrow)
            return setmetatable({ tag = tag }, {
                __close = function(self, err)
                    log[#log + 1] = self.tag .. ":" .. (err and tostring(err) or "nil")
                    if rethrow then error(rethrow, 0) end
                end
            })
        end

        -- 3. Error unwinding in pcall & xpcall + error chaining inside __close.
        local log = {}
        local ok, err = pcall(function()
            local a <close> = mk(log, "A")
            local b <close> = mk(log, "B", "errB")
            error("boom", 0)
        end)
        assert(not ok and err == "errB", tostring(err))
        assert(table.concat(log, "|") == "B:boom|A:errB", table.concat(log, "|"))

        local xlog = {}
        local xok, xerr = xpcall(function()
            local c <close> = mk(xlog, "X")
            error("xboom", 0)
        end, function(e) return "handled:" .. tostring(e) end)
        assert(not xok and xerr == "handled:xboom", tostring(xerr))
        assert(table.concat(xlog, "|") == "X:handled:xboom", table.concat(xlog, "|"))

        -- 4. coroutine.close runs pending <close> handlers in LIFO order.
        local clog = {}
        local co = coroutine.create(function()
            local c1 <close> = mk(clog, "C1")
            local c2 <close> = mk(clog, "C2")
            coroutine.yield("paused")
        end)
        local rok, rval = coroutine.resume(co)
        assert(rok and rval == "paused")
        local cok, cerr = coroutine.close(co)
        assert(cok == true and cerr == nil)
        assert(coroutine.status(co) == "dead")
        assert(table.concat(clog, ",") == "C2:nil,C1:nil", table.concat(clog, ","))

        -- 5. 4th generic-for to-be-closed variable (normal, break, return, error).
        local flog = {}
        local function make_iter(tag)
            local closer = mk(flog, tag)
            local function step(s, ctrl)
                ctrl = ctrl + 1
                if ctrl <= s then return ctrl, ctrl * 10 end
            end
            return step, 3, 0, closer
        end
        local sum = 0
        for k, v in make_iter("F1") do sum = sum + v end
        assert(sum == 60 and flog[1] == "F1:nil")

        for k, v in make_iter("F2") do
            if k == 2 then break end
        end
        assert(flog[2] == "F2:nil")

        local function for_ret()
            for k, v in make_iter("F3") do
                if k == 1 then return 77, 88 end
            end
        end
        local a, b = for_ret()
        assert(a == 77 and b == 88 and flog[3] == "F3:nil")

        local fok, ferr = pcall(function()
            for k, v in make_iter("F4") do
                error("loop_boom", 0)
            end
        end)
        assert(not fok and ferr == "loop_boom")
        assert(flog[4] == "F4:loop_boom", tostring(flog[4]))

        -- Non-closable 4th generic-for value raises error.
        local bad_ok = pcall(function()
            for k in (function() return function() return nil end, nil, nil, 123 end)() do end
        end)
        assert(not bad_ok)
        "#,
    )
    .expect("tbc error, coroutine, and for-in checks");
}

#[test]
fn pillar1_tbc_close_semantics_jit_and_interp() {
    for threshold in [0, 100] {
        run_tbc_core_checks(threshold);
        #[cfg(feature = "jit")]
        run_tbc_error_coro_and_for_in_checks(threshold);
    }
}

fn run_gc_and_weak_table_checks(jit_threshold: u32) {
    let mut lua = make_vm(jit_threshold);
    lua.exec(
        r#"
        -- 1. Reverse registration order __gc finalization + placeholder __gc = true.
        local order = {}
        do
            local mt = { __gc = true }
            local a = setmetatable({ id = 1 }, mt)
            local b = setmetatable({ id = 2 }, mt)
            local c = setmetatable({ id = 3 }, mt)
            mt.__gc = function(o) order[#order + 1] = o.id end
            a, b, c = nil, nil, nil
        end
        collectgarbage("collect")
        assert(table.concat(order, ",") == "3,2,1", "got: " .. table.concat(order, ","))

        -- 2. Resurrection keeps object alive and does NOT re-finalize when dropped again.
        local rescued = nil
        local fin_count = 0
        do
            local o = setmetatable({ tag = "phoenix" }, {
                __gc = function(self)
                    fin_count = fin_count + 1
                    if fin_count == 1 then rescued = self end
                end
            })
            o = nil
        end
        collectgarbage("collect")
        assert(fin_count == 1 and rescued ~= nil and rescued.tag == "phoenix")
        rescued = nil
        collectgarbage("collect")
        assert(fin_count == 1)

        -- 3. Error inside __gc converts to warning (when @on) without aborting remaining finalizers.
        warn("@on")
        local ran = {}
        do
            local mt = {
                __gc = function(o)
                    ran[o.n] = true
                    if o.n == 2 then error("gc_boom", 0) end
                end
            }
            for i = 1, 3 do
                local _t = setmetatable({ n = i }, mt)
            end
        end
        collectgarbage("collect")
        assert(ran[1] and ran[2] and ran[3])
        "#,
    )
    .expect("gc finalizer checks");
    let warns = lua.take_warnings();
    assert!(
        warns.iter().any(|w| w.contains("error in __gc") && w.contains("gc_boom")),
        "expected __gc error warning, got: {warns:?}"
    );
    run_weak_table_checks(&mut lua);
}

fn run_weak_table_checks(lua: &mut Lua) {
    lua.exec(
        r#"
        -- 4. Weak tables: __mode = "k", "v", "kv" (strings & numbers are non-collectable).
        local wk = setmetatable({}, { __mode = "k" })
        do
            local live_k = {}
            local dead_k = {}
            wk[live_k] = "kept"
            wk[dead_k] = "gone"
            wk[42] = "int"
            wk[string.rep("k", 15)] = "str"
            dead_k = nil
            collectgarbage("collect")
            assert(wk[live_k] == "kept")
            assert(wk[42] == "int")
            assert(wk[string.rep("k", 15)] == "str")
            local cnt = 0
            for _ in pairs(wk) do cnt = cnt + 1 end
            assert(cnt == 3, "expected 3 surviving weak-k entries, got " .. cnt)
        end

        local wv = setmetatable({}, { __mode = "v" })
        do
            local keep = { ok = true }
            wv[1] = keep
            wv[2] = { transient = true }
            wv[3] = string.rep("v", 21)
            wv.m = { transient2 = true }
            collectgarbage("collect")
            assert(wv[1] == keep)
            assert(wv[2] == nil)
            assert(wv[3] == string.rep("v", 21))
            assert(wv.m == nil)
        end

        local wkv = setmetatable({}, { __mode = "kv" })
        do
            local x = {}
            wkv[1] = x
            wkv[2] = {}
            wkv[{}] = 99
            local s = string.rep("$", 12)
            wkv[s] = s
            collectgarbage("collect")
            assert(wkv[1] == x and wkv[2] == nil and wkv[s] == s)
            x = nil
        end
        collectgarbage("collect")
        assert(wkv[1] == nil and wkv[string.rep("$", 12)] == string.rep("$", 12))

        -- 5. Lua 5.4 weak-value pre-finalizer vs weak-key post-resurrection order (gc.lua).
        local C, C1
        local checked = false
        do
            local a = {}
            local t = { x = 10 }
            C = setmetatable({ key = t }, { __mode = "v" })
            C1 = setmetatable({ [t] = 1 }, { __mode = "k" })
            a.x = t
            setmetatable(a, {
                __gc = function()
                    assert(C.key == nil, "weak-v must be cleared before finalizer")
                    assert(type(next(C1)) == "table", "weak-k must survive until after finalizer")
                    checked = true
                end
            })
            a, t = nil, nil
        end
        collectgarbage("collect")
        assert(checked)
        collectgarbage("collect")
        assert(next(C) == nil and next(C1) == nil)

        -- 6. 100-node ephemeron chain fixpoint (gc.lua).
        local ep = setmetatable({ { 10 }, { 20 } }, { __mode = "k" })
        local head = nil
        for i = 1, 100 do
            local node = {}
            ep[node] = { k = { head } }
            head = node
        end
        collectgarbage("collect")
        local cur, count = head, 0
        while cur do
            cur = ep[cur].k[1]
            count = count + 1
        end
        assert(count == 100, "ephemeron chain broke at " .. count)
        head = nil
        collectgarbage("collect")
        assert(ep[1][1] == 10 and ep[2][1] == 20)
        ep[1], ep[2] = nil, nil
        assert(next(ep) == nil)
        "#,
    )
    .expect("weak tables & ephemeron checks");
}

#[test]
fn pillar2_gc_finalizers_and_weak_tables_jit_and_interp() {
    for threshold in [0, 100] {
        run_gc_and_weak_table_checks(threshold);
    }

    // Verify `Lua::drop` runs remaining `__gc` finalizers in reverse registration order.
    let drop_order = Arc::new(Mutex::new(Vec::<i64>::new()));
    {
        let mut lua = Lua::new();
        let rec = Arc::clone(&drop_order);
        lua.register_fn("record_drop", move |id: i64| {
            rec.lock().push(id);
        })
        .expect("register_fn");
        lua.exec(
            r#"
            local mt = { __gc = function(o) record_drop(o.id) end }
            g1 = setmetatable({ id = 10 }, mt)
            g2 = setmetatable({ id = 20 }, mt)
            g3 = setmetatable({ id = 30 }, mt)
            "#,
        )
        .expect("create finalizable globals");
    }
    assert_eq!(*drop_order.lock(), vec![30, 20, 10]);
}

fn run_strict_types_and_table_mm_checks(jit_threshold: u32) {
    let mut lua = make_vm(jit_threshold);
    lua.exec(
        r#"
        local function must_err(fn, label)
            local ok = pcall(fn)
            assert(not ok, "expected error for: " .. label)
        end

        -- Strict math.* type checking.
        must_err(function() return math.sin(nil) end, "math.sin(nil)")
        must_err(function() return math.abs("abc") end, "math.abs('abc')")
        must_err(function() return math.fmod(1, nil) end, "math.fmod(1, nil)")
        must_err(function() return math.atan(nil) end, "math.atan(nil)")
        must_err(function() return math.log(nil) end, "math.log(nil)")
        must_err(function() return math.floor({}) end, "math.floor({})")
        must_err(function() return math.ult(1, 1.5) end, "math.ult(1, 1.5)")
        must_err(function() return math.min() end, "math.min()")
        must_err(function() return math.max() end, "math.max()")

        -- Strict string.* / string.format / utf8.* type checking.
        must_err(function() return string.upper(nil) end, "string.upper(nil)")
        must_err(function() return string.lower(true) end, "string.lower(true)")
        must_err(function() return string.reverse({}) end, "string.reverse({})")
        must_err(function() return string.sub(nil, 1) end, "string.sub(nil, 1)")
        must_err(function() return string.sub("abc", nil) end, "string.sub('abc', nil)")
        must_err(function() return string.byte(nil) end, "string.byte(nil)")
        must_err(function() return string.rep(nil, 3) end, "string.rep(nil, 3)")
        must_err(function() return string.find(nil, "a") end, "string.find(nil, 'a')")
        must_err(function() return string.match(nil, "a") end, "string.match(nil, 'a')")
        must_err(function() return string.gmatch(nil, "a") end, "string.gmatch(nil, 'a')")
        must_err(function() return string.gsub(nil, "a", "b") end, "string.gsub(nil, 'a', 'b')")
        must_err(function() return string.format(nil) end, "string.format(nil)")
        must_err(function() return string.format("%d", nil) end, "string.format('%d', nil)")
        must_err(function() return string.format("%d", 1.5) end, "string.format('%d', 1.5)")
        must_err(function() return string.format("%f", "abc") end, "string.format('%f', 'abc')")
        must_err(function() return utf8.len(nil) end, "utf8.len(nil)")
        must_err(function() return utf8.codepoint(nil) end, "utf8.codepoint(nil)")
        must_err(function() return utf8.offset(nil, 1) end, "utf8.offset(nil, 1)")
        must_err(function() return utf8.codes(nil) end, "utf8.codes(nil)")

        -- Strict bitwise ops reject strings unless a metamethod is installed, while integral floats work.
        must_err(function() return "5" & "3" end, "'5' & '3'")
        must_err(function() return "5" | 1 end, "'5' | 1")
        must_err(function() return "5" ~ 1 end, "'5' ~ 1")
        must_err(function() return "5" << 1 end, "'5' << 1")
        must_err(function() return "5" >> 1 end, "'5' >> 1")
        must_err(function() return ~"5" end, "~'5'")
        assert(("10" + 5) == 15)
        assert((3.0 & 1.0) == 1)
        assert((~0.0) == -1)

        -- table.* honoring __len, __index, __newindex on proxy tables.
        local backing = { 30, 10, 20 }
        local reads, writes, lens = 0, 0, 0
        local proxy = setmetatable({}, {
            __len = function() lens = lens + 1; return #backing end,
            __index = function(_, k) reads = reads + 1; return backing[k] end,
            __newindex = function(_, k, v) writes = writes + 1; backing[k] = v end,
        })
        table.sort(proxy)
        assert(backing[1] == 10 and backing[2] == 20 and backing[3] == 30)
        assert(lens > 0 and reads > 0 and writes > 0)

        table.insert(proxy, 40)
        assert(#backing == 4 and backing[4] == 40)
        table.insert(proxy, 2, 15)
        assert(backing[2] == 15 and backing[3] == 20 and #backing == 5)
        local rem = table.remove(proxy, 2)
        assert(rem == 15 and #backing == 4)
        assert(table.concat(proxy, "-") == "10-20-30-40")
        local u1, u2, u3, u4 = table.unpack(proxy)
        assert(u1 == 10 and u2 == 20 and u3 == 30 and u4 == 40)

        local dst_backing = {}
        local dst_proxy = setmetatable({}, {
            __index = function(_, k) return dst_backing[k] end,
            __newindex = function(_, k, v) dst_backing[k] = v end,
        })
        table.move(proxy, 1, 4, 1, dst_proxy)
        assert(table.concat(dst_backing, ",") == "10,20,30,40")
        "#,
    )
    .expect("strict types and table metamethods");
}

#[test]
fn pillar3_strict_type_errors_and_table_metamethods_jit_and_interp() {
    for threshold in [0, 100] {
        run_strict_types_and_table_mm_checks(threshold);
    }
}

fn run_stdlib_and_traces_checks(jit_threshold: u32) {
    let seen_warns = Arc::new(Mutex::new(Vec::<String>::new()));
    let seen_cb = Arc::clone(&seen_warns);
    let mut lua = Lua::with_config(
        LuaConfig::default().with_jit_threshold(jit_threshold).with_on_warn(move |msg| {
            seen_cb.lock().push(msg.to_string());
        }),
    );

    lua.exec(
        r#"
        assert(_VERSION == "Lua 5.4")

        -- os.* pure-Rust safe subset.
        assert(type(os.clock()) == "number" and os.clock() >= 0)
        assert(os.difftime(100, 30) == 70.0)
        assert(os.setlocale() == "C" and os.setlocale("C") == "C")
        assert(os.setlocale("no_such_locale_xyz") == nil)
        assert(os.date("!%Y-%m-%d %H:%M:%S", 0) == "1970-01-01 00:00:00")
        local dt = os.date("!*t", 1700000000)
        assert(dt.year == 2023 and dt.month == 11 and dt.day == 14)
        assert(os.time(dt) == 1700000000)
        local ov = { year = 2024, month = 1, day = 32, hour = 0, min = 0, sec = 0 }
        local ov_ts = os.time(ov)
        assert(ov.month == 2 and ov.day == 1 and os.date("!%Y-%m-%d", ov_ts) == "2024-02-01")
        local bad_date = pcall(os.date, "%Q", 0)
        assert(not bad_date)

        -- warn() starts @off per ISO Lua 5.4, then toggles with @on / @off.
        warn("ignored_by_default")
        warn("@on")
        warn("hello ", 42)
        warn("@off")
        warn("suppressed")
        warn("@on")
        warn("back")

        -- collectgarbage controls.
        assert(collectgarbage("isrunning") == true)
        collectgarbage("stop")
        assert(collectgarbage("isrunning") == false)
        collectgarbage("restart")
        assert(collectgarbage("isrunning") == true)
        assert(collectgarbage("generational") == "incremental")
        assert(collectgarbage("incremental") == "generational")
        assert(collectgarbage("step") == true)
        assert(type(collectgarbage("count")) == "number" and collectgarbage("count") > 0)
        assert(not pcall(collectgarbage, "bogus_opt"))

        -- debug.getmetatable / debug.setmetatable (bypassing __metatable + primitive types).
        local protected = setmetatable({}, { __metatable = "locked", tag = "secret" })
        assert(getmetatable(protected) == "locked")
        assert(debug.getmetatable(protected).tag == "secret")
        assert(debug.setmetatable(protected, nil) == protected)
        assert(getmetatable(protected) == nil)
        local orig_str_mt = debug.getmetatable("")
        debug.setmetatable("", { __band = function(a, b) return tonumber(a) & tonumber(b) end })
        assert(("5" & "3") == 1)
        debug.setmetatable("", orig_str_mt)
        "#,
    )
    .expect("stdlib os/warn/gc/debug checks");

    assert_eq!(*seen_warns.lock(), vec!["hello 42", "back"]);
    assert_eq!(lua.take_warnings(), vec!["hello 42", "back"]);
    run_traces_and_getinfo_checks(&mut lua);
}

fn run_traces_and_getinfo_checks(lua: &mut Lua) {
    // Verify `file:line`, `error(msg, level)`, `debug.getinfo`, and multi-frame `debug.traceback`.
    let err = lua
        .exec_named(
            "local function inner()\n  error('boom_inner')\nend\nlocal function outer()\n  return inner()\nend\nouter()",
            "@trace_test.lua",
        )
        .expect_err("expected runtime error");
    let err_s = err.to_string();
    assert!(err_s.contains("trace_test.lua:2: boom_inner"), "got: {err_s}");

    let (tb_ok, tb_msg): (bool, String) = lua
        .eval_named(
            r#"
local function deep_fail()
    error("deep_err")
end
local function mid_fn()
    local r = deep_fail()
    return r
end
local ok, msg = xpcall(mid_fn, debug.traceback)
return ok, msg
"#,
            "@stack_demo.lua",
        )
        .expect("xpcall traceback");
    assert!(!tb_ok);
    assert!(tb_msg.contains("stack_demo.lua:3: deep_err"), "got: {tb_msg}");
    assert!(tb_msg.contains("stack traceback:"), "got: {tb_msg}");
    assert!(tb_msg.contains("deep_fail") && tb_msg.contains("mid_fn"), "got: {tb_msg}");

    lua.exec_named(
        r#"
local function level_check()
    error("at_caller", 2)
end
local ok0, e0 = pcall(function() error("raw0", 0) end)
assert(not ok0 and e0 == "raw0", tostring(e0))
local ok2, e2 = pcall(function()
    level_check()
end)
assert(not ok2 and string.find(e2, "lvl.lua:8: at_caller", 1, true), tostring(e2))

local ok_tbl, etbl = pcall(function() error({ code = 503 }) end)
assert(not ok_tbl and type(etbl) == "table" and etbl.code == 503)

local function inspected()
    return debug.getinfo(1, "Slnt")
end
local info = inspected()
assert(info.short_src == "lvl.lua" and info.what == "Lua" and info.name == "inspected")
assert(info.linedefined == 15 and info.currentline == 16)

local dyn, lerr = load("local a = 1\nerror('dyn_fail')", "@dyn_mod.lua")
assert(dyn ~= nil, tostring(lerr))
local dok, derr = pcall(dyn)
assert(not dok and string.find(derr, "dyn_mod.lua:2: dyn_fail", 1, true), tostring(derr))
"#,
        "@lvl.lua",
    )
    .expect("error level, getinfo, and load chunkname checks");
}

#[test]
fn pillar4_stdlib_os_debug_warn_gc_and_traces_jit_and_interp() {
    for threshold in [0, 100] {
        run_stdlib_and_traces_checks(threshold);
    }
}

#[derive(Debug)]
struct Counter {
    val: i64,
    items: Vec<i64>,
}

#[test]
fn pillar5_rich_host_api_userdata_handles_fnmut_and_coro_reentry() {
    let mut lua = Lua::new();

    // 1. Cycle detection on host export (errors cleanly instead of panicking or truncating).
    let cyc_err = lua.eval::<LuaValue>("local t = {}; t.self = t; return t").expect_err("cyclic");
    assert!(cyc_err.to_string().contains("cyclic"), "got: {cyc_err}");
    lua.exec("cyc = {}; cyc.self = cyc").expect("set cyclic global");
    let get_err = lua.get::<LuaValue>("cyc").expect_err("get cyclic global");
    assert!(get_err.to_string().contains("cyclic"), "got: {get_err}");
    // Non-cyclic DAG succeeds cleanly.
    let dag: LuaValue = lua.eval("local s = { 7 }; return { s, s }").expect("dag export");
    assert!(matches!(dag, LuaValue::Table { array, .. } if array.len() == 2));
    lua.exec("cyc = nil").expect("clear cyc");

    // 2. Full LuaUserData with metatables, borrow/borrow_mut, with_mut in host callbacks, and GC.
    let gc_hits = Arc::new(AtomicUsize::new(0));
    let gc_hits_cb = Arc::clone(&gc_hits);
    lua.register_fn("ud_bump", |args: (LuaUserData, i64)| {
        args.0
            .with_mut::<Counter, i64>(|c| {
                c.val += args.1;
                c.val
            })
            .expect("with_mut")
    })
    .expect("register ud_bump");
    lua.register_fn("ud_len", |ud: LuaUserData| {
        ud.with::<Counter, i64>(|c| c.items.len() as i64).expect("with")
    })
    .expect("register ud_len");
    lua.register_fn("ud_get", |(ud, idx): (LuaUserData, i64)| {
        ud.with::<Counter, Option<i64>>(|c| c.items.get((idx - 1) as usize).copied()).expect("with")
    })
    .expect("register ud_get");
    lua.register_fn("ud_set", |(ud, idx, val): (LuaUserData, i64, Option<i64>)| {
        ud.with_mut::<Counter, ()>(|c| {
            let pos = (idx - 1) as usize;
            if let Some(v) = val {
                if pos >= c.items.len() {
                    c.items.resize(pos + 1, 0);
                }
                c.items[pos] = v;
            } else if pos < c.items.len() {
                c.items.pop();
            }
        })
        .expect("with_mut");
    })
    .expect("register ud_set");
    lua.register_fn("ud_on_gc", move |(): ()| {
        gc_hits_cb.fetch_add(1, Ordering::SeqCst);
    })
    .expect("register ud_on_gc");

    lua.exec(
        r#"
        ud_mt = {
            __name = "Counter",
            __len = function(self) return ud_len(self) end,
            __index = function(self, k)
                if type(k) == "number" then return ud_get(self, k) end
                if k == "bump" then return function(s, n) return ud_bump(s, n) end end
            end,
            __newindex = function(self, k, v) ud_set(self, k, v) end,
            __call = function(self, n) return ud_bump(self, n) end,
            __tostring = function(self) return "Counter:" .. ud_bump(self, 0) end,
            __gc = function() ud_on_gc() end,
        }
        "#,
    )
    .expect("define ud_mt");
    let mt_ref = lua.get_table_ref("ud_mt").expect("get_table_ref ud_mt");
    let ud = lua
        .create_userdata_with_metatable(Counter { val: 10, items: vec![1, 2] }, mt_ref)
        .expect("create_userdata");
    lua.set("ctr", &ud).expect("set ctr");

    let (tname, bumped, called, s_val, joined): (String, i64, i64, String, String) = lua
        .eval(
            r#"
            local t = type(ctr)
            local b = ctr:bump(5)
            local c = ctr(7)
            table.insert(ctr, 3)
            return t, b, c, tostring(ctr), table.concat(ctr, "-")
            "#,
        )
        .expect("userdata ops");
    assert_eq!(tname, "userdata");
    assert_eq!(bumped, 15);
    assert_eq!(called, 22);
    assert_eq!(s_val, "Counter:22");
    assert_eq!(joined, "1-2-3");
    assert_eq!(ud.borrow::<Counter>(&lua).expect("borrow").val, 22);
    ud.borrow_mut::<Counter>(&lua).expect("borrow_mut").val = 100;
    assert_eq!(lua.eval::<i64>("ctr(0)").expect("read mutated ud"), 100);

    // Drop Lua reference -> GC collects userdata, fires __gc, and invalidates Weak handle.
    lua.exec("ctr = nil").expect("drop ctr");
    lua.gc();
    lua.gc();
    assert_eq!(gc_hits.load(Ordering::SeqCst), 1);
    assert!(!ud.is_alive());
    assert!(ud.borrow::<Counter>(&lua).is_err());

    #[cfg(feature = "jit")]
    verify_live_handles_fnmut_and_coro_reentry(&mut lua);
}

#[cfg(feature = "jit")]
fn verify_live_handles_fnmut_and_coro_reentry(lua: &mut Lua) {
    // 3. Live LuaTableRef & LuaFunctionRef surviving GC compaction.
    let live_tbl = lua.create_table_ref().expect("create_table_ref");
    lua.set("shared_tbl", live_tbl).expect("set shared_tbl");
    live_tbl.set(lua, "x", 41_i64).expect("set x");
    lua.exec(
        r#"
        for i = 1, 1500 do local _ = { i, i + 1 } end
        shared_tbl.x = shared_tbl.x + 1
        function add_shared(d) shared_tbl.x = shared_tbl.x + d; return shared_tbl.x end
        "#,
    )
    .expect("mutate shared_tbl & churn GC");
    let fn_ref = lua.get_function_ref("add_shared").expect("get_function_ref");
    lua.gc();
    assert_eq!(live_tbl.get::<i64>(lua, "x").expect("get x"), 42);
    assert_eq!(fn_ref.call::<i64>(lua, 8_i64).expect("call fn_ref"), 50);
    live_tbl.release(lua);
    fn_ref.release(lua);

    // 4. Ergonomic FnMut host callbacks (no Arc<Mutex<_>> required).
    let mut running_sum = 0_i64;
    lua.register_fn_mut("accum", move |delta: i64| {
        running_sum += delta;
        running_sum
    })
    .expect("register_fn_mut");
    assert_eq!(lua.eval::<i64>("return accum(3) + accum(4)").expect("fn_mut"), 10);

    // 5. Re-entrant host callback compiling & executing Cranelift JIT inside a coroutine fiber.
    lua.register_fn("nested_jit_eval", |n: i64| {
        let mut inner = Lua::with_config(LuaConfig::default().with_jit_threshold(0));
        inner
            .eval::<i64>(&format!("local s = 0; for i = 1, {n} do s = s + i end; return s"))
            .expect("nested jit eval")
    })
    .expect("register nested_jit_eval");
    let coro_res: i64 = lua
        .eval(
            r#"
            local co = coroutine.create(function()
                local a = nested_jit_eval(10)
                coroutine.yield(a)
                return a + nested_jit_eval(20)
            end)
            local ok1, v1 = coroutine.resume(co)
            assert(ok1 and v1 == 55)
            local ok2, v2 = coroutine.resume(co)
            assert(ok2)
            return v2
            "#,
        )
        .expect("coro nested jit callback");
    assert_eq!(coro_res, 55 + 210);
}
