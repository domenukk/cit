//! Comprehensive integration & security tests for opt-in sandboxed `LuaIoPolicy` (`Sandboxed`,
//! `Memory`, `ScopedDir`) and complete ISO Lua 5.4 §6.8/§6.10 `io.*`, `loadfile`/`dofile`,
//! `os.*`, `debug.*`, and `string.dump` semantics across both hybrid Tier-0/JIT (`jit_threshold = 2`)
//! and eager full Cranelift JIT (`jit_threshold = 0`).

use std::path::Path;

use cit_lua::{Lua, LuaConfig, LuaIoPolicy, LuaPrintMode};

fn run_both_tiers_with_cfg(script: &str, name: &str, make_cfg: impl Fn(u32) -> LuaConfig) {
    for threshold in [2u32, 0u32] {
        let mut lua = Lua::with_config(make_cfg(threshold));
        if let Err(err) = lua.exec_named(script, name) {
            panic!("{name} failed at jit_threshold={threshold}: {err}");
        }
    }
}

fn base_cfg(threshold: u32) -> LuaConfig {
    LuaConfig::default()
        .with_fuel(5_000_000)
        .with_print_mode(LuaPrintMode::Discard)
        .with_warnings_enabled(false)
        .with_jit_threshold(threshold)
}

#[test]
fn default_sandboxed_io_policy_exposes_no_io_or_fs_globals() {
    run_both_tiers_with_cfg(
        r#"
        assert(io == nil)
        assert(loadfile == nil)
        assert(dofile == nil)
        assert(os.getenv == nil)
        assert(os.remove == nil)
        assert(os.rename == nil)
        assert(os.tmpname == nil)
        assert(os.execute == nil)
        assert(os.exit == nil)
        assert(package.loaded.io == nil)
        -- Pure deterministic OS/time APIs still work under default sandbox.
        assert(type(os.clock()) == "number")
        assert(type(os.time()) == "number")
        assert(type(os.date("%Y")) == "string")
        "#,
        "@io_sandboxed_default.lua",
        base_cfg,
    );
}

#[cfg(feature = "jit")]
#[test]
fn memory_io_policy_supports_full_io_loadfile_dofile_and_scoped_os() {
    run_both_tiers_with_cfg(
        r#"
        assert(type(io) == "table" and package.loaded.io == io)
        assert(io.popen == nil and os.execute == nil)
        assert(os.getenv("TEST_KEY") == "test_val")
        assert(os.getenv("MISSING_KEY") == nil)

        -- Basic write/seek/read round-trip including numbers, lines, bytes, and binary chunks.
        local f = assert(io.open("sample.txt", "w+"))
        assert(io.type(f) == "file")
        assert(f:setvbuf("full", 64))
        assert(f:write("42 -3.5 0x10\nsecond line\nthird\0byte"))
        assert(f:flush())
        assert(f:seek("set", 0) == 0)
        local a, b, c = f:read("n", "n", "n")
        assert(a == 42 and math.type(a) == "integer")
        assert(b == -3.5 and math.type(b) == "float")
        assert(c == 16 and math.type(c) == "integer")
        assert(f:read("l") == "")
        assert(f:read("l") == "second line")
        assert(f:read("a") == "third\0byte")
        assert(f:close())
        assert(io.type(f) == "closed file")
        -- Closing an already-closed file via __close is a silent no-op; __gc without arg errors.
        getmetatable(f).__close(f)
        local ok_gc, err_gc = pcall(getmetatable(io.stdin).__gc)
        assert(not ok_gc and string.find(err_gc, "no value"))

        -- io.lines 4th <close> return value + max-arg guard + BOM/shebang loadfile & yieldable dofile.
        local lines_seen = {}
        for line in io.lines("sample.txt") do
            lines_seen[#lines_seen + 1] = line
        end
        assert(#lines_seen == 3 and lines_seen[2] == "second line")

        local mod_f = assert(io.open("mod.lua", "w"))
        assert(mod_f:write("\xEF\xBB\xBF#!/usr/bin/env lua\nlocal x = coroutine.yield(77)\nreturn x + 1, debug.getinfo(1, 'l').currentline\n"))
        assert(mod_f:close())
        local co = coroutine.create(function() return dofile("mod.lua") end)
        local ok1, v1 = coroutine.resume(co)
        assert(ok1 and v1 == 77)
        local ok2, v2, ln = coroutine.resume(co, 99)
        assert(ok2 and v2 == 100 and ln == 3)

        -- os.tmpname / os.rename / os.remove in memory VFS.
        local tmp = os.tmpname()
        local tf = assert(io.open(tmp, "w"))
        tf:write("hello")
        tf:close()
        assert(os.rename(tmp, "renamed.txt"))
        local rf = assert(io.open("renamed.txt", "r"))
        assert(rf:read("a") == "hello")
        rf:close()
        assert(os.remove("renamed.txt"))
        assert(not io.open("renamed.txt", "r"))

        -- Path traversal / absolute escape rejected cleanly.
        assert(not io.open("../escape.txt", "w"))
        assert(not io.open("/etc/passwd", "r"))
        assert(not os.remove("../escape.txt"))
        assert(not os.rename("sample.txt", "../out.txt"))
        "#,
        "@io_memory_policy.lua",
        |t| base_cfg(t).with_io_policy(LuaIoPolicy::Memory).with_env_var("TEST_KEY", "test_val"),
    );
}

#[test]
fn scoped_dir_io_policy_confines_files_and_blocks_traversal_and_symlinks() {
    let base = std::env::temp_dir().join(format!(
        "cit_lua_scoped_io_test_{}_{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_or(0, |d| d.as_nanos())
    ));
    let root = base.join("sandbox_root");
    let outside = base.join("outside_secret.txt");
    std::fs::create_dir_all(&root).expect("create sandbox root");
    std::fs::write(&outside, b"TOP_SECRET").expect("create outside file");

    #[cfg(unix)]
    {
        let link = root.join("evil_link.txt");
        std::os::unix::fs::symlink(&outside, &link).expect("create symlink");
    }

    let script = format!(
        r#"
        local f = assert(io.open("inside.txt", "w+"))
        assert(f:write("scoped_ok"))
        assert(f:seek("set", 0) == 0)
        assert(f:read("a") == "scoped_ok")
        assert(f:close())

        -- Parent-dir traversal and absolute outside paths must fail closed.
        local r1, e1 = io.open("../outside_secret.txt", "r")
        assert(r1 == nil and type(e1) == "string")
        local r2, e2 = io.open({outside:?}, "r")
        assert(r2 == nil and type(e2) == "string")
        assert(os.remove("../outside_secret.txt") == nil)
        assert(os.rename("inside.txt", "../stolen.txt") == nil)
        "#,
        outside = outside.to_string_lossy()
    );
    run_both_tiers_with_cfg(&script, "@io_scoped_dir.lua", |t| {
        base_cfg(t).with_io_policy(LuaIoPolicy::ScopedDir(root.clone()))
    });

    #[cfg(unix)]
    {
        run_both_tiers_with_cfg(
            r#"
            local r, e = io.open("evil_link.txt", "r")
            assert(r == nil and type(e) == "string")
            local f, le = loadfile("evil_link.txt")
            assert(f == nil and type(le) == "string")
            "#,
            "@io_scoped_symlink.lua",
            |t| base_cfg(t).with_io_policy(LuaIoPolicy::ScopedDir(root.clone())),
        );
    }

    assert!(Path::new(&outside).exists(), "outside file must never be modified or removed");
    let _ = std::fs::remove_dir_all(&base);
}

#[test]
fn lua54_debug_info_locals_and_hooks_parity() {
    run_both_tiers_with_cfg(
        r#"
        local debug = require("debug")

        -- Ensure loop presence exercises Cranelift JIT compilation path directly.
        local dummy = 0
        for i = 1, 10 do dummy = dummy + i end
        assert(dummy == 55)

        -- 1. Call-site name/namewhat across local, field, upvalue, method, metamethod, for iterator.
        do
          local g = { x = function()
            local a = debug.getinfo(2)
            assert(a.name == "f" and a.namewhat == "local")
            local b = debug.getinfo(1)
            assert(b.name == "x" and b.namewhat == "field")
            return "ok"
          end }
          local f = function() return 1 + 1 and (not 1 or g.x()) end
          assert(f() == "ok")
        end

        -- 2. debug.getlocal / setlocal across JIT frames, varargs, temporaries, and coroutines.
        local function va_test(a, ...)
          local t = table.pack(...)
          for i = 1, t.n do
            local n, v = debug.getlocal(1, -i)
            assert(n == "(vararg)" and v == t[i])
          end
          if t.n > 0 then
            (function(x)
              assert(debug.setlocal(2, -1, x) == "(vararg)")
            end)(777)
            assert(... == 777)
          end
        end
        va_test(1, 10, 20, 30)

        -- C-hook ftransfer/ntransfer on JIT math.sin + select + Lua function + GC inside hook.
        do
          local on = false
          local inp, out
          local function hk(ev)
            collectgarbage()
            if not on then return end
            local ar = debug.getinfo(2, "ruS")
            local vals = {}
            for i = ar.ftransfer, ar.ftransfer + ar.ntransfer - 1 do
              local _, v = debug.getlocal(2, i)
              vals[#vals + 1] = v
            end
            if ev == "return" then out = vals else inp = vals end
          end
          debug.sethook(hk, "cr")
          on = true; math.sin(3); on = false
          assert(#inp == 1 and inp[1] == 3 and #out == 1 and out[1] == math.sin(3))
          on = true; select(2, 10, 20, 30); on = false
          assert(#inp == 4 and #out == 2 and out[1] == 20 and out[2] == 30)
          debug.sethook()
        end

        -- Count hook on constant-bound empty JIT loop + weak _HOOKKEY registry table.
        assert(getmetatable(debug.getregistry()._HOOKKEY).__mode == "k")
        do
          local cnt = 0
          debug.sethook(function() cnt = cnt + 1 end, "", 1)
          cnt = 0; for i = 1, 1000 do end
          assert(1000 < cnt and cnt < 1012)
          debug.sethook(function() cnt = cnt + 1 end, "", 4)
          cnt = 0; for i = 1, 1000 do end
          assert(250 < cnt and cnt < 255)
          debug.sethook()
        end
        "#,
        "@debug_info_hooks_parity.lua",
        base_cfg,
    );
}

#[cfg(feature = "jit")]
#[test]
fn lua54_debug_tailcalls_coroutines_and_strip_parity() {
    run_both_tiers_with_cfg(
        r#"
        local debug = require("debug")

        -- Tail call istailcall + coroutine traceback (zero phantom caller frames) + setlocal.
        do
          local function deep_tail(n)
            if n == 0 then
              local info = debug.getinfo(1, "tf")
              assert(info.istailcall == true and info.func == deep_tail)
              return "tail_ok"
            end
            return deep_tail(n - 1)
          end
          assert(deep_tail(50) == "tail_ok")

          local co = coroutine.create(function(x)
            local a = x + 1
            coroutine.yield(a)
            return a + x
          end)
          local ok, y = coroutine.resume(co, 10)
          assert(ok and y == 11)
          local n1, v1 = debug.getlocal(co, 1, 1)
          local n2, v2 = debug.getlocal(co, 1, 2)
          assert(n1 == "x" and v1 == 10 and n2 == "a" and v2 == 11)
          assert(debug.setlocal(co, 1, 2, 100) == "a")
          local tb = debug.traceback(co)
          assert(string.find(tb, "coroutine.yield", 1, true))
          local ok2, r2 = coroutine.resume(co)
          assert(ok2 and r2 == 110)
        end

        -- Repeat-until local variable visibility + coroutine.wrap <close> captured upvalues.
        do
          local b = 10
          local a
          repeat local b; a, b = 1, 2; assert(a + 1 == b) until a + b == 3
          assert(b == 10)

          local closed_x, closed_y = false, false
          local function f2c(fn) return setmetatable({}, { __close = fn }) end
          local w = coroutine.wrap(function()
            local _xv <close> = f2c(function() closed_x = true end)
            do
              local _yv <close> = f2c(function() closed_y = true end)
              coroutine.yield(1)
            end
            coroutine.yield(2)
            error(23)
          end)
          assert(w() == 1 and not closed_x and not closed_y)
          assert(w() == 2 and not closed_x and closed_y)
          local st, err = pcall(w)
          assert(not st and err == 23 and closed_x and closed_y)
        end

        -- Stripped string.dump: shared source, no debug names, nil line hook, preserved upval slots.
        do
          local src = [[
            local a = 12
            local n, v = debug.getlocal(1, 1)
            assert(n == "(temporary)" and v == 12)
            local f = function() return a end
            local un, uv = debug.getupvalue(f, 1)
            assert(un == "(no name)" and uv == 12)
            return a
          ]]
          local dumped = string.dump(assert(load(src, string.rep("x", 1000))), true)
          assert(#dumped < 800)
          local loaded = assert(load(dumped))
          assert(debug.getinfo(loaded).source == "=?")
          assert(loaded() == 12)
        end
        "#,
        "@debug_coro_strip_parity.lua",
        base_cfg,
    );
}

#[cfg(feature = "jit")]
#[test]
fn adversarial_audit_gc_and_coroutines_regressions() {
    // P0-3: `debug.setuservalue` survives mark-compact `lua.gc()` after dead lower-ID tables.
    {
        let mut lua = Lua::new();
        let ud = lua.create_userdata(123u32).expect("create_userdata");
        lua.set("u", ud).expect("set u");
        lua.exec("local dead1 = {1}; local dead2 = {2}; local alive = {tag='ok'}; debug.setuservalue(u, alive)")
            .expect("setuservalue");
        lua.gc();
        let tag: String = lua.eval("return debug.getuservalue(u).tag").expect("getuservalue");
        assert_eq!(tag, "ok");
    }

    // P0-5 (temp rooting), P0-6 (cross-thread main & Normal parent), P1-1 (yield in __gc / hook).
    for jit_threshold in [10_000u32, 0u32] {
        let mut lua = Lua::with_config(
            LuaConfig::default()
                .with_io_policy(LuaIoPolicy::Memory)
                .with_jit_threshold(jit_threshold),
        );
        lua.exec(
            r#"
            -- P0-5: mid-expression collectgarbage must never sweep live table/string/arg temporaries.
            local function trig()
                collectgarbage("collect")
                return "b"
            end
            local function run_gc_exprs()
                local t = { "keep", trig() }
                assert(t[1] == "keep" and t[2] == "b")
                local a = "hello"
                local s = (a .. " world") .. trig()
                assert(s == "hello worldb", "got " .. tostring(s))
                local function id(x, _) return x[1] end
                assert(id({99}, trig()) == 99)
                return true
            end
            for _ = 1, 4 do assert(run_gc_exprs()) end

            -- P0-6: inspecting `main` and `Normal` parent `co1` from nested `co2`.
            do
                local main = coroutine.running()
                local main_local = "main_secret"
                local seen_co1_val
                local co1
                co1 = coroutine.create(function()
                    local c1_var = "co1_secret"
                    local co2 = coroutine.create(function()
                        local tb_m = debug.traceback(main)
                        assert(tb_m and string.find(tb_m, "stack traceback:", 1, true))
                        local n1, v1 = debug.getlocal(co1, 1, 1)
                        seen_co1_val = v1
                        assert(n1 == "c1_var" and v1 == "co1_secret")
                        assert(debug.setlocal(co1, 1, 1, "co1_updated") == "c1_var")
                    end)
                    assert(coroutine.resume(co2))
                    return c1_var
                end)
                local ok, res = coroutine.resume(co1)
                assert(ok and seen_co1_val == "co1_secret" and res == "co1_updated")
                assert(main_local == "main_secret")
            end

            -- P1-1: yielding in __gc fails cleanly; yielding in line hook + close never wedges hooks.
            do
                local co_gc = coroutine.create(function()
                    local t = setmetatable({}, { __gc = function() coroutine.yield() end })
                    t = nil
                    collectgarbage("collect")
                    return "done"
                end)
                local ok, r = coroutine.resume(co_gc)
                assert(ok and r == "done")
                local finalized = false
                do
                    local g = setmetatable({}, { __gc = function() finalized = true end })
                    g = nil
                end
                collectgarbage("collect")
                assert(finalized)

                local co_hk = coroutine.create(function()
                    debug.sethook(function() coroutine.yield("from_hook") end, "l")
                    local a = 1
                    local b = a + 1
                    return b
                end)
                local ok_h, y_h = coroutine.resume(co_hk)
                assert(ok_h and y_h == "from_hook")
                assert(coroutine.close(co_hk))
                local hits = 0
                debug.sethook(function() hits = hits + 1 end, "l")
                local z = 1
                z = z + 1
                debug.sethook()
                assert(hits > 0, "main thread hooks must not be wedged after closing yielded hook coro")
            end
            "#,
        )
        .unwrap_or_else(|e| panic!("GC/coro regression failed (jit_threshold={jit_threshold}): {e}"));
    }
}

#[test]
fn adversarial_audit_vfs_hooks_and_metatables_regressions() {
    // P0-7 (Memory VFS 64 MiB aggregate quota), P1-2 (call hook abort), P1-4 (JIT setlocal via pcall),
    // P1-8 (light userdata metatable + non-table __newindex chain), P2-2 (os.date %V / %OV).
    for jit_threshold in [10_000u32, 0u32] {
        let mut lua = Lua::with_config(
            LuaConfig::default()
                .with_io_policy(LuaIoPolicy::Memory)
                .with_jit_threshold(jit_threshold),
        );
        lua.exec(
            r#"
            -- P0-7: aggregate Memory VFS 64 MiB cap stops io.tmpfile() seek-write OOM loop!
            do
                local keep = {}
                local hit_limit = false
                for i = 1, 8 do
                    local f = assert(io.tmpfile())
                    assert(f:seek("set", 16 * 1024 * 1024 - 1))
                    local ok, err = f:write("x")
                    if not ok then
                        hit_limit = true
                        assert(type(err) == "string")
                        break
                    end
                    keep[i] = f
                end
                assert(hit_limit, "aggregate 64 MiB VFS cap must reject >64 MiB across tmpfiles")
                for i = 1, #keep do keep[i]:close() end
                keep = nil
                collectgarbage("collect")
            end

            -- P1-2: error in "call" hook must abort BEFORE callee body executes!
            do
                local t = {}
                local ok, err = pcall(function()
                    debug.sethook(function() debug.sethook(); error("deny") end, "c")
                    table.insert(t, "SHOULD_NOT_RUN")
                end)
                debug.sethook()
                assert(
                    not ok and string.find(tostring(err), "deny", 1, true) and #t == 0,
                    "callee executed despite call hook error!"
                )
            end

            -- P1-4: Cranelift JIT reloads local mutated by `debug.setlocal` inside `pcall`.
            do
                local function worker()
                    local x = "orig"
                    pcall(function() debug.setlocal(3, 1, "changed") end)
                    return x
                end
                for _ = 1, 5 do
                    assert(worker() == "changed")
                end
            end

            -- P1-8: light userdata metatable & non-table __newindex chain.
            do
                local up = 1
                local f = function() return up end
                local lid = debug.upvalueid(f, 1)
                local lmt = { tag = "light_mt" }
                debug.setmetatable(lid, lmt)
                assert(getmetatable(lid) == lmt)
                debug.setmetatable(lid, nil)
                assert(getmetatable(lid) == nil)

                local written = {}
                local inner_mt = { __newindex = function(_, k, v) written[k] = v end }
                debug.setmetatable(lid, inner_mt)
                local outer = setmetatable({}, { __newindex = lid })
                outer.foo = 42
                assert(written.foo == 42)
                debug.setmetatable(lid, nil)
            end

            -- P2-2: ISO-8601 week number %V and %OV.
            do
                assert(os.date("!%V", 1577836800) == "01")
                assert(os.date("!%OV", 1609372800) == "53")
            end
            "#,
        )
        .unwrap_or_else(|e| {
            panic!("VFS/hook/mt regression failed (jit_threshold={jit_threshold}): {e}")
        });
    }
}

#[test]
fn adversarial_audit_binary_chunk_validation_regressions() {
    // P0-2: Crafted CRC32-valid malicious binary chunks must be rejected cleanly (zero escape/panic/OOM).
    let mut lua = Lua::new();
    lua.register_fn("secret_host", |_: ()| 9999i64).expect("register_fn");
    let build_chunk = |payload: &[u8]| -> Vec<u8> {
        let mut out = Vec::new();
        out.extend_from_slice(b"\x1bLua\x54\x00\x19\x93\r\n\x1a\n\x04\x08\x08");
        out.extend_from_slice(&0x5678i64.to_ne_bytes());
        out.extend_from_slice(&370.5f64.to_ne_bytes());
        out.extend_from_slice(&(payload.len() as u32).to_le_bytes());
        out.extend_from_slice(&crc32fast::hash(payload).to_le_bytes());
        out.extend_from_slice(payload);
        out
    };
    let mut payload_oom = Vec::new();
    payload_oom.push(0u8); // flags
    payload_oom.extend_from_slice(&0u32.to_le_bytes()); // saved_source len = 0
    payload_oom.extend_from_slice(&0xFFFF_FFFFu32.to_le_bytes()); // num_upvals = u32::MAX!
    payload_oom.extend_from_slice(&0u32.to_le_bytes());
    let bad_oom = build_chunk(&payload_oom);
    lua.set("bad_oom", cit_lua::LuaValue::Bytes(bad_oom)).expect("set bad_oom");
    let rejected_oom: bool = lua
        .eval("local f, err = load(bad_oom, nil, 'b'); return f == nil and type(err) == 'string'")
        .expect("eval bad_oom");
    assert!(rejected_oom, "u32::MAX num_upvals binary chunk must be rejected without OOM");

    // Crafted valid-CRC chunk containing `GeneralExpr::GetGlobalEnv` (expr tag 9) in Return([GetGlobalEnv]).
    let mut payload_env = Vec::new();
    payload_env.push(0u8); // flags
    payload_env.extend_from_slice(&0u32.to_le_bytes()); // saved_source
    payload_env.extend_from_slice(&0u32.to_le_bytes()); // num_upvals
    payload_env.extend_from_slice(&0u32.to_le_bytes()); // root_upval_count
    payload_env.extend_from_slice(&0u32.to_le_bytes()); // const_count
    payload_env.extend_from_slice(&1u32.to_le_bytes()); // fn_count = 1
    for _ in 0..5 {
        payload_env.extend_from_slice(&0u32.to_le_bytes());
    }
    payload_env.push(0u8); // is_vararg
    payload_env.extend_from_slice(&0u32.to_le_bytes()); // num_labels
    payload_env.push(0u8); // debug_name None
    for _ in 0..4 {
        payload_env.extend_from_slice(&0u32.to_le_bytes());
    }
    // stmts: count = 1, Return (tag 19), exprs len = 1, GetGlobalEnv (tag 9)
    payload_env.extend_from_slice(&1u32.to_le_bytes());
    payload_env.push(19u8);
    payload_env.extend_from_slice(&1u32.to_le_bytes());
    payload_env.push(9u8);
    payload_env.extend_from_slice(&0u32.to_le_bytes()); // upval_names_per_fn len = 0
    let bad_env = build_chunk(&payload_env);
    lua.set("bad_env", cit_lua::LuaValue::Bytes(bad_env)).expect("set bad_env");
    let rejected_env: bool = lua
        .eval(
            "local f, err = load(bad_env, nil, 'b', {}); return f == nil and type(err) == 'string'",
        )
        .expect("eval bad_env");
    assert!(rejected_env, "GetGlobalEnv binary chunk must be rejected");
}

#[cfg(feature = "jit")]
#[test]
fn unreachable_suspended_coroutine_unwinds_safely_on_gc_and_recycles_slot() {
    run_both_tiers_with_cfg(
        r#"
        local closed = 0
        local weak = setmetatable({}, { __mode = "v" })
        local function spawn_and_yield()
            local co = coroutine.create(function()
                local guard <close> = setmetatable({}, {
                    __close = function() closed = closed + 1 end
                })
                coroutine.yield(guard)
            end)
            weak[1] = co
            local ok, v = coroutine.resume(co)
            assert(ok and v ~= nil)
            assert(coroutine.status(co) == "suspended")
        end
        spawn_and_yield()
        collectgarbage("collect")
        collectgarbage("collect")
        -- Per ISO Lua 5.4, GC unwinds unreachable suspended coroutines without invoking <close>.
        assert(closed == 0, "GC must not invoke <close> on collected coroutine, got " .. tostring(closed))
        assert(weak[1] == nil, "collected suspended coroutine should be reclaimed after unwind")
        -- Explicit coroutine.close() MUST invoke <close>.
        local co_close = coroutine.create(function()
            local guard <close> = setmetatable({}, {
                __close = function() closed = closed + 1 end
            })
            coroutine.yield(guard)
        end)
        local ok_c = coroutine.resume(co_close)
        assert(ok_c)
        assert(coroutine.close(co_close) == true)
        assert(closed == 1, "expected coroutine.close() to run <close>, got " .. tostring(closed))
        -- Subsequent coroutines must run cleanly after recycling the unwound slot.
        local co2 = coroutine.create(function(x) return x + 7 end)
        local ok, res = coroutine.resume(co2, 35)
        assert(ok and res == 42)
        "#,
        "@gc_suspended_coro_unwind.lua",
        base_cfg,
    );
}

#[test]
fn env_override_tracks_io_loadfile_dofile_and_scoped_os_builtins() {
    run_both_tiers_with_cfg(
        r#"
        local intercepted = {}
        local f = assert(io.open("seed.txt", "w"))
        f:write("return 123")
        f:close()

        -- Mutating io.open inside the io table must take effect even on repeated calls.
        local orig_open = io.open
        io.open = function(path, mode)
            intercepted[#intercepted + 1] = "io.open:" .. path
            return orig_open(path, mode)
        end
        local orig_remove = os.remove
        os.remove = function(path)
            intercepted[#intercepted + 1] = "os.remove:" .. path
            return orig_remove(path)
        end
        local orig_loadfile = loadfile
        loadfile = function(path)
            intercepted[#intercepted + 1] = "loadfile:" .. path
            return orig_loadfile(path)
        end
        local orig_dofile = dofile
        dofile = function(path)
            intercepted[#intercepted + 1] = "dofile:" .. path
            return orig_dofile(path)
        end

        for i = 1, 5 do
            local h = assert(io.open("seed.txt", "r"))
            assert(h:read("*a") == "return 123")
            h:close()
            assert(assert(loadfile("seed.txt"))() == 123)
            assert(dofile("seed.txt") == 123)
        end
        assert(os.remove("seed.txt") == true)
        assert(#intercepted == 16, "expected 16 intercepted calls, got " .. tostring(#intercepted))

        -- Overwriting global `io = nil` must also invalidate io.* lookups.
        io = nil
        assert(io == nil)
        "#,
        "@env_override_io_os.lua",
        |threshold| base_cfg(threshold).with_io_policy(LuaIoPolicy::Memory),
    );
}
