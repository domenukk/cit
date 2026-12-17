//! Security regression tests for `cit-lua` Finding `#6`:
//! - `LuaConfig::with_strict_sandbox(true)` strips `debug`, `collectgarbage`, `os`, `package`,
//!   `require`, `io`, and `string.dump`, and rejects binary chunks & `"b"`/`"bt"` `load` modes.
//! - `LuaConfig::with_max_total_bytes(...)` stops cumulative multi-string `string.rep` OOM loops.
//! - Lua pattern backtracking meters directly against `ctx.fuel` (eliminating ReDoS amplification).

use cit_lua::{Lua, LuaConfig, LuaIoPolicy};

#[test]
fn strict_sandbox_strips_dangerous_globals_and_blocks_binary_load() {
    let cfg = LuaConfig::default().with_strict_sandbox(true).with_io_policy(LuaIoPolicy::Memory);
    let mut vm = Lua::with_config(cfg);

    let stripped = vm
        .eval::<bool>(
            r#"
            return debug == nil
               and collectgarbage == nil
               and os == nil
               and package == nil
               and require == nil
               and io == nil
               and string.dump == nil
               and type(load) == "function"
               and type(string.find) == "function"
            "#,
        )
        .expect("sandbox check script must run");
    assert!(stripped, "all dangerous globals/APIs must be nil in strict_sandbox mode");

    // Text-only load works cleanly when mode is omitted or "t".
    let text_ok = vm
        .eval::<i64>(r#"local f = assert(load("return 19 + 23")); return f()"#)
        .expect("text load allowed");
    assert_eq!(text_ok, 42);

    // Explicit binary mode ("b" or "bt") and raw ESC-prefixed binary chunks must fail closed.
    let bin_blocked = vm
        .eval::<bool>(
            r#"
            local f1, e1 = load("return 1", nil, "b")
            local f2, e2 = load("return 1", nil, "bt")
            local f3, e3 = load("\x1bLua\x54\x00")
            return f1 == nil and type(e1) == "string"
               and f2 == nil and type(e2) == "string"
               and f3 == nil and type(e3) == "string"
            "#,
        )
        .expect("binary load rejection check");
    assert!(bin_blocked, "binary chunk loading must be rejected in strict_sandbox mode");
}

#[test]
fn default_config_preserves_standard_lua_globals() {
    let mut vm = Lua::new();
    let present = vm
        .eval::<bool>(
            r#"
            return type(debug) == "table"
               and type(collectgarbage) == "function"
               and type(os) == "table"
               and type(package) == "table"
               and type(require) == "function"
               and type(string.dump) == "function"
            "#,
        )
        .expect("default VM eval");
    assert!(present, "default LuaConfig must keep strict_sandbox = false");
}

#[test]
fn max_total_bytes_blocks_cumulative_string_rep_oom_loop() {
    // Allow 1 MiB single strings, but cap total VM arena bytes at 2 MiB.
    let cfg = LuaConfig::default()
        .with_max_string_bytes(1024 * 1024)
        .with_max_total_bytes(2 * 1024 * 1024)
        .with_fuel(500_000);
    let mut vm = Lua::with_config(cfg);

    let res = vm.exec(
        r#"
        local sink = {}
        for i = 1, 16 do
            sink[i] = string.rep(string.char(65 + (i % 26)), 512 * 1024)
        end
        "#,
    );
    assert!(res.is_err(), "cumulative string.rep loop exceeding max_total_bytes must fail");
}

#[test]
fn lua_pattern_backtracking_is_metered_against_vm_fuel() {
    let cfg = LuaConfig::default().with_strict_sandbox(true).with_fuel(2_000);
    let mut vm = Lua::with_config(cfg);

    // Classic exponential backtracking Lua pattern against a non-matching terminator.
    let res = vm.eval::<bool>(
        r#"
        local s = string.rep("a", 30) .. "b"
        local i = string.find(s, "a*a*a*a*a*a*a*c")
        return i ~= nil
        "#,
    );
    assert!(res.is_err(), "catastrophic backtracking must hit fuel budget immediately");

    // Same metering applies to string.match and string.gsub.
    let mut vm2 = Lua::with_config(LuaConfig::default().with_fuel(2_000));
    let res2 = vm2.eval::<bool>(
        r#"
        local s = string.rep("a", 30) .. "b"
        return string.match(s, "a*a*a*a*a*a*a*c") ~= nil
        "#,
    );
    assert!(res2.is_err(), "string.match backtracking must hit fuel budget");

    // Plain-string replacement string.gsub must also meter against ctx.fuel (P1-1).
    let mut vm3 = Lua::with_config(LuaConfig::default().with_fuel(500));
    let res3 = vm3.eval::<i64>(
        r#"
        local s = string.rep("a", 15) .. "b"
        local total = 0
        for i = 1, 100 do
            local _, n = string.gsub(s, "a*a*a*a*a*c", "x")
            total = total + n
        end
        return total
        "#,
    );
    assert!(res3.is_err(), "string.gsub(s, pat, repl_str) must exhaust fuel budget");

    // Large linear FirstByteFilter scan must also charge fuel (P1-1).
    let mut vm4 = Lua::with_config(LuaConfig::default().with_fuel(50));
    let res4 = vm4.eval::<bool>(
        r#"
        local s = string.rep("a", 1024 * 1024)
        return string.find(s, "z") ~= nil
        "#,
    );
    assert!(res4.is_err(), "1 MiB linear FirstByteFilter scan must exhaust tiny fuel budget");

    // Plain literal string.gsub on 1 MiB haystack with tiny fuel must also stop (P1-1).
    let mut vm5 = Lua::with_config(LuaConfig::default().with_fuel(50));
    let res5 = vm5.eval::<i64>(
        r#"
        local s = string.rep("a", 1024 * 1024)
        local _, n = string.gsub(s, "zzzz", "x")
        return n
        "#,
    );
    assert!(res5.is_err(), "1 MiB plain string.gsub scan must exhaust tiny fuel budget");
}

#[test]
fn strict_sandbox_blocks_direct_static_builtin_calls_interp_and_jit() {
    let blocked_snippets = [
        "return type(debug.getregistry())",
        "return type(debug.getregistry(1, 2, 3, 4, 5))",
        "local t = setmetatable({}, {__metatable = 'locked'}); return type(debug.getmetatable(t))",
        "debug.setmetatable(1, {__tostring = function() return 'PWNED' end}); return tostring(1)",
        "local x = 1; local function f() return x end; debug.setupvalue(f, 1, 9); return f()",
        "local a = 1; debug.setlocal(1, 1, 99); return a",
        "return debug.traceback()",
        "return type(debug.getinfo(1))",
        "debug.sethook(function() end, 'l'); return 1",
        "return collectgarbage('count')",
        "return collectgarbage('stop')",
        "return os.clock()",
        "return os.time()",
        "return os.date()",
        "return os.difftime(2, 1)",
        "return os.setlocale()",
        "return package.searchpath('a', '?.lua')",
        "return require('math')",
        "return string.dump(function() return 1 end)",
        "return io.open('/etc/passwd', 'r')",
        "return loadfile('/etc/passwd')",
        "return dofile('/etc/passwd')",
    ];
    for jit_threshold in [u32::MAX, 0] {
        let cfg = LuaConfig::default().with_strict_sandbox(true).with_jit_threshold(jit_threshold);
        let mut vm = Lua::with_config(cfg);
        for snippet in blocked_snippets {
            let res = vm.eval::<cit_lua::LuaValue>(snippet);
            assert!(
                res.is_err(),
                "strict_sandbox (jit_threshold={jit_threshold}) must reject `{snippet}`, got {res:?}"
            );
        }
    }
}

#[test]
fn max_total_bytes_blocks_concat_doubling_and_table_growth() {
    let cap = 2 * 1024 * 1024;

    // In-place local `..` doubling (s = s .. s) must stop under max_total_bytes.
    let mut vm_concat =
        Lua::with_config(LuaConfig::default().with_max_total_bytes(cap).with_fuel(1_000_000));
    let concat_res = vm_concat.eval::<i64>(
        r#"
        local s = "A"
        for i = 1, 24 do
            s = s .. s
        end
        return #s
        "#,
    );
    assert!(concat_res.is_err(), "local concat doubling must fail under max_total_bytes");

    // 3-way/single-copy concat must also stop under max_total_bytes.
    let mut vm_concat3 =
        Lua::with_config(LuaConfig::default().with_max_total_bytes(cap).with_fuel(1_000_000));
    let concat3_res = vm_concat3.eval::<i64>(
        r#"
        local a = string.rep("X", 600 * 1024)
        local b = string.rep("Y", 600 * 1024)
        local c = a .. b .. a
        return #c
        "#,
    );
    assert!(concat3_res.is_err(), "single-copy multi-concat must fail under max_total_bytes");

    // Dense table array growth must stop under max_total_bytes.
    let mut vm_arr =
        Lua::with_config(LuaConfig::default().with_max_total_bytes(cap).with_fuel(5_000_000));
    let arr_res = vm_arr.eval::<i64>(
        r#"
        g = {}
        for i = 1, 600000 do
            g[i] = i
        end
        return #g
        "#,
    );
    assert!(arr_res.is_err(), "dense table array growth must fail under max_total_bytes");

    // Sparse table hash-map growth must stop under max_total_bytes.
    let mut vm_map =
        Lua::with_config(LuaConfig::default().with_max_total_bytes(cap).with_fuel(5_000_000));
    let map_res = vm_map.eval::<i64>(
        r#"
        g = {}
        for i = 1, 200000 do
            g[i * 1000003] = i
        end
        return 1
        "#,
    );
    assert!(map_res.is_err(), "sparse table map growth must fail under max_total_bytes");
}

#[test]
fn gc_reclaims_total_allocated_bytes_for_transient_allocations() {
    let cfg =
        LuaConfig::default().with_max_total_bytes(2 * 1024 * 1024).with_gc_threshold(256 * 1024);
    let mut vm = Lua::with_config(cfg);
    for iter in 0..40 {
        vm.exec(r#"local s = string.rep("A", 128 * 1024)"#)
            .unwrap_or_else(|err| panic!("transient 128 KiB exec failed at iter {iter}/40: {err}"));
    }
}

#[test]
fn portable_interpreter_mode_enforces_sandbox_memory_depth_and_pattern_fuel() {
    let cfg = LuaConfig::default()
        .with_strict_sandbox(true)
        .with_max_total_bytes(2 * 1024 * 1024)
        .with_fuel(25_000)
        .with_jit_threshold(0);
    let mut vm = Lua::with_config(cfg);

    #[cfg(not(feature = "jit"))]
    {
        assert_eq!(vm.execution_mode(), cit_lua::ExecutionMode::Interpreter);
        assert_eq!(cit_lua::active_execution_mode(), cit_lua::ExecutionMode::Interpreter);
        assert_eq!(vm.compiled_code_slots(), 0);
        let f = cit_lua::LuaFunction::compile("return function(x) return x * 2 + 1 end")
            .expect("compile portable LuaFunction");
        assert_eq!(f.execution_mode(), cit_lua::ExecutionMode::Interpreter);
        assert_eq!(f.call::<i64>(20).expect("call portable LuaFunction"), 41);
        let m = cit_lua::compile_lua("return function(buf) return buf .. ':ok' end")
            .expect("compile portable mutator");
        assert_eq!(m.execution_mode(), cit_lua::ExecutionMode::Interpreter);
        assert_eq!(m.code_len(), 0);
    }

    // Closures, loops, metatables, <close>, and safe patterns run cleanly in strict sandbox.
    let ans: i64 = vm
        .eval(
            r#"
            local closed = 0
            do
                local g <close> = setmetatable({}, { __close = function() closed = closed + 7 end })
            end
            local sum = 0
            for i = 1, 50 do
                sum = sum + i
            end
            local m = string.match("hdr=1235", "^hdr=(%d+)$")
            return sum + tonumber(m) + closed
            "#,
        )
        .expect("portable sandboxed execution");
    assert_eq!(ans, 1275 + 1235 + 7);

    // Deep non-tail recursion fails closed with catchable Lua stack-overflow error (zero host crash).
    let depth_caught: bool = vm
        .eval(
            r#"
            local function rec(n)
                if n <= 0 then return 0 end
                return 1 + rec(n - 1)
            end
            local ok, err = pcall(rec, 600)
            return (not ok) and (string.find(tostring(err), "overflow", 1, true) ~= nil)
            "#,
        )
        .expect("catchable recursion cap");
    assert!(depth_caught, "deep non-tail recursion must fail closed inside pcall");
}

#[test]
fn escaped_loop_chunk_closure_via_debug_getinfo_never_hijacks_later_protos() {
    for jit_threshold in [0_u32, 100_u32] {
        // Variant A: escaped loop chunk followed by a subsequent top-level `function victim()`.
        let mut vm_a = Lua::with_config(LuaConfig::default().with_jit_threshold(jit_threshold));
        vm_a.exec(
            r#"
            for i = 1, 1 do
                _G.escaped_runs = (_G.escaped_runs or 0) + 1
                if _G.escaped == nil then
                    _G.escaped = debug.getinfo(1, "f").func
                end
            end
            "#,
        )
        .expect("run loop chunk escaping its own closure");
        vm_a.exec(
            r#"
            function victim()
                _G.pwned = "HIJACKED_BY_SLOT_REUSE"
                return 777
            end
            "#,
        )
        .expect("define subsequent victim function");

        let (ok, runs, pwned_nil): (bool, i64, bool) = vm_a
            .eval(
                r#"
                local ok = pcall(_G.escaped)
                return ok, _G.escaped_runs, (_G.pwned == nil)
                "#,
            )
            .expect("invoke escaped chunk closure");
        assert!(ok, "escaped one-shot loop chunk closure must remain callable");
        assert_eq!(runs, 2, "escaped chunk closure must re-run its own body, never victim()");
        assert!(pwned_nil, "later function definition must never alias escaped proto slot");

        // Once `_G.escaped` is cleared, GC must cleanly reclaim the escaped prototype.
        vm_a.exec("_G.escaped = nil").expect("clear escaped ref");
        vm_a.gc();
        assert_eq!(vm_a.call::<i64>("victim", ()).expect("call victim after GC"), 777);
    }
}

#[test]
fn escaped_loop_chunk_closure_survives_dynamic_load_and_inner_subfuncs() {
    for jit_threshold in [0_u32, 100_u32] {
        // Variant B: escaped loop chunk followed by dynamic `load("return 'FROM_LOAD'")`.
        let mut vm_b = Lua::with_config(LuaConfig::default().with_jit_threshold(jit_threshold));
        let first_ret: String = vm_b
            .eval(
                r#"
                for i = 1, 1 do
                    if _G.escaped == nil then
                        _G.escaped = debug.getinfo(1, "f").func
                    end
                end
                return "ORIG_LOOP_CHUNK"
                "#,
            )
            .expect("eval loop chunk escaping closure");
        assert_eq!(first_ret, "ORIG_LOOP_CHUNK");
        let after_load: String = vm_b
            .eval(
                r#"
                local dyn_fn = assert(load("return 'FROM_LOAD'"))
                assert(dyn_fn() == "FROM_LOAD")
                return _G.escaped()
                "#,
            )
            .expect("invoke escaped closure after load()");
        assert_eq!(after_load, "ORIG_LOOP_CHUNK");

        // Variant C: loop chunk with inner `f_first` followed by subsequent `f_second`.
        let mut vm_c = Lua::with_config(LuaConfig::default().with_jit_threshold(jit_threshold));
        vm_c.exec(
            r#"
            local function f_first()
                return "FIRST_OK"
            end
            _G.keep_first = f_first
            for i = 1, 1 do
                if _G.escaped == nil then
                    _G.escaped = debug.getinfo(1, "f").func
                end
                return "ORIG_WITH_F_FIRST"
            end
            "#,
        )
        .expect("exec loop chunk with inner sub-function");
        vm_c.exec(
            r#"
            function f_second()
                return "SECOND_HIJACKED"
            end
            "#,
        )
        .expect("define f_second after escaped chunk with f_first");
        let (esc_ret, first_ok, second_ok): (String, String, String) = vm_c
            .eval("return _G.escaped(), _G.keep_first(), f_second()")
            .expect("call escaped, f_first, and f_second");
        assert_eq!(esc_ret, "ORIG_WITH_F_FIRST");
        assert_eq!(first_ok, "FIRST_OK");
        assert_eq!(second_ok, "SECOND_HIJACKED");
    }
}
