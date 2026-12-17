//! Comprehensive integration tests verifying [`cit_lua::Lua`], [`cit_lua::LuaFunction`],
//! [`cit_lua::LuaTable`], [`cit_lua::LuaBytes`], [`cit_lua::LuaMultiValue`], and ISO Lua 5.4
//! `print(...)` as a pure-Rust, zero-C-dependency replacement for C Lua bindings.

use std::collections::{BTreeMap, HashMap};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;

use cit_lua::{
    eval_lua_value_with_host, Lua, LuaBytes, LuaConfig, LuaError, LuaFunction, LuaHostRegistry,
    LuaMultiValue, LuaPrintMode, LuaTable, LuaValue,
};

#[test]
fn lua_vm_config_tables_globals_and_type_conversions() {
    let mut lua = Lua::new();
    let mut cfg = LuaTable::new();
    cfg.set("host", "127.0.0.1").unwrap();
    cfg.set("port", 8080_u16).unwrap();
    cfg.set("tls", true).unwrap();
    cfg.set("timeout_s", 2.5_f64).unwrap();
    cfg.set("tags", vec!["edge", "prod", "v2"]).unwrap();
    cfg.set("raw_key", LuaBytes::from(b"\x00\xFF\xFE\x01")).unwrap();
    lua.set("cfg", &cfg).unwrap();

    assert!(lua.contains("cfg"));
    assert!(!lua.contains("missing_global"));
    assert_eq!(lua.get_opt::<i64>("missing_global").unwrap(), None);

    let extracted: LuaTable = lua.get("cfg").unwrap();
    assert_eq!(extracted.get::<String>("host").unwrap(), "127.0.0.1");
    assert_eq!(extracted.get::<u16>("port").unwrap(), 8080);
    assert!(extracted.get::<bool>("tls").unwrap());
    assert_eq!(extracted.get::<f64>("timeout_s").unwrap(), 2.5);
    assert_eq!(extracted.get::<Vec<String>>("tags").unwrap(), vec!["edge", "prod", "v2"]);
    assert_eq!(extracted.get::<LuaBytes>("raw_key").unwrap().as_slice(), b"\x00\xFF\xFE\x01");
    assert_eq!(extracted.get_opt::<String>("nope").unwrap(), None);

    // Typed Rust collection roundtrips (BTreeMap, HashMap, fixed arrays, Option, LuaBytes).
    let mut weights = BTreeMap::new();
    weights.insert(String::from("alpha"), 3_i64);
    weights.insert(String::from("beta"), 7_i64);
    lua.set("weights", weights).unwrap();
    lua.set("rgb", [255_u8, 128_u8, 64_u8]).unwrap();

    let total: i64 = lua.eval("weights.alpha + weights.beta + rgb[1] + rgb[2] + rgb[3]").unwrap();
    assert_eq!(total, 10 + 255 + 128 + 64);

    let map_back: HashMap<String, i64> = lua.eval("{ a = 1, b = 2, c = 3 }").unwrap();
    assert_eq!(map_back.get("b"), Some(&2));
    assert_eq!(map_back.len(), 3);

    let arr_back: [i32; 3] = lua.get("rgb").unwrap();
    assert_eq!(arr_back, [255, 128, 64]);

    // Non-UTF-8 string fails String::from_lua with a clear error but succeeds with LuaBytes.
    assert!(lua.eval::<String>(r#"return "\x00\xff\x80""#).is_err());
    assert_eq!(
        lua.eval::<LuaBytes>(r#"return "\x00\xff\x80""#).unwrap().as_slice(),
        b"\x00\xff\x80"
    );

    // Removing a global clears it cleanly.
    let removed = lua.remove("weights").unwrap();
    assert!(removed.as_table().is_some());
    assert!(!lua.contains("weights"));
    assert_eq!(lua.eval::<Option<i64>>("weights").unwrap(), None);
}

#[test]
fn lua_vm_persistent_closures_metatables_dotted_modules_and_aliasing() {
    let mut lua = Lua::new();
    lua.set("tax_rate", 0.2_f64).unwrap();

    lua.exec(
        r#"
        print("loaded-once")
        local call_count = 0

        local function make_counter(start)
            local v = start
            return function(step)
                v = v + (step or 1)
                return v
            end
        end
        c1 = make_counter(100)
        c2 = make_counter(200)

        Vec = {}
        Vec.__index = Vec
        function Vec.new(x, y)
            return setmetatable({ x = x, y = y }, Vec)
        end
        function Vec:add(other)
            return Vec.new(self.x + other.x, self.y + other.y)
        end
        function Vec:len2()
            return self.x * self.x + self.y * self.y
        end
        origin = Vec.new(3, 4)

        function price_with_tax(amount)
            call_count = call_count + 1
            return amount * (1.0 + tax_rate), call_count
        end

        M = { sub = { factor = 10 } }
        function M.sub.scale(x)
            return x * M.sub.factor
        end

        callable_obj = setmetatable({ bias = 5 }, {
            __call = function(self, a, b)
                return self.bias + a * b
            end
        })

        shared_list = { 10, 20 }
        shared_alias = shared_list
    "#,
    )
    .unwrap();

    assert_eq!(lua.take_output(), "loaded-once\n");
    assert!(lua.has_function("price_with_tax"));
    assert!(lua.has_function("M.sub.scale"));
    assert!(lua.has_function("callable_obj"));
    assert!(!lua.has_function("origin"));
    assert!(!lua.has_function("nonexistent.fn"));

    // Repeated native calls preserve closure upvalues without re-running exec side effects.
    let (p1, n1): (f64, i64) = lua.call("price_with_tax", 100.0).unwrap();
    assert!((p1 - 120.0).abs() < 1e-9 && n1 == 1);
    lua.set("tax_rate", 0.1_f64).unwrap();
    let (p2, n2): (f64, i64) = lua.call("price_with_tax", 100.0).unwrap();
    assert!((p2 - 110.0).abs() < 1e-9 && n2 == 2);

    // Distinct closure instances preserve independent private upvalues.
    assert_eq!(lua.call::<i64>("c1", 5).unwrap(), 105);
    assert_eq!(lua.call::<i64>("c1", ()).unwrap(), 106);
    assert_eq!(lua.call::<i64>("c2", 10).unwrap(), 210);
    assert_eq!(lua.call::<i64>("c1", 4).unwrap(), 110);

    // Metatables and OOP methods persist across chunks.
    assert_eq!(lua.eval::<i64>("origin:add(Vec.new(3, 4)):len2()").unwrap(), 100);

    // Dotted module calls + live mutation + __call tables.
    assert_eq!(lua.call::<i64>("M.sub.scale", 7).unwrap(), 70);
    lua.exec("M.sub.factor = 20").unwrap();
    assert_eq!(lua.call::<i64>("M.sub.scale", 7).unwrap(), 140);
    assert_eq!(lua.call::<i64>("callable_obj", (6, 7)).unwrap(), 47);

    // Table reference identity persists across chunks.
    lua.exec("table.insert(shared_alias, 30)").unwrap();
    assert_eq!(lua.eval::<Vec<i64>>("shared_list").unwrap(), vec![10, 20, 30]);

    // Earlier `print("loaded-once")` was never re-triggered.
    assert_eq!(lua.take_output(), "");
}

#[test]
fn lua_vm_multi_args_multi_returns_nil_holes_and_precompiled_chunks() {
    let mut lua = Lua::new();
    lua.exec(
        r#"
        function sum8(a, b, c, d, e, f, g, h)
            return (a or 0) + (b or 0) + (c or 0) + (d or 0)
                + (e or 0) + (f or 0) + (g or 0) + (h or 0)
        end
        function with_holes(x)
            return x, nil, "mid", nil, x * 2
        end
    "#,
    )
    .unwrap();

    // 8 arguments with embedded nil holes (`Option::None`).
    let sum: i64 = lua
        .call("sum8", (1_i64, None::<i64>, 3_i64, 4_i64, None::<i64>, 6_i64, 7_i64, 8_i64))
        .unwrap();
    assert_eq!(sum, 1 + 3 + 4 + 6 + 7 + 8);

    // Multi-return tuple preserving embedded nils.
    let (a, hole1, mid, hole2, doubled): (i64, Option<i64>, String, Option<String>, i64) =
        lua.call("with_holes", 21).unwrap();
    assert_eq!((a, hole1, mid, hole2, doubled), (21, None, String::from("mid"), None, 42));

    // LuaMultiValue + bare multi-expression eval.
    let multi: LuaMultiValue = lua.eval("10, nil, 'end'").unwrap();
    assert_eq!(multi.len(), 3);
    assert_eq!(multi.get::<i64>(0).unwrap(), 10);
    assert_eq!(multi.get::<Option<i64>>(1).unwrap(), None);
    assert_eq!(multi.get::<String>(2).unwrap(), "end");

    // Precompiled chunk executed repeatedly with varargs (`...`).
    let chunk = lua.load_chunk("local a, b, c = ...; return a * b + (c or 0)").unwrap();
    assert_eq!(lua.call_chunk::<i64>(chunk, (6, 7)).unwrap(), 42);
    assert_eq!(lua.call_chunk::<i64>(chunk, (6, 7, 8)).unwrap(), 50);
}

#[test]
fn lua_vm_typed_host_callbacks_modules_errors_panics_and_hot_rebind() {
    let mut lua = Lua::new();
    let counter = Arc::new(AtomicUsize::new(0));
    let counter_clone = Arc::clone(&counter);

    lua.register_fn("add", |(a, b): (i64, i64)| a + b)
        .unwrap()
        .register_fn("divmod", |(a, b): (i64, i64)| (a / b, a % b))
        .unwrap()
        .register_try_fn(
            "safe_div",
            |(a, b): (f64, f64)| {
                if b == 0.0 {
                    Err("division by zero")
                } else {
                    Ok(a / b)
                }
            },
        )
        .unwrap()
        .register_module_fn("app", "bump", move |(): ()| {
            counter_clone.fetch_add(1, Ordering::Relaxed) as i64 + 1
        })
        .unwrap()
        .register_module_try_fn("app", "parse_int", |s: String| s.parse::<i64>())
        .unwrap()
        .register_raw_fn("burn_fuel", |call, _args| {
            call.charge_fuel(500)?;
            Ok(vec![LuaValue::Int(call.remaining_fuel())])
        })
        .unwrap()
        .register_fn("will_panic", |(): ()| -> i64 { panic!("host boom") })
        .unwrap();

    // Registering a new function AFTER defining a Lua caller works seamlessly.
    lua.exec(
        r#"
        function run_late(x)
            return late_double(x) + app.v2(x)
        end
    "#,
    )
    .unwrap();
    lua.register_fn("late_double", |x: i64| x * 2).unwrap();
    lua.register_module_fn("app", "v2", |x: i64| x + 10).unwrap();

    assert_eq!(lua.call::<i64>("run_late", 5).unwrap(), 25);
    assert_eq!(lua.eval::<(i64, i64)>("divmod(47, 5)").unwrap(), (9, 2));
    assert_eq!(lua.eval::<i64>("app.bump() + app.bump()").unwrap(), 3);
    assert_eq!(counter.load(Ordering::Relaxed), 2);
    assert_eq!(lua.eval::<i64>("app.parse_int('12345')").unwrap(), 12345);

    // Fallible host errors are catchable in Lua `pcall`.
    let (ok, err_msg): (bool, String) = lua.eval("pcall(safe_div, 10, 0)").unwrap();
    assert!(!ok && err_msg.contains("division by zero"));
    let (ok2, err_msg2): (bool, String) = lua.eval("pcall(app.parse_int, 'xyz')").unwrap();
    assert!(!ok2 && !err_msg2.is_empty());

    // Host modules remain read-only from Lua even after incremental Rust registration.
    let (mut_ok, mut_err): (bool, String) =
        lua.eval("pcall(function() app.bump = nil end)").unwrap();
    assert!(!mut_ok && mut_err.contains("read-only"));

    // Panics inside Rust host callbacks are isolated and leave the VM healthy.
    let panic_res: Result<i64, LuaError> = lua.eval("will_panic()");
    assert!(matches!(panic_res, Err(LuaError::RuntimeError(ref m)) if m.contains("host boom")));
    assert_eq!(lua.eval::<i64>("add(20, 22)").unwrap(), 42);

    // Rebinding an existing host callback updates live callers in place.
    lua.register_fn("late_double", |x: i64| x * 3).unwrap();
    assert_eq!(lua.call::<i64>("run_late", 5).unwrap(), 30);

    // Explicit host fuel charging triggers deterministic Timeout.
    let timeout_res: Result<i64, LuaError> = lua.eval_with_fuel("burn_fuel()", 100);
    assert!(matches!(timeout_res, Err(LuaError::Timeout { max_fuel: 100 })));
}

#[test]
fn lua_vm_print_capture_tostring_metamethod_and_host_registry_print() {
    let mut lua = Lua::with_config(LuaConfig::default().with_max_output_bytes(64));
    lua.exec(
        r#"
        print("hello", 42, true, nil, 3.5)
        local obj = setmetatable({ name = "widget" }, {
            __tostring = function(self) return "<" .. self.name .. ">" end
        })
        _G.print(obj, _VERSION)
    "#,
    )
    .unwrap();
    assert_eq!(lua.output(), "hello\t42\ttrue\tnil\t3.5\n<widget>\tLua 5.4\n");
    assert_eq!(lua.take_output(), "hello\t42\ttrue\tnil\t3.5\n<widget>\tLua 5.4\n");
    assert_eq!(lua.output(), "");

    // Numeric __tostring return coerces via lua_isstring (`luaL_tolstring`), while non-string/number
    // (`{}`) raises exact Lua 5.4 error, catchable via pcall.
    let (ok, msg): (bool, String) = lua
        .eval(
            r#"
            local num_ok = setmetatable({}, { __tostring = function() return 123 end })
            assert(tostring(num_ok) == "123")
            local bad = setmetatable({}, { __tostring = function() return {} end })
            return pcall(print, bad)
        "#,
        )
        .unwrap();
    assert!(!ok && msg.contains("'__tostring' must return a string"), "got: {msg}");

    // Output byte cap raises catchable error.
    let cap_res = lua.exec(r#"print(string.rep("A", 100))"#);
    assert!(matches!(cap_res, Err(LuaError::RuntimeError(ref m)) if m.contains("64-byte limit")));

    // Custom print callback + discard mode.
    let lines = Arc::new(parking_lot::Mutex::new(Vec::<String>::new()));
    let lines_cb = Arc::clone(&lines);
    lua.on_print(move |line| lines_cb.lock().push(line.to_string()));
    lua.exec(r#"print("one", 1); print("two", 2)"#).unwrap();
    assert_eq!(*lines.lock(), vec!["one\t1", "two\t2"]);

    lua.set_print_mode(LuaPrintMode::Discard);
    lua.exec(r#"print("silenced")"#).unwrap();
    assert_eq!(lua.take_output(), "");

    // Standalone LuaHostRegistry::on_print works with eval_lua_value_with_host too.
    let captured = Arc::new(parking_lot::Mutex::new(Vec::<String>::new()));
    let cap_cb = Arc::clone(&captured);
    let mut host = LuaHostRegistry::new();
    host.on_print(move |line| cap_cb.lock().push(line.to_string()));
    let (v, _) =
        eval_lua_value_with_host(r#"print("standalone", 7); return 99"#, b"", &host).unwrap();
    assert_eq!(v, LuaValue::Int(99));
    assert_eq!(*captured.lock(), vec!["standalone\t7"]);
}

#[cfg(feature = "jit")]
#[test]
fn lua_vm_persistent_coroutines_and_require_modules() {
    let mut lua = Lua::new();
    lua.add_module(
        "mathx",
        r#"
        local M = {}
        function M.square(n) return n * n end
        return M
    "#,
    );

    lua.exec(
        r#"
        local mathx = require("mathx")
        gen = coroutine.create(function(start)
            local a = coroutine.yield(mathx.square(start))
            local b = coroutine.yield(mathx.square(a))
            return a + b
        end)
    "#,
    )
    .unwrap();

    assert_eq!(lua.eval::<String>("coroutine.status(gen)").unwrap(), "suspended");
    let (ok1, v1): (bool, i64) = lua.eval("coroutine.resume(gen, 3)").unwrap();
    assert_eq!((ok1, v1), (true, 9));
    let (ok2, v2): (bool, i64) = lua.eval("coroutine.resume(gen, 5)").unwrap();
    assert_eq!((ok2, v2), (true, 25));
    let (ok3, v3): (bool, i64) = lua.eval("coroutine.resume(gen, 10)").unwrap();
    assert_eq!((ok3, v3), (true, 15));
    assert_eq!(lua.eval::<String>("coroutine.status(gen)").unwrap(), "dead");
}

#[test]
fn lua_vm_sandbox_timeout_recovery_and_gc_endurance() {
    let mut lua = Lua::with_config(LuaConfig::default().with_gc_threshold(512));

    // Forbidden host I/O globals are absent from `_G` and fail at runtime (allowing `if io then`).
    for forbidden in [
        "os.execute('id')",
        "os.getenv('PATH')",
        "io.open('/etc/passwd')",
        "debug.debug()",
        "loadfile('/etc/passwd')",
        "dofile('/etc/passwd')",
    ] {
        assert!(
            matches!(lua.exec(forbidden), Err(LuaError::RuntimeError(_))),
            "expected sandbox runtime rejection for {forbidden}"
        );
    }
    assert!(lua.eval::<bool>("io == nil and loadfile == nil and dofile == nil").unwrap());

    // Infinite loop terminates deterministically via fuel, and the VM remains healthy afterward.
    let timeout = lua.exec_with_fuel("while true do end", 2_000);
    assert!(matches!(timeout, Err(LuaError::Timeout { max_fuel: 2_000 })));
    assert!(lua.last_fuel_used() >= 2_000);

    // Endurance GC test: allocate > 70,000 temporary strings & tables across 1,500 calls
    // (well past MAX_ARENA_ITEMS = 65,536!) while preserving cyclic tables & closures.
    lua.exec(
        r#"
        local kept_count = 0
        cycle = { tag = "alive" }
        cycle.self_ref = cycle

        function churn(i)
            kept_count = kept_count + 1
            local tmp = {}
            for j = 1, 50 do
                tmp[j] = "ephemeral_" .. tostring(i) .. "_" .. tostring(j)
            end
            return #tmp, kept_count, cycle.self_ref.tag
        end
    "#,
    )
    .unwrap();

    for i in 1..=1_500_i64 {
        let (len, cnt, tag): (i64, i64, String) = lua.call("churn", i).unwrap();
        assert_eq!((len, cnt, tag.as_str()), (50, i, "alive"));
    }
    lua.gc();
    assert!(lua.memory_used_bytes() < 512 * 1024);

    // Reset clears user globals while keeping registered host functions and config.
    lua.register_fn("ping", |(): ()| "pong").unwrap();
    lua.reset();
    assert!(!lua.contains("cycle"));
    assert_eq!(lua.eval::<String>("ping()").unwrap(), "pong");
}

#[test]
fn lua_vm_send_across_threads_and_lua_function_concurrent_execution() {
    // 1. `Lua` is `Send`: initialize on main thread, move to worker thread, continue executing.
    let mut lua = Lua::new();
    lua.exec("local acc = 10; function add_acc(x) acc = acc + x; return acc end").unwrap();
    let handle = std::thread::spawn(move || {
        assert_eq!(lua.call::<i64>("add_acc", 5).unwrap(), 15);
        assert_eq!(lua.call::<i64>("add_acc", 27).unwrap(), 42);
        lua
    });
    let mut returned = handle.join().unwrap();
    assert_eq!(returned.call::<i64>("add_acc", 8).unwrap(), 50);

    // 2. `LuaFunction` is `Clone + Send + Sync`: compile once, execute concurrently across threads.
    let poly = LuaFunction::compile(
        r#"
        local scale = 3
        return function(x, y)
            local s = 0
            for i = 1, x do s = s + i end
            return s * scale + y, x + y
        end
    "#,
    )
    .unwrap();

    let mut workers = Vec::new();
    for tid in 0..4_i64 {
        let f = poly.clone();
        workers.push(std::thread::spawn(move || {
            for i in 1..=100_i64 {
                let (val, sum): (i64, i64) = f.call((i, tid)).unwrap();
                let expected = (i * (i + 1) / 2) * 3 + tid;
                assert_eq!((val, sum), (expected, i + tid));
            }
        }));
    }
    for w in workers {
        w.join().unwrap();
    }
}

#[test]
fn lua_config_execution_mode_and_sparse_gap_array_semantics() {
    let cfg = LuaConfig::default().with_fuel(2_000_000).with_seed(99);
    let mut lua = Lua::with_config(cfg);
    assert_eq!(lua.config().default_fuel, 2_000_000);
    assert_eq!(lua.config().seed, 99);
    assert_eq!(lua.execution_mode(), cit_lua::active_execution_mode());

    let f = LuaFunction::compile(
        r#"
        local function fib(n)
            if n <= 1 then return n end
            return fib(n - 1) + fib(n - 2)
        end
        return function(n) return fib(n) end
    "#,
    )
    .expect("compile preamble func");
    assert_eq!(f.execution_mode(), cit_lua::active_execution_mode());
    assert_eq!(f.call::<i64>(12).expect("fib(12)"), 144);

    // Sparse-gap table writes (`comp[4] = true; comp[6] = true; ...`), reverse fill, `pairs`, and
    // map->array promotion when bridging across existing integer map keys.
    let res: (i64, i64, i64) = lua
        .eval(
            r#"
            (function()
                local comp = {}
                for p = 2, 100 do
                    if not comp[p] then
                        local m = p + p
                        while m <= 100 do
                            comp[m] = true
                            m = m + p
                        end
                    end
                end
                local primes = 0
                for i = 2, 100 do
                    if not comp[i] then primes = primes + 1 end
                end

                local rev = {}
                rev[20] = 200
                rev[5] = 50
                rev[4] = 40
                rev[3] = 30
                rev[2] = 20
                rev[1] = 10
                local psum = 0
                for k, v in pairs(rev) do psum = psum + k * 1000 + v end
                return primes, #rev, psum
            end)()
        "#,
        )
        .expect("sparse-gap table semantics");
    assert_eq!(res, (25, 5, (1 + 2 + 3 + 4 + 5 + 20) * 1000 + (10 + 20 + 30 + 40 + 50 + 200)));
}
