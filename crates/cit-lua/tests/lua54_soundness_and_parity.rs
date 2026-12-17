//! Red-Before-Green regression suite for critical soundness, GC, scoping, and Lua 5.4 parity fixes.

use cit_lua::{compile_lua, Lua, LuaConfig, LuaFunction};

#[cfg(feature = "jit")]
#[inline(never)]
fn churn_stack_frames(depth: usize, seed: u8) -> u8 {
    let mut scratch = [seed.wrapping_add(depth as u8); 256];
    let idx = (depth.wrapping_mul(17)) & 255;
    scratch[idx] = scratch[idx].wrapping_add(3);
    if depth == 0 {
        std::hint::black_box(scratch[idx])
    } else {
        std::hint::black_box(scratch[idx]).wrapping_add(churn_stack_frames(depth - 1, scratch[idx]))
    }
}

#[cfg(feature = "jit")]
#[test]
fn fix1_coroutine_across_vm_calls_and_thread_move() {
    let mut lua = Lua::new();
    lua.register_fn("host_tag", |(prefix, n): (String, i64)| format!("{prefix}:{n}"))
        .expect("register host_tag");

    lua.exec(
        r#"
        co = coroutine.create(function(start)
            print("before:" .. host_tag("init", start))
            local mid = coroutine.yield(start + 1)
            print("mid:" .. host_tag("step", mid))
            local fin = coroutine.yield(mid + 10)
            print("after:" .. host_tag("done", fin))
            return fin * 2
        end)
        "#,
    )
    .expect("create coroutine");

    let (ok1, y1): (bool, i64) = lua.eval("coroutine.resume(co, 5)").expect("first resume");
    assert!(ok1);
    assert_eq!(y1, 6);
    assert_eq!(lua.take_output(), "before:init:5\n");

    let handle = std::thread::spawn(move || {
        let _ = churn_stack_frames(64, 0x5A);
        lua.exec(
            r#"
            local bias = 3
            function add_bias(x)
                return x + bias
            end
            "#,
        )
        .expect("compile second chunk on worker thread");
        let _ = churn_stack_frames(64, 0xA5);

        let (ok2, y2): (bool, i64) =
            lua.eval("coroutine.resume(co, add_bias(20))").expect("second resume on new thread");
        assert!(ok2);
        assert_eq!(y2, 33);
        let out2 = lua.take_output();

        let _ = churn_stack_frames(64, 0x33);
        let (ok3, ret): (bool, i64) =
            lua.eval("coroutine.resume(co, 100)").expect("final resume on new thread");
        assert!(ok3);
        assert_eq!(ret, 200);
        let out3 = lua.take_output();
        (out2, out3)
    });

    let (out2, out3) = handle.join().expect("worker thread must not panic or crash");
    assert_eq!(out2, "mid:step:23\n");
    assert_eq!(out3, "after:done:100\n");
}

#[test]
fn fix2_block_scoped_labels_duplicates_undefined_goto_and_close() {
    let mut lua = Lua::new();

    // 1. Sibling blocks with identical label names compile cleanly without Cranelift panic.
    let _cid = lua
        .load_chunk("do ::ok:: goto ok; end do ::ok:: end")
        .expect("sibling blocks with same label name must compile cleanly");
    let _mutator = compile_lua(
        "return function(buf, max_size) do ::ok:: goto ok; end do ::ok:: end return buf end",
    )
    .expect("sibling blocks in compile_lua must compile cleanly");

    let sibling_sum: i64 = lua
        .eval(
            r#"
            local n = 0
            do
                goto ok
                n = n + 100
                ::ok::
                n = n + 1
            end
            do
                goto ok
                n = n + 200
                ::ok::
                n = n + 2
            end
            if false then
                ::ok::
                n = n + 300
            elseif true then
                goto ok
                n = n + 400
                ::ok::
                n = n + 4
            else
                ::ok::
                n = n + 500
            end
            return n
            "#,
        )
        .expect("sibling label jumps must run cleanly");
    assert_eq!(sibling_sum, 7);

    // 2. Duplicate label in the same block (or enclosing visible block) returns clean compile Err.
    assert!(
        lua.load_chunk("::a:: local x = 1 ::a::").is_err(),
        "duplicate label in same block must fail compilation cleanly"
    );
    assert!(
        lua.load_chunk("::a:: do ::a:: end").is_err(),
        "duplicate label shadowing visible outer label must fail compilation cleanly"
    );

    // 3. Undefined goto (or goto into inner sibling/nested block) returns clean compile Err.
    assert!(
        lua.load_chunk("goto undefined_label").is_err(),
        "goto undefined_label must return compile Err rather than silently returning nil"
    );
    assert!(
        lua.load_chunk("goto inner do ::inner:: end").is_err(),
        "goto into inner block label must return compile Err"
    );

    // 4. goto jumping out of blocks (and backward past <close>) closes exited <close> variables.
    let close_order: String = lua
        .eval(
            r#"
            local log = {}
            local function mk(tag)
                return setmetatable({}, {
                    __close = function() log[#log + 1] = tag end
                })
            end
            do
                local a <close> = mk("a")
                do
                    local b <close> = mk("b")
                    goto out
                end
            end
            ::out::
            log[#log + 1] = "after"

            local i = 0
            do
                ::again::
                local c <close> = mk("c" .. tostring(i))
                i = i + 1
                if i < 2 then
                    goto again
                end
                log[#log + 1] = "done"
            end
            return table.concat(log, ",")
            "#,
        )
        .expect("goto with <close> vars must run cleanly");
    assert_eq!(close_order, "b,a,after,c0,done,c1");
}

#[cfg(feature = "jit")]
#[test]
fn fix3_cross_chunk_string_equality_with_frozen_dynamic_strings() {
    let mut lua = Lua::new();
    lua.exec("s = 'hel' .. 'lo'").expect("assign dynamic string");
    assert!(lua.eval::<bool>("s == 'hello'").expect("s == 'hello'"));
    assert!(lua.eval::<bool>("'hello' == s").expect("'hello' == s"));
    assert!(!lua.eval::<bool>("s ~= 'hello'").expect("s ~= 'hello'"));

    lua.set("s2", "world").expect("set s2");
    assert!(lua.eval::<bool>("s2 == 'world'").expect("s2 == 'world'"));
    assert!(lua.eval::<bool>("'world' == s2").expect("'world' == s2"));

    // Long (>8 byte) frozen dynamic string and suspended-coroutine un-relocated constant path.
    lua.exec("long_s = 'abcdefghij' .. 'klmnop'").expect("assign long dynamic string");
    assert!(lua.eval::<bool>("long_s == 'abcdefghijklmnop'").expect("long string eq"));

    lua.exec(
        r#"
        hold_co = coroutine.create(function()
            coroutine.yield("paused")
            return "resumed"
        end)
        coroutine.resume(hold_co)
        "#,
    )
    .expect("suspend coroutine");
    assert!(lua.eval::<bool>("s == 'hello'").expect("s == 'hello' with suspended coro"));
    assert!(lua.eval::<bool>("long_s == 'abcdefghijklmnop'").expect("long eq with suspended coro"));
    let (ok, done): (bool, String) = lua.eval("coroutine.resume(hold_co)").expect("resume hold_co");
    assert!(ok);
    assert_eq!(done, "resumed");
}

#[test]
fn fix4_metatable_cache_survives_gc_and_pre_setmetatable_mutation() {
    let mut lua = Lua::new();

    // (a) Post-GC remapping of mm_index (closure & table) and mm_arith (__add).
    lua.exec(
        r#"
        -- Allocate dead garbage tables/closures before our live metatables so GC compacts IDs.
        for i = 1, 200 do
            local dead = { x = i }
            local dead_fn = function() return i end
        end

        local factor = 7
        local mt_fn = {
            __index = function(self, k)
                return tostring(k) .. ":" .. tostring(self.base * factor)
            end,
            __add = function(a, b)
                return a.base + b.base + factor
            end,
        }
        obj_fn = setmetatable({ base = 3 }, mt_fn)

        local fallback_tbl = { secret = 99 }
        local mt_tbl = { __index = fallback_tbl }
        obj_tbl = setmetatable({}, mt_tbl)
        "#,
    )
    .expect("setup metatable objects");

    lua.gc();

    let res_fn: String = lua.eval("obj_fn.hello").expect("post-GC __index closure");
    assert_eq!(res_fn, "hello:21");
    let res_add: i64 = lua.eval("obj_fn + obj_fn").expect("post-GC __add closure");
    assert_eq!(res_add, 13);
    let res_tbl: i64 = lua.eval("obj_tbl.secret").expect("post-GC __index table");
    assert_eq!(res_tbl, 99);

    // (b) Mutating mt.__index / mt.__add BEFORE calling setmetatable must never be stale.
    let pre_mt_idx: i64 = lua
        .eval(
            r#"
            local mt = { __index = function() return 1 end }
            mt.__index = function() return 2 end
            local t = setmetatable({}, mt)
            return t.x
            "#,
        )
        .expect("pre-setmetatable __index overwrite");
    assert_eq!(pre_mt_idx, 2);

    let pre_mt_arith: i64 = lua
        .eval(
            r#"
            local mt = {
                __index = function() return 10 end,
                __add = function(a, b) return a.v + b.v end,
            }
            mt.__index = function() return 20 end
            mt.__add = function(a, b) return (a.v + b.v) * 10 end
            local a = setmetatable({ v = 2, w = 1 }, mt)
            local b = setmetatable({ v = 3, w = 1 }, mt)
            return a.missing + (a + b)
            "#,
        )
        .expect("pre-setmetatable __add + map2_mt overwrite");
    assert_eq!(pre_mt_arith, 70);
}

#[test]
fn fix5_no_buf_or_max_size_global_pollution_in_vm_and_lua_function() {
    let mut lua = Lua::new();
    assert_eq!(lua.eval::<Option<String>>("buf").expect("eval buf"), None);
    assert_eq!(lua.eval::<Option<i64>>("max_size").expect("eval max_size"), None);

    lua.set("buf", 42).expect("set buf");
    assert_eq!(lua.eval::<i64>("buf").expect("read buf"), 42);

    lua.exec("max_size = 'user_value'").expect("assign max_size global");
    assert_eq!(lua.eval::<String>("max_size").expect("read max_size"), "user_value");

    let fn_globals = LuaFunction::compile("return function() return buf, max_size end")
        .expect("compile LuaFunction reading buf/max_size globals");
    let (b, m): (Option<i64>, Option<i64>) = fn_globals.call(()).expect("call fn_globals");
    assert_eq!((b, m), (None, None));

    let fn_params =
        LuaFunction::compile("return function(buf, max_size) return buf + max_size end")
            .expect("compile LuaFunction with buf/max_size params");
    let sum: i64 = fn_params.call((10, 32)).expect("call fn_params");
    assert_eq!(sum, 42);

    // Existing LuAFL mutator ABI must still bind `buf` and `max_size`.
    let mutator =
        compile_lua("return function(buf, max_size) return buf .. ':' .. tostring(max_size) end")
            .expect("compile mutator");
    let mut data = b"hi".to_vec();
    let mut seed = 1u64;
    mutator.mutate_vec_in_place(&mut data, 128, &mut seed, 10_000, &[]).expect("run mutator");
    assert_eq!(data, b"hi:128");
}

#[test]
fn fix6_shadowed_local_function_rhs_binding_and_repeat_until_close_order() {
    let mut lua = Lua::new();

    // 1. Shadowed `local function f()` in inner block must NOT overwrite outer `f`.
    let outer_preserved: i64 = lua
        .eval(
            r#"
            local function f() return 1 end
            do
                local function f() return 2 end
                assert(f() == 2)
            end
            return f()
            "#,
        )
        .expect("shadowed local function in inner block");
    assert_eq!(outer_preserved, 1);

    // Shadowed `local function f()` in same block must preserve earlier closure capture.
    let (captured_old, new_f, fact6): (i64, i64, i64) = lua
        .eval(
            r#"
            local function f() return 1 end
            local function g() return f() end
            local function f() return 2 end
            local function fact(n)
                if n <= 1 then return 1 end
                return n * fact(n - 1)
            end
            return g(), f(), fact(6)
            "#,
        )
        .expect("same-block shadow and self recursion");
    assert_eq!((captured_old, new_f, fact6), (1, 2, 720));

    // 2. `local f = function()` evaluates RHS before binding `f`, and parses multi-RHS.
    let (rhs_shadow, side_val): (i64, i64) = lua
        .eval(
            r#"
            local f = function() return 1 end
            do
                local f = function() return f() + 10 end
                assert(f() == 11)
            end
            local side = 0
            local function g() side = side + 1; return 99 end
            local h = function() return 7 end, g()
            assert(h() == 7)
            return f(), side
            "#,
        )
        .expect("local f = function() RHS evaluation and multi-RHS parsing");
    assert_eq!((rhs_shadow, side_val), (1, 1));

    // 3. `repeat ... until cond` evaluates `cond` BEFORE closing `<close>` vars.
    let repeat_log: String = lua
        .eval(
            r#"
            local log = {}
            local iter = 0
            repeat
                iter = iter + 1
                local tag = "c" .. tostring(iter)
                local x <close> = setmetatable({ closed = false }, {
                    __close = function(self)
                        self.closed = true
                        log[#log + 1] = "close:" .. tag
                    end
                })
                log[#log + 1] = "body:" .. tag
            until (function()
                log[#log + 1] = (x.closed and "closed:" or "open:") .. tag
                return iter >= 2
            end)()
            return table.concat(log, ",")
            "#,
        )
        .expect("repeat..until <close> ordering");
    assert_eq!(repeat_log, "body:c1,open:c1,close:c1,body:c2,open:c2,close:c2");
}

#[test]
fn fix7_adaptive_auto_gc_tonumber_parser_edge_cases_and_string_metatable() {
    // (a) Adaptive auto-GC threshold prevents stop-the-world GC on every call with permanently live objects.
    let mut gc_lua = Lua::with_config(LuaConfig::default().with_gc_threshold(64));
    gc_lua
        .exec(
            r#"
            live = {}
            for i = 1, 250 do
                live[i] = { v = i }
            end
            function ping(x) return x + 1 end
            "#,
        )
        .expect("seed 250 live tables");
    for i in 0..300i64 {
        let r: i64 = gc_lua.call("ping", i).expect("ping call");
        assert_eq!(r, i + 1);
    }
    assert_eq!(gc_lua.eval::<i64>("#live").expect("live count"), 250);

    // (b) `tonumber("1.0")` / `tonumber("1e5")` / hex floats preserve float subtype; ints stay int.
    let mut lua = Lua::new();
    let types_res: (String, String, String, String, String, String) = lua
        .eval(
            r#"
            return math.type(tonumber("1.0")),
                   math.type(tonumber("1e5")),
                   math.type(tonumber("0x1p2")),
                   math.type(tonumber("0x1.0")),
                   math.type(tonumber("42")),
                   math.type(tonumber("0x1e"))
            "#,
        )
        .expect("tonumber subtypes");
    assert_eq!(
        types_res,
        (
            String::from("float"),
            String::from("float"),
            String::from("float"),
            String::from("float"),
            String::from("integer"),
            String::from("integer"),
        )
    );

    // (c) Parser edge cases: UTF-8 BOM, line-1 shebang, \x0b whitespace & \z, long-string newline norm.
    let bom_shebang: i64 = lua
        .eval("\u{FEFF}#!/usr/bin/env lua\nlocal\x0bx\x0b=\x0b40\nreturn x + 2")
        .expect("BOM + shebang + \\v whitespace");
    assert_eq!(bom_shebang, 42);

    let shebang_only: i64 = lua.eval("#!/usr/bin/env lua\nreturn 7").expect("shebang on line 1");
    assert_eq!(shebang_only, 7);

    let z_vtab: String =
        lua.eval("return 'ab\\z\x0b  \tcd'").expect("\\z must skip \\x0b vertical tab");
    assert_eq!(z_vtab, "abcd");

    let long_norm: (String, String, String, String) = lua
        .eval(
            "return [[\r\na\r\nb]], [[\n\rc\n\rd]], [[\re\rf]], [=[line1\r\nline2\n\rline3\rline4]=]",
        )
        .expect("long string newline normalization");
    assert_eq!(
        long_norm,
        (
            String::from("a\nb"),
            String::from("c\nd"),
            String::from("e\nf"),
            String::from("line1\nline2\nline3\nline4"),
        )
    );

    // (d) `getmetatable("abc")` returns mutable per-VM `{ __index = string }` isolated across VMs.
    let (eq_str, same_mt, upper_hi, mt_of_mt_nil, extra_val): (bool, bool, String, bool, i64) = lua
        .eval(
            r#"
            local mt = getmetatable("abc")
            local eq_str = (mt ~= nil and mt.__index == string)
            local same_mt = (mt == getmetatable(""))
            local upper_hi = mt.__index.upper("hi")
            local mt_of_mt_nil = (getmetatable(mt) == nil)
            mt.extra = 42
            local extra_val = getmetatable("").extra
            mt.extra = nil
            return eq_str, same_mt, upper_hi, mt_of_mt_nil, extra_val
            "#,
        )
        .expect("string metatable checks");
    assert!(eq_str);
    assert!(same_mt);
    assert_eq!(upper_hi, "HI");
    assert!(mt_of_mt_nil);
    assert_eq!(extra_val, 42);
    let mut other_lua = Lua::new();
    assert!(other_lua.eval::<bool>("getmetatable('').extra == nil").expect("isolated string mt"));

    // Survives GC compaction.
    lua.exec("for i = 1, 100 do local _ = { i } end").expect("alloc garbage");
    lua.gc();
    assert!(lua.eval::<bool>("getmetatable('').__index == string").expect("post-GC string mt"));
}

#[test]
fn main_chunk_sentinel_survives_gc_and_debug_inspection() {
    let mut lua = Lua::new();
    let (what, uv_name, uv_is_g, uv_id_ok, dump_ok, call_ok): (
        String,
        String,
        bool,
        bool,
        bool,
        bool,
    ) = lua
        .eval(
            r#"
            f_main = debug.getinfo(1, "f").func
            collectgarbage("collect")
            local info = debug.getinfo(f_main, "S")
            local un, uv = debug.getupvalue(f_main, 1)
            local uid = debug.upvalueid(f_main, 1)
            local dok = pcall(string.dump, f_main)
            local cok = pcall(f_main)
            return info.what, un, uv == _G, uid ~= nil, dok, cok
            "#,
        )
        .expect("main chunk sentinel inspection must not panic");
    lua.gc();
    assert_eq!(what, "main");
    assert_eq!(uv_name, "_ENV");
    assert!(uv_is_g);
    assert!(uv_id_ok);
    assert!(!dump_ok);
    assert!(!call_ok);
}

#[test]
fn binary_chunk_rejects_internal_aliases_and_custom_env_capabilities() {
    let mut lua = Lua::new();
    // Rewriting a dumped `math.abs` builtin name to `cit.donor` / `boajit.donor` with a
    // recomputed CRC32 must still be rejected by `load(..., "b")`.
    let dumped: cit_lua::LuaBytes =
        lua.eval("return string.dump(function() return math.abs(-1) end)").expect("dump math.abs");
    for forged in ["cit.donor", "boajit.donor"] {
        let needle = b"\x08\x00\x00\x00math.abs";
        let raw = dumped.0.as_slice();
        let pos = raw
            .windows(needle.len())
            .position(|w| w == needle)
            .expect("locate builtin name in dump");
        let mut payload = raw[39..].to_vec();
        let rel = pos - 39;
        let mut repl = (forged.len() as u32).to_le_bytes().to_vec();
        repl.extend_from_slice(forged.as_bytes());
        payload.splice(rel..rel + needle.len(), repl);
        let mut chunk = raw[..31].to_vec();
        chunk.extend_from_slice(&(payload.len() as u32).to_le_bytes());
        chunk.extend_from_slice(&crc32fast::hash(&payload).to_le_bytes());
        chunk.extend_from_slice(&payload);
        lua.set("bad_bin", cit_lua::LuaBytes::from(chunk)).expect("set bad_bin");
        let ok: bool = lua.eval("return load(bad_bin, 'x', 'b') ~= nil").expect("load forged");
        assert!(!ok, "binary chunk calling {forged} must be rejected");
    }
    // Under custom `_ENV`, side-effecting / capability direct builtins must be rejected.
    for snippet in [
        "return string.dump(function() print('escape') end)",
        "return string.dump(function() return setmetatable({}, {}) end)",
        "return string.dump(function() return coroutine.running() end)",
        "return string.dump(function() return rawget({}, 1) end)",
    ] {
        let cap_bytes: cit_lua::LuaBytes = lua.eval(snippet).expect("dump cap");
        lua.set("cap_dump", cap_bytes).expect("set cap_dump");
        let ok: bool =
            lua.eval("return load(cap_dump, 'sb', 'b', {}) ~= nil").expect("load under custom env");
        assert!(!ok, "custom _ENV must reject {snippet}");
    }
}

#[test]
fn stdlib_env_overrides_work_for_utf8_bit32_coroutine_and_math() {
    let mut lua = Lua::new();
    let (u, b, m1, m2, c): (i64, i64, i64, i64, String) = lua
        .eval(
            r#"
            utf8.len = function() return 101 end
            bit32.band = function() return 202 end
            math.atan = function() return 303 end
            math.tointeger = function() return 404 end
            coroutine.status = function() return "hooked" end
            return utf8.len("a"), bit32.band(1, 3), math.atan(1), math.tointeger("5"), coroutine.status(nil)
            "#,
        )
        .expect("override calls");
    assert_eq!((u, b, m1, m2, c), (101, 202, 303, 404, String::from("hooked")));
}

#[test]
fn gc_finalizer_propagates_fuel_timeout_and_syncs_dynamic_loads() {
    let mut lua = Lua::with_config(cit_lua::LuaConfig::default().with_fuel(2_000));
    let res = lua.exec(
        r#"
        do
            local t = setmetatable({}, {
                __gc = function()
                    while true do end
                end,
            })
        end
        collectgarbage("collect")
        "#,
    );
    assert!(
        matches!(res, Err(cit_lua::JitMutatorError::Timeout { .. })),
        "expected Timeout from infinite __gc loop, got {res:?}"
    );

    // Metamethod invoking `load(...)` before host `lua.gc()` must retain pinned const strings.
    let mut lua2 = Lua::new();
    lua2.exec(
        r#"
        holder = setmetatable({}, {
            __index = function(_, k)
                local fn = assert(load("local function inner() return 'pinned_ok_" .. k .. "' end; return inner"))
                saved_fn = fn()
                return 77
            end,
            __len = function()
                local fn = assert(load("return 'len_pinned_ok'"))
                saved_len_fn = fn
                return 3
            end,
        })
        "#,
    )
    .expect("setup holder");
    let href = lua2.get_table_ref("holder").expect("holder ref");
    assert_eq!(href.get::<i64>(&mut lua2, "abc").expect("mm get"), 77);
    assert_eq!(href.len(&mut lua2).expect("mm len"), 3);
    lua2.gc();
    let (s1, s2): (String, String) =
        lua2.eval("return saved_fn(), saved_len_fn()").expect("call loaded fns after gc");
    assert_eq!(s1, "pinned_ok_abc");
    assert_eq!(s2, "len_pinned_ok");
}

#[cfg(feature = "jit")]
#[test]
fn debug_thread_args_and_coroutine_wrap_are_accurate() {
    let mut lua = Lua::new();
    let (self_name, self_local, wrap_what, main0_what, main1_ok): (
        String,
        String,
        String,
        String,
        bool,
    ) = lua
        .eval(
            r#"
            local main_co = coroutine.running()
            local i0 = debug.getinfo(main_co, 0, "n")
            local ln = debug.getlocal(main_co, 0, 1)
            local wf = coroutine.wrap(function() return 1 end)
            local wi = debug.getinfo(wf, "S")
            local co = coroutine.create(function()
                local m0 = debug.getinfo(main_co, 0, "S")
                local m1 = debug.getinfo(main_co, 1, "S")
                return m0 and m0.what or "nil", m1 and m1.what or "nil"
            end)
            local function resume_from_lua()
                return coroutine.resume(co)
            end
            local ok, mw0, mw1 = resume_from_lua()
            assert(ok)
            return i0.name, ln, wi.what, mw0, mw1 == "main"
            "#,
        )
        .expect("debug thread inspection");
    assert_eq!(self_name, "getinfo");
    assert_eq!(self_local, "(C temporary)");
    assert_eq!(wrap_what, "C");
    assert_ne!(main0_what, "nil");
    assert!(main1_ok);
}

#[test]
fn userdata_isolation_and_raw_set_invariants() {
    let mut lua_a = Lua::new();
    let mut lua_b = Lua::new();
    let ud_a = lua_a.create_userdata(11_i64).expect("ud_a");
    let ud_b = lua_b.create_userdata(22_i64).expect("ud_b");
    assert_ne!(
        ud_a, ud_b,
        "distinct VMs' userdata handles at same slot/gen must not compare equal"
    );
    assert!(ud_b.borrow::<i64>(&lua_a).is_err(), "foreign userdata borrow must fail");

    let tbl = lua_a.create_table_ref().expect("tbl");
    tbl.raw_set(&mut lua_a, ud_a.clone(), "secret").expect("set ud_a");
    assert_eq!(tbl.raw_get::<Option<String>>(&lua_a, ud_b).expect("foreign raw_get"), None);

    // Recycle ud_a's slot and confirm the stale handle does not read the recycled key.
    tbl.raw_set(&mut lua_a, ud_a.clone(), cit_lua::LuaValue::Nil).expect("clear ud_a");
    lua_a.gc();
    assert!(!ud_a.is_alive());
    let ud_a2 = lua_a.create_userdata(99_i64).expect("ud_a2");
    tbl.raw_set(&mut lua_a, ud_a2.clone(), "new_val").expect("set ud_a2");
    assert_eq!(tbl.raw_get::<Option<String>>(&lua_a, ud_a).expect("stale raw_get"), None);
    assert_eq!(
        tbl.raw_get::<Option<String>>(&lua_a, ud_a2).expect("live raw_get").as_deref(),
        Some("new_val")
    );

    // Out-of-order raw_set int keys must not create duplicates in `pairs`.
    let seq = lua_a.create_table_ref().expect("seq");
    seq.raw_set(&mut lua_a, 2_i64, "b").expect("set 2");
    seq.raw_set(&mut lua_a, 1_i64, "a").expect("set 1");
    seq.raw_set(&mut lua_a, 2_i64, "b2").expect("overwrite 2");
    lua_a.set("seq", seq).expect("bind seq");
    let count: i64 =
        lua_a.eval("local n = 0; for _ in pairs(seq) do n = n + 1 end; return n").expect("count");
    assert_eq!(count, 2);

    // raw_set on stdlib table must mark env_dirty_mask so syntactic calls observe override.
    let math_ref = lua_a.get_table_ref("math").expect("math ref");
    math_ref
        .raw_set(&mut lua_a, "abs", cit_lua::LuaValue::Nil)
        .expect("clear math.abs via raw_set");
    assert!(lua_a.eval::<i64>("return math.abs(-5)").is_err());
}

#[cfg(feature = "jit")]
#[test]
fn sandbox_bounds_io_set_print_mode_and_load_chunkname() {
    let cfg = cit_lua::LuaConfig::default()
        .with_max_output_bytes(64)
        .with_io_policy(cit_lua::LuaIoPolicy::Memory)
        .with_warnings_enabled(true);
    let mut lua = Lua::with_config(cfg);
    lua.exec("for i = 1, 20 do warn('0123456789abcdef') end").expect("bounded warn");
    let total_warn_bytes: usize = lua.warnings().iter().map(String::len).sum();
    assert!(total_warn_bytes <= 64, "warn_buf exceeded cap: {total_warn_bytes}");

    // Quadratic package.searchpath amplification is bounded cleanly without OOM.
    let sp_nil: bool = lua
        .eval(
            r#"
            local rep = string.rep("x", 1024)
            local nm = string.rep(".", 200)
            local p = package.searchpath(nm, string.rep("?;", 200), ".", rep)
            return p == nil
            "#,
        )
        .expect("bounded searchpath");
    assert!(sp_nil);

    // `set_print_mode` updates `io.write` sink too.
    lua.exec("io.write('hi')").expect("capture io.write");
    assert_eq!(lua.take_output(), "hi");
    lua.set_print_mode(cit_lua::LuaPrintMode::Discard);
    lua.exec("io.write('ignored')").expect("discard io.write");
    assert_eq!(lua.take_output(), "");
    lua.set_print_mode(cit_lua::LuaPrintMode::Capture);
    lua.exec("io.write('ok')").expect("recapture io.write");
    assert_eq!(lua.take_output(), "ok");

    // `load` rejects non-string chunkname with bad argument #2 error.
    let load_err: String = lua
        .eval("local ok, err = pcall(load, 'return 1', {}); assert(not ok); return err")
        .expect("load bad chunkname");
    assert!(load_err.contains("bad argument #2 to 'load'"), "got: {load_err}");

    // `debug.upvalueid` handles `io.lines` iterators cleanly, and lazy coroutine stacks work.
    let (uid_ok, co_res): (bool, i64) = lua
        .eval(
            r#"
            local f = assert(io.tmpfile())
            f:write("a\nb\n")
            f:seek("set", 0)
            local it = f:lines()
            local u1, u2, u4 = debug.upvalueid(it, 1), debug.upvalueid(it, 2), debug.upvalueid(it, 4)
            f:close()
            local dead_list = {}
            for i = 1, 64 do
                dead_list[i] = coroutine.create(function(x) return x + i end)
            end
            local ok, v = coroutine.resume(dead_list[7], 35)
            assert(ok)
            return (u1 ~= nil and u2 ~= nil and u1 ~= u2 and u4 == nil), v
            "#,
        )
        .expect("io.lines upvalueid & lazy coroutines");
    assert!(uid_ok);
    assert_eq!(co_res, 42);

    // `require` runs its loader across a C-call boundary per PUC-Rio Lua 5.4.8 (`loadlib.c:662`):
    // yielding inside a loader fails cleanly and unwinds `loading_stack` so later requires succeed.
    let req_sum: i64 = lua
        .eval(
            r#"
            package.preload["mod_yield"] = function() coroutine.yield("a"); return 10 end
            local c1 = coroutine.create(function() return require("mod_yield") end)
            local ok1, err1 = coroutine.resume(c1)
            assert(not ok1 and string.find(tostring(err1), "yield", 1, true) ~= nil)
            package.preload["mod_yield"] = function() return 42 end
            return require("mod_yield")
            "#,
        )
        .expect("non-yieldable require unwind");
    assert_eq!(req_sum, 42);
}

#[test]
fn io_open_file_cap_write_buf_quota_and_symlink_module_rejection() {
    let cfg = cit_lua::LuaConfig::default().with_io_policy(cit_lua::LuaIoPolicy::Memory);
    let mut lua = Lua::with_config(cfg);

    // `io.tmpfile()` enforces the 1,024 open-handle cap and releases slots on `close()`.
    let (opened_ok, hit_cap, reopened_ok): (bool, bool, bool) = lua
        .eval(
            r#"
            local handles = {}
            for i = 1, 1024 do
                local f = io.tmpfile()
                if not f then return false, false, false end
                handles[i] = f
            end
            local extra, err, code = io.tmpfile()
            local capped = (extra == nil and code == 24 and type(err) == "string")
            handles[1]:close()
            local after = io.tmpfile()
            local reopened = (after ~= nil)
            if after then after:close() end
            for i = 2, 1024 do handles[i]:close() end
            return true, capped, reopened
            "#,
        )
        .expect("open-file cap test");
    assert!(opened_ok && hit_cap && reopened_ok);

    // Buffered `setvbuf("full", ...)` bytes are counted against the 64 MiB VFS quota.
    let buf_capped: bool = lua
        .eval(
            r#"
            local chunk = string.rep("A", 512 * 1024)
            local handles = {}
            local failed = false
            for i = 1, 140 do
                local f = assert(io.tmpfile())
                f:setvbuf("full", 1024 * 1024)
                local ok = f:write(chunk)
                handles[i] = f
                if not ok then
                    failed = true
                    break
                end
            end
            for i = 1, #handles do handles[i]:close() end
            return failed
            "#,
        )
        .expect("write_buf quota test");
    assert!(buf_capped, "buffered writes across handles must honor MAX_MEMORY_VFS_BYTES");

    // Intermediate symlink pointing inside `module_dir` must still be rejected by `require`.
    #[cfg(unix)]
    {
        let base = std::env::temp_dir().join(format!("cit_lua_symtest_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&base);
        let real_sub = base.join("real");
        std::fs::create_dir_all(&real_sub).expect("mkdir real");
        std::fs::write(real_sub.join("secret.lua"), "return 99").expect("write secret.lua");
        std::os::unix::fs::symlink(&real_sub, base.join("link")).expect("symlink inside root");
        let mut sym_lua = Lua::new();
        sym_lua.set_module_dir(&base);
        assert_eq!(sym_lua.eval::<i64>("return require('real.secret')").expect("real ok"), 99);
        assert!(
            sym_lua.eval::<i64>("return require('link.secret')").is_err(),
            "intermediate symlink inside module_dir must be rejected"
        );
        let _ = std::fs::remove_dir_all(&base);
    }
}

#[test]
fn userdata_map_rehash_gc_rooting_and_coroutine_fiber_unwind() {
    // 1. >8 userdata keys trigger indexed-map hash build + rehash without panic.
    let mut lua = Lua::with_config(cit_lua::LuaConfig::default().with_jit_threshold(0));
    let mut uds = Vec::new();
    for i in 0..20_i64 {
        let ud = lua.create_userdata(i).expect("create userdata");
        lua.set(&format!("u{i}"), ud.clone()).expect("bind ud");
        uds.push(ud);
    }
    let ud_sum: i64 = lua
        .eval(
            r#"
            local t = {}
            for i = 0, 19 do t[_G["u" .. i]] = i * 3 end
            local acc, cnt = 0, 0
            for k, v in pairs(t) do acc = acc + v; cnt = cnt + 1 end
            assert(cnt == 20 and t[u0] == 0 and t[u19] == 57)
            local x, y = 1, 2
            local f1 = function() return x end
            local f2 = function() return y end
            local id1, id2 = debug.upvalueid(f1, 1), debug.upvalueid(f2, 1)
            debug.setmetatable(id1, { __eq = function() return true end })
            assert(id1 ~= id2)
            debug.setmetatable(id1, nil)
            return acc
            "#,
        )
        .expect("userdata map >8 keys and lightuserdata __eq");
    assert_eq!(ud_sum, (0..20).map(|i| i * 3).sum::<i64>());

    // 2. Cranelift mid-expression GC temporary rooting across all multi-operand forms.
    let rooted_ok: bool = lua
        .eval(
            r#"
            local function mk_str(tag) return string.rep(tag, 12) .. tostring(math.random(1, 9)) end
            local function gc_val(v) collectgarbage("collect"); return v end
            local function run_all()
                local t = {}
                t[mk_str("K")] = gc_val(42)
                local rec = { a = mk_str("A"), b = gc_val(99) }
                local arr = { mk_str("E"), gc_val(77) }
                local sub = string.sub(mk_str("S"), gc_val(1), 4)
                local smt = setmetatable({ x = mk_str("M"), y = gc_val(11) }, { __index = rec })
                local function multi_ret() return mk_str("R"), gc_val(55) end
                local function tail_callee(s, n) return #s + n end
                local function do_tail() return tail_callee(mk_str("T"), gc_val(5)) end
                local r1, r2 = multi_ret()
                return #rec.a == 13 and rec.b == 99 and #arr[1] == 13 and #sub == 4
                    and #smt.x == 13 and #r1 == 13 and r2 == 55 and do_tail() == 18
            end
            return run_all() and run_all()
            "#,
        )
        .expect("mid-expr GC temp rooting");
    assert!(rooted_ok);
}

#[cfg(feature = "jit")]
#[test]
fn abandoned_yielded_coroutine_fiber_unwind_and_luafunction_counters() {
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::Arc;

    let mut lua = Lua::with_config(cit_lua::LuaConfig::default().with_jit_threshold(0));
    // 3. Abandoned yielded coroutines unwind cleanly and unblock mark-compact `Lua::gc()`,
    //    and `LuaFunction` runs `__gc` finalizers + unwinds yielded coroutines on exit.
    let drop_hits = Arc::new(AtomicUsize::new(0));
    struct DropProbe(Arc<AtomicUsize>);
    impl Drop for DropProbe {
        fn drop(&mut self) {
            self.0.fetch_add(1, Ordering::SeqCst);
        }
    }
    let ud_probe = lua.create_userdata(DropProbe(Arc::clone(&drop_hits))).expect("probe ud");
    lua.set("probe_ud", ud_probe).expect("set probe");
    lua.exec(
        r#"
        do
            local pinned = probe_ud
            probe_ud = nil
            local co = coroutine.create(function()
                local keep = pinned
                local big = {}
                for i = 1, 50 do big[i] = string.rep("z", 64) end
                coroutine.yield(keep ~= nil and #big or 0)
                return #big
            end)
            local ok, n = coroutine.resume(co)
            assert(ok and n == 50)
        end
        "#,
    )
    .expect("spawn and abandon yielded coroutine");
    lua.gc();
    assert_eq!(
        drop_hits.load(Ordering::SeqCst),
        1,
        "unreachable yielded coroutine must unwind and release userdata"
    );

    let fin_fn = cit_lua::LuaFunction::compile(
        r#"
        local function make_counter(init)
            local v = init
            return function(d) v = v + d; return v end
        end
        return function(n)
            local co = coroutine.create(function() coroutine.yield(7) end)
            assert(coroutine.resume(co))
            local c1, c2 = make_counter(10), make_counter(100)
            local acc = 0
            for i = 1, n do acc = acc + c1(1) + c2(2) end
            return acc
        end
        "#,
    )
    .expect("compile closure_counter + yielded coro LuaFunction");
    assert_eq!(
        fin_fn.call::<i64>(4_i64).expect("run 1"),
        (11 + 102) + (12 + 104) + (13 + 106) + (14 + 108)
    );
    assert_eq!(
        fin_fn.call::<i64>(4_i64).expect("run 2"),
        (11 + 102) + (12 + 104) + (13 + 106) + (14 + 108)
    );
}

#[test]
fn lua54_upstream_compliance_deep_dive_edges() {
    for threshold in [0_u32, 100] {
        let dir =
            std::env::temp_dir().join(format!("cit_lua_comp_{}_{}", std::process::id(), threshold));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(dir.join("sub")).expect("mkdir sub");
        std::fs::write(dir.join("sub/m.lua"), "return { ..., select(2, ...) }")
            .expect("write m.lua");

        let cfg = cit_lua::LuaConfig::default()
            .with_jit_threshold(threshold)
            .with_module_dir(&dir)
            .with_io_policy(cit_lua::LuaIoPolicy::ScopedDir(dir.clone()));
        let mut lua = Lua::with_config(cfg);
        lua.exec_named(
            r##"
            -- 1. `next` high-water mark vs geometric pre-growth + `pairs({}) == next`.
            local t = { 10, 20 }
            assert(not pcall(next, t, 3))
            t[3] = 30
            t[3] = nil
            assert(next(t, 3) == nil)
            assert(not pcall(next, t, 4))
            assert((pairs(t)) == next)
            assert(not pcall(pairs))
            assert(select('#', pairs(setmetatable({}, { __pairs = function(x) return next, x end }))) == 3)

            -- 2. `package.searchpath` & `require` relative template path.
            package.path = "sub/?.lua"
            assert(package.searchpath("m", package.path) == "sub/m.lua")
            local mod_res, loader_path = require("m")
            assert(mod_res[1] == "m" and mod_res[2] == "sub/m.lua" and loader_path == "sub/m.lua")

            -- 3. `collectgarbage("step", siz)` work accumulation.
            collectgarbage("stop")
            local function count_steps(sz)
                local steps = 0
                repeat steps = steps + 1 until collectgarbage("step", sz)
                return steps
            end
            assert(count_steps(10) < count_steps(2))
            assert(count_steps(20000) == 1)
            collectgarbage("restart")

            -- 4. Top-level function `debug.getupvalue` / `setupvalue` / `upvaluejoin`.
            local top_x, top_y = 41, 99
            local function read_top() return top_x end
            local function read_other() return top_y end
            local uname, uval = debug.getupvalue(read_top, 1)
            assert(uname == "top_x" and uval == 41)
            assert(debug.setupvalue(read_top, 1, 42) == "top_x" and read_top() == 42)
            debug.upvaluejoin(read_top, 1, read_other, 1)
            assert(read_top() == 99)
            "##,
            "@deep_dive_part1.lua",
        )
        .expect("deep-dive Lua 5.4.8 compliance checks part 1");
        let _ = std::fs::remove_dir_all(&dir);
    }
}

#[cfg(feature = "jit")]
#[test]
fn lua54_upstream_compliance_xpcall_string_utf8_pack_math_os_edges() {
    for threshold in [0_u32, 100] {
        let mut lua = Lua::with_config(cit_lua::LuaConfig::default().with_jit_threshold(threshold));
        lua.exec_named(
            r##"
            -- 5. `xpcall` upfront validation, handler-before-TBC order, and C-call yield guards.
            local called_bad = false
            assert(not pcall(xpcall, function() called_bad = true end, 123) and not called_bad)
            local seq = {}
            local xok, xmsg = xpcall(function()
                local c <close> = setmetatable({}, {
                    __close = function(_, err) seq[#seq + 1] = "close:" .. tostring(err) end
                })
                error("ebase", 0)
            end, function(e)
                seq[#seq + 1] = "msgh:" .. tostring(e)
                return "wrapped:" .. tostring(e)
            end)
            assert(not xok and xmsg == "wrapped:ebase")
            assert(seq[1] == "msgh:ebase" and seq[2] == "close:wrapped:ebase")

            local co = coroutine.create(function()
                assert(not pcall(tostring, setmetatable({}, { __tostring = function() coroutine.yield() end })))
                local lfn, lerr = load(function() coroutine.yield() end)
                assert(lfn == nil and string.find(lerr, "yield") ~= nil)
                return "ok"
            end)
            local cok, cres = coroutine.resume(co)
            assert(cok and cres == "ok")

            -- 6. String methods, custom `string` methods, `__tostring` on numbers, and string arith mt.
            assert(("z"):pack("ok") == "ok\0")
            string.custom_tag = function(s) return "[" .. s .. "]" end
            assert(("abc"):custom_tag() == "[abc]")
            string.custom_tag = nil
            assert(tostring(setmetatable({}, { __tostring = function() return 777 end })) == "777")
            local orig_add = getmetatable("").__add
            assert(type(orig_add) == "function" and orig_add("2", "3") == 5)
            getmetatable("").__add = function(a, b) return " custom:" .. a .. "+" .. b end
            assert(("2" + "3") == " custom:2+3")
            getmetatable("").__add = nil
            assert(not pcall(function() return "2" + "3" end))
            getmetatable("").__add = orig_add
            assert(("2" + "3") == 5)

            -- 7. Lexer/stdlib precision: ASCII tonumber, hex sticky rounding, select, utf8, pack/unpack, math, os.
            assert(tonumber("\u{00A0}42") == nil and tonumber(" \t\v\f42 ") == 42)
            assert(not pcall(tonumber, 10, 10))
            assert(tonumber("0x1.fffffffffffff8000000000000001p0") == 2.0)
            assert(select("#extra", "a", "b", "c") == 3)
            local aok, aerr = pcall(function() assert(false, "custom_assert_msg") end)
            assert(not aok and string.find(aerr, ": custom_assert_msg", 1, true) ~= nil)
            assert(not pcall(utf8.codepoint, "\xC0\x80", 1, 1, true))
            assert(not pcall(utf8.codes, "\x80"))
            assert(not pcall(function() for _ in utf8.codes("a\x80") do end end))
            assert(string.format("%q", "a\rb") == "\"a\\13b\"")
            assert(not pcall(string.pack, "i4", "not_a_num"))
            assert(not pcall(string.pack, "z", {}))
            assert(string.unpack("B", "\x2A\x2B", 0) == 0x2A)
            assert(string.unpack("B", "\x2A\x2B", -99) == 0x2A)
            assert(not pcall(math.randomseed, nil))
            assert(pcall(math.randomseed, 1, 2, 3))
            local box = function(v)
                return setmetatable({ v = v }, { __lt = function(a, b) return a.v < b.v end })
            end
            assert(math.min(box(5), box(2), box(9)).v == 2)
            assert(math.max(box(5), box(2), box(9)).v == 9)
            assert(os.difftime(125) == 125.0)
            "##,
            "@deep_dive_part2.lua",
        )
        .expect("deep-dive Lua 5.4.8 compliance checks part 2");
    }
}
