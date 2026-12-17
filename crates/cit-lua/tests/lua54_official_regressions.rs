//! Self-contained ISO Lua 5.4.8 conformance regression tests locking down every specification
//! edge case verified during Wave D across both hybrid Tier-0/JIT (`jit_threshold = 2`) and eager
//! full Cranelift JIT (`jit_threshold = 0`).
//!
//! When `CIT_LUA_OFFICIAL_SUITE_DIR` is set to a local directory containing the official PUC-Rio
//! Lua 5.4.8 test files, the optional `official_suite_env_gated` test also executes the portable
//! files unmodified under both JIT thresholds.

use std::path::PathBuf;

use cit_lua::{Lua, LuaBytes, LuaConfig, LuaError, LuaPrintMode};

fn run_both_tiers(script: &str, name: &str) {
    for threshold in [2u32, 0u32] {
        let cfg = LuaConfig::default()
            .with_fuel(5_000_000)
            .with_print_mode(LuaPrintMode::Discard)
            .with_warnings_enabled(false)
            .with_jit_threshold(threshold);
        let mut lua = Lua::with_config(cfg);
        if let Err(err) = lua.exec_named(script, name) {
            panic!("{name} failed at jit_threshold={threshold}: {err}");
        }
    }
}

#[test]
fn vm_sandbox_uses_global_env_and_mutable_isolated_string_metatable() {
    run_both_tiers(
        r#"
        -- Missing sandboxed globals evaluate to nil at runtime instead of failing compile time.
        assert(io == nil and loadfile == nil and dofile == nil)
        if io then error("unreachable") end
        local ok_io = pcall(function() return io.open("x") end)
        local ok_os = pcall(function() return os.execute("id") end)
        assert(not ok_io and not ok_os)

        -- Per-VM mutable string metatable (required by bwcoercion-style libraries).
        local smt = getmetatable("")
        assert(type(smt) == "table" and smt.__index == string)
        smt.__band = function(a, b) return tonumber(a) & tonumber(b) end
        assert(("0xff" & 0x0f) == 0x0f)
        smt.__band = nil
        "#,
        "@sandbox_and_smt.lua",
    );

    let mut vm_a = Lua::new();
    let mut vm_b = Lua::new();
    vm_a.exec("getmetatable('').custom_tag = 77").expect("set tag in vm_a");
    assert!(vm_b.eval::<bool>("getmetatable('').custom_tag == nil").expect("isolated vm_b"));
}

#[test]
fn raw_byte_chunks_and_shebang_rules() {
    let mut lua = Lua::new();
    let raw: &[u8] = b"# first-line file comment\nlocal s = \"hi\\xfe\xff\"\nreturn #s, string.byte(s, 3), string.byte(s, 4)\n";
    let (len, b3, b4): (i64, i64, i64) =
        lua.eval_named_bytes(raw, "@raw.lua").expect("eval raw bytes");
    assert_eq!((len, b3, b4), (4, 0xFE, 0xFF));

    let cid =
        lua.load_chunk_named_bytes(b"return \"\x80\xff\"", "@binlit.lua").expect("load bytes");
    let out: LuaBytes = lua.call_chunk(cid, ()).expect("call raw byte chunk");
    assert_eq!(out.0, vec![0x80, 0xFF]);

    // `load()` accepts raw non-UTF-8 string literals and rejects `#` on line 1 for string chunks.
    lua.exec(
        r##"
        local f = assert(load("return '\xfe\xff'"))
        assert(#f() == 2 and string.byte(f(), 2) == 255)
        assert(not load("#=1", ""))
        "##,
    )
    .expect("load raw bytes and reject # in string chunks");
}

#[test]
fn lexer_wrapping_hex_escapes_cr_comments_and_return_grammar() {
    run_both_tiers(
        r#"
        -- Hex literals > u64::MAX wrap modulo 2^64 (both lexer and tonumber).
        assert(0x13121110090807060504030201 == 0x0807060504030201)
        assert(tonumber("0x1" .. string.rep("0", 30)) == 0)
        assert(math.type(tonumber("0x1" .. string.rep("0", 30))) == "integer")

        -- `\z` and CR-only line endings / comments update line numbers accurately.
        local d = require("debug")
        local f = assert(load("return 'abc\\z  \n   efg', require'debug'.getinfo(1).currentline", ""))
        local s, ln = f()
        assert(s == "abcefg" and ln == 2)
        local cr_prog = "local a = 1 -- comment\rlocal b = 2\rreturn a + b, require'debug'.getinfo(1).currentline"
        local sum, cr_ln = assert(load(cr_prog, ""))()
        assert(sum == 3 and cr_ln == 3)

        -- Invalid escapes, raw newline in quoted string, malformed numbers, and `return;;`.
        local function check_err(code, pat)
            local ok, msg = load(code, "")
            assert(not ok and string.find(msg, pat), tostring(msg))
        end
        check_err('return "\\x"', [[near .-\x"]])
        check_err('return "\\g"', [[near .-\g']])
        check_err('return "\\999"', [[near .-\999"]])
        check_err('return "abc\\u{100000000}"', [[near .-abc\u{100000000]])
        check_err("return 'unclosed", "near <eof>")
        check_err("return 'raw\nnewline'", "unfinished string")
        check_err("return 0xe-", "near <eof>")
        check_err("return 0xep-p", "malformed number")
        check_err("return 1print()", "malformed number")
        check_err("return;;", "return")
        check_err("local x <bad> = 1", "unknown attribute 'bad'")
        check_err("local x <const> = 1\nx = 2", ":2: attempt to assign to const variable 'x'")

        -- Non-prefix literals do not attach call suffixes across newlines.
        local captured = nil
        local v = nil
        (function(x) captured = x end)(23)
        assert(v == nil and captured == 23)
        "#,
        "@lexer_and_grammar.lua",
    );
}

#[test]
fn goto_label_scoping_and_logical_single_value_adjustment() {
    run_both_tiers(
        r#"
        -- Inner block label before a later outer label of the same name is valid in Lua 5.4.
        local function test_g(a)
            if a == 1 then
                goto l1
            elseif a == 4 then
                goto l1
                error("unreachable")
                ::l1:: a = a + 1
            end
            do return a end
            ::l1:: return "outer"
        end
        assert(test_g(1) == "outer" and test_g(4) == 5)

        -- Jumping into a local variable's scope names the local variable (including repeat..until).
        local st1, m1 = load("goto l1; local aa ::l1:: print(3)")
        assert(not st1 and string.find(m1, "local 'aa'"))
        local st2, m2 = load("repeat if x then goto c end; local xuxu = 1; ::c:: until xuxu < 2")
        assert(not st2 and string.find(m2, "local 'xuxu'"))

        -- Logical `and`/`or` adjust to a single value even in `return`.
        local function multi() return 10, 20, 30 end
        local function ret_or() return nil or multi() end
        local function ret_and() return true and multi() end
        local a, b = ret_or()
        local c, d = ret_and()
        assert(a == 10 and b == nil and c == 10 and d == nil)
        "#,
        "@goto_and_logic.lua",
    );
}

#[test]
fn stdlib_arity_format_pack_utf8_table_math_and_env() {
    run_both_tiers(
        r#"
        -- 0-arg arity checks and numeric `error(n)` preservation.
        assert(not pcall(type))
        assert(not pcall(tostring))
        assert(not pcall(tonumber))
        local ok_e, num_e = pcall(error, 111)
        assert(not ok_e and num_e == 111 and type(num_e) == "number")

        -- `string.format` `%p` string identity, gsub reuse, `%s` NUL + `__name`, modifier checks.
        local s = string.rep("a", 100)
        local r_same = string.gsub(s, ".", function() return nil end)
        local r_diff = string.gsub(s, ".", function(x) return x end)
        assert(string.format("%p", s) == string.format("%p", r_same))
        assert(string.format("%p", s) ~= string.format("%p", r_diff))
        assert(string.format("%p", string.rep("z", 200)) ~= string.format("%p", string.rep("z", 200)))
        assert(string.format("\0%s\0", "\0\1") == "\0\0\1\0")
        assert(not pcall(string.format, "%10s", "\0"))
        assert(not pcall(string.format, "%100d", 1))
        assert(not pcall(string.format, "%F", 1.0))
        assert(not pcall(string.format, "%10q", "x"))
        local named = setmetatable({}, { __name = "Widget" })
        assert(string.format("%.8s", named) == "Widget: ")

        -- `string.pack` / `string.unpack` 1..=16 byte integer widths and `cN` overflow check.
        local p16 = string.pack(">i16", -42)
        assert(#p16 == 16 and string.unpack(">i16", p16) == -42)
        assert(not pcall(string.pack, "c3", "1234"))
        local ok_lim, msg_lim = pcall(string.pack, "Xi17")
        assert(not ok_lim and string.find(msg_lim, "%(17%) out of limits %[1,16%]"))

        -- `utf8.len` and `utf8.codepoint` out-of-bounds checks.
        assert(not pcall(utf8.len, "abc", 0, 2))
        assert(not pcall(utf8.len, "abc", 1, 4))
        assert(not pcall(utf8.codepoint, "abc", 4))

        -- `ipairs` identity + maxinteger wrap-around; `table.insert` wrap-around; `table.move` lazy step; `table.sort`.
        assert(ipairs({}) == ipairs({}))
        local f = ipairs({})
        local k, v = f({ [math.mininteger] = 99 }, math.maxinteger)
        assert(k == math.mininteger and v == 99)
        local ti = setmetatable({}, { __len = function() return math.maxinteger end })
        table.insert(ti, 7)
        assert(ti[math.mininteger] == 7)
        local moved_k
        local tm = setmetatable({}, {
            __index = function(_, idx) return idx end,
            __newindex = function(_, idx) moved_k = idx; error() end,
        })
        local st_m, err_m = pcall(table.move, tm, 1, math.maxinteger, 0)
        assert(not st_m and err_m == nil and moved_k == 0)
        assert(not pcall(table.sort, { 1, 2, 3, 4 }, function() return true end))
        assert(not pcall(table.sort, setmetatable({}, { __len = function() return math.maxinteger end })))
        local ok_cc, err_cc = pcall(table.concat, {}, " ", math.maxinteger, math.maxinteger)
        assert(not ok_cc and string.find(err_cc, "at index " .. math.maxinteger))

        -- IEEE-754 exact float modulo (`luai_nummod`) and Lua 5.4 `xoshiro256**` PRNG.
        for i = 10, 120 do
            assert((2 ^ i) % 3 == (i % 2) + 1)
        end
        math.randomseed(1007)
        assert(math.random(0) == 0x7a7040a5a323c9d6)

        -- Unary metamethods receive `(a, a)`; `{[0] = op, ...}` expands trailing varargs.
        local cap
        local u = setmetatable({}, {
            __unm = function(...) cap = { [0] = "unm", ... }; return (...) end,
        })
        assert(-u == u and #cap == 2 and cap[1] == u and cap[2] == u)

        -- Chunk-level `_ENV` assignment isolates globals from `_G`.
        _G.OUTER_X = 20
        local env_chunk = assert(load("_ENV = setmetatable({}, {__index = _G}); OUTER_X = OUTER_X + 10; return OUTER_X"))
        assert(env_chunk() == 30 and _G.OUTER_X == 20)
        _G.OUTER_X = nil
        "#,
        "@stdlib_and_math.lua",
    );
}

#[cfg(feature = "jit")]
#[test]
fn coroutines_tbc_gc_debug_hooks_and_binary_dump() {
    run_both_tiers(
        r#"
        local d = require("debug")

        -- Main thread identity & yieldability + non-yieldable C boundaries (`table.sort`, `string.gsub`).
        local main, ismain = coroutine.running()
        assert(type(main) == "thread" and ismain and coroutine.status(main) == "running")
        assert(not coroutine.resume(main) and not coroutine.isyieldable(main))
        local wrap_c = coroutine.wrap(function()
            assert(not pcall(table.sort, { 1, 2, 3 }, coroutine.yield))
            local s = string.gsub("a", ".", function(c)
                assert(not coroutine.isyieldable())
                return c .. c
            end)
            assert(s == "aa")
            return 42
        end)
        assert(wrap_c() == 42)

        -- `coroutine.close` preserves `running` during `__close` and propagates numeric errors.
        local co
        co = coroutine.create(function()
            local _ <close> = setmetatable({}, { __close = function() coroutine.close(co) end })
            coroutine.yield(1)
        end)
        assert(coroutine.resume(co))
        local cst, cmsg = coroutine.close(co)
        assert(not cst and string.find(cmsg, "running coroutine"))

        -- Return multi-value preservation across `<close>` handlers & GC rooting of error during unwind.
        local function mk_close(fn) return setmetatable({}, { __close = fn }) end
        local function multi_tbc()
            local _ <close> = mk_close(function() end)
            return (function() return 1, 2, 3 end)()
        end
        local r1, r2, r3 = multi_tbc()
        assert(r1 == 1 and r2 == 2 and r3 == 3)
        local function err_with_gc()
            local _ <close> = mk_close(function(_, m) assert(string.find(m, "@Y")) end)
            local _ <close> = mk_close(function() collectgarbage() end)
            local _ <close> = mk_close(function() error("@Y") end)
        end
        local ok_gc, msg_gc = pcall(err_with_gc)
        assert(not ok_gc and string.find(msg_gc, "@Y"))

        -- Non-reentrant `collectgarbage()` inside `__gc` returns nil; automatic loop GC collects weak tables.
        local reent = true
        setmetatable({}, { __gc = function() reent = collectgarbage() end })
        collectgarbage()
        assert(not reent)
        local wk = setmetatable({ [1] = {} }, { __mode = "kv" })
        local n = 0
        while wk[1] and n < 50000 do
            local _ = n .. n .. n .. n
            n = n + 1
        end
        assert(wk[1] == nil)

        -- `debug.upvalueid`, `debug.upvaluejoin`, `debug.getupvalue`, `debug.setupvalue`, `string.dump`.
        local a, b = 3, 5
        local f1 = function() return a + b end
        local f2 = function() return b + a end
        assert(d.upvalueid(f1, 1) == d.upvalueid(f2, 2))
        d.upvaluejoin(f1, 2, f2, 2)
        assert(f1() == 6)

        local dumped = string.dump(function(x) return x * 3 end)
        assert(string.sub(dumped, 1, 4) == "\27Lua")
        assert(assert(load(dumped, "bin", "b"))(7) == 21)
        assert(not load(dumped, "bin", "t"))
        local ok_tr, msg_tr = load(string.sub(dumped, 1, #dumped - 1), "bin", "b")
        assert(not ok_tr and string.find(msg_tr, "truncated"))

        -- `debug.sethook` / `debug.gethook` on coroutine ("clr").
        local events = {}
        local hco = coroutine.create(function()
            coroutine.yield(10)
            return 20
        end)
        d.sethook(hco, function(ev) events[#events + 1] = ev end, "clr")
        repeat until not coroutine.resume(hco)
        assert(table.concat(events, ",") == "call,line,call,return,line,return", table.concat(events, ","))
        "#,
        "@coro_tbc_debug_dump.lua",
    );
}

#[test]
fn lua54_syntax_near_tokens_limits_and_goto_lines() {
    run_both_tiers(
        r##"
        local function checksyntax(prog, token, line)
            local f, msg = load(prog)
            assert(not f, prog)
            if not string.find(token, "^<%a") then token = "'" .. token .. "'" end
            token = string.gsub(token, "(%p)", "%%%1")
            local pt = string.format([[^%%[string ".*"%%]:%d: .- near %s$]], line, token)
            assert(string.find(msg, pt), tostring(msg))
            return msg
        end
        local m_close = checksyntax("  local a = {4\n\n", "<eof>", 3)
        assert(string.find(m_close, "'}' expected (to close '{' at line 1)", 1, true), m_close)
        checksyntax("syntax error", "error", 1)
        checksyntax("1.000", "1.000", 1)
        checksyntax("[[a]]", "[[a]]", 1)
        checksyntax("'aa'", "'aa'", 1)
        checksyntax("while << do end", "<<", 1)
        checksyntax("for >> do end", ">>", 1)
        checksyntax("a\1a = 1", "<\\1>", 1)
        checksyntax("\255a = 1", "<\\255>", 1)

        -- goto/label exact line citations.
        local _, e_dup = load("::A:: a = 1\n::A::")
        assert(string.find(e_dup, "label 'A' already defined", 1, true) and string.find(e_dup, "line 1"))
        local _, e_inv = load("a = 1\ngoto A\ndo ::A:: end")
        assert(string.find(e_inv, "no visible label 'A'", 1, true) and string.find(e_inv, "line 2"))

        -- LUA_IDSIZE (60 - 1 = 59 bytes max) for @file, =exact, and string sources.
        for _, src in ipairs({ "@" .. string.rep("x", 70), "=" .. string.rep("x", 70), string.rep("x", 60) }) do
            local _, m = load("x", src)
            local pre = string.match(m, "^([^:]*):")
            assert(pre and #pre <= 59, tostring(m))
        end

        -- Syntax recursion / register / upvalue / local variable limits.
        local _, e_multi = load("local a; a" .. string.rep(",a", 500))
        assert(string.find(e_multi, "too many") or string.find(e_multi, "overflow"))
        local _, e_regs = load("a = f(x" .. string.rep(",x", 260) .. ")")
        assert(string.find(e_regs, "too many registers", 1, true))
        local parts = {}
        for j = 1, 220 do parts[j] = "v" .. j end
        local _, e_loc = load("\nfunction foo()\n  local " .. table.concat(parts, ",") .. "\n")
        assert(string.find(e_loc, "too many local variables", 1, true) and string.find(e_loc, "line 2"))
        local ua, ub, uexpr = {}, {}, {}
        for j = 1, 128 do
            ua[j] = "a" .. j; ub[j] = "b" .. j; uexpr[j] = "a" .. j .. "+b" .. j
        end
        local ucode = "local function fA()\n  local " .. table.concat(ua, ",")
            .. "\nlocal function fB()\n  local " .. table.concat(ub, ",")
            .. "\nfunction fC() return " .. table.concat(uexpr, "+") .. "\nend end end"
        local _, e_uv = load(ucode)
        assert(string.find(e_uv, "too many upvalues", 1, true) and string.find(e_uv, "line 5"))
        "##,
        "@syntax_diag.lua",
    );
}

#[test]
fn lua54_runtime_provenance_metatable_name_and_multiline_errors() {
    run_both_tiers(
        r##"
        local d = require("debug")
        local function doit(s)
            local f, msg = load(s)
            if not f then return msg end
            local ok, err = pcall(f)
            return (not ok) and err
        end
        local function cm(prog, want)
            local got = tostring(doit(prog))
            assert(string.find(got, want, 1, true), prog .. " => " .. got .. " (want " .. want .. ")")
        end

        -- Provenance hints across global, local, upvalue, field, method, metamethod, and tail calls.
        cm("aaa=1; bbbb=2; aaa=math.sin(3)+bbbb(3)", "global 'bbbb'")
        cm("aaa={}; do local aaa=1 end; aaa:bbbb(3)", "method 'bbbb'")
        cm("local a={}; a.bbbb(3)", "field 'bbbb'")
        cm("local a; a(13)", "local 'a'")
        cm("local a={}; return a.bbbb(3)", "field 'bbbb'")
        cm("aaa={}; return aaa:bbbb(3)", "method 'bbbb'")
        cm("a = {_ENV = {}}; print(a._ENV.x + 1)", "field 'x'")
        cm("print(('_ENV').x + 1)", "field 'x'")
        cm("local _ENV = {x={}}; a = a + 1", "global 'a'")
        cm("local a,b,c; (function() a = b + 1.1 end)()", "upvalue 'b'")
        cm("local a,b,cc; (function() a = cc[1] end)()", "upvalue 'cc'")
        cm("local a,b,cc; (function() a.x = 1 end)()", "upvalue 'a'")
        cm("local a = setmetatable({}, {__add = 34}); a = a + 1", "metamethod 'add'")
        cm("local a = setmetatable({}, {__lt = {}}); a = a > a", "metamethod 'lt'")
        cm("aaa=1; local aaa,bbbb=2,3; aaa = math.sin(1) and bbbb(3)", "local 'bbbb'")
        cm("aaa=1; local aaa,bbbb=2,3; aaa = bbbb(1) or aaa(3)", "local 'bbbb'")
        assert(not string.find(doit("aaa={13}; local bbbb=1; aaa[bbbb](3)"), "'bbbb'", 1, true))
        assert(not string.find(doit("aaa={}; x=(aaa or aaa)+(aaa and aaa)"), "'aaa'", 1, true))
        assert(not string.find(doit("aaa={}; (aaa or aaa)()"), "'aaa'", 1, true))
        cm("local a = setmetatable({}, {__index = 10}).x", "attempt to index a number value")
        _G.aaa, _G.bbbb, _G.a = nil, nil, nil

        -- `__name` metatable formatting across arithmetic, bitwise, comparison, and builtins.
        local x = setmetatable({}, { __name = "My Type" })
        local y = setmetatable({}, { __name = "Other Type" })
        _G.XX, _G.YY = x, y
        cm("return XX + 1", "on a My Type value")
        cm("return ~XX", "on a My Type value")
        cm("return XX < XX", "two My Type values")
        cm("return {} < XX", "table with My Type")
        cm("return XX < YY", "My Type with Other Type")
        cm("math.sin(XX)", "(number expected, got My Type)")
        _G.XX, _G.YY = nil, nil

        -- Method-call `bad self` / `#1` shifting & global builtin lookup & light userdata.
        cm("local t = setmetatable({}, {__index = string}); t:sub()", "bad self")
        cm("string.sub('a', {})", "#2")
        cm("('a'):sub{}", "#1")
        cm("table.sort({1,2,3}, table.sort)", "'table.sort'")
        cm("string.gsub('s', 's', setmetatable)", "'setmetatable'")
        local luv = d.upvalueid(assert(load("return function() return _G end"))(), 1)
        local ok_uv, err_uv = pcall(d.setuservalue, luv, {})
        assert(not ok_uv and string.find(err_uv, "light userdata", 1, true), tostring(err_uv))

        -- Stripped `string.dump(f, true)` reports `?:-1:`.
        local sf = assert(load(string.dump(function() local a = {}; return a + 2 end, true)))
        local ok_sf, err_sf = pcall(sf)
        assert(not ok_sf and string.find(err_sf, "^%?:%-1:.*table value"), tostring(err_sf))

        -- Multi-line operator and call line numbers.
        local function lineerr(code, expected)
            local _, m = pcall(assert(load(code)))
            assert(tonumber(string.match(m, ":(%d+):")) == expected, code .. " => " .. tostring(m))
        end
        lineerr("\n\n for k,v in \n 3 \n do \n print(k) \n end", 4)
        lineerr("a = \na\n+\n{}", 3)
        lineerr("a = \n3\n+\n(\n4\n/\nprint)", 6)
        lineerr("a = \nprint\n+\n(\n4\n/\n7)", 3)
        lineerr("a\n=\n-\n\nprint\n;", 3)
        lineerr("local a = {x = 13}\na\n.\nx\n(\n23\n)\n", 5)
        lineerr("local a = {x = 13}\na\n.\nx\n(\n23 + a\n)\n", 6)

        -- Short-circuit `or` copy-propagation must respect `ClearVar` on spill temporaries.
        local opts = {}
        local depth = opts.depth or (math.huge)
        assert(depth == math.huge, tostring(depth))
        "##,
        "@runtime_diag.lua",
    );
}

const OFFICIAL_SUITE_SETUP: &str = r##"
_U = true; _soft = true; _port = true; _nomsg = true; T = nil
Message = function() end
local _d = debug; package.loaded.debug = _d; debug = nil
local function _tname(v)
    local m = _d.getmetatable(v)
    if type(m) == "table" and type(m.__name) == "string" then return m.__name end
    return type(v)
end
local _mt = {
    __name = "FILE*",
    __gc = function(self)
        if self == nil then error("bad argument #1 to '__gc' (FILE* expected, got no value)", 2) end
    end,
    __index = { write = function(s) return s end, flush = function() return true end, close = function() return true end },
}
_d.setmetatable(__noop_stdin, _mt); _d.setmetatable(__noop_stdout, _mt); _d.setmetatable(__noop_stderr, _mt)
local _saved_stdin = __noop_stdin
io = {
    stdin = __noop_stdin,
    stdout = __noop_stdout,
    stderr = __noop_stderr,
    input = function(f)
        if f == nil then return _saved_stdin end
        if _d.getmetatable(f) == _mt then return f end
        error("bad argument #1 to 'input' (FILE* expected, got " .. _tname(f) .. ")", 2)
    end,
    write = function(...)
        for i = 1, select("#", ...) do
            local v = select(i, ...)
            local tv = type(v)
            if tv ~= "string" and tv ~= "number" then
                error("bad argument #" .. i .. " to 'io.write' (string expected, got " .. _tname(v) .. ")", 2)
            end
        end
        return true
    end,
    flush = function() return true end,
}
package.loaded.io = io
__noop_stdin, __noop_stdout, __noop_stderr = nil, nil, nil
loadfile = function(name, mode, env)
    local ok, data = pcall(__read_test_file, name)
    if not ok then return nil, data end
    if env ~= nil then return load(data, "@" .. name, mode or "bt", env) end
    return load(data, "@" .. name, mode or "bt")
end
dofile = function(name)
    local f, err = loadfile(name)
    if not f then error(err, 2) end
    return f()
end
"##;

#[test]
fn official_lua54_suite_env_gated() -> Result<(), LuaError> {
    let Ok(dir_str) = std::env::var("CIT_LUA_OFFICIAL_SUITE_DIR") else {
        return Ok(());
    };
    let dir = PathBuf::from(dir_str);
    let portable = [
        "bitwise.lua",
        "calls.lua",
        "closure.lua",
        "constructs.lua",
        "coroutine.lua",
        "errors.lua",
        "events.lua",
        "gc.lua",
        "gengc.lua",
        "goto.lua",
        "literals.lua",
        "locals.lua",
        "math.lua",
        "nextvar.lua",
        "pm.lua",
        "sort.lua",
        "strings.lua",
        "tpack.lua",
        "utf8.lua",
        "vararg.lua",
        "attrib.lua",
        "big.lua",
        "verybig.lua",
        "cstack.lua",
        "code.lua",
    ];
    for threshold in [2u32, 0u32] {
        for file in portable {
            let src = std::fs::read(dir.join(file)).expect("read official Lua 5.4.8 test");
            let cfg = LuaConfig::default()
                .with_fuel(50_000_000)
                .with_print_mode(LuaPrintMode::Discard)
                .with_warnings_enabled(false)
                .with_module_dir(&dir)
                .with_jit_threshold(threshold);
            let mut lua = Lua::with_config(cfg);
            let ud_in = lua.create_userdata(0u8)?;
            let ud_out = lua.create_userdata(1u8)?;
            let ud_err = lua.create_userdata(2u8)?;
            lua.set("__noop_stdin", ud_in)?;
            lua.set("__noop_stdout", ud_out)?;
            lua.set("__noop_stderr", ud_err)?;
            let read_dir = dir.clone();
            lua.register_try_fn("__read_test_file", move |name: String| {
                if name.contains("..") || name.starts_with('/') {
                    return Err(format!("disallowed path: {name}"));
                }
                std::fs::read(read_dir.join(&name))
                    .map(LuaBytes)
                    .map_err(|e| format!("{name}: {e}"))
            })?;
            lua.exec_named(OFFICIAL_SUITE_SETUP, "setup")?;
            lua.exec_named_bytes(&src, &format!("@{file}"))
                .unwrap_or_else(|e| panic!("{file} (jit_threshold={threshold}) failed: {e}"));
        }
    }
    Ok(())
}
