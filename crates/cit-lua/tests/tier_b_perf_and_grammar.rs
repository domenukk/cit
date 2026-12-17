//! Tier-B inline-IC, zero-copy unpack/UTF-8, unboxed `f64` SSA, SRA, grammar, and soundness tests.

#[cfg(feature = "jit")]
use cit_lua::jit::mutator_jit::JitStateMap;
use cit_lua::lua::{compile_lua, eval_lua};

#[test]
fn test_rank2_inline_record_ic_and_multi_table_arrays() -> Result<(), Box<dyn std::error::Error>> {
    // 3-, 4-, and 9-field records, multi-record loops, OOP metatables, nil delete, and live mt edit.
    let rec_out = eval_lua(
        r#"
        local mt_newidx = 0
        local MT = {
            __index = function(_, k) return k == "fallback" and 77 or -1 end,
            __newindex = function(t, k, v) mt_newidx = mt_newidx + 1; rawset(t, k, v) end,
        }
        local list3, list4 = {}, {}
        for i = 1, 16 do
            list3[i] = { x = i, y = i * 2, z = i * 3 }
            list4[i] = setmetatable({ a = i, b = 10, c = 20, d = 30 }, MT)
        end
        local sum = 0
        for i = 1, 16 do
            local r3, r4 = list3[i], list4[i]
            r3.z = r3.x + r3.y + r3.z
            r4.a = r4.a + r4.b + r4.c + r4.d + r4.fallback
            sum = sum + r3.z + r4.a
        end
        list4[1].fresh = 55
        list4[1].a = nil
        local after_del = list4[1].a
        MT.__index = function(_, k) return k == "a" and 404 or 0 end
        local after_mt_mut = list4[1].a

        local wide = { f1=1, f2=2, f3=3, f4=4, f5=5, f6=6, f7=7, f8=8, f9=9 }
        for _ = 1, 8 do wide.f9 = wide.f9 + wide.f1 + wide.f5 end

        -- Multi-table array loop (zero 1-slot IC thrash) + sparse hole + negative/float fallback.
        local a, b, c = {}, {}, {}
        for i = 1, 20 do a[i] = i; b[i] = i * 3; c[i] = 0 end
        for i = 1, 20 do c[i] = a[i] + b[i] end
        c[10] = nil
        local sparse_len_ok = (c[10] == nil) and (c[20] == 80) and (c[0] == nil) and (c[-1] == nil)
        return string.format(
            "%d:%d:%d:%d:%d:%d:%s",
            sum, mt_newidx, list4[1].fresh, after_del, after_mt_mut, wide.f9, tostring(sparse_len_ok)
        )
        "#,
    )?;
    assert_eq!(rec_out, b"3144:1:55:-1:404:57:true");
    Ok(())
}

#[cfg(feature = "jit")]
#[test]
fn test_rank3_inline_str_len_byte_endian_eq_and_type_checks(
) -> Result<(), Box<dyn std::error::Error>> {
    let out = eval_lua(
        r#"
        local function multi() return 10, 20, 30 end
        local function single_byte(s, i) multi(); return string.byte(s, i) end
        local b1, b2 = single_byte("AZ", 2)
        assert(b1 == 90 and b2 == nil)
        assert(string.byte("Q") == 81 and string.byte("") == nil)
        assert(string.byte("abc", 4) == nil and string.byte("abc", -1) == 99 and string.byte("abc", 0) == nil)
        assert(string.len("hello\0!") == 7 and string.len(12345) == 5 and #"" == 0)
        assert(not pcall(string.len, {}))

        local t_intmap = { 10, 20, [5] = 50 }
        assert(#t_intmap == 2 and #{ 1, 2, 3, 4 } == 4)

        local bin = "\x01\x02\x03\x04\x05"
        assert(cit.u16_le(bin, 2) == 0x0302 and cit.u16_be(bin, 2) == 0x0203)
        assert(cit.u32_le(bin, 2) == 0x05040302 and cit.u32_be(bin, 2) == 0x02030405)
        assert(cit.u32_le(bin, 3) == nil and cit.u16_be(bin, 5) == nil)

        -- ConstStr equality across lengths 0..=9 + >8B + non-str + __eq table.
        local p = "a"
        local eq_ok = ("" == "") and ((p .. "") == "a") and ((p .. "b") == "ab")
            and ((p .. "bc") == "abc") and ((p .. "bcd") == "abcd")
            and ((p .. "bcde") == "abcde") and ((p .. "bcdef") == "abcdef")
            and ((p .. "bcdefg") == "abcdefg") and ((p .. "bcdefgh") == "abcdefgh")
            and ((p .. "bcdefghi") == "abcdefghi")
            and ((p .. "bcdefgX") ~= "abcdefgh") and ((p .. "bcdefghiX") ~= "abcdefghi")
            and ("alpha" ~= "beta") and (123 ~= "123")
            and (setmetatable({}, { __eq = function() return true end }) ~= "abc")

        local side = 0
        local function bump(v) side = side + 1; return v end
        local co = coroutine.create(function() end)
        local ty_ok = (type(bump(nil)) == "nil") and (type(true) == "boolean")
            and (type(42) == "number") and (type(1.5) == "number") and (type(math.pi) == "number")
            and (type(0x7FFE123456789ABC) == "number") and ("string" == type("s"))
            and (type({}) == "table") and (type(bump) == "function") and (type(co) == "thread")
            and (type(42) ~= "userdata") and (math.type(0x7FFE000000000001) == "integer")
            and (math.type(1.5) == "float") and (math.type(math.pi) == "float")
            and (math.type("1") == nil) and (side == 1)
        return tostring(eq_ok and ty_ok)
        "#,
    )?;
    assert_eq!(out, b"true");

    // Verify cached sub-function with s == "alpha" works across distinct constant pools.
    let sub_src = "local function check_tok_991(s) if s == \"alpha\" then return 1 elseif s == \"long_token_xyz\" then return 2 else return 0 end end\n";
    let s1 = format!("{sub_src}local k1 = \"pad_one\"; return check_tok_991(\"al\" .. \"pha\") .. check_tok_991(k1)");
    let s2 = format!("{sub_src}local k1, k2, k3 = \"x\", \"y\", \"z\"; return check_tok_991(\"long_token_\" .. \"xyz\") .. check_tok_991(k1 .. k2 .. k3)");
    assert_eq!(eval_lua(&s1)?, b"10");
    assert_eq!(eval_lua(&s2)?, b"20");
    Ok(())
}

#[test]
fn test_rank4_zero_copy_unpack_utf8_and_dense_concat() -> Result<(), Box<dyn std::error::Error>> {
    let out = eval_lua(
        r#"
        local big = string.rep("\x78\x56\x34\x12", 2048)
        local v1, pos1 = string.unpack("<I4", big, 1)
        local v2, pos2 = string.unpack("<I4", big, 8189)
        assert(v1 == 0x12345678 and pos1 == 5 and v2 == 0x12345678 and pos2 == 8193)
        assert(string.sub("const", 4, 2) == "" and string.sub("const", 1, 5) == "const")
        local b1, b2, b3, b4 = string.byte("WXYZ", 1, 4)
        assert(b1 == 87 and b2 == 88 and b3 == 89 and b4 == 90)

        local u = "A\xC3\xA9\xE2\x82\xACZ"
        assert(utf8.len(u) == 4)
        local c1, c2, c3, c4 = utf8.codepoint(u, 1, #u)
        assert(c1 == 65 and c2 == 0xE9 and c3 == 0x20AC and c4 == 90)
        assert(utf8.offset(u, 3) == 4)
        local cps = {}
        for p, cp in utf8.codes(u) do cps[#cps + 1] = string.format("%d=%X", p, cp) end
        local bad_len, bad_pos = utf8.len("ab\xFFcd")
        assert(bad_len == nil and bad_pos == 3)

        local parts = {}
        for i = 1, 50 do parts[i] = "p" .. tostring(i) end
        local joined = table.concat(parts, ",", 1, 4)
        return table.concat(cps, "|") .. "::" .. joined .. "::" .. tostring(#table.concat(parts))
        "#,
    )?;
    assert_eq!(out, b"1=41|2=E9|4=20AC|7=5A::p1,p2,p3,p4::141");
    Ok(())
}

#[test]
fn test_rank5_signed_arith_bit32_math_and_unboxed_f64_ssa() -> Result<(), Box<dyn std::error::Error>>
{
    let out = eval_lua(
        r#"
        -- Signed-int +, -, *, &, |, ~, <<, >> and unary -x / ~x across 0x7FFE / 0x8001 / i64 edges.
        local a, b = -100005, 42003
        assert(a + b == -58002 and a - b == -142008 and (-30000) * 40000 == -1200000000)
        local i32_min = -2147483648
        assert(i32_min * i32_min == (1 << 62))
        local tag_lo = 0x7FFE000000000000
        local neg_tag = -tag_lo
        assert(-neg_tag == tag_lo and math.abs(neg_tag) == tag_lo)
        assert(-math.mininteger == math.mininteger and math.abs(math.mininteger) == math.mininteger)
        local inv_cand = ~tag_lo
        assert((inv_cand >> 48) == 0x8001 and ~inv_cand == tag_lo)
        assert(((tag_lo << 1) >> 1) == tag_lo and (0x7FFE << 48) == tag_lo)
        assert(math.min(-50, 12) == -50 and math.max(-50, 12) == 12)
        assert(math.ult(1, -1) and not math.ult(-1, 1))
        assert(math.floor(-7) == -7 and math.ceil(-7) == -7 and math.tointeger(-7) == -7 and tonumber(-7) == -7)
        assert(bit32.bnot(0) == 0xFFFFFFFF and bit32.band(-1, 0x1234) == 0x1234)
        assert(bit32.bor(0xF0000000, 0x0F) == 0xF000000F and bit32.bxor(-1, 0xFF) == 0xFFFFFF00)
        assert(bit32.lshift(1, 31) == 0x80000000 and bit32.lshift(1, 32) == 0)
        assert(bit32.rshift(-1, 24) == 0xFF and bit32.arshift(0x80000000, 4) == 0xF8000000)
        assert(bit32.lshift(0x10, -2) == 4)

        -- Unboxed local f64 SSA loops, -0.0, NaN, Inf, math.*, and exact 2^63 int-vs-float cmp.
        local acc = 0.0
        for i = 1, 64 do
            local x = i * 0.25
            acc = acc + math.sqrt(x * x) + math.abs(-x) - x
        end
        local fsum = 0.0
        for t = 0.0, 2.0, 0.5 do
            fsum = fsum + math.sin(t) * math.sin(t) + math.cos(t) * math.cos(t)
        end
        local nz = -(0.0)
        local nan = 0.0 / 0.0
        local edge_ok = (1.0 / nz == -math.huge) and (nz == 0) and (not (nan == nan))
            and (nan ~= nan) and (not (nan < 1.0)) and (math.min(1.5, 0.25) == 0.25)
            and (math.max(-2.5, -0.5) == -0.5) and (math.maxinteger ~= 9223372036854775807.0)
        return string.format("%.1f:%.1f:%s", acc, fsum, tostring(edge_ok))
        "#,
    )?;
    assert_eq!(out, b"520.0:5.0:true");
    Ok(())
}

#[cfg(feature = "jit")]
#[test]
fn test_rank6_7_9_11_mutable_sra_inline_calls_dirty_state_and_batch_wx(
) -> Result<(), Box<dyn std::error::Error>> {
    #[cfg(all(feature = "jit", not(target_family = "wasm")))]
    {
        use cit_lua::lua::{profile_and_benchmark_lua_mutator, JitBenchmarkOptions, JitDisasmMode};
        use std::time::Duration;

        // Rank 6: Mutable-field Record SRA + <=12-stmt helper inlining allocates 0 dynamic tables.
        let sra_rep = profile_and_benchmark_lua_mutator(
            r#"
            local K_BIAS = 5
            local function step_val(p, i)
                local v = p * 3 + i
                if (v & 1) == 0 then v = v + K_BIAS else v = v - 1 end
                return v & 0xFF
            end
            return function(buf, max_size)
                if #buf < 4 then return buf end
                local cur = { pos = 1, acc = 0 }
                for i = 1, 32 do
                    cur.acc = (cur.acc + step_val(cur.pos, i)) & 0xFFFF
                    cur.pos = cur.pos + 1
                end
                return cit.xor_u8(buf, 1, cur.acc & 0xFF)
            end
            "#,
            b"ABCD",
            &[],
            &JitBenchmarkOptions {
                iterations: 8,
                max_wall_time: Duration::from_millis(50),
                disasm_mode: JitDisasmMode::SummaryOnly,
                ..JitBenchmarkOptions::default()
            },
        )?;
        assert_eq!(sra_rep.benchmark.expect("bench").peak_dyn_tables, 0);
    }

    // Rank 7 & 11: Direct recursive call_indirect, stack-overflow pcall, coro depth, + batched 5-subfunc W^X.
    let call_out = eval_lua(
        r#"
        local function h1(x) if x <= 1 then return x end return h1(x - 1) + h1(x - 2) end
        local function h2(x) if x <= 0 then return 0 end return x + h2(x - 1) end
        local function h3(x) if x <= 0 then return 1 end return (x * h3(x - 1)) & 0xFFFF end
        local function h4(x) return (h4(x + 1)) end
        local function h5(x)
            if x == 0 then return coroutine.yield("mid") end
            return h5(x - 1) + 10
        end
        local ok_ovf = pcall(h4, 0)
        local co = coroutine.create(function() return h5(3) end)
        local ok1, y1 = coroutine.resume(co)
        local function deep_resume(n)
            if n == 0 then return coroutine.resume(co, 7) end
            return deep_resume(n - 1)
        end
        local ok2, y2 = deep_resume(5)
        return string.format("%d:%d:%d:%s:%s:%d", h1(12), h2(10), h3(6), tostring(ok_ovf), y1, y2)
        "#,
    )?;
    assert_eq!(call_out, b"144:55:720:false:mid:37");

    // Rank 9: Read-only persistent table skips re-export intact; nested write sets TBL_FLAG_DIRTY and persists.
    let dict_mut = compile_lua(
        r#"
        local state = { nested = { hits = 10 }, ro = 42 }
        return function(buf)
            if buf == "mut" then state.nested.hits = state.nested.hits + 5 end
            return tostring(state.nested.hits + state.ro)
        end
        "#,
    )?;
    let mut sm = JitStateMap::new();
    let mut seed = 1u64;
    for (inp, expect) in [(&b"ro"[..], &b"52"[..]), (b"ro", b"52"), (b"mut", b"57"), (b"ro", b"57")]
    {
        let mut b = inp.to_vec();
        dict_mut.mutate_vec_with_states_in_place(
            &mut b,
            64,
            &mut seed,
            20_000,
            &[],
            (Some(&mut sm), None),
        )?;
        assert_eq!(b.as_slice(), expect);
    }
    Ok(())
}

#[test]
fn test_compositional_grammar_lex_extract_idents_and_pick() -> Result<(), Box<dyn std::error::Error>>
{
    let lex_and_env = eval_lua(
        r#"
        local sql = [[
            -- ignore comment_ident
            /* ignore block_ident */
            SELECT col_a, (col_b + 0x10 - 3.5e-2) FROM tbl_main
            WHERE col_a ~= 'skip_quoted''id' AND col_b >= 42;
        ]]
        local idents = cit.extract_idents(sql, 4, 16, "--")
        local toks = cit.lex(sql, "--")
        local str_cnt, max_depth, saw_neq = 0, 0, false
        for i = 1, #toks do
            local t = toks[i]
            if t.kind == "str" then str_cnt = str_cnt + 1 end
            if t.depth > max_depth then max_depth = t.depth end
            if t.kind == "op" and t.text == "~=" then saw_neq = true end
            assert(string.sub(sql, t.pos, t.end_pos) == t.text)
        end
        assert(cit.pick({}) == nil)
        local p = cit.pick({ "only" })
        return table.concat(idents, ",") .. string.format("|%d:%d:%s:%s", str_cnt, max_depth, tostring(saw_neq), p)
        "#,
    )?;
    assert_eq!(lex_and_env, b"SELECT,col_a,col_b,FROM,tbl_main,WHERE|1:1:true:only");

    // Weighted recursive CFG + context-sensitive live environment (`cit.grammar_expand`) across calls.
    let grammar_mut = compile_lua(
        r#"
        local RULES = {
            query = {
                { w = 1, { "nt", "term" } },
                { w = 3, { "nt", "query" }, " ", { "oneof", "AND", "OR", "NOT" }, " ", { "nt", "term" } },
                { w = 2, "NEAR(", { "rep", 2, 3, " ", { "env", "toks", "alpha" } }, ", ", { "int", 0, 12 }, ")" },
                { w = 1, { "nt", "frame" } },
            },
            term = {
                { { "opt", 50, { "seq", { "env", "cols", "c0" }, ":" } }, { "opt", 30, "^" }, { "env", "toks", "beta" }, { "opt", 40, "*" } },
            },
            frame = {
                { { "oneof", "ROWS", "RANGE", "GROUPS" }, " BETWEEN ", { "boundary_int" }, " PRECEDING AND CURRENT ROW" },
            },
        }
        return function(buf, _max_size)
            local live = cit.extract_idents(buf, 3, 32, "--")
            local env = { cols = { "title", "body" }, toks = live }
            return cit.grammar_expand(RULES, "query", 5, env)
        end
        "#,
    )?;
    let mut distinct = std::collections::HashSet::new();
    let mut seed = 0x5eed_cafe_u64;
    for _ in 0..32 {
        let mut b = b"INSERT INTO docs VALUES(stem_one, stem_two, stem_three);".to_vec();
        grammar_mut.mutate_vec_in_place(&mut b, 4096, &mut seed, 50_000, &[])?;
        assert!(!b.is_empty());
        distinct.insert(b);
    }
    assert!(distinct.len() >= 16, "expected combinatorial diversity, got {}", distinct.len());
    Ok(())
}

#[test]
fn test_lua54_strict_string_char_and_concat_type_errors() -> Result<(), Box<dyn std::error::Error>>
{
    let out = eval_lua(
        r#"
        -- Valid string.char cases (empty, 0..=255, numeric string, exact float).
        assert(string.char() == "")
        assert(string.char(0, 37, 65, 255) == "\0%A\xFF")
        assert(string.char("66", 67.0) == "BC")

        -- Invalid string.char arguments must raise Lua 5.4 errors, never silently emit NUL.
        assert(not pcall(string.char, nil), "char nil")
        assert(not pcall(string.char, true), "char bool")
        assert(not pcall(string.char, {}), "char tbl")
        assert(not pcall(string.char, "abc"), "char str")
        assert(not pcall(string.char, 1.5), "char float")
        assert(not pcall(string.char, -1), "char neg")
        assert(not pcall(string.char, 256), "char 256")

        -- Invalid `..` operands across 2-, 3-, and 4-way fused concat must raise unless __concat is set.
        assert(("a" .. 42 .. "b" .. 1.5) == "a42b1.5", "concat valid")
        assert(not pcall(function() return "x" .. nil end), "concat2 nil rhs")
        assert(not pcall(function() return nil .. "x" end), "concat2 nil lhs")
        assert(not pcall(function() return "a" .. UNDEF_GLOBAL .. "b" end), "concat3 undef")
        assert(not pcall(function() return "a" .. "b" .. false .. "c" end), "concat4 bool")
        assert(not pcall(function() return "a" .. {} end), "concat2 tbl")

        -- __concat metamethod continues to dispatch cleanly on both 2-way and 3-way concat.
        local box = setmetatable({ tag = "BOX" }, {
            __concat = function(l, r)
                local ls = type(l) == "table" and l.tag or tostring(l)
                local rs = type(r) == "table" and r.tag or tostring(r)
                return ls .. ":" .. rs
            end
        })
        assert(("pre" .. box .. "post") == "preBOX:post", "concat mm")

        -- Invalid table.concat separator / elements raise errors.
        assert(not pcall(table.concat, { "a", "b" }, true), "tconcat sep")
        assert(not pcall(table.concat, { "a", nil, "b" }, ",", 1, 3), "tconcat hole")
        return "ok"
        "#,
    )?;
    assert_eq!(out, b"ok");
    Ok(())
}

#[test]
fn test_audit_a1_a2_a6_a7_a8_a11_a12_soundness_and_lua54_parity(
) -> Result<(), Box<dyn std::error::Error>> {
    let out = eval_lua(
        r#"
        -- A1: Callback reallocating `arena.strings` inside `string.gsub` & `__index` while caller holds strings.
        local held = "prefix_" .. "value"
        local g = string.gsub("a1b2c3", "%d", function(d)
            local s = d
            for k = 1, 200 do s = s .. tostring(k & 7) end
            return string.sub(s, 1, 2) .. ":" .. tostring(#held)
        end)
        assert(held == "prefix_value" and string.find(g, "11:12", 1, true), "A1 gsub sync")

        -- A2: >45-level nested grammar directive AST terminates cleanly without stack overflow.
        local deep = "leaf"
        for _ = 1, 48 do deep = { "seq", deep } end
        local g_out = cit.grammar_expand({ root = { deep } }, "root", 8)
        assert(type(g_out) == "string", "A2 deep grammar")

        -- A6: Fixed-arity function with captured local upvalue called with extra args + early return.
        local function make_fn(a, b)
            local cap = tostring(a) .. ":" .. tostring(b)
            return function() return cap end
        end
        assert(make_fn(10)() == "10:nil" and make_fn(10, 20, 99)() == "10:20", "A6 arity+upval")

        -- A7: Escaped class instance mutated externally must NOT be wrongly devirtualized.
        local C = {}; C.__index = C; C.TAG = 7; function C:get() return self.x end
        local function hijack(o) o.TAG = 42; rawset(o, "get", function(s) return s.x + 100 end) end
        local inst = setmetatable({ x = 5 }, C); hijack(inst)
        assert(inst.TAG == 42 and inst:get() == 105, "A7 escaped class instance")

        -- A8: `cit.bit_patch` preserves string immutability across aliases.
        local orig = "ABCD" .. "EFGH"
        local patched = cit.bit_patch(orig, 0, 8, 0x7a)
        assert(orig == "ABCDEFGH" and patched ~= orig, "A8 immutable bit_patch")

        -- A11 & A12: `t[#t + 1] = f()` evaluates `#t + 1` before `f()`, and `{ cb = fn }` keeps identity.
        local t = {}; t[#t + 1] = (function() t[1] = "x"; return "y" end)()
        assert(t[1] == "y" and #t == 1, "A11 append eval order")
        local function same_cb(r) local x = 1; return r.cb == r.cb end
        local u = 3; assert(same_cb({ cb = function() return u end }), "A12 closure identity")
        return "ok"
        "#,
    )?;
    assert_eq!(out, b"ok");
    let m = compile_lua("return function(buf) local s = cit.meta_set; s('k', 9); return buf end")?;
    assert!(m.uses_cross_call_state());
    Ok(())
}
