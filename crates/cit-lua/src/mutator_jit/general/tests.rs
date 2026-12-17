//! Unit tests for the Tier-B general Lua 5.4 runtime, metatables, `<close>`, patterns, and coroutines.

use crate::jit::mutator_jit::{compile_lua_mutator, JitMutationOutcome};

#[test]
fn test_general_tier_fuzzilli_il_tables_recursion_floats_and_pcall(
) -> Result<(), Box<dyn std::error::Error>> {
    let script = r#"
        return function(buf, max_size)
            local env = { count = 0 }
            local prog = {}
            local function add_inst(inst)
                prog[#prog + 1] = inst
                if inst.out then
                    env[inst.out] = inst.ty or "any"
                    env.count = env.count + 1
                end
            end
            add_inst({ op = "LoadInt", out = "v0", val = 42, ty = "int" })
            add_inst({ op = "LoadFloat", out = "v1", val = 7 / 2, ty = "float" })
            add_inst({ op = "Call", out = "v2", fn_name = "Math.hypot", args = { "v0", "v1" } })

            local function gen_tree(depth)
                if depth <= 0 then
                    return "v0"
                end
                local rules = {
                    function(d) return "(" .. gen_tree(d - 1) .. "+" .. gen_tree(d - 1) .. ")" end,
                    function(d) return "[" .. gen_tree(d - 1) .. "]" end,
                }
                local r = rules[(depth % #rules) + 1]
                return r(depth)
            end

            local ok, recovered = pcall(function()
                error("expected_inner_error")
            end)
            assert(not ok)

            local nums = { 3, 9, 1, 5 }
            table.sort(nums, function(a, b) return a > b end)

            local lines = {}
            for i, inst in ipairs(prog) do
                if inst.op == "LoadInt" then
                    lines[#lines + 1] = string.format("let %s = %d;", inst.out, inst.val)
                elseif inst.op == "LoadFloat" then
                    lines[#lines + 1] = string.format("let %s = %.1f;", inst.out, inst.val)
                elseif inst.op == "Call" then
                    lines[#lines + 1] = "let " .. inst.out .. " = " .. inst.fn_name .. "(" .. table.concat(inst.args, ",") .. ");"
                end
            end
            lines[#lines + 1] = "let tree = " .. gen_tree(2) .. ";"
            lines[#lines + 1] = string.format("let top = %d, cnt = %d;", nums[1], env.count)
            return table.concat(lines, "\n")
        end
    "#;
    let jit = compile_lua_mutator(script)?;
    let mut buf = b"seed".to_vec();
    let mut seed = 0x1234_5678u64;
    let outcome = jit.mutate_vec_in_place(&mut buf, 4096, &mut seed, 50_000, &[])?;
    assert_eq!(outcome, JitMutationOutcome::Mutated);
    let out_str = String::from_utf8(buf)?;
    assert!(out_str.contains("let v0 = 42;"), "got: {out_str}");
    assert!(out_str.contains("let v1 = 3.5;"), "got: {out_str}");
    assert!(out_str.contains("let v2 = Math.hypot(v0,v1);"), "got: {out_str}");
    assert!(out_str.contains("let tree = ([v0]+[v0]);"), "got: {out_str}");
    assert!(out_str.contains("let top = 9, cnt = 3;"), "got: {out_str}");
    Ok(())
}

#[test]
fn test_lua54_metatables_and_metamethods() -> Result<(), Box<dyn std::error::Error>> {
    let script = r#"
        return function(buf, max_size)
            local Vec = {}
            Vec.__index = Vec
            Vec.__name = "Vec2"
            function Vec.new(x, y)
                return setmetatable({ x = x, y = y }, Vec)
            end
            function Vec.__add(a, b) return Vec.new(a.x + b.x, a.y + b.y) end
            function Vec.__sub(a, b) return Vec.new(a.x - b.x, a.y - b.y) end
            function Vec.__mul(a, b) return Vec.new(a.x * b, a.y * b) end
            function Vec.__unm(a) return Vec.new(-a.x, -a.y) end
            function Vec.__len(a) return a.x + a.y end
            function Vec.__eq(a, b) return a.x == b.x and a.y == b.y end
            function Vec.__lt(a, b) return (a.x + a.y) < (b.x + b.y) end
            function Vec.__le(a, b) return (a.x + a.y) <= (b.x + b.y) end
            function Vec.__concat(a, b) return tostring(a) .. "+" .. tostring(b) end
            function Vec.__tostring(a) return string.format("(%d,%d)", a.x, a.y) end
            function Vec.__call(a, scale) return a.x * scale + a.y end
            function Vec:dot(other) return self.x * other.x + self.y * other.y end

            local v1 = Vec.new(3, 4)
            local v2 = Vec.new(10, 20)
            local v3 = (v1 + v2) - Vec.new(1, 2)
            local v4 = -v1
            assert(v3 == Vec.new(12, 22))
            assert(v1 < v2 and v1 <= v2 and v2 > v1 and v2 >= v1)
            assert(#v1 == 7)
            assert(v1(10) == 34)
            assert(v1:dot(v2) == 110)

            local log = {}
            local proxy = setmetatable({}, {
                __metatable = "locked_meta",
                __index = function(t, k) return (rawget(t, k) or 0) + 100 end,
                __newindex = function(t, k, v)
                    log[#log + 1] = k .. "=" .. tostring(v)
                    rawset(t, k, v * 2)
                end,
                __pairs = function(t)
                    local keys = { "a", "b" }
                    local idx = 0
                    return function()
                        idx = idx + 1
                        local k = keys[idx]
                        if not k then return nil end
                        return k, rawget(t, k)
                    end
                end,
            })
            assert(getmetatable(proxy) == "locked_meta")
            local ok_set = pcall(function() setmetatable(proxy, {}) end)
            assert(not ok_set)
            proxy.a = 5
            proxy.b = 7
            assert(proxy.a == 10 and proxy.z == 100)
            local pair_parts = {}
            for k, v in pairs(proxy) do
                pair_parts[#pair_parts + 1] = k .. ":" .. tostring(v)
            end
            return table.concat({
                tostring(v3),
                tostring(v4),
                v1 .. v2,
                table.concat(log, ","),
                table.concat(pair_parts, ","),
            }, "|")
        end
    "#;
    let jit = compile_lua_mutator(script)?;
    let mut buf = b"seed".to_vec();
    let mut seed = 1u64;
    let outcome = jit.mutate_vec_in_place(&mut buf, 4096, &mut seed, 50_000, &[])?;
    assert_eq!(outcome, JitMutationOutcome::Mutated);
    assert_eq!(String::from_utf8(buf)?, "(12,22)|(-3,-4)|(3,4)+(10,20)|a=5,b=7|a:10,b:14");
    Ok(())
}

#[test]
fn test_lua54_const_and_close_attributes() -> Result<(), Box<dyn std::error::Error>> {
    let bad_const = r#"
        return function(buf, max_size)
            local x <const> = 10
            x = 20
            return buf
        end
    "#;
    assert!(compile_lua_mutator(bad_const).is_err());

    let close_script = r#"
        return function(buf, max_size)
            local events = {}
            local function make_closer(tag)
                return setmetatable({}, {
                    __close = function(self, err)
                        events[#events + 1] = "close:" .. tag
                    end
                })
            end
            local function helper()
                local a <close> = make_closer("A")
                local b <const> = "ok"
                do
                    local c <close> = make_closer("C")
                    events[#events + 1] = "in:" .. b
                end
                for i = 1, 3 do
                    local d <close> = make_closer("D" .. tostring(i))
                    if i == 2 then
                        break
                    end
                end
                return "ret"
            end
            local r = helper()
            events[#events + 1] = r
            return table.concat(events, ",")
        end
    "#;
    let jit = compile_lua_mutator(close_script)?;
    let mut buf = b"seed".to_vec();
    let mut seed = 1u64;
    jit.mutate_vec_in_place(&mut buf, 4096, &mut seed, 50_000, &[])?;
    assert_eq!(String::from_utf8(buf)?, "in:ok,close:C,close:D1,close:D2,close:A,ret");
    Ok(())
}

#[test]
fn test_lua54_patterns_match_gmatch_gsub_and_pack() -> Result<(), Box<dyn std::error::Error>> {
    let script = r#"
        return function(buf, max_size)
            local p1, word, p2 = string.match("  hello  ", "()(%f[%a]%a+%f[%A])()")
            assert(p1 == 3 and word == "hello" and p2 == 8)

            local dup = string.match("foo=bar x=x y=z", "(%a+)=%1")
            assert(dup == "x")

            local kv = {}
            for k, v in string.gmatch("a=10, b=20, c=30", "(%a+)=(%d+)") do
                kv[#kv + 1] = k .. ":" .. v
            end
            local it = ("7 8 9"):gmatch("%d+")
            local d1, d2 = it(), it()
            assert(d1 == "7" and d2 == "8")

            local s_fn, n_fn = string.gsub("a1 b2 c3", "(%a)(%d)", function(k, v)
                return k .. "=" .. tostring(tonumber(v) * 10)
            end, 2)
            assert(n_fn == 2 and s_fn == "a=10 b=20 c3")

            local map = setmetatable({ a = "ALPHA" }, {
                __index = function(_, k) return string.upper(k) end
            })
            local s_tbl, n_tbl = ("$a-$b-$c"):gsub("%$(%a+)", map)
            assert(n_tbl == 3 and s_tbl == "ALPHA-B-C")

            local packed = string.pack(">I2s2zc3x", 0x1234, "hi", "zero", "xyz")
            local u1, u2, u3, u4, next_pos = string.unpack(">I2s2zc3x", packed)
            assert(u1 == 0x1234 and u2 == "hi" and u3 == "zero" and u4 == "xyz")
            assert(next_pos == #packed + 1)
            assert(string.packsize(">I2c3x") == 6)

            return table.concat({
                word,
                dup,
                table.concat(kv, ";"),
                s_fn,
                s_tbl,
                string.format("%x:%s:%s:%s", u1, u2, u3, u4),
            }, "|")
        end
    "#;
    let jit = compile_lua_mutator(script)?;
    let mut buf = b"seed".to_vec();
    let mut seed = 1u64;
    jit.mutate_vec_in_place(&mut buf, 4096, &mut seed, 50_000, &[])?;
    assert_eq!(
        String::from_utf8(buf)?,
        "hello|x|a:10;b:20;c:30|a=10 b=20 c3|ALPHA-B-C|1234:hi:zero:xyz"
    );
    Ok(())
}

#[cfg(feature = "jit")]
#[test]
fn test_lua54_multiret_vararg_coroutines_utf8_and_globals() -> Result<(), Box<dyn std::error::Error>>
{
    let script = r##"
        _G.global_bonus = 5
        local function triple(x)
            return x, x * 10, x * 100
        end
        local function var_collect(head, ...)
            local t = { head, ... }
            local single = { (...) }
            local packed = table.pack(...)
            return table.concat(t, ",") .. "#" .. tostring(#single) .. "#" .. tostring(packed.n)
        end
        local co = coroutine.create(function(a, b)
            local r = coroutine.yield(a + b, a * b)
            return r + _G.global_bonus
        end)
        assert(coroutine.status(co) == "suspended")
        local ok1, y1, y2 = coroutine.resume(co, 3, 4)
        assert(ok1 and y1 == 7 and y2 == 12)
        local ok2, final_v = coroutine.resume(co, 100)
        assert(ok2 and final_v == 105 and coroutine.status(co) == "dead")
        assert(coroutine.close(co) == true)

        local gen = coroutine.wrap(function()
            coroutine.yield("w1")
            return "w2"
        end)
        local w_out = gen() .. "+" .. gen()

        local u_str = utf8.char(0x41, 0x20AC, 0x42)
        assert(utf8.len(u_str) == 3)
        local cp1, cp2, cp3 = utf8.codepoint(u_str, 1, #u_str)
        assert(cp1 == 0x41 and cp2 == 0x20AC and cp3 == 0x42)
        local cps = {}
        for pos, cp in utf8.codes(u_str) do
            cps[#cps + 1] = string.format("%d:%X", pos, cp)
        end

        local arr = { 1, 2, 3, 4, 5 }
        table.move(arr, 1, 3, 2)
        local ok_xp, xp_msg = xpcall(function(v)
            error("err_" .. tostring(v))
        end, function(e)
            return "caught:" .. tostring(e)
        end, tonumber("1f", 16))
        assert(not ok_xp)

        local t_multi = { 9, triple(2) }
        local t_trunc = { (triple(2)) }
        return table.concat({
            var_collect(1, triple(2)),
            tostring(#t_multi) .. ":" .. tostring(#t_trunc),
            w_out,
            table.concat(cps, ","),
            table.concat(arr, ""),
            xp_msg,
        }, "|")
    "##;
    let jit = compile_lua_mutator(script)?;
    let mut buf = b"seed".to_vec();
    let mut seed = 1u64;
    jit.mutate_vec_in_place(&mut buf, 4096, &mut seed, 50_000, &[])?;
    assert_eq!(
        String::from_utf8(buf)?,
        "1,2,20,200#1#3|4:1|w1+w2|1:41,2:20AC,5:42|11235|caught:err_31"
    );
    Ok(())
}

#[test]
fn test_inline_loop_str_builder_capacity_self_concat_and_reassignment(
) -> Result<(), Box<dyn std::error::Error>> {
    let script = r#"
        local CHUNK16 = "0123456789abcdef"
        local CHUNK23 = "abcdefghijklmnopqrstuvw"
        local CHUNK5 = "vwxyz"
        local CHUNK2 = "!!"
        return function(buf, max_size)
            -- 1. Pre-loop alias + capacity crossings (256 -> 512 -> 1024 -> 4096+) + mid-looplen checks
            local pre = buf
            local s = pre
            for i = 1, 200 do
                s = s .. CHUNK16
                s = s .. "ABC"
                s = s .. CHUNK5
                s = s .. CHUNK2
                s = s .. CHUNK23
                s = s .. ""
            end
            assert(pre == "seed:")
            assert(#s == 5 + 200 * (16 + 3 + 5 + 2 + 23))

            -- 2. Sequential loop with between-loop alias `saved` must not mutate `saved`
            local saved = s
            for i = 1, 8 do
                s = s .. "Z"
            end
            assert(#saved == 9805 and #s == 9813)

            -- 3. Self-concat `d = d .. d` across inline (<=32) and slow (>32..262144) boundaries
            local d = "xy"
            local orig_d = d
            for i = 1, 20 do
                d = d .. d
            end
            assert(orig_d == "xy" and #d == 262144 and string.sub(d, 1, 6) == "xyxyxy")

            -- 4. Mid-loop reassignments (ConstStr + integer 0 + __concat metatable)
            local m = 0
            for i = 1, 12 do
                if i == 5 then
                    m = "reset:"
                elseif i == 9 then
                    m = 0
                end
                m = m .. "k"
            end
            assert(m == "0kkkk")

            local mt
            mt = {
                __concat = function(a, b)
                    return setmetatable({ v = a.v .. "[" .. tostring(b) .. "]" }, mt)
                end
            }
            local obj = setmetatable({ v = "M" }, mt)
            for i = 1, 4 do
                obj = obj .. i
            end
            assert(obj.v == "M[1][2][3][4]")

            return table.concat({ pre, tostring(#saved), tostring(#s), tostring(#d), m, obj.v }, "|")
        end
    "#;
    let jit = crate::lua::compile_lua_tier_b_only(script)?;
    for _ in 0..3 {
        let mut buf = b"seed:".to_vec();
        let mut seed = 7u64;
        jit.mutate_vec_in_place(&mut buf, 65_536, &mut seed, 200_000, &[])?;
        assert_eq!(String::from_utf8(buf)?, "seed:|9805|9813|262144|0kkkk|M[1][2][3][4]");
    }
    Ok(())
}

#[cfg(feature = "jit")]
#[test]
fn test_tier_b_endian_reads_fused_patch_packed_and_unaliased_buf_inplace(
) -> Result<(), Box<dyn std::error::Error>> {
    let mutator_src = r#"
        return function(buf, max_size)
            if #buf < 12 then return buf end
            local tag = cit.u32_be(buf, 1)
            local lo = cit.u16_le(buf, 3)
            local body_crc = cit.crc32(string.sub(buf, 9, #buf))
            buf = cit.patch(buf, 5, cit.pack_u32_be(body_crc ~ tag))
            buf = cit.patch(buf, 9, cit.pack_u16_le(lo ~ 0x55aa))
            buf = cit.xor_u8(buf, 11, 0x3c)
            return buf
        end
    "#;
    let seed_in = b"ABCD____0123456789abcdef".to_vec();
    let diff = crate::lua::diff_lua_tiers(mutator_src, &seed_in, 4096, 0x42, 50_000)?;
    assert_eq!(diff.len(), seed_in.len());

    let edge_src = r#"
        return function(buf, max_size)
            local s = "\x01\x02\x03\x04\x05"
            assert(cit.u16_be(s, 1) == 0x0102)
            assert(cit.u16_le(s, 4) == 0x0504)
            assert(cit.u16_be(s, 5) == nil and cit.u16_be(s, 0) == nil and cit.u16_be(s, -1) == nil)
            assert(cit.u32_be(s, 2) == 0x02030405)
            assert(cit.u32_le(s, 2) == 0x05040302)
            assert(cit.u32_be(s, 3) == nil and cit.u32_be(s, "2") == 0x02030405)
            assert(cit.u16_be(12345, 1) == 0x3132)

            local p = cit.patch("abcd", 2, cit.pack_u32_be(0xdeadbeef))
            assert(#p == 5 and cit.u32_be(p, 2) == 0xdeadbeef)
            local p2 = cit.patch(12, -3, cit.pack_u16_le("258"))
            assert(#p2 == 2 and cit.u16_le(p2, 1) == 258)
            return p
        end
    "#;
    let edge_jit = crate::lua::compile_lua_tier_b_only(edge_src)?;
    let mut b = b"x".to_vec();
    let mut rng = 1u64;
    edge_jit.mutate_vec_in_place(&mut b, 256, &mut rng, 50_000, &[])?;
    assert_eq!(b, [b'a', 0xde, 0xad, 0xbe, 0xef]);
    Ok(())
}

#[test]
fn test_fast_lex_extract_idents_and_sharded_subfunc_cache() -> Result<(), Box<dyn std::error::Error>>
{
    let lex_src = r#"
        return function(buf, max_size)
            local ids = cit.extract_idents(buf, 3, 64, "--")
            local toks = cit.lex(buf, "--", 128)
            local field_cnt = 0
            for k, _ in pairs(toks[1]) do
                if k == "kind" or k == "text" or k == "pos" or k == "end_pos" or k == "depth" then
                    field_cnt = field_cnt + 1
                end
            end
            assert(field_cnt == 5)
            local summary = {}
            for i = 1, #toks do
                local t = toks[i]
                summary[#summary + 1] = t.kind .. ":" .. t.text .. "@" .. tostring(t.depth)
            end
            return table.concat(ids, ",") .. "|" .. table.concat(summary, ";")
        end
    "#;
    let jit = crate::lua::compile_lua_tier_b_only(lex_src)?;
    let input = b"          SELECT   very_long_identifier_name_01, (x_1 != 'esc\\'q' && y >= 42) /* skip * blk */ -- tail\n + x_1;";
    for _ in 0..3 {
        let mut buf = input.to_vec();
        let mut seed = 9u64;
        jit.mutate_vec_in_place(&mut buf, 4096, &mut seed, 100_000, &[])?;
        let out = String::from_utf8(buf)?;
        assert!(out.starts_with("SELECT,very_long_identifier_name_01,x_1|"), "got: {out}");
        assert!(out.contains("op:!=@1") && out.contains("op:&&@1") && out.contains("int:42@1"));
    }

    #[cfg(all(feature = "jit", not(target_family = "wasm")))]
    {
        let mut helpers = String::new();
        for k in 0..5 {
            helpers.push_str(&format!(
                "local function sub_h_{k}(x, n) if n <= 0 then return x + {k} end return sub_h_{k}(x + 1, n - 1) end\n"
            ));
        }
        let multi_a = format!(
            "{helpers}return function(buf) return tostring(sub_h_0(1,2)+sub_h_1(1,2)+sub_h_2(1,2)+sub_h_3(1,2)+sub_h_4(1,2)) end"
        );
        let multi_b = format!(
            "{helpers}return function(buf) return tostring(sub_h_4(2,2)+sub_h_3(2,2)+sub_h_2(2,2)+sub_h_1(2,2)+sub_h_0(2,2)) end"
        );
        let ma = crate::lua::compile_lua_uncached(&multi_a)?;
        let hits0 = crate::jit::mutator_jit::cache::sub_func_cache_hits();
        let mb = crate::lua::compile_lua_uncached(&multi_b)?;
        let hits1 = crate::jit::mutator_jit::cache::sub_func_cache_hits();
        assert!(hits1 >= hits0 + 5, "expected >= 5 batch sub-func cache hits ({hits0} -> {hits1})");
        assert_eq!(ma.sub_func_ptrs(), mb.sub_func_ptrs());
        assert!(crate::jit::mutator_jit::lua_cache_resident_bytes() > 0);
    }
    Ok(())
}

#[test]
fn test_nan_boxing_codec_invariants_floats_nans_and_int48_edges() {
    use super::{
        decode_dyn, decode_f64, decode_inline_int, decode_tag, encode_f64, encode_inline_int,
        fits_inline_int, is_float, is_truthy, is_unboxed_int, make_tagged, DecodedDynVal,
        CANON_NAN_BITS, DYN_FALSE, DYN_NIL, DYN_TRUE, INT48_MAX, INT48_MIN, INVALID_CACHE_TAG,
        KIND_BOXED_INT, KIND_CLOSURE, KIND_STR, KIND_TABLE, KIND_THREAD, KIND_USERDATA,
        NAN_TAG_START, TOMBSTONE_KEY,
    };

    // Exact floats, -0.0, +/-Inf, and standard +/-qNaN survive bit-for-bit.
    for f in [
        0.0f64,
        -0.0,
        0.1,
        -0.1,
        1.0,
        -1.0,
        f64::INFINITY,
        f64::NEG_INFINITY,
        f64::MIN_POSITIVE,
        f64::MAX,
    ] {
        let enc = encode_f64(f);
        assert!(is_float(enc), "expected float bit pattern for {f:?}: {enc:#x}");
        assert!(!is_unboxed_int(enc));
        assert!(decode_tag(enc).is_none());
        assert!(is_truthy(enc));
        assert_eq!(decode_f64(enc).map(f64::to_bits), Some(f.to_bits()));
        assert_eq!(decode_dyn(enc), DecodedDynVal::Float(f));
        // Unary float negation (flip bit 63) must never collide with tag space.
        let neg = enc ^ (1u64 << 63);
        assert!(neg < NAN_TAG_START, "negated {f:?} collided with tags: {neg:#x}");
    }

    // Runtime 0.0 / 0.0 (-qNaN on x86-64 or +qNaN on ARM64), +/-f64::NAN, and exotic payload NaNs.
    let zero_div_zero = std::hint::black_box(0.0f64) / std::hint::black_box(0.0f64);
    for std_nan in [zero_div_zero, f64::NAN, -f64::NAN] {
        let enc = encode_f64(std_nan);
        assert!(is_float(enc) && decode_f64(enc).is_some_and(f64::is_nan));
        assert!((enc ^ (1u64 << 63)) < NAN_TAG_START);
        assert!((enc | (1u64 << 51)) < NAN_TAG_START);
    }
    assert_eq!(encode_f64(f64::from_bits(0x7FF8_0000_0000_0000)), 0x7FF8_0000_0000_0000);
    assert_eq!(encode_f64(f64::from_bits(0xFFF8_0000_0000_0000)), 0xFFF8_0000_0000_0000);
    assert_eq!(encode_f64(f64::from_bits(0xFFF8_FFFF_FFFF_FFFF)), 0xFFF8_FFFF_FFFF_FFFF);

    for exotic_bits in [
        0xFFFF_FFFF_FFFF_FFFFu64,
        0xFFF9_0000_0000_0000u64,
        0xFFFA_0000_0000_0042u64,
        0x7FF9_0000_0000_0000u64,
        0x7FFF_FFFF_FFFF_FFFFu64,
        // Signaling NaNs (bit 51 = 0) whose IEEE-754 quietening (| 1<<51) hits tag space.
        0xFFF1_0000_0000_0000u64,
        0xFFF2_0000_0000_002Au64,
        0xFFF1_0004_0000_0000u64,
        0xFFF1_0005_0000_0000u64,
        0xFFF7_FFFF_FFFF_FFFFu64,
        0x7FF1_0000_0000_0000u64,
        0x7FF7_FFFF_FFFF_FFFFu64,
    ] {
        let enc = encode_f64(f64::from_bits(exotic_bits));
        assert_eq!(enc, CANON_NAN_BITS, "exotic NaN {exotic_bits:#x} must canonicalize");
        assert!(is_float(enc) && decode_f64(enc).is_some_and(f64::is_nan));
        assert!((enc ^ (1u64 << 63)) < NAN_TAG_START);
        assert!((enc | (1u64 << 51)) < NAN_TAG_START);
        assert_ne!(enc ^ (1u64 << 63), DYN_NIL);
    }

    // Inline 48-bit signed integer boundaries and out-of-range boxed integers.
    for i in [INT48_MIN, INT48_MIN + 1, -1, 0, 1, 42, INT48_MAX - 1, INT48_MAX] {
        assert!(fits_inline_int(i));
        let enc = encode_inline_int(i);
        assert!(is_unboxed_int(enc) && !is_float(enc) && decode_tag(enc).is_none());
        assert!(is_truthy(enc));
        assert_eq!(decode_inline_int(enc), Some(i));
        assert_eq!(decode_dyn(enc), DecodedDynVal::Int48(i));
    }
    assert_ne!(encode_inline_int(0), 0u64);
    assert_eq!(0u64, encode_f64(0.0));
    for big in [INT48_MIN - 1, INT48_MAX + 1, i64::MIN, i64::MAX, 0x7FFE_0000_0000_0000i64] {
        assert!(!fits_inline_int(big), "{big} must not fit int48");
    }

    // Structured tags, truthiness, tombstones, and cache sentinel are mutually disjoint.
    assert!(!is_truthy(DYN_NIL) && !is_truthy(DYN_FALSE) && is_truthy(DYN_TRUE));
    for kind in [KIND_BOXED_INT, KIND_STR, KIND_TABLE, KIND_CLOSURE, KIND_THREAD, KIND_USERDATA] {
        let v = make_tagged(kind, 123);
        assert!(!is_float(v) && !is_unboxed_int(v) && is_truthy(v));
        assert_eq!(decode_dyn(v), DecodedDynVal::Tag(kind, 123));
    }
    assert!(!is_float(TOMBSTONE_KEY) && !is_unboxed_int(TOMBSTONE_KEY));
    assert!(!is_float(INVALID_CACHE_TAG) && !is_unboxed_int(INVALID_CACHE_TAG));
}

#[test]
fn test_nan_boxing_zero_oom_100k_floats_and_ieee754_semantics(
) -> Result<(), Box<dyn std::error::Error>> {
    // 100,000 distinct non-f32 floats in both promoted float_ssa and dynamic table/mixed paths
    // must complete with zero heap float allocations and zero arena OOM.
    let script = r#"
        return function(buf, max_size)
            local ssa_sum = 0.0
            for i = 1, 100000 do
                ssa_sum = ssa_sum + 0.123456789012345
            end
            local box = { v = 0.0 }
            for i = 1, 100000 do
                box.v = box.v + 0.123456789012345
            end
            assert(ssa_sum == box.v)

            -- IEEE-754 special values: 0.1, -0.0, +/-Inf, 0.0/0.0, exotic unpacked NaNs.
            local nz = -0.0
            assert(nz == 0.0 and nz == 0 and (1.0 / nz) == -math.huge)
            assert(tostring(nz) == "-0.0")
            local pinf = 1.0 / 0.0
            local ninf = -1.0 / 0.0
            assert(pinf == math.huge and ninf == -math.huge and (-pinf) == ninf)
            local nan = 0.0 / 0.0
            assert(nan ~= nan and not (nan == nan) and not (nan < 0) and not (nan > 0))
            assert(math.type(nan) == "float" and type(nan) == "number")
            local nnan = -nan
            assert(nnan ~= nnan and type(nnan) == "number" and nnan ~= nil)

            -- Exotic payload NaNs unpacked from raw bytes must canonicalize and survive unary -.
            local ex1 = string.unpack("<d", "\xff\xff\xff\xff\xff\xff\xff\xff")
            local ex2 = string.unpack("<d", "\x00\x00\x00\x00\x00\x00\xf9\x7f")
            assert(type(ex1) == "number" and math.type(ex1) == "float" and ex1 ~= ex1)
            assert(type(-ex1) == "number" and (-ex1) ~= (-ex1) and (-ex1) ~= nil)
            assert(type(ex2) == "number" and math.type(ex2) == "float" and ex2 ~= ex2)
            assert(type(-ex2) == "number" and (-ex2) ~= (-ex2) and (-ex2) ~= nil)

            -- Inline hardware float ops: /, unary -, math.sqrt, math.abs, math.min, math.max.
            local d = { a = 9.0, b = -2.25 }
            assert(d.a / 4 == 2.25 and math.sqrt(d.a) == 3.0 and math.sqrt(16) == 4.0)
            assert(math.abs(d.b) == 2.25 and (-d.b) == 2.25)
            assert(math.min(d.a, d.b) == -2.25 and math.max(d.a, d.b) == 9.0)
            assert(0.1 + 0.2 ~= 0.3 and math.abs((0.1 + 0.2) - 0.3) < 1e-15)

            return string.format("%.9f", ssa_sum)
        end
    "#;
    let expected = {
        let mut s = 0.0f64;
        for _ in 0..100_000 {
            s += 0.123_456_789_012_345;
        }
        format!("{s:.9}")
    };
    let jit = crate::lua::compile_lua_tier_b_only(script)?;
    let mut buf = b"seed".to_vec();
    let mut seed = 1u64;
    let outcome = jit.mutate_vec_in_place(&mut buf, 4096, &mut seed, 2_000_000, &[])?;
    assert_eq!(outcome, JitMutationOutcome::Mutated);
    assert_eq!(String::from_utf8(buf)?, expected);
    Ok(())
}

#[test]
fn test_nan_boxing_int48_overflow_and_lua54_table_key_equivalence(
) -> Result<(), Box<dyn std::error::Error>> {
    let script = r#"
        return function(buf, max_size)
            local min48 = -(1 << 47)
            local max48 = (1 << 47) - 1
            assert(math.type(min48) == "integer" and math.type(max48) == "integer")
            assert((~min48) == max48 and (~max48) == min48)

            -- Overflowing int48 arithmetic/negation/shifts must stay exact 64-bit integers.
            local ov_add = max48 + 1
            local ov_sub = min48 - 1
            local ov_neg = -min48
            local ov_abs = math.abs(min48)
            local ov_shl = 1 << 47
            local ov_shr = (-1) >> 1
            assert(math.type(ov_add) == "integer" and ov_add == ov_neg and ov_add == ov_abs)
            assert(ov_add == ov_shl and ov_add - 1 == max48)
            assert(math.type(ov_sub) == "integer" and ov_sub + 1 == min48)
            assert(math.type(ov_shr) == "integer" and ov_shr == math.maxinteger)
            assert(math.mininteger + 1 == -math.maxinteger)

            -- Dynamic int48 overflow via table field (bypassing int_ssa promotion).
            local box = { hi = max48, lo = min48 }
            assert(box.hi + 1 == ov_add and math.type(box.hi + 1) == "integer")
            assert(box.lo - 1 == ov_sub and math.type(box.lo - 1) == "integer")
            assert(-box.lo == ov_neg and math.type(-box.lo) == "integer")
            assert(math.abs(box.lo) == ov_abs and math.type(math.abs(box.lo)) == "integer")
            assert((box.hi * 2) == (max48 * 2) and math.type(box.hi * 2) == "integer")

            -- Mixed float/int48 comparisons (exact because |int48| <= 2^47 < 2^53).
            assert(max48 == (max48 + 0.0) and min48 == (min48 + 0.0))
            assert(max48 < (max48 + 1.0) and min48 > (min48 - 1.0))

            -- Lua 5.4 table key equivalence: 1.0 == 1, -0.0 == 0, non-integral float keys, NaN error.
            local t = {}
            t[1] = "one"
            assert(t[1.0] == "one")
            t[1.0] = "ONE"
            assert(t[1] == "ONE")
            t[0] = "zero"
            assert(t[-0.0] == "zero")
            t[0.1] = "tenth"
            assert(t[0.1] == "tenth")
            local ok_nan, err_nan = pcall(function() t[0.0 / 0.0] = 1 end)
            assert(not ok_nan and string.find(tostring(err_nan), "NaN"))

            return tostring(ov_add) .. "|" .. t[1] .. "|" .. t[-0.0] .. "|" .. t[0.1]
        end
    "#;
    let jit = crate::lua::compile_lua_tier_b_only(script)?;
    let mut buf = b"seed".to_vec();
    let mut seed = 1u64;
    let outcome = jit.mutate_vec_in_place(&mut buf, 4096, &mut seed, 200_000, &[])?;
    assert_eq!(outcome, JitMutationOutcome::Mutated);
    assert_eq!(String::from_utf8(buf)?, format!("{}|ONE|zero|tenth", 1i64 << 47));
    Ok(())
}
