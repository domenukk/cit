use super::*;

#[test]
fn test_standalone_lua54_eval_and_boajit_namespace_parity() -> Result<(), Box<dyn std::error::Error>>
{
    let out = eval_lua(
        r#"
        local acc = 0
        for i = 1, 10 do
            if (2 + 3 == 5) and not false then
                acc = acc + (i * 2)
            else
                acc = 999999
            end
        end
        return string.format("sum=%d,len=%d", acc, #"hello")
    "#,
    )?;
    assert_eq!(out, b"sum=110,len=5");

    let s_boajit = r#"
        return function(buf, max_size)
            local c = boajit.crc32(buf)
            local p = boajit.pack_u32_be(c)
            local r = boajit.rand_below(256)
            return boajit.patch(buf, 1, p) .. string.char(r)
        end
    "#;
    let s_luafl = s_boajit.replace("boajit.", "luafl.");
    let s_cit = s_boajit.replace("boajit.", "cit.");
    let b1 = eval_lua_with_input(s_boajit, b"ABCDEFGH", 64, 0xCAFE_BABE, 10_000)?;
    let b2 = eval_lua_with_input(&s_luafl, b"ABCDEFGH", 64, 0xCAFE_BABE, 10_000)?;
    let b3 = eval_lua_with_input(&s_cit, b"ABCDEFGH", 64, 0xCAFE_BABE, 10_000)?;
    assert_eq!(b1, b2);
    assert_eq!(b1, b3);

    let (val, tc) = eval_lua_value(
        r#"
        return function(buf)
            cit.tc_set("tag", 77)
            return { "alpha", "beta", [0] = 42, name = buf }
        end
    "#,
        b"payload",
    )?;
    assert_eq!(tc.kv.get(b"tag".as_slice()), Some(&JitPersistentVal::Int(77)));
    assert_eq!(
        val,
        LuaValue::Table {
            array: vec![LuaValue::Bytes(b"alpha".to_vec()), LuaValue::Bytes(b"beta".to_vec()),],
            map: vec![
                (LuaValue::Int(0), LuaValue::Int(42)),
                (LuaValue::Bytes(b"name".to_vec()), LuaValue::Bytes(b"payload".to_vec())),
            ],
        }
    );
    Ok(())
}

#[cfg(feature = "jit")]
#[test]
fn test_tier_a_vs_tier_b_differential_parity() -> Result<(), Box<dyn std::error::Error>> {
    let scripts = [
        r#"
            return function(buf, max_size)
                if #buf < 4 then return buf end
                local s1, s2 = 0, 0
                for i = 1, #buf do
                    local b = string.byte(buf, i)
                    s1 = (s1 + b) % 255
                    s2 = (s2 + s1) % 255
                end
                return luafl.patch(buf, 1, string.char(s1, s2))
            end
        "#,
        r#"
            return function(buf, max_size)
                if #buf < 8 then return buf end
                local w = boajit.u32_le(buf, 1)
                local crc = boajit.crc32(string.sub(buf, 1, 4))
                local adl = boajit.adler32(string.sub(buf, 1, 4))
                local mix = ((w ~ crc) + adl) & 0xFFFFFFFF
                return string.sub(buf, 1, 4) .. boajit.pack_u32_be(mix)
            end
        "#,
        r#"
            return function(buf, max_size)
                local a = -17 // 5
                local b = -17 % 5
                local c = (1 << 4) | (32 >> 2)
                local r = boajit.rand_between(10, 50)
                return string.format("%d:%d:%d:%d", a, b, c, r)
            end
        "#,
        r#"
            return function(buf, max_size)
                local s, e = string.find(buf, "%d+")
                if not s then return buf end
                local num_s = string.sub(buf, s, e)
                return string.sub(buf, 1, s - 1) .. "[" .. num_s .. "]" .. string.sub(buf, e + 1)
            end
        "#,
        r#"
            local function emit_pair(b, bp, v1, v2)
                b, bp = luafl.bit_patch(b, bp, 5, v1)
                return luafl.bit_patch(b, bp, 11, v2)
            end
            return function(buf, max_size)
                if #buf < 16 then
                    buf = buf .. string.rep("\x00", 16 - #buf)
                end
                local bp = 0
                buf, bp = emit_pair(buf, bp, 19, 1337)
                local r1, rbp = luafl.bit_read(buf, 0, 5)
                local r2, rbp2 = luafl.bit_read(buf, rbp, 11)
                luafl.tc_set("cur", 0)
                local u24 = (luafl.u24_le(buf, luafl.tc_inc("cur", 1)) or 0) ~ (luafl.u24_be(buf, luafl.tc_inc("cur", 1)) or 0)
                local u64 = (luafl.u64_le(buf, luafl.tc_inc("cur", 1)) or 0) + r1 + r2 + rbp2 + bp + luafl.tc_get("cur", 0)
                buf = luafl.patch(buf, luafl.tc_inc("cur", 1), string.char(0xAA, 0xBB, 0xCC))
                return buf .. luafl.pack_u24_le(u24) .. luafl.pack_u24_be(u24) .. luafl.pack_u64_le(u64 + luafl.tc_get("cur", 0))
            end
        "#,
    ];

    let inputs: &[&[u8]] =
        &[b"", b"xyz", b"hello12345world", b"\x00\x01\x02\x03\x04\x05\x06\x07\x08"];
    for (idx, script) in scripts.iter().enumerate() {
        for &inp in inputs {
            for seed in [1u64, 42, 0x1234_5678_9ABC_DEF0] {
                diff_lua_tiers(script, inp, 1024, seed, 50_000)
                    .map_err(|e| format!("script #{idx} failed diff on seed={seed}: {e}"))?;
            }
        }
    }
    Ok(())
}

#[test]
fn test_sandbox_rejects_forbidden_globals_at_compile_time() {
    for forbidden in [
        "return function(buf) os.execute('id') return buf end",
        "return function(buf) local x = io; return buf end",
        "return function(buf) return load('return 1')() end",
        "return function(buf) local d = debug; return buf end",
    ] {
        assert!(compile_lua(forbidden).is_err(), "expected sandbox rejection for: {forbidden}");
    }
}

#[test]
fn test_byte_table_abi_version_and_coercion_parity() -> Result<(), Box<dyn std::error::Error>> {
    let bt_jit = compile_lua_byte_table(
        r#"
        return function(tbl, max_size)
            assert(_VERSION == "Lua 5.4")
            assert(math.type("10" + 5) == "integer" and ("10" + 5) == 15)
            assert(math.type("2.5" + 1) == "float" and ("2.5" + 1) == 3.5)
            assert(math.type(-"42") == "integer" and (-"42") == -42)
            local ok_zero = pcall(select, 0, "a", "b")
            assert(not ok_zero)
            assert(select(10, "a", "b") == nil)
            if #tbl == 0 then return tbl end
            tbl[1] = (tbl[1] + 1) % 256
            table.insert(tbl, 0x21)
            return tbl
        end
    "#,
    )?;
    assert!(bt_jit.is_general_tier());
    assert!(bt_jit.is_byte_table_abi());
    let mut buf = b"ABC".to_vec();
    let mut seed = 1u64;
    let out = bt_jit.mutate_vec_in_place(&mut buf, 64, &mut seed, 50_000, &[])?;
    assert_eq!(out, JitMutationOutcome::Mutated);
    assert_eq!(buf, b"BBC!");
    Ok(())
}

#[test]
fn test_sharded_compile_cache_and_singleflight_isolation() -> Result<(), Box<dyn std::error::Error>>
{
    let script = r#"
        local counter = 0
        return function(buf, max_size)
            counter = counter + 1
            return buf .. tostring(counter)
        end
    "#;
    let hits_before = lua_cache_hits();
    let m1 = compile_lua(script)?;
    let m2 = compile_lua(script)?;
    assert!(lua_cache_hits() > hits_before, "second compile_lua must hit the sharded cache");
    assert_ne!(
        m1.instance_id(),
        m2.instance_id(),
        "cached instances must receive distinct monotonic instance_ids"
    );
    assert_eq!(
        m1.entry_ptr(),
        m2.entry_ptr(),
        "cached instances must share the same W^X JitPageArena RX slot"
    );

    let mut b1 = b"x:".to_vec();
    let mut s1 = 1u64;
    m1.mutate_vec_in_place(&mut b1, 64, &mut s1, 10_000, &[])?;
    m1.mutate_vec_in_place(&mut b1, 64, &mut s1, 10_000, &[])?;
    assert_eq!(b1, b"x:12");

    // m2 has an isolated default_state, so its persistent preamble counter starts at 1!
    let mut b2 = b"y:".to_vec();
    let mut s2 = 1u64;
    m2.mutate_vec_in_place(&mut b2, 64, &mut s2, 10_000, &[])?;
    assert_eq!(b2, b"y:1");
    Ok(())
}

#[cfg(feature = "jit")]
#[test]
fn test_comprehensive_standalone_lua54_and_mutator_modes() -> Result<(), Box<dyn std::error::Error>>
{
    // 1. Standalone Lua 5.4: closures, metatables, coroutines, <close>, utf8, and structured LuaValue return.
    let mut libs = BTreeMap::new();
    libs.insert(
        String::from("vec_math"),
        String::from(
            r#"
            local M = {}
            function M.dot(a, b)
                local s = 0
                for i = 1, #a do s = s + a[i] * b[i] end
                return s
            end
            return M
            "#,
        ),
    );
    let standalone_src = r#"
        local vm = require("vec_math")
        local closed_log = {}
        do
            local guard <close> = setmetatable({}, {
                __close = function() closed_log[#closed_log + 1] = "closed_ok" end
            })
            local factor <const> = 3
            closed_log[#closed_log + 1] = factor * 7
        end
        local co = coroutine.create(function(x)
            coroutine.yield(x + 10)
            return x + 20
        end)
        local ok1, y1 = coroutine.resume(co, 5)
        local ok2, y2 = coroutine.resume(co)
        local a = {1, 2, 3, 4}
        local b = {10, 20, 30, 40}
        return {
            dot = vm.dot(a, b),
            co_sum = (ok1 and y1 or 0) + (ok2 and y2 or 0),
            closed = closed_log[2],
            utf8_cnt = utf8.len("λx.x+1")
        }
    "#;
    let (val, _tc) = eval_lua_value_with_libs(standalone_src, b"", 4096, 42, 50_000, None, &libs)?;
    let LuaValue::Table { map, .. } = val else {
        return Err("expected LuaValue::Table from standalone chunk".into());
    };
    assert!(map.contains(&(LuaValue::Bytes(b"dot".to_vec()), LuaValue::Int(300))));
    assert!(map.contains(&(LuaValue::Bytes(b"co_sum".to_vec()), LuaValue::Int(40))));
    assert!(map
        .contains(&(LuaValue::Bytes(b"closed".to_vec()), LuaValue::Bytes(b"closed_ok".to_vec()))));
    assert!(map.contains(&(LuaValue::Bytes(b"utf8_cnt".to_vec()), LuaValue::Int(6))));

    // 2. Tier-A Zero-Copy In-Place Mutator vs Tier-B General Mutator with SIMD Adler-32 + CRC32 + Bitstream.
    let mutator_src = r#"
        return function(buf, max_size)
            if #buf < 64 then return buf end
            local crc = cit.crc32(buf, 1, 32)
            local adl = cit.adler32(buf, 1, 64)
            buf = cit.patch(buf, 1, cit.pack_u32_le(crc))
            buf = cit.patch(buf, 5, cit.pack_u32_be(adl))
            return buf
        end
    "#;
    let tier_a = compile_lua_tier_a_only(mutator_src)?;
    assert_eq!(selected_tier(&tier_a), JitTier::TierAUnboxed);
    let mut sample_a = (0..128u8).collect::<Vec<u8>>();
    let mut sample_b = sample_a.clone();
    let mut seed_a = 99u64;
    assert_eq!(
        tier_a.mutate_slice_in_place(&mut sample_a, 256, &mut seed_a, 50_000)?,
        JitMutationOutcome::Mutated
    );
    diff_lua_tiers(mutator_src, &sample_b, 256, 99, 50_000)?;
    let tier_b = compile_lua_tier_b_only(mutator_src)?;
    let mut seed_b = 99u64;
    assert_eq!(
        tier_b.mutate_vec_in_place(&mut sample_b, 256, &mut seed_b, 50_000, &[])?,
        JitMutationOutcome::Mutated
    );
    assert_eq!(sample_a, sample_b);
    Ok(())
}

#[cfg(feature = "jit")]
#[test]
fn test_fast_pattern_filters_find_span_splice_hoisted_loops_and_void_inlining(
) -> Result<(), Box<dyn std::error::Error>> {
    // 1. LiteralPrefix + tail_plus ("a=%d+") + Tier-A find-span dynamic splice parity with Tier-B.
    let kv_splice_src = r#"
        return function(buf, max_size)
            if #buf < 16 then return buf end
            local s, e = string.find(buf, "a=%d+")
            if s and e then
                local next_n = 10 + cit.rand_below(89)
                buf = string.sub(buf, 1, s - 1) .. "a=" .. tostring(next_n) .. string.sub(buf, e + 1)
            end
            return buf
        end
    "#;
    let kv_a = compile_lua_tier_a_only(kv_splice_src)?;
    assert_eq!(selected_tier(&kv_a), JitTier::TierAUnboxed);
    for sample in [b"GET /a=10,b=20\r\n".as_slice(), b"GET /a=9999,b=20\r\n".as_slice()] {
        diff_lua_tiers(kv_splice_src, sample, 128, 0xCAFE_1234, 50_000)?;
    }

    // 2. CapPairLit ("(%w+)=(%d+)"), void helper inlining, hoisted int table loops, inline #tbl, concat3/4.
    let tier_b_opt_src = r#"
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
        add_inst({ op = "Call", out = "v1", fn_name = "f" })

        local tbl = {}
        for i = 1, 32 do
            tbl[i] = (i * 5 + 1) & 0xFF
        end
        local sum = 0
        for i = 1, #tbl do
            sum = (sum + tbl[i]) & 0xFFFF
        end

        local sample = "k1=10,skip=ab,k2=25"
        local kv_sum = 0
        for k, v in string.gmatch(sample, "(%w+)=(%d+)") do
            kv_sum = kv_sum + #k + tonumber(v)
        end
        return env["v0"] .. ":" .. env["v1"] .. ":" .. tostring(env.count) .. ":" .. tostring(sum + kv_sum)
    "#;
    let out_bytes = eval_lua(tier_b_opt_src)?;
    assert_eq!(out_bytes, b"int:any:2:2711");

    // 3. Ensure table.sort does not panic if the comparator shrinks the table via table.remove.
    let shrinking_sort_src = r#"
        local t = { 40, 10, 30, 20 }
        table.sort(t, function(a, b)
            if #t > 2 then
                table.remove(t)
            end
            return a < b
        end)
        return tostring(#t)
    "#;
    let shrunk_out = eval_lua(shrinking_sort_src)?;
    assert_eq!(shrunk_out, b"2");
    Ok(())
}

#[cfg(feature = "jit")]
#[test]
fn test_security_audit_regressions_tier_a() -> Result<(), String> {
    let min_len_leak_src = r#"
        return function(buf, max_size)
            if true then
            else
                if #buf < 1000000 then return buf end
            end
            buf = cit.patch(buf, 500001, cit.pack_u32_le(0xdeadbeef))
            return buf
        end
    "#;
    diff_lua_tiers(min_len_leak_src, b"ABCD", 64, 1, 50_000)?;

    let loop_accum_bounds_src = r#"
        return function(buf, max_size)
            if #buf < 8 then return buf end
            local x = 0
            for i = 1, 64 do
                x = x + 1
            end
            buf = cit.patch(buf, x + 1, cit.pack_u32_le(0x41414141))
            return buf
        end
    "#;
    diff_lua_tiers(loop_accum_bounds_src, b"12345678", 32, 1, 50_000)?;

    let bitor_mod_src = r#"
        return function(buf, max_size)
            if #buf < 1 then return buf end
            local a = 256
            local b = 1
            buf[1] = (a | b) % 256
            return buf
        end
    "#;
    diff_lua_tiers(bitor_mod_src, b"X", 16, 1, 50_000)?;

    let i64_max_loop_src = r#"
        return function(buf, max_size)
            for i = 9223372036854775800, 9223372036854775807, 1 do
                buf[1] = (buf[1] + 1) % 256
            end
            return buf
        end
    "#;
    diff_lua_tiers(i64_max_loop_src, b"ABCD", 64, 1, 200)?;
    let compiled_max = compile_lua_tier_a_only(i64_max_loop_src).map_err(|e| e.to_string())?;
    let mut sample = b"ABCD".to_vec();
    let mut seed = 1u64;
    compiled_max
        .mutate_vec_in_place(&mut sample, 64, &mut seed, 200, &[])
        .map_err(|e| e.to_string())?;
    assert_eq!(sample, b"IBCD");

    let while_spin_src = r#"
        return function(buf, max_size)
            while max_size > 0 do
                buf[1] = 1
            end
            return buf
        end
    "#;
    let compiled_spin = compile_lua_tier_a_only(while_spin_src).map_err(|e| e.to_string())?;
    assert!(matches!(
        compiled_spin.mutate_vec_in_place(&mut sample, 64, &mut seed, 200, &[]),
        Err(JitMutatorError::Timeout { .. })
    ));
    Ok(())
}

#[test]
fn test_security_audit_regressions_tier_b() -> Result<(), String> {
    let mut sample = b"ABCD".to_vec();
    let mut seed = 1u64;
    let goto_spin_src = r#"
        return function(buf, max_size)
            ::spin::
            goto spin
        end
    "#;
    let compiled_goto = compile_lua(goto_spin_src).map_err(|e| e.to_string())?;
    assert!(matches!(
        compiled_goto.mutate_vec_in_place(&mut sample, 64, &mut seed, 200, &[]),
        Err(JitMutatorError::Timeout { .. })
    ));

    let metamethod_realloc_src = r#"
        local t = { 1, 2, 3, 4 }
        local evil = setmetatable({}, {
            __unm = function()
                for k = 1, 256 do
                    t[k] = k
                end
                return 0
            end
        })
        for i = 1, #t do
            local dummy = -evil
            t[i] = i + dummy
        end
        return tostring(t[1]) .. ":" .. tostring(t[4]) .. ":" .. tostring(t[256])
    "#;
    assert_eq!(eval_lua(metamethod_realloc_src).map_err(|e| e.to_string())?, b"1:4:256");

    let tag_forge_src = r#"
        local a = 0x7FFE
        local v = (((a * 1024) * 1024) * 1024) * 4
        return type(v)
    "#;
    assert_eq!(eval_lua(tag_forge_src).map_err(|e| e.to_string())?, b"number");

    let opt_soundness_src = r#"
        local t = {}
        for i = 1, 4 do
            t[i] = t[i] or 65
        end
        local n = 4
        local cnt = 0
        for i = 1, n do
            n = 0
            cnt = cnt + 1
        end
        local z = "PASS"
        for i = 10, 1 do
            z = "FAIL"
        end
        local C = {}
        C.get = function() return "WRONG" end
        local function call_get(obj) return obj.get() end
        local other = { get = function() return "OK" end }
        local side = "NO"
        local function touch() side = "YES"; return 1 end
        local function ignore_arg(u) return "IGN" end
        local _ = ignore_arg(touch())
        return string.char(t[1], t[2], t[3], t[4]) .. ":" .. tostring(cnt) .. ":" .. z .. ":" .. call_get(other) .. ":" .. side
    "#;
    assert_eq!(eval_lua(opt_soundness_src).map_err(|e| e.to_string())?, b"AAAA:4:PASS:OK:YES");
    Ok(())
}
