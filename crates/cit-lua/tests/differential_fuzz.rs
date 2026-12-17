use std::collections::BTreeMap;

use cit_lua::jit::mutator_jit::{JitMutationOutcome, JitMutatorError};
#[cfg(feature = "jit")]
use cit_lua::lua::diff_lua_tiers;
use cit_lua::lua::shrink::shrink_lua_tier_diff;
use cit_lua::lua::{
    compile_lua, compile_lua_with_libs_profiled, eval_lua, eval_lua_value, LuaValue,
};

#[cfg(feature = "jit")]
#[test]
fn test_standalone_tier_a_vs_tier_b_differential_corpus() -> Result<(), Box<dyn std::error::Error>>
{
    let scripts = [
        r#"
            return function(buf, max_size)
                if #buf < 16 then return buf end
                local s1, s2 = 0, 0
                for i = 1, 16 do
                    s1 = (s1 + string.byte(buf, i)) % 255
                    s2 = (s2 + s1) % 255
                end
                return cit.patch(buf, 1, cit.pack_u16_be((s2 << 8) | s1))
            end
        "#,
        r#"
            return function(buf, max_size)
                if #buf < 24 then return buf end
                local s, e = string.find(buf, "a=%d+")
                if s and e then
                    local v = 10 + cit.rand_below(80)
                    buf = string.sub(buf, 1, s - 1) .. "a=" .. tostring(v) .. string.sub(buf, e + 1)
                end
                return buf
            end
        "#,
        r#"
            return function(buf, max_size)
                if #buf < 32 then return buf end
                local v, next_b = cit.bit_read(buf, 8, 12)
                buf, next_b = cit.bit_patch(buf, 8, 12, (v ~ 0x5A5) & 0xFFF)
                local u = cit.u24_le(buf, 5)
                return cit.patch(buf, 5, cit.pack_u24_be(u + next_b))
            end
        "#,
    ];
    let seeds: &[&[u8]] = &[
        b"0123456789abcdefGET /a=42,b=99\r\n",
        b"PK\x03\x04____a=123456____0123456789abcdef",
        b"\x00\xff\x13\x37a=0;b=1;0123456789abcdef01234567",
    ];
    for src in scripts {
        for &sample in seeds {
            for trial_seed in [1u64, 0x1234_5678, 0xDEAD_BEEF_CAFE_BABE] {
                diff_lua_tiers(src, sample, 256, trial_seed, 50_000)?;
            }
        }
    }
    Ok(())
}

#[test]
fn test_inline_f32_and_full_f64_precision_and_subfunc_cache(
) -> Result<(), Box<dyn std::error::Error>> {
    let float_src = r#"
        local a = 7 / 2
        local b = -0.0
        local c = 1.7976931348623157e308
        local d = 0.125 + 0.375
        local t = { [a] = "three_half", [3.0] = "three_int" }
        return {
            sum = a + d,
            neg_zero = tostring(b),
            big_ok = c > 1e300,
            lookup_f = t[3.5],
            lookup_i = t[3],
            ty_a = type(a),
            ty_c = type(c)
        }
    "#;
    let (val, _) = eval_lua_value(float_src, b"")?;
    let LuaValue::Table { map, .. } = val else {
        return Err("expected LuaValue::Table".into());
    };
    assert!(map.contains(&(LuaValue::Bytes(b"sum".to_vec()), LuaValue::Float(4.0))));
    assert!(
        map.contains(&(LuaValue::Bytes(b"neg_zero".to_vec()), LuaValue::Bytes(b"-0.0".to_vec())))
    );
    assert!(map.contains(&(LuaValue::Bytes(b"big_ok".to_vec()), LuaValue::Bool(true))));
    assert!(map.contains(&(
        LuaValue::Bytes(b"lookup_f".to_vec()),
        LuaValue::Bytes(b"three_half".to_vec())
    )));
    assert!(map.contains(&(
        LuaValue::Bytes(b"lookup_i".to_vec()),
        LuaValue::Bytes(b"three_int".to_vec())
    )));
    assert!(map.contains(&(LuaValue::Bytes(b"ty_a".to_vec()), LuaValue::Bytes(b"number".to_vec()))));
    assert!(map.contains(&(LuaValue::Bytes(b"ty_c".to_vec()), LuaValue::Bytes(b"number".to_vec()))));

    let mut libs = BTreeMap::new();
    libs.insert(
        String::from("shared_codec"),
        String::from(
            r#"
            local M = {}
            function M.mix(x, y)
                local acc = 0
                for i = 1, 8 do
                    acc = (acc + x * i + y) & 0xFFFF
                end
                return acc
            end
            return M
            "#,
        ),
    );
    let s1 = r#"
        local sc = require("shared_codec")
        return function(buf, max_size)
            return tostring(sc.mix(3, 7))
        end
    "#;
    let s2 = r#"
        local sc = require("shared_codec")
        return function(buf, max_size)
            return tostring(sc.mix(5, 11))
        end
    "#;
    let (m1, _) = compile_lua_with_libs_profiled(s1, None, &libs, false)?;
    let (m2, _) = compile_lua_with_libs_profiled(s2, None, &libs, false)?;
    let mut b1 = Vec::new();
    let mut b2 = Vec::new();
    let mut seed = 1u64;
    assert_eq!(
        m1.mutate_vec_in_place(&mut b1, 128, &mut seed, 50_000, &[])?,
        JitMutationOutcome::Mutated
    );
    assert_eq!(
        m2.mutate_vec_in_place(&mut b2, 128, &mut seed, 50_000, &[])?,
        JitMutationOutcome::Mutated
    );
    assert_eq!(b1, b"164");
    assert_eq!(b2, b"268");
    Ok(())
}

#[test]
fn test_hoisted_and_slow_table_loops_enforce_fuel_timeout() -> Result<(), Box<dyn std::error::Error>>
{
    let huge_loop_src = r#"
        return function(buf, max_size)
            local tbl = {}
            for i = 1, 2000000000 do
                tbl[i] = i & 0xFF
            end
            return buf
        end
    "#;
    let m_huge = compile_lua(huge_loop_src)?;
    let mut buf = b"abcd".to_vec();
    let mut seed = 1u64;
    let res = m_huge.mutate_vec_in_place(&mut buf, 64, &mut seed, 500, &[]);
    assert!(
        matches!(res, Err(JitMutatorError::Timeout { max_fuel: 500 })),
        "slow-path table loop exceeding 1024 iterations must enforce fuel limit: got {res:?}"
    );

    let hoisted_loop_src = r#"
        return function(buf, max_size)
            local tbl = {}
            for i = 1, 256 do
                tbl[i] = i & 0xFF
            end
            local sum = 0
            for i = 1, #tbl do
                sum = (sum + tbl[i]) & 0xFFFF
            end
            return tostring(sum)
        end
    "#;
    let m_hoisted = compile_lua(hoisted_loop_src)?;
    let res_low_fuel = m_hoisted.mutate_vec_in_place(&mut buf, 64, &mut seed, 100, &[]);
    assert!(
        matches!(res_low_fuel, Err(JitMutatorError::Timeout { max_fuel: 100 })),
        "hoisted table loop must pre-charge exact dynamic end_v fuel: got {res_low_fuel:?}"
    );
    assert_eq!(eval_lua(hoisted_loop_src)?, b"32640");

    let shrunk = shrink_lua_tier_diff(
        "return function(buf, max_size)\n local dead = 123\n return buf\nend",
        b"seed",
        64,
        1,
        10_000,
    );
    assert!(shrunk.contains("return buf"));
    Ok(())
}

#[test]
fn test_luafl_whole_donor_and_donor_count_intrinsics() -> Result<(), Box<dyn std::error::Error>> {
    let splice_src = r#"
        return function(buf, max_size)
            local n = luafl.donor_count()
            if n == 0 then return buf end
            local full = luafl.donor()
            local capped = luafl.donor(6)
            return buf .. "|" .. tostring(n) .. "|" .. full .. "|" .. capped
        end
    "#;
    let compiled = compile_lua(splice_src)?;
    assert!(
        compiled.uses_donors(),
        "luafl.donor() and luafl.donor_count() must mark CompiledJitMutator::uses_donors"
    );
    let donors = vec![b"ALPHA_STMT(v0, v1);".to_vec(), b"BETA_BLOCK{x=42}".to_vec()];
    for trial in 0..8u64 {
        let mut out = b"BASE;".to_vec();
        let mut seed = 0xCAFE_1234u64.wrapping_add(trial);
        let outcome = compiled.mutate_vec_in_place(&mut out, 512, &mut seed, 50_000, &donors)?;
        assert_eq!(outcome, JitMutationOutcome::Mutated);
        let text = String::from_utf8(out)?;
        assert!(text.starts_with("BASE;|2|"), "unexpected prefix: {text}");
        let parts: Vec<&str> = text.split('|').collect();
        assert_eq!(parts.len(), 4);
        assert!(
            parts[2] == "ALPHA_STMT(v0, v1);" || parts[2] == "BETA_BLOCK{x=42}",
            "luafl.donor() must return a complete un-chopped donor from byte 1, got: {}",
            parts[2]
        );
        assert!(
            parts[3] == "ALPHA_" || parts[3] == "BETA_B",
            "luafl.donor(6) must return byte-1 prefix capped to 6 bytes, got: {}",
            parts[3]
        );
    }
    Ok(())
}

#[test]
fn test_lua54_nan_and_int_float_boundary_comparison_parity(
) -> Result<(), Box<dyn std::error::Error>> {
    let script = r#"
        return function(buf, max_size)
            local nan = 0.0 / 0.0
            local inf_zero = (1.0 / 0.0) * 0.0
            assert(tonumber("nan") == nil)
            assert((nan < 1) == false)
            assert((nan <= 1) == false)
            assert((nan > 1) == false)
            assert((nan >= 1) == false)
            assert((1 < nan) == false)
            assert((1 <= nan) == false)
            assert((1 > nan) == false)
            assert((1 >= nan) == false)
            assert((nan < nan) == false)
            assert((nan <= nan) == false)
            assert((nan == nan) == false)
            assert((nan ~= nan) == true)
            assert((inf_zero < 0) == false)
            assert(math.min(5, nan, 3) == 3)
            assert(math.max(5, nan, 8) == 8)
            local mn_nan = math.min(nan, 5)
            local mx_nan = math.max(nan, 5)
            assert(mn_nan ~= mn_nan)
            assert(mx_nan ~= mx_nan)
            assert(not pcall(math.min, 1, "bad"))
            assert(not pcall(function() return 1 < "bad" end))

            local max_i = math.maxinteger
            local min_i = math.mininteger
            local p53_1 = (1 << 53) + 1
            local p53_f = (1 << 53) + 0.0
            assert((max_i == max_i + 0.0) == false)
            assert((max_i < max_i + 0.0) == true)
            assert((max_i + 0.0 > max_i) == true)
            assert((min_i == min_i + 0.0) == true)
            assert((min_i <= min_i + 0.0) == true)
            assert((p53_1 == p53_f) == false)
            assert((p53_1 > p53_f) == true)
            assert((p53_f < p53_1) == true)
            assert((-4 < -3.5) == true)
            assert((-3 > -3.5) == true)
            return buf .. ":OK"
        end
    "#;
    assert_eq!(eval_lua(script)?, b":OK");
    Ok(())
}

#[test]
fn test_bounded_brace_quantifiers_in_lua_patterns_and_find_random(
) -> Result<(), Box<dyn std::error::Error>> {
    let script = r#"
        return function(buf, max_size)
            local js_let = "const h = 0; let my_var = a + b * 3; return my_var;"
            local s, e, kw, id, rhs = boajit.find_random(js_let, "(let)%s+([%a][%w_]*)%s*=%s*([^;\n,]{1,40});", 1, #js_let)
            assert(s == 14 and e == 36 and kw == "let" and id == "my_var" and rhs == "a + b * 3")

            local js_long = "let my_var = 1234567890123456789012345678901234567890_overflow;"
            assert(boajit.find_random(js_long, "(let)%s+([%a][%w_]*)%s*=%s*([^;\n,]{1,40});", 1, #js_long) == nil)

            local rx_s = "let r = /[]/v;"
            local rs, re, rcap = boajit.find_random(rx_s, "/(%[[^/\n\\]{0,44}%])/[dgimsuvy]*", 1, #rx_s)
            assert(rs == 9 and re == 13 and rcap == "[]")

            local j_s = "JSON.parse('[{a:1,b:2}]');"
            local _, _, jcap = boajit.find_random(j_s, "'(%[%{[^'\n]{4,160}%])'", 1, #j_s)
            assert(jcap == "[{a:1,b:2}]")

            assert(boajit.find_random("id=9876!", "%d{4}!", 1, 8) == 4)
            assert(boajit.find_random("id=987!", "%d{4}!", 1, 7) == nil)
            assert(boajit.find_random("aaabbb", "a{2,}b{3}", 1, 6) == 1)
            assert(boajit.find_random("prefix {1,2} suffix", "{1,2}", 1, 19) == 8)
            assert(boajit.find_random("k:{1,2}", ":{1,2}", 1, 7) == 2)

            assert(string.find(js_let, "(let)%s+([%a][%w_]*)%s*=%s*([^;\n,]{1,40});") == nil)
            return buf .. ":QUANT_OK"
        end
    "#;
    assert_eq!(eval_lua(script)?, b":QUANT_OK");

    // Verify Tier-A direct lowering of `boajit.find_random` + `boajit.splice` with `{1,40}`:
    let tier_a_src = r#"
        return function(buf, max_size)
            local s, e, id, rhs = boajit.find_random(buf, "let%s+([%a][%w_]*)%s*=%s*([^;\n,]{1,40});", 1, #buf)
            if s and e and id and rhs then
                return boajit.splice(buf, s, e - s + 1, id)
            end
            return buf
        end
    "#;
    let tier_a_jit = cit_lua::lua::compile_lua_mutator(tier_a_src)?;
    let mut tbuf = b"let val = 99;".to_vec();
    let mut seed = 0x1234_5678_9abc_def0_u64;
    assert_eq!(
        tier_a_jit.mutate_vec_in_place(&mut tbuf, 64, &mut seed, 20_000, &[])?,
        cit_lua::JitMutationOutcome::Mutated
    );
    assert_eq!(tbuf, b"val");
    Ok(())
}

#[test]
fn test_two_tier_general_arena_trims_tail_slots_below_compact_cap() {
    use cit_lua::jit::mutator_jit::general::GeneralHostArena;

    let consts = vec![b"hdr".to_vec()];
    let mut arena = GeneralHostArena::default();
    arena.reset_with_constants(1, &consts, 0, 0x1000, &[]);

    // Simulate a heavy image/chunk mutator allocating 128 dynamic 32 KiB buffers in one call:
    for _ in 0..128 {
        arena.strings.push(vec![b'X'; 32 * 1024]);
    }
    let prev_strs = arena.strings.len();
    assert_eq!(prev_strs, 129);

    // Resetting for the next call must keep <= 16 hot 64 KiB scratch slots while compacting tail slots <= 4 KiB:
    arena.reset_with_constants(1, &consts, 0, 0x1000, &[]);
    let total_retained_bytes: usize = arena.strings[consts.len()..].iter().map(Vec::capacity).sum();
    assert!(
        total_retained_bytes <= 2 * 1024 * 1024,
        "expected two-tier arena string retention <= 2 MiB, got {total_retained_bytes} bytes"
    );
}

#[cfg(feature = "jit")]
#[test]
fn test_gate_r_tier_a_soundness_and_parity_regressions() -> Result<(), Box<dyn std::error::Error>> {
    // TA-S2: mutate_slice_in_place must fail closed on resizing or Tier-B mutators.
    let resizing =
        cit_lua::lua::compile_lua("return function(buf, max_size) return buf .. 'Z' end")?;
    let mut slice_buf = *b"abcd";
    let mut seed = 1u64;
    assert!(matches!(
        resizing.mutate_slice_in_place(&mut slice_buf, 64, &mut seed, 10_000),
        Err(cit_lua::JitMutatorError::UnsupportedConstruct(_))
    ));

    // TA-S4 + TA-S5: max_size = usize::MAX clamped to positive i64, Ushr s==1 interval, i64::MAX ForRange.
    let max_sz_jit = cit_lua::lua::compile_lua_tier_a_only(
        r#"
        return function(buf, max_size)
            if #buf < 1 then return buf end
            if max_size > 100 then
                buf[1] = 0x59
            else
                buf[1] = 0x4E
            end
            return buf
        end
        "#,
    )?;
    let mut m_buf = b"?".to_vec();
    max_sz_jit.mutate_vec_in_place(&mut m_buf, usize::MAX, &mut seed, 10_000, &[])?;
    assert_eq!(m_buf, b"Y");

    let ushr_jit = cit_lua::lua::compile_lua_tier_a_only(
        r#"
        return function(buf, max_size)
            if #buf < 1 then return buf end
            local neg = -5
            buf[1] = ((neg >> 1) % 7) + 65
            return buf
        end
        "#,
    )?;
    let mut u_buf = b"?".to_vec();
    ushr_jit.mutate_vec_in_place(&mut u_buf, 64, &mut seed, 10_000, &[])?;
    let expected_ushr = ((((-5i64 as u64) >> 1) as i64).rem_euclid(7) + 65) as u8;
    assert_eq!(u_buf, vec![expected_ushr]);

    // TA-S6 + TA-P1: early-return #buf guard + buffer shrink must reset min_buf_len.
    let shrink_guard_src = r#"
        return function(buf, max_size)
            if #buf < 8 then return buf end
            buf = string.sub(buf, 1, 2)
            local b5 = string.byte(buf, 5) or 90
            return buf .. string.char(b5)
        end
    "#;
    let sg_a = cit_lua::lua::compile_lua_tier_a_only(shrink_guard_src)?;
    let mut sg_buf = b"12345678".to_vec();
    sg_a.mutate_vec_in_place(&mut sg_buf, 64, &mut seed, 10_000, &[])?;
    assert_eq!(sg_buf, b"12Z");
    Ok(())
}

#[cfg(feature = "jit")]
#[test]
fn test_gate_r_tier_a_pattern_shrink_require_and_sub_cmp() -> Result<(), Box<dyn std::error::Error>>
{
    let mut seed = 1u64;
    // TA-S8 + TA-S9 + TA-S10: splice max_size cap, overlapping LiteralPrefix+tail_plus, shrink <const>,
    // module string literal preservation, and DynBytes string.sub comparison length check.
    let splice_jit = cit_lua::lua::compile_lua_tier_a_only(
        "return function(buf, max_size) return luafl.splice(buf, 1, 0, 'ABCDEFGH') end",
    )?;
    let mut sp_buf = b"12".to_vec();
    splice_jit.mutate_vec_in_place(&mut sp_buf, 5, &mut seed, 10_000, &[])?;
    assert!(sp_buf.len() <= 5, "splice exceeded max_size: len={}", sp_buf.len());

    assert_eq!(
        eval_lua(
            r#"local s, e = string.find("aaa5", "aa%d+"); return tostring(s) .. ":" .. tostring(e)"#
        )?,
        b"2:4"
    );

    let (params, pre, body) = cit_lua::mutator_jit::lua_parser::parse_lua_mutator_chunk_parts(
        "return function(buf, max_size) local x <const> = 1; return buf end",
    )?;
    let formatted = cit_lua::lua::shrink::format_lua_program(&params, &pre, &body);
    assert!(!formatted.contains('\0'), "formatted output contained raw NUL: {formatted:?}");
    assert!(formatted.contains("x <const>"), "missing '<const>' attribute: {formatted}");

    let mut libs = BTreeMap::new();
    libs.insert(
        String::from("m"),
        String::from("local M = {}\nfunction M.go() return 'ok' end\nreturn M"),
    );
    let mod_out = cit_lua::lua::eval_lua_value_with_libs(
        r#"
        local m = require("m")
        return function(buf, max_size)
            -- m.go comment must stay untouched
            return "m.go:" .. m.go()
        end
        "#,
        b"",
        256,
        1,
        10_000,
        None,
        &libs,
    )?;
    assert_eq!(mod_out.0, cit_lua::lua::LuaValue::Bytes(b"m.go:ok".to_vec()));

    let dyn_sub_src = r#"
        return function(buf, max_size)
            local d = buf .. "CD"
            local c1 = (string.sub(d, 1) == "AB") and "T" or "F"
            local c2 = (string.sub(d, 1, 1) == "AB") and "T" or "F"
            local c3 = (string.sub(d, 3) == "CD") and "T" or "F"
            return c1 .. c2 .. c3
        end
    "#;
    let ds_a = cit_lua::lua::compile_lua_tier_a_only(dyn_sub_src)?;
    let mut ds_buf = b"AB".to_vec();
    ds_a.mutate_vec_in_place(&mut ds_buf, 64, &mut seed, 10_000, &[])?;
    assert_eq!(ds_buf, b"FFT");
    Ok(())
}

#[test]
fn test_gate_r_tier_b_soundness_and_parity_regressions() -> Result<(), Box<dyn std::error::Error>> {
    // TB-S1: conditionally initialized nil local must NOT skip tag checks; chained mul must not forge DYN_NIL.
    let cond_nil_out = eval_lua(
        r#"
        local x
        if false then x = 5 end
        local ok = pcall(function() return x + 1 end)
        local a = 0x7FFE
        local big = ((((a * 256) * 256) * 256) * 256) * 65536
        return tostring(ok) .. ":" .. type(big) .. ":" .. tostring(big > 0)
        "#,
    )?;
    assert_eq!(cond_nil_out, b"false:number:true");

    // TB-S1: eval_lua_value_with_arg with non-integer table elements must not bypass tag checks.
    let str_tbl = cit_lua::lua::LuaValue::Table {
        array: vec![cit_lua::lua::LuaValue::Bytes(b"not_int".to_vec())],
        map: Vec::new(),
    };
    let custom_res = cit_lua::lua::eval_lua_value_with_arg(
        r#"
        return function(buf, max_size)
            local s = 0
            for i = 1, #buf do
                s = s + (buf[i] + 1)
            end
            return s
        end
        "#,
        &str_tbl,
        256,
        1,
        10_000,
        None,
        &BTreeMap::new(),
    );
    assert!(custom_res.is_err(), "adding 1 to string table element must raise runtime error");

    // TB-S3 + TB-S4 + TB-S7 + TB-S9 + TB-S11 + TB-S12:
    let tb_misc = eval_lua(
        r#"
        local r_full = math.random(math.mininteger, math.maxinteger)
        assert(type(r_full) == "number")
        local ok_mix = pcall(function() table.sort({ 1, "a" }) end)
        local ok_nan = pcall(function() table.sort({ 0/0, 1, 2 }) end)
        local desc = { 3, 1, 4, 1, 5, 9, 2, 6 }
        table.sort(desc, function(a, b) return a > b end)
        local s1, e1, p1 = luafl.find_random(12345, "()2")

        local function two() return 10, 20 end
        local function va(a, ...) return ... end
        local _ = two()
        local got = { va(1) }

        local mt = { __tostring = function() return "CUSTOM" end }
        local obj = setmetatable({}, mt)
        local wrap = setmetatable({}, { __unm = function() return obj end })
        local cat = "v=" .. tostring(-wrap)

        local hit = 0
        local spy = setmetatable({}, { __index = function() hit = hit + 1; return 7 end })
        local rec = { a = spy.x }

        return table.concat({
            tostring(ok_mix),
            tostring(ok_nan),
            tostring(desc[1]) .. tostring(desc[8]),
            tostring(p1),
            tostring(#got),
            cat,
            tostring(hit),
        }, "|")
        "#,
    )?;
    assert_eq!(tb_misc, b"false|false|91|2|0|v=CUSTOM|1");
    Ok(())
}

#[test]
fn test_gate_r_tier_b_preamble_consts_and_maxsize_rebind() -> Result<(), Box<dyn std::error::Error>>
{
    // TB-S9: cached readonly preamble floats and 0x7FFE boxed ints must survive across calls!
    let pre_jit = cit_lua::lua::compile_lua_tier_b_only(
        r#"
        local F = 3.25
        local BIG = (0x7FFE << 48) | 7
        return function(buf, max_size)
            local noise_f = 99.5 + #buf
            local noise_i = ((0x7FFE << 48) | 12) + #buf
            assert(noise_f > 0 and noise_i > 0)
            return tostring(F) .. ":" .. tostring(BIG & 15)
        end
        "#,
    )?;
    let mut seed = 1u64;
    for _ in 0..3 {
        let mut b = b"x".to_vec();
        pre_jit.mutate_vec_in_place(&mut b, 64, &mut seed, 10_000, &[])?;
        assert_eq!(b, b"3.25:7");
    }

    // TB-S11: assigning to max_size parameter must not clobber Var(0).
    let ms_jit = cit_lua::lua::compile_lua_tier_b_only(
        r#"
        return function(buf, max_size)
            local first_local = "KEEP"
            max_size = 42
            return first_local .. ":" .. tostring(max_size)
        end
        "#,
    )?;
    let mut ms_buf = b"in".to_vec();
    ms_jit.mutate_vec_in_place(&mut ms_buf, 128, &mut seed, 10_000, &[])?;
    assert_eq!(ms_buf, b"KEEP:42");
    Ok(())
}

#[cfg(feature = "jit")]
#[test]
fn test_gate_r_dos_bounds_coroutines_dag_and_perf_invariants(
) -> Result<(), Box<dyn std::error::Error>> {
    use std::time::{Duration, Instant};

    // 1. TA-S2 on Tier-B mutator: mutate_slice_in_place must fail closed instead of dereferencing null upvalues_ptr.
    let tb_mut = cit_lua::lua::compile_lua_tier_b_only(
        "local c = 0; return function(buf, max_size) c = c + 1; return buf end",
    )?;
    let mut slice_buf = *b"abcd";
    let mut seed = 7u64;
    assert!(matches!(
        tb_mut.mutate_slice_in_place(&mut slice_buf, 64, &mut seed, 10_000),
        Err(JitMutatorError::UnsupportedConstruct(_))
    ));

    // 2. TA-S6: ClampMaxSize after #buf guard must reset min_buf_len before subsequent reads.
    #[cfg(all(feature = "jit", not(target_family = "wasm")))]
    {
        use cit_lua::jit::mutator_jit::{
            compile_ir_to_cranelift, MutatorExpr, MutatorIrProgram, MutatorStmt,
        };
        let clamp_ir = MutatorIrProgram {
            num_vars: 0,
            num_dyn_bytes: 0,
            num_int_lists: 0,
            stmts: vec![
                MutatorStmt::If {
                    cond: MutatorExpr::CmpLt(
                        Box::new(MutatorExpr::BufLen),
                        Box::new(MutatorExpr::Const(8)),
                    ),
                    then_body: vec![MutatorStmt::ReturnCurrent],
                    else_body: Vec::new(),
                },
                MutatorStmt::ClampMaxSize,
                MutatorStmt::SetByte1 {
                    index: MutatorExpr::Const(1),
                    value: MutatorExpr::ReadOrDefault1 {
                        offset: Box::new(MutatorExpr::Const(6)),
                        width: 1,
                        big_endian: false,
                        default_val: Box::new(MutatorExpr::Const(88)),
                    },
                },
                MutatorStmt::ReturnMutated,
            ],
            constants: Vec::new(),
            snippet_pools: Vec::new(),
            error_messages: Vec::new(),
            may_resize: true,
        };
        let clamp_jit = compile_ir_to_cranelift(clamp_ir)?;
        let mut cbuf = b"12345678".to_vec();
        clamp_jit.mutate_vec_in_place(&mut cbuf, 3, &mut seed, 10_000, &[])?;
        assert_eq!(cbuf, b"X23");
    }

    // 3. TA-S7: parser recursion cap, Tier-A helper inlining cap, and pattern backtracking step cap.
    let deep_parens = format!("return {}1{}", "(".repeat(300), ")".repeat(300));
    assert!(matches!(compile_lua(&deep_parens), Err(JitMutatorError::SyntaxError(_))));

    let mut dag_helpers = String::from("local function f0() return 1 end\n");
    for k in 1..=10 {
        dag_helpers.push_str(&format!(
            "local function f{k}() return f{}() + f{}() end\n",
            k - 1,
            k - 1
        ));
    }
    dag_helpers.push_str("return function(buf, max_size) return tostring(f10()) end\n");
    assert!(cit_lua::lua::compile_lua_tier_a_only(&dag_helpers).is_err());
    assert_eq!(eval_lua(&dag_helpers)?, b"1024");

    let t_pat = Instant::now();
    let pat_src = format!(
        r#"return tostring(string.find("{}", "{}") == nil)"#,
        "a".repeat(28) + "b",
        "a?".repeat(28) + &"a".repeat(28)
    );
    assert_eq!(eval_lua(&pat_src)?, b"true");
    assert!(t_pat.elapsed() < Duration::from_secs(2), "backtracking pattern exceeded step cap");
    Ok(())
}

#[cfg(feature = "jit")]
#[test]
fn test_gate_r_coroutines_and_dag_export_bounds() -> Result<(), Box<dyn std::error::Error>> {
    use std::time::{Duration, Instant};
    let mut seed = 7u64;

    // 4. TB-S2 + TB-S8 + TB-S9 + TB-S12: pooled mmap CoroFiberStack reuse, __call loop cap,
    //    mutable preamble arg detection, diamond DAG export cap, and shared subfunc proto retention.
    let coro_jit = cit_lua::lua::compile_lua_tier_b_only(
        r#"
        return function(buf, max_size)
            local co = coroutine.create(function(a)
                local b = coroutine.yield(a + 1)
                return b * 2
            end)
            local ok1, v1 = coroutine.resume(co, #buf)
            local ok2, v2 = coroutine.resume(co, v1 + 3)
            assert(ok1 and ok2)
            local loop_t = {}
            setmetatable(loop_t, { __call = loop_t })
            local ok_loop = pcall(loop_t)
            local live_fn = tostring
            local dead_fn = tostring
            return live_fn(v2) .. ":" .. tostring(ok_loop)
        end
        "#,
    )?;
    for _ in 0..4 {
        let mut b = b"1234".to_vec();
        coro_jit.mutate_vec_in_place(&mut b, 64, &mut seed, 20_000, &[])?;
        assert_eq!(b, b"16:false");
    }

    let tbl_arg_mut = compile_lua(
        r#"
        local T = { 10 }
        local function bump(tbl) tbl[1] = tbl[1] + 1 end
        return function(buf, max_size)
            bump(T)
            return tostring(T[1])
        end
        "#,
    )?;
    assert!(tbl_arg_mut.uses_cross_call_state());
    let mut tb1 = b"x".to_vec();
    tbl_arg_mut.mutate_vec_in_place(&mut tb1, 32, &mut seed, 10_000, &[])?;
    tbl_arg_mut.mutate_vec_in_place(&mut tb1, 32, &mut seed, 10_000, &[])?;
    assert_eq!(tb1, b"12");

    let t_dag = Instant::now();
    let (_dag_val, dag_tc) = eval_lua_value(
        r#"
        return function(buf, max_size)
            local t = { 1 }
            for i = 1, 20 do
                t = { t, t, t, t }
            end
            cit.tc_set("dag", t)
            return t
        end
        "#,
        b"x",
    )?;
    assert!(dag_tc.kv.contains_key(b"dag".as_slice()));
    assert!(t_dag.elapsed() < Duration::from_secs(2), "diamond DAG export exceeded node budget");
    Ok(())
}

#[test]
fn test_part_c_prng_stateful_sra_and_msb_bitwriter_parity() -> Result<(), Box<dyn std::error::Error>>
{
    use cit_lua::jit::mutator_jit::general::stream_codecs::BitWriterBuf;

    // 5. Part C #1 + #2 + #3: Tier-A vs Tier-B inline SplitMix64 parity, 0-table stateful class SRA,
    //    and bit-exact MSB BitWriterBuf::write_bits across all 1..=64 widths & unaligned offsets.
    #[cfg(all(feature = "jit", not(target_family = "wasm")))]
    {
        use std::time::Duration;

        use cit_lua::jit::mutator_jit::{
            profile_and_benchmark_lua_mutator, JitBenchmarkOptions, JitDisasmMode,
        };

        diff_lua_tiers(
            r#"
            return function(buf, max_size)
                if #buf < 8 then return buf end
                for i = 1, 8 do
                    local r = (cit.rand_below(256) + cit.rand_below(37) + math.random(1, 16) + math.random(19)) & 0xff
                    buf = cit.xor_u8(buf, i, r)
                end
                return buf
            end
            "#,
            b"ABCDEFGH",
            64,
            0xCAFE_F00D_1234_5678,
            50_000,
        )?;

        let k5_rep = profile_and_benchmark_lua_mutator(
            r#"
            local Span = {}
            Span.__index = Span
            function Span.len(self) return self.hi - self.lo end
            return function(buf, max_size)
                if #buf < 16 then return buf end
                local seq = cit.meta_inc("seq", 1)
                local total = 0
                for i = 1, 32 do
                    local sp = setmetatable({ lo = i, hi = i + (seq & 7) }, Span)
                    total = total + sp:len()
                end
                return cit.xor_u8(buf, 1, total & 0xff)
            end
            "#,
            &[0x41u8; 32],
            &[],
            &JitBenchmarkOptions {
                iterations: 32,
                max_wall_time: Duration::from_millis(50),
                disasm_mode: JitDisasmMode::SummaryOnly,
                ..JitBenchmarkOptions::default()
            },
        )?;
        assert_eq!(
            k5_rep.benchmark.expect("bench present").peak_dyn_tables,
            0,
            "stateful class + SRA must allocate 0 dynamic tables"
        );
    }

    let mut fast_bw = BitWriterBuf::new(true);
    let mut ref_bytes = Vec::new();
    let mut ref_bit_len = 0usize;
    for w in 1..=64usize {
        let val = 0xA5C3_F09E_1234_5678_u64.rotate_left(w as u32) ^ (w as u64);
        fast_bw.write_bits(val, w);
        let needed = (ref_bit_len + w).div_ceil(8);
        if ref_bytes.len() < needed {
            ref_bytes.resize(needed, 0);
        }
        for i in 0..w {
            let bit = ((val >> (w - 1 - i)) & 1) as u8;
            let pos = ref_bit_len + i;
            ref_bytes[pos >> 3] |= bit << (7 - (pos & 7));
        }
        ref_bit_len += w;
        assert_eq!(fast_bw.bit_len, ref_bit_len);
        assert_eq!(fast_bw.bytes, ref_bytes, "MSB write_bits mismatch at width={w}");
    }
    Ok(())
}

#[test]
fn test_nullable_string_byte_dynamic_index_and_untruncated_mid_func_buf(
) -> Result<(), Box<dyn std::error::Error>> {
    // 1. Tier-A `string.byte(buf, #buf + k)` must honor nil-vs-zero semantics in `or`, `not`, and `== nil`.
    let nil_bounds_script = r#"
        return function(buf, max_size)
            if #buf == 0 then return "EMPTY" end
            local b_in = string.byte(buf, 1) or 0x99
            local b_oob = string.byte(buf, #buf + 5) or 0x77
            local u_in = cit.u16_be(buf, 1) or 0x1234
            local u_oob = cit.u16_le(buf, #buf) or 0xBEEF
            local tag = 0
            if string.byte(buf, 1) then tag = tag + 10 end
            if not string.byte(buf, #buf + 1) then tag = tag + 20 end
            if string.byte(buf, 1) ~= nil and string.byte(buf, #buf + 2) == nil then
                tag = tag + 40
            end
            local v = (b_in + b_oob + tag + (u_in & 0xFF) + (u_oob & 0xFF)) & 0xFF
            return cit.patch(buf, 1, string.char(v))
        end
    "#;
    let m1 = compile_lua(nil_bounds_script)?;
    let mut b1 = vec![0u8];
    let mut seed = 7u64;
    let out1 = m1.mutate_vec_in_place(&mut b1, 16, &mut seed, 100_000, &[])?;
    assert_eq!(out1, JitMutationOutcome::Mutated);
    assert_eq!(b1, vec![224u8]);

    // 2. Negative/dynamic `string.byte` indices in `or`/`not`/`== nil` must preserve Lua 5.4 semantics.
    let neg_idx_script = r#"
        return function(buf, max_size)
            local neg_hit = string.byte(buf, -1) or 0x99
            local neg_oob = string.byte(buf, -5) or 0x77
            local dyn_zero_idx = (#buf) - (#buf)
            local is_zero_nil = (string.byte(buf, dyn_zero_idx) == nil) and 1 or 0
            local not_neg_hit = (not string.byte(buf, -1)) and 2 or 0
            local not_neg_oob = (not string.byte(buf, -5)) and 4 or 0
            local v = (neg_hit + neg_oob + is_zero_nil + not_neg_hit + not_neg_oob) & 0xFF
            return string.char(v)
        end
    "#;
    let m2 = compile_lua(neg_idx_script)?;
    let mut b2 = vec![0u8];
    let _ = m2.mutate_vec_in_place(&mut b2, 16, &mut seed, 100_000, &[])?;
    assert_eq!(b2, vec![(0x77 + 1 + 4) as u8]);
    Ok(())
}

#[test]
fn test_mid_func_buf_patch_preserves_len_above_max_size() -> Result<(), Box<dyn std::error::Error>>
{
    let mut seed = 13u64;
    // 3. Assigning `buf = cit.patch(buf, ...)` mid-function must keep full `#buf` when `len > max_size`,
    //    only clamping to `max_size` on final return (both Tier A and Tier B general tier).
    let over_max_tier_a_script = r#"
        return function(buf, max_size)
            local tbl = { 1, 2, 3 }
            local a = string.byte(buf, 1)
            buf = cit.patch(buf, 2, string.char(((a << 2) + tbl[1]) & 0xFF))
            buf = cit.patch(buf, 2, string.pack(">I2", (~(#buf)) & 0xFFFF))
            return buf
        end
    "#;
    let m3a = compile_lua(over_max_tier_a_script)?;
    let mut b3a = b"GET /index.html HTTP/1.1\r\nHost: localhost\r\n\r\n".to_vec();
    let _ = m3a.mutate_vec_in_place(&mut b3a, 16, &mut seed, 100_000, &[])?;
    assert_eq!(b3a.len(), 16);
    assert_eq!(&b3a[..3], &[b'G', 0xFF, 0xD2]);

    let over_max_tier_b_script = r#"
        return function(buf, max_size)
            local tbl = setmetatable({ 1, 2, 3 }, {})
            local a = string.byte(buf, 1)
            buf = cit.patch(buf, 2, string.char(((a << 2) + tbl[1]) & 0xFF))
            buf = cit.patch(buf, 2, string.pack(">I2", (~(#buf)) & 0xFFFF))
            return buf
        end
    "#;
    let m3b = compile_lua(over_max_tier_b_script)?;
    let mut b3b = b"GET /index.html HTTP/1.1\r\nHost: localhost\r\n\r\n".to_vec();
    let _ = m3b.mutate_vec_in_place(&mut b3b, 16, &mut seed, 100_000, &[])?;
    assert_eq!(b3b.len(), 16);
    assert_eq!(&b3b[..3], &[b'G', 0xFF, 0xD2]); // ~45 & 0xFFFF == 0xFFD2, not ~16 == 0xFFEF

    // 4. Unaliased Tier-B `direct_host_buf_view` packed patch past `max_size` preserves full bytes mid-function.
    let over_max_packed_script = r#"
        return function(buf, max_size)
            local t = setmetatable({ 0 }, {})
            buf = cit.patch(buf, 20, cit.pack_u16_be(0x5678))
            local hi = string.byte(buf, 20) or 0
            local lo = string.byte(buf, 21) or 0
            t[1] = hi
            buf = cit.patch(buf, 1, cit.pack_u16_be((t[1] << 8) | lo))
            return buf
        end
    "#;
    let m4 = compile_lua(over_max_packed_script)?;
    let mut b4 = vec![0x41u8; 32];
    let _ = m4.mutate_vec_in_place(&mut b4, 16, &mut seed, 100_000, &[])?;
    assert_eq!(b4.len(), 16);
    assert_eq!(&b4[..2], &[0x56, 0x78]);
    Ok(())
}
