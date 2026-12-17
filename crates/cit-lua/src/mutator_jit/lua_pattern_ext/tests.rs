use crate::jit::mutator_jit::lua_pattern::{lua_gsub_plain, lua_quote_bytes, lua_str_find};
use crate::jit::mutator_jit::{compile_lua_mutator, JitMutationOutcome};

#[test]
fn test_lua_str_find_plain_and_patterns() {
    assert_eq!(
        lua_str_find(b"function foo(a, b) return a + b end", b"return", 1, true),
        Some((20, 25, None))
    );
    assert_eq!(
        lua_str_find(b"let x_1 = 42; let y_2 = 99;", b"let%s+([%a_][%w_]*)", 1, false),
        Some((1, 7, Some((4, 7))))
    );
    assert_eq!(lua_str_find(b"abc 12345 def", b"%d+", 1, false), Some((5, 9, None)));
    // Frontier pattern %f[%a] and backreference %1:
    assert_eq!(lua_str_find(b"123 word 456", b"%f[%a]%a+", 1, false), Some((5, 8, None)));
    assert_eq!(
        lua_str_find(b"'hello' \"world\"", b"(['\"])(.-)%1", 1, false),
        Some((1, 7, Some((0, 1))))
    );
}

#[test]
fn test_lua_quote_and_gsub() {
    let mut quoted = Vec::new();
    lua_quote_bytes(b"a\"b\\c\n", &mut quoted);
    assert_eq!(quoted, b"\"a\\\"b\\\\c\\\n\"");
    assert_eq!(lua_gsub_plain(b"x + y + x", b"x", b"z_var", 1024), b"z_var + y + z_var");
    assert_eq!(lua_gsub_plain(b"k1=10 k2=20", b"(%w+)=(%d+)", b"%2:%1", 1024), b"10:k1 20:k2");
}

#[test]
fn test_compile_canonical_and_portfolio_lua_mutators() -> Result<(), Box<dyn std::error::Error>> {
    let canonical = r#"
return function(buf, max_size)
    local n = #buf
    if n == 0 then return "\x00\x01\x02\x03" end
    local op = math.random(1, 5)
    if op == 1 then
        local pos = math.random(1, n)
        local b = string.byte(buf, pos) ~ (1 << math.random(0, 7))
        return luafl.patch(buf, pos, string.char(b))
    elseif op == 2 and n >= 2 then
        local pos = math.random(1, n - 1)
        local edges = {0, 1, 0x7f, 0x80, 0xff, 0x7fff, 0x8000, 0xffff}
        local v = edges[math.random(1, #edges)]
        local packed = (math.random(1, 2) == 1) and luafl.pack_u16_le(v) or luafl.pack_u16_be(v)
        return luafl.patch(buf, pos, packed)
    elseif op == 3 then
        local donor = luafl.donor_slice(math.min(64, max_size - n))
        if #donor > 0 then
            local pos = math.random(1, n)
            return luafl.splice(buf, pos, math.random(0, math.min(8, n - pos + 1)), donor)
        end
    elseif op == 4 and n > 4 then
        local a = math.random(1, n - 1)
        local b = math.random(a + 1, n)
        return string.sub(buf, 1, a) .. string.sub(buf, b, n)
    else
        local add = math.min(16, max_size - n)
        if add > 0 then return buf .. luafl.rand_bytes(math.random(1, add)) end
    end
    return buf
end
"#;
    let compiled = compile_lua_mutator(canonical)?;
    let mut buf = b"function test(x) { return x + 1; }".to_vec();
    let mut seed = 0x1234_5678_9abc_def0u64;
    assert_eq!(
        compiled.mutate_vec_in_place(&mut buf, 512, &mut seed, 10_000, &[])?,
        JitMutationOutcome::Mutated
    );
    Ok(())
}

#[test]
fn test_compile_shared_library_require_and_multi_capture_mutators(
) -> Result<(), Box<dyn std::error::Error>> {
    let mut seed = 0x1234_5678_9abc_def0u64;
    let mut test_libs = std::collections::BTreeMap::new();
    test_libs.insert(
        String::from("test_ast"),
        String::from(
            r#"
local M = {}
function M.pick_id(buf, fallback)
    local s, e, tok = luafl.find_random(buf, "let%s+([%a_][%w_]*)")
    if s and #tok >= 1 and #tok <= 20 then return tok end
    return fallback
end
function M.safe_insert_pos(buf)
    local sep = luafl.find_top_level(buf, ";") or luafl.find_top_level(buf, "\n")
    return sep and (sep + 1) or (#buf + 1)
end
function M.donor_stmt()
    local donor = luafl.donor_slice(128)
    local ds, de, dstmt = string.find(donor, ";%s*([%a_][^;\r\n{}]+);")
    if ds and #dstmt > 4 then return dstmt end
    return ""
end
return M
"#,
        ),
    );
    let client_src = r#"
local test_ast = require("test_ast")
return function(buf, max_size)
    if #buf == 0 then return "let x = 1;\n" end
    local v1 = test_ast.pick_id(buf, "1")
    local v2 = test_ast.pick_id(buf)
    local s, e, lhs, rhs = luafl.find_random(buf, "([%a_][%w_]*)%s*=%s*([%d]+);")
    local d = test_ast.donor_stmt()
    local pos = test_ast.safe_insert_pos(buf)
    local extra = (s and lhs and rhs) and (lhs .. "=" .. rhs .. ";") or ""
    local snip = "\n;try{let z=" .. v1 .. "+" .. v2 .. ";" .. extra .. d .. ";}catch(e){};\n"
    if #buf + #snip <= (max_size or 65536) then
        return luafl.splice(buf, pos, 0, snip)
    end
    return buf
end
"#;
    let jit = crate::jit::mutator_jit::lua_lower::compile_lua_mutator_with_libs(
        client_src, None, &test_libs,
    )?;
    let mut sample = b"let alpha = 10;\nlet beta = 20;\n".to_vec();
    let donors: &[Vec<u8>] = &[b";foo(123);".to_vec()];
    let outcome = jit.mutate_vec_in_place(&mut sample, 512, &mut seed, 10_000, donors)?;
    assert_eq!(outcome, JitMutationOutcome::Mutated);
    let sample_str = String::from_utf8_lossy(&sample);
    assert!(sample_str.contains("alpha=10;") || sample_str.contains("beta=20;"));

    let two_point_src = r#"
return function(buf, max_size)
    local n = #buf
    if n < 24 then return buf end
    local p1 = 3
    local p2 = 15
    buf = string.sub(buf, 1, p1 - 1) .. "AB" .. string.sub(buf, p1 + 2, p2 - 1) .. "CD" .. string.sub(buf, p2 + 2, n)
    return buf
end
"#;
    let tp_jit = compile_lua_mutator(two_point_src)?;
    let mut tp_buf = b"0123456789key=42______XYZ".to_vec();
    #[cfg(feature = "jit")]
    {
        assert!(
            !tp_jit.may_resize(),
            "2-point length-preserving concat splice must compile with may_resize = false"
        );
        assert_eq!(
            tp_jit.mutate_slice_in_place(&mut tp_buf, 64, &mut seed, 10_000)?,
            JitMutationOutcome::Mutated
        );
    }
    #[cfg(not(feature = "jit"))]
    assert_eq!(
        tp_jit.mutate_vec_in_place(&mut tp_buf, 64, &mut seed, 10_000, &[])?,
        JitMutationOutcome::Mutated
    );
    assert_eq!(&tp_buf[2..4], b"AB");
    assert_eq!(&tp_buf[14..16], b"CD");

    let slice_find_src = r#"
return function(buf, max_size)
    local s, e, tok = luafl.find_random(buf, "key=([%d]+)", 5, 18)
    if s and tok then return luafl.patch(buf, s, tok) end
    return buf
end
"#;
    let sf_jit = compile_lua_mutator(slice_find_src)?;
    let mut sf_buf = b"key=99____key=42____key=77".to_vec();
    assert_eq!(
        sf_jit.mutate_vec_in_place(&mut sf_buf, 64, &mut seed, 10_000, &[])?,
        JitMutationOutcome::Mutated
    );
    assert_eq!(&sf_buf[10..12], b"42");
    Ok(())
}

#[test]
fn test_compile_grammar_lifter_and_eager_dyn_strings_mutator(
) -> Result<(), Box<dyn std::error::Error>> {
    let lifter_src = r#"
return function(buf, max_size)
    if #buf < 12 then return "RIFF\x04\x00\x00\x00WEBP" end
    local ctag = string.sub(buf, 9, 12)
    local tail = (#buf > 12) and string.sub(buf, 13, #buf) or ""
    buf = string.sub(buf, 1, 8) .. "WEBP"
    if ctag == "WEBP" then
        local w = luafl.u16_le(ctag, 1)
        local rep_cnt = (w & 3) + 1
        local pad = string.rep("\x00", rep_cnt)
        local hdr = string.pack("<I2I4", w, #pad)
        local rev = string.reverse(string.upper(string.lower(ctag)))
        local body = hdr .. ((rep_cnt > 1) and ("A" .. pad) or "B") .. rev .. tail
        if #buf + #body <= max_size then buf = buf .. body end
    end
    return buf
end
"#;
    let jit = compile_lua_mutator(lifter_src)?;
    let mut buf = b"RIFF\x08\x00\x00\x00WEBPVP8L".to_vec();
    let mut seed = 0xfeed_face_cafe_babe_u64;
    assert_eq!(
        jit.mutate_vec_in_place(&mut buf, 512, &mut seed, 10_000, &[])?,
        JitMutationOutcome::Mutated
    );
    assert!(buf.starts_with(b"RIFF\x08\x00\x00\x00WEBP") && buf.ends_with(b"PBEWVP8L"));
    Ok(())
}

#[test]
fn test_simd_adler32_charset_nibble_lut_and_inline_table_set(
) -> Result<(), Box<dyn std::error::Error>> {
    // 1. Verify AVX2 Adler-32 matches scalar RFC 1950 across 0..=6000 bytes (crossing ADLER_NMAX=5552).
    let sample: Vec<u8> = (0..6000u32).map(|i| ((i * 73 + 19) & 0xFF) as u8).collect();
    for &len in &[0usize, 1, 15, 31, 32, 33, 63, 64, 128, 512, 2048, 5551, 5552, 5553, 6000] {
        let slice = &sample[..len];
        let mut s1: u32 = 1;
        let mut s2: u32 = 0;
        for &b in slice {
            s1 = (s1 + u32::from(b)) % crate::jit::mutator_jit::lua_simd::MOD_ADLER;
            s2 = (s2 + s1) % crate::jit::mutator_jit::lua_simd::MOD_ADLER;
        }
        let expected = i64::from((s2 << 16) | s1);
        assert_eq!(
            super::adler32_slice_simd(slice),
            expected,
            "SIMD Adler-32 mismatch at len={len}"
        );
    }

    // 2. Verify AVX2 nibble-LUT AsciiCharSet find_first_in and count_matching_prefix on >64B inputs.
    let mut long_hay = b"                                                                ident_name_1234567890_abcdef_ghijkl_mnopqr_stuvwx_yz = 9876543210;".to_vec();
    long_hay.extend_from_slice(&[0x80, 0xFE, 0xFF]);
    assert_eq!(
        lua_str_find(&long_hay, b"([%a_][%w_]*)%s*=%s*(%d+)", 1, false),
        Some((65, 129, Some((64, 116))))
    );
    // Negated class spanning >64 bytes including high bytes >= 0x80:
    assert_eq!(lua_str_find(&long_hay, b"[^;]+;", 1, false), Some((1, 130, None)));

    // 3. Verify Tier-B inline table array write fast path (t[i] = v).
    let tier_b_arr_src = r#"
return function(buf, max_size)
    local t = {}
    for i = 1, 64 do t[i] = i * 3 end
    for r = 1, 4 do
        for i = 1, 64 do
            t[i] = (t[i] + i) & 0xff
        end
    end
    return string.char(t[1], t[32], t[64])
end
"#;
    let jit = crate::lua::compile_lua_tier_b_only(tier_b_arr_src)?;
    let mut out = vec![0u8; 4];
    let mut seed = 42u64;
    assert_eq!(
        jit.mutate_vec_in_place(&mut out, 64, &mut seed, 50_000, &[])?,
        JitMutationOutcome::Mutated
    );
    assert_eq!(out, vec![7, 224, 192]);

    // 4. Verify zero-copy slice unpack (`lua_string_unpack_slices`), `j`/`J`/`l`/`L`, `=`, and width bounds.
    let arena = super::GeneralHostArena::default();
    assert!(super::try_eval_lua_string_pack_ext(&arena, b"i0", &[0]).is_err());
    assert!(super::try_eval_lua_string_pack_ext(&arena, b"I17", &[0]).is_err());
    assert!(super::try_eval_lua_string_pack_ext(&arena, b"i17", &[0]).is_err());
    assert!(super::try_eval_lua_string_pack_ext(&arena, b"s17", &[0]).is_err());
    assert_eq!(super::try_eval_lua_string_pack_ext(&arena, b"i16", &[0]).unwrap().len(), 16);
    let mut payload = Vec::new();
    payload.extend_from_slice(&(-0x0102_0304_0506_0708i64).to_be_bytes());
    payload.extend_from_slice(&0x1234u32.to_ne_bytes());
    payload.extend_from_slice(b"hi\0");
    payload.extend_from_slice(b"XYZ");
    payload.extend_from_slice(&4u16.to_le_bytes());
    payload.extend_from_slice(b"rust");
    let (items, next_pos) = super::lua_string_unpack_slices(b">j=I4zc3<s2", &payload, 1)
        .expect("zero-copy slice unpack succeeds");
    assert_eq!(next_pos, payload.len() + 1);
    assert_eq!(items[0], super::LuaUnpackItem::Int(-0x0102_0304_0506_0708));
    assert_eq!(items[1], super::LuaUnpackItem::Int(0x1234));
    assert_eq!(items[2], super::LuaUnpackItem::BytesSpan(12, 14));
    assert_eq!(items[3], super::LuaUnpackItem::BytesSpan(15, 18));
    assert_eq!(items[4], super::LuaUnpackItem::BytesSpan(20, 24));
    assert!(super::lua_string_unpack_slices(b"i0", &payload, 1).is_err());
    assert!(super::lua_string_unpack_slices(b"I17", &payload, 1).is_err());
    Ok(())
}
