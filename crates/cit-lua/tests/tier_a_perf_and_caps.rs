//! Tier-A performance, BCE, rotated-loop, exponential-clone cap, IR verifier, and require-bound tests.

#[cfg(feature = "jit")]
use cit_lua::lua::{compile_lua_profiled, diff_lua_tiers, JitTier};
use cit_lua::lua::{compile_lua_tier_a_only, eval_lua_value, LuaValue};
use cit_lua::mutator_jit::lua_intrinsics::lua_str_find_multi;
use cit_lua::mutator_jit::script_has_mutable_preamble_state;
#[cfg(feature = "jit")]
use cit_lua::mutator_jit::{compile_lua_mutator, JitMutatorError};
#[cfg(all(feature = "jit", not(target_family = "wasm")))]
use cit_lua::mutator_jit::{verify_ir_program, MutatorExpr, MutatorIrProgram, MutatorStmt};

#[cfg(all(feature = "jit", not(target_family = "wasm")))]
fn empty_ir() -> MutatorIrProgram {
    MutatorIrProgram {
        num_vars: 0,
        num_dyn_bytes: 0,
        num_int_lists: 0,
        stmts: Vec::new(),
        constants: Vec::new(),
        snippet_pools: Vec::new(),
        error_messages: Vec::new(),
        may_resize: false,
    }
}

// ---------------------------------------------------------------------------
// Part 3: Performance Optimizations & Tier-A/Tier-B Differential Parity
// ---------------------------------------------------------------------------

#[test]
fn perf1_compiled_pattern_lru_cache_and_simd_plain_gsub_parity() {
    // Exercise > 64 distinct patterns to verify LRU eviction preserves exact results.
    let hay = b"prefix key_42=98765 suffix [abc-9] end";
    for idx in 0..96u32 {
        let pat = format!("key_{idx}=(%d+)");
        let got = lua_str_find_multi(hay, pat.as_bytes(), 1, false);
        if idx == 42 {
            assert_eq!(got.map(|(s, e, c)| (s, e, c[0])), Some((8, 19, Some((14, 19)))));
        } else {
            assert_eq!(got, None);
        }
    }
    // Re-querying cached and evicted patterns yields identical results.
    assert_eq!(
        lua_str_find_multi(hay, b"key_42=(%d+)", 1, false).map(|(s, e, c)| (s, e, c[0])),
        Some((8, 19, Some((14, 19))))
    );

    // Plain SIMD memmem::Finder gsub (full and bounded replacements) + pattern gsub reuse.
    let (plain_all, _) = eval_lua_value(
        r#"local s, n = string.gsub("aa__foo__bb__foo__foo", "foo", "BARBAZ"); return s .. ":" .. n"#,
        b"",
    )
    .expect("plain gsub");
    assert_eq!(plain_all, LuaValue::Bytes(b"aa__BARBAZ__bb__BARBAZ__BARBAZ:3".to_vec()));

    let (plain_lim, _) = eval_lua_value(
        r#"local s, n = string.gsub("foo_foo_foo", "foo", "X", 2); return s .. ":" .. n"#,
        b"",
    )
    .expect("bounded plain gsub");
    assert_eq!(plain_lim, LuaValue::Bytes(b"X_X_foo:2".to_vec()));

    let (pat_gsub, _) = eval_lua_value(
        r#"local s, n = string.gsub("a12 b345 c6", "(%a)(%d+)", "%2%1"); return s .. ":" .. n"#,
        b"",
    )
    .expect("pattern gsub");
    assert_eq!(pat_gsub, LuaValue::Bytes(b"12a 345b 6c:3".to_vec()));
}

#[cfg(feature = "jit")]
#[test]
fn perf2_buflen_symbolic_bce_and_rotated_loop_differential_parity() {
    // 1. Dynamic `#buf - 3` packed u32 loop: proven in-bounds (`!may_resize`), rotated 1-block loop!
    let u32_loop = r#"
return function(buf, max_size)
    local n = #buf
    for i = 1, n - 3, 4 do
        local w = luafl.u32_le(buf, i)
        buf = luafl.patch(buf, i, luafl.pack_u32_le(w ~ 0xA55AA55A))
    end
    for i = 1, n do
        buf = luafl.xor_u8(buf, i, (i * 13) & 255)
    end
    return buf
end
"#;
    let tier_a = compile_lua_tier_a_only(u32_loop).expect("compiles in Tier-A");
    assert!(!tier_a.may_resize(), "symbolic BufLen BCE should prove u32 writes in-bounds");

    for len in [0usize, 1, 2, 3, 4, 5, 7, 8, 15, 16, 33, 128] {
        let input: Vec<u8> = (0..len).map(|k| ((k * 37 + 11) & 0xFF) as u8).collect();
        let diff = diff_lua_tiers(u32_loop, &input, 256, 0x1234, 10_000);
        assert!(diff.is_ok(), "Tier-A/B mismatch at len={len}: {diff:?}");
        if len > 0 {
            let mut slice_copy = input.clone();
            let mut seed = 0x1234u64;
            tier_a
                .mutate_slice_in_place(&mut slice_copy, 256, &mut seed, 10_000)
                .expect("zero-copy slice run");
            assert_eq!(slice_copy, diff.unwrap());
        }
    }

    // 2. Fuel timeout MUST still fire cleanly on precharged rotated loops!
    let mut big = vec![0x11u8; 4096];
    let mut seed = 1u64;
    let timeout_err = tier_a.mutate_slice_in_place(&mut big, 8192, &mut seed, 50).unwrap_err();
    assert_eq!(timeout_err, JitMutatorError::Timeout { max_fuel: 50 });
}

#[cfg(feature = "jit")]
#[test]
fn perf3_dense_sbox_lut_const_locals_and_enum_table_parity() {
    let sbox_and_const_src = r#"
return function(buf, max_size)
    local K <const> = { MAGIC = 0x89, MIN = 4, ZERO = 0, HDR = "OK" }
    if #buf < K.MIN then return K.HDR end
    local SBOX <const> = {
        0x63, 0x7c, 0x77, 0x7b, 0xf2, 0x6b, 0x6f, 0xc5,
        0x30, 0x01, 0x67, 0x2b, 0xfe, 0xd7, 0xab, 0x76,
    }
    local SBOX0 <const> = {
        [0] = 0x52, 0x09, 0x6a, 0xd5, 0x30, 0x36, 0xa5, 0x38,
        0xbf, 0x40, 0xa3, 0x9e, 0x81, 0xf3, 0xd7, 0xfb,
    }
    local mask <const> = K["MAGIC"] + (K.ZERO and 1 or 99) + (K.MISSING or 3)
    for i = 1, #buf do
        local b = string.byte(buf, i)
        local lo = SBOX[(b & 15) + 1]
        local hi = SBOX0[(b >> 4) & 15] or 0
        buf = luafl.patch(buf, i, string.char((lo ~ hi ~ mask) & 255))
    end
    return buf
end
"#;
    let (_, prof) = compile_lua_profiled(sbox_and_const_src).expect("compiles");
    assert_eq!(prof.tier, JitTier::TierAUnboxed);
    assert!(diff_lua_tiers(sbox_and_const_src, b"ab", 64, 1, 10_000).is_ok());
    let sample: Vec<u8> = (0..=63u8).map(|i| i.wrapping_mul(29)).collect();
    assert!(diff_lua_tiers(sbox_and_const_src, &sample, 128, 1, 10_000).is_ok());

    // Reassigning a `<const>` local must be rejected with `SyntaxError`!
    let bad_const = r#"
return function(buf, max_size)
    local x <const> = 10
    x = 20
    return buf
end
"#;
    assert!(matches!(compile_lua_tier_a_only(bad_const), Err(JitMutatorError::SyntaxError(_))));
    assert!(matches!(compile_lua_mutator(bad_const), Err(JitMutatorError::SyntaxError(_))));
}

#[cfg(feature = "jit")]
#[test]
fn tier_a_prevents_exponential_mutator_expr_clone_blowup() {
    const FAST_CAP_MS: u128 = if cfg!(debug_assertions) { 1_000 } else { 150 };
    const CHAIN_CAP_MS: u128 = if cfg!(debug_assertions) { 1_200 } else { 200 };
    let _ = compile_lua_tier_a_only("return function(buf) return buf end");

    // 1. Nested `#string.sub(buf, s, e)` previously cloned `e` 24x per level (24^N heap blowup).
    let mut nested_sub = String::from("#buf - 1");
    for k in 1..=5 {
        nested_sub = format!("#string.sub(buf, {k}, {nested_sub})");
    }
    let sub_src = format!(
        "return function(buf, max_size)\n  if #buf < 8 then return buf end\n  local n = {nested_sub}\n  return string.char(n & 255)\nend\n"
    );
    let t0 = std::time::Instant::now();
    assert!(diff_lua_tiers(&sub_src, b"0123456789abcdef", 64, 7, 10_000).is_ok());
    assert!(t0.elapsed().as_millis() < FAST_CAP_MS, "nested #string.sub took {:?}", t0.elapsed());

    // Even deeper in lazy `and/or` (depth 14 -> 24^14 = 2.1e19 unpatched) must compile instantly.
    let mut deep_sub = String::from("#buf - 1");
    for k in 1..=14 {
        deep_sub = format!("#string.sub(buf, {k}, {deep_sub})");
    }
    let deep_sub_src = format!(
        "return function(buf, max_size)\n  local c = (#buf > 2) and ({deep_sub}) or 0\n  return string.char(c & 255)\nend\n"
    );
    let t1 = std::time::Instant::now();
    let m1 = compile_lua_mutator(&deep_sub_src).expect("compiles cleanly");
    assert!(
        t1.elapsed().as_millis() < FAST_CAP_MS,
        "deep lazy #string.sub took {:?}",
        t1.elapsed()
    );
    let mut b1 = b"abcdef".to_vec();
    let mut s1 = 42u64;
    m1.mutate_vec_in_place(&mut b1, 64, &mut s1, 10_000, &[]).expect("executes");

    // 2. Nested `//` and `%` divisors (`trap_zero_divisor` previously doubled `r` per level: 2^N).
    let mut nested_div = String::from("(#buf & 7)");
    for k in 1..=22 {
        let op = if k % 2 == 0 { "//" } else { "%" };
        nested_div = format!("(97 {op} (1 + ({nested_div})))");
    }
    let div_src = format!(
        "return function(buf, max_size)\n  local v = (#buf > 0) and {nested_div} or 1\n  return string.char(v & 255)\nend\n"
    );
    let t2 = std::time::Instant::now();
    let m2 = compile_lua_mutator(&div_src).expect("nested div/mod compiles");
    assert!(t2.elapsed().as_millis() < FAST_CAP_MS, "nested div/mod took {:?}", t2.elapsed());
    let mut b2 = b"hello".to_vec();
    let mut s2 = 9u64;
    m2.mutate_vec_in_place(&mut b2, 64, &mut s2, 10_000, &[]).expect("executes");

    // 3. Side-effecting `math.random` in `string.sub` bounds and `//` divisor executes once.
    let rng_parity_src = r#"
return function(buf, max_size)
    if #buf < 8 then return buf end
    local q = 100 // math.random(1, 7)
    local sub_n = #string.sub(buf, -math.random(1, 6), -math.random(1, 3))
    local next_r = math.random(1, 250)
    return string.char(q & 255, sub_n & 255, next_r & 255)
end
"#;
    for seed in 1u64..=32 {
        assert!(diff_lua_tiers(rng_parity_src, b"abcdefghij", 64, seed * 131, 10_000).is_ok());
    }

    // 4. Chained single-return pure local helpers doubling their parameter (`2^22` AST blowup).
    let mut helper_src = String::from("return function(buf, max_size)\n");
    for k in 0..20 {
        helper_src.push_str(&format!("  local function h{k}(x) return (x + {k}) ~ (x + 1) end\n"));
    }
    let mut call = String::from("#buf");
    for k in (0..20).rev() {
        call = format!("h{k}({call})");
    }
    helper_src.push_str(&format!("  return string.char(({call}) & 255)\nend\n"));
    let t3 = std::time::Instant::now();
    let m3 = compile_lua_mutator(&helper_src).expect("chained helpers compile");
    assert!(t3.elapsed().as_millis() < CHAIN_CAP_MS, "chained helpers took {:?}", t3.elapsed());
    let mut b3 = b"xyz".to_vec();
    let mut s3 = 5u64;
    m3.mutate_vec_in_place(&mut b3, 64, &mut s3, 50_000, &[]).expect("executes");
}

#[test]
fn audit_a3_a4_a5_tier_a_caps_ir_widths_and_require_bounds() {
    const BOMB_CAP_MS: u128 = if cfg!(debug_assertions) { 1_000 } else { 150 };
    let _ = compile_lua_tier_a_only("return function(buf) return buf end");

    // A3: Tier-A compile-time `string.rep`, `..`, and `string.format` width caps never OOM compilation.
    for bomb_src in [
        r#"return function(buf) return string.rep("A", 1 << 30) end"#,
        r#"return function(buf) return string.rep("A", 1073741824) end"#,
        r#"return function(buf) return string.rep("ABCD", 20000) end"#,
        r#"return function(buf) return string.format("%999999999d", 7) end"#,
    ] {
        let t0 = std::time::Instant::now();
        if let Ok(m) = compile_lua_tier_a_only(bomb_src) {
            let mut b = b"x".to_vec();
            let mut s = 1u64;
            let _ = m.mutate_vec_in_place(&mut b, 256, &mut s, 500, &[]);
            assert!(b.len() <= 256);
        }
        assert!(t0.elapsed().as_millis() < BOMB_CAP_MS, "bomb compile took {:?}", t0.elapsed());
    }

    // A4: `verify_ir_program` rejects invalid widths and truncated `Const` u32 indices.
    #[cfg(all(feature = "jit", not(target_family = "wasm")))]
    {
        let bad_exprs = [
            MutatorExpr::ReadOrDefault1 {
                offset: Box::new(MutatorExpr::Const(1)),
                width: 5,
                big_endian: false,
                default_val: Box::new(MutatorExpr::Const(0)),
            },
            MutatorExpr::IsInBounds1 { offset: Box::new(MutatorExpr::Const(1)), width: 0 },
            MutatorExpr::SliceBoundIndex1 {
                start: Box::new(MutatorExpr::Const(1)),
                end: Box::new(MutatorExpr::Const(4)),
                rel_offset: Box::new(MutatorExpr::Const(1)),
                width: 9,
            },
            MutatorExpr::DynBytesGetByte1 {
                slot: 0x8000_0000,
                index: Box::new(MutatorExpr::Const(1i64 << 32)),
            },
        ];
        for expr in bad_exprs {
            let mut ir = empty_ir();
            ir.num_vars = 1;
            ir.num_dyn_bytes = 1;
            ir.constants.push(b"ok".to_vec());
            ir.stmts.push(MutatorStmt::AssignVar { var: 0, expr });
            assert!(verify_ir_program(&ir).is_err());
        }
    }

    // A5: `expand_lua_requires` rejects > 256 KiB modules cleanly.
    let mut libs = std::collections::BTreeMap::new();
    libs.insert(String::from("huge_mod"), "local M = {}\n".to_string() + &" --x\n".repeat(60_000));
    let req_src = "local hm = require('huge_mod')\nreturn function(buf) return buf end\n";
    assert!(
        cit_lua::mutator_jit::lua_intrinsics::expand_lua_requires(req_src, None, &libs).is_err()
    );
}

#[test]
fn audit_a10_a12_preamble_aliases_and_deep_nested_captures() {
    // A10: Bidirectional preamble table alias, `cit.pick` on nested table, `error(T)`, standalone `pairs(T)`.
    assert!(script_has_mutable_preamble_state(
        "local a = { 1 }\nlocal b = a\nreturn function(buf) a[1] = 2; return tostring(b[1]) end\n"
    ));
    assert!(script_has_mutable_preamble_state(
        "local T = { { 1 } }\nreturn function(buf) local x = cit.pick(T); x[1] = 9; return buf end\n"
    ));
    assert!(script_has_mutable_preamble_state(
        "local T = { 1 }\nreturn function(buf) local _, e = pcall(function() error(T) end); e[1] = 9; return buf end\n"
    ));
    assert!(script_has_mutable_preamble_state(
        "local T = { 1 }\nreturn function(buf) local _, s = pairs(T); s[1] = 9; return buf end\n"
    ));

    // A12: > 9 nested pattern captures must never corrupt outer capture end spans.
    let hay = b"xyz[HELLO]end";
    let pat = b"%[(((((((((((HELLO)))))))))))%]";
    let (s, e, caps) = lua_str_find_multi(hay, pat, 1, false).expect("deep nested pattern matches");
    assert_eq!((s, e), (4, 10));
    for slot in &caps[..11] {
        assert_eq!(*slot, Some((4, 9)));
    }
    assert!(caps[11..].iter().all(Option::is_none));
}

#[test]
fn audit_compile_cache_entry_and_byte_bounds_evict_stale_mutators() {
    use cit_lua::mutator_jit::{
        compile_lua_mutator, lua_cache_entry_count, lua_cache_evictions, lua_cache_resident_bytes,
        reset_lua_compile_cache,
    };

    reset_lua_compile_cache();
    let pad = "X".repeat(25_000);
    for i in 0..320_usize {
        let src = format!(
            "local K_{i} = \"{pad}_{i}\"\nreturn function(buf)\n    if #buf == 0 then return K_{i} end\n    return buf .. \"{i}\"\nend\n"
        );
        let compiled = compile_lua_mutator(&src).expect("distinct mutator compiles cleanly");
        #[cfg(feature = "jit")]
        assert!(compiled.code_len() > 0);
        #[cfg(not(feature = "jit"))]
        assert_eq!(compiled.execution_mode(), cit_lua::ExecutionMode::Interpreter);
    }
    let entries = lua_cache_entry_count();
    let evictions = lua_cache_evictions();
    let resident_bytes = lua_cache_resident_bytes();
    assert!(
        entries <= 256,
        "expected L2 compile cache to cap resident templates <= 256 (got {entries})"
    );
    assert!(
        evictions >= 64,
        "expected L2 compile cache to evict stale templates under 320-version churn (got {evictions})"
    );
    assert!(
        resident_bytes > 0 && resident_bytes <= 64 * 1024 * 1024,
        "expected L2 compile cache resident footprint in 1..=64 MiB (got {resident_bytes})"
    );
}
