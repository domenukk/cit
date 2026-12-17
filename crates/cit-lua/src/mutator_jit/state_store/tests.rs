use super::*;
use crate::jit::mutator_jit::{compile_lua_mutator, JitMutationOutcome};

#[test]
fn test_tier_a_cross_call_and_testcase_scalar_state() -> Result<(), Box<dyn std::error::Error>> {
    let script = r#"
            return function(buf, max_size)
                if #buf < 4 then return buf end
                local global_seq = luafl.meta_inc("seq", 1)
                local tc_gen = luafl.tc_get("gen", 10)
                luafl.tc_set("gen", tc_gen + 5)
                buf[1] = (global_seq + tc_gen) & 0xFF
                return buf
            end
        "#;
    let jit = compile_lua_mutator(script)?;
    assert!(jit.uses_cross_call_state());
    assert!(jit.uses_testcase_state());

    let mut meta = JitStateMap::new();
    let mut tc1 = JitStateMap::new();
    let mut tc2 = JitStateMap::new();
    let mut buf1 = b"AAAA".to_vec();
    let mut buf2 = b"BBBB".to_vec();
    let mut seed = 1u64;

    let out1 = jit.mutate_vec_with_states_in_place(
        &mut buf1,
        64,
        &mut seed,
        10_000,
        &[],
        (Some(&mut meta), Some(&mut tc1)),
    )?;
    assert_eq!(out1, JitMutationOutcome::Mutated);
    // global_seq = 1, tc1 gen was 10 (updated to 15) -> buf1[0] = 11
    assert_eq!(buf1[0], 11);
    assert_eq!(meta.get_int(b"seq"), Some(1));
    assert_eq!(tc1.get_int(b"gen"), Some(15));

    let out2 = jit.mutate_vec_with_states_in_place(
        &mut buf2,
        64,
        &mut seed,
        10_000,
        &[],
        (Some(&mut meta), Some(&mut tc2)),
    )?;
    assert_eq!(out2, JitMutationOutcome::Mutated);
    // global_seq = 2, tc2 gen was 10 (updated to 15) -> buf2[0] = 12
    assert_eq!(buf2[0], 12);

    let out3 = jit.mutate_vec_with_states_in_place(
        &mut buf1,
        64,
        &mut seed,
        10_000,
        &[],
        (Some(&mut meta), Some(&mut tc1)),
    )?;
    assert_eq!(out3, JitMutationOutcome::Mutated);
    // global_seq = 3, tc1 gen was 15 (updated to 20) -> buf1[0] = 18
    assert_eq!(buf1[0], 18);
    assert_eq!(meta.get_int(b"seq"), Some(3));
    assert_eq!(tc1.get_int(b"gen"), Some(20));
    Ok(())
}

#[test]
fn test_tier_b_table_state_and_persistent_preamble_upvalues(
) -> Result<(), Box<dyn std::error::Error>> {
    let script = r#"
            local corpus_dict = { "v0" }
            local call_counter = 0
            local function next_var_name()
                call_counter = call_counter + 1
                local name = string.format("v%d", call_counter)
                corpus_dict[#corpus_dict + 1] = name
                return name
            end
            return function(buf, max_size)
                local vname = next_var_name()
                local tc_vars = luafl.tc_get("vars")
                if not tc_vars then
                    tc_vars = {}
                    luafl.tc_set("vars", tc_vars)
                end
                tc_vars[#tc_vars + 1] = vname
                local global_stats = luafl.meta_get("stats")
                if not global_stats then
                    global_stats = { total = 0 }
                    luafl.meta_set("stats", global_stats)
                end
                global_stats.total = global_stats.total + #tc_vars
                return string.format(
                    "%s|tc=%s|dict=%d|tot=%d",
                    buf,
                    table.concat(tc_vars, ","),
                    #corpus_dict,
                    global_stats.total
                )
            end
        "#;
    let jit = compile_lua_mutator(script)?;
    assert!(jit.uses_cross_call_state());
    assert!(jit.uses_testcase_state());
    assert_eq!(jit.num_persistent_upvalues(), 2);

    let mut meta = JitStateMap::new();
    let mut tc_a = JitStateMap::new();
    let mut tc_b = JitStateMap::new();
    let mut seed = 42u64;

    let mut buf_a = b"A".to_vec();
    jit.mutate_vec_with_states_in_place(
        &mut buf_a,
        256,
        &mut seed,
        20_000,
        &[],
        (Some(&mut meta), Some(&mut tc_a)),
    )?;
    assert_eq!(String::from_utf8(buf_a.clone())?, "A|tc=v1|dict=2|tot=1");

    // Simulate fuzzer restart by recompiling a fresh JIT instance and restoring `meta` and `tc_a`
    let respawned_jit = compile_lua_mutator(script)?;
    let mut respawned_meta = meta.clone();
    let mut respawned_tc_a = tc_a.clone();

    let mut buf_b = b"B".to_vec();
    respawned_jit.mutate_vec_with_states_in_place(
        &mut buf_b,
        256,
        &mut seed,
        20_000,
        &[],
        (Some(&mut respawned_meta), Some(&mut tc_b)),
    )?;
    assert_eq!(String::from_utf8(buf_b)?, "B|tc=v2|dict=3|tot=2");

    let mut buf_a2 = b"A2".to_vec();
    respawned_jit.mutate_vec_with_states_in_place(
        &mut buf_a2,
        256,
        &mut seed,
        20_000,
        &[],
        (Some(&mut respawned_meta), Some(&mut respawned_tc_a)),
    )?;
    assert_eq!(String::from_utf8(buf_a2)?, "A2|tc=v1,v3|dict=4|tot=4");
    Ok(())
}

#[test]
fn test_iife_module_constants_survive_alongside_helper_mutated_preamble_tables(
) -> Result<(), Box<dyn std::error::Error>> {
    // 1. Read-only IIFE module passing scalar constants to local helpers stays read-only.
    let readonly_mod = r#"
            local mod = (function()
                local M = {}
                M.ASCII_ZERO = 48
                M.ASCII_NINE = 57
                M.KIND_NUM = "number"
                local function classify(s)
                    local b = string.byte(s, 1)
                    if b >= M.ASCII_ZERO and b <= M.ASCII_NINE then return M.KIND_NUM end
                    return "raw"
                end
                function M.parse(s) return classify(s) end
                return M
            end)()
            local function make_node(body, kind)
                return body .. ":" .. kind
            end
            return function(buf, max_size)
                return make_node(mod.parse(buf), mod.KIND_NUM)
            end
        "#;
    assert!(!script_has_mutable_preamble_state(readonly_mod));
    let ro_jit = compile_lua_mutator(readonly_mod)?;
    let mut ro_meta = JitStateMap::new();
    let mut seed = 1u64;
    for _ in 0..4 {
        let mut b = b"5abc".to_vec();
        ro_jit.mutate_vec_with_states_in_place(
            &mut b,
            128,
            &mut seed,
            20_000,
            &[],
            (Some(&mut ro_meta), None),
        )?;
        assert_eq!(String::from_utf8(b)?, "number:number");
    }

    // 2. Mixed script: helper mutates `hist` table in place AND calls read-only IIFE `mod`.
    let mixed = r#"
            local mod = (function()
                local M = {}
                M.ASCII_ZERO = 48
                local function is_digit(s) return string.byte(s, 1) >= M.ASCII_ZERO end
                function M.tag(s) return is_digit(s) and "D" or "X" end
                return M
            end)()
            local hist = { 0 }
            local function bump(tbl) tbl[1] = tbl[1] + 1 end
            return function(buf, max_size)
                bump(hist)
                return mod.tag(buf) .. "=" .. tostring(hist[1])
            end
        "#;
    let (_, pre, body) = crate::jit::mutator_jit::lua_parser::parse_lua_mutator_chunk_parts(mixed)?;
    let mutated = collect_mutated_preamble_locals(&pre, &body);
    assert!(mutated.contains("hist") && !mutated.contains("mod"));
    let mix_jit = compile_lua_mutator(mixed)?;
    let mut mix_meta = JitStateMap::new();
    for expected in ["D=1", "D=2", "D=3"] {
        let mut b = b"7xyz".to_vec();
        mix_jit.mutate_vec_with_states_in_place(
            &mut b,
            128,
            &mut seed,
            20_000,
            &[],
            (Some(&mut mix_meta), None),
        )?;
        assert_eq!(String::from_utf8(b)?, expected);
    }
    // Respawn on a fresh JIT/arena while preserving `mix_meta` AND `mod.ASCII_ZERO`.
    let respawned = compile_lua_mutator(mixed)?;
    let mut b4 = b"9xyz".to_vec();
    respawned.mutate_vec_with_states_in_place(
        &mut b4,
        128,
        &mut seed,
        20_000,
        &[],
        (Some(&mut mix_meta), None),
    )?;
    assert_eq!(String::from_utf8(b4)?, "D=4");
    Ok(())
}

#[test]
fn test_expanded_module_globals_and_iife_cells_survive_repeated_calls(
) -> Result<(), Box<dyn std::error::Error>> {
    let mut libs = std::collections::BTreeMap::new();
    libs.insert(
        String::from("mp4_box"),
        String::from(
            r#"local M = {}
M.MIN_ATOM = 8
M.TAG_MOOV = "moov"
M.TAGS = { [M.TAG_MOOV] = true }
function M.check(buf)
    if #buf + M.MIN_ATOM < M.MIN_ATOM or not M.TAGS[M.TAG_MOOV] then
        error("corrupted module globals")
    end
    return tostring(M.MIN_ATOM) .. ":" .. M.TAG_MOOV
end
return M
"#,
        ),
    );
    let raw = r##"local mp4 = require("mp4_box")
local iife = (function()
    local K = { STEP = 3 }
    function K.get() return K.STEP end
    return K
end)()
return function(buf, _max_size)
    local n = luafl.meta_inc("calls", 1)
    return mp4.check(buf) .. ":" .. tostring(iife.get()) .. "#" .. tostring(n)
end
"##;
    let expanded =
        crate::jit::mutator_jit::lua_module_loader::expand_lua_requires(raw, None, &libs)?;
    let jit = compile_lua_mutator(&expanded)?;
    let mut meta = JitStateMap::new();
    let mut tc = JitStateMap::new();
    let mut seed = 17u64;
    for call_idx in 1..=5 {
        let mut b = b"abcd".to_vec();
        jit.mutate_vec_with_states_in_place(
            &mut b,
            128,
            &mut seed,
            20_000,
            &[],
            (Some(&mut meta), Some(&mut tc)),
        )?;
        assert_eq!(String::from_utf8(b)?, format!("8:moov:3#{call_idx}"));
    }

    // Runtime writes to a preamble global must not leak across calls.
    let mut_glob = r#"G_INIT = 10
return function(buf, _m)
    G_INIT = G_INIT + 5
    _G.TEMP_FLAG = 99
    return tostring(G_INIT)
end
"#;
    let g_jit = compile_lua_mutator(mut_glob)?;
    for _ in 0..4 {
        let mut b = b"x".to_vec();
        g_jit.mutate_vec_in_place(&mut b, 64, &mut seed, 20_000, &[])?;
        assert_eq!(String::from_utf8(b)?, "15");
    }
    Ok(())
}

#[cfg(all(feature = "jit", not(target_family = "wasm")))]
#[test]
fn test_readonly_require_iife_and_grammar_preamble_caches_zero_dyn_tables(
) -> Result<(), Box<dyn std::error::Error>> {
    use crate::jit::mutator_jit::{
        profile_and_benchmark_lua_mutator_with_libs, JitBenchmarkOptions, JitDisasmMode,
    };

    let mut libs = std::collections::BTreeMap::new();
    libs.insert(
        String::from("vocab_lib"),
        String::from(
            r#"local M = {}
local sbyte = string.byte
M.TAG = "%Opt"
M.LUT = {}
for i = 0, 3 do
    M.LUT[i + 1] = string.char(65 + i)
end
local ping, pong
ping = function(n) if n <= 0 then return M.LUT[1] end return pong(n - 1) end
pong = function(n) return ping(n - 1) end
function M.head_tag(buf)
    if #buf > 0 and sbyte(buf, 1) >= 48 then return M.TAG .. ping(2) end
    return M.TAG
end
return M
"#,
        ),
    );
    let script = r#"local vc = require("vocab_lib")
local ssub = string.sub
local iife = (function()
    local K = {}
    K.SEP = ":"
    function K.join(a, b) return a .. K.SEP .. b end
    return K
end)()
local GRAMMAR = {
    root = {
        { w = 5, vc.TAG, iife.SEP, "end" },
    },
}
return function(buf, max_size)
    if #buf > max_size then return ssub(buf, 1, max_size) end
    local syn = cit.grammar_expand(GRAMMAR, "root", 3)
    return iife.join(vc.head_tag(buf), syn)
end
"#;
    let expanded =
        crate::jit::mutator_jit::lua_module_loader::expand_lua_requires(script, None, &libs)?;
    let (params, pre, body) =
        crate::jit::mutator_jit::lua_parser::parse_lua_mutator_chunk_parts(&expanded)?;
    assert!(collect_mutated_preamble_locals(&pre, &body).is_empty());
    let buf_n = params.first().map_or("buf", String::as_str);
    let max_n = params.get(1).map_or("max_size", String::as_str);
    assert!(
        is_cacheable_readonly_preamble(&pre, buf_n, max_n),
        "expanded read-only require + IIFE + LUT + forward-decl preamble must be cached once"
    );

    let opts = JitBenchmarkOptions {
        iterations: 32,
        max_fuel: 50_000,
        max_size: 4096,
        disasm_mode: JitDisasmMode::SummaryOnly,
        ..JitBenchmarkOptions::default()
    };
    let rep =
        profile_and_benchmark_lua_mutator_with_libs(script, None, &libs, b"9abc", &[], &opts)?;
    let bench = rep.benchmark.ok_or("missing benchmark report")?;
    assert_eq!(bench.mutated_count, 32);
    assert_eq!(
        bench.peak_dyn_tables, 0,
        "warm invocations must reuse cached preamble tables without dynamic table allocations"
    );
    Ok(())
}

#[test]
fn test_readonly_preamble_rejects_callbacks_and_setmetatable() {
    let cases = [
        (
            "gsub_callback",
            r#"local s = string.gsub("abc", ".", function() return tostring(math.random(9)) end)
return function(buf, max_size) return s end"#,
            false,
        ),
        (
            "gsub_table",
            r#"local m = { a = "x" }
local s = string.gsub("abc", ".", m)
return function(buf, max_size) return s end"#,
            false,
        ),
        (
            "gsub_literal",
            r#"local s = string.gsub("abc", "a", "z")
return function(buf, max_size) return s end"#,
            true,
        ),
        (
            "sort_comparator",
            r#"local t = { 3, 1, 2 }
table.sort(t, function(a, b) return math.random() < 0.5 end)
return function(buf, max_size) return tostring(t[1]) end"#,
            false,
        ),
        (
            "sort_default",
            r#"local t = { 3, 1, 2 }
table.sort(t)
return function(buf, max_size) return tostring(t[1]) end"#,
            true,
        ),
        (
            "setmetatable_expr",
            r#"local t = setmetatable({}, { __tostring = function() return tostring(math.random()) end })
local s = tostring(t)
return function(buf, max_size) return s end"#,
            false,
        ),
        (
            "setmetatable_stmt",
            r#"local t = {}
setmetatable(t, { __index = function() return math.random() end })
local x = t.k
return function(buf, max_size) return tostring(x) end"#,
            false,
        ),
    ];
    for (label, src, expected) in cases {
        let (params, pre, _body) =
            crate::jit::mutator_jit::lua_parser::parse_lua_mutator_chunk_parts(src)
                .unwrap_or_else(|e| panic!("{label}: parse failed: {e}"));
        let buf_n = params.first().map_or("buf", String::as_str);
        let max_n = params.get(1).map_or("max_size", String::as_str);
        assert_eq!(
            is_cacheable_readonly_preamble(&pre, buf_n, max_n),
            expected,
            "case {label} mismatch"
        );
    }
}

#[test]
fn test_mutable_preamble_table_preserves_array_closures_and_subtable_overlays(
) -> Result<(), Box<dyn std::error::Error>> {
    let script = r##"
        local function op_a(s) return s .. ":A" end
        local function op_b(s) return s .. ":B" end
        local dispatch = {
            op_a,
            op_b,
            nested = { op_b, op_a },
            hits = 0,
        }
        return function(buf, max_size)
            dispatch.hits = dispatch.hits + 1
            local idx = ((dispatch.hits - 1) % #dispatch) + 1
            local primary = dispatch[idx](buf)
            local secondary = dispatch.nested[idx](primary)
            return secondary .. "#" .. tostring(dispatch.hits)
        end
    "##;
    let jit = compile_lua_mutator(script)?;
    let mut meta = JitStateMap::new();
    let mut seed = 7u64;

    let mut b1 = b"in".to_vec();
    jit.mutate_vec_with_states_in_place(
        &mut b1,
        128,
        &mut seed,
        20_000,
        &[],
        (Some(&mut meta), None),
    )?;
    assert_eq!(String::from_utf8(b1)?, "in:A:B#1");

    let mut b2 = b"in".to_vec();
    jit.mutate_vec_with_states_in_place(
        &mut b2,
        128,
        &mut seed,
        20_000,
        &[],
        (Some(&mut meta), None),
    )?;
    assert_eq!(String::from_utf8(b2)?, "in:B:A#2");

    let respawned = compile_lua_mutator(script)?;
    let mut b3 = b"in".to_vec();
    respawned.mutate_vec_with_states_in_place(
        &mut b3,
        128,
        &mut seed,
        20_000,
        &[],
        (Some(&mut meta), None),
    )?;
    assert_eq!(String::from_utf8(b3)?, "in:A:B#3");
    Ok(())
}

#[test]
fn test_iife_module_calls_and_scalar_list_cloners_do_not_taint_const_tables() {
    let src = r#"
        local jjson = (function()
            local M = {}
            function M.pick_from(tbl)
                return tbl[1]
            end
            function M.mutate_in_place(tbl)
                tbl[1] = 99
            end
            return M
        end)()
        local BOUNDARY_INTS = { 0, 1, -1, 65535 }
        local SEED_FIELDS = { "a", "b", "c" }
        local function copy_str_list(list, extra)
            local out = {}
            for i = 1, #list do out[i] = list[i] end
            if extra then out[#out + 1] = extra end
            return out
        end
        return function(buf, max_size)
            local fields = copy_str_list(SEED_FIELDS, "z")
            local n = jjson.pick_from(BOUNDARY_INTS)
            return fields[1] .. tostring(n)
        end
    "#;
    assert_eq!(
        script_mutated_preamble_locals(src),
        Vec::<String>::new(),
        "Read-only IIFE helper calls and flat-scalar list cloners must not taint BOUNDARY_INTS or SEED_FIELDS"
    );

    let mutating_src = r#"
        local jjson = (function()
            local M = {}
            function M.mutate_in_place(tbl)
                tbl[1] = 99
            end
            return M
        end)()
        local MUT_INTS = { 0, 1 }
        return function(buf, max_size)
            jjson.mutate_in_place(MUT_INTS)
            return tostring(MUT_INTS[1])
        end
    "#;
    assert_eq!(
        script_mutated_preamble_locals(mutating_src),
        vec![String::from("MUT_INTS")],
        "IIFE module helper that actually mutates its table argument must still flag MUT_INTS"
    );

    let nested_escape_src = r#"
        local NESTED = { { 1, 2 } }
        local function copy_list(list)
            local out = {}
            for i = 1, #list do out[i] = list[i] end
            return out
        end
        return function(buf, max_size)
            local aliased = copy_list(NESTED)
            aliased[1][1] = 42
            return tostring(aliased[1][1])
        end
    "#;
    assert_eq!(
        script_mutated_preamble_locals(nested_escape_src),
        vec![String::from("NESTED")],
        "Copying a nested table-of-tables must still mark NESTED as escaped"
    );
}
