//! Integration tests for `boajit::jit::mutator_jit::jit_profile` (hot-loop micro-benchmarking,
//! Cranelift VCode/CLIF disassembly, runtime helper symbolization, and arena hysteresis).

#![cfg(all(feature = "jit", not(target_family = "wasm")))]

use std::collections::BTreeMap;
use std::time::Duration;

use cit_lua::jit::mutator_jit::general::{GeneralHostArena, MAX_RETAINED_STR_SLOT_CAP};
use cit_lua::lua::{
    profile_and_benchmark_lua_mutator, profile_and_benchmark_lua_mutator_with_libs,
    JitBenchmarkOptions, JitDisasmMode, JitTierKind,
};

#[test]
fn tier_a_in_place_mutator_emits_vcode_fuel_and_fast_hot_loop_stats() {
    let script = r#"
return function(buf, max_size)
    if #buf < 8 then return buf end
    for round = 1, 4 do
        local pos = luafl.rand_below(#buf) + 1
        buf = luafl.xor_u8(buf, pos, round)
    end
    return buf
end
"#;
    let seed = b"RIFF\x24\x00\x00\x00WEBPVP8 \x18\x00\x00\x00";
    let opts = JitBenchmarkOptions {
        iterations: 500,
        max_wall_time: Duration::from_millis(50),
        disasm_mode: JitDisasmMode::Full,
        ..JitBenchmarkOptions::default()
    };

    let report = profile_and_benchmark_lua_mutator(script, seed, &[], &opts)
        .expect("Tier-A script must compile and benchmark cleanly");
    assert_eq!(
        report.tier,
        JitTierKind::TierAUnboxedInPlace,
        "unexpected Tier-A fallback: {:?}",
        report.tier_a_fallback_reason
    );
    assert!(report.tier_a_fallback_reason.is_none());
    assert!(!report.functions.is_empty(), "must capture entry function profile");
    assert!(report.total_instructions > 10, "must count emitted VCode instructions");
    let entry = &report.functions[0];
    let vcode = entry.vcode.as_deref().expect("Full mode must include VCode");
    let clif = entry.clif_ir.as_deref().expect("Full mode must include CLIF IR");
    assert!(vcode.contains("ret"), "VCode must contain x86-64 ret instruction");
    assert!(clif.contains("function u0:"), "CLIF IR must contain function header");

    let bench = report.benchmark.expect("iterations > 0 must run warm benchmark");
    assert_eq!(bench.iterations, 500);
    assert_eq!(bench.mutated_count + bench.skipped_count, 500);
    assert!(bench.p50_ns >= 1 && bench.p95_ns >= bench.p50_ns);
    assert!(bench.mean_fuel_consumed >= 4, "4-iteration loop must record >= 4 fuel used");
    assert_eq!(bench.peak_dyn_strings, 0);
    assert_eq!(bench.peak_dyn_tables, 0);
}

#[test]
fn tier_b_mutator_reports_fallback_reason_symbolized_helpers_and_arena_allocs() {
    let mut libs = BTreeMap::new();
    libs.insert(
        String::from("frame_lib"),
        String::from(
            r#"
local M = {}
M.HEADER_MAGIC = "RIFF"
function M.wrap_parts(tag, body)
    local row = {}
    row[tag] = body
    return M.HEADER_MAGIC .. tag .. row[tag]
end
return M
"#,
        ),
    );
    let script = r#"
local lib = require("frame_lib")
return function(buf, max_size)
    if #buf < 4 then return buf end
    local sub = string.sub(buf, 1, 4)
    return lib.wrap_parts(sub, buf)
end
"#;
    let opts = JitBenchmarkOptions {
        iterations: 200,
        max_wall_time: Duration::from_millis(50),
        disasm_mode: JitDisasmMode::Vcode,
        ..JitBenchmarkOptions::default()
    };

    let report =
        profile_and_benchmark_lua_mutator_with_libs(script, None, &libs, b"abcdefgh", &[], &opts)
            .expect("Tier-B script with library must compile and benchmark cleanly");
    assert_eq!(report.tier, JitTierKind::TierBGeneralArena);
    assert!(
        report.tier_a_fallback_reason.is_some(),
        "Tier-B report must explain why Tier-A unboxed IR declined the script"
    );
    assert!(
        !report.aggregated_helper_calls.is_empty(),
        "Tier-B table/concat mutator must report symbolized runtime helper call-sites"
    );
    let helper_names: Vec<&str> =
        report.aggregated_helper_calls.iter().map(|h| h.symbol_name.as_str()).collect();
    assert!(
        helper_names.iter().any(|n| n.starts_with("jit_gen_")),
        "expected symbolized jit_gen_* helper in {helper_names:?}"
    );
    let all_vcode: String =
        report.functions.iter().filter_map(|f| f.vcode.as_deref()).collect::<Vec<_>>().join("\n");
    assert!(
        all_vcode.contains("; helper: jit_gen_"),
        "annotated VCode must label helper call immediates"
    );

    let bench = report.benchmark.expect("benchmark must be populated");
    assert_eq!(bench.mutated_count, 200);
    assert!(bench.peak_dyn_strings >= 1, "must record dynamic string allocations");
    assert!(bench.peak_dyn_tables >= 1, "must record dynamic table allocations");
}

#[test]
fn arena_trim_uses_hysteresis_without_reallocating_within_two_x_cap() {
    let mut arena = GeneralHostArena::default();
    let consts = vec![b"const0".to_vec()];
    arena.reset_with_constants(1, &consts, 0, 0x1000, &[]);
    let (_, slot) = arena.alloc_empty_str_slot();
    let target_cap = MAX_RETAINED_STR_SLOT_CAP + 4_096;
    slot.reserve_exact(target_cap.saturating_sub(slot.capacity()));
    let ptr_before = slot.as_ptr();
    let cap_before = slot.capacity();
    assert!(cap_before > MAX_RETAINED_STR_SLOT_CAP && cap_before <= MAX_RETAINED_STR_SLOT_CAP * 2);

    arena.reset_with_constants(1, &consts, 0, 0x1000, &[]);
    let after_slot = &arena.strings[arena.const_str_count];
    assert_eq!(
        after_slot.as_ptr(),
        ptr_before,
        "buffer within 2x hysteresis bound must retain its allocation without malloc/free churn"
    );
}

const HOT_KERNELS: &[(&str, &str)] = &[
    (
        "k1_tier_a_fletcher16_256b",
        r#"
return function(buf, max_size)
    if #buf < 256 then return buf end
    local s1 = 0
    local s2 = 0
    for i = 5, 256 do
        s1 = (s1 + string.byte(buf, i)) % 255
        s2 = (s2 + s1) % 255
    end
    buf = cit.patch(buf, 1, cit.pack_u16_le((s2 << 8) | s1))
    return buf
end
"#,
    ),
    (
        "k2_tier_a_charset_simd_scan",
        r#"
return function(buf, max_size)
    if #buf < 256 then return buf end
    local pos = 1
    local hits = 0
    for round = 1, 8 do
        local s, e = string.find(buf, "%d+", pos)
        if not s then break end
        hits = hits + (e - s + 1)
        pos = e + 1
    end
    buf = cit.xor_u8(buf, 1, hits & 0xff)
    return buf
end
"#,
    ),
    (
        "k3_tier_b_prng_loop",
        r#"
local scratch = { 1, 2, 3, 4 }
return function(buf, max_size)
    if #buf < 16 then return buf end
    local acc = 0
    for i = 1, 64 do
        acc = (acc + cit.rand_below(256) + math.random(1, 16)) & 0xffff
    end
    scratch[1] = acc
    return cit.xor_u8(buf, 1, scratch[1] & 0xff)
end
"#,
    ),
    (
        "k4_tier_b_const_str_cmp_and_byte",
        r#"
local TAGS = { "RIFF", "WEBP", "VP8L", "ALPH" }
return function(buf, max_size)
    if #buf < 64 then return buf end
    local score = 0
    for i = 1, 32 do
        local t = TAGS[((i - 1) & 3) + 1]
        if t == "VP8L" or t == "ALPH" then
            score = score + string.byte(buf, i) + #buf
        end
    end
    return cit.xor_u8(buf, 1, score & 0xff)
end
"#,
    ),
    (
        "k5_tier_b_stateful_class_sra",
        r#"
local Span = {}
Span.__index = Span
function Span.len(self)
    return self.hi - self.lo
end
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
    ),
    (
        "k6_tier_b_bitwriter_msb_and_sort",
        r#"
return function(buf, max_size)
    if #buf < 16 then return buf end
    local bw = cit.bw_new("msb")
    local arr = {}
    for i = 1, 48 do
        cit.bw_write(bw, i * 37, 13)
        arr[i] = ((49 - i) * 17) & 0xff
    end
    table.sort(arr)
    local out = cit.bw_finish(bw)
    return cit.xor_u8(buf, 1, (arr[1] + #out) & 0xff)
end
"#,
    ),
];

#[test]
fn benchmark_tier_a_and_tier_b_hot_kernels_summary() {
    let mut seed_buf = Vec::with_capacity(256);
    for i in 0..256u16 {
        seed_buf.push(if i % 16 < 4 { b'0' + (i % 10) as u8 } else { b'a' + (i % 26) as u8 });
    }
    let opts = JitBenchmarkOptions {
        iterations: 2_000,
        max_wall_time: Duration::from_millis(100),
        disasm_mode: JitDisasmMode::SummaryOnly,
        ..JitBenchmarkOptions::default()
    };

    for &(name, src) in HOT_KERNELS {
        let rep = profile_and_benchmark_lua_mutator(src, &seed_buf, &[], &opts)
            .unwrap_or_else(|e| panic!("kernel {name} failed: {e}"));
        let b = rep.benchmark.expect("benchmark stats present");
        let helpers: usize = rep.aggregated_helper_calls.iter().map(|h| h.call_sites).sum();
        println!(
            "CIT_LUA_BENCH {name}: tier={:?} p95={}ns p50={}ns insts={} helper_sites={}",
            rep.tier, b.p95_ns, b.p50_ns, rep.total_instructions, helpers
        );
        assert!(b.p50_ns >= 1);
    }
}

#[test]
fn expand_lua_requires_handles_cyclic_requires_and_first_class_module_alias_value() {
    let mut libs = std::collections::BTreeMap::new();
    libs.insert(
        String::from("lib_a"),
        String::from(
            r#"
local M = {}
local LUT_A = { 10, 20, 30, 40 }
M.MAGIC_A = 7

function M.mix_with_b(b_mod, x)
    return b_mod.encode_leaf(x + M.MAGIC_A + LUT_A[1])
end

function M.entry_from_a(x)
    local lb = require("lib_b") -- cyclic function-scoped require
    return lb.step_b(x)
end

function M.base_a(x)
    return x * 2 + LUT_A[2]
end

return M
"#,
        ),
    );
    libs.insert(
        String::from("lib_b"),
        String::from(
            r#"
local M = {}
local LUT_B = { 3, 5, 7 }
M.MAGIC_B = 11

function M.encode_leaf(v)
    return v + M.MAGIC_B + LUT_B[1]
end

function M.step_b(x)
    local la = require("lib_a")
    return la.base_a(x) + M.MAGIC_B
end

return M
"#,
        ),
    );

    let script = r#"
local la = require("lib_a")
local lb = require("lib_b")

return function(buf, max_size)
    local v1 = la.mix_with_b(lb, #buf)
    local v2 = la.entry_from_a(#buf)
    return string.char(v1 & 0xff, v2 & 0xff) .. buf
end
"#;

    let expanded =
        cit_lua::jit::mutator_jit::lua_intrinsics::expand_lua_requires(script, None, &libs)
            .expect("expand_lua_requires must succeed on cyclic + first-class module aliases");
    assert!(
        !expanded.contains("require("),
        "expanded output must not contain unresolved require calls:\n{expanded}"
    );
    assert_eq!(
        expanded.matches("local LUT_A").count(),
        1,
        "cyclic require must emit LUT_A once, not re-hoist every pass:\n{expanded}"
    );
    assert_eq!(
        expanded.matches("local LUT_B").count(),
        1,
        "cyclic require must emit LUT_B once, not re-hoist every pass:\n{expanded}"
    );

    let compiled = cit_lua::lua::compile_lua(&expanded)
        .expect("expanded cyclic + alias-table script must compile to JIT");
    let mut seed = 42u64;
    let mut out = b"ABCD".to_vec();
    compiled
        .mutate_vec_with_states_in_place(&mut out, 64, &mut seed, 5_000, &[], (None, None))
        .expect("JIT execution must succeed without nil error or fuel timeout");
    assert_eq!(out, vec![35, 39, b'A', b'B', b'C', b'D']);
}

#[test]
fn readonly_nested_tables_scalar_strings_and_preamble_helper_aliases_are_stateless() {
    let mut libs = std::collections::BTreeMap::new();
    libs.insert(
        String::from("lib_a"),
        String::from(
            r#"
local M = {}
local PCT_SIGN = string.char(37)
M.INTRINSIC_PFO = PCT_SIGN .. "Prepare"
local DEFAULT_DML_MAP = {
    ins = { op = "INSERT", cols = { "k", "v" } },
    upd = { op = "UPDATE", cols = { "a", "b" } },
}
local ALPH_SUB = { { 1937, 12 }, { 4089, 12 } }

function M.mix_with_b(b_mod, n)
    local preset = DEFAULT_DML_MAP.ins
    local cols = preset.cols
    local spec = cit.pick(ALPH_SUB)
    local tag = table.concat({ M.INTRINSIC_PFO, ":", preset.op, ":", cols[1] })
    return b_mod.encode_leaf(#tag + spec[2] + n) -- trailing comment on body line
end -- trailing comment on end line

function M.entry_from_a(x)
    local lb = require("lib_b")
    return lb.step_b(x)
end

function M.base_a(x)
    return x + 5
end

return M
"#,
        ),
    );
    libs.insert(
        String::from("lib_b"),
        String::from(
            r#"
local M = {}

function M.encode_leaf(v)
    return v + 3
end

function M.step_b(x)
    local la = require("lib_a")
    return la.base_a(x) + 1
end

return M
"#,
        ),
    );

    let script = r##"
local la = require("lib_a")
local lb = require("lib_b")
local PFO_LOCAL = la.INTRINSIC_PFO

local function build_header(len)
    local pieces = { PFO_LOCAL, "#" }
    local score = la.mix_with_b(lb, len) + la.entry_from_a(len)
    return table.concat(pieces) .. string.char(score & 0x7f)
end -- comment after preamble helper end

return function(buf, max_size)
    return build_header(#buf) .. buf
end
"##;

    let expanded =
        cit_lua::jit::mutator_jit::lua_intrinsics::expand_lua_requires(script, None, &libs)
            .expect("expand_lua_requires must succeed");
    assert!(
        !cit_lua::jit::mutator_jit::script_has_mutable_preamble_state(&expanded),
        "read-only nested constant tables, scalar strings, and alias tables must be stateless:\n{expanded}"
    );

    let compiled = cit_lua::lua::compile_lua(&expanded)
        .expect("expanded script with preamble helper referencing alias table must compile");
    let mut seed = 7u64;
    let mut out = b"XY".to_vec();
    compiled
        .mutate_vec_with_states_in_place(&mut out, 128, &mut seed, 5_000, &[], (None, None))
        .expect("preamble helper referencing synthesized module alias table must not see nil");
    assert!(out.starts_with(b"%Prepare#"), "unexpected output: {out:?}");
}

#[test]
fn mutating_nested_tables_via_local_aliases_or_for_in_is_detected() {
    let mutating_nested = r#"
local DEFAULT_DML_MAP = { ins = { cols = { "k", "v" } } }
return function(buf, _max_size)
    local preset = DEFAULT_DML_MAP.ins
    local cols = preset.cols
    cols[1] = "mutated"
    return buf
end
"#;
    assert!(
        cit_lua::jit::mutator_jit::script_has_mutable_preamble_state(mutating_nested),
        "mutating nested table via 2-hop local alias must be detected"
    );

    // Soundness control 2: mutating through `cit.pick` local alias MUST still be detected.
    let mutating_pick = r#"
local ALPH_SUB = { { 1937, 12 }, { 4089, 12 } }
return function(buf, _max_size)
    local spec = cit.pick(ALPH_SUB)
    spec[1] = 0
    return buf
end
"#;
    assert!(
        cit_lua::jit::mutator_jit::script_has_mutable_preamble_state(mutating_pick),
        "mutating nested table via cit.pick local alias must be detected"
    );

    // Soundness control 3: mutating inside `for _, item in ipairs(local_alias)` MUST be detected.
    let mutating_for_in = r#"
local T = { items = { { 1 } } }
return function(buf, _max_size)
    local list = T.items
    for _, item in ipairs(list) do
        item[1] = 99
    end
    return buf
end
"#;
    assert!(
        cit_lua::jit::mutator_jit::script_has_mutable_preamble_state(mutating_for_in),
        "mutating nested table via ipairs over local alias must be detected"
    );
}
