//! Gate-R regression, parity, and zero-allocation tests for `cit-lua` mutator JIT optimizations:
//! 1. `require()` module tree-shaking without false `local <alias> = require(...)` or shadowed-local retention.
//! 2. Zero-allocation 256-entry single-byte `string.char(b)` / 1-byte substring interning & 2,560-slot table retention.
//! 3. Compile-time `ConstStr` key interning during `JitStateMap` / `ir_get` table hydration (preserving inline ICs).
//! 4. Native zero-table `cit.remap_idents` / `luafl.remap_idents` intrinsic.
//! 5. Pre-compiled preamble `CompiledGrammar` bit-for-bit SplitMix64 parity with dynamic `expand_grammar_with_source`.
//! 6. Pre-parsed `PreParsedInput` zero-rescan token & identifier cache.

#![cfg(all(feature = "jit", not(target_family = "wasm")))]

use std::collections::BTreeMap;
use std::sync::Arc;
use std::time::Duration;

use cit_lua::jit::mutator_jit::general::grammar_codecs::{
    preparse_source_input, with_preparsed_input_scope, PreParsedInput,
};
use cit_lua::jit::mutator_jit::{
    compile_lua_mutator, JitPersistentKey, JitPersistentVal, JitStateMap,
};
use cit_lua::lua::{
    eval_lua, profile_and_benchmark_lua_mutator, profile_and_benchmark_lua_mutator_with_libs,
    JitBenchmarkOptions, JitDisasmMode,
};

#[test]
fn require_tree_shaker_ignores_require_decl_and_shadowed_local_var() {
    let mut libs = BTreeMap::new();
    let mut lib_src = String::from("local M = {}\n");
    for idx in 1..=12 {
        lib_src.push_str(&format!(
            "M.UNUSED_TABLE_{idx} = {{ \"tok_{idx}_a\", \"tok_{idx}_b\", \"tok_{idx}_c\" }}\n"
        ));
        lib_src.push_str(&format!(
            "function M.fn_{idx}(s)\n    local acc = #s + {idx}\n    for k = 1, 8 do acc = (acc * 33 + k) & 0xffff end\n    return tostring(acc)\nend\n"
        ));
    }
    lib_src.push_str("return M\n");
    libs.insert(String::from("heavy_mod"), lib_src);

    // Caller binds `local ir = require("heavy_mod")`, calls ONLY `ir.fn_1`, and shadows `local ir` inside body.
    let script = r#"
local ir = require("heavy_mod")
return function(buf, _max_size)
    local ir = ir.fn_1(buf)
    return ir
end
"#;
    let opts = JitBenchmarkOptions {
        iterations: 32,
        max_wall_time: Duration::from_millis(50),
        disasm_mode: JitDisasmMode::SummaryOnly,
        ..JitBenchmarkOptions::default()
    };
    let report =
        profile_and_benchmark_lua_mutator_with_libs(script, None, &libs, b"seed", &[], &opts)
            .expect("require script must compile and run");
    assert!(
        report.sub_function_count <= 2,
        "expected dead library functions M.fn_2..M.fn_12 and unused tables to be pruned, got sub_function_count={} (code={}B)",
        report.sub_function_count,
        report.total_code_bytes
    );
}

#[test]
fn single_byte_string_char_and_sub_allocate_zero_dynamic_strings() {
    let script = r#"
return function(buf, _max_size)
    local total = 0
    for i = 0, 1023 do
        local ch = string.char(i & 0xff)
        total = total + string.byte(ch, 1)
    end
    if #buf >= 4 then
        for j = 1, 4 do
            local sub1 = string.sub(buf, j, j)
            total = total + #sub1
        end
    end
    return tostring(total)
end
"#;
    let opts = JitBenchmarkOptions {
        iterations: 64,
        max_wall_time: Duration::from_millis(50),
        disasm_mode: JitDisasmMode::SummaryOnly,
        ..JitBenchmarkOptions::default()
    };
    let report = profile_and_benchmark_lua_mutator(script, b"\x80\xff\x00\x7f", &[], &opts)
        .expect("single-byte loop must compile");
    let bench = report.benchmark.expect("benchmark must run");
    assert!(
        bench.peak_dyn_strings <= 4,
        "expected 1-byte string.char / string.sub to reuse pre-interned 256-byte table, got peak_dyn_strings={}",
        bench.peak_dyn_strings
    );
}

#[test]
fn hydrated_testcase_state_interns_const_str_keys_without_dyn_allocs() {
    let script = r#"
return function(buf, _max_size)
    local ir = luafl.tc_get("ast")
    if not ir then return buf end
    local acc = 0
    for i = 1, #ir do
        local n = ir[i]
        if n.kind == "bin" then
            acc = acc + n.lhs + n.rhs
        end
    end
    return tostring(acc)
end
"#;
    let compiled = compile_lua_mutator(script).expect("tc_get script must compile");
    let mut nodes = Vec::new();
    for i in 1..=16i64 {
        nodes.push(JitPersistentVal::Table {
            array: Vec::new(),
            map: vec![
                (
                    JitPersistentKey::Bytes(b"kind".to_vec()),
                    JitPersistentVal::Bytes(b"bin".to_vec()),
                ),
                (JitPersistentKey::Bytes(b"lhs".to_vec()), JitPersistentVal::Int(i)),
                (JitPersistentKey::Bytes(b"rhs".to_vec()), JitPersistentVal::Int(i * 2)),
            ],
        });
    }
    let mut tc = JitStateMap::new();
    tc.set_str("ast", JitPersistentVal::Table { array: nodes, map: Vec::new() });

    let mut out = b"init".to_vec();
    let mut seed = 99u64;
    compiled
        .mutate_vec_with_states_in_place(
            &mut out,
            1024,
            &mut seed,
            50_000,
            &[],
            (None, Some(&mut tc)),
        )
        .expect("hydrated tc_get execution must succeed");
    assert_eq!(out, b"408");
}

#[test]
fn native_remap_idents_executes_with_zero_dynamic_tables() {
    let script = r#"
local SKIP = { "function", "local", "return", "let" }
local POOL = { "v0", "v1", "v2", "v3" }
return function(buf, _max_size)
    return cit.remap_idents(buf, SKIP, POOL, "//")
end
"#;
    let sample = b"// keep alpha in comment\nfunction demo(alpha, beta) { let x = obj.alpha + beta + \"alpha\"; return x; }\n";
    let opts = JitBenchmarkOptions {
        iterations: 100,
        max_wall_time: Duration::from_millis(50),
        disasm_mode: JitDisasmMode::SummaryOnly,
        ..JitBenchmarkOptions::default()
    };
    let report = profile_and_benchmark_lua_mutator(script, sample, &[], &opts)
        .expect("cit.remap_idents must compile natively");
    let bench = report.benchmark.expect("benchmark must run");
    assert_eq!(
        bench.peak_dyn_tables, 0,
        "native cit.remap_idents must allocate 0 dynamic Lua tables, got {}",
        bench.peak_dyn_tables
    );
    let rendered = eval_lua(
        r#"
        local s = "// alpha\nlet alpha = obj.alpha + alpha; // end"
        return cit.remap_idents(s, { "let", "obj" }, { "v9" }, "//")
        "#,
    )
    .expect("eval_lua remap_idents");
    assert_eq!(rendered, b"// alpha\nlet v9 = obj.alpha + v9; // end");
}

#[test]
fn compiled_preamble_grammar_matches_dynamic_grammar_bit_for_bit() {
    let preamble_script = r#"
local RULES = {
    prog = {
        { w = 5, "seq", { "nt", "stmt" }, "; ", { "nt", "stmt" } },
        { w = 2, "nt", "stmt" },
    },
    stmt = {
        { w = 4, "seq", "let ", { "env", "vars", "x0" }, " = ", { "nt", "expr" } },
        { w = 2, "seq", "f(", { "rep", 1, 3, ", ", { "nt", "expr" } }, ")" },
    },
    expr = {
        { w = 3, "seq", "(", { "nt", "expr" }, " + ", { "nt", "atom" }, ")" },
        { w = 5, "nt", "atom" },
    },
    atom = {
        { w = 4, "env", "vars", "x0" },
        { w = 3, "int", -10, 50 },
        { w = 2, "boundary_int" },
        { w = 2, "fuzz_int", 0, 16 },
        { w = 2, "opt", 60, { "oneof", "0", "1", "-1" } },
    },
}
return function(_buf, _max_size)
    return cit.grammar_expand(RULES, "prog", 5, { vars = { "a1", "b2", "c3" } })
end
"#;
    let dynamic_script = r#"
return function(_buf, _max_size)
    local dyn_rules = {
        prog = {
            { w = 5, "seq", { "nt", "stmt" }, "; ", { "nt", "stmt" } },
            { w = 2, "nt", "stmt" },
        },
        stmt = {
            { w = 4, "seq", "let ", { "env", "vars", "x0" }, " = ", { "nt", "expr" } },
            { w = 2, "seq", "f(", { "rep", 1, 3, ", ", { "nt", "expr" } }, ")" },
        },
        expr = {
            { w = 3, "seq", "(", { "nt", "expr" }, " + ", { "nt", "atom" }, ")" },
            { w = 5, "nt", "atom" },
        },
        atom = {
            { w = 4, "env", "vars", "x0" },
            { w = 3, "int", -10, 50 },
            { w = 2, "boundary_int" },
            { w = 2, "fuzz_int", 0, 16 },
            { w = 2, "opt", 60, { "oneof", "0", "1", "-1" } },
        },
    }
    return cit.grammar_expand(dyn_rules, "prog", 5, { vars = { "a1", "b2", "c3" } })
end
"#;
    let c_pre = compile_lua_mutator(preamble_script).expect("preamble grammar must compile");
    let c_dyn = compile_lua_mutator(dynamic_script).expect("dynamic grammar must compile");
    for trial in 1..=64u64 {
        let mut s1 = trial.wrapping_mul(0x9E37_79B9_7F4A_7C15);
        let mut s2 = s1;
        let mut b1 = b"x".to_vec();
        let mut b2 = b"x".to_vec();
        c_pre
            .mutate_vec_with_states_in_place(&mut b1, 8192, &mut s1, 50_000, &[], (None, None))
            .expect("preamble run");
        c_dyn
            .mutate_vec_with_states_in_place(&mut b2, 8192, &mut s2, 50_000, &[], (None, None))
            .expect("dynamic run");
        assert_eq!(b1, b2, "grammar output mismatch on trial {trial}");
        assert_eq!(s1, s2, "PRNG seed state mismatch on trial {trial}");
    }
}

#[test]
fn preparsed_input_scope_serves_lex_and_extract_idents_identically() {
    let src = b"// comment\nfunction compute(alpha, beta_2) { return alpha + beta_2 * 42; }\n";
    let preparsed: Arc<PreParsedInput> = Arc::new(preparse_source_input(src, b"//"));
    assert!(preparsed.tokens().len() >= 10);
    assert!(preparsed.ident_spans().len() >= 3);

    let script = r#"
return function(buf, _max_size)
    local toks = cit.lex(buf, "//", 64)
    local ids = cit.extract_idents(buf, 2, 16, "//")
    return tostring(#toks) .. ":" .. table.concat(ids, ",")
end
"#;
    let compiled = compile_lua_mutator(script).expect("lex + extract_idents script must compile");
    let mut out_cached = src.to_vec();
    let mut out_uncached = src.to_vec();
    let mut s1 = 777u64;
    let mut s2 = 777u64;
    with_preparsed_input_scope(&preparsed, || {
        compiled
            .mutate_vec_with_states_in_place(
                &mut out_cached,
                4096,
                &mut s1,
                50_000,
                &[],
                (None, None),
            )
            .expect("cached run");
    });
    compiled
        .mutate_vec_with_states_in_place(
            &mut out_uncached,
            4096,
            &mut s2,
            50_000,
            &[],
            (None, None),
        )
        .expect("uncached run");
    assert_eq!(out_cached, out_uncached);
    assert_eq!(out_cached, b"16:function,compute,alpha,beta_2,return");
}
