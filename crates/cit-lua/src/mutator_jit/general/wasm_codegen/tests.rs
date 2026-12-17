//! Offline WebAssembly 2.0 module validation (`wasm-tools validate`) for both Tier-A and Tier-B
//! `cit-lua` Wasm JIT compilers, plus differential parity tests comparing the portable IR
//! interpreter fallback (`general::interp`) against native Cranelift execution.

use std::io::Write;
use std::process::{Command, Stdio};

use super::build_general_wasm_module;
use crate::lua::compile_lua;
use crate::mutator_jit::general::lower::lower_general_lua_program_with_preamble;
use crate::mutator_jit::general::opt::optimize_general_program;
use crate::mutator_jit::lua_lower::LuaMutatorLowerer;
use crate::mutator_jit::lua_parser::parse_lua_mutator_chunk_parts;
use crate::mutator_jit::wasm_tier_a::build_tier_a_wasm_module;
use crate::mutator_jit::{CompiledJitMutator, JitMutationOutcome, JitMutatorError};

fn assert_valid_wasm_bytes(label: &str, bytes: &[u8]) {
    assert!(bytes.starts_with(b"\0asm\x01\0\0\0"), "{label}: invalid wasm header");
    let Ok(mut child) = Command::new("wasm-tools")
        .args(["validate", "-"])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
    else {
        return;
    };
    if let Some(mut stdin) = child.stdin.take() {
        stdin.write_all(bytes).expect("write wasm bytes to wasm-tools");
    }
    let out = child.wait_with_output().expect("wait for wasm-tools");
    assert!(
        out.status.success(),
        "{label}: wasm-tools validate failed:\n{}",
        String::from_utf8_lossy(&out.stderr)
    );
}

fn compile_tier_b_interp(src: &str) -> CompiledJitMutator {
    let (params, pre_stmts, body) = parse_lua_mutator_chunk_parts(src).expect("parse lua");
    let mut ir =
        lower_general_lua_program_with_preamble(&params, &pre_stmts, &body).expect("lower tier-b");
    optimize_general_program(&mut ir);
    CompiledJitMutator::from_general_interpreted(ir)
}

#[test]
fn tier_a_wasm_modules_pass_wasm_tools_validate() {
    let scripts = [
        (
            "xor_loop",
            r#"
            return function(buf, max_size)
                local n = #buf
                for i = 1, n do
                    local b = buf[i]
                    buf[i] = (b ~ 0x5A) & 0xFF
                end
                return buf
            end
            "#,
        ),
        (
            "prng_and_crc32",
            r#"
            return function(buf, max_size)
                local n = #buf
                if n < 4 then return buf end
                local c = cit.crc32(buf, 1, n)
                local idx = math.random(1, n)
                buf[idx] = (c & 0xFF)
                return buf
            end
            "#,
        ),
        (
            "while_and_repeat",
            r#"
            return function(buf, max_size)
                local i = 1
                while i <= #buf do
                    buf[i] = (buf[i] + i) & 0xFF
                    if i >= 8 then break end
                    i = i + 1
                end
                repeat
                    i = i - 1
                until i <= 0
                return buf
            end
            "#,
        ),
        (
            "for_maxinteger_and_neg_step",
            r#"
            return function(buf, max_size)
                if #buf < 4 then return buf end
                local hits = 0
                for i = math.maxinteger, math.maxinteger, 1 do
                    hits = hits + 1
                end
                for j = 4, 1, -2 do
                    buf[j] = (buf[j] ~ hits) & 0xFF
                end
                return buf
            end
            "#,
        ),
    ];

    for (name, src) in scripts {
        let (params, pre, body) = parse_lua_mutator_chunk_parts(src).expect("parse");
        let mut all = pre;
        all.extend(body);
        let ir = LuaMutatorLowerer::lower_program(&params, &all).expect("lower tier-a");
        let built = build_tier_a_wasm_module(&ir)
            .unwrap_or_else(|e| panic!("{name}: emit tier-a wasm failed ({e}): {ir:?}"));
        assert_eq!(built.exports.len(), 1);
        assert_eq!(built.exports[0].name, "main");
        if name == "xor_loop" || name == "while_and_repeat" || name == "for_maxinteger_and_neg_step"
        {
            assert!(
                built.helpers.is_empty(),
                "{name}: expected lazy helper import elimination, got {:?}",
                built.helpers
            );
        } else if name == "prng_and_crc32" {
            assert_eq!(built.helpers.len(), 1);
            assert_eq!(built.helpers[0].name, "h_crc32");
        }
        assert_valid_wasm_bytes(name, &built.wasm_bytes);
    }
}

const TIER_B_WASM_SCRIPTS: &[(&str, &str)] = &[
    (
        "closures_and_upvalues",
        r#"
        local function make_adder(base)
            local acc = base
            return function(x)
                acc = acc + x
                return acc
            end
        end
        return function(buf, max_size)
            local f = make_adder(10)
            local a = f(5)
            local b = f(7)
            return tostring(a) .. ":" .. tostring(b)
        end
        "#,
    ),
    (
        "tables_metatables_and_close",
        r#"
        return function(buf, max_size)
            local closed = 0
            local function run()
                local res <close> = setmetatable({}, {
                    __close = function() closed = closed + 1 end
                })
                local t = { 10, 20, 30, name = "ok" }
                local sum = 0
                for i, v in ipairs(t) do sum = sum + i * v end
                for k, v in pairs(t) do
                    if k == "name" then sum = sum + #v end
                end
                return sum
            end
            local s = run()
            return tostring(s) .. ":" .. tostring(closed)
        end
        "#,
    ),
    (
        "float_for_pcall_varargs_multiret",
        r#"
        local function multi(a, ...)
            local t = { a, ... }
            return #t, t[1], t[#t]
        end
        return function(buf, max_size)
            local acc = 0.0
            for x = 0.5, 2.5, 0.5 do
                acc = acc + x
            end
            local ok, err = pcall(function() error("boom") end)
            local n, first, last = multi(1, 2, 3, 4)
            return tostring(acc) .. "|" .. tostring(ok) .. "|" .. tostring(n + first + last)
        end
        "#,
    ),
    (
        "goto_and_labels_cfg_br_table",
        r#"
        return function(buf, max_size)
            local i = 0
            local acc = 0
            ::top::
            i = i + 1
            if i == 3 then goto skip end
            acc = acc + i
            ::skip::
            if i < 6 then goto top end
            return tostring(acc)
        end
        "#,
    ),
    (
        "bitwise_and_floordiv",
        r#"
        return function(buf, max_size)
            local a = -7 // 2
            local b = (-7) % 3
            local c = (0xF0 & 0x3C) | (1 << 5) ~ 3
            return tostring(a) .. "," .. tostring(b) .. "," .. tostring(c)
        end
        "#,
    ),
    (
        "hoisted_dense_table_loops_f64_and_i64",
        r#"
        local function run_kernels(n)
            local a, b, t = {}, {}, {}
            for i = 1, n do
                a[i] = i * 0.25
                b[i] = (n - i) * 0.5
                t[i] = (i * 17 + 31) % 256
            end
            local sum = 0.0
            local chk = 0
            for i = 1, n do
                sum = sum + a[i] * b[i]
            end
            for i = 1, n do
                local v = (t[i] + 90) % 256
                t[i] = v
                chk = (chk + v) % 1000000007
            end
            return tostring(math.floor(sum)) .. ":" .. tostring(chk)
        end
        return function(buf, max_size)
            return run_kernels(32)
        end
        "#,
    ),
];

#[test]
fn tier_b_wasm_modules_pass_wasm_tools_validate() {
    for &(name, src) in TIER_B_WASM_SCRIPTS {
        let (params, pre, body) = parse_lua_mutator_chunk_parts(src).expect("parse");
        let mut ir =
            lower_general_lua_program_with_preamble(&params, &pre, &body).expect("lower tier-b");
        optimize_general_program(&mut ir);
        let (built, active_subs) =
            build_general_wasm_module(&ir, true).expect("emit tier-b wasm module");
        assert!(!built.is_empty());
        assert_eq!(built.exports[0].name, "main");
        assert_eq!(built.exports.len(), 1 + active_subs.len());
        assert_valid_wasm_bytes(name, &built.wasm_bytes);
    }
}

const PARITY_CASES: &[(&str, &str, &[u8])] = &[
    (
        "arith_bitwise_cmp",
        r#"
        return function(buf, max_size)
            local a = (-17 // 5) + (17 % 5) + ((0xAB & 0x0F) << 2)
            local b = (3.5 * 2.0) - 1.5
            local c = (a < 100 and b >= 5.5) and "yes" or "no"
            return tostring(a) .. "|" .. tostring(b) .. "|" .. c
        end
        "#,
        b"42|5.5|yes",
    ),
    (
        "closures_recursion_upvalues",
        r#"
        local function fact(n)
            if n <= 1 then return 1 end
            return n * fact(n - 1)
        end
        local function counter(start)
            local v = start
            return function(d)
                v = v + d
                return v
            end
        end
        return function(buf, max_size)
            local c = counter(100)
            return tostring(fact(7)) .. ":" .. tostring(c(5)) .. ":" .. tostring(c(9))
        end
        "#,
        b"5040:105:114",
    ),
    (
        "tables_metatables_close_pcall",
        r#"
        return function(buf, max_size)
            local closed = 0
            local mt = {
                __add = function(a, b) return { v = a.v + b.v } end,
                __index = { bias = 7 },
            }
            local a = setmetatable({ v = 10 }, mt)
            local b = setmetatable({ v = 25 }, mt)
            local sum = (a + b).v + a.bias
            local function scoped()
                local guard <close> = setmetatable({}, {
                    __close = function() closed = closed + 1 end
                })
                return sum * 2
            end
            local ok, _ = pcall(function() error("fail") end)
            local out = scoped()
            return tostring(out) .. ":" .. tostring(closed) .. ":" .. tostring(ok)
        end
        "#,
        b"84:1:false",
    ),
    (
        "for_loops_varargs_multiret",
        r#"
        local function sum5(a, b, c, d, e)
            return a + b * 2 + c * 3 + d * 4 + e * 5
        end
        local function pack_sum(first, ...)
            local t = { first, ... }
            local s = 0
            for _, v in ipairs(t) do s = s + v end
            return s, #t, t[2]
        end
        return function(buf, max_size)
            local fs = 0.0
            for x = 1.0, 3.0, 0.5 do fs = fs + x end
            local s, n, second = pack_sum(3, 5, 7, 11)
            local s5 = sum5(1, 2, 3, 4, 5)
            return tostring(s) .. "/" .. tostring(n) .. "/" .. tostring(second) .. "/" .. tostring(fs) .. "/" .. tostring(s5)
        end
        "#,
        b"26/4/5/10.0/55",
    ),
    (
        "goto_label_loop",
        r#"
        return function(buf, max_size)
            local i = 0
            local total = 0
            ::loop::
            i = i + 1
            if i == 4 then goto next_iter end
            total = total + i * i
            ::next_iter::
            if i < 7 then goto loop end
            return tostring(total)
        end
        "#,
        b"124",
    ),
    (
        "for_range_goto_continue_and_exit",
        r#"
        return function(buf, max_size)
            local sum = 0
            for i = 1, 20 do
                if i % 2 == 0 then goto skip end
                if i > 11 then goto done end
                sum = sum + i
                ::skip::
            end
            ::done::
            return tostring(sum)
        end
        "#,
        b"36",
    ),
    (
        "inline_unary_shifts_and_pure_loop_fuel",
        r#"
        return function(buf, max_size)
            local acc = 0
            for i = 1, 50 do
                local neg = -i
                local inv = (~i) & 0xFF
                local s1 = (i << 2) + (i >> 1)
                local s2 = (16 << -2) + (4 >> -1) + (1 << 64) + (1 >> 64)
                acc = acc + (neg + inv + s1 + s2)
            end
            local edge = 0x7FFE000000000001 + 1
            return tostring(acc) .. "|" .. tostring(edge - 0x7FFE000000000000)
        end
        "#,
        b"16525|2",
    ),
    (
        "nan_boxing_floats_div_and_int48_edges",
        r#"
        return function(buf, max_size)
            local f = 0.0
            for i = 1, 200 do
                f = f + 0.1
            end
            local q = 9 / 4
            local neg_f = -q
            local max48 = (1 << 47) - 1
            local min48 = -(1 << 47)
            local ov = max48 + 1
            assert(ov == (-min48) and (~min48) == max48)
            assert((1.0 == 1) and (-0.0 == 0) and (0.0 / 0.0 ~= 0.0 / 0.0))
            local t = { [1] = "ok" }
            assert(t[1.0] == "ok")
            return string.format("%.1f|%.2f|%d", f, neg_f, ov - max48)
        end
        "#,
        b"20.0|-2.25|1",
    ),
];

#[test]
fn tier_b_for_goto_and_shifts_pass_wasm_tools_validate() {
    for &(name, src, _) in PARITY_CASES {
        let (params, pre, body) = parse_lua_mutator_chunk_parts(src).expect("parse");
        let mut ir =
            lower_general_lua_program_with_preamble(&params, &pre, &body).expect("lower tier-b");
        optimize_general_program(&mut ir);
        let (built, _) = build_general_wasm_module(&ir, true).expect("emit tier-b wasm");
        assert_valid_wasm_bytes(name, &built.wasm_bytes);
    }
}

#[test]
fn tier_b_interpreter_matches_native_cranelift_parity() {
    for &(name, src, expected) in PARITY_CASES {
        let native = compile_lua(src).expect("compile native");
        let interp = compile_tier_b_interp(src);

        let mut buf_native = b"hello world".to_vec();
        let mut buf_interp = b"hello world".to_vec();
        let (mut seed_native, mut seed_interp) = (42u64, 42u64);

        let res_native =
            native.mutate_vec_in_place(&mut buf_native, 4096, &mut seed_native, 100_000, &[]);
        let res_interp =
            interp.mutate_vec_in_place(&mut buf_interp, 4096, &mut seed_interp, 100_000, &[]);

        assert_eq!(res_native.expect("native ok"), JitMutationOutcome::Mutated, "{name}: native");
        assert_eq!(res_interp.expect("interp ok"), JitMutationOutcome::Mutated, "{name}: interp");
        assert_eq!(buf_native.as_slice(), expected, "{name}: native expected");
        assert_eq!(buf_interp.as_slice(), expected, "{name}: interp expected");
        assert_eq!(seed_native, seed_interp, "{name}: seed");
    }
}

#[test]
fn tier_b_interpreter_enforces_fuel_timeout() {
    let inf = r#"
        return function(buf, max_size)
            local x = 0
            while true do x = x + 1 end
            return tostring(x)
        end
    "#;
    let interp_inf = compile_tier_b_interp(inf);
    let mut buf = b"abc".to_vec();
    let mut seed = 1u64;
    let out = interp_inf.mutate_vec_in_place(&mut buf, 1024, &mut seed, 250, &[]);
    assert_eq!(out, Err(JitMutatorError::Timeout { max_fuel: 250 }));
}

#[test]
fn tier_b_wasm_wave_c1_tail_call_zero_return_and_for_in_validate() {
    let src = r##"
        return function(buf, max_size)
            local function empty() end
            local function ret0() return end
            local function down(n)
                if n == 0 then return 42 end
                return down(n - 1)
            end
            local function many(n, a, b, c, d)
                if n == 0 then return a + b + c + d end
                return many(n - 1, a + 1, b, c, d)
            end
            local t = { k = 1, m = 2 }
            local acc = 0
            for _, v in pairs(t) do
                acc = acc + v
            end
            local z = select("#", empty()) + select("#", ret0())
            return tostring(down(10) + many(5, 1, 2, 3, 4) + acc + z)
        end
    "##;
    let (params, pre_stmts, body) = parse_lua_mutator_chunk_parts(src).expect("parse");
    let mut ir =
        lower_general_lua_program_with_preamble(&params, &pre_stmts, &body).expect("lower");
    optimize_general_program(&mut ir);
    let (built, _) = build_general_wasm_module(&ir, true).expect("emit wave c1 wasm module");
    assert_valid_wasm_bytes("wave_c1_tail_call_zero_return", &built.wasm_bytes);
}

#[test]
fn tier_b_wasm_wave_c2_tbc_for_in_closer_line_and_stdlib_validate() {
    let src = r##"
        local function make_it()
            local cl = setmetatable({}, { __close = function() end })
            return function(s, c)
                c = c + 1
                if c <= s then return c, c * 2 end
            end, 3, 0, cl
        end
        local function run()
            local r <close> = setmetatable({}, { __close = function() end })
            local sum = 0
            for k, v in make_it() do
                sum = sum + k + v
            end
            warn("ok")
            local _ = collectgarbage("count")
            local _ = os.date("!%Y", 0)
            local _ = debug.getinfo(1, "Sl")
            return sum, os.clock()
        end
        return run()
    "##;
    let stmts =
        crate::jit::mutator_jit::lua_parser::parse_lua_chunk_stmts_lined(src).expect("parse lined");
    let mut ir = crate::jit::mutator_jit::general::lower::lower_general_lua_program_with_options(
        &[],
        &[],
        &stmts,
        None,
        false,
    )
    .expect("lower wave c2 vm");
    optimize_general_program(&mut ir);
    let (built, _) = build_general_wasm_module(&ir, true).expect("emit wave c2 wasm module");
    assert_valid_wasm_bytes("wave_c2_tbc_line_stdlib", &built.wasm_bytes);

    let gc_src = r##"
        local function gc_stress(s, proxy, f)
            local tbl = { a = s .. "!", [s .. "k"] = proxy.v }
            tbl[s .. "2"] = f(s .. "x", proxy.y, 1, 2, 3)
            for i = ("1" .. "0"), (collectgarbage("collect") and 12) do
                tbl[i] = i
            end
            return tbl.a, (collectgarbage("collect") and 7)
        end
        return gc_stress("hi", { v = 1, y = 2 }, function(a, b) return a .. tostring(b) end)
    "##;
    let gc_stmts = crate::jit::mutator_jit::lua_parser::parse_lua_chunk_stmts_lined(gc_src)
        .expect("parse gc_src");
    let mut gc_ir =
        crate::jit::mutator_jit::general::lower::lower_general_lua_program_with_options(
            &[],
            &[],
            &gc_stmts,
            None,
            false,
        )
        .expect("lower gc_src");
    optimize_general_program(&mut gc_ir);
    let (gc_built, _) = build_general_wasm_module(&gc_ir, true).expect("emit gc_src wasm module");
    assert_valid_wasm_bytes("gc_roots_and_temps", &gc_built.wasm_bytes);
}

#[test]
fn tier_b_wasm_dense_loop_scaled_float_and_tag_guard() {
    use crate::jit::mutator_jit::general::GeneralStmt;

    let src = r#"
        local function scaled_kernels(n)
            local a = {}
            for i = 1, n do a[i] = i * 0.25 end
            local s = 0.0
            for i = 1, n do
                s = s + a[i] * 0.5
            end
            return tostring(s)
        end
        return function(buf, max_size)
            return scaled_kernels(16)
        end
    "#;
    let (params, pre, body) = parse_lua_mutator_chunk_parts(src).expect("parse scaled_kernels");
    let mut ir = lower_general_lua_program_with_preamble(&params, &pre, &body).expect("lower");
    optimize_general_program(&mut ir);
    let has_fill_reserve = ir.sub_funcs.iter().any(|sf| {
        sf.stmts.iter().any(|st| {
            matches!(
                st,
                GeneralStmt::ForRange { loop_var, body, .. }
                    if super::table_loops::for_range_uses_table_reserve_helper(*loop_var, body)
            )
        })
    });
    let has_scaled_plan = ir.sub_funcs.iter().any(|sf| {
        sf.stmts.iter().any(|st| {
            matches!(
                st,
                GeneralStmt::ForRange { loop_var, body, .. }
                    if !super::table_loops::for_range_uses_table_reserve_helper(*loop_var, body)
                        && crate::jit::mutator_jit::general::dense_table_analysis::analyze_dense_table_loop(
                            &[],
                            &[],
                            *loop_var,
                            body,
                        )
                        .is_some_and(|p| !p.live_in_vars.is_empty())
            )
        })
    });
    assert!(has_fill_reserve, "float fill loop must mark TableReserveNilArray helper");
    assert!(
        has_scaled_plan,
        "scaled float-literal reduction must specialize in Wasm dense analysis"
    );
    let (built, _) = build_general_wasm_module(&ir, true).expect("emit scaled_kernels wasm");
    assert_valid_wasm_bytes("scaled_kernels", &built.wasm_bytes);
    if let Ok(mut child) = Command::new("wasm-tools")
        .args(["print", "-"])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
    {
        if let Some(mut stdin) = child.stdin.take() {
            let _ = stdin.write_all(&built.wasm_bytes);
        }
        if let Ok(out) = child.wait_with_output() {
            if out.status.success() {
                let wat = String::from_utf8_lossy(&out.stdout);
                assert!(
                    !wat.contains("-458747"),
                    "Wasm dense table tag check must not compare unsigned shr_u against TABLE_TAG_HI_S"
                );
            }
        }
    }
}

#[test]
fn tier_b_wasm_dense_loop_exotic_nan_canonicalization() {
    use crate::jit::mutator_jit::general::{GeneralExpr, GeneralStmt};

    fn rewrite_floats(expr: &mut GeneralExpr, pos: u64, neg: u64) -> usize {
        match expr {
            GeneralExpr::FloatBits(b) if *b == 1.25f64.to_bits() => {
                *b = pos;
                1
            }
            GeneralExpr::FloatBits(b) if *b == 2.75f64.to_bits() => {
                *b = neg;
                1
            }
            GeneralExpr::SingleVal(inner) | GeneralExpr::Unary { expr: inner, .. } => {
                rewrite_floats(inner, pos, neg)
            }
            GeneralExpr::Binary { lhs, rhs, .. } => {
                rewrite_floats(lhs, pos, neg) + rewrite_floats(rhs, pos, neg)
            }
            _ => 0,
        }
    }

    let exotic_src = r#"
        return function(buf, max_size)
            local a = {}
            local s = 0.0
            for i = 1, 8 do
                a[i] = 1.25
                s = s + 2.75
            end
            return tostring(s)
        end
    "#;
    let (ep, epre, ebody) = parse_lua_mutator_chunk_parts(exotic_src).expect("parse exotic_src");
    let mut crafted =
        lower_general_lua_program_with_preamble(&ep, &epre, &ebody).expect("lower exotic_src");
    let exotic_pos: u64 = 0x7FF9_0005_0000_0000;
    let exotic_neg: u64 = 0xFFF9_0005_0000_0000;
    let mut patched = 0usize;
    for st in &mut crafted.main_func.stmts {
        if let GeneralStmt::ForRange { body, .. } = st {
            for inner in body {
                match inner {
                    GeneralStmt::TableSet { val, .. } => {
                        patched += rewrite_floats(val, exotic_pos, exotic_neg);
                    }
                    GeneralStmt::AssignVar { expr, .. } => {
                        patched += rewrite_floats(expr, exotic_pos, exotic_neg);
                    }
                    _ => {}
                }
            }
        }
    }
    assert_eq!(patched, 2, "expected both FloatBits literals patched inside dense ForRange");
    let (c_built, _) = build_general_wasm_module(&crafted, true).expect("emit crafted exotic NaN");
    assert_valid_wasm_bytes("crafted_exotic_nan_dense_loop", &c_built.wasm_bytes);
    assert!(
        !c_built
            .wasm_bytes
            .windows(8)
            .any(|w| w == exotic_pos.to_le_bytes() || w == exotic_neg.to_le_bytes()),
        "exotic tag-colliding FloatBits leaked uncanonicalized into emitted Wasm module"
    );
}
