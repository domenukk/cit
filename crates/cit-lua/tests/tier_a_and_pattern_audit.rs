//! Gate-R soundness, Lua 5.4 parity, and optimization parity audit suite for `cit-lua`
//! Tier-A IR/lowering/codegen, pattern/SIMD/pack engine, parser, shrink, cache, and preamble analysis.

#[cfg(feature = "jit")]
use cit_lua::lua::{
    compile_lua_profiled, compile_lua_tier_a_only, compile_lua_tier_b_only, diff_lua_tiers,
    eval_lua, JitTier,
};
use cit_lua::lua::{
    eval_lua_value, format_lua_program, script_has_mutable_preamble_state, LuaValue,
};
use cit_lua::mutator_jit::lua_intrinsics::lua_str_find_multi;
use cit_lua::mutator_jit::lua_parser::parse_lua_mutator_chunk_parts;
#[cfg(feature = "jit")]
use cit_lua::mutator_jit::lua_pattern_ext::lua_string_packsize;
#[cfg(all(feature = "jit", not(target_family = "wasm")))]
use cit_lua::mutator_jit::{
    compile_ir_to_cranelift, JitMutationOutcome, MutatorExpr, MutatorIrProgram, MutatorStmt,
};
#[cfg(feature = "jit")]
use cit_lua::mutator_jit::{compile_lua_mutator, JitMutatorError};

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

#[cfg(all(feature = "jit", not(target_family = "wasm")))]
fn guard_min_buf_len(n: i64) -> MutatorStmt {
    MutatorStmt::If {
        cond: MutatorExpr::CmpLt(Box::new(MutatorExpr::BufLen), Box::new(MutatorExpr::Const(n))),
        then_body: vec![MutatorStmt::ReturnSkipped],
        else_body: Vec::new(),
    }
}

// ---------------------------------------------------------------------------
// Part 1: Soundness Fixes (A1, A3, A4, A5, A6, A10)
// ---------------------------------------------------------------------------

#[cfg(all(feature = "jit", not(target_family = "wasm")))]
#[test]
fn a1_nested_loop_write_to_for_var_does_not_elide_bounds_check() {
    for inner_kind in 0..3 {
        let assign_huge = MutatorStmt::AssignVar { var: 0, expr: MutatorExpr::Const(1_000_000) };
        let nested_loop = match inner_kind {
            0 => MutatorStmt::While {
                cond: MutatorExpr::CmpLt(
                    Box::new(MutatorExpr::Var(0)),
                    Box::new(MutatorExpr::Const(10)),
                ),
                body: vec![assign_huge],
            },
            1 => MutatorStmt::RepeatUntil { body: vec![assign_huge], cond: MutatorExpr::Const(1) },
            _ => MutatorStmt::ForRange {
                var: 1,
                start: MutatorExpr::Const(1),
                end: MutatorExpr::Const(1),
                step: MutatorExpr::Const(1),
                body: vec![assign_huge],
            },
        };
        let mut ir = empty_ir();
        ir.num_vars = 2;
        ir.may_resize = true;
        ir.stmts = vec![
            guard_min_buf_len(16),
            MutatorStmt::ForRange {
                var: 0,
                start: MutatorExpr::Const(1),
                end: MutatorExpr::Const(4),
                step: MutatorExpr::Const(1),
                body: vec![
                    nested_loop,
                    MutatorStmt::WriteU32Le1 {
                        offset: MutatorExpr::Var(0),
                        value: MutatorExpr::Const(0x4142_4344),
                    },
                ],
            },
        ];
        let compiled = compile_ir_to_cranelift(ir).expect("valid IR compiles");
        let mut buf = vec![b'z'; 16];
        let mut seed = 1u64;
        let res = compiled
            .mutate_vec_in_place(&mut buf, 32, &mut seed, 10_000, &[])
            .expect("must not OOB write");
        assert_eq!(res, JitMutationOutcome::Mutated);
        assert!(buf.len() <= 32);
    }
}

#[cfg(feature = "jit")]
#[test]
fn a1_lua_for_loop_control_var_reassignment_preserves_counter_and_bounds() {
    let src = r#"
return function(buf, max_size)
    if #buf < 8 then return buf end
    local acc = 0
    for i = 1, 4 do
        acc = acc + i
        local once = 0
        while once < 1 do
            i = 500000
            once = once + 1
        end
        if i == 500000 then
            acc = acc + 10
        end
    end
    return luafl.patch(buf, 1, string.char(acc & 255))
end
"#;
    let tier_a = compile_lua_tier_a_only(src).expect("should compile in Tier-A");
    let tier_b = compile_lua_tier_b_only(src).expect("should compile in Tier-B");
    let mut a_buf = b"01234567".to_vec();
    let mut b_buf = b"01234567".to_vec();
    let (mut sa, mut sb) = (42u64, 42u64);
    tier_a.mutate_vec_in_place(&mut a_buf, 64, &mut sa, 10_000, &[]).expect("tier A run");
    tier_b.mutate_vec_in_place(&mut b_buf, 64, &mut sb, 10_000, &[]).expect("tier B run");
    assert_eq!(a_buf, b_buf);
    assert_eq!(a_buf[0], 50); // (1+2+3+4) + 4*10 = 50
}

#[cfg(all(feature = "jit", not(target_family = "wasm")))]
#[test]
fn a3_append_snippet_from_pool_resets_min_buf_len() {
    let mut ir = empty_ir();
    ir.snippet_pools = vec![vec![b"X".to_vec()]];
    ir.may_resize = true;
    ir.stmts = vec![
        guard_min_buf_len(32),
        // Shrinks a 32-byte buffer down to "X" + buf[..1] = 2 bytes!
        MutatorStmt::AppendSnippetFromPool {
            pool_idx: 0,
            choice_expr: MutatorExpr::Const(0),
            max_append_threshold: 4,
            fallback_prefix_len: 1,
        },
        // Offset 24 is now far past buf.len() == 2; bounds check MUST NOT be elided.
        MutatorStmt::WriteU32Le1 {
            offset: MutatorExpr::Const(24),
            value: MutatorExpr::Const(0x1122_3344),
        },
    ];
    let compiled = compile_ir_to_cranelift(ir).expect("valid IR compiles");
    let mut buf = vec![b'A'; 32];
    buf.shrink_to_fit();
    let mut seed = 7u64;
    let outcome = compiled
        .mutate_vec_in_place(&mut buf, 64, &mut seed, 10_000, &[])
        .expect("must not write OOB into shrunk buffer");
    assert_eq!(outcome, JitMutationOutcome::Mutated);
    // Fallback patch extends [2..6] with 0x44, 0x33, 0x22, 0x11 starting at clamped buf.len() == 2.
    assert_eq!(&buf[..2], b"XA");
    assert_eq!(&buf[2..6], &[0x44, 0x33, 0x22, 0x11]);
}

#[cfg(all(feature = "jit", not(target_family = "wasm")))]
#[test]
fn a4_slice_bound_index1_no_overflow_and_sound_interval() {
    // 1. Overflow cases must all return 0 (never negative / OOB index).
    let cases: &[(i64, i64, i64, i64, u8)] = &[
        (10, 20, i64::MAX, 1, 0),
        (i64::MIN, 20, 1, 1, 0),
        (0, 10, 1, 1, 0),
        (5, 4, 1, 1, 0),
        (5, 10, 0, 1, 0),
        (5, 10, -3, 1, 0),
        (5, 6, 1, 4, 0),
        (5, 10, 4, 4, 0),
        (5, 10, 3, 4, 7),
        (i64::MAX - 5, i64::MAX, 6, 1, 250), // exact non-overflowing hit (verified separately)
    ];
    for &(start, end, rel, width, expected) in &cases[..cases.len() - 1] {
        let mut ir = empty_ir();
        ir.num_vars = 1;
        ir.may_resize = true;
        ir.stmts = vec![
            MutatorStmt::AssignVar {
                var: 0,
                expr: MutatorExpr::SliceBoundIndex1 {
                    start: Box::new(MutatorExpr::Const(start)),
                    end: Box::new(MutatorExpr::Const(end)),
                    rel_offset: Box::new(MutatorExpr::Const(rel)),
                    width,
                },
            },
            MutatorStmt::SetByte1 { index: MutatorExpr::Const(1), value: MutatorExpr::Var(0) },
        ];
        let m = compile_ir_to_cranelift(ir).expect("compiles");
        let mut buf = vec![0xFFu8; 4];
        let mut seed = 1u64;
        m.mutate_vec_in_place(&mut buf, 16, &mut seed, 1_000, &[]).expect("executes");
        assert_eq!(buf[0], expected, "case ({start}, {end}, {rel}, {width})");
    }

    // Near i64::MAX non-overflowing valid case: start = MAX-5, end = MAX, rel = 4, width = 3 -> MAX-2.
    let mut hi_ir = empty_ir();
    hi_ir.may_resize = true;
    hi_ir.stmts = vec![MutatorStmt::SetByte1 {
        index: MutatorExpr::Const(1),
        value: MutatorExpr::CmpEq(
            Box::new(MutatorExpr::SliceBoundIndex1 {
                start: Box::new(MutatorExpr::Const(i64::MAX - 5)),
                end: Box::new(MutatorExpr::Const(i64::MAX)),
                rel_offset: Box::new(MutatorExpr::Const(4)),
                width: 3,
            }),
            Box::new(MutatorExpr::Const(i64::MAX - 2)),
        ),
    }];
    let hi_m = compile_ir_to_cranelift(hi_ir).expect("compiles");
    let mut hi_buf = vec![0u8; 4];
    let mut seed = 1u64;
    hi_m.mutate_vec_in_place(&mut hi_buf, 16, &mut seed, 1_000, &[]).expect("executes");
    assert_eq!(hi_buf[0], 1);

    // 2. Interval check: SliceBoundIndex1 with end = 500, rel = 450, width = 1 on a 300-byte buf
    //    must NOT be misclassified as [0, 255] and elide GetByte1's bounds check!
    let mut iv_ir = empty_ir();
    iv_ir.may_resize = true;
    iv_ir.stmts = vec![
        guard_min_buf_len(300),
        MutatorStmt::SetByte1 {
            index: MutatorExpr::Const(1),
            value: MutatorExpr::GetByte1(Box::new(MutatorExpr::SliceBoundIndex1 {
                start: Box::new(MutatorExpr::Const(1)),
                end: Box::new(MutatorExpr::Const(500_000)),
                rel_offset: Box::new(MutatorExpr::Const(450_000)),
                width: 1,
            })),
        },
    ];
    let iv_m = compile_ir_to_cranelift(iv_ir).expect("compiles");
    let mut iv_buf = vec![0xAAu8; 300];
    iv_buf.shrink_to_fit();
    iv_m.mutate_vec_in_place(&mut iv_buf, 512, &mut seed, 1_000, &[])
        .expect("OOB GetByte1 must safely return 0, not read unmapped memory");
    assert_eq!(iv_buf[0], 0);
}

#[cfg(all(feature = "jit", not(target_family = "wasm")))]
fn assert_all_ir_rejected(cases: Vec<(&str, MutatorIrProgram)>) {
    for (label, ir) in cases {
        let res = compile_ir_to_cranelift(ir);
        assert!(
            matches!(res, Err(JitMutatorError::CodegenError(_))),
            "expected CodegenError for {label}, got {res:?}"
        );
    }
}

#[cfg(all(feature = "jit", not(target_family = "wasm")))]
#[test]
fn a6_compile_ir_to_cranelift_rejects_oob_vars_consts_and_errors() {
    assert_all_ir_rejected(vec![
        ("oob var in AssignVar", {
            let mut ir = empty_ir();
            ir.stmts = vec![MutatorStmt::AssignVar { var: 0, expr: MutatorExpr::Const(1) }];
            ir
        }),
        ("oob var in Expr::Var", {
            let mut ir = empty_ir();
            ir.stmts = vec![MutatorStmt::AppendByte { value: MutatorExpr::Var(3) }];
            ir
        }),
        ("oob var in ForRange", {
            let mut ir = empty_ir();
            ir.stmts = vec![MutatorStmt::ForRange {
                var: 0,
                start: MutatorExpr::Const(1),
                end: MutatorExpr::Const(2),
                step: MutatorExpr::Const(1),
                body: Vec::new(),
            }];
            ir
        }),
        ("oob const_idx in SetConstBytes", {
            let mut ir = empty_ir();
            ir.stmts = vec![MutatorStmt::SetConstBytes { const_idx: 0 }];
            ir
        }),
        ("oob const_idx in StateOp", {
            let mut ir = empty_ir();
            ir.stmts = vec![MutatorStmt::AppendByte {
                value: MutatorExpr::StateOp {
                    op: 0,
                    key_const_idx: 1,
                    arg: Box::new(MutatorExpr::Const(0)),
                },
            }];
            ir
        }),
        ("oob error_idx in RaiseError", {
            let mut ir = empty_ir();
            ir.stmts = vec![MutatorStmt::RaiseError { error_idx: 0 }];
            ir
        }),
        ("oob error_idx in Assert", {
            let mut ir = empty_ir();
            ir.stmts = vec![MutatorStmt::AppendByte {
                value: MutatorExpr::Assert {
                    cond: Box::new(MutatorExpr::Const(1)),
                    val: Box::new(MutatorExpr::Const(1)),
                    error_idx: 2,
                },
            }];
            ir
        }),
    ]);
}

#[cfg(all(feature = "jit", not(target_family = "wasm")))]
#[test]
fn a6_compile_ir_to_cranelift_rejects_oob_dyn_slots_lists_and_pools() {
    assert_all_ir_rejected(vec![
        ("oob dyn_slot in DynBytesClear", {
            let mut ir = empty_ir();
            ir.stmts = vec![MutatorStmt::DynBytesClear { slot: 0 }];
            ir
        }),
        ("oob dyn_slot in DynBytesAppendTupleItem", {
            let mut ir = empty_ir();
            ir.num_dyn_bytes = 2;
            ir.stmts = vec![MutatorStmt::DynBytesAppendTupleItem {
                dst_slot: 0,
                base_slot: 1,
                len: 2,
                index_1based: MutatorExpr::Const(1),
            }];
            ir
        }),
        ("oob needle const in BufFind", {
            let mut ir = empty_ir();
            ir.stmts = vec![MutatorStmt::AppendByte {
                value: MutatorExpr::BufFind {
                    haystack_dyn_slot: None,
                    needle_is_dyn: false,
                    needle_idx: 0,
                    init: Box::new(MutatorExpr::Const(1)),
                    plain: true,
                    cap_slot: None,
                },
            }];
            ir
        }),
        ("oob cap_slot in BufFind", {
            let mut ir = empty_ir();
            ir.constants = vec![b"a".to_vec()];
            ir.num_dyn_bytes = 1;
            ir.stmts = vec![MutatorStmt::AppendByte {
                value: MutatorExpr::BufFind {
                    haystack_dyn_slot: None,
                    needle_is_dyn: false,
                    needle_idx: 0,
                    init: Box::new(MutatorExpr::Const(1)),
                    plain: false,
                    cap_slot: Some(2u32 << 16),
                },
            }];
            ir
        }),
        ("oob list_id in IntListPush", {
            let mut ir = empty_ir();
            ir.stmts = vec![MutatorStmt::IntListPush { list_id: 0, value: MutatorExpr::Const(1) }];
            ir
        }),
        ("oob list_id in IntListGet1", {
            let mut ir = empty_ir();
            ir.stmts = vec![MutatorStmt::AppendByte {
                value: MutatorExpr::IntListGet1 {
                    list_id: 0,
                    index: Box::new(MutatorExpr::Const(1)),
                },
            }];
            ir
        }),
        ("oob pool_idx in AppendSnippetFromPool", {
            let mut ir = empty_ir();
            ir.stmts = vec![MutatorStmt::AppendSnippetFromPool {
                pool_idx: 0,
                choice_expr: MutatorExpr::Const(0),
                max_append_threshold: 8,
                fallback_prefix_len: 4,
            }];
            ir
        }),
    ]);
}

#[test]
fn a10_preamble_analysis_all_six_soundness_cases() {
    // 1. FuncLit in Local / Assign (function M.inc()) / TableLit / If-nested FuncDecl
    assert!(script_has_mutable_preamble_state(
        "local n = 0\nlocal inc = function() n = n + 1 end\nreturn function(buf) inc(); return tostring(n) end"
    ));
    assert!(script_has_mutable_preamble_state(
        "local n = 0\nlocal M = {}\nfunction M.inc() n = n + 1 end\nreturn function(buf) M.inc(); return tostring(n) end"
    ));
    assert!(script_has_mutable_preamble_state(
        "local n = 0\nlocal ops = { function() n = n + 1 end }\nreturn function(buf) ops[1](); return tostring(n) end"
    ));
    assert!(script_has_mutable_preamble_state(
        "local n = 0\ndo local function bump() n = n + 1 end; bump() end\nreturn function(buf) return tostring(n) end"
    ));

    // 2. Alias escape: local a = TBL, x.f = TBL, { TBL }, return TBL, vararg fn, reassigned fn
    assert!(script_has_mutable_preamble_state(
        "local T = { 0 }\nreturn function(buf) local a = T; a[1] = a[1] + 1; return tostring(T[1]) end"
    ));
    assert!(script_has_mutable_preamble_state(
        "local T = { 0 }\nreturn function(buf) local x = {}; x.f = T; x.f[1] = 2; return buf end"
    ));
    assert!(script_has_mutable_preamble_state(
        "local T = { 0 }\nreturn function(buf) local w = { T }; w[1][1] = 2; return buf end"
    ));
    assert!(script_has_mutable_preamble_state(
        "local T = { 0 }\nlocal function get_t() return T end\nreturn function(buf) get_t()[1] = 2; return buf end"
    ));
    assert!(script_has_mutable_preamble_state(
        "local T = { 0 }\nlocal function vfn(...) local t = ...; t[1] = 9 end\nreturn function(buf) vfn(T); return buf end"
    ));
    assert!(script_has_mutable_preamble_state(
        "local T = { 0 }\nlocal function f(t) return #t end\nf = function(t) t[1] = 9 end\nreturn function(buf) f(T); return buf end"
    ));

    // Read-only module constants, #TBL, TBL[i], ipairs, pairs MUST stay immutable!
    assert!(!script_has_mutable_preamble_state(
        r#"
local M = (function()
    local m = {}
    m.ASCII_ZERO = 48
    m.KIND_FOO = 7
    function m.add(a, b) return a + b end
    return m
end)()
local TBL = { 10, 20, 30 }
local function helper(x) return x + 1 end
return function(buf)
    local s = M.ASCII_ZERO + helper(M.KIND_FOO) + #TBL + TBL[1]
    for _, v in ipairs(TBL) do s = s + v end
    for _, v in pairs(TBL) do s = s + v end
    return tostring(s)
end
"#
    ));

    // 3. meta_get / tc_get must NOT be treated as pure read-only on default table arg 2
    assert!(script_has_mutable_preamble_state(
        "local T = { 0 }\nreturn function(buf) local r = luafl.meta_get('k', T); r[1] = 1; return buf end"
    ));
    assert!(script_has_mutable_preamble_state(
        "local T = { 0 }\nreturn function(buf) local r = luafl.tc_get('k', T); r[1] = 1; return buf end"
    ));

    // 4. Deep call chain (> 8 hops) converges properly
    assert!(script_has_mutable_preamble_state(
        r#"
local T = { 0 }
local function f12(t) t[1] = t[1] + 1 end
local function f11(t) f12(t) end
local function f10(t) f11(t) end
local function f9(t) f10(t) end
local function f8(t) f9(t) end
local function f7(t) f8(t) end
local function f6(t) f7(t) end
local function f5(t) f6(t) end
local function f4(t) f5(t) end
local function f3(t) f4(t) end
local function f2(t) f3(t) end
local function f1(t) f2(t) end
return function(buf) f1(T); return tostring(T[1]) end
"#
    ));
}

#[test]
fn a10_preamble_analysis_redecl_iife_repeat_until_and_metatables() {
    // 5. Redeclaration invalidates scalar_mod_fields; IIFE FuncLit / rawset / table.insert detected
    assert!(script_has_mutable_preamble_state(
        r#"
local M = (function()
    local m = {}
    m.X = 1
    return m
end)()
local M = { X = { 0 } }
local function smash(t) t[1] = 99 end
return function(buf) smash(M.X); return buf end
"#
    ));
    assert!(script_has_mutable_preamble_state(
        r#"
local M = (function()
    local m = {}
    m.X = 1
    function m.bump() rawset(m, "X", 2) end
    return m
end)()
local function touch(x) x[1] = 1 end
return function(buf) touch(M.X); return buf end
"#
    ));
    assert!(script_has_mutable_preamble_state(
        r#"
local M = (function()
    local m = {}
    m.X = 1
    local bump = function() table.insert(m, 9) end
    m.bump = bump
    return m
end)()
local function touch(x) x[1] = 1 end
return function(buf) touch(M.X); return buf end
"#
    ));

    // 6. RepeatUntil evaluates `cond` under post-body shadowed scope (Lua 5.4 §3.3.4)
    assert!(!script_has_mutable_preamble_state(
        r#"
local T = { 1, 2 }
local function smash(t) t[1] = 99; return true end
return function(buf)
    repeat
        local T = { 0 }
    until smash(T)
    return tostring(T[1])
end
"#
    ));
    assert!(script_has_mutable_preamble_state(
        r#"
local T = { 1, 2 }
local function smash(t) t[1] = 99; return true end
return function(buf)
    repeat
        local other = 1
    until smash(T)
    return tostring(T[1])
end
"#
    ));

    // Read-only OOP class metatable (`setmetatable(inst, Span)`) stays immutable unless `getmetatable` escapes it!
    assert!(!script_has_mutable_preamble_state(
        r#"
local Span = {}
Span.__index = Span
function Span.len(self) return self.hi - self.lo end
return function(buf)
    local sp = setmetatable({ lo = 1, hi = 5 }, Span)
    return tostring(sp:len())
end
"#
    ));
    assert!(script_has_mutable_preamble_state(
        r#"
local MT = { count = 0 }
return function(buf)
    local obj = setmetatable({}, MT)
    getmetatable(obj).count = 1
    return buf
end
"#
    ));
}

// ---------------------------------------------------------------------------
// Part 2: Lua 5.4 & Tier-A / Tier-B Parity Fixes (C1-C6, C9, C10, C12)
// ---------------------------------------------------------------------------

#[cfg(feature = "jit")]
#[test]
fn c1_tier_a_zero_is_truthy_matching_lua_54() {
    let src = r#"
return function(buf, max_size)
    if #buf < 6 then return buf end
    local z = 0
    local r1 = 0
    if z then r1 = 11 else r1 = 22 end
    local r2 = (not z) and 33 or 44
    local r3 = z and 55 or 66
    local r4 = z or 77
    local r5 = assert(z) + 88
    local f = (1 == 2)
    local r6 = (f or 99)
    return luafl.patch(buf, 1, string.char(r1, r2, r3, r4, r5, r6))
end
"#;
    assert_eq!(diff_lua_tiers(src, b"abcdef", 64, 1, 10_000), Ok(vec![11, 44, 55, 0, 88, 99]));
    let (_, prof) = compile_lua_profiled(src).expect("compiles");
    assert_eq!(prof.tier, JitTier::TierAUnboxed);
    let out =
        eval_lua(&src.replace("if #buf < 6 then return buf end", "buf = 'abcdef'")).expect("runs");
    assert_eq!(out, vec![11, 44, 55, 0, 88, 99]);
}

#[cfg(feature = "jit")]
#[test]
fn c2_tier_a_bit32_unsigned_32bit_semantics() {
    let src = r#"
return function(buf, max_size)
    local s32 = 32
    local sn4 = -4
    local ok = 1
    if bit32.bnot(0) ~= 4294967295 then ok = 0 end
    if bit32.band(-1, -1) ~= 4294967295 then ok = 0 end
    if bit32.bor(0x100000000, 5) ~= 5 then ok = 0 end
    if bit32.bxor(0x1ffffffff, 0) ~= 4294967295 then ok = 0 end
    if bit32.lshift(1, 31) ~= 2147483648 then ok = 0 end
    if bit32.lshift(1, 32) ~= 0 then ok = 0 end
    if bit32.lshift(1, s32) ~= 0 then ok = 0 end
    if bit32.lshift(0xFF, 28) ~= 0xF0000000 then ok = 0 end
    if bit32.lshift(0x80000000, sn4) ~= 0x08000000 then ok = 0 end
    if bit32.rshift(-1, 1) ~= 0x7FFFFFFF then ok = 0 end
    if bit32.rshift(1, s32) ~= 0 then ok = 0 end
    if bit32.rshift(0xFF, -28) ~= 0xF0000000 then ok = 0 end
    if bit32.arshift(0x80000000, 4) ~= 0xF8000000 then ok = 0 end
    if bit32.arshift(0x80000000, s32) ~= 0xFFFFFFFF then ok = 0 end
    if bit32.arshift(0x7FFFFFFF, s32) ~= 0 then ok = 0 end
    if bit32.arshift(0x100000000, 4) ~= 0 then ok = 0 end
    if bit32.arshift(1, sn4) ~= 16 then ok = 0 end
    return luafl.patch(buf, 1, string.char(ok))
end
"#;
    let tier_a = compile_lua_tier_a_only(src).expect("must compile in Tier-A");
    let mut buf = vec![0xEEu8; 4];
    let mut seed = 1u64;
    tier_a.mutate_vec_in_place(&mut buf, 16, &mut seed, 10_000, &[]).expect("executes");
    assert_eq!(buf[0], 1);
    assert!(diff_lua_tiers(src, b"0000", 16, 1, 10_000).is_ok());
}

#[cfg(feature = "jit")]
#[test]
fn c3_c4_c5_minmax_single_eval_mod_zero_for_bounds_oob_byte_and_leb128() {
    // C3: math.min / math.max / math.abs evaluate PRNG operands once!
    let rng_src = r#"
return function(buf, max_size)
    if #buf < 4 then return buf end
    local a = math.min(math.random(1, 200), math.random(1, 200), math.random(1, 200))
    local b = math.max(math.random(1, 200), math.random(1, 200))
    local c = math.abs(math.random(1, 200) - 100)
    local d = math.random(1, 200)
    return luafl.patch(buf, 1, string.char(a, b, c, d))
end
"#;
    let tier_a = compile_lua_tier_a_only(rng_src).expect("Tier-A compiles");
    let tier_b = compile_lua_tier_b_only(rng_src).expect("Tier-B compiles");
    for init_seed in [1u64, 99, 0xCAFE_BABE, 0xDEAD_BEEF_1234] {
        let (mut ba, mut bb) = (b"xxxx".to_vec(), b"xxxx".to_vec());
        let (mut sa, mut sb) = (init_seed, init_seed);
        tier_a.mutate_vec_in_place(&mut ba, 32, &mut sa, 10_000, &[]).expect("tier A");
        tier_b.mutate_vec_in_place(&mut bb, 32, &mut sb, 10_000, &[]).expect("tier B");
        assert_eq!(ba, bb, "output mismatch for seed {init_seed}");
        assert_eq!(sa, sb, "PRNG state mismatch for seed {init_seed}");
    }

    // C4a: x % 0 exact message "attempt to perform 'n%0'"
    let mod0_src = r#"
return function(buf, max_size)
    local d = #buf - 4
    return luafl.patch(buf, 1, string.char(10 % d))
end
"#;
    let mod0_a = compile_lua_tier_a_only(mod0_src).expect("Tier-A compiles");
    let mut b4 = b"abcd".to_vec();
    let mut seed = 1u64;
    let err = mod0_a.mutate_vec_in_place(&mut b4, 16, &mut seed, 1_000, &[]).unwrap_err();
    assert_eq!(err, JitMutatorError::RuntimeError(String::from("attempt to perform 'n%0'")));

    // C4b: for loop step == 0 raises "'for' step is zero"
    for step_zero in [
        "return function(buf) for i = 1, 5, 0 do buf = luafl.patch(buf, 1, 'x') end return buf end",
        "return function(buf) local s = #buf - 4; for i = 1, 5, s do buf = luafl.patch(buf, 1, 'x') end return buf end",
    ] {
        let f_a = compile_lua_tier_a_only(step_zero).expect("Tier-A compiles");
        let mut bx = b"abcd".to_vec();
        let err = f_a.mutate_vec_in_place(&mut bx, 16, &mut seed, 1_000, &[]).unwrap_err();
        assert!(
            matches!(&err, JitMutatorError::RuntimeError(m) if m.contains("'for' step is zero")),
            "expected step zero error, got {err:?}"
        );
    }

    // C4c: for loop at maxinteger / mininteger does NOT wrap around!
    let wrap_src = r#"
return function(buf, max_size)
    local c1 = 0
    for i = math.maxinteger - 2, math.maxinteger, 2 do
        c1 = c1 + 1
    end
    local c2 = 0
    for i = math.mininteger + 2, math.mininteger, -2 do
        c2 = c2 + 1
    end
    return luafl.patch(buf, 1, string.char(c1, c2))
end
"#;
    let wrap_a = compile_lua_tier_a_only(wrap_src).expect("Tier-A compiles");
    let mut wb = b"0000".to_vec();
    wrap_a.mutate_vec_in_place(&mut wb, 16, &mut seed, 1_000, &[]).expect("must not wrap/timeout");
    assert_eq!(&wb[..2], &[2, 2]);
}

#[cfg(feature = "jit")]
#[test]
fn c5_oob_byte_dyn_map_fail_closed_and_single_decode_leb128() {
    let mut seed = 1u64;
    // C5a: OOB string.byte("a", 5) and unproven dynamic ConstIntMap fail closed to Tier-B so nil semantics hold!
    let oob_byte = r#"
return function(buf)
    local b = string.byte("a", 5)
    if b == nil then return "NIL" else return tostring(b) end
end
"#;
    assert!(compile_lua_tier_a_only(oob_byte).is_err());
    assert_eq!(eval_lua(oob_byte).expect("runs"), b"NIL");

    let dyn_tbl_nil = r#"
return function(buf)
    local t = { 10, 20 }
    local v = t[#buf]
    if v == nil then return "NIL" else return tostring(v) end
end
"#;
    assert!(compile_lua_tier_a_only(dyn_tbl_nil).is_err());
    assert_eq!(
        eval_lua_value("local t = { 10, 20 }; return t[#buf]", b"12345").expect("runs").0,
        LuaValue::Nil
    );

    // C5b: luafl.u64_leb128(buf, off) evaluates effectful offset ONCE and decodes in 1 call!
    let leb_src = r#"
return function(buf, max_size)
    local v, nxt = luafl.u64_leb128(buf, 1)
    return luafl.patch(buf, 1, string.char(v & 255, (v >> 8) & 255, nxt))
end
"#;
    let leb_a = compile_lua_tier_a_only(leb_src).expect("Tier-A compiles");
    let mut lb = vec![0xE5, 0x8E, 0x26, 0x00]; // 624485 = 0x98765 -> lo=0x65, mid=0x87, nxt=4
    leb_a.mutate_vec_in_place(&mut lb, 16, &mut seed, 1_000, &[]).expect("executes");
    assert_eq!(&lb[..3], &[0x65, 0x87, 4]);
    assert!(diff_lua_tiers(leb_src, &[0xE5, 0x8E, 0x26, 0x00], 16, 7, 10_000).is_ok());

    let leb_rng_src = r#"
return function(buf, max_size)
    local v, nxt = luafl.u64_leb128(buf, math.random(1, 2))
    local r = math.random(1, 200)
    return luafl.patch(buf, 1, string.char(v & 255, nxt, r))
end
"#;
    assert!(compile_lua_tier_a_only(leb_rng_src).is_ok());
    for s in [1u64, 7, 42, 0xBEEF] {
        assert!(
            diff_lua_tiers(leb_rng_src, &[0x2A, 0x3B, 0x00, 0x00], 16, s, 10_000).is_ok(),
            "single-decode u64_leb128 PRNG mismatch for seed {s}"
        );
    }
}

#[cfg(feature = "jit")]
#[test]
fn c6_table_constructor_order_and_last_return_func() {
    let (v1, _) = eval_lua_value(r#"local t = { [1] = "a", "b" }; return t[1]"#, b"").expect("ok");
    assert_eq!(v1, LuaValue::Bytes(b"b".to_vec()));

    let (v2, _) = eval_lua_value(r#"local t = { "a", [1] = "b" }; return t[1]"#, b"").expect("ok");
    assert_eq!(v2, LuaValue::Bytes(b"b".to_vec()));

    let (v3, _) = eval_lua_value(
        r#"local t = { [1] = "a", "b", "c", [2] = "d" }; return t[1] .. t[2] .. tostring(#t)"#,
        b"",
    )
    .expect("ok");
    assert_eq!(v3, LuaValue::Bytes(b"bd2".to_vec()));

    // Tier-A & Tier-B parity on integer TableMap { [1] = 10, 20 }
    let int_tbl = r#"
return function(buf, max_size)
    local t = { [1] = 10, 20 }
    return luafl.patch(buf, 1, string.char(t[1] or 0))
end
"#;
    assert!(diff_lua_tiers(int_tbl, b"xxxx", 16, 1, 10_000).is_ok());
    let mut tb = b"xxxx".to_vec();
    let mut seed = 1u64;
    compile_lua_mutator(int_tbl)
        .expect("compiles")
        .mutate_vec_in_place(&mut tb, 16, &mut seed, 1_000, &[])
        .expect("runs");
    assert_eq!(tb[0], 20);

    // Last matching `function f` wins on `return f`
    let dup_fn = r#"
function f(buf) return "first" end
function f(buf) return "second" end
return f
"#;
    assert_eq!(eval_lua(dup_fn).expect("runs"), b"second");
}

#[cfg(feature = "jit")]
#[test]
fn c9_string_pack_unpack_packsize_j_l_and_invalid_widths() {
    let c_long_sz = core::mem::size_of::<std::os::raw::c_long>();
    assert_eq!(lua_string_packsize(b"j"), Some(8));
    assert_eq!(lua_string_packsize(b"J"), Some(8));
    assert_eq!(lua_string_packsize(b"l"), Some(c_long_sz));
    assert_eq!(lua_string_packsize(b"L"), Some(c_long_sz));
    assert_eq!(lua_string_packsize(b"i8"), Some(8));
    assert_eq!(lua_string_packsize(b"I8"), Some(8));
    assert_eq!(lua_string_packsize(b"i0"), None);
    assert_eq!(lua_string_packsize(b"I0"), None);
    assert_eq!(lua_string_packsize(b"i9"), Some(9));
    assert_eq!(lua_string_packsize(b"I16"), Some(16));
    assert_eq!(lua_string_packsize(b"i17"), None);
    assert_eq!(lua_string_packsize(b"I17"), None);

    let (roundtrip, _) = eval_lua_value(
        r#"
local p = string.pack(">j<jl", -0x0102030405060708, 0x1122334455667788, -42)
local a, b, c, nxt = string.unpack(">j<jl", p)
return (#p == 24) and (a == -0x0102030405060708) and (b == 0x1122334455667788) and (c == -42) and (nxt == 25)
"#,
        b"",
    )
    .expect("pack/unpack j/l");
    assert_eq!(roundtrip, LuaValue::Bool(true));

    // Reject i0 / I17 / i17 (outside ISO Lua 5.4 [1, 16]) in pack, unpack, and packsize.
    for bad_pack in [
        r#"return function(buf) return string.pack("i0", 1) end"#,
        r#"return function(buf) return string.pack("I17", 1) end"#,
        r#"return function(buf) return string.pack("i17", 1) end"#,
    ] {
        let m = compile_lua_tier_a_only(bad_pack).expect("Tier-A compiles guarded pack");
        let mut pb = b"abcd".to_vec();
        let mut s = 1u64;
        assert!(
            matches!(
                m.mutate_vec_in_place(&mut pb, 32, &mut s, 1_000, &[]),
                Err(JitMutatorError::RuntimeError(_))
            ),
            "expected RuntimeError for `{bad_pack}`"
        );
    }
    for bad in [
        r#"return string.pack("i0", 1)"#,
        r#"return string.pack("I17", 1)"#,
        r#"return string.pack("i17", 1)"#,
        r#"return string.unpack("i0", "abcd")"#,
        r#"return string.unpack("i17", string.rep("0", 17))"#,
        r#"return string.unpack("I17", string.rep("0", 17))"#,
        r#"return string.packsize("i0")"#,
        r#"return string.packsize("i17")"#,
    ] {
        assert!(eval_lua_value(bad, b"").is_err(), "expected error for `{bad}`");
    }
}

#[test]
fn c10_c12_bracket_range_escape_gsub_empty_matches_and_shrink_dotted_fn() {
    // [a-%d] matches 'a', '-', and digits, NOT 'b', '%', or 'd'
    assert_eq!(lua_str_find_multi(b"a", b"[a-%d]", 1, false).map(|t| (t.0, t.1)), Some((1, 1)));
    assert_eq!(lua_str_find_multi(b"-", b"[a-%d]", 1, false).map(|t| (t.0, t.1)), Some((1, 1)));
    assert_eq!(lua_str_find_multi(b"7", b"[a-%d]", 1, false).map(|t| (t.0, t.1)), Some((1, 1)));
    assert_eq!(lua_str_find_multi(b"b", b"[a-%d]", 1, false), None);
    assert_eq!(lua_str_find_multi(b"%", b"[a-%d]", 1, false), None);
    assert_eq!(lua_str_find_multi(b"d", b"[a-%d]", 1, false), None);
    assert_eq!(
        lua_str_find_multi(b"xyz9-a!", b"[a-%d]+", 1, false).map(|t| (t.0, t.1)),
        Some((4, 6))
    );

    // string.gsub empty-pattern & zero-length-after-match Lua 5.4 parity
    let (g1, _) =
        eval_lua_value(r#"local s, n = string.gsub("abc", "", "-"); return s .. ":" .. n"#, b"")
            .expect("gsub empty");
    assert_eq!(g1, LuaValue::Bytes(b"-a-b-c-:4".to_vec()));

    let (g2, _) =
        eval_lua_value(r#"local s, n = string.gsub("abx", "b*", "-"); return s .. ":" .. n"#, b"")
            .expect("gsub b*");
    assert_eq!(g2, LuaValue::Bytes(b"-a-x-:3".to_vec()));

    let (g3, _) =
        eval_lua_value(r#"local s, n = string.gsub("", "", "-"); return s .. ":" .. n"#, b"")
            .expect("gsub empty on empty");
    assert_eq!(g3, LuaValue::Bytes(b"-:1".to_vec()));

    let (g4, _) =
        eval_lua_value(r#"local s, n = string.gsub("abc", "", "-", 2); return s .. ":" .. n"#, b"")
            .expect("gsub bounded empty");
    assert_eq!(g4, LuaValue::Bytes(b"-a-bc:2".to_vec()));

    // C12: shrink format_lua_program emits `function M.foo(...)` without `local `
    let dotted_stmt = cit_lua::mutator_jit::lua_parser::LuaAstStmt::FuncDecl {
        name: String::from("M.foo"),
        params: vec![String::from("x")],
        body: vec![cit_lua::mutator_jit::lua_parser::LuaAstStmt::Return(Some(
            cit_lua::mutator_jit::lua_parser::LuaAstExpr::Ident(String::from("x")),
        ))],
    };
    let formatted = format_lua_program(&[String::from("buf")], &[dotted_stmt], &[]);
    assert!(formatted.contains("function M.foo(x)"), "got:\n{formatted}");
    assert!(!formatted.contains("local function M.foo"), "got:\n{formatted}");
    let reparsed = parse_lua_mutator_chunk_parts(&format!("local M = {{}}\n{formatted}"));
    assert!(reparsed.is_ok(), "reparsing dotted function must succeed: {reparsed:?}");
}
