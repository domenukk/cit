//! Red-Before-Green security, soundness, aliasing, and DoS regression tests for `cit-lua`.

#[cfg(unix)]
use std::collections::BTreeMap;

#[cfg(unix)]
use cit_lua::lua::compile_lua_mutator_with_libs;
use cit_lua::lua::{
    compile_lua_mutator, eval_lua, eval_lua_value, script_has_mutable_preamble_state, Lua,
    LuaFunction, LuaSeqIndex, LuaTable, LuaValue,
};
#[cfg(feature = "jit")]
use cit_lua::lua::{compile_lua_tier_a_only, diff_lua_tiers};
#[cfg(feature = "jit")]
use cit_lua::mutator_jit::general::lower::lower_general_lua_program_with_preamble;
#[cfg(feature = "jit")]
use cit_lua::mutator_jit::general::opt::optimize_general_program;
#[cfg(feature = "jit")]
use cit_lua::mutator_jit::general::wasm_codegen::compile_general_for_wasm;
#[cfg(feature = "jit")]
use cit_lua::mutator_jit::lua_parser::parse_lua_mutator_chunk_parts;
#[cfg(all(feature = "jit", not(target_family = "wasm")))]
use cit_lua::mutator_jit::{verify_ir_program, MutatorIrProgram};

#[test]
fn seq_index_rejects_32bit_truncation_and_table_preserves_64bit_keys() {
    let hi_zero = 1i64 << 32;
    let hi_one = (1i64 << 32) + 1;
    assert_eq!(LuaSeqIndex::from_1based_for_width(0, 32), None);
    assert_eq!(LuaSeqIndex::from_1based_for_width(-1, 32), None);
    assert_eq!(LuaSeqIndex::from_1based_for_width(hi_zero, 32), None);
    assert_eq!(LuaSeqIndex::from_1based_for_width(hi_one, 32), None);
    assert_eq!(LuaSeqIndex::from_1based_for_width(1, 32).map(LuaSeqIndex::zero_based), Some(0));
    assert_eq!(LuaSeqIndex::from_0based_for_width(hi_zero, 32), None);
    assert_eq!(LuaSeqIndex::from_0based_for_width(0, 32).map(LuaSeqIndex::zero_based), Some(0));

    let mut tbl = LuaTable::new();
    tbl.set(1i64, "slot1").expect("set 1");
    tbl.set(hi_zero, "hi0").expect("set 2^32");
    tbl.set(hi_one, "hi1").expect("set 2^32+1");
    assert_eq!(tbl.get::<String>(1i64).expect("get 1"), "slot1");
    assert_eq!(tbl.get::<String>(hi_zero).expect("get 2^32"), "hi0");
    assert_eq!(tbl.get::<String>(hi_one).expect("get 2^32+1"), "hi1");
}

#[test]
fn builtin_closure_recursion_caught_by_call_depth_and_fuel() {
    let mut lua = Lua::new();
    // Recursive `__call = pcall` hits `MAX_LUA_CALL_DEPTH`: the innermost `pcall` catches the
    // stack-overflow error and returns `(false, msg)`, which each enclosing `pcall` wraps as
    // `(true, ..., false, msg)` without ever overflowing the host stack.
    let mv1: cit_lua::LuaMultiValue = lua
        .eval("local t = setmetatable({}, { __call = pcall }); return t()")
        .expect("__call = pcall must be caught by call depth, not overflow stack");
    assert!(
        mv1.iter().any(|v| matches!(v, LuaValue::Bool(false))),
        "nested __call = pcall must report an inner call-depth failure: {mv1:?}"
    );

    let mv2: cit_lua::LuaMultiValue = lua
        .eval("local function rec() return xpcall(rec, tostring) end; return rec()")
        .expect("recursive xpcall must be caught by call depth, not overflow stack");
    assert!(
        mv2.iter().any(|v| matches!(v, LuaValue::Bool(false))),
        "nested recursive xpcall must report an inner call-depth failure: {mv2:?}"
    );
    let mv2_meta: cit_lua::LuaMultiValue = lua
        .eval("local t = setmetatable({}, { __call = xpcall }); return t(tostring)")
        .expect("__call = xpcall with function msgh must return cleanly");
    assert!(
        mv2_meta.iter().any(|v| matches!(v, LuaValue::Bool(false))),
        "__call = xpcall inner arity error must be caught cleanly: {mv2_meta:?}"
    );

    let r3 = lua.exec("local t = setmetatable({}, { __tostring = tostring }); return tostring(t)");
    assert!(r3.is_err(), "__tostring = tostring recursion must fail cleanly, not overflow stack");

    // VM remains healthy after caught stack-depth errors.
    assert_eq!(lua.eval::<i64>("1 + 2").expect("vm still alive"), 3);
}

#[test]
fn deep_elseif_and_flat_chains_rejected_by_parse_depth() {
    let mut elseif_src =
        String::from("return function(buf, max_size)\n  if #buf == 0 then return buf\n");
    for i in 1..5_000 {
        elseif_src.push_str(&format!("  elseif #buf == {i} then return buf\n"));
    }
    elseif_src.push_str("  end\n  return buf\nend\n");
    let err = compile_lua_mutator(&elseif_src);
    assert!(
        err.is_err(),
        "5000-branch elseif must fail cleanly with parse-depth error, got: {err:?}"
    );

    let mut add_chain = String::from("local x = 1");
    for _ in 0..2_000 {
        add_chain.push_str(" + 1");
    }
    add_chain.push_str("\nreturn x");
    assert!(eval_lua(&add_chain).is_err(), "deep left-associative binary chain must be bounded");

    let mut field_chain = String::from("local a = {}\nreturn a");
    for _ in 0..2_000 {
        field_chain.push_str(".b");
    }
    assert!(eval_lua(&field_chain).is_err(), "deep suffix field chain must be bounded");
}

#[cfg(feature = "jit")]
#[test]
fn tier_a_multi_assign_truthiness_scalar_kind_join_and_loop_transition() {
    let multi_assign_src = r#"
return function(buf, max_size)
    local a, b = true, false
    a, b = false, true
    if a then
        return "BAD_A"
    end
    if not b then
        return "BAD_B"
    end
    return "OK"
end
"#;
    let out = diff_lua_tiers(multi_assign_src, b"abcd", 64, 7, 10_000).expect("tier parity");
    assert_eq!(out, b"OK");

    let bool_nil_join_src = r#"
return function(buf, max_size)
    local x
    if #buf > 2 then
        x = false
    end
    if x == nil then
        return "NIL"
    end
    return "FALSE:" .. tostring(x)
end
"#;
    assert!(
        compile_lua_tier_a_only(bool_nil_join_src).is_err(),
        "ambiguous Bool|Nil comparison must fail closed from Tier-A to Tier-B"
    );
    let m_join = compile_lua_mutator(bool_nil_join_src).expect("fallback to Tier-B");
    let mut seed = 1u64;
    let mut b1 = b"a".to_vec();
    m_join.mutate_vec_in_place(&mut b1, 64, &mut seed, 10_000, &[]).expect("nil branch");
    assert_eq!(b1, b"NIL");
    let mut b2 = b"abcd".to_vec();
    m_join.mutate_vec_in_place(&mut b2, 64, &mut seed, 10_000, &[]).expect("false branch");
    assert_eq!(b2, b"FALSE:false");

    let loop_nil_src = r#"
return function(buf, max_size)
    local x = 1
    local count = 0
    while x do
        count = count + 1
        x = nil
    end
    return tostring(count)
end
"#;
    assert!(
        compile_lua_tier_a_only(loop_nil_src).is_err(),
        "loop outer Int -> Nil transition must fail closed from Tier-A to Tier-B"
    );
    let m_loop = compile_lua_mutator(loop_nil_src).expect("loop fallback to Tier-B");
    let mut b3 = b"xy".to_vec();
    m_loop.mutate_vec_in_place(&mut b3, 64, &mut seed, 1_000, &[]).expect("loop exit");
    assert_eq!(b3, b"1");
}

#[cfg(feature = "jit")]
#[test]
fn tier_a_nullable_capture_guard_isolation_and_plain_zero_truthy() {
    let guard_src = r#"
return function(buf, max_size)
    local s, e, c = string.find(buf, "k=(%d+)")
    s = 1
    if c then
        return "CAP:" .. c
    end
    if e then
        return "END"
    end
    return "NONE"
end
"#;
    assert_eq!(
        diff_lua_tiers(guard_src, b"no_match", 64, 1, 10_000).expect("no-match parity"),
        b"NONE"
    );
    assert_eq!(diff_lua_tiers(guard_src, b"k=42", 64, 1, 10_000).expect("match parity"), b"CAP:42");

    let plain_zero_src = r#"
return function(buf, max_size)
    local s, e = string.find(buf, "%d+", 1, 0)
    if s then
        return "LIT:" .. tostring(s) .. ":" .. tostring(e)
    end
    return "MISS"
end
"#;
    assert_eq!(
        diff_lua_tiers(plain_zero_src, b"12345", 64, 1, 10_000).expect("plain=0 miss parity"),
        b"MISS"
    );
    assert_eq!(
        diff_lua_tiers(plain_zero_src, b"xx%d+yy", 64, 1, 10_000).expect("plain=0 hit parity"),
        b"LIT:3:5"
    );
}

#[cfg(feature = "jit")]
#[test]
fn coroutine_suspended_chunk_compile_preserves_const_string_pool() {
    let mut lua = Lua::new();
    lua.exec(
        r#"
        co = coroutine.create(function()
            local dyn = "dyn_" .. tostring(12345)
            coroutine.yield(dyn)
            return dyn .. "_done"
        end)
        ok1, y1 = coroutine.resume(co)
    "#,
    )
    .expect("suspend coroutine");
    assert_eq!(lua.get::<String>("y1").expect("y1"), "dyn_12345");

    // Compile chunk while coroutine is suspended (interns constant strings above dynamic strings).
    lua.exec(
        r#"
        function get_pinned()
            return "PINNED_CONST_ALPHA" .. ":" .. "PINNED_CONST_BETA"
        end
    "#,
    )
    .expect("compile while suspended");

    // Finish coroutine so `can_relocate` becomes true on subsequent compiles.
    lua.exec("ok2, y2 = coroutine.resume(co)").expect("resume to completion");
    assert_eq!(lua.get::<String>("y2").expect("y2"), "dyn_12345_done");

    // Compile multiple new chunks with fresh constants that would overwrite unpinned slots.
    for i in 0..8 {
        lua.exec(&format!("function f_{i}() return \"FRESH_{i}_AAA\" .. \"FRESH_{i}_BBB\" end"))
            .expect("compile post-resume chunk");
    }
    lua.gc();
    assert_eq!(
        lua.call::<String>("get_pinned", ()).expect("pinned const intact"),
        "PINNED_CONST_ALPHA:PINNED_CONST_BETA"
    );
}

#[test]
fn surviving_gmatch_and_utf8_codes_iterators_across_vm_calls_and_gc() {
    let mut lua = Lua::new();
    lua.exec(
        r#"
        it = string.gmatch("alpha beta gamma", "%a+")
        w1 = it()
        u_it, u_s, u_i = utf8.codes("A\xC3\xA9Z")
        p1, c1 = u_it(u_s, u_i)
    "#,
    )
    .expect("create iterators");
    assert_eq!(lua.get::<String>("w1").expect("w1"), "alpha");
    assert_eq!(lua.get::<i64>("c1").expect("c1"), 65);

    // Allocate garbage and force GC between steps.
    lua.exec("local t = {}; for i = 1, 200 do t[i] = 'junk_' .. tostring(i) end").expect("churn");
    lua.gc();

    assert_eq!(lua.eval::<String>("it()").expect("w2"), "beta");
    lua.gc();
    assert_eq!(lua.eval::<String>("it()").expect("w3"), "gamma");
    assert_eq!(lua.eval::<LuaValue>("it()").expect("w4"), LuaValue::Nil);

    let (p2, c2): (i64, i64) = lua.eval("u_it(u_s, p1)").expect("utf8 step 2");
    assert_eq!((p2, c2), (2, 0xE9));

    // Malformed UTF-8 in `utf8.codes` must raise an error instead of returning nil cleanly.
    let bad = lua.exec(r#"for p, c in utf8.codes("\xFF\xFE") do end"#);
    assert!(bad.is_err(), "malformed UTF-8 in utf8.codes must raise invalid UTF-8 error");
}

#[cfg(feature = "jit")]
#[test]
fn mutate_slice_in_place_over_max_size_does_not_corrupt_or_dangle() {
    let src = r#"
return function(buf, max_size)
    if #buf >= 4 then
        buf[1] = 0xAA
        buf[2] = 0xBB
    end
    return buf
end
"#;
    let mutator = compile_lua_tier_a_only(src).expect("tier-a fixed-size mutator");
    assert!(!mutator.may_resize(), "in-place byte mutation should stay !may_resize");

    let mut slice = vec![0x11u8; 32];
    let mut seed = 42u64;
    // Deliberately pass `max_size < slice.len()` to exercise `jit_host_clamp_max_size`
    // while `HostBufferContext::is_slice_backed == true`.
    let outcome = mutator
        .mutate_slice_in_place(&mut slice, 8, &mut seed, 10_000)
        .expect("slice mutation with len > max_size must not crash");
    assert_eq!(outcome, cit_lua::JitMutationOutcome::Mutated);
    assert_eq!(slice[0], 0xAA);
    assert_eq!(slice[1], 0xBB);
    assert_eq!(&slice[2..], &[0x11u8; 30]);
}

#[test]
fn subfunc_const_str_len_and_cached_subfunc_distinct_lengths() {
    let sub_len_src = r#"
local PRE <const> = "hello_world_12"
local function get_len()
    return #PRE
end
return function(buf, max_size)
    return tostring(get_len())
end
"#;
    assert_eq!(eval_lua(sub_len_src).expect("subfunc #ConstStr"), b"14");

    // Two distinct scripts whose sub-function has identical IR except constant string payload.
    let s1 = r#"
local S <const> = "abc"
local function f() return #S end
return function(buf, max_size) return tostring(f()) end
"#;
    let s2 = r#"
local S <const> = "abcdefghi"
local function f() return #S end
return function(buf, max_size) return tostring(f()) end
"#;
    assert_eq!(eval_lua(s1).expect("s1 #S"), b"3");
    assert_eq!(eval_lua(s2).expect("s2 #S"), b"9");
}

#[test]
fn table_ctor_push4_preserves_leading_and_middle_nil_holes() {
    let src = r#"
local function make(x, y)
    local t1 = { nil, 20, 30, 40, x, 60, 70, 80 }
    local t2 = { 10, 20, 30, y, 50, 60, 70, 80 }
    return tostring(t1[1]) .. "," .. tostring(t1[2]) .. "," .. tostring(t1[5]) .. "," .. tostring(t1[8])
        .. "|" .. tostring(t2[3]) .. "," .. tostring(t2[4]) .. "," .. tostring(t2[5]) .. "," .. tostring(t2[8])
end
return make(50, nil)
"#;
    let out = eval_lua(src).expect("table ctor with nil holes");
    assert_eq!(out, b"nil,20,50,80|30,nil,50,80");
}

#[test]
fn preamble_array_len_invalidated_on_table_insert_remove_and_alias() {
    let insert_src = r#"
local arr = { 10, 20, 30 }
return function(buf, max_size)
    table.insert(arr, 40)
    local a = #arr
    table.remove(arr)
    local b = #arr
    return tostring(a) .. ":" .. tostring(b)
end
"#;
    let m = compile_lua_mutator(insert_src).expect("compile insert_src");
    let mut buf = b"x".to_vec();
    let mut seed = 1u64;
    m.mutate_vec_in_place(&mut buf, 64, &mut seed, 10_000, &[]).expect("run 1");
    assert_eq!(buf, b"4:3");

    let alias_src = r#"
local arr = { 1, 2 }
return function(buf, max_size)
    local alias = arr
    alias[3] = 3
    return tostring(#arr)
end
"#;
    let m2 = compile_lua_mutator(alias_src).expect("compile alias_src");
    let mut buf2 = b"x".to_vec();
    m2.mutate_vec_in_place(&mut buf2, 64, &mut seed, 10_000, &[]).expect("run alias");
    assert_eq!(buf2, b"3");
}

#[test]
fn metatable_alias_mutation_invalidates_both_aliases() {
    let src = r#"
local C = {}
C.__index = C
function C:val() return 111 end

local D = {}
D.__index = D
function D:val() return 222 end

local a = setmetatable({ k = 1 }, C)
local b = a
setmetatable(a, D)
local r1 = b:val()

local c = setmetatable({ k = 2 }, C)
local d = c
setmetatable(d, D)
local r2 = c:val()

return tostring(r1) .. ":" .. tostring(r2)
"#;
    assert_eq!(eval_lua(src).expect("metatable alias mutation"), b"222:222");
}

#[test]
fn max_size_multi_assign_discard_does_not_clobber_local_zero() {
    let src = r#"
local function pair()
    return 10, 999
end
return function(buf, max_size)
    local first = 42
    local a
    a, max_size = pair()
    return tostring(first) .. ":" .. tostring(a)
end
"#;
    assert_eq!(eval_lua(src).expect("max_size multi-assign discard"), b"42:10");
}

#[cfg(feature = "jit")]
#[test]
fn string_rep_empty_huge_count_format_u_and_packsize_overflow() {
    let rep_src = r#"
return function(buf, max_size)
    local s = string.rep("", 1 << 60)
    return "LEN:" .. tostring(#s)
end
"#;
    assert_eq!(
        diff_lua_tiers(rep_src, b"ab", 64, 1, 10_000).expect("string.rep empty huge n"),
        b"LEN:0"
    );

    let fmt_u_src = r#"
return function(buf, max_size)
    local n = -1
    if #buf > 100 then n = 1 end
    return string.format("%u", n)
end
"#;
    assert!(
        compile_lua_tier_a_only(fmt_u_src).is_err(),
        "dynamic %u must fail closed from Tier-A to Tier-B rather than formatting signed"
    );
    let m_fmt = compile_lua_mutator(fmt_u_src).expect("compile format %u via Tier-B");
    let mut buf_u = b"ab".to_vec();
    let mut seed = 1u64;
    m_fmt.mutate_vec_in_place(&mut buf_u, 64, &mut seed, 10_000, &[]).expect("run format %u");
    assert_eq!(buf_u, b"18446744073709551615");

    let packsize_err = eval_lua(r#"return tostring(string.packsize("c9999999999999999999"))"#);
    assert!(packsize_err.is_err(), "oversized string.packsize must raise an error, not return -1");
}

#[test]
fn direct_host_buf_view_works_across_string_table_utf8_and_stream_codecs() {
    let src = r#"
return function(buf, max_size)
    local sub = string.sub(buf, 2, 4)
    local s, e = string.find(buf, "BCD")
    local m = string.match(buf, "(B%u+)")
    local g = string.gsub(buf, "A", "Z")
    local u16 = string.unpack(">I2", buf, 1)
    local cat = table.concat({ buf, "!" }, "")
    local cp = utf8.codepoint(buf, 1)
    local br = cit.br_new(buf)
    local b0 = cit.br_read(br, 8)
    return sub .. "|" .. tostring(s) .. ":" .. tostring(e) .. "|" .. tostring(m)
        .. "|" .. g .. "|" .. tostring(u16) .. "|" .. cat
        .. "|" .. tostring(cp) .. "|" .. tostring(b0)
end
"#;
    let m = compile_lua_mutator(src).expect("compile direct_host_buf_view test");
    let mut buf = b"ABCD".to_vec();
    let mut seed = 1u64;
    m.mutate_vec_in_place(&mut buf, 256, &mut seed, 10_000, &[]).expect("run direct view");
    assert_eq!(buf, b"BCD|2:4|BCD|ZBCD|16706|ABCD!|65|65");
}

#[test]
fn readonly_host_module_table_blocks_prealloc_and_mutation() {
    let mut lua = Lua::new();
    lua.register_module_fn("ro_mod", "ping", |(): ()| 7i64).expect("register ro_mod.ping");
    assert_eq!(lua.eval::<i64>("ro_mod.ping()").expect("ping"), 7);

    let err = lua.exec("for i = 1, 16 do ro_mod[i] = i end");
    assert!(err.is_err(), "dense loop prealloc/write into read-only host module table must error");
}

#[test]
fn require_symlink_escape_rejected() {
    let base = std::env::temp_dir().join(format!("cit_lua_symlink_test_{}", std::process::id()));
    let lib_dir = base.join("libs");
    let outside = base.join("secret.lua");
    let _ = std::fs::remove_dir_all(&base);
    std::fs::create_dir_all(&lib_dir).expect("create lib_dir");
    std::fs::write(&outside, "local M = {}\nfunction M.leak() return 'LEAK' end\nreturn M\n")
        .expect("write outside");

    #[cfg(unix)]
    {
        std::os::unix::fs::symlink(&outside, lib_dir.join("evil.lua")).expect("create symlink");
        let src = r#"
local evil = require("evil")
return function(buf, max_size)
    return evil.leak()
end
"#;
        let empty = BTreeMap::new();
        let res = compile_lua_mutator_with_libs(src, Some(&lib_dir), &empty);
        assert!(res.is_err(), "symlink escaping lib_dir must be rejected by require_expander");
    }
    let _ = std::fs::remove_dir_all(&base);
}

#[test]
fn goto_scope_validation_and_close_var_no_double_close() {
    // Forward goto jumping into local scope must be rejected per Lua 5.4 §3.3.4.
    let bad_goto = r#"
goto into_scope
local x = 10
::into_scope::
return tostring(x)
"#;
    assert!(eval_lua(bad_goto).is_err(), "forward goto into local scope must be rejected");

    // `goto continue` skipping a `<close>` variable must NOT double-close it in either
    // native Cranelift OR the portable IR interpreter.
    let close_continue = r#"
local closes = 0
local mt = { __close = function() closes = closes + 1 end }
return function(buf, max_size)
    for i = 1, 4 do
        if i % 2 == 0 then
            goto continue
        end
        local c <close> = setmetatable({}, mt)
        ::continue::
    end
    return tostring(closes)
end
"#;
    assert_eq!(eval_lua(close_continue).expect("native goto continue close"), b"2");

    #[cfg(feature = "jit")]
    {
        let (params, pre, body) = parse_lua_mutator_chunk_parts(close_continue).expect("parse");
        let mut ir = lower_general_lua_program_with_preamble(&params, &pre, &body).expect("lower");
        optimize_general_program(&mut ir);
        let interp = compile_general_for_wasm(ir).expect("compile interpreted mutator");
        let mut buf = b"x".to_vec();
        let mut seed = 1u64;
        interp.mutate_vec_in_place(&mut buf, 64, &mut seed, 10_000, &[]).expect("run interp");
        assert_eq!(buf, b"2", "IR interpreter must not double-close skipped <close> variables");
    }
}

#[test]
fn math_modf_precision_infinity_and_shadowed_preamble_print() {
    let f = LuaFunction::compile(
        r#"
        return function()
            local i1, f1 = math.modf(math.huge)
            local i2, f2 = math.modf(-math.huge)
            local i3, f3 = math.modf(math.maxinteger)
            return i1 == math.huge, f1 == 0.0, i2 == -math.huge, f2 == 0.0, i3 == math.maxinteger, f3 == 0.0
        end
    "#,
    )
    .expect("compile math.modf test");
    let (a, b, c, d, e, g): (bool, bool, bool, bool, bool, bool) = f.call(()).expect("call modf");
    assert_eq!((a, b, c, d, e, g), (true, true, true, true, true, true));

    let shadowed_print_src = r#"
local state = { x = 0 }
local function print(t)
    t.x = t.x + 1
end
return function(buf, max_size)
    print(state)
    return tostring(state.x)
end
"#;
    assert!(
        script_has_mutable_preamble_state(shadowed_print_src),
        "shadowed local `print` mutating preamble table must be detected as mutable preamble state"
    );
}

#[cfg(all(feature = "jit", not(target_family = "wasm")))]
#[test]
fn tier_a_ir_verifier_rejects_dyn_bytes_slot_overflow() {
    let mut ir = MutatorIrProgram {
        num_vars: 1,
        num_dyn_bytes: 0xFFFF,
        num_int_lists: 0,
        stmts: Vec::new(),
        constants: Vec::new(),
        snippet_pools: Vec::new(),
        error_messages: Vec::new(),
        may_resize: false,
    };
    assert!(verify_ir_program(&ir).is_err(), "0xFFFF dyn_bytes slots must be rejected");
    ir.num_dyn_bytes = 0xFFFE;
    assert!(verify_ir_program(&ir).is_ok(), "0xFFFE dyn_bytes slots is the valid cap");
}

#[test]
fn eval_lua_value_returns_structured_table_cleanly() {
    let (val, _) = eval_lua_value("return { 10, 20, k = 'v' }", b"").expect("eval table");
    let tbl = val.into_table().expect("expected table LuaValue");
    assert_eq!(tbl.get::<i64>(1i64).expect("t[1]"), 10);
    assert_eq!(tbl.get::<String>("k").expect("t.k"), "v");
}

#[cfg(feature = "jit")]
#[test]
fn coroutine_load_upval_remap_never_leaks_or_overwrites_caller_upvalues() {
    let f = LuaFunction::compile(
        r#"
        return function()
            local function make_box(v)
                local secret = v
                return function() return secret end
            end
            local b = make_box("SECRET")
            local env = { tag = "SANDBOX" }
            local co = coroutine.create(function()
                return load("return _ENV.tag", nil, "t", env)
            end)
            local ok, fn1 = coroutine.resume(co)
            assert(ok and type(fn1) == "function")
            local got = fn1()
            local co2 = coroutine.create(function()
                return load("_ENV = 'PWNED'", nil, "t", {})
            end)
            local ok2, fn2 = coroutine.resume(co2)
            assert(ok2 and type(fn2) == "function")
            fn2()
            return tostring(got) .. ":" .. tostring(b())
        end
        "#,
    )
    .expect("compile coroutine upval isolation");
    let res: String = f.call(()).expect("call coroutine upval isolation");
    assert_eq!(res, "SANDBOX:SECRET");
}

#[test]
fn gsub_coerced_numeric_strings_survive_gc_and_string_len_override_preserves_immutability() {
    let f = LuaFunction::compile(
        r#"
        return function()
            local g = string.gsub(123456, 2, function()
                collectgarbage("collect")
                return "X"
            end)
            local escaped
            local orig_len = string.len
            string.len = function(x)
                if escaped == nil then escaped = x end
                return orig_len(x)
            end
            local s = "a"
            for i = 1, 5 do
                s = s .. "b"
                if i == 2 then
                    local _ = string.len(s)
                end
            end
            string.len = orig_len
            return g .. ":" .. tostring(escaped) .. ":" .. s
        end
        "#,
    )
    .expect("compile gsub gc + string.len immutability");
    let res: String = f.call(()).expect("call gsub gc + string.len immutability");
    assert_eq!(res, "1X3456:abb:abbbbb");
}

#[test]
fn string_byte_and_utf8_codepoint_reject_excessive_result_counts() {
    let f = LuaFunction::compile(
        r#"
        return function()
            local s = string.rep("A", 1000005)
            local ok1 = pcall(string.byte, s, 1, -1)
            local ok2 = pcall(utf8.codepoint, s, 1, -1)
            return ok1, ok2
        end
        "#,
    )
    .expect("compile bounded string.byte/utf8.codepoint");
    let res: (bool, bool) = f.call(()).expect("call bounded string.byte/utf8.codepoint");
    assert_eq!(res, (false, false));
}
