//! Gate-R soundness, ISO Lua 5.4 parity, and Tier-B performance edge-case tests
//! covering A2, A5, A8, A11-A16, C3, C5-C9, C11, C12, inline table/string/arith ICs,
//! unboxed local `f64` SSA, mutable-field SRA, helper inlining, direct sub-func calls,
//! dirty `JitStateMap` sync, and batched W^X compilation.

use std::collections::BTreeMap;
#[cfg(feature = "jit")]
use std::sync::atomic::{AtomicUsize, Ordering};

#[cfg(all(feature = "jit", not(target_family = "wasm")))]
use cit_lua::jit::mutator_jit::general::codegen::compile_general_to_cranelift;
#[cfg(feature = "jit")]
use cit_lua::jit::mutator_jit::general::stream_codecs::{
    BitReaderBuf, ByteWriterBuf, ChunkLenKind, ChunkTrailerChecksum,
};
use cit_lua::jit::mutator_jit::general::INVALID_CACHE_TAG;
#[cfg(all(feature = "jit", not(target_family = "wasm")))]
use cit_lua::jit::mutator_jit::general::{
    GeneralExpr, GeneralFuncIr, GeneralIrProgram, GeneralStmt,
};
#[cfg(feature = "jit")]
use cit_lua::jit::mutator_jit::register_host_fuzzer_hooks;
use cit_lua::jit::mutator_jit::{JitMutatorError, JitPersistentKey, JitPersistentVal, JitStateMap};
use cit_lua::lua::{compile_lua, eval_lua, eval_lua_value_with_arg, eval_lua_with_input, LuaValue};
#[cfg(feature = "jit")]
use cit_lua::lua::{compile_lua_tier_b_only, diff_lua_tiers, eval_lua_value};

#[test]
fn test_a2_zero_index_and_len_raise_clean_type_errors() {
    assert_eq!(INVALID_CACHE_TAG, 0xFFFF_FFFF_FFFF_FFFF);

    let r_get = eval_lua("local t = 0; return t['']");
    assert!(matches!(r_get, Err(JitMutatorError::RuntimeError(_))), "got: {r_get:?}");

    let r_set = eval_lua("local t = 0; t[''] = 42; return 'bad'");
    assert!(matches!(r_set, Err(JitMutatorError::RuntimeError(_))), "got: {r_set:?}");

    let r_len = eval_lua("return tostring(#(0))");
    assert!(matches!(r_len, Err(JitMutatorError::RuntimeError(_))), "got: {r_len:?}");

    let r_arr_get = eval_lua("local t = 0; return tostring(t[1])");
    assert!(matches!(r_arr_get, Err(JitMutatorError::RuntimeError(_))), "got: {r_arr_get:?}");

    let r_arr_set = eval_lua("local t = 0; t[1] = 7; return 'bad'");
    assert!(matches!(r_arr_set, Err(JitMutatorError::RuntimeError(_))), "got: {r_arr_set:?}");
}

#[cfg(all(feature = "jit", not(target_family = "wasm")))]
#[test]
fn test_a5_compile_general_validates_all_ir_indices() {
    let base_func = GeneralFuncIr {
        num_vars: 1,
        num_params: 0,
        param_vars: Vec::new(),
        param_upvals: Vec::new(),
        local_upvals: Vec::new(),
        is_vararg: false,
        num_labels: 0,
        debug_name: None,
        linedefined: 0,
        lastlinedefined: 0,
        param_names: Vec::new(),
        local_debug: Vec::new(),
        stmts: Vec::new(),
    };
    let make_prog =
        |main_stmts: Vec<GeneralStmt>, sub_funcs: Vec<GeneralFuncIr>| GeneralIrProgram {
            main_func: GeneralFuncIr { stmts: main_stmts, ..base_func.clone() },
            sub_funcs,
            num_upvalues: 1,
            num_persistent_upvalues: 0,
            uses_cross_call_state: false,
            uses_testcase_state: false,
            constants: vec![Vec::new()],
            uses_donors: false,
            upval_names: Vec::new(),
        };

    // OOB upvalue read & write
    assert!(compile_general_to_cranelift(make_prog(
        vec![GeneralStmt::Return(vec![GeneralExpr::Upval(5)])],
        Vec::new(),
    ))
    .is_err());
    assert!(compile_general_to_cranelift(make_prog(
        vec![GeneralStmt::AssignUpval { upval: 1, expr: GeneralExpr::Int(1) }],
        Vec::new(),
    ))
    .is_err());

    // OOB var read & write
    assert!(compile_general_to_cranelift(make_prog(
        vec![GeneralStmt::Return(vec![GeneralExpr::Var(1)])],
        Vec::new(),
    ))
    .is_err());
    assert!(compile_general_to_cranelift(make_prog(
        vec![GeneralStmt::AssignVar { var: 9, expr: GeneralExpr::Int(1) }],
        Vec::new(),
    ))
    .is_err());

    // OOB ConstStr sid
    assert!(compile_general_to_cranelift(make_prog(
        vec![GeneralStmt::Return(vec![GeneralExpr::ConstStr(3)])],
        Vec::new(),
    ))
    .is_err());

    // OOB proto_id
    assert!(compile_general_to_cranelift(make_prog(
        vec![GeneralStmt::Return(vec![GeneralExpr::ClosureNew { proto_id: 0 }])],
        Vec::new(),
    ))
    .is_err());

    // OOB local_upvals / param_upvals in sub_func
    let bad_sub = GeneralFuncIr { local_upvals: vec![7], ..base_func.clone() };
    assert!(compile_general_to_cranelift(make_prog(Vec::new(), vec![bad_sub])).is_err());

    let bad_param_uv = GeneralFuncIr {
        num_params: 1,
        param_vars: vec![0],
        param_upvals: vec![(0, 99)],
        ..base_func.clone()
    };
    assert!(compile_general_to_cranelift(make_prog(Vec::new(), vec![bad_param_uv])).is_err());

    // OOB num_persistent_upvalues > num_upvalues
    let mut bad_persist = make_prog(Vec::new(), Vec::new());
    bad_persist.num_persistent_upvalues = 4;
    assert!(compile_general_to_cranelift(bad_persist).is_err());
}

#[cfg(feature = "jit")]
#[test]
fn test_a8_a16_1_c8_coroutines_call_depth_close_isyieldable_and_reentrant_scratch(
) -> Result<(), Box<dyn std::error::Error>> {
    // A16.1: Suspended coroutines yielding from deep stacks must not leak call_depth.
    let out = eval_lua(
        r#"
        local function d4() coroutine.yield("y") return "done" end
        local function d3() return d4() end
        local function d2() return d3() end
        local function d1() return d2() end

        local cos = {}
        for i = 1, 30 do
            local co = coroutine.create(d1)
            local ok, v = coroutine.resume(co)
            assert(ok and v == "y")
            cos[i] = co
        end
        local function recurse(n)
            if n <= 0 then return 0 end
            return 1 + recurse(n - 1)
        end
        local depth_ok = recurse(40)
        local finished = 0
        for i = 1, 30 do
            local ok, v = coroutine.resume(cos[i])
            assert(ok and v == "done")
            finished = finished + 1
        end
        return tostring(depth_ok) .. ":" .. tostring(finished)
        "#,
    )?;
    assert_eq!(out, b"40:30");

    // C8: coroutine.close on errored dead coroutine returns (false, err_obj); second close returns true.
    let close_out = eval_lua(
        r#"
        local co = coroutine.create(function()
            error({ code = 77, msg = "boom" })
        end)
        local ok_r, err_r = coroutine.resume(co)
        assert(not ok_r and type(err_r) == "table" and err_r.code == 77)
        assert(coroutine.status(co) == "dead")
        local ok_c1, err_c1 = coroutine.close(co)
        assert(ok_c1 == false and type(err_c1) == "table" and err_c1.code == 77)
        local ok_c2 = coroutine.close(co)
        assert(ok_c2 == true)

        assert(coroutine.isyieldable() == false)
        local co2 = coroutine.create(function()
            return coroutine.isyieldable()
        end)
        assert(coroutine.isyieldable(co2) == true)
        local ok_y, in_co_y = coroutine.resume(co2)
        assert(ok_y and in_co_y == true)

        local ok_bad1 = pcall(coroutine.isyieldable, 123)
        local ok_bad2 = pcall(coroutine.isyieldable, "not_thread")
        local ok_bad3 = pcall(coroutine.isyieldable, {})
        local ok_bad4 = pcall(coroutine.isyieldable, nil)
        assert(not ok_bad1 and not ok_bad2 and not ok_bad3 and not ok_bad4)
        return "ok"
        "#,
    )?;
    assert_eq!(close_out, b"ok");

    // A8: Re-entrant HOST_DYN_SCRATCH via host callback invoking eval_lua_value on the same thread.
    static REENTRY_CALLS: AtomicUsize = AtomicUsize::new(0);
    fn reentrant_havoc(
        buf: &mut Vec<u8>,
        _seed: &mut u64,
        _rounds: i64,
        _start: i64,
        _end: i64,
        _max_size: usize,
        _donors: &[Vec<u8>],
    ) -> bool {
        REENTRY_CALLS.fetch_add(1, Ordering::Relaxed);
        let (inner, _) = eval_lua_value("local t = { a = 19, b = 23 }; return t.a + t.b", b"inner")
            .expect("re-entrant eval_lua_value must not panic on HOST_DYN_SCRATCH");
        assert_eq!(inner, LuaValue::Int(42));
        buf.extend_from_slice(b"_RE");
        true
    }
    fn noop_kraft(_src: &[u8], _max_bits: i64, _out: &mut Vec<u8>) {}

    register_host_fuzzer_hooks(reentrant_havoc, noop_kraft);
    let before = REENTRY_CALLS.load(Ordering::Relaxed);
    let (outer_val, _) = eval_lua_value(
        r#"
        return function(buf, max_size)
            local keep = { tag = "outer" }
            local h = luafl.havoc(buf, 1, 1, -1)
            return keep.tag .. ":" .. h
        end
        "#,
        b"seed",
    )?;
    assert!(REENTRY_CALLS.load(Ordering::Relaxed) > before);
    assert_eq!(outer_val, LuaValue::Bytes(b"outer:seed_RE".to_vec()));
    Ok(())
}

#[test]
fn test_a11_state_store_clamping_pristine_reset_hybrid_module_and_bounds(
) -> Result<(), Box<dyn std::error::Error>> {
    // Bounds check on JitPersistentVal::as_int
    assert_eq!(JitPersistentVal::Float(0.0).as_int(), Some(0));
    assert_eq!(JitPersistentVal::Float(-0.0).as_int(), Some(0));
    assert_eq!(JitPersistentVal::Float(i64::MIN as f64).as_int(), Some(i64::MIN));
    assert_eq!(JitPersistentVal::Float(9_223_372_036_854_775_808.0).as_int(), None);
    assert_eq!(JitPersistentVal::Float(1e30).as_int(), None);
    assert_eq!(JitPersistentVal::Float(-1e30).as_int(), None);
    assert_eq!(JitPersistentVal::Float(f64::NAN).as_int(), None);
    assert_eq!(JitPersistentVal::Float(f64::INFINITY).as_int(), None);

    // Oversized stale state.upvalues must NOT clobber read-only preamble closures/constants,
    // fresh JitStateMap::new() must start from pristine mutable preamble tables,
    // and hybrid module tables with closures + metatable must preserve both across re-hydration!
    let script = r#"
        local M = setmetatable({ n = 0, items = { "init" } }, { __index = { base = 100 } })
        function M.step(tag)
            M.n = M.n + 1
            M.items[#M.items + 1] = tag
            return M.base + M.n
        end
        local RO = { magic = 777 }
        local function ro_fn(x) return x + RO.magic end
        return function(buf, max_size)
            local v = M.step(buf)
            return string.format("%d:%d:%s:%d", v, #M.items, table.concat(M.items, ","), ro_fn(1))
        end
    "#;
    let jit = compile_lua(script)?;
    assert_eq!(jit.num_persistent_upvalues(), 1);

    // 1. Pre-populate a stale state with extra bogus upvalues in slots 1..5:
    let mut stale_state = JitStateMap::new();
    stale_state.upvalues = vec![
        JitPersistentVal::Table {
            array: Vec::new(),
            map: vec![
                (
                    JitPersistentKey::Bytes(b"items".to_vec()),
                    JitPersistentVal::Table {
                        array: vec![
                            JitPersistentVal::Bytes(b"init".to_vec()),
                            JitPersistentVal::Bytes(b"prev".to_vec()),
                        ],
                        map: Vec::new(),
                    },
                ),
                (JitPersistentKey::Bytes(b"n".to_vec()), JitPersistentVal::Int(5)),
            ],
        },
        JitPersistentVal::Int(999_999),
        JitPersistentVal::Bytes(b"clobber".to_vec()),
        JitPersistentVal::Bool(false),
    ];
    let mut seed = 1u64;
    let mut b1 = b"a".to_vec();
    jit.mutate_vec_with_states_in_place(
        &mut b1,
        256,
        &mut seed,
        20_000,
        &[],
        (Some(&mut stale_state), None),
    )?;
    assert_eq!(String::from_utf8(b1)?, "106:3:init,prev,a:778");

    // 2. Run SAME compiled mutator with a brand-new JitStateMap::new(): must see pristine M!
    let mut fresh_state = JitStateMap::new();
    let mut b2 = b"x".to_vec();
    jit.mutate_vec_with_states_in_place(
        &mut b2,
        256,
        &mut seed,
        20_000,
        &[],
        (Some(&mut fresh_state), None),
    )?;
    assert_eq!(String::from_utf8(b2)?, "101:2:init,x:778");

    // 3. Re-run with fresh_state: must advance from 1 -> 2 while keeping M.step and M.base!
    let mut b3 = b"y".to_vec();
    jit.mutate_vec_with_states_in_place(
        &mut b3,
        256,
        &mut seed,
        20_000,
        &[],
        (Some(&mut fresh_state), None),
    )?;
    assert_eq!(String::from_utf8(b3)?, "102:3:init,x,y:778");

    // 4. Deeply nested JitPersistentVal (> MAX_PERSIST_TABLE_DEPTH) must not stack-overflow.
    let mut deep = JitPersistentVal::Int(1);
    for _ in 0..64 {
        deep = JitPersistentVal::Table { array: vec![deep], map: Vec::new() };
    }
    let mut deep_state = JitStateMap::new();
    deep_state.set_str("deep", deep);
    let deep_jit =
        compile_lua("return function(buf) local d = cit.meta_get('deep'); return type(d) end")?;
    let mut bd = b"q".to_vec();
    deep_jit.mutate_vec_with_states_in_place(
        &mut bd,
        64,
        &mut seed,
        10_000,
        &[],
        (Some(&mut deep_state), None),
    )?;
    assert_eq!(bd, b"table");
    Ok(())
}

#[test]
fn test_a12_optimizer_and_sra_soundness() -> Result<(), Box<dyn std::error::Error>> {
    // 1. Mutating class method inside a sub-function must invalidate static class resolution.
    let sub_mut_cls = eval_lua(
        r#"
        local C = {}
        C.__index = C
        C.val = function(self) return 1 end
        local function patch_class()
            C.val = function(self) return 99 end
        end
        patch_class()
        local obj = setmetatable({ x = 5 }, C)
        return tostring(obj:val())
        "#,
    )?;
    assert_eq!(sub_mut_cls, b"99");

    // 2. Passing class table to rawset / setmetatable / unknown call must disqualify it.
    let rawset_cls = eval_lua(
        r#"
        local C = {}
        C.__index = C
        C.get = function(self) return "old" end
        rawset(C, "get", function(self) return "new" end)
        local obj = setmetatable({ a = 1 }, C)
        return obj:get()
        "#,
    )?;
    assert_eq!(rawset_cls, b"new");

    // 3. Binary metamethod: LHS with its own __add must take priority over RHS static class!
    let lhs_prio = eval_lua(
        r#"
        local R = {}
        R.__index = R
        function R.__add(a, b) return "RHS_WRONG" end
        local function make_lhs()
            return setmetatable({}, { __add = function(a, b) return "LHS_WINS" end })
        end
        local lhs = make_lhs()
        local rhs = setmetatable({ v = 1 }, R)
        return lhs + rhs
        "#,
    )?;
    assert_eq!(lhs_prio, b"LHS_WINS");

    // 4. Nil field in setmetatable({ x = nil }, { __index = fn }).x MUST invoke __index!
    let nil_idx = eval_lua(
        r#"
        local r1 = setmetatable({ x = nil }, { __index = function(_, k) return "idx:" .. k end }).x
        local maybe_nil = nil
        local t2 = setmetatable({ x = maybe_nil, y = 10 }, { __index = function(_, k) return "dyn:" .. k end })
        return r1 .. "|" .. t2.x .. "|" .. tostring(t2.y)
        "#,
    )?;
    assert_eq!(nil_idx, b"idx:x|dyn:x|10");

    // 5. Dead setmetatable({}, non_table) and { [0/0] = 1 } MUST NOT be eliminated by DCE!
    assert!(eval_lua("local unused = setmetatable({}, 123); return 'bad'").is_err());
    assert!(eval_lua("local unused = setmetatable({}, 'str'); return 'bad'").is_err());
    assert!(eval_lua("local unused = { [0/0] = 1 }; return 'bad'").is_err());
    Ok(())
}

#[test]
fn test_a13_a14_a15_a16_2_string_index_custom_len_oom_and_loop_upvals(
) -> Result<(), Box<dyn std::error::Error>> {
    // A13: s[k] = v raises error; table.insert("s", v) raises error; ("hello").sub / ["byte"] resolve via string lib.
    let err_s_set = eval_lua("local s = 'hello'; s[1] = 65; return s").unwrap_err().to_string();
    assert!(err_s_set.contains("attempt to index a string value"), "got: {err_s_set}");

    let err_s_field = eval_lua("local s = 'hello'; s.foo = 1; return s").unwrap_err().to_string();
    assert!(err_s_field.contains("attempt to index a string value"), "got: {err_s_field}");

    let err_ins = eval_lua("table.insert('hello', 65); return 'bad'").unwrap_err().to_string();
    assert!(
        err_ins.contains("bad argument #1 to 'insert' (table expected, got string)"),
        "got: {err_ins}"
    );

    let str_mt = eval_lua(
        r#"
        local sub_fn = ("hello").sub
        local byte_fn = ("hello")["byte"]
        local s = "abcdef"
        return sub_fn(s, 2, 4) .. ":" .. tostring(byte_fn(s, 3)) .. ":" .. s.upper("hi") .. ":" .. tostring(("x").missing)
        "#,
    )?;
    assert_eq!(str_mt, b"bcd:99:HI:nil");

    // A14: Custom __len on buf returning negative / float / non-number in `for i = 1, #buf`.
    let neg_len = eval_lua(
        r#"
        return function(buf)
            buf = setmetatable({}, { __len = function() return -5 end })
            local ran = 0
            for i = 1, #buf do ran = ran + 1 end
            return tostring(ran)
        end
        "#,
    )?;
    assert_eq!(neg_len, b"0");

    let str_len_err = eval_lua(
        r#"
        return function(buf)
            buf = setmetatable({}, { __len = function() return "not_a_number" end })
            for i = 1, #buf do end
            return "bad"
        end
        "#,
    );
    assert!(str_len_err.is_err(), "non-numeric __len in for limit must raise error");

    // A15: Exceeding MAX_ARENA_ITEMS raises clean "not enough memory" without overwriting live strings.
    let uncaught_oom = eval_lua_with_input(
        r#"
        local t = {}
        for i = 1, 70000 do t[i] = "u" .. tostring(i) end
        return "unreachable"
        "#,
        b"",
        1024,
        1,
        500_000,
    );
    let oom_msg = uncaught_oom.expect_err("70k live strings must hit arena OOM").to_string();
    assert!(oom_msg.contains("not enough memory"), "got: {oom_msg}");

    let (oom_caught, _) = eval_lua_value_with_arg(
        r#"
        local first = "SENTINEL_" .. "KEEP"
        local ok, err = pcall(function()
            local t = {}
            for i = 1, 70000 do
                t[i] = "s" .. tostring(i)
            end
        end)
        return (not ok) and (err == "not enough memory") and (first == "SENTINEL_KEEP")
        "#,
        &LuaValue::Nil,
        1024,
        1,
        500_000,
        None,
        &BTreeMap::new(),
    )?;
    assert_eq!(oom_caught, LuaValue::Bool(true));
    Ok(())
}

#[test]
fn test_a16_2_fresh_upvalue_cell_per_loop_iteration() -> Result<(), Box<dyn std::error::Error>> {
    let loop_caps = eval_lua(
        r#"
        local fr = {}
        for i = 1, 3 do
            fr[i] = function() return i end
        end

        local fi = {}
        for k, v in ipairs({ "a", "b", "c" }) do
            fi[k] = function() return tostring(k) .. v end
        end

        local fw = {}
        local w = 0
        while w < 3 do
            w = w + 1
            local cur = w * 10
            fw[w] = function(d) cur = cur + d; return cur end
        end

        local rp = {}
        local r = 0
        repeat
            r = r + 1
            local rv = r * 100
            rp[r] = function() return rv end
        until rv == 300

        return string.format(
            "%d,%d,%d|%s,%s,%s|%d,%d,%d,%d|%d,%d,%d",
            fr[1](), fr[2](), fr[3](),
            fi[1](), fi[2](), fi[3](),
            fw[1](1), fw[1](2), fw[2](5), fw[3](0),
            rp[1](), rp[2](), rp[3]()
        )
        "#,
    )?;
    assert_eq!(loop_caps, b"1,2,3|1a,2b,3c|11,13,25,30|100,200,300");
    Ok(())
}

#[test]
fn test_c3_c5_c6_c7_c9_c11_c12_lua54_parity() -> Result<(), Box<dyn std::error::Error>> {
    // C3: math.random(0), empty intervals, full [mininteger, maxinteger] span.
    let rnd_out = eval_lua(
        r#"
        local r0 = math.random(0)
        assert(math.type(r0) == "integer")
        local r_full = math.random(math.mininteger, math.maxinteger)
        assert(math.type(r_full) == "integer")
        local r_lo = math.random(math.mininteger, math.mininteger + 3)
        assert(r_lo >= math.mininteger and r_lo <= math.mininteger + 3)
        local r_hi = math.random(math.maxinteger - 3, math.maxinteger)
        assert(r_hi >= math.maxinteger - 3 and r_hi <= math.maxinteger)
        assert(not pcall(math.random, -1))
        assert(not pcall(math.random, 10, 5))
        assert(not pcall(math.random, math.maxinteger, math.mininteger))
        return "ok"
        "#,
    )?;
    assert_eq!(rnd_out, b"ok");

    // C5: numeric for step == 0, maxinteger/mininteger wrap prevention, string bound coercion.
    let for_out = eval_lua(
        r#"
        local ok0 = pcall(function() for i = 1, 5, 0 do end end)
        assert(not ok0)
        local ok0f = pcall(function() for i = 1.0, 5.0, 0.0 do end end)
        assert(not ok0f)

        local hi_cnt = 0
        for i = math.maxinteger - 2, math.maxinteger, 1 do
            hi_cnt = hi_cnt + 1
        end
        local hi_big_step = 0
        for i = math.maxinteger - 3, math.maxinteger, 10 do
            hi_big_step = hi_big_step + 1
        end
        local lo_cnt = 0
        for i = math.mininteger + 2, math.mininteger, -1 do
            lo_cnt = lo_cnt + 1
        end
        local lo_big_step = 0
        for i = math.mininteger + 3, math.mininteger, -10 do
            lo_big_step = lo_big_step + 1
        end
        local str_vals = {}
        for i = "2", "10", "3" do
            str_vals[#str_vals + 1] = tostring(i)
        end
        return string.format(
            "%d:%d:%d:%d:%s",
            hi_cnt, hi_big_step, lo_cnt, lo_big_step, table.concat(str_vals, ",")
        )
        "#,
    )?;
    assert_eq!(for_out, b"3:1:3:1:2,5,8");

    // C6: Local shadowing of pairs and ipairs in generic for loops.
    let shadow_out = eval_lua(
        r#"
        local function pairs(t)
            local done = false
            return function()
                if done then return nil end
                done = true
                return "shadow_k", t.v * 2
            end
        end
        local function ipairs(t)
            local done = false
            return function()
                if done then return nil end
                done = true
                return 99, "shadow_i"
            end
        end
        local out = {}
        for k, v in pairs({ v = 21 }) do
            out[#out + 1] = k .. "=" .. tostring(v)
        end
        for i, v in ipairs({ "ignored" }) do
            out[#out + 1] = tostring(i) .. "=" .. v
        end
        return table.concat(out, "|")
        "#,
    )?;
    assert_eq!(shadow_out, b"shadow_k=42|99=shadow_i");

    // C7: Non-string error DynVal preserved in pcall/xpcall, and xpcall requires a Lua/C function msgh.
    let err_out = eval_lua(
        r#"
        local ok1, e1 = pcall(error, { code = 404, tag = "nf" })
        assert(not ok1 and type(e1) == "table" and e1.code == 404 and e1.tag == "nf")
        local ok2, e2 = pcall(error, 12345)
        assert(not ok2 and e2 == 12345)
        local handler_obj = setmetatable({ prefix = "MT:" }, {
            __call = function(self, err)
                return { wrapped = self.prefix .. tostring(err.code) }
            end
        })
        assert(not pcall(xpcall, function() error({ code = 500 }) end, handler_obj))
        local ok3, e3 = xpcall(function() error({ code = 500 }) end, function(err)
            return { wrapped = "FN:" .. tostring(err.code) }
        end)
        assert(not ok3 and type(e3) == "table" and e3.wrapped == "FN:500")
        return "ok"
        "#,
    )?;
    assert_eq!(err_out, b"ok");
    Ok(())
}

#[cfg(feature = "jit")]
#[test]
fn test_c9_c11_c12_format_canonical_keys_leb128_and_bitreader(
) -> Result<(), Box<dyn std::error::Error>> {
    // C9: string.format float specs > 128 bytes without truncation, 2-digit Lua 5.4 precision cap,
    // and always using '.' decimal point.
    let fmt_out = eval_lua(
        r#"
        local p500 = string.format("%.0f", 2.0 ^ 500)
        local prec = string.format("%.99f", 1.5)
        assert(not pcall(string.format, "%.150f", 1.5))
        local hex_rt = tonumber(string.format("%q", math.pi)) == math.pi
        return string.format(
            "%d:%s:%s:%d:%s:%s:%s",
            #p500,
            string.sub(p500, 1, 6),
            string.sub(p500, -5),
            #prec,
            string.sub(prec, 1, 5),
            string.sub(prec, -3),
            tostring(hex_rt)
        )
        "#,
    )?;
    assert_eq!(fmt_out, b"151:327339:89376:101:1.500:000:true");

    // C11: NaN key rejection and Float(1.0) -> Int(1) canonicalization in LuaValue::Table & JitStateMap.
    let tbl_arg = LuaValue::Table {
        array: Vec::new(),
        map: vec![
            (LuaValue::Float(f64::NAN), LuaValue::Int(999)),
            (LuaValue::Float(1.0), LuaValue::Bytes(b"one".to_vec())),
            (LuaValue::Float(5.0), LuaValue::Bytes(b"five".to_vec())),
            (LuaValue::Float(-0.0), LuaValue::Bytes(b"zero".to_vec())),
        ],
    };
    let (canon_res, _) = eval_lua_value_with_arg(
        r#"
        return function(t)
            local cnt = 0
            for _ in pairs(t) do cnt = cnt + 1 end
            return string.format("%d:%s:%s:%s", cnt, tostring(t[1]), tostring(t[5]), tostring(t[0]))
        end
        "#,
        &tbl_arg,
        256,
        1,
        10_000,
        None,
        &BTreeMap::new(),
    )?;
    assert_eq!(canon_res, LuaValue::Bytes(b"3:one:five:zero".to_vec()));

    // C12: Nested Leb128 w_end_chunk out-of-order & LIFO offset adjustment + word-chunked BitReader.
    let mut bw = ByteWriterBuf::new();
    let outer = bw.begin_chunk(b"A", ChunkLenKind::Leb128);
    let inner = bw.begin_chunk(b"B", ChunkLenKind::U16Be);
    bw.write_bytes(b"hello");
    let outer_len = bw.end_chunk(Some(outer), 0, ChunkTrailerChecksum::None);
    let inner_len = bw.end_chunk(Some(inner), 0, ChunkTrailerChecksum::None);
    assert_eq!(outer_len, 8);
    assert_eq!(inner_len, 5);
    assert_eq!(bw.bytes, b"A\x08B\x00\x05hello");

    let mut bw2 = ByteWriterBuf::new();
    let o2 = bw2.begin_chunk(b"", ChunkLenKind::Leb128);
    let i2 = bw2.begin_chunk(b"", ChunkLenKind::Leb128);
    let payload = vec![0xABu8; 130];
    bw2.write_bytes(&payload);
    assert_eq!(bw2.end_chunk(Some(i2), 0, ChunkTrailerChecksum::None), 130);
    assert_eq!(bw2.end_chunk(Some(o2), 0, ChunkTrailerChecksum::None), 132);
    assert_eq!(bw2.bytes.len(), 134);

    // Exhaustive BitReaderBuf word-chunked check (MSB & LSB, all widths 0..=64, offsets 0..16).
    let sample: Vec<u8> = (0..24u8).map(|i| i.wrapping_mul(0x9D).wrapping_add(0x37)).collect();
    for msb in [false, true] {
        let mut br = BitReaderBuf::default();
        br.init_from(&sample, msb, 1);
        for bit_pos in 0..16usize {
            for w in 0..=64usize {
                br.bit_pos = bit_pos;
                let got = br.peek_bits(w);
                let mut expected = 0u64;
                for k in 0..w {
                    let p = bit_pos + k;
                    let bit = if msb {
                        (sample[p >> 3] >> (7 - (p & 7))) & 1
                    } else {
                        (sample[p >> 3] >> (p & 7)) & 1
                    };
                    if msb {
                        expected = (expected << 1) | u64::from(bit);
                    } else {
                        expected |= u64::from(bit) << k;
                    }
                }
                assert_eq!(got, Some(expected as i64), "msb={msb} bit_pos={bit_pos} w={w}");
            }
        }
    }

    // Also confirm Tier-A vs Tier-B differential parity helper stays clean.
    let tb = compile_lua_tier_b_only("return function(buf) return tostring(#buf) end")?;
    assert!(tb.is_general_tier());
    diff_lua_tiers(
        "return function(buf, max_size) if #buf < 4 then return buf end; return cit.pack_u32_le(cit.u32_be(buf, 1)) end",
        b"\x12\x34\x56\x78",
        64,
        7,
        10_000,
    )?;
    Ok(())
}

#[test]
fn preamble_analysis_allows_readonly_bw_write_value_and_grammar_expand_env_table_literals() {
    let bw_script = r#"
local VVC_PTL_LEVELS = { 16, 32, 48, 51 }
return function(buf, _max_size)
    local bw = luafl.bw_new("msb")
    luafl.bw_write(bw, luafl.pick(VVC_PTL_LEVELS) or 32, 8)
    return luafl.bw_finish(bw)
end
"#;
    let bw_muts = cit_lua::mutator_jit::script_mutated_preamble_locals(bw_script);
    assert!(
        bw_muts.is_empty(),
        "read-only VVC_PTL_LEVELS passed via luafl.pick into luafl.bw_write arg 1 must NOT be flagged mutable, got: {bw_muts:?}"
    );

    let grammar_script = r#"
local TABLES = { "t0", "t1" }
local G = { stmt = { { "env", "tables", "x" } } }
return function(buf, _max_size)
    return luafl.grammar_expand(G, "stmt", 4, { tables = TABLES })
end
"#;
    let grammar_muts = cit_lua::mutator_jit::script_mutated_preamble_locals(grammar_script);
    assert!(
        grammar_muts.is_empty(),
        "read-only TABLES passed inside anonymous env table literal to luafl.grammar_expand must NOT be flagged mutable, got: {grammar_muts:?}"
    );

    // Soundness guard: real mutation via a non-builtin local wrapper table must STILL be rejected.
    let mutating_script = r#"
local MUT_T = { 1 }
return function(buf, _max_size)
    local wrap = { inner = MUT_T }
    wrap.inner[1] = 2
    return buf
end
"#;
    let real_muts = cit_lua::mutator_jit::script_mutated_preamble_locals(mutating_script);
    assert!(
        real_muts.iter().any(|v| v == "MUT_T"),
        "real table mutation through local wrapper table must still be flagged, got: {real_muts:?}"
    );
}
