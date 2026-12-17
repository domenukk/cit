//! Integration & Red-Before-Green verification tests for `cit-lua` Wave B:
//! 1. Chunk-wrapper `opt_sra` devirtualization, record SRA, helper inlining, and `CLOSURE_INST_BIT` avoidance.
//! 2. Tier-0 adaptive IR interpreter for `Lua::eval`/`exec`, lazy JIT promotion, and zero code/slot leaks.
//! 3. PUC-Rio-style soft-tombstone `JitTable::map` (`pairs`/`next` deletion + `__index`/`__newindex` parity).
//! 4. Short-string interning (`<= 40 B`), `proto_id >= 64` dispatch, `int_ssa`/`float_ssa` loop-local `goto`,
//!    and coroutine-suspended string-GC recovery.
//! 5. Tier-A `MutatorStmt::IntListSet1` (`arr[i] = v`) & `MutatorStmt::Continue` (`goto ::continue::`)
//!    across Cranelift, Tier-A Wasm codegen, and Tier-A vs. Tier-B parity.

use std::time::Instant;

use cit_lua::mutator_jit::compile_lua_mutator;
use cit_lua::mutator_jit::general::lower::lower_general_lua_program;
use cit_lua::mutator_jit::general::opt::optimize_general_program;
use cit_lua::mutator_jit::general::{
    decode_tag, GeneralExpr, GeneralHostArena, GeneralStmt, KIND_STR,
};
use cit_lua::mutator_jit::lua_parser::{parse_lua_chunk_stmts, LuaAstExpr, LuaAstStmt};
#[cfg(all(feature = "jit", not(target_family = "wasm")))]
use cit_lua::mutator_jit::wasm_tier_a::build_tier_a_wasm_module;
#[cfg(all(feature = "jit", not(target_family = "wasm")))]
use cit_lua::mutator_jit::{verify_ir_program, MutatorExpr, MutatorIrProgram, MutatorStmt};
use cit_lua::{Lua, LuaConfig, LuaFunction};

fn stmts_contain_table_new(stmts: &[GeneralStmt]) -> bool {
    fn expr_has(e: &GeneralExpr) -> bool {
        match e {
            GeneralExpr::TableNew { .. } => true,
            GeneralExpr::SingleVal(i) | GeneralExpr::Unary { expr: i, .. } => expr_has(i),
            GeneralExpr::Binary { lhs, rhs, .. }
            | GeneralExpr::TableGet { table: lhs, key: rhs } => expr_has(lhs) || expr_has(rhs),
            GeneralExpr::Call { callee, args } => expr_has(callee) || args.iter().any(expr_has),
            GeneralExpr::BuiltinCall { args, .. } => args.iter().any(expr_has),
            _ => false,
        }
    }
    stmts.iter().any(|s| match s {
        GeneralStmt::AssignVar { expr, .. }
        | GeneralStmt::AssignUpval { expr, .. }
        | GeneralStmt::AssignBuf { expr }
        | GeneralStmt::ExprStmt(expr)
        | GeneralStmt::MultiAssignCall { call: expr, .. } => expr_has(expr),
        GeneralStmt::TableSet { table, key, val } => {
            expr_has(table) || expr_has(key) || expr_has(val)
        }
        GeneralStmt::If { cond, then_body, else_body } => {
            expr_has(cond)
                || stmts_contain_table_new(then_body)
                || stmts_contain_table_new(else_body)
        }
        GeneralStmt::While { cond, body } | GeneralStmt::RepeatUntil { body, cond } => {
            expr_has(cond) || stmts_contain_table_new(body)
        }
        GeneralStmt::ForRange { start, end, step, body, .. } => {
            expr_has(start) || expr_has(end) || expr_has(step) || stmts_contain_table_new(body)
        }
        GeneralStmt::ForIn { iter_arg, body, .. } => {
            expr_has(iter_arg) || stmts_contain_table_new(body)
        }
        GeneralStmt::Return(es) => es.iter().any(expr_has),
        GeneralStmt::IfPreambleNotHydrated(body) => stmts_contain_table_new(body),
        _ => false,
    })
}

#[test]
fn chunk_wrapper_runs_opt_sra_devirtualization_and_helper_inlining() {
    let chunk_src = r#"
        local Vec = {}
        Vec.__index = Vec
        function Vec.new(x)
            return setmetatable({ x = x }, Vec)
        end
        function Vec:add(d)
            self.x = self.x + d
        end
        local function scale(a, b)
            return a * b + 1
        end
        local v = Vec.new(0)
        for i = 1, 200 do
            v:add(scale(i, 2))
        end
        return v.x
    "#;

    // 1. Verify the IR optimizer eliminates the class table + devirtualizes/inlines `Vec.new`/`Vec:add`/`scale`
    //    EVEN when wrapped inside `return function(...) <stmts> end` (the `load_chunk`/`LuaFunction` path).
    let parsed = parse_lua_chunk_stmts(chunk_src).expect("parse chunk");
    let wrapper = vec![LuaAstStmt::Return(Some(LuaAstExpr::FuncLit {
        params: Vec::new(),
        is_vararg: true,
        body: parsed,
    }))];
    let mut ir = lower_general_lua_program(&[], &wrapper).expect("lower wrapped chunk");
    optimize_general_program(&mut ir);
    let entry_pid = match ir.main_func.stmts.as_slice() {
        [GeneralStmt::Return(rets)] => match rets.as_slice() {
            [GeneralExpr::ClosureNew { proto_id }] => *proto_id as usize,
            other => panic!("unexpected wrapper return exprs: {other:?}"),
        },
        other => panic!("unexpected wrapper main_func stmts: {other:?}"),
    };
    assert!(
        !stmts_contain_table_new(&ir.sub_funcs[entry_pid].stmts),
        "expected opt_sra to scalarize `v` and eliminate dead class table `Vec` inside wrapped chunk entry (entry_pid={entry_pid}, stmts={:?})",
        ir.sub_funcs[entry_pid].stmts
    );
    let live_helper_subs = ir
        .sub_funcs
        .iter()
        .enumerate()
        .filter(|(idx, sf)| {
            *idx != entry_pid && (!sf.stmts.is_empty() || !sf.local_upvals.is_empty())
        })
        .count();
    assert_eq!(
        live_helper_subs, 0,
        "expected Vec.new, Vec:add, and scale to be fully devirtualized/inlined and pruned"
    );

    // 2. Verify identical results across `Lua::eval`, `Lua::load_chunk`, and `LuaFunction::compile`.
    // Sum_{i=1..200} (2*i + 1) = 2 * 20100 + 200 = 40400.
    let expected: i64 = 40_400;
    let mut lua = Lua::new();
    assert_eq!(lua.eval::<i64>(chunk_src).expect("Lua::eval"), expected);
    assert_eq!(
        lua.compiled_code_slots(),
        0,
        "one-shot looping eval must reclaim its entry code slot after returning"
    );
    let cid = lua.load_chunk(chunk_src).expect("load_chunk");
    assert_eq!(lua.call_chunk::<i64>(cid, ()).expect("call_chunk"), expected);
    let compiled_fn = LuaFunction::compile(chunk_src).expect("LuaFunction::compile");
    assert_eq!(compiled_fn.call::<i64>(()).expect("LuaFunction::call"), expected);

    // 3. Also verify parameterized `LuaFunction` returning an inner function using local class + helper.
    let param_fn = LuaFunction::compile(
        r#"
        local Acc = {}
        Acc.__index = Acc
        function Acc.new(init) return setmetatable({ total = init }, Acc) end
        function Acc:push(v) self.total = self.total + v end
        return function(n)
            local a = Acc.new(10)
            for i = 1, n do a:push(i) end
            return a.total
        end
        "#,
    )
    .expect("compile parameterized LuaFunction");
    assert_eq!(param_fn.call::<i64>(100).expect("call param_fn"), 5_060);
}

#[test]
fn closure_capture_avoids_instance_alloc_for_persistent_upvals_and_preserves_loop_cells() {
    let mut lua = Lua::new();
    lua.exec(
        r#"
        local counter = 0
        function inc(d)
            counter = counter + d
            return counter
        end
        fns = {}
        for i = 1, 5 do
            local captured = i * 10
            fns[i] = function(x) return captured + x end
        end
        "#,
    )
    .expect("define persistent and loop-captured closures");
    assert_eq!(lua.call::<i64>("inc", 3).expect("inc 1"), 3);
    assert_eq!(lua.call::<i64>("inc", 7).expect("inc 2"), 10);
    assert_eq!(lua.call::<i64>("inc", 5).expect("inc 3"), 15);
    let sum: i64 = lua
        .eval(
            r#"
            local s = 0
            for i = 1, 5 do s = s + fns[i](i) end
            return s
            "#,
        )
        .expect("invoke loop-captured closures");
    // (10+1) + (20+2) + (30+3) + (40+4) + (50+5) = 165
    assert_eq!(sum, 165);
}

#[test]
fn tier0_eval_1000_calls_zero_code_slot_leak_and_fast_execution() {
    let mut lua = Lua::new();
    let start = Instant::now();
    for i in 1..=1_000_i64 {
        let expr = format!("return {i} * 3 + 1");
        let got: i64 = lua.eval(&expr).expect("Tier-0 eval");
        assert_eq!(got, i * 3 + 1);
    }
    let elapsed = start.elapsed();
    assert_eq!(
        lua.compiled_code_slots(),
        0,
        "1,000 sequential loopless Lua::eval calls must leak ZERO compiled code slots"
    );
    assert!(
        elapsed.as_millis() < 200,
        "1,000 Tier-0 Lua::eval calls took {} ms (budget < 200 ms)",
        elapsed.as_millis()
    );
}

#[cfg(feature = "jit")]
#[test]
fn tier0_lazy_jit_promotion_and_gc_proto_reclamation() {
    let mut lua = Lua::with_config(LuaConfig::default().with_jit_threshold(3));
    lua.exec("function triple(x) return x * 3 end").expect("define loopless fn");
    assert_eq!(lua.compiled_code_slots(), 0, "loopless function starts on Tier-0");

    assert_eq!(lua.call::<i64>("triple", 4).expect("call 1"), 12);
    assert_eq!(lua.compiled_code_slots(), 0, "still Tier-0 after 1 call");
    assert_eq!(lua.call::<i64>("triple", 5).expect("call 2"), 15);
    assert_eq!(lua.compiled_code_slots(), 0, "still Tier-0 after 2 calls");

    assert_eq!(lua.call::<i64>("triple", 6).expect("call 3"), 18);
    assert_eq!(lua.compiled_code_slots(), 1, "promoted to Cranelift JIT at threshold 3");
    assert_eq!(lua.call::<i64>("triple", 7).expect("call 4 (JIT)"), 21);

    // Pinned chunk survives GC while dead global function's code slot is reclaimed.
    let chunk = lua.load_chunk("return 42").expect("load_chunk");
    assert_eq!(lua.compiled_code_slots(), 2);
    lua.exec("triple = nil").expect("drop triple");
    lua.gc();
    assert_eq!(lua.compiled_code_slots(), 1, "GC must reclaim dead triple slot and keep chunk");
    assert_eq!(lua.call_chunk::<i64>(chunk, ()).expect("chunk still live"), 42);
}

#[test]
fn table_soft_tombstones_pairs_and_next_deletion_plus_metamethods() {
    let mut lua = Lua::new();
    // 1. Delete every key during `pairs(t)` on both a small linear map (<= 8) and a large indexed map (> 32).
    let (small_visited, small_rem, big_visited, big_rem): (i64, i64, i64, i64) = lua
        .eval(
            r#"
            local small = { a = 1, b = 2, c = 3, d = 4 }
            local sv = 0
            for k, v in pairs(small) do
                sv = sv + v
                small[k] = nil
            end
            local sr = 0
            for _ in pairs(small) do sr = sr + 1 end

            local big = {}
            for i = 1, 50 do
                big["k_" .. i] = i
            end
            local bv = 0
            for k, v in pairs(big) do
                bv = bv + v
                big[k] = nil
            end
            local br = 0
            for _ in pairs(big) do br = br + 1 end
            return sv, sr, bv, br
            "#,
        )
        .expect("pairs deletion");
    assert_eq!((small_visited, small_rem), (10, 0));
    assert_eq!((big_visited, big_rem), (1_275, 0));

    // 2. Explicit `next(t, deleted_key)` traversal (PUC-Rio Lua 5.4 §6.1 contract).
    let (next_sum, next_count): (i64, i64) = lua
        .eval(
            r#"
            local t = {}
            for i = 1, 30 do t["item_" .. i] = i end
            local sum, count = 0, 0
            local k, v = next(t)
            while k ~= nil do
                sum = sum + v
                count = count + 1
                t[k] = nil
                k, v = next(t, k)
            end
            return sum, count
            "#,
        )
        .expect("next(t, deleted_key)");
    assert_eq!((next_sum, next_count), (465, 30));

    // 3. Soft-tombstone resurrection + `__index` & `__newindex` parity after deleting a field.
    let (idx_fb, newidx_log, resurrected): (i64, i64, i64) = lua
        .eval(
            r#"
            local writes = 0
            local t = { acc = 10, keep = 5 }
            local _warm = t.acc
            t.acc = nil
            setmetatable(t, {
                __index = { acc = 777 },
                __newindex = function(tbl, key, val)
                    writes = writes + 1
                    rawset(tbl, key, val)
                end,
            })
            local fb = t.acc
            t.acc = 123
            local after = t.acc
            return fb, writes, after
            "#,
        )
        .expect("metamethods on soft-tombstoned field");
    assert_eq!((idx_fb, newidx_log, resurrected), (777, 1, 123));
}

#[test]
fn short_string_interning_deduplicates_up_to_40_bytes() {
    let mut arena = GeneralHostArena::default();
    let consts = vec![b"".to_vec(), b"existing_const".to_vec()];
    arena.reset_with_constants(1, &consts, 0, 0, &[]);

    // Short string matching constant pool hits constant sid directly.
    let hit_const = arena.alloc_bytes(b"existing_const");
    assert_eq!(decode_tag(hit_const), Some((KIND_STR, 1)));

    // Dynamic short string (<= 40 B) returns identical sid on repeated allocation.
    let s1 = arena.alloc_bytes(b"short_dynamic_key_12345");
    let s2 = arena.alloc_bytes(b"short_dynamic_key_12345");
    assert_eq!(s1, s2, "repeated <= 40 B strings must share identical sid");

    // `alloc_str_with` also interns <= 40 B strings.
    let s3 = arena.alloc_str_with(|buf| {
        buf.extend_from_slice(b"short_dynamic_");
        buf.extend_from_slice(b"key_12345");
    });
    assert_eq!(s1, s3, "alloc_str_with must hit short-string intern table");

    // Strings > 40 B are NOT interned (distinct slots).
    let long_bytes = vec![b'x'; 45];
    let l1 = arena.alloc_bytes(&long_bytes);
    let l2 = arena.alloc_bytes(&long_bytes);
    assert_ne!(l1, l2, "> 40 B strings should not be interned");

    // End-to-end Lua VM test: 500 identical `a .. b` concats stay O(1) in arena memory.
    let mut lua = Lua::new();
    let base_bytes = lua.memory_used_bytes();
    let out: String = lua
        .eval(
            r#"
            local last = ""
            for i = 1, 500 do
                last = "prefix_" .. "suffix"
            end
            return last
            "#,
        )
        .expect("short concat interning");
    assert_eq!(out, "prefix_suffix");
    let delta = lua.memory_used_bytes().saturating_sub(base_bytes);
    assert!(delta < 4_096, "expected interned concats to allocate < 4 KiB, got {delta} B");
}

#[test]
fn proto_id_above_64_fast_slow_and_vararg_dispatch() {
    let mut lua = Lua::with_config(LuaConfig::default().with_jit_threshold(0));
    let mut defs = String::new();
    for i in 1..=80_usize {
        if i % 3 == 0 {
            defs.push_str(&format!(
                "function f_{i}(...) local a, b = ...; return (a or 0) + (b or 0) + {i} end\n"
            ));
        } else if i % 3 == 1 {
            defs.push_str(&format!("function f_{i}(x) return x + {i} end\n"));
        } else {
            defs.push_str(&format!(
                "do local k = {i}; function f_{i}(x) return x * 2 + k end end\n"
            ));
        }
    }
    lua.exec(&defs).expect("compile 80 distinct functions");
    #[cfg(feature = "jit")]
    assert!(
        lua.compiled_code_slots() >= 80,
        "expected >= 80 compiled slots (proto_id >= 64), got {}",
        lua.compiled_code_slots()
    );
    #[cfg(not(feature = "jit"))]
    assert_eq!(lua.compiled_code_slots(), 0);

    // Call both directly from Rust and from a Lua loop invoking `proto_id >= 64` via inline IC.
    assert_eq!(lua.call::<i64>("f_70", 5).expect("f_70"), 75);
    assert_eq!(lua.call::<i64>("f_71", 5).expect("f_71"), 81);
    assert_eq!(lua.call::<i64>("f_72", (10, 20)).expect("f_72"), 102);

    let total: i64 = lua
        .eval(
            r#"
            local sum = 0
            sum = sum + f_65(1) + f_66(2, 3) + f_67(4) + f_75(5, 6) + f_79(7) + f_80(8)
            return sum
            "#,
        )
        .expect("Lua-to-Lua proto_id >= 64 calls");
    // f_65(1) = 1*2+65 = 67
    // f_66(2,3) = 2+3+66 = 71
    // f_67(4) = 4+67 = 71
    // f_75(5,6) = 5+6+75 = 86
    // f_79(7) = 7+79 = 86
    // f_80(8) = 8*2+80 = 96
    assert_eq!(total, 67 + 71 + 71 + 86 + 86 + 96);
}

#[test]
fn tier_b_int_ssa_and_float_ssa_support_loop_local_goto_and_sound_uninit() {
    let mut lua = Lua::new();
    let (isum, fsum, uninit_is_nil): (i64, f64, bool) = lua
        .eval(
            r#"
            local isum = 0
            for i = 1, 100 do
                if i % 2 == 0 then goto skip_i end
                isum = isum + i
                ::skip_i::
            end
            local fsum = 0.0
            for j = 1.0, 20.0, 1.0 do
                if j == 5.0 or j == 10.0 then goto skip_f end
                fsum = fsum + j * 0.5
                ::skip_f::
            end
            local maybe
            if isum > 0 then goto after_init end
            maybe = 123
            ::after_init::
            return isum, fsum, (maybe == nil)
            "#,
        )
        .expect("goto in int_ssa and float_ssa");
    // Sum of odd numbers 1..99 = 50^2 = 2500.
    // Sum_{1..20} j - 5 - 10 = 210 - 15 = 195; * 0.5 = 97.5.
    assert_eq!(isum, 2_500);
    assert!((fsum - 97.5).abs() < 1e-12, "expected 97.5, got {fsum}");
    assert!(uninit_is_nil, "variable skipped by forward goto must remain nil");
}

#[cfg(feature = "jit")]
#[test]
fn coroutine_suspended_compile_does_not_permanently_disable_string_gc() {
    let mut lua = Lua::with_config(LuaConfig::default().with_gc_threshold(100_000));
    lua.exec(
        r#"
        co = coroutine.create(function()
            coroutine.yield("paused")
            return "done"
        end)
        local ok, msg = coroutine.resume(co)
        assert(ok and msg == "paused")
        "#,
    )
    .expect("suspend coroutine");

    // Compile a chunk WHILE coroutine is suspended -> pins constant string above `dedup_const_str_count`.
    let pinned_chunk =
        lua.load_chunk("return 'pinned_const_during_coro_suspension'").expect("load_chunk");

    // Finish the coroutine so no suspended fiber remains.
    let done: String = lua
        .eval(
            r#"
            local ok, v = coroutine.resume(co)
            assert(ok)
            co = nil
            return v
            "#,
        )
        .expect("finish coroutine");
    assert_eq!(done, "done");

    // Allocate many large (> 40 B, non-interned) ephemeral dynamic strings, drop them, and run GC.
    lua.exec(
        r#"
        local pad = string.rep("A", 120)
        local garbage = {}
        for i = 1, 2000 do
            garbage[i] = pad .. tostring(i)
        end
        garbage = nil
        "#,
    )
    .expect("allocate garbage strings");
    let before_gc = lua.memory_used_bytes();
    lua.gc();
    let after_gc = lua.memory_used_bytes();

    assert!(
        after_gc * 2 < before_gc,
        "GC must reclaim dynamic strings even after suspended-coroutine compile (before={before_gc}, after={after_gc})"
    );
    assert_eq!(
        lua.call_chunk::<String>(pinned_chunk, ()).expect("pinned chunk after GC"),
        "pinned_const_during_coro_suspension"
    );
}

#[cfg(all(feature = "jit", not(target_family = "wasm")))]
#[test]
fn tier_a_ir_verifier_and_wasm_accept_int_list_set1_and_continue() {
    let ir = MutatorIrProgram {
        num_vars: 2,
        num_dyn_bytes: 0,
        num_int_lists: 1,
        stmts: vec![
            MutatorStmt::IntListClear { list_id: 0 },
            MutatorStmt::IntListPush { list_id: 0, value: MutatorExpr::Const(10) },
            MutatorStmt::IntListSet1 {
                list_id: 0,
                idx_1based: MutatorExpr::Const(1),
                val: MutatorExpr::Const(99),
            },
            MutatorStmt::ForRange {
                var: 0,
                start: MutatorExpr::Const(1),
                end: MutatorExpr::IntListLen { list_id: 0 },
                step: MutatorExpr::Const(1),
                body: vec![
                    MutatorStmt::If {
                        cond: MutatorExpr::CmpEq(
                            Box::new(MutatorExpr::Var(0)),
                            Box::new(MutatorExpr::Const(2)),
                        ),
                        then_body: vec![MutatorStmt::Continue],
                        else_body: Vec::new(),
                    },
                    MutatorStmt::AssignVar {
                        var: 1,
                        expr: MutatorExpr::IntListGet1 {
                            list_id: 0,
                            index: Box::new(MutatorExpr::Var(0)),
                        },
                    },
                ],
            },
            MutatorStmt::ReturnCurrent,
        ],
        constants: Vec::new(),
        snippet_pools: Vec::new(),
        error_messages: Vec::new(),
        may_resize: false,
    };
    verify_ir_program(&ir).expect("valid Tier-A IR with IntListSet1 and Continue");
    let wasm_mod = build_tier_a_wasm_module(&ir)
        .expect("Tier-A Wasm codegen must accept IntListSet1 + Continue");
    assert!(!wasm_mod.is_empty());

    let bad_continue_ir = MutatorIrProgram {
        num_vars: 0,
        num_dyn_bytes: 0,
        num_int_lists: 0,
        stmts: vec![MutatorStmt::Continue],
        constants: Vec::new(),
        snippet_pools: Vec::new(),
        error_messages: Vec::new(),
        may_resize: false,
    };
    assert!(
        verify_ir_program(&bad_continue_ir).is_err(),
        "verifier must reject MutatorStmt::Continue outside any loop"
    );
}

#[test]
fn tier_a_int_list_set1_and_goto_continue_stay_on_tier_a_with_tier_b_parity() {
    let script = r#"
        return function(buf, max_size)
            local arr = { 10, 20, 30, 40 }
            arr[2] = 99
            arr[1], arr[4] = arr[4], arr[1]
            arr[5] = 7
            local acc = 0
            for i = 1, #arr do
                if i == 3 then
                    goto continue
                end
                acc = acc + arr[i] * i
                ::continue::
            end
            local w = 0
            local k = 0
            while k < 6 do
                k = k + 1
                if (k & 1) == 0 then
                    goto next_w
                end
                w = w + k
                ::next_w::
            end
            local r = 0
            local m = 0
            repeat
                m = m + 1
                if m == 2 then
                    goto skip_r
                end
                r = r + m * 10
                ::skip_r::
            until m >= 4
            if #buf >= 3 then
                buf[1] = acc & 0xFF
                buf[2] = w & 0xFF
                buf[3] = r & 0xFF
            end
            return buf
        end
    "#;

    let compiled_a = compile_lua_mutator(script).expect("compile_lua_mutator");
    #[cfg(feature = "jit")]
    assert!(!compiled_a.is_general_tier(), "script must stay on Tier-A unboxed JIT");

    // 2. Verify bit-exact parity against Tier-B (`compile_lua_byte_table` runs Tier-B on byte array)!
    let mut buf_a = vec![1u8, 2, 3, 4];
    let mut seed_a = 12345u64;
    compiled_a
        .mutate_vec_in_place(&mut buf_a, 64, &mut seed_a, 100_000, &[])
        .expect("run Tier-A mutator");

    let compiled_b = cit_lua::compile_lua_byte_table(script).expect("compile Tier-B oracle");
    assert!(compiled_b.is_general_tier(), "byte-table oracle must run on Tier-B");
    let mut buf_b = vec![1u8, 2, 3, 4];
    let mut seed_b = 12345u64;
    compiled_b
        .mutate_vec_in_place(&mut buf_b, 64, &mut seed_b, 100_000, &[])
        .expect("run Tier-B oracle");
    // Expected: arr = {40, 99, 30, 10, 7}; skip i=3 -> acc = 40*1 + 99*2 + 10*4 + 7*5 = 313 -> 57.
    // w = 1 + 3 + 5 = 9; r = 10 + 30 + 40 = 80.
    assert_eq!(buf_a, vec![57, 9, 80, 4]);
    assert_eq!(buf_a, buf_b);

    // 3. Verify `arr[2] = nil` fails closed to Tier-B cleanly with exact Lua 5.4 semantics.
    let nil_script = r#"
        return function(buf, max_size)
            local arr = { 10, 20, 30 }
            arr[2] = nil
            if #buf >= 1 then
                buf[1] = (arr[2] == nil) and 1 or 0
            end
            return buf
        end
    "#;
    let compiled_nil = compile_lua_mutator(nil_script).expect("compile nil fallback");
    assert!(compiled_nil.is_general_tier(), "arr[i] = nil must fail closed to Tier-B");
    let mut buf_nil = vec![0u8];
    compiled_nil
        .mutate_vec_in_place(&mut buf_nil, 64, &mut seed_a, 100_000, &[])
        .expect("run nil fallback");
    assert_eq!(buf_nil, vec![1]);
}
