//! Comprehensive verification suite for [`LuaHostRegistry`] embedder callbacks,
//! [`cit::CompileCache`] / [`cit::DirectMappedCache`] integration, inline Cranelift
//! `upval_trail` epilogue unwinding, amortized $O(N)$ loop string-concatenation immutability,
//! and full ISO Lua 5.4 standard library completeness.

#[cfg(feature = "jit")]
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Barrier};

#[cfg(feature = "jit")]
use cit_lua::lua::eval_lua_value;
use cit_lua::lua::{
    compile_lua, compile_lua_with_host, eval_lua, eval_lua_value_with_host,
    eval_lua_value_with_host_and_fuel, eval_lua_with_host, lua_cache_compiles, lua_cache_hits,
    lua_cache_singleflight_waits, reset_lua_compile_cache, JitMutatorError, LuaHostRegistry,
    LuaValue, MAX_HOST_STRING_BYTES, MAX_HOST_TABLE_DEPTH,
};

#[test]
fn host_registry_rejects_invalid_identifiers_reserved_namespaces_and_collisions() {
    let mut reg = LuaHostRegistry::new();
    assert!(reg.is_empty());
    assert_eq!(reg.len(), 0);

    for bad_ident in ["", "1abc", "foo-bar", "a.b", "local", "function", "while", "__cit_internal"]
    {
        assert!(
            reg.register_fn(bad_ident, |_, _| Ok(LuaValue::Nil)).is_err(),
            "expected identifier rejection for '{bad_ident}'"
        );
    }
    let overlong = "a".repeat(129);
    assert!(reg.register_fn(&overlong, |_, _| Ok(LuaValue::Nil)).is_err());

    for forbidden in [
        "os",
        "io",
        "package",
        "debug",
        "load",
        "loadfile",
        "dofile",
        "loadstring",
        "require",
        "collectgarbage",
    ] {
        assert!(
            reg.register_fn(forbidden, |_, _| Ok(LuaValue::Nil)).is_err(),
            "expected forbidden I/O rejection for global '{forbidden}'"
        );
        assert!(
            reg.register_module_fn(forbidden, "run", |_, _| Ok(LuaValue::Nil)).is_err(),
            "expected forbidden I/O rejection for module '{forbidden}'"
        );
    }

    for reserved in [
        "string",
        "table",
        "math",
        "utf8",
        "bit32",
        "coroutine",
        "cit",
        "boajit",
        "luafl",
        "_G",
        "_ENV",
        "_VERSION",
        "tostring",
        "pcall",
        "print",
    ] {
        assert!(
            reg.register_fn(reserved, |_, _| Ok(LuaValue::Nil)).is_err(),
            "expected reserved namespace rejection for '{reserved}'"
        );
        assert!(
            reg.register_module_fn(reserved, "helper", |_, _| Ok(LuaValue::Nil)).is_err(),
            "expected reserved module rejection for '{reserved}'"
        );
    }

    for reserved_mm in ["__index", "__newindex", "__metatable"] {
        assert!(
            reg.register_module_fn("app", reserved_mm, |_, _| Ok(LuaValue::Nil)).is_err(),
            "expected metamethod field rejection for 'app.{reserved_mm}'"
        );
    }

    reg.register_fn("top_fn", |_, _| Ok(LuaValue::Int(1))).expect("register top_fn");
    assert!(reg.register_fn("top_fn", |_, _| Ok(LuaValue::Int(2))).is_err());
    assert!(reg.register_module_fn("top_fn", "sub", |_, _| Ok(LuaValue::Int(3))).is_err());

    reg.register_module_fn("svc", "ping", |_, _| Ok(LuaValue::Bool(true)))
        .expect("register svc.ping");
    assert!(reg.register_module_fn("svc", "ping", |_, _| Ok(LuaValue::Bool(false))).is_err());
    assert!(reg.register_fn("svc", |_, _| Ok(LuaValue::Nil)).is_err());
    assert_eq!(reg.len(), 2);
}

#[cfg(feature = "jit")]
#[test]
fn host_registry_globals_modules_multirets_closures_metatables_and_coroutines(
) -> Result<(), Box<dyn std::error::Error>> {
    let mut host = LuaHostRegistry::new();
    host.register_fn("add_scaled", |_call, args| {
        let a = match args.first() {
            Some(LuaValue::Int(v)) => *v,
            _ => 0,
        };
        let b = match args.get(1) {
            Some(LuaValue::Int(v)) => *v,
            _ => 0,
        };
        Ok(LuaValue::Int(a * 10 + b))
    })?;
    host.register_multi_fn("split_kv", |_call, args| {
        let Some(LuaValue::Bytes(raw)) = args.first() else {
            return Err(String::from("split_kv expects string"));
        };
        let Some(eq_pos) = raw.iter().position(|&b| b == b'=') else {
            return Ok(vec![LuaValue::Nil, LuaValue::Bytes(b"missing_eq".to_vec())]);
        };
        Ok(vec![
            LuaValue::Bytes(raw[..eq_pos].to_vec()),
            LuaValue::Bytes(raw[eq_pos + 1..].to_vec()),
            LuaValue::Int(raw.len() as i64),
        ])
    })?;
    host.register_module_fn("app", "fnv_hex", |_call, args| {
        let Some(LuaValue::Bytes(bytes)) = args.first() else {
            return Err(String::from("app.fnv_hex expects string"));
        };
        let mut h: u32 = 0x811c_9dc5;
        for &b in bytes {
            h ^= u32::from(b);
            h = h.wrapping_mul(0x0100_0193);
        }
        Ok(LuaValue::Bytes(format!("{h:08x}").into_bytes()))
    })?;
    host.register_module_multi_fn("app", "bounds", |_call, args| {
        let Some(LuaValue::Table { array, .. }) = args.first() else {
            return Err(String::from("app.bounds expects array table"));
        };
        let mut lo = i64::MAX;
        let mut hi = i64::MIN;
        for item in array {
            if let LuaValue::Int(v) = item {
                lo = lo.min(*v);
                hi = hi.max(*v);
            }
        }
        Ok(vec![LuaValue::Int(lo), LuaValue::Int(hi)])
    })?;

    let src = r#"
        local first_class_hash = app.fnv_hex
        local function via_closure(prefix)
            return function(payload)
                return prefix .. ":" .. first_class_hash(payload)
            end
        end

        return function(buf)
            -- 1. Direct global, _G lookup, and multi-return unpacking.
            local s1 = add_scaled(4, 7) + _G.add_scaled(1, 2)
            local k, v, total_n = split_kv("mode=turbo")
            local packed_multi = { "hdr", split_kv("id=42") }
            assert(packed_multi[1] == "hdr" and packed_multi[2] == "id" and packed_multi[3] == "42" and packed_multi[4] == 5)

            -- 2. Module calls, first-class alias, closure capture, and read-only enforcement.
            local tagged = via_closure("fnv")(buf)
            local lo, hi = app.bounds({ 19, -4, 88, 7 })
            assert(lo == -4 and hi == 88)
            assert(getmetatable(app) == false)
            assert(not pcall(function() app.fnv_hex = nil end))
            assert(not pcall(rawset, app, "injected", 1))
            assert(not pcall(setmetatable, app, {}))

            -- 3. Metatable __call and __index delegating to host functions.
            local proxy = setmetatable({}, {
                __index = app,
                __call = function(_, x, y) return add_scaled(x, y) end,
            })
            assert(proxy(3, 5) == 35 and proxy.fnv_hex(buf) == _G.app.fnv_hex(buf))

            -- 4. Inside stackful coroutines with yield/resume across host calls.
            local co = coroutine.create(function(inp)
                local h1 = app.fnv_hex(inp)
                local step = coroutine.yield(h1)
                local a, b = app.bounds({ step, step * 3 })
                return a + b
            end)
            local ok1, yielded_h = coroutine.resume(co, buf)
            local ok2, co_sum = coroutine.resume(co, 10)
            assert(ok1 and ok2 and yielded_h == app.fnv_hex(buf) and co_sum == 40)

            return string.format("%d|%s=%s(%d)|%s", s1, k, v, total_n, tagged)
        end
    "#;

    let out = eval_lua_with_host(src, b"abc", &host)?;
    assert_eq!(out, b"59|mode=turbo(10)|fnv:1a47e90b");
    Ok(())
}

#[test]
fn host_registry_pcall_xpcall_errors_panics_and_marshaling_bounds(
) -> Result<(), Box<dyn std::error::Error>> {
    let mut host = LuaHostRegistry::new();
    host.register_fn("fail_if_neg", |_call, args| match args.first() {
        Some(LuaValue::Int(v)) if *v < 0 => Err(format!("negative input: {v}")),
        Some(LuaValue::Int(v)) => Ok(LuaValue::Int(v * 2)),
        _ => Err(String::from("integer expected")),
    })?;
    host.register_fn("panic_str", |_call, _args| -> Result<LuaValue, String> {
        panic!("boom static str");
    })?;
    host.register_module_fn("chaos", "panic_owned", |_call, args| -> Result<LuaValue, String> {
        let code = match args.first() {
            Some(LuaValue::Int(i)) => *i,
            _ => 0,
        };
        panic!("owned panic #{code}");
    })?;
    host.register_fn("echo_val", |_call, args| Ok(args.first().cloned().unwrap_or(LuaValue::Nil)))?;
    host.register_fn("make_deep_ret", |_call, args| {
        let depth = match args.first() {
            Some(LuaValue::Int(d)) => *d as usize,
            _ => 0,
        };
        let mut cur = LuaValue::Int(7);
        for _ in 0..depth {
            cur = LuaValue::Table { array: vec![cur], map: Vec::new() };
        }
        Ok(cur)
    })?;
    host.register_fn("make_oversized_str", |_call, _args| {
        Ok(LuaValue::Bytes(vec![b'X'; MAX_HOST_STRING_BYTES + 1]))
    })?;

    // Uncaught Err(msg) surfaces as JitMutatorError::RuntimeError(msg).
    let uncaught_err = eval_lua_with_host("return fail_if_neg(-9)", b"", &host).unwrap_err();
    assert_eq!(uncaught_err, JitMutatorError::RuntimeError(String::from("negative input: -9")));

    // Uncaught panic across extern "C" is isolated by catch_unwind into RuntimeError.
    let uncaught_panic =
        eval_lua_with_host("return chaos.panic_owned(77)", b"", &host).unwrap_err();
    match uncaught_panic {
        JitMutatorError::RuntimeError(msg) => {
            assert!(
                msg.contains("chaos.panic_owned") && msg.contains("owned panic #77"),
                "unexpected panic error: {msg}"
            );
        }
        other => panic!("expected RuntimeError from caught panic, got {other:?}"),
    }

    // pcall / xpcall error + panic catching, cyclic table rejection, <=32 depth boundary, oversized return,
    // and caller string/table descriptor stability across heavy arena growth inside callback.
    let script = format!(
        r#"
        local ok_good, v_good = pcall(fail_if_neg, 21)
        assert(ok_good and v_good == 42)

        local ok_err, msg_err = pcall(fail_if_neg, -5)
        assert(not ok_err and msg_err == "negative input: -5")

        local xp_ok, xp_msg = xpcall(
            function() return fail_if_neg(-12) end,
            function(e) return "handled:" .. tostring(e) end
        )
        assert(not xp_ok and xp_msg == "handled:negative input: -12")

        local ok_p1, p1_msg = pcall(panic_str)
        assert(not ok_p1 and string.find(p1_msg, "boom static str", 1, true))

        local ok_p2, p2_msg = xpcall(
            function() return chaos.panic_owned(99) end,
            function(e) return "caught_panic:" .. e end
        )
        assert(not ok_p2 and string.find(p2_msg, "caught_panic:", 1, true) and string.find(p2_msg, "owned panic #99", 1, true))

        -- Cyclic table argument fails cleanly without stack overflow.
        local cyc = {{ a = 1 }}
        cyc.self = cyc
        local ok_cyc, err_cyc = pcall(echo_val, cyc)
        assert(not ok_cyc and string.find(err_cyc, "cycle", 1, true))

        -- Table nesting depth <= {max_d} succeeds; {max_d} + 1 fails cleanly on both arg and return.
        local ok_d = 99
        for _ = 1, {max_d} do ok_d = {{ ok_d }} end
        local echoed = echo_val(ok_d)
        assert(type(echoed) == "table")
        local too_deep = {{ ok_d }}
        local ok_arg_deep, err_arg_deep = pcall(echo_val, too_deep)
        assert(not ok_arg_deep and string.find(err_arg_deep, "depth", 1, true))

        local ok_ret_lim = pcall(make_deep_ret, {max_d})
        local ok_ret_over, err_ret_over = pcall(make_deep_ret, {over_d})
        assert(ok_ret_lim and not ok_ret_over and string.find(err_ret_over, "depth", 1, true))

        local ok_big, err_big = pcall(make_oversized_str)
        assert(not ok_big and string.find(err_big, "exceeds", 1, true))

        -- Arena descriptor sync: hold live strings/tables across many callback allocations.
        local held = "keep_" .. "alive"
        local big_tbl = {{}}
        for i = 1, 64 do big_tbl[i] = "item_" .. tostring(i) end
        local echoed_tbl = echo_val(big_tbl)
        assert(#held == 10 and held == "keep_alive" and echoed_tbl[64] == "item_64")
        return "all_bounds_ok"
        "#,
        max_d = MAX_HOST_TABLE_DEPTH,
        over_d = MAX_HOST_TABLE_DEPTH + 1,
    );
    let (val, _) = eval_lua_value_with_host(&script, b"", &host)?;
    assert_eq!(val, LuaValue::Bytes(b"all_bounds_ok".to_vec()));
    Ok(())
}

#[test]
fn host_registry_fuel_charging_prng_determinism_and_schema_cache_isolation(
) -> Result<(), Box<dyn std::error::Error>> {
    let mut host = LuaHostRegistry::new();
    host.register_fn("noop_host", |_call, _args| Ok(LuaValue::Int(1)))?;
    host.register_multi_fn("burn_and_probe", |call, args| {
        let cost = match args.first() {
            Some(LuaValue::Int(c)) if *c >= 0 => *c as u32,
            _ => 0,
        };
        let before = call.remaining_fuel();
        call.charge_fuel(cost)?;
        let after = call.remaining_fuel();
        let rnd = (call.next_rand_u64() & 0xFFFF_FFFF) as i64;
        Ok(vec![LuaValue::Int(before), LuaValue::Int(after), LuaValue::Int(rnd)])
    })?;
    host.register_fn("emit_payload", |_call, args| {
        let len = match args.first() {
            Some(LuaValue::Int(n)) if *n >= 0 => *n as usize,
            _ => 0,
        };
        Ok(LuaValue::Bytes(vec![b'P'; len]))
    })?;
    host.register_fn("peek_fuel", |call, _args| Ok(LuaValue::Int(call.remaining_fuel())))?;

    // 1. Explicit fuel deduction + deterministic PRNG repeatability.
    let probe_src = "local b, a, r = burn_and_probe(250); return { b, a, r }";
    let (v1, _) = eval_lua_value_with_host_and_fuel(probe_src, b"", 1_000, &host)?;
    let (v2, _) = eval_lua_value_with_host_and_fuel(probe_src, b"", 1_000, &host)?;
    assert_eq!(v1, v2, "host PRNG and fuel accounting must be deterministic");
    let LuaValue::Table { array, .. } = v1 else {
        panic!("expected array table");
    };
    let (LuaValue::Int(before), LuaValue::Int(after)) = (&array[0], &array[1]) else {
        panic!("expected integer fuel readings");
    };
    assert!(*before <= 999 && *after == *before - 250);

    // 2. Fuel exhaustion inside `charge_fuel` aborts with Timeout even inside `pcall`!
    let to_charge = eval_lua_value_with_host_and_fuel(
        "local ok = pcall(burn_and_probe, 5000); return ok",
        b"",
        200,
        &host,
    )
    .unwrap_err();
    assert_eq!(to_charge, JitMutatorError::Timeout { max_fuel: 200 });

    // 3. Automatic 1-per-256-byte return payload fuel deduction (`51,200` B => `200` extra fuel units).
    let (fuel_delta, _) = eval_lua_value_with_host_and_fuel(
        "local f0 = peek_fuel(); local s = emit_payload(51200); local f1 = peek_fuel(); return f0 - f1 + (#s - 51200)",
        b"",
        5_000,
        &host,
    )?;
    let LuaValue::Int(delta) = fuel_delta else {
        panic!("expected integer fuel delta");
    };
    assert!(delta >= 201, "expected >= 201 fuel deducted for 51,200B return, got {delta}");

    let to_payload = eval_lua_value_with_host_and_fuel(
        "local _ = pcall(emit_payload, 51200); return 'bad'",
        b"",
        100,
        &host,
    )
    .unwrap_err();
    assert_eq!(to_payload, JitMutatorError::Timeout { max_fuel: 100 });

    // 4. Schema-keyed compile cache hit + distinct closure binding across two registries!
    let make_tenant_reg = |tag: &'static str| -> Result<LuaHostRegistry, JitMutatorError> {
        let mut r = LuaHostRegistry::new();
        r.register_module_fn("tenant", "sign", move |_call, args| {
            let inp = match args.first() {
                Some(LuaValue::Bytes(b)) => String::from_utf8_lossy(b).into_owned(),
                _ => String::new(),
            };
            Ok(LuaValue::Bytes(format!("{tag}:{inp}").into_bytes()))
        })?;
        Ok(r)
    };
    let reg_a = make_tenant_reg("ALPHA")?;
    let reg_b = make_tenant_reg("BETA")?;
    assert_eq!(reg_a.schema_digest(), reg_b.schema_digest());

    // Copy-on-write clone check: mutating a clone does not alter `reg_a`.
    let mut reg_extended = reg_a.clone();
    reg_extended.register_fn("extra_hook", |_, _| Ok(LuaValue::Int(9)))?;
    assert_ne!(reg_a.schema_digest(), reg_extended.schema_digest());

    let tenant_src = r#"
        local signer = tenant.sign
        return function(buf)
            return signer(buf)
        end
    "#;
    let m_a = compile_lua_with_host(tenant_src, &reg_a)?;
    let hits_before = lua_cache_hits();
    let m_b = compile_lua_with_host(tenant_src, &reg_b)?;
    assert!(lua_cache_hits() > hits_before, "identical host schema must hit compile cache");
    assert_eq!(m_a.entry_ptr(), m_b.entry_ptr(), "cached handles share W^X machine code");

    let (mut buf_a, mut buf_b) = (b"req1".to_vec(), b"req1".to_vec());
    let (mut s_a, mut s_b) = (1u64, 1u64);
    m_a.mutate_vec_in_place(&mut buf_a, 128, &mut s_a, 10_000, &[])?;
    m_b.mutate_vec_in_place(&mut buf_b, 128, &mut s_b, 10_000, &[])?;
    assert_eq!(buf_a, b"ALPHA:req1");
    assert_eq!(buf_b, b"BETA:req1");
    Ok(())
}

#[test]
fn compile_cache_singleflight_coalescing_and_l1_reset() -> Result<(), Box<dyn std::error::Error>> {
    reset_lua_compile_cache();
    assert_eq!(lua_cache_compiles(), 0);

    let unique_src = r#"
        local T = { 11, 22, 33, 44 }
        return function(buf)
            local acc = 0
            for i = 1, #T do acc = acc + T[i] end
            return buf .. tostring(acc)
        end
    "#;
    let barrier = Arc::new(Barrier::new(4));
    let mut handles = Vec::new();
    for _ in 0..4 {
        let b = Arc::clone(&barrier);
        handles.push(std::thread::spawn(move || {
            b.wait();
            compile_lua(unique_src).expect("concurrent compile_lua must succeed")
        }));
    }
    let compiled: Vec<_> = handles.into_iter().map(|h| h.join().expect("thread join")).collect();
    for pair in compiled.windows(2) {
        assert_eq!(pair[0].entry_ptr(), pair[1].entry_ptr());
        assert_ne!(pair[0].instance_id(), pair[1].instance_id());
    }
    let compiles = lua_cache_compiles();
    let waits_or_hits = lua_cache_singleflight_waits() + lua_cache_hits();
    assert!(
        compiles >= 1 && (compiles == 1 || waits_or_hits >= 1),
        "expected singleflight/L2 dedup: compiles={compiles}, waits_or_hits={waits_or_hits}"
    );
    Ok(())
}

#[cfg(feature = "jit")]
#[test]
fn inline_upval_trail_epilogue_unwinds_across_return_recursion_pcall_close_and_coroutines(
) -> Result<(), Box<dyn std::error::Error>> {
    let src = r#"
        local close_events = {}

        -- Fixed-arity sub-function with local upvalues: exercises fast inline call_indirect + trail_mark unwind!
        local function rec_closures(n, early)
            local cell = n * 10
            local getter = function() return cell end
            local setter = function(v) cell = v end
            if early then
                return getter()
            end
            if n <= 1 then
                setter(cell + 1)
                return getter()
            end
            local child_val = rec_closures(n - 1, false)
            setter(cell + 2)
            -- Outer `getter()` must still read THIS frame's `cell`, never clobbered by `n - 1`!
            assert(getter() == n * 10 + 2, "frame upvalue clobbered after recursion")
            return getter() + child_val
        end

        local function alloc_upval_and_throw(x)
            local captured = x + 100
            local _keep = function() return captured end
            local guard <close> = setmetatable({}, {
                __close = function() close_events[#close_events + 1] = "closed_" .. tostring(_keep()) end
            })
            if x < 0 then
                error("boom_" .. tostring(_keep()))
            end
            return _keep()
        end

        -- Outer captured cell must survive `pcall` abort unwinding inside `alloc_upval_and_throw`!
        local function outer_survivor()
            local outer_cell = 777
            local read_outer = function() return outer_cell end
            local ok1, v1 = pcall(alloc_upval_and_throw, 5)
            local ok2, e2 = pcall(alloc_upval_and_throw, -3)
            assert(ok1 and v1 == 105)
            assert(not ok2 and string.find(e2, "boom_97", 1, true))
            assert(read_outer() == 777, "outer upval_remap corrupted by pcall error unwind")
            return read_outer()
        end

        -- Coroutine yielding while holding open frame-local upvalue cells.
        local co = coroutine.create(function()
            local c_val = 50
            local bump = function(d) c_val = c_val + d; return c_val end
            local r1 = coroutine.yield(bump(5))
            return bump(r1)
        end)
        local ok_c1, y1 = coroutine.resume(co)
        local r_rec = rec_closures(6, false) + rec_closures(3, true)
        local ok_c2, y2 = coroutine.resume(co, 15)
        assert(ok_c1 and y1 == 55 and ok_c2 and y2 == 70)

        local surv = outer_survivor()
        return string.format("%d:%d:%s", r_rec, surv, close_events[1])
    "#;
    let out = eval_lua(src)?;
    // rec_closures(6,false): (11) + (22) + (32) + (42) + (52) + (62) = 221; + rec_closures(3,true)=30 => 251.
    assert_eq!(out, b"251:777:closed_105");
    Ok(())
}

#[test]
fn loop_string_concat_builder_preserves_immutability_and_runs_in_linear_allocs(
) -> Result<(), Box<dyn std::error::Error>> {
    let immutability_src = r#"
        -- 1. Pre-loop alias must NEVER be mutated by in-place loop builder!
        local base = "init_" .. "seed"
        local alias_before = base
        local s = base
        for i = 1, 32 do
            s = s .. "!"
        end
        assert(alias_before == "init_seed" and #s == 9 + 32, "pre-loop alias mutated")

        -- 2. Nested inner loop storing each finished string into a table.
        local snaps = {}
        for i = 1, 4 do
            local row = ""
            for j = 1, 5 do
                row = row .. tostring(i) .. ","
            end
            snaps[i] = row
        end
        assert(snaps[1] == "1,1,1,1,1," and snaps[4] == "4,4,4,4,4,", "inner loop snapshot corrupted")

        -- 3. Self-concat (`s = s .. s`) + `MAX_DYN_STR_BYTES` (262,144 B) cap + mid-loop reset.
        local dbl = "ab"
        for _ = 1, 18 do
            dbl = dbl .. dbl
        end
        assert(#dbl == 262144 and string.sub(dbl, 1, 4) == "abab", "self-concat cap mismatch")

        local rst = ""
        for i = 1, 8 do
            if i == 5 then rst = "R:" end
            rst = rst .. tostring(i)
        end
        assert(rst == "R:5678", "mid-loop reset failed")

        -- 4. `__concat` metamethod stashing its returned string must never be overwritten on next iter!
        local stashed = {}
        local acc = setmetatable({}, {
            __concat = function(_, rhs)
                local res = "mm_" .. rhs
                stashed[#stashed + 1] = res
                return res
            end
        })
        for i = 1, 4 do
            acc = acc .. tostring(i)
        end
        assert(stashed[1] == "mm_1" and acc == "mm_1234", "__concat stashed string mutated")

        -- 5. Recursive function with its own loop builder.
        local function rec_build(d)
            local out = ""
            for k = 1, 3 do
                if d > 0 then
                    out = out .. "[" .. rec_build(d - 1) .. "]"
                else
                    out = out .. tostring(k)
                end
            end
            return out
        end
        assert(rec_build(1) == "[123][123][123]", "recursive loop builder mismatch")
        return "concat_immutable_ok"
    "#;
    assert_eq!(eval_lua(immutability_src)?, b"concat_immutable_ok");

    // Verify 256-iteration loop string concat allocates O(1) dynamic arena strings instead of 256!
    #[cfg(all(feature = "jit", not(target_family = "wasm")))]
    {
        use std::time::Duration;

        use cit_lua::lua::{profile_and_benchmark_lua_mutator, JitBenchmarkOptions, JitDisasmMode};

        let rep = profile_and_benchmark_lua_mutator(
            r#"
            local CHUNK = "0123456789abcdef"
            return function(buf)
                local s = buf
                for _ = 1, 256 do
                    s = s .. CHUNK
                end
                return tostring(#s)
            end
            "#,
            b"seed:",
            &[],
            &JitBenchmarkOptions {
                iterations: 8,
                max_wall_time: Duration::from_millis(50),
                disasm_mode: JitDisasmMode::SummaryOnly,
                ..JitBenchmarkOptions::default()
            },
        )?;
        let bench = rep.benchmark.expect("benchmark summary present");
        assert!(
            bench.peak_dyn_strings <= 4,
            "expected O(1) dynamic arena string slots for 256-iter loop concat, got {}",
            bench.peak_dyn_strings
        );
    }
    Ok(())
}

#[cfg(feature = "jit")]
#[test]
fn full_iso_lua54_stdlib_completeness_suite() -> Result<(), Box<dyn std::error::Error>> {
    let counter = AtomicUsize::new(0);
    let _ = counter.fetch_add(1, Ordering::Relaxed);

    let src = r##"
        -- 1. Core globals, _VERSION, warn, tonumber(2..=36 + hex floats), tostring(__tostring/__name), __metatable.
        assert(_VERSION == "Lua 5.4")
        assert(warn("alpha", "beta", 123) == nil)
        assert(not pcall(warn))
        assert(not pcall(warn, {}))

        assert(tonumber("101101", 2) == 45)
        assert(tonumber("-zz", 36) == -1295)
        assert(tonumber("  +7F ", 16) == 127)
        assert(tonumber("not_a_num", 16) == nil)
        assert(not pcall(tonumber, "10", 1))
        assert(not pcall(tonumber, "10", 37))
        assert(tonumber("0x1.8p2") == 6.0)

        local named = setmetatable({}, { __name = "Widget", __metatable = "locked_mt" })
        assert(getmetatable(named) == "locked_mt")
        assert(string.find(tostring(named), "^Widget: 0x"))
        assert(not pcall(setmetatable, named, {}))

        local custom_str = setmetatable({ v = 9 }, { __tostring = function(s) return "val=" .. s.v end })
        assert(tostring(custom_str) == "val=9" and string.format("[%s]", custom_str) == "[val=9]")

        local a1, a2, a3 = assert(42, "extra", true)
        assert(a1 == 42 and a2 == "extra" and a3 == true)
        local ok_tbl_err, tbl_err = pcall(assert, false, { code = 404 })
        assert(not ok_tbl_err and type(tbl_err) == "table" and tbl_err.code == 404)

        assert(rawequal(1, 1.0) and not rawequal("a", "b") and rawlen("abcd") == 4 and rawlen({ 7, 8, 9 }) == 3)
        assert(select("#", "x", nil, "z") == 3)
        local s_neg1, s_neg2 = select(-2, 10, 20, 30)
        assert(s_neg1 == 20 and s_neg2 == 30)

        -- 2. `math.*` completeness (incl. exact base-2 / base-10 log, atan2, modf, fmod, ult, randomseed).
        assert(math.type(3) == "integer" and math.type(3.5) == "float" and math.type("3") == nil)
        assert(math.tointeger(12.0) == 12 and math.tointeger(12.5) == nil)
        assert(math.ult(0, -1) and math.maxinteger == 0x7fffffffffffffff and math.mininteger == (-0x7fffffffffffffff - 1))
        assert(math.log(8, 2) == 3.0 and math.log(1000, 10) == 3.0 and math.abs(math.log(math.exp(2.0), nil) - 2.0) < 1e-12)
        assert(math.abs(math.atan(1.0, 1.0) - (math.pi / 4.0)) < 1e-12)
        assert(math.abs(math.atan(1.0, nil) - (math.pi / 4.0)) < 1e-12)
        assert(math.abs(math.deg(math.rad(180.0)) - 180.0) < 1e-9)
        local mi, mf = math.modf(-3.75)
        assert(mi == -3 and mf == -0.75)
        assert(math.fmod(-10, 3) == -1 and not pcall(math.fmod, 5, 0))
        math.randomseed(12345, 67890)
        local r_first = math.random(1, 1000000)
        math.randomseed(12345, 67890)
        assert(math.random(1, 1000000) == r_first)

        -- 3. `table.*` completeness (incl. overlapping `table.move`, `pack`, `unpack`, `sort`).
        local mv = { 10, 20, 30, 40, 50 }
        assert(table.move(mv, 1, 3, 2) == mv)
        assert(table.concat(mv, ",") == "10,10,20,30,50")
        assert(table.move(mv, 3, 5, 1) == mv)
        assert(table.concat(mv, ",") == "20,30,50,30,50")
        local dst = {}
        table.move({ 7, 8, 9 }, 1, 3, 2, dst)
        assert(dst[1] == nil and dst[2] == 7 and dst[3] == 8 and dst[4] == 9)
        assert(not pcall(table.move, mv, 1, 2, math.maxinteger))

        local pk = table.pack("a", nil, "c")
        assert(pk.n == 3 and pk[1] == "a" and pk[3] == "c")
        local u1, u2, u3 = table.unpack(pk, 1, pk.n)
        assert(u1 == "a" and u2 == nil and u3 == "c")

        -- 4. `string.*` completeness (`rep` with sep, `%q` literals, `pack`/`unpack`/`packsize`).
        assert(string.rep("ab", 3, "-") == "ab-ab-ab" and string.rep("ab", 0, "-") == "")
        assert(string.format("%q|%q|%q|%q", nil, true, false, math.mininteger) == "nil|true|false|0x8000000000000000")
        assert(string.format("%q", "a\"b\n\0009z") == "\"a\\\"b\\\n\\0009z\"")
        assert(string.format("%q|%q", 0.0 / 0.0, math.huge) == "(0/0)|1e9999")
        assert(not pcall(string.format, "%10q", "hi"))
        assert(not pcall(string.format, "%q", {}))

        assert(string.packsize("<bhi4I8fd") == 1 + 2 + 4 + 8 + 4 + 8)
        assert(not pcall(string.packsize, "z"))
        assert(not pcall(string.packsize, "s2"))
        local blob = string.pack(">i2s2B", -300, "ok", 250)
        local p_i, p_s, p_b, p_next = string.unpack(">i2s2B", blob)
        assert(p_i == -300 and p_s == "ok" and p_b == 250 and p_next == #blob + 1)

        -- 5. `utf8.*` & `coroutine.close` (suspended + errored dead coroutine) + read-only stdlib tables.
        assert(utf8.char(0x41, 0x3BB, 0x20AC) == "Aλ€")
        assert(#string.match("λ", utf8.charpattern) == 2)

        local co_ok = coroutine.create(function() coroutine.yield("step1") end)
        local r_ok, y_ok = coroutine.resume(co_ok)
        assert(r_ok and y_ok == "step1" and coroutine.status(co_ok) == "suspended")
        assert(coroutine.close(co_ok) == true and coroutine.status(co_ok) == "dead")

        local co_err = coroutine.create(function() error({ tag = "coro_fail" }) end)
        local r_err, e_obj = coroutine.resume(co_err)
        assert(not r_err and e_obj.tag == "coro_fail" and coroutine.status(co_err) == "dead")
        local c_ok, c_err = coroutine.close(co_err)
        assert(c_ok == false and c_err.tag == "coro_fail")

        -- First-class stdlib namespace tables work as values and reject mutation!
        local str_ns, math_ns, cor_ns = string, math, coroutine
        assert(str_ns.upper("ok") == "OK" and math_ns.max(2, 9) == 9 and type(cor_ns.create) == "function")
        assert(getmetatable(str_ns) == false)
        assert(not pcall(function() str_ns.upper = nil end))
        assert(not pcall(rawset, math_ns, "pi", 0))
        return "stdlib_54_complete"
    "##;
    let (val, _) = eval_lua_value(src, b"")?;
    assert_eq!(val, LuaValue::Bytes(b"stdlib_54_complete".to_vec()));
    Ok(())
}
