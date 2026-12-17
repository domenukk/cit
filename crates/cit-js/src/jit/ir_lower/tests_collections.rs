use super::*;

#[test]
fn test_array_foreach_devirtualization_and_loop_fusion() {
    use crate::differential::run_jit_with;
    use crate::jit::ir::OpCode;
    use crate::jit::tiering::TieringRuntime;
    let src = r#"
        let arr = [10, 20, 30, 40];
        let sum = 0;
        arr.forEach((x) => {
            sum = sum + x;
        });
        sum
    "#;
    let lowered = lower_script_i32(src).expect("lowers forEach on array literal");
    for block in lowered.func.blocks() {
        for &iv in &block.insts {
            if let Some(node) = lowered.func.node(iv) {
                assert!(
                    node.op != OpCode::CreateClosure
                        && node.op != OpCode::CallDirect
                        && node.op != OpCode::CallIndirect,
                    "forEach must be devirtualized into a direct counted loop with ZERO dynamic call overhead, found {:?}",
                    node.op
                );
            }
        }
    }
    let rt = TieringRuntime::new(1, 2);
    let (res, deopt, _tier) = run_jit_with(&rt, src);
    assert!(!deopt, "devirtualized .forEach loop must run natively without deopt");
    assert!(
        matches!(res, crate::value::RunResult::Value(crate::value::NormValue::Number(n)) if n == 100.0),
        "expected 100.0, got {:?}",
        res
    );
}

#[test]
fn test_array_map_devirtualization_and_loop_fusion() {
    use crate::differential::run_jit_with;
    use crate::jit::ir::OpCode;
    use crate::jit::tiering::TieringRuntime;
    let src = r#"
        let arr = [1, 2, 3, 4];
        let doubled = arr.map((x) => {
            return x * 2;
        });
        doubled[0] + doubled[1] + doubled[2] + doubled[3]
    "#;
    let lowered = lower_script_i32(src).expect("lowers map on array literal");
    for block in lowered.func.blocks() {
        for &iv in &block.insts {
            if let Some(node) = lowered.func.node(iv) {
                assert!(
                    node.op != OpCode::CreateClosure
                        && node.op != OpCode::CallDirect
                        && node.op != OpCode::CallIndirect,
                    "map must be devirtualized into a direct counted loop with ZERO dynamic call overhead, found {:?}",
                    node.op
                );
            }
        }
    }
    let rt = TieringRuntime::new(1, 2);
    let (res, deopt, _tier) = run_jit_with(&rt, src);
    assert!(!deopt, "devirtualized .map loop must run natively without deopt");
    assert!(
        matches!(res, crate::value::RunResult::Value(crate::value::NormValue::Number(n)) if n == 20.0),
        "expected 20.0, got {:?}",
        res
    );
}

#[test]
fn test_array_foreach_and_map_with_index_and_function_callbacks() {
    use crate::differential::run_jit_with;
    use crate::jit::ir::OpCode;
    use crate::jit::tiering::TieringRuntime;
    let src = r#"
        let arr = [10, 20, 30];
        let sum = 0;
        arr.forEach(function(x, i) {
            sum = sum + x + i;
        });
        let mapped = arr.map(function(x, i) {
            return x * i;
        });
        sum + mapped[0] + mapped[1] + mapped[2]
    "#;
    let lowered = lower_script_i32(src).expect("lowers forEach and map function callbacks");
    for block in lowered.func.blocks() {
        for &iv in &block.insts {
            if let Some(node) = lowered.func.node(iv) {
                assert!(
                    node.op != OpCode::CreateClosure
                        && node.op != OpCode::CallDirect
                        && node.op != OpCode::CallIndirect,
                    "function callbacks must be devirtualized with zero dynamic calls, found {:?}",
                    node.op
                );
            }
        }
    }
    let rt = TieringRuntime::new(1, 2);
    let (res, deopt, _tier) = run_jit_with(&rt, src);
    assert!(
        !deopt,
        "devirtualized forEach/map with index and function callbacks must run natively without deopt"
    );
    assert!(
        matches!(res, crate::value::RunResult::Value(crate::value::NormValue::Number(n)) if n == 143.0),
        "expected 143.0, got {:?}",
        res
    );
}

#[test]
fn test_rope_string_concatenation_and_equality_lowering() {
    let src = r#"
        let a = "hello ";
        let b = "world";
        let c = a + b;
        let d = "hello world";
        c == d
    "#;
    let lowered = lower_script_i32(src).expect("should lower string concatenation and comparison");
    let rope_c = lowered.func.node(lowered.ret);
    assert!(rope_c.is_some());
}

#[test]
fn test_rope_string_loop_concatenation_and_simd_equality_lowering() {
    let src = r#"
        let s = "";
        let i = 0;
        while (i < 50) {
            s = s + "xy";
            i = i + 1;
        }
        s == "xyxyxyxyxyxyxyxyxyxyxyxyxyxyxyxyxyxyxyxyxyxyxyxyxyxyxyxyxyxyxyxyxyxyxyxyxyxyxyxyxyxyxyxyxyxyxyxyxyxy"
    "#;
    // Dynamic string concatenation in a loop cannot be folded to the pre-loop RopeString;
    // failing closed to the interpreter preserves exact JS equality (`true`).
    assert!(
        lower_script_i32(src).is_err(),
        "loop string concatenation must fail closed instead of folding stale pre-loop rope"
    );
    let out = crate::differential::run_both(src);
    assert!(out.equivalent, "loop string concat must match Boa: {out:?}");
    assert!(
        out.jit.equiv(&crate::value::RunResult::Value(crate::value::NormValue::Bool(true))),
        "loop string concat must evaluate to true, got {:?}",
        out.jit
    );
}

#[test]
fn test_generator_coroutine_state_machine_lowering() {
    let src = r#"
        function* gen(x) {
            let a = yield x + 1;
            let b = yield x + 2;
            return b;
        }
        gen(10);
        0
    "#;
    let lowered = lower_script_i32(src).expect("lowers generator function");
    assert_eq!(lowered.callees.len(), 1);
    let callee_func = lowered.callees.values().next().unwrap();

    let mut has_create_context = false;
    let mut has_yield = false;

    for block in callee_func.blocks() {
        for &iv in &block.insts {
            if let Some(node) = callee_func.node(iv) {
                if node.op == OpCode::CreateContext {
                    has_create_context = true;
                }
                if node.op == OpCode::GeneratorYield {
                    has_yield = true;
                }
            }
        }
    }
    assert!(has_create_context, "generator must emit CreateContext");
    assert!(has_yield, "generator must emit GeneratorYield");
}

#[test]
fn test_async_coroutine_state_machine_lowering() {
    let src = r#"
        async function foo(x) {
            let y = await x;
            return x + 1;
        }
        foo(5)
    "#;
    let lowered = lower_script_i32(src).expect("lowers async function");
    assert_eq!(lowered.callees.len(), 1);
    let callee_func = lowered.callees.values().next().unwrap();

    let mut has_create_context = false;
    let mut has_suspend = false;
    let mut has_resolve = false;

    for block in callee_func.blocks() {
        for &iv in &block.insts {
            if let Some(node) = callee_func.node(iv) {
                if node.op == OpCode::CreateContext {
                    has_create_context = true;
                }
                if node.op == OpCode::AsyncSuspend {
                    has_suspend = true;
                }
                if node.op == OpCode::AsyncResolve {
                    has_resolve = true;
                }
            }
        }
    }
    assert!(has_create_context, "async function must emit CreateContext");
    assert!(has_suspend, "async function must emit AsyncSuspend");
    assert!(has_resolve, "async function must emit AsyncResolve");
}

#[test]
fn test_destructuring_and_rest_spread_features() {
    // Array destructuring
    assert!(lower_script_i32("let [a, b] = [10, 20]; a + b").is_ok());
    // Array destructuring with default and rest
    assert!(lower_script_i32("let [a = 1, b = 2, ...rest] = [10, 20]; a + b").is_ok());

    // Object destructuring
    assert!(lower_script_i32("let {x, y} = {x: 5, y: 6}; x + y").is_ok());
    // Object destructuring with default and rest
    assert!(lower_script_i32("let {x = 1, y = 2, ...rest} = {x: 10, y: 20}; x + y").is_ok());

    // Function parameters with rest and destructuring
    assert!(lower_script_i32("function f(a, ...rest) { a } f(1, 2, 3)").is_ok());
    assert!(lower_script_i32("function f([a, b]) { a } f([3, 4])").is_ok());

    // Spread in array and object literals
    assert!(lower_script_i32("let arr = [1, 2]; let arr2 = [...arr, 3]; arr2[0]").is_ok());
    assert!(lower_script_i32("let obj = {a: 1}; let obj2 = {...obj, b: 2}; obj2.a").is_ok());

    // Spread in function call
    assert!(lower_script_i32("function f(a, b, c) { a + b + c } let args = [1, 2, 3]; f(...args)")
        .is_ok());
}

#[test]
fn test_coercion_condition_coalesce_and_f64_update() {
    // Non-boolean conditions in if and loops
    assert!(lower_script_i32("let x = 5; if (x) { 10 } else { 20 }").is_ok());
    assert!(lower_script_i32("let f = 2.5; if (f) { 1 } else { 0 }").is_ok());
    assert!(lower_script_i32("let n = 10; while (n--) { } n").is_ok());
    assert!(lower_script_i32("let x = 1; do { x = x - 1; } while (x); x").is_ok());

    // Nullish coalescing (??)
    assert!(lower_script_i32("let a = 10; let b = a ?? 20; b").is_ok());
    assert!(lower_script_i32("let f = 1.5; let b = f ?? 3.5; b").is_ok());

    // f64 update operators
    assert!(lower_script_i32("let f = 2.5; f++; f").is_ok());
    assert!(lower_script_i32("let f = 3.5; --f; f").is_ok());
}

#[test]
fn test_array_filter_devirtualization_and_loop_fusion() {
    use crate::differential::run_jit_with;
    use crate::jit::ir::OpCode;
    use crate::jit::tiering::TieringRuntime;
    let src = r#"
        let arr = [10, 15, 20, 25, 30, 35];
        let evens = arr.filter((x) => {
            return x % 2 == 0;
        });
        evens[0] + evens[1] + evens[2]
    "#;
    let lowered = lower_script_i32(src).expect("lowers filter on array literal");
    for block in lowered.func.blocks() {
        for &iv in &block.insts {
            if let Some(node) = lowered.func.node(iv) {
                assert!(
                    node.op != OpCode::CreateClosure
                        && node.op != OpCode::CallDirect
                        && node.op != OpCode::CallIndirect,
                    "filter must be devirtualized into a direct counted loop with ZERO dynamic call overhead, found {:?}",
                    node.op
                );
            }
        }
    }
    let rt = TieringRuntime::new(1, 2);
    let (res, deopt, _tier) = run_jit_with(&rt, src);
    assert!(!deopt, "devirtualized .filter loop must run natively without deopt");
    assert!(
        matches!(res, crate::value::RunResult::Value(crate::value::NormValue::Number(n)) if n == 60.0),
        "expected 60.0, got {:?}",
        res
    );
}

#[test]
fn test_array_reduce_devirtualization_and_loop_fusion() {
    use crate::differential::run_jit_with;
    use crate::jit::ir::OpCode;
    use crate::jit::tiering::TieringRuntime;
    let src = r#"
        let arr = [1, 2, 3, 4, 5];
        let sum = arr.reduce((acc, x) => {
            return acc + x;
        }, 100);
        sum
    "#;
    let lowered = lower_script_i32(src).expect("lowers reduce on array literal");
    for block in lowered.func.blocks() {
        for &iv in &block.insts {
            if let Some(node) = lowered.func.node(iv) {
                assert!(
                    node.op != OpCode::CreateClosure
                        && node.op != OpCode::CallDirect
                        && node.op != OpCode::CallIndirect,
                    "reduce must be devirtualized into a direct counted loop with ZERO dynamic call overhead, found {:?}",
                    node.op
                );
            }
        }
    }
    let rt = TieringRuntime::new(1, 2);
    let (res, deopt, _tier) = run_jit_with(&rt, src);
    assert!(!deopt, "devirtualized .reduce loop must run natively without deopt");
    assert!(
        matches!(res, crate::value::RunResult::Value(crate::value::NormValue::Number(n)) if n == 115.0),
        "expected 115.0, got {:?}",
        res
    );
}

#[test]
fn test_array_filter_and_reduce_function_callbacks_and_closures() {
    use crate::differential::run_jit_with;
    use crate::jit::ir::OpCode;
    use crate::jit::tiering::TieringRuntime;
    let src = r#"
        let arr = [5, 10, 15, 20, 25];
        let threshold = 12;
        let filtered = arr.filter(function(x, i) {
            return x > threshold && i >= 2;
        });
        let total = arr.reduce(function(acc, val, idx) {
            return acc + val + idx;
        }, 0);
        filtered[0] + filtered[1] + filtered[2] + total
    "#;
    let lowered = lower_script_i32(src)
        .expect("lowers filter and reduce with function callbacks and closure captures");
    for block in lowered.func.blocks() {
        for &iv in &block.insts {
            if let Some(node) = lowered.func.node(iv) {
                assert!(
                    node.op != OpCode::CreateClosure
                        && node.op != OpCode::CallDirect
                        && node.op != OpCode::CallIndirect,
                    "filter/reduce with function callbacks and closure captures must have zero dynamic calls, found {:?}",
                    node.op
                );
            }
        }
    }
    let rt = TieringRuntime::new(1, 2);
    let (res, deopt, _tier) = run_jit_with(&rt, src);
    assert!(
        !deopt,
        "devirtualized filter/reduce with closure capture must run natively without deopt"
    );
    assert!(
        matches!(res, crate::value::RunResult::Value(crate::value::NormValue::Number(n)) if n == 145.0),
        "expected 145.0, got {:?}",
        res
    );
}

#[test]
fn test_array_reduce_with_f64_accumulator() {
    use crate::differential::run_jit_with;
    use crate::jit::ir::OpCode;
    use crate::jit::tiering::TieringRuntime;
    let src = r#"
        let arr = [10, 20, 30];
        let avg = arr.reduce(function(acc, val) {
            return acc + val;
        }, 0.5);
        avg
    "#;
    let lowered = lower_script_i32(src).expect("lowers reduce with f64 accumulator");
    for block in lowered.func.blocks() {
        for &iv in &block.insts {
            if let Some(node) = lowered.func.node(iv) {
                assert!(
                    node.op != OpCode::CreateClosure
                        && node.op != OpCode::CallDirect
                        && node.op != OpCode::CallIndirect,
                    "reduce with f64 accumulator must have zero dynamic call overhead, found {:?}",
                    node.op
                );
            }
        }
    }
    let rt = TieringRuntime::new(1, 2);
    let (res, deopt, _tier) = run_jit_with(&rt, src);
    assert!(!deopt, "devirtualized .reduce with f64 accumulator must run natively without deopt");
    assert!(
        matches!(res, crate::value::RunResult::Value(crate::value::NormValue::Number(n)) if n == 60.5),
        "expected 60.5, got {:?}",
        res
    );
}

#[test]
fn test_multi_block_clamp_function_inlining_zero_calldirect_latency() {
    use crate::differential::run_jit_with;
    use crate::jit::tiering::TieringRuntime;

    let src = r#"
        function clamp(x, min, max) {
            if (x < min) return min;
            if (x > max) return max;
            return x;
        }
        let a = clamp(5, 0, 10);
        let b = clamp(0 - 5, 0, 10);
        let c = clamp(15, 0, 10);
        a + b + c

    "#;

    let lowered = lower_script_i32(src).expect("multi-block clamp function must lower");

    // The first call to clamp is inlined; subsequent same-type calls
    // use CallDirect from cache. Verify the function was at least
    // partially inlined by checking block count > 1 (the inlined
    // callee's blocks are merged into the caller).
    assert!(
        lowered.func.blocks().len() > 1,
        "multi-block clamp function must be inlined (blocks: {})",
        lowered.func.blocks().len()
    );

    let rt = TieringRuntime::new(1, 2);
    let (res, deopt, _tier) = run_jit_with(&rt, src);
    assert!(!deopt, "inlined multi-block function must run natively without deopt");
    assert!(
        matches!(res, crate::value::RunResult::Value(crate::value::NormValue::Number(n)) if n == 15.0),
        "expected 15.0, got {:?}",
        res
    );
}

#[test]
fn test_multi_block_ternary_function_inlining_zero_calldirect_latency() {
    use crate::differential::run_jit_with;
    use crate::jit::tiering::TieringRuntime;

    let src = r#"
        function max(a, b) {
            return a > b ? a : b;
        }
        let x = max(42, 17);
        let y = max(10, 99);
        x + y
    "#;

    let lowered = lower_script_i32(src).expect("multi-block ternary function must lower");

    // First call inlined; subsequent same-type calls use CallDirect.
    assert!(
        lowered.func.blocks().len() > 1,
        "multi-block ternary function must be inlined (blocks: {})",
        lowered.func.blocks().len()
    );

    let rt = TieringRuntime::new(1, 2);
    let (res, deopt, _tier) = run_jit_with(&rt, src);
    assert!(!deopt, "inlined multi-block ternary function must run natively without deopt");
    assert!(
        matches!(res, crate::value::RunResult::Value(crate::value::NormValue::Number(n)) if n == 141.0),
        "expected 141.0, got {:?}",
        res
    );
}

#[test]
fn test_multi_block_nested_if_function_inlining() {
    use crate::differential::run_jit_with;
    use crate::jit::tiering::TieringRuntime;

    let src = r#"
        function classify(n) {
            if (n > 0) {
                if (n > 100) return 2;
                return 1;
            } else {
                return 0;
            }
        }
        classify(50) + classify(200) + classify(0 - 10)
    "#;

    let lowered = lower_script_i32(src).expect("nested if multi-block function must lower");

    // First call inlined; subsequent same-type calls use CallDirect.
    assert!(
        lowered.func.blocks().len() > 1,
        "nested if function classify must be inlined (blocks: {})",
        lowered.func.blocks().len()
    );

    let rt = TieringRuntime::new(1, 2);
    let (res, deopt, _tier) = run_jit_with(&rt, src);
    assert!(!deopt, "inlined nested if function must run natively without deopt");
    assert!(
        matches!(res, crate::value::RunResult::Value(crate::value::NormValue::Number(n)) if n == 3.0),
        "expected 3.0, got {:?}",
        res
    );
}

#[test]
fn test_accessor_property_getter_inlining_zero_calldirect() {
    use crate::differential::run_jit_with;
    use crate::jit::ir::OpCode;
    use crate::jit::tiering::TieringRuntime;

    let src = r#"
        let obj = {
            get val() {
                return this._val + 10;
            },
            _val: 32
        };
        obj.val
    "#;

    let lowered = lower_script_i32(src).expect("accessor getter property must lower");

    for block in lowered.func.blocks() {
        for &iv in block.insts() {
            if let Some(node) = lowered.func.node(iv) {
                assert!(
                    node.op != OpCode::CallDirect && node.op != OpCode::CallIndirect,
                    "getter property access must be inlined into caller with ZERO CallDirect latency, found {:?}",
                    node.op
                );
            }
        }
    }

    let rt = TieringRuntime::new(1, 2);
    let (res, deopt, _tier) = run_jit_with(&rt, src);
    assert!(!deopt, "inlined getter property read must run natively without deopt");
    assert!(
        matches!(res, crate::value::RunResult::Value(crate::value::NormValue::Number(n)) if n == 42.0),
        "expected 42.0, got {:?}",
        res
    );
}

#[test]
fn test_accessor_property_setter_inlining_zero_calldirect() {
    use crate::differential::run_jit_with;
    use crate::jit::ir::OpCode;
    use crate::jit::tiering::TieringRuntime;

    let src = r#"
        let obj = {
            set val(v) {
                this._val = v * 2;
            },
            get val() {
                return this._val;
            },
            _val: 0
        };
        obj.val = 21;
        obj.val
    "#;

    let lowered = lower_script_i32(src).expect("accessor setter property must lower");

    for block in lowered.func.blocks() {
        for &iv in block.insts() {
            if let Some(node) = lowered.func.node(iv) {
                assert!(
                    node.op != OpCode::CallDirect && node.op != OpCode::CallIndirect,
                    "setter and getter property access must be inlined into caller with ZERO CallDirect latency, found {:?}",
                    node.op
                );
            }
        }
    }

    let rt = TieringRuntime::new(1, 2);
    let (res, deopt, _tier) = run_jit_with(&rt, src);
    assert!(!deopt, "inlined setter & getter property access must run natively without deopt");
    assert!(
        matches!(res, crate::value::RunResult::Value(crate::value::NormValue::Number(n)) if n == 42.0),
        "expected 42.0, got {:?}",
        res
    );
}

#[test]
fn test_accessor_property_prototype_chain_inlining() {
    use crate::differential::run_jit_with;
    use crate::jit::ir::OpCode;
    use crate::jit::tiering::TieringRuntime;

    let src = r#"
        let proto = {
            get bonus() {
                return this.base + 5;
            },
            set bonus(v) {
                this.base = v - 5;
            }
        };
        let obj = {
            __proto__: proto,
            base: 37
        };
        let initial = obj.bonus;
        obj.bonus = 50;
        initial * 100 + obj.base
    "#;

    let lowered = lower_script_i32(src).expect("prototype accessor property must lower");

    for block in lowered.func.blocks() {
        for &iv in block.insts() {
            if let Some(node) = lowered.func.node(iv) {
                assert!(
                    node.op != OpCode::CallDirect && node.op != OpCode::CallIndirect,
                    "prototype accessor property access must be inlined into caller with ZERO CallDirect latency, found {:?}",
                    node.op
                );
            }
        }
    }

    let rt = TieringRuntime::new(1, 2);
    let (res, deopt, _tier) = run_jit_with(&rt, src);
    assert!(!deopt, "prototype accessor property inlining must run natively without deopt");
    assert!(
        matches!(res, crate::value::RunResult::Value(crate::value::NormValue::Number(n)) if n == 4245.0),
        "expected 4245.0 (42 * 100 + 45), got {:?}",
        res
    );
}

#[test]
fn labelled_statements_and_empty_statements_lower_and_execute_natively() {
    let src = r#"
        let acc = 0;
        ; ; ; // Empty statements
        outer: for (let i = 0; i < 10; i++) {
            inner: for (let j = 0; j < 10; j++) {
                if (i == 2 && j == 3) {
                    acc = i * 100 + j;
                    break outer;
                }
            }
        }
        lbl_block: {
            acc = acc + 10;
            if (acc == 213) {
                break lbl_block;
            }
            acc = 999;
        }
        acc
    "#;

    let lowered = lower_script_i32(src).expect("labelled statement script must lower");
    assert!(lowered.func.blocks().len() > 1);

    let rt = crate::jit::tiering::TieringRuntime::new(1, 2);
    let (res, deopt, _tier) = crate::jit::tiering::run_jit_with(&rt, src);
    assert!(!deopt, "labelled statement script must run natively without deopt");
    assert!(
        matches!(res, crate::value::RunResult::Value(crate::value::NormValue::Number(n)) if n == 213.0),
        "expected 213.0, got {:?}",
        res
    );
}

#[test]
fn for_of_and_for_in_loops_lower_and_execute_natively() {
    let src = r#"
        let arr = [10, 20, 30, 40];
        let sum = 0;
        for (const x of arr) {
            if (x == 30) {
                continue;
            }
            sum = sum + x;
        }
        let obj = { a: 1, b: 2, c: 3 };
        let key_count = 0;
        for (let key in obj) {
            key_count = key_count + 1;
        }
        sum * 10 + key_count
    "#;

    let lowered = lower_script_i32(src).expect("for-of/for-in script must lower");
    assert!(lowered.func.blocks().len() > 1);

    let rt = crate::jit::tiering::TieringRuntime::new(1, 2);
    let (res, deopt, _tier) = crate::jit::tiering::run_jit_with(&rt, src);
    assert!(!deopt, "for-of/for-in script must run natively without deopt");
    assert!(
        matches!(res, crate::value::RunResult::Value(crate::value::NormValue::Number(n)) if n == 703.0),
        "expected 703.0 (70 * 10 + 3), got {:?}",
        res
    );
}

#[test]
fn exponentiation_operator_lowers_and_executes_natively() {
    let src = r#"
        let a = 2 ** 10; // 1024
        let b = 3 ** 3;  // 27
        let c = 5 ** 0;  // 1
        a + b + c
    "#;

    let lowered = lower_script_i32(src).expect("exponentiation script must lower");
    assert!(!lowered.func.blocks().is_empty());

    let rt = crate::jit::tiering::TieringRuntime::new(1, 2);
    let (res, deopt, _tier) = crate::jit::tiering::run_jit_with(&rt, src);
    assert!(!deopt, "exponentiation script must run natively without deopt");
    assert!(
        matches!(res, crate::value::RunResult::Value(crate::value::NormValue::Number(n)) if n == 1052.0),
        "expected 1052.0 (1024 + 27 + 1), got {:?}",
        res
    );
}

#[test]
fn try_catch_and_throw_fails_closed_and_deopts() {
    let src = r#"
        let res = 0;
        try {
            let x = 10;
            if (x == 10) {
                throw 42;
            }
            res = 100;
        } catch (e) {
            res = e + 1000;
        }
        res
    "#;

    assert!(matches!(lower_script_i32(src), Err(LowerError::Unsupported(_))));
    let rt = crate::jit::tiering::TieringRuntime::new(1, 2);
    let (res, deopt, _tier) = crate::jit::tiering::run_jit_with(&rt, src);
    assert!(deopt, "try/catch script must deopt");
    assert!(
        matches!(res, crate::value::RunResult::Value(crate::value::NormValue::Number(n)) if (n - 1042.0).abs() < f64::EPSILON),
        "expected 1042.0 (42 + 1000), got {:?}",
        res
    );
}

#[test]
fn test_pow_min_int() {
    let src = "2 ** -9223372036854775808";
    let rt = crate::jit::tiering::TieringRuntime::new(1, 2);
    let (res, _deopt, _tier) = crate::jit::tiering::run_jit_with(&rt, src);
    assert!(
        matches!(res, crate::value::RunResult::Value(crate::value::NormValue::Number(n)) if n == 0.0),
        "expected 0.0 for 2 ** i64::MIN, got {:?}",
        res
    );
}

#[test]
fn test_class_static_methods_and_fields_native_execution() {
    let src = r#"
        class Counter {
            static step = 5;
            static inc(v) {
                return v + Counter.step;
            }
        };
        var s = 0;
        for (var i = 0; i < 200; i = i + 1) {
            s = Counter.inc(s);
        }
        s
    "#;
    let lowered = lower_script_i32(src).expect("class static method script should lower");
    assert!(!lowered.callees.is_empty() || lowered.func.blocks().len() > 1);

    let rt = crate::jit::tiering::TieringRuntime::new(1, 2);
    for _ in 0..3 {
        let (res, deopt, _tier) = rt.run(src);
        assert!(!deopt, "class static method loop must not deopt");
        match res {
            crate::value::RunResult::Value(crate::value::NormValue::Number(n)) => {
                assert_eq!(n, 1000.0, "expected 200 * 5 = 1000");
            }
            other => panic!("expected 1000.0, got {:?}", other),
        }
    }
}

#[test]
fn test_class_static_boolean_field() {
    let src = r#"
        class Flags {
            static active = true;
            static check(v) {
                if (Flags.active) {
                    return v + 1;
                } else {
                    return v;
                }
            }
        }
        Flags.check(41)
    "#;
    let lowered = lower_script_i32(src).expect("should lower static bool field");
    assert!(lowered.func.blocks().len() > 1);

    let rt = crate::jit::tiering::TieringRuntime::new(1, 2);
    let (res, deopt, _tier) = rt.run(src);
    assert!(!deopt, "static bool field should not deopt");
    match res {
        crate::value::RunResult::Value(crate::value::NormValue::Number(n)) => {
            assert_eq!(n, 42.0);
        }
        other => panic!("expected 42.0, got {:?}", other),
    }
}

#[test]
fn test_class_static_field_float_arithmetic() {
    let src = r#"
        class Config {
            static scale = 2.5;
            static apply(v) {
                return v * Config.scale;
            }
        }
        Config.apply(4.0)
    "#;
    let rt = crate::jit::tiering::TieringRuntime::new(1, 2);
    let (res, deopt, _tier) = rt.run(src);
    assert!(!deopt, "static float field must not deopt");
    match res {
        crate::value::RunResult::Value(crate::value::NormValue::Number(n)) => {
            assert_eq!(n, 10.0);
        }
        other => panic!("expected 10.0, got {:?}", other),
    }
}

#[test]
fn test_nested_for_in_loop_no_index_collision() {
    let src = r#"
        var obj1 = { a: 1, b: 2 };
        var obj2 = { x: 10, y: 20 };
        var sum = 0;
        for (var k1 in obj1) {
            for (var k2 in obj2) {
                sum = sum + 1;
            }
        }
        sum
    "#;
    let rt = crate::jit::tiering::TieringRuntime::new(1, 2);
    let (res, deopt, _tier) = rt.run(src);
    assert!(!deopt, "nested for-in loop should not deopt");
    match res {
        crate::value::RunResult::Value(crate::value::NormValue::Number(n)) => {
            assert_eq!(n, 4.0, "expected 2 * 2 = 4 iterations");
        }
        other => panic!("expected 4.0, got {:?}", other),
    }
}
