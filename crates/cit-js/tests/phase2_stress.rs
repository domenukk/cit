//! Milestone 2 (Phase 2 Language Features) Empirical Stress Test Suite
//! Target features:
//! 1. Dynamic & Polymorphic Method Calls (`CalleeRef::Indirect`)
//! 2. Arrow Functions & Lexical Closures (`ContextSlot`)
//! 3. Computed Property Access & Property Deletion
//! 4. Empirical Differential Fuzzing Harness (2,500 randomized iterations)

extern crate cit_js as boajit;
mod common;

use boajit::differential::DiffOutcome;
use common::{diff, Rng};

fn check_equivalent(label: &str, src: &str) -> DiffOutcome {
    let outcome = diff(src);
    assert!(
        outcome.equivalent,
        "differential divergence [{label}]\n  src: {src}\n  outcome: {outcome:?}"
    );
    outcome
}

// ===========================================================================
// Group 1: Dynamic & Polymorphic Method Calls (`CalleeRef::Indirect`)
// ===========================================================================

#[test]
fn stress_method_call_this_binding_simple() {
    let src = r#"
        let obj = {
            base: 100,
            add: function(a, b) {
                return this.base + a + b;
            }
        };
        obj.add(20, 30);
    "#;
    check_equivalent("method_call_this_binding_simple", src);
}

#[test]
fn stress_polymorphic_method_calls() {
    let src = r#"
        let shapeA = { val: 10, calc: function(x) { return this.val + x; } };
        let shapeB = { val: 20, extra: 5, calc: function(x) { return this.val * x + this.extra; } };
        let shapeC = { val: 30, calc: function(x) { return this.val - x; } };
        
        function invoke(o, arg) {
            return o.calc(arg);
        }
        
        let sum = 0;
        for (let i = 0; i < 9; i++) {
            let target = (i % 3 === 0) ? shapeA : ((i % 3 === 1) ? shapeB : shapeC);
            sum += invoke(target, i);
        }
        sum;
    "#;
    check_equivalent("polymorphic_method_calls", src);
}

#[test]
fn stress_chained_dynamic_property_method_invocation() {
    let src = r#"
        function make_calculator(seed) {
            return {
                acc: seed,
                add: function(n) { this.acc += n; return this; },
                mul: function(n) { this.acc *= n; return this; },
                sub: function(n) { this.acc -= n; return this; },
                value: function() { return this.acc; }
            };
        }
        make_calculator(5).add(10).mul(3).sub(4).value();
    "#;
    check_equivalent("chained_dynamic_property_method_invocation", src);
}

#[test]
fn stress_nested_factory_chained_method_calls() {
    let src = r#"
        let engine = {
            create_node: function(id) {
                return {
                    id: id,
                    child: null,
                    attach: function(c) { this.child = c; return this; },
                    get_child: function() { return this.child; },
                    eval: function(base) {
                        let c_val = this.child ? this.child.eval(base) : 0;
                        return base * this.id + c_val;
                    }
                };
            }
        };
        let n1 = engine.create_node(2);
        let n2 = engine.create_node(3);
        let n3 = engine.create_node(5);
        n1.attach(n2.attach(n3)).eval(10);
    "#;
    check_equivalent("nested_factory_chained_method_calls", src);
}

#[test]
fn stress_function_expression_calls_implicit_this() {
    let src = r#"
        let free_fn = function(a, b, c) {
            let self_check = (this === undefined) ? 100 : -999;
            return a * 100 + b * 10 + c + self_check;
        };
        free_fn(1, 2, 3);
    "#;
    check_equivalent("function_expression_calls_implicit_this", src);
}

#[test]
fn stress_detached_method_to_free_function_call() {
    let src = r#"
        let counter = {
            count: 42,
            get: function() {
                return (this && this.count !== undefined) ? this.count : -1;
            }
        };
        let m1 = counter.get();
        let detached = counter.get;
        let m2 = detached();
        m1 * 1000 + m2;
    "#;
    check_equivalent("detached_method_to_free_function_call", src);
}

// ===========================================================================
// Group 2: Arrow Functions & Lexical Closures (`ContextSlot`)
// ===========================================================================

#[test]
fn stress_closure_variable_survival_across_returns() {
    let src = r#"
        function make_counter(init, step) {
            let c = init;
            return () => {
                c += step;
                return c;
            };
        }
        let f = make_counter(10, 3);
        let g = make_counter(100, -5);
        let r1 = f(); // 13
        let r2 = f(); // 16
        let r3 = g(); // 95
        let r4 = f(); // 19
        let r5 = g(); // 90
        r1 + r2 * 10 + r3 * 100 + r4 * 1000 + r5 * 10000;
    "#;
    check_equivalent("closure_variable_survival_across_returns", src);
}

#[test]
fn stress_multi_level_nested_scope_capture_depth_greater_than_1() {
    let src = r#"
        function level1(a) {
            let x = a * 2;
            return function level2(b) {
                let y = b + 10;
                return function level3(c) {
                    let z = c * 3;
                    return (d) => a + x + b + y + c + z + d;
                };
            };
        }
        let fn = level1(5)(4)(3); // a=5, x=10, b=4, y=14, c=3, z=9
        fn(2); // 5 + 10 + 4 + 14 + 3 + 9 + 2 = 47
    "#;
    check_equivalent("multi_level_nested_scope_capture_depth_greater_than_1", src);
}

#[test]
fn stress_concurrent_shared_outer_variable_mutation() {
    let src = r#"
        function create_shared_store(initial) {
            let balance = initial;
            let history_count = 0;
            
            let deposit = (amount) => {
                balance += amount;
                history_count++;
                return balance;
            };
            let withdraw = (amount) => {
                if (balance >= amount) {
                    balance -= amount;
                    history_count++;
                    return true;
                }
                return false;
            };
            let stats = () => balance * 100 + history_count;
            
            return { deposit, withdraw, stats };
        }
        
        let account = create_shared_store(500);
        account.deposit(200);   // 700, count 1
        account.withdraw(150);  // 550, count 2
        account.withdraw(1000); // false, count 2
        account.deposit(50);    // 600, count 3
        account.stats();        // 60003
    "#;
    check_equivalent("concurrent_shared_outer_variable_mutation", src);
}

#[test]
fn stress_arrow_function_retaining_parent_lexical_this() {
    let src = r#"
        let owner = {
            id: 777,
            spawn_arrow: function() {
                return (bonus) => this.id + bonus;
            },
            spawn_regular: function() {
                return function(bonus) {
                    return (this ? this.id : 0) + bonus;
                };
            }
        };
        
        let arrow_fn = owner.spawn_arrow();
        let reg_fn = owner.spawn_regular();
        
        let foreign_obj = {
            id: 9999,
            m_arrow: arrow_fn,
            m_reg: reg_fn
        };
        
        // arrow_fn invoked as method of foreign_obj must STILL use owner (777)
        let res_arrow_method = foreign_obj.m_arrow(10); // 777 + 10 = 787
        let res_arrow_free = arrow_fn(10);            // 777 + 10 = 787
        
        // reg_fn invoked as method of foreign_obj uses foreign_obj (9999)
        let res_reg_method = foreign_obj.m_reg(10);   // 9999 + 10 = 10009
        
        res_arrow_method + res_arrow_free * 1000 + res_reg_method * 1000000;
    "#;
    check_equivalent("arrow_function_retaining_parent_lexical_this", src);
}

#[test]
fn stress_arrow_function_simple_invocation() {
    let src = r#"
        let add = (a, b) => a + b;
        add(10, 20);
    "#;
    check_equivalent("arrow_function_simple_invocation", src);
}

#[test]
fn stress_nested_arrow_functions_lexical_chain() {
    let src = r#"
        let scope = {
            multiplier: 5,
            build_chain: function() {
                return (a) => (b) => (c) => (this.multiplier + a) * (b + c);
            }
        };
        let chain = scope.build_chain()(2)(3)(4); // (5 + 2) * (3 + 4) = 7 * 7 = 49
        let hijacked = { multiplier: 100, run: scope.build_chain() };
        let chained_hijacked = hijacked.run(2)(3)(4); // lexical this still multiplier=5 => 49
        chain * 100 + chained_hijacked;
    "#;
    check_equivalent("nested_arrow_functions_lexical_chain", src);
}

// ===========================================================================
// Group 3: Computed Property Access & Property Deletion
// ===========================================================================

#[test]
fn stress_computed_property_dynamic_key_lookup() {
    let src = r#"
        let table = {
            k_0: 10,
            k_1: 20,
            k_2: 30,
            k_3: 40
        };
        let prefix = "k_";
        let total = 0;
        for (let i = 0; i < 4; i++) {
            let key = prefix + i;
            total += table[key];
        }
        total;
    "#;
    check_equivalent("computed_property_dynamic_key_lookup", src);
}

#[test]
fn stress_computed_property_write_and_read_shape_stability() {
    let src = r#"
        let dict = {};
        for (let i = 0; i < 10; i++) {
            dict["prop_" + i] = i * i;
        }
        let acc = 0;
        for (let j = 0; j < 10; j++) {
            acc += dict["prop_" + j];
        }
        acc;
    "#;
    check_equivalent("computed_property_write_and_read_shape_stability", src);
}

#[test]
fn stress_property_deletion_dot_and_bracket() {
    let src = r#"
        let obj = { a: 100, b: 200, c: 300, d: 400 };
        let d1 = delete obj.b;
        let key_c = "c";
        let d2 = delete obj[key_c];
        let d3 = delete obj.non_existent;
        
        let v_a = obj.a !== undefined ? obj.a : -1;
        let v_b = obj.b !== undefined ? obj.b : -2;
        let v_c = obj[key_c] !== undefined ? obj[key_c] : -3;
        let v_d = obj["d"] !== undefined ? obj["d"] : -4;
        
        (d1 ? 1 : 0) + (d2 ? 2 : 0) + (d3 ? 4 : 0) +
        v_a * 10 + v_b * 100 + v_c * 1000 + v_d * 10000;
    "#;
    check_equivalent("property_deletion_dot_and_bracket", src);
}

#[test]
fn stress_property_deletion_loop_no_stale_ic() {
    let src = r#"
        let checksum = 0;
        for (let iter = 0; iter < 12; iter++) {
            let record = { x: 50, y: 100, z: 150 };
            if (iter % 3 === 0) {
                delete record.x;
            } else if (iter % 3 === 1) {
                delete record["y"];
            }
            
            let vx = record.x;
            let vy = record["y"];
            let vz = record.z;
            
            let step = (vx !== undefined ? vx : 1) +
                       (vy !== undefined ? vy : 2) +
                       (vz !== undefined ? vz : 3);
            checksum += step;
        }
        checksum;
    "#;
    check_equivalent("property_deletion_loop_no_stale_ic", src);
}

#[test]
fn stress_computed_property_delete_and_readd_churn() {
    let src = r#"
        let store = { alpha: 1, beta: 2 };
        let score = 0;
        let k1 = "alpha";
        let k2 = "beta";
        
        for (let i = 0; i < 5; i++) {
            delete store[k1];
            score += (store[k1] === undefined) ? 10 : -100;
            store[k1] = (i + 1) * 100;
            score += store[k1];
            
            delete store.beta;
            score += (store.beta === undefined) ? 5 : -50;
            store.beta = (i + 1) * 200;
            score += store[k2];
        }
        score;
    "#;
    check_equivalent("computed_property_delete_and_readd_churn", src);
}

// ===========================================================================
// Group 4: Empirical Differential Fuzzing (2,500 Randomized Cases)
// ===========================================================================

fn generate_phase2_fuzz_case_early(
    mode: usize,
    init_a: i64,
    init_b: i64,
    step_1: i64,
    step_2: i64,
) -> Option<String> {
    let s = match mode {
        0 => format!(
            r#"
            let outer_var = {init_a};
            let inc = (dx) => {{ outer_var += dx; return outer_var; }};
            let dec = (dx) => {{ outer_var -= dx; return outer_var; }};
            let get = () => outer_var;
            
            let obj = {{
                v: {init_b},
                apply_inc: function(val) {{ return inc(val) + this.v; }},
                apply_dec: function(val) {{ return dec(val) + this.v; }}
            }};
            
            let res = 0;
            for (let i = 0; i < 6; i++) {{
                if (i % 2 === 0) {{
                    res += obj.apply_inc({step_1});
                }} else {{
                    res += obj.apply_dec({step_2});
                }}
            }}
            res + get();
            "#
        ),
        1 => format!(
            r#"
            let store = {{ p0: {init_a}, p1: {init_b}, p2: 100 }};
            let keys = ["p0", "p1", "p2"];
            let sum = 0;
            for (let i = 0; i < 8; i++) {{
                let k = keys[i % 3];
                if (i === 3) {{
                    delete store["p1"];
                }}
                let val = store[k];
                sum += (val !== undefined) ? val : -5;
                if (i === 5) {{
                    store["p1"] = (i + 1) * {step_1};
                }}
            }}
            sum;
            "#
        ),
        2 => format!(
            r#"
            function make_nest(seed) {{
                let state = seed;
                return function(factor) {{
                    let hidden = state * factor;
                    return (bonus) => {{
                        state += bonus;
                        return hidden + state;
                    }};
                }};
            }}
            let f1 = make_nest({init_a})({step_1});
            let f2 = make_nest({init_b})({step_2});
            let r1 = f1(3);
            let r2 = f1(5);
            let r3 = f2(2);
            r1 + r2 * 100 + r3 * 10000;
            "#
        ),
        _ => return None,
    };
    Some(s)
}

fn generate_phase2_fuzz_case(rng: &mut Rng, idx: usize) -> String {
    let init_a = (rng.below(50) as i64) + 1;
    let init_b = (rng.below(50) as i64) + 1;
    let step_1 = (rng.below(10) as i64) + 1;
    let step_2 = (rng.below(10) as i64) + 1;

    let mode = idx % 5;
    if let Some(s) = generate_phase2_fuzz_case_early(mode, init_a, init_b, step_1, step_2) {
        return s;
    }
    match mode {
        3 => format!(
            r#"
            let base_obj = {{
                tag: {init_a},
                calc: function(x, y) {{
                    return this.tag * x + y;
                }}
            }};
            let arr_builder = function(mult) {{
                return (x) => base_obj.calc(x, mult);
            }};
            let fn = arr_builder({step_1});
            let target = {{ tag: 9999, run: fn }};
            target.run({step_2}) + base_obj.calc(2, 3);
            "#
        ),
        _ => format!(
            r#"
            let dynamic_obj = {{}};
            for (let i = 0; i < 5; i++) {{
                dynamic_obj["k_" + i] = (i + 1) * {step_1};
            }}
            let acc = 0;
            for (let j = 0; j < 5; j++) {{
                let name = "k_" + j;
                if (j % 2 === 1) {{
                    delete dynamic_obj[name];
                }}
                let v = dynamic_obj[name];
                acc += (v !== undefined) ? v : {init_b};
            }}
            acc;
            "#
        ),
    }
}

#[test]
fn stress_empirical_differential_fuzzing_2500() {
    let mut rng = Rng::new(0xDEAD_BEEF_C0DE_F00D);
    let mut total_equivalent = 0;
    let mut total_deopted = 0;

    for idx in 0..2500 {
        let src = generate_phase2_fuzz_case(&mut rng, idx);
        let outcome = diff(&src);
        assert!(
            outcome.equivalent,
            "Differential mismatch in Phase 2 fuzzer iteration {idx}!\nSrc:\n{src}\nOutcome: {outcome:?}"
        );
        total_equivalent += 1;
        if outcome.deopted {
            total_deopted += 1;
        }
    }

    eprintln!(
        "Phase 2 empirical differential fuzzing complete: {total_equivalent}/2500 equivalent ({total_deopted} deopted)."
    );
}
