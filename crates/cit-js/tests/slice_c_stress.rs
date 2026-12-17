//! Slice C Adversarial Stress Tests for boajit JIT Lowerer
//! Targets: Break, Continue, Switch, and scalar edge_args coercions in `src/jit/ir_lower.rs`.

extern crate cit_js as boajit;
mod common;

use boajit::differential::DiffOutcome;
use common::diff;

fn check_equivalent(label: &str, src: &str) -> DiffOutcome {
    let outcome = diff(src);
    assert!(
        outcome.equivalent,
        "differential divergence [{label}]\n  src: {src}\n  outcome: {outcome:?}"
    );
    outcome
}

// ---------------------------------------------------------------------------
// Group 1: Deeply nested loops with labeled break / continue across Switch
// ---------------------------------------------------------------------------

#[test]
fn stress_nested_loop_labeled_break_continue_switch() {
    let src = r#"
        let acc = 0;
        outer: for (let i = 0; i < 5; i++) {
            let j = 0;
            middle: while (j < 5) {
                j++;
                let k = 0;
                do {
                    k++;
                    switch (i + j + k) {
                        case 3:
                            acc += 1;
                            continue outer;
                        case 5:
                            acc += 10;
                            break middle;
                        case 7:
                            acc += 100;
                            break outer;
                        default:
                            acc += 1000;
                            break;
                    }
                } while (k < 3);
            }
        }
        acc;
    "#;
    check_equivalent("nested_loop_labeled_break_continue_switch", src);
}

#[test]
fn stress_switch_inside_loop_labeled_continue() {
    let src = r#"
        let s = 0;
        loop1: for (let i = 0; i < 10; i++) {
            loop2: for (let j = 0; j < 5; j++) {
                switch (i % 3) {
                    case 0:
                        s += i;
                        continue loop1;
                    case 1:
                        s += j;
                        continue loop2;
                    case 2:
                        s += i * j;
                        break;
                }
            }
        }
        s;
    "#;
    check_equivalent("switch_inside_loop_labeled_continue", src);
}

#[test]
fn stress_deeply_nested_switch_break_chain() {
    let src = r#"
        let sum = 0;
        lbl_outer: for (let x = 0; x < 4; x++) {
            lbl_inner: for (let y = 0; y < 4; y++) {
                switch (x) {
                    case 0:
                        switch (y) {
                            case 0: sum += 1; break;
                            case 1: sum += 2; break lbl_inner;
                            case 2: sum += 3; break lbl_outer;
                            default: sum += 4; break;
                        }
                        sum += 10;
                        break;
                    case 1:
                        switch (y) {
                            case 0: sum += 100; continue lbl_outer;
                            case 1: sum += 200; continue lbl_inner;
                            default: sum += 300; break;
                        }
                        sum += 1000;
                        break;
                    default:
                        sum += 10000;
                        break;
                }
            }
        }
        sum;
    "#;
    check_equivalent("deeply_nested_switch_break_chain", src);
}

// ---------------------------------------------------------------------------
// Group 2: Switch statements with complex fall-throughs, missing defaults, side-effects
// ---------------------------------------------------------------------------

#[test]
fn stress_switch_fallthrough_no_default() {
    let src = r#"
        let acc = 0;
        for (let i = 0; i < 6; i++) {
            switch (i) {
                case 0:
                    acc += 1;
                case 1:
                    acc += 2;
                    break;
                case 2:
                case 3:
                    acc += 4;
                case 4:
                    acc += 8;
                    break;
            }
        }
        acc;
    "#;
    check_equivalent("switch_fallthrough_no_default", src);
}

#[test]
fn stress_switch_default_in_middle_with_fallthrough() {
    let src = r#"
        let res = 0;
        for (let x = 0; x < 4; x++) {
            switch (x) {
                case 1:
                    res += 10;
                default:
                    res += 100;
                case 2:
                    res += 1000;
                    break;
                case 3:
                    res += 10000;
                    break;
            }
        }
        res;
    "#;
    check_equivalent("switch_default_in_middle_with_fallthrough", src);
}

#[test]
fn stress_switch_default_at_top() {
    let src = r#"
        let val = 0;
        for (let i = 0; i < 3; i++) {
            switch (i) {
                default:
                    val += 100;
                case 1:
                    val += 10;
                    break;
                case 2:
                    val += 1;
                    break;
            }
        }
        val;
    "#;
    check_equivalent("switch_default_at_top", src);
}

#[test]
fn stress_switch_expressions_with_mutations() {
    let src = r#"
        let x = 0;
        let y = 10;
        let acc = 0;
        for (let i = 0; i < 5; i++) {
            switch (x++) {
                case (y += 1, 0):
                    acc += y;
                    break;
                case (y -= 2, 2):
                    acc += y * 2;
                    break;
                default:
                    acc += y * 10;
                    break;
            }
        }
        acc + x * 100 + y * 1000;
    "#;
    check_equivalent("switch_expressions_with_mutations", src);
}

#[test]
fn stress_switch_multiple_breaks_in_conditional() {
    let src = r#"
        let total = 0;
        for (let i = 0; i < 10; i++) {
            switch (i % 4) {
                case 0:
                    if (i > 4) {
                        total += 1;
                        break;
                    } else {
                        total += 2;
                        break;
                    }
                case 1:
                case 2:
                    if (i === 1) break;
                    if (i === 2) {
                        total += 10;
                    }
                    total += 20;
                    break;
                default:
                    total += 100;
                    break;
            }
        }
        total;
    "#;
    check_equivalent("switch_multiple_breaks_in_conditional", src);
}

// ---------------------------------------------------------------------------
// Group 3: Alternating variable type bindings (Bool <-> I32 -> F64) across edges
// ---------------------------------------------------------------------------

#[test]
fn stress_alternating_types_bool_i32_f64_in_loop_switch() {
    let src = r#"
        let v = true;
        let sum = 0;
        for (let i = 0; i < 12; i++) {
            switch (i % 4) {
                case 0:
                    v = 10;
                    break;
                case 1:
                    v = 2.5;
                    break;
                case 2:
                    v = false;
                    break;
                case 3:
                    v = true;
                    break;
            }
            if (v === true) {
                sum += 1;
            } else if (v === false) {
                sum += 2;
            } else {
                sum += v;
            }
        }
        sum;
    "#;
    check_equivalent("alternating_types_bool_i32_f64_in_loop_switch", src);
}

#[test]
fn stress_switch_arm_type_divergence_join() {
    let src = r#"
        let acc = 0;
        for (let i = 0; i < 10; i++) {
            let x;
            switch (i % 3) {
                case 0:
                    x = 5;
                    break;
                case 1:
                    x = 1.25;
                    break;
                case 2:
                    x = (i > 5);
                    break;
            }
            if (x === true) acc += 100;
            else if (x === false) acc += 10;
            else acc += x;
        }
        acc;
    "#;
    check_equivalent("switch_arm_type_divergence_join", src);
}

#[test]
fn stress_scalar_coercion_chain_backedge() {
    let src = r#"
        let s = false;
        let res = 0;
        for (let i = 0; i < 15; i++) {
            switch (i % 5) {
                case 0:
                    s = 1;
                    break;
                case 1:
                    s = 2.5;
                    break;
                case 2:
                    s = s * 2;
                    break;
                case 3:
                    s = true;
                    break;
                case 4:
                    s = 42;
                    break;
            }
            res += (s === true ? 100 : (s === false ? 0 : s));
        }
        res;
    "#;
    check_equivalent("scalar_coercion_chain_backedge", src);
}

#[test]
fn stress_loop_carried_f64_widening_with_switch_break() {
    let src = r#"
        let acc = 0;
        for (let i = 0; i < 20; i++) {
            switch (i % 2) {
                case 0:
                    acc += 0.5;
                    break;
                case 1:
                    acc += 1;
                    break;
            }
        }
        acc;
    "#;
    check_equivalent("loop_carried_f64_widening_with_switch_break", src);
}

// ---------------------------------------------------------------------------
// Group 4: Round 2 Adversarial Stress Tests (Stacked labels, dynamic F64 rebinds, type alternating)
// ---------------------------------------------------------------------------

#[test]
fn stress_stacked_labels_triple_loop_break_continue_switch() {
    let src = r#"
        let acc = 0;
        outer: for (let i = 0; i < 4; i++) {
            l1: for (let j = 0; j < 4; j++) {
                l2: for (let k = 0; k < 4; k++) {
                    switch (i * 4 + j + k) {
                        case 0:
                            acc += 1;
                            continue l1;
                        case 1:
                            acc += 2;
                            continue l2;
                        case 2:
                            acc += 3;
                            continue outer;
                        case 5:
                            acc += 10;
                            break l1;
                        case 9:
                            acc += 20;
                            break l2;
                        case 14:
                            acc += 100;
                            break outer;
                        default:
                            acc += 1000;
                            break;
                    }
                }
            }
        }
        acc;
    "#;
    check_equivalent("stacked_labels_triple_loop_break_continue_switch", src);
}

#[test]
fn stress_stacked_labels_switch_statement() {
    let src = r#"
        let sum = 0;
        for (let i = 0; i < 5; i++) {
            l1: l2: l3: switch (i) {
                case 0:
                    sum += 1;
                    break l1;
                case 1:
                    sum += 2;
                    break l2;
                case 2:
                    sum += 3;
                    break l3;
                case 3:
                    for (let k = 0; k < 3; k++) {
                        if (k === 1) break l2;
                        sum += 10;
                    }
                    break;
                default:
                    sum += 100;
                    break;
            }
        }
        sum;
    "#;
    check_equivalent("stacked_labels_switch_statement", src);
}

#[test]
fn stress_switch_multi_var_f64_rebind_widening() {
    let src = r#"
        let a = 1;
        let b = 2;
        let c = 3;
        let total = 0;
        for (let i = 0; i < 10; i++) {
            switch (i % 4) {
                case 0:
                    a = 1.5;
                    b = b + 0.25;
                    break;
                case 1:
                    b = 2.75;
                    c = c * 0.5;
                    // fallthrough
                case 2:
                    c = 3.125;
                    a = a + 1;
                    break;
                default:
                    a = a + b + c;
                    break;
            }
            total = total + a + b + c;
        }
        total;
    "#;
    check_equivalent("switch_multi_var_f64_rebind_widening", src);
}

#[test]
fn stress_alternating_type_bindings_loop_switch_backedge() {
    let src = r#"
        let flag = true;
        let num = 5;
        let accum = 0;
        for (let i = 0; i < 15; i++) {
            switch (i % 6) {
                case 0:
                    flag = (num > 10);
                    num = 1;
                    break;
                case 1:
                    flag = 100;
                    num = 2.5;
                    break;
                case 2:
                    flag = false;
                    num = num + 1.25;
                    break;
                case 3:
                    flag = 3.5;
                    num = 10;
                    break;
                case 4:
                    flag = (flag === 3.5);
                    break;
                default:
                    flag = true;
                    num = 0;
                    break;
            }
            accum += (flag === true ? 10 : (flag === false ? 20 : (flag > 0 ? flag : 0))) + num;
        }
        accum;
    "#;
    check_equivalent("alternating_type_bindings_loop_switch_backedge", src);
}

#[test]
fn stress_stacked_labels_nested_while_do_while() {
    let src = r#"
        let res = 0;
        w1: w2: while (res < 100) {
            let k = 0;
            d1: d2: do {
                k++;
                switch (k + res) {
                    case 1:
                        res += 5;
                        continue d1;
                    case 6:
                        res += 10;
                        continue w2;
                    case 15:
                        res += 20;
                        break d2;
                    case 35:
                        res += 50;
                        break w1;
                    default:
                        res += 1;
                        break;
                }
            } while (k < 5);
        }
        res;
    "#;
    check_equivalent("stacked_labels_nested_while_do_while", src);
}

#[test]
fn stress_switch_nested_widening_divergence() {
    let src = r#"
        let x = 0;
        let y = 0;
        let res = 0;
        for (let i = 0; i < 8; i++) {
            switch (i % 3) {
                case 0:
                    x = i + 0.5;
                    switch (i) {
                        case 0: y = 10; break;
                        case 3: y = 20.5; break;
                        default: y = 30; break;
                    }
                    break;
                case 1:
                    switch (i) {
                        case 1: x = 100; y = 1.25; break;
                        case 4: x = 200.75; y = 200; break;
                        default: break;
                    }
                    break;
                default:
                    res += x + y;
                    break;
            }
            res += x * 2 + y * 3;
        }
        res;
    "#;
    check_equivalent("switch_nested_widening_divergence", src);
}
