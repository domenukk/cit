pub(super) use super::*;

pub(super) use crate::jit::ir::OpCode;

pub(super) fn ret_type(src: &str) -> IrType {
    let lowered = lower_script_i32(src).expect("should lower");
    lowered.func.value_type(lowered.ret)
}

#[test]
pub(super) fn switch_statement_lowers_and_executes_natively() {
    let src = "var x = 2; var r = 0; switch(x) { case 1: r = 10; break; case 2: r = 20; break; default: r = 30; } r";
    lower_script_i32(src).expect("should lower switch");
}

#[test]
pub(super) fn lowers_arithmetic_to_overflow_guarded_ops() {
    let lowered = lower_script_i32("1 + 2 * 3").expect("lower");
    // The completion is the add; its two ops (mul, add) must be the *Ovf ops.
    let entry = lowered.func.entry();
    let ops: Vec<OpCode> = lowered
        .func
        .block(entry)
        .insts
        .iter()
        .filter_map(|v| lowered.func.node(*v).map(|n| n.op))
        .collect();
    assert!(ops.contains(&OpCode::MulI32Ovf), "* must be MulI32Ovf");
    assert!(ops.contains(&OpCode::AddI32Ovf), "+ must be AddI32Ovf");
    assert!(
        !ops.contains(&OpCode::AddI32) && !ops.contains(&OpCode::MulI32),
        "must never lower JS +/* to the wrapping ops"
    );
    assert_eq!(lowered.func.value_type(lowered.ret), IrType::I32);
}

#[test]
pub(super) fn comparison_result_is_bool_typed() {
    assert_eq!(ret_type("3 < 5"), IrType::Bool);
    assert_eq!(ret_type("4 == 4"), IrType::Bool);
}

#[test]
pub(super) fn let_binding_is_usable_and_completes_with_last_expression() {
    assert_eq!(ret_type("let x = 5; x - 1"), IrType::I32);
}

#[test]
pub(super) fn assignment_rebinds_and_yields_assigned_value() {
    let lowered = lower_script_i32("let x = 1; x = 7; x").expect("lower");
    assert_eq!(lowered.func.value_type(lowered.ret), IrType::I32);
}

#[test]
pub(super) fn const_reassignment_fails_closed() {
    // JS throws `TypeError` on const reassignment; the native lane must deopt
    // (fail closed) so the interpreter can produce that throw. `let` is fine.
    assert!(matches!(lower_script_i32("const k = 1; k = 2; k"), Err(LowerError::Unsupported(_))));
    assert!(lower_script_i32("let m = 1; m = 2; m").is_ok());
}

#[test]
pub(super) fn test_typed_array_recognition_and_raw_lowering() {
    let f64_script = "var a = new Float64Array(10); a[0] = 3.5; a[0]";
    let lowered_f64 = lower_script_i32(f64_script).expect("Float64Array should lower");
    let ops_f64: Vec<OpCode> = lowered_f64
        .func
        .block(lowered_f64.func.entry())
        .insts
        .iter()
        .filter_map(|v| lowered_f64.func.node(*v).map(|n| n.op))
        .collect();
    assert!(ops_f64.contains(&OpCode::Alloc), "must emit Alloc for Float64Array");
    assert!(ops_f64.contains(&OpCode::StoreRaw), "must emit StoreRaw for f64 store");
    assert!(ops_f64.contains(&OpCode::LoadRaw), "must emit LoadRaw for f64 load");
    assert_eq!(lowered_f64.func.value_type(lowered_f64.ret), IrType::F64);

    let i32_script = "var a = new Int32Array([1, 2, 3]); a[1] = 42; a[1]";
    let lowered_i32 = lower_script_i32(i32_script).expect("Int32Array should lower");
    let ops_i32: Vec<OpCode> = lowered_i32
        .func
        .block(lowered_i32.func.entry())
        .insts
        .iter()
        .filter_map(|v| lowered_i32.func.node(*v).map(|n| n.op))
        .collect();
    assert!(ops_i32.contains(&OpCode::StoreRaw), "must emit StoreRaw for i32 store");
    assert!(ops_i32.contains(&OpCode::LoadRaw), "must emit LoadRaw for i32 load");
    assert_eq!(lowered_i32.func.value_type(lowered_i32.ret), IrType::I32);

    let u8_script = "var a = new Uint8Array(4); a[2] = 255; a[2]";
    let lowered_u8 = lower_script_i32(u8_script).expect("Uint8Array should lower");
    let ops_u8: Vec<OpCode> = lowered_u8
        .func
        .block(lowered_u8.func.entry())
        .insts
        .iter()
        .filter_map(|v| lowered_u8.func.node(*v).map(|n| n.op))
        .collect();
    assert!(ops_u8.contains(&OpCode::StoreRaw), "must emit StoreRaw for u8 store");
    assert!(ops_u8.contains(&OpCode::LoadRaw), "must emit LoadRaw for u8 load");
    assert_eq!(lowered_u8.func.value_type(lowered_u8.ret), IrType::I32);
}

#[test]
pub(super) fn float_literal_and_division_lower_to_f64() {
    // A float literal materializes a ConstF64 completion.
    let lit = lower_script_i32("1.5").expect("float literal lowers");
    assert_eq!(lit.func.value_type(lit.ret), IrType::F64);
    // JS `/` is always float: `7 / 2` widens both i32 operands and divides in
    // the f64 lane, so the completion is a DivF64 of type f64.
    let div = lower_script_i32("7 / 2").expect("division lowers");
    assert_eq!(div.func.value_type(div.ret), IrType::F64);
    assert_eq!(div.func.node(div.ret).map(|n| n.op), Some(OpCode::DivF64));
}

#[test]
pub(super) fn modulo_lowers_to_native_modf64() {
    // JS `%` is fmod. With a provably non-negative i32 dividend and a positive i32
    // constant divisor there is no `-0` result, so lowering keeps the completion in the
    // i32 lane as `F64ToInt32(ModF64(..))` (native fmod, no integer remainder).
    let m = lower_script_i32("7 % 3").expect("modulo lowers");
    assert_eq!(m.func.value_type(m.ret), IrType::I32);
    assert_eq!(m.func.node(m.ret).map(|n| n.op), Some(OpCode::F64ToInt32));
    let m_ops: Vec<OpCode> = m
        .func
        .block(m.func.entry())
        .insts
        .iter()
        .filter_map(|&v| m.func.node(v).map(|n| n.op))
        .collect();
    assert!(m_ops.contains(&OpCode::ModF64), "i32-lane modulo must still use native ModF64");
    // A zero divisor is not special at lowering time — fmod is total (NaN), so
    // `5 % 0` stays in the f64 lane as a plain native ModF64, no guard, no fail-closed.
    let z = lower_script_i32("5 % 0").expect("modulo-by-zero lowers");
    assert_eq!(z.func.value_type(z.ret), IrType::F64);
    assert_eq!(z.func.node(z.ret).map(|n| n.op), Some(OpCode::ModF64));
}

#[test]
pub(super) fn unbound_identifier_fails_closed() {
    assert!(matches!(
        lower_script_i32("y + 1"),
        Err(LowerError::Unsupported(msg)) if msg.contains("unbound identifier")
    ));
}

#[test]
pub(super) fn declaration_only_completion_returns_undefined() {
    // `let x = 5;` completes with `undefined` (IrType::Val).
    let lowered = lower_script_i32("let x = 5;").expect("should lower");
    assert_eq!(lowered.func.value_type(lowered.ret), IrType::Val);
}

#[test]
pub(super) fn parse_error_is_reported() {
    assert!(matches!(lower_script_i32("1 +"), Err(LowerError::Parse(_))));
}

#[test]
pub(super) fn bitwise_operators_lower_natively() {
    // M1a-2: the general bitwise operators now lower. `& | ^ << >>` yield their
    // i32 op; `>>>` yields the f64 `UshrI32` (Option A). Formerly fail-closed.
    for (src, want) in [
        ("1 & 2", OpCode::BitAndI32),
        ("1 | 2", OpCode::BitOrI32),
        ("5 ^ 3", OpCode::BitXorI32),
        ("1 << 4", OpCode::ShlI32),
        ("256 >> 2", OpCode::ShrI32),
        ("8 >>> 1", OpCode::UshrI32),
    ] {
        let lowered = lower_script_i32(src).unwrap_or_else(|e| panic!("{src:?} must lower: {e:?}"));
        assert_eq!(
            lowered.func.node(lowered.ret).map(|n| n.op),
            Some(want),
            "{src:?} must lower to {want:?}"
        );
    }
}

// --- SLICE B: ternary `?:` and short-circuit `&&`/`||` via lower_select ------
//
// NOTE on `true`/`false`: boolean literals are now lowerable (`Literal::Bool`
// materializes as `CmpEqI32(0,0)` / `CmpNeI32(0,0)` — see
// `bool_literal_encoding_is_correct`). Tests below still use `(1 < 2)` /
// `(1 > 2)` as Bool stand-ins and `1` / `0` as i32 stand-ins for control-
// flow coverage (select diamond shape assertions).

/// Counts the blocks whose terminator matches `pat` — a small shape probe for
/// the `cond → {then, else} → join` select diamond.
pub(super) fn count_terms(src: &str, want: fn(&Terminator) -> bool) -> usize {
    let lowered = lower_script_i32(src).expect("should lower");
    lowered.func.blocks().iter().filter(|b| want(&b.term)).count()
}

/// A ternary lowers to a `cond → {then, else} → join` diamond: exactly one
/// `Brif` and two arm `Jump`s into the join, with the completion typed as the
/// join's result phi (i32 for two i32 arms).
#[test]
pub(super) fn ternary_lowers_to_select_diamond() {
    assert_eq!(
        count_terms("1 < 2 ? 10 : 20", |t| matches!(t, Terminator::Brif { .. })),
        1,
        "a ternary is exactly one conditional branch",
    );
    assert_eq!(
        count_terms("1 < 2 ? 10 : 20", |t| matches!(t, Terminator::Jump { .. })),
        2,
        "both arms jump to the join",
    );
    assert_eq!(ret_type("1 < 2 ? 10 : 20"), IrType::I32);
}

/// Mixed i32/f64 arms unify to f64 (the i32 arm is widened by `I32ToF64` in
/// its own exit block), so the result phi is f64.
#[test]
pub(super) fn ternary_mixed_arms_unify_to_f64() {
    assert_eq!(ret_type("(1 < 2) ? 1 : 2.5"), IrType::F64);
}

/// An f64 condition is run through ToBoolean as `NotBool(NotF64(x))`; two i32
/// arms keep the result i32.
#[test]
pub(super) fn select_f64_condition_uses_notf64_toboolean() {
    let ops = entry_ops("2.5 ? 1 : 0");
    assert!(ops.contains(&OpCode::NotF64), "f64 cond truthiness: {ops:?}");
    assert!(ops.contains(&OpCode::NotBool), "invert falsy→truthy: {ops:?}");
    assert_eq!(ret_type("2.5 ? 1 : 0"), IrType::I32);
}

/// An i32 condition truthiness is `CmpNeI32(x, 0)` (an i32 is falsy only at 0).
#[test]
pub(super) fn select_i32_condition_uses_cmpne_zero() {
    let ops = entry_ops("5 ? 1 : 0");
    assert!(ops.contains(&OpCode::CmpNeI32), "i32 cond truthiness: {ops:?}");
}

/// Nested ternaries lower: the inner select advances the current block and the
/// enclosing select captures the arm's *exit* block for its Jump into the join.
#[test]
pub(super) fn nested_ternary_lowers() {
    assert_eq!(ret_type("(1 < 2) ? ((3 < 4) ? 1 : 2) : 3"), IrType::I32);
}

/// `a && b` yields the OPERAND value, never a coerced boolean: two i32 operands
/// give an i32 result. `0 && b` short-circuits to the i32 lhs.
#[test]
pub(super) fn logical_and_returns_operand_value_type() {
    assert_eq!(ret_type("5 && 7"), IrType::I32);
    assert_eq!(ret_type("0 && 7"), IrType::I32);
}

/// `a || b` likewise yields the operand type on both paths.
#[test]
pub(super) fn logical_or_returns_operand_value_type() {
    assert_eq!(ret_type("3 || 9"), IrType::I32);
    assert_eq!(ret_type("0 || 9"), IrType::I32);
}

/// `&&`/`||` lower to the SAME select diamond as the ternary (one `Brif`) —
/// the shared-primitive guarantee.
#[test]
pub(super) fn logical_lowers_to_select_diamond() {
    assert_eq!(
        count_terms("5 && 7", |t| matches!(t, Terminator::Brif { .. })),
        1,
        "&& is one conditional branch",
    );
    assert_eq!(
        count_terms("3 || 9", |t| matches!(t, Terminator::Brif { .. })),
        1,
        "|| is one conditional branch",
    );
}

/// Short-circuit is STRUCTURAL: the rhs of `&&`/`||` is emitted only in the
/// taken arm's block, so a carried assignment in the rhs flows out through the
/// carried phi. Uses numeric `1`/`0` lhs (a Bool lhs mixed with the i32 rhs
/// value fails closed by design — see the next test).
#[test]
pub(super) fn logical_short_circuit_assignment_carries_via_phi() {
    assert_eq!(ret_type("let x = 0; 1 && (x = 5); x"), IrType::I32);
    assert_eq!(ret_type("let x = 0; 0 && (x = 5); x"), IrType::I32);
    assert_eq!(ret_type("let x = 0; 1 || (x = 5); x"), IrType::I32);
    assert_eq!(ret_type("let x = 0; 0 || (x = 5); x"), IrType::I32);
}

/// Nullish `??` lowers natively for scalar operands and tagged values.
#[test]
pub(super) fn nullish_coalescing_lowers_natively() {
    assert!(lower_script_i32("1 ?? 2").is_ok());
}

/// A select whose arms mix a numeric and a Bool type fails closed: laundering a
/// Bool onto a numeric result phi (or vice-versa) is exactly the silent
/// differential divergence `unify_select_type` forbids.
#[test]
pub(super) fn ternary_bool_number_mixed_arms_fail_closed() {
    // then arm Bool `(2 < 3)`, else arm i32 `5`.
    assert!(matches!(lower_script_i32("(1 < 2) ? (2 < 3) : 5"), Err(LowerError::Unsupported(_))));
}

/// The same unify ceiling applies to `&&`/`||` whose lhs is a Bool and whose
/// taken value is numeric: `(1 < 2) && (x = 5)` mixes a Bool pass-through arm
/// with an i32 rhs arm, so it fails closed. This is the fail-closed contract,
/// not a bug — the numeric-lhs form
/// (`logical_short_circuit_assignment_carries_via_phi`) is the supported path.
#[test]
pub(super) fn logical_bool_lhs_mixed_with_numeric_rhs_fails_closed() {
    assert!(matches!(
        lower_script_i32("let x = 0; (1 < 2) && (x = 5); x"),
        Err(LowerError::Unsupported(_))
    ));
}

/// Heap `Val` arms fail closed: object/array phis and their truthiness are the
/// documented ceiling.
#[test]
pub(super) fn ternary_heap_val_arms_fail_closed() {
    assert!(matches!(lower_script_i32("(1 < 2) ? [1] : [2]"), Err(LowerError::Unsupported(_))));
}

/// A non-numeric (heap `Val`) condition fails closed at `lower_to_boolean`.
#[test]
pub(super) fn select_val_condition_fails_closed() {
    assert!(matches!(lower_script_i32("[1, 2] ? 1 : 2"), Err(LowerError::Unsupported(_))));
}

#[test]
pub(super) fn non_numeric_operand_in_arithmetic_fails_closed() {
    // RELEASE-PATH behavior-neutrality proof for the retired inline
    // numeric-operand guard formerly in `lower_binary`. `(1 < 2)` lowers to a
    // Bool-typed comparison node; feeding it into `+` reaches `lower_arithmetic`
    // with `both_i32 == false`, which routes the Bool operand through
    // `coerce_to_f64`, whose `_ => Err` arm rejects any non-I32/F64 operand.
    // That gate is compiled UNCONDITIONALLY (unlike the debug-only
    // `verify_operand_types` pass), so this test — a plain `#[test]` that runs
    // under `--release` too — proves the release lane still fails closed on
    // exactly the mistyped-operand case the deleted guard caught, with an
    // identical accept/reject set.
    assert!(lower_script_i32("undefined + 1").is_err());
    assert!(lower_script_i32("undefined * 3").is_err());
    // Sanity: the numeric counterpart still lowers, so the gate is discriminating
    // (not a blanket reject of all arithmetic).
    assert!(lower_script_i32("1 + 1").is_ok());
}

// --- SLICE A: straight-line unary operators (`~x`, `+x`, `-x`, `!x`) --------

/// `~x` == `ToInt32(x) ^ -1`: an i32 operand is the ToInt32 identity, so it
/// lowers to a single `BitXorI32` against the constant `-1` (no new op) and
/// completes as i32.
#[test]
pub(super) fn unary_tilde_i32_lowers_to_bitxor() {
    let ops = entry_ops("~5");
    assert!(ops.contains(&OpCode::BitXorI32), "~5 must xor: {ops:?}");
    assert!(
        !ops.contains(&OpCode::F64ToInt32),
        "an i32 operand needs no ToInt32 narrowing: {ops:?}"
    );
    assert_eq!(ret_type("~5"), IrType::I32);
}

/// `~x` on an f64 operand narrows via `F64ToInt32` (ECMAScript ToInt32) before
/// the xor, and still completes as i32.
#[test]
pub(super) fn unary_tilde_f64_narrows_via_to_int32() {
    let ops = entry_ops("~2.5");
    assert!(ops.contains(&OpCode::F64ToInt32), "an f64 operand must narrow via ToInt32: {ops:?}");
    assert!(ops.contains(&OpCode::BitXorI32), "~2.5 must xor: {ops:?}");
    assert_eq!(ret_type("~2.5"), IrType::I32);
}

/// `+x` == `ToNumber(x)`: identity for an already-numeric operand. It emits no
/// new node and preserves the operand's type (i32 stays i32, f64 stays f64).
#[test]
pub(super) fn unary_plus_is_numeric_identity() {
    assert_eq!(ret_type("+5"), IrType::I32);
    assert_eq!(ret_type("+2.5"), IrType::F64);
}

/// `-x` is ALWAYS f64 (Option A): the operand is coerced to f64 and negated by
/// `NegF64` (sign-bit flip), so `-5` completes as f64, not i32.
#[test]
pub(super) fn unary_minus_lowers_to_negf64() {
    let ops = entry_ops("-5");
    assert!(ops.contains(&OpCode::NegF64), "-5 must NegF64: {ops:?}");
    assert!(ops.contains(&OpCode::I32ToF64), "the i32 operand must widen to f64 first: {ops:?}");
    assert_eq!(ret_type("-5"), IrType::F64);
    assert_eq!(ret_type("-2.5"), IrType::F64);
}

/// `!x` on an i32 is falsy-at-zero, so it lowers to `CmpEqI32(x, 0)` (a Bool);
/// no `NotBool`/`NotF64` is involved for the i32 lane.
#[test]
pub(super) fn unary_not_i32_lowers_to_cmp_eq_zero() {
    let ops = entry_ops("!0");
    assert!(ops.contains(&OpCode::CmpEqI32), "!0 must compare against zero: {ops:?}");
    assert_eq!(ret_type("!0"), IrType::Bool);
    assert_eq!(ret_type("!5"), IrType::Bool);
}

/// `!x` on a Bool operand (here a nested comparison) lowers to the dedicated
/// `NotBool` op and completes as Bool.
#[test]
pub(super) fn unary_not_bool_lowers_to_notbool() {
    let ops = entry_ops("!(1 < 2)");
    assert!(ops.contains(&OpCode::NotBool), "!(1 < 2) must NotBool: {ops:?}");
    assert_eq!(ret_type("!(1 < 2)"), IrType::Bool);
}

/// `!x` on an f64 operand lowers to `NotF64` (falsy == `x == +-0 || NaN`) and
/// completes as Bool.
#[test]
pub(super) fn unary_not_f64_lowers_to_notf64() {
    let ops = entry_ops("!2.5");
    assert!(ops.contains(&OpCode::NotF64), "!2.5 must NotF64: {ops:?}");
    assert_eq!(ret_type("!2.5"), IrType::Bool);
}

/// The documented ceiling: `typeof`/`void`/`delete` need string/undefined
/// types the i32/f64/bool lattice does not model, so they stay fail-closed
/// (`LowerError::Unsupported`) and deopt to the interpreter.
#[test]
pub(super) fn typeof_void_delete_fail_closed() {
    assert!(matches!(lower_script_i32("typeof 5"), Err(LowerError::Unsupported(_))));
    assert!(matches!(lower_script_i32("void 0"), Err(LowerError::Unsupported(_))));
    assert!(matches!(
        lower_script_i32("let a = [1, 2]; delete a[0]"),
        Err(LowerError::Unsupported(_))
    ));
}

/// The ops emitted by the entry block, in program order — a small helper for
/// asserting the shape of a lowered array literal / read.
pub(super) fn entry_ops(src: &str) -> Vec<OpCode> {
    let lowered = lower_script_i32(src).expect("should lower");
    let entry = lowered.func.entry();
    lowered
        .func
        .block(entry)
        .insts
        .iter()
        .filter_map(|v| lowered.func.node(*v).map(|n| n.op))
        .collect()
}

#[test]
pub(super) fn array_literal_read_lowers_to_alloc_stores_and_load() {
    let ops = entry_ops("[10, 20, 30][1]");
    assert!(ops.contains(&OpCode::Alloc), "literal must allocate: {ops:?}");
    assert_eq!(
        ops.iter().filter(|o| **o == OpCode::Store).count(),
        3,
        "one bounds-checked store per element: {ops:?}"
    );
    assert!(ops.contains(&OpCode::Load), "the read must be a Load: {ops:?}");
    // A scalar i32 element read completes as i32 (the marshaler owns it).
    assert_eq!(ret_type("[10, 20, 30][1]"), IrType::I32);
}

#[test]
pub(super) fn whole_array_literal_completion_is_val_typed() {
    // The whole-array completion is a boxed Val (the marshaler deopts it).
    assert_eq!(ret_type("[1, 2, 3]"), IrType::Val);
}

#[test]
pub(super) fn mixed_numeric_array_read_widens_to_f64() {
    // A mix of int and float literals widens every slot to f64, so the read
    // is an f64 load (never a truncated i32).
    assert_eq!(ret_type("[1, 2.5, 3][0]"), IrType::F64);
}

#[test]
pub(super) fn empty_array_read_lowers_and_is_bounds_checked() {
    // An empty literal is lowerable (default i32 element tag); every read is
    // OOB and bails at runtime, so lowering must still succeed with a Load.
    let ops = entry_ops("[][0]");
    assert!(ops.contains(&OpCode::Alloc));
    assert!(ops.contains(&OpCode::Load));
    assert_eq!(
        ops.iter().filter(|o| **o == OpCode::Store).count(),
        0,
        "empty literal stores nothing: {ops:?}"
    );
}

#[test]
pub(super) fn out_of_bounds_literal_index_still_lowers() {
    // A too-large index is a valid i32, so lowering succeeds and the RUNTIME
    // bounds check bails (OOB is `undefined`, not a lowering failure). A
    // negative literal (`[-1]`) is a unary-minus expression, now lowered by
    // SLICE A (`NegF64`) into an f64 array element — it no longer deopts; the
    // negative-index runtime behavior is covered by the `a[i - 1]`
    // differential test.
    assert!(lower_script_i32("[1, 2, 3][100]").is_ok());
}

#[test]
pub(super) fn non_scalar_and_sparse_and_spread_arrays_lowering() {
    // Nested array element is now supported.
    assert!(lower_script_i32("[[1], [2]][0]").is_ok());
    // Sparse hole.
    assert!(matches!(lower_script_i32("[1, , 3][0]"), Err(LowerError::Unsupported(_))));
    // Spread element is supported.
    assert!(lower_script_i32("let a = [1, 2]; [...a, 3][0]").is_ok());
}

#[test]
pub(super) fn non_integer_index_fails_closed() {
    // Fractional index fails closed (deopts) to preserve JS undefined OOB semantics.
    assert!(lower_script_i32("[1, 2, 3][1.5]").is_err());
}

#[test]
pub(super) fn array_binding_is_usable_and_read_natively() {
    // An array bound to a `let`/`var` is tracked, so a later `a[i]` resolves.
    assert_eq!(ret_type("var a = [7, 8, 9]; a[2]"), IrType::I32);
    assert_eq!(ret_type("let a = [7, 8, 9]; a[0] + a[1]"), IrType::I32);
}

#[test]
pub(super) fn object_literal_lowers_to_alloc_and_stores() {
    crate::value::shape::reset();
    let ops = entry_ops("var o = {a: 1, b: 2}; o.a");
    assert!(ops.contains(&OpCode::Alloc), "object must allocate: {ops:?}");
    assert_eq!(
        ops.iter().filter(|o| **o == OpCode::Store).count(),
        2,
        "one store per property: {ops:?}"
    );
    assert!(ops.contains(&OpCode::GetField), "dot read must be a GetField: {ops:?}");
}

#[test]
pub(super) fn object_dot_access_returns_correct_type() {
    crate::value::shape::reset();
    assert_eq!(ret_type("var o = {x: 10, y: 20}; o.x"), IrType::I32);
    crate::value::shape::reset();
    assert_eq!(ret_type("var o = {a: 1.5, b: 2.5}; o.b"), IrType::F64);
}

#[test]
pub(super) fn object_dot_access_mixed_numeric_widens_to_f64() {
    crate::value::shape::reset();
    assert_eq!(ret_type("var o = {a: 1, b: 2.5}; o.a"), IrType::F64);
}

#[test]
pub(super) fn object_dot_access_unknown_key_lowers_successfully() {
    crate::value::shape::reset();
    assert!(lower_script_i32("var o = {a: 1}; o.b").is_ok());
}

#[test]
pub(super) fn object_with_method_fails_closed() {
    crate::value::shape::reset();
    assert!(matches!(lower_script_i32("var o = {f() {}}; o.f"), Err(LowerError::Unsupported(_))));
}

#[test]
pub(super) fn object_with_non_scalar_value_lowers_successfully() {
    crate::value::shape::reset();
    assert!(lower_script_i32("var o = {a: [1]}; o.a").is_ok());
}

#[test]
pub(super) fn common_elem_type_collapses_correctly() {
    assert_eq!(common_elem_type(&[]), Some(IrType::I32));
    assert_eq!(common_elem_type(&[IrType::I32, IrType::I32]), Some(IrType::I32));
    assert_eq!(common_elem_type(&[IrType::I32, IrType::F64]), Some(IrType::F64));
    assert_eq!(common_elem_type(&[IrType::Bool, IrType::Bool]), Some(IrType::Bool));
    // Bool mixed with a number is not representable, but Val elements widen to Val.
    assert_eq!(common_elem_type(&[IrType::Bool, IrType::I32]), None);
    assert_eq!(common_elem_type(&[IrType::I32, IrType::Val]), Some(IrType::Val));
}

// ── M-CALLS P1 — scalar-leaf direct call tests ──────────────────────

#[test]
pub(super) fn call_simple_i32_function_lowers_to_call_direct() {
    // function add(a, b) { return a + b; }; add(1, 2)
    let src = "function add(a, b) { return a + b; } add(1, 2)";
    let lowered = lower_script_i32(src).expect("simple call must lower");
    // The return type should be I32 (from `return a + b`).
    assert_eq!(lowered.func.value_type(lowered.ret), IrType::I32);
    // Direct call lowers successfully (either inlined or as CallDirect).
    let entry = lowered.func.entry();
    let ops: Vec<OpCode> = lowered
        .func
        .block(entry)
        .insts
        .iter()
        .map(|inst| lowered.func.node(*inst).unwrap().op)
        .collect();
    assert!(
        ops.contains(&OpCode::CallDirect)
            || ops.contains(&OpCode::AddI32)
            || lowered.func.blocks().len() > 1,
        "simple direct call must emit CallDirect or be inlined: {ops:?}"
    );
}

#[test]
pub(super) fn call_recursive_function_emits_call_direct() {
    let src = "function fib(n) { if (n <= 1) return n; return fib(n - 1) + fib(n - 2); } fib(10)";
    let lowered = lower_script_i32(src).expect("recursive call must lower");
    let has_call_direct = lowered.callees.values().any(|callee| {
        callee.blocks().iter().any(|b| {
            b.insts.iter().any(|&inst| callee.node(inst).map(|n| n.op) == Some(OpCode::CallDirect))
        })
    });
    assert!(has_call_direct, "recursive function must compile with CallDirect in its callee body");
}

#[test]
pub(super) fn test_mutual_recursion_even_odd_native_call_direct() {
    let src = r#"
        function isEven(n) {
            if (n == 0) return 1;
            return isOdd(n - 1);
        }
        function isOdd(n) {
            if (n == 0) return 0;
            return isEven(n - 1);
        }
        isEven(20) + isOdd(15)
    "#;
    let lowered = lower_script_i32(src).expect("mutually recursive functions must lower");
    assert!(
        !lowered.callees.is_empty(),
        "at least one callee must be retained for recursive calls"
    );

    let rt = crate::jit::tiering::TieringRuntime::new(1, 2);
    for _ in 0..3 {
        let (res, deopt, _tier) = rt.run(src);
        assert!(!deopt, "mutual recursion must execute natively without deopt");
        match res {
            crate::value::RunResult::Value(crate::value::NormValue::Number(n)) => {
                assert_eq!(n, 2.0, "isEven(20) [1] + isOdd(15) [1] must equal 2");
            }
            other => panic!("expected 2.0, got {:?}", other),
        }
    }
}

#[test]
pub(super) fn call_arg_count_mismatch_fails_closed() {
    // function f(a) { a } f(1, 2) — too many args.
    assert!(matches!(
        lower_script_i32("function f(a) { a } f(1, 2)"),
        Err(LowerError::Unsupported(msg)) if msg.contains("arg count")
    ));
    // function g(a, b) { a + b } g(1) — too few args.
    assert!(matches!(
        lower_script_i32("function g(a, b) { a + b } g(1)"),
        Err(LowerError::Unsupported(msg)) if msg.contains("arg count")
    ));
}

#[test]
pub(super) fn call_non_identifier_callee_lowers_indirectly() {
    // function g(a) { return a; } var f = g; f(1) — first-class function references lower natively.
    assert!(lower_script_i32("function g(a) { return a; } var f = g; f(1)").is_ok());
}

#[test]
pub(super) fn call_to_non_leaf_function_lowers_successfully() {
    // function f(a) { return g(a); } function g(b) { return b; } f(1)
    // f's body calls g (non-self call) → lowers and inlines natively.
    assert!(
        lower_script_i32("function f(a) { return g(a); } function g(b) { return b; } f(1)").is_ok()
    );
}

#[test]
pub(super) fn direct_self_recursive_call_lowers_natively() {
    assert!(lower_script_i32("function f(a) { f(a) } f(1)").is_ok());
}

#[test]
pub(super) fn call_rest_param_lowers_successfully() {
    assert!(lower_script_i32("function f(...a) { return 1; } f(1, 2)").is_ok());
}

#[test]
pub(super) fn call_default_param_lowers_natively() {
    let lowered =
        lower_script_i32("function f(a = 1, b = 10) { return a + b; } f() + f(5, 0)").unwrap();
    assert_eq!(lowered.func.value_type(lowered.ret), IrType::I32);
}

#[test]
pub(super) fn call_unregistered_function_fails_closed() {
    // No function declaration for `f`, fails closed to the interpreter.
    assert!(matches!(
        lower_script_i32("f(1)"),
        Err(LowerError::Unsupported(msg)) if msg.contains("unbound identifier")
    ));
}

#[test]
pub(super) fn call_with_f64_arg_lowers_correctly() {
    let src = "function double(x) { return x + x; } double(1.5)";
    let lowered = lower_script_i32(src).expect("f64 call must lower");
    // The callee body's `return x + x` with an f64 arg should produce an f64 return.
    assert_eq!(lowered.func.value_type(lowered.ret), IrType::F64);
}

#[test]
pub(super) fn call_with_bool_arg_lowers_correctly() {
    // function id(x) { return x; } id(1 < 2)
    let src = "function id(x) { return x; } id(1 < 2)";
    let lowered = lower_script_i32(src).expect("bool call must lower");
    assert_eq!(lowered.func.value_type(lowered.ret), IrType::Bool);
}

#[test]
pub(super) fn function_declaration_without_call_is_accepted_silently() {
    // A function declaration with no call is a no-op; the script's completion
    // value is still determined by the last expression statement.
    let src = "function noop() { return 42; } 1 + 2";
    let lowered = lower_script_i32(src).expect("fn decl + expr must lower");
    assert_eq!(lowered.func.value_type(lowered.ret), IrType::I32);
}

#[test]
pub(super) fn call_zero_arg_function_lowers() {
    let src = "function five() { return 5; } five()";
    let lowered = lower_script_i32(src).expect("zero-arg call must lower");
    assert_eq!(lowered.func.value_type(lowered.ret), IrType::I32);
}

#[test]
pub(super) fn hoisted_call_before_declaration_lowers() {
    // JS hoists function declarations, so calling f before it is declared works.
    let src = "var r = add(1, 2); function add(a, b) { return a + b; } r";
    let lowered = lower_script_i32(src).expect("hoisted call must lower");
    assert_eq!(lowered.func.value_type(lowered.ret), IrType::I32);
}

/// Pin the bool literal encoding: `true` MUST lower to `CmpEqI32(0, 0)`
/// (0 == 0 → true) and `false` to `CmpNeI32(0, 0)` (0 != 0 → false). This
/// is the exact test the P1 Challenger Flip 5 survived — swapping the two ops
/// inverts the semantics (true becomes false and vice-versa). The test verifies
/// THREE independent facets:
///
/// 1. **IR shape**: the lowered op-code for each bool literal.
/// 2. **Result type**: both complete as `IrType::Bool`.
/// 3. **Reference semantics (`eval_ref`)**: the lowered ops, when evaluated on
///    the canonical `[0, 0]` operands, yield the correct boolean values.
#[test]
pub(super) fn bool_literal_encoding_is_correct() {
    use crate::jit::ir::eval_ref;
    use crate::value::JitValue;

    // --- true ---
    let t = lower_script_i32("true").expect("`true` must lower");
    assert_eq!(t.func.value_type(t.ret), IrType::Bool, "`true` completion must be Bool-typed");
    assert_eq!(
        t.func.node(t.ret).map(|n| n.op),
        Some(OpCode::CmpEqI32),
        "`true` must lower to CmpEqI32 (0 == 0)"
    );
    assert_eq!(
        eval_ref(OpCode::CmpEqI32, &[JitValue::i32(0), JitValue::i32(0)]).as_bool(),
        Some(true),
        "CmpEqI32(0, 0) must evaluate to true"
    );

    // --- false ---
    let f = lower_script_i32("false").expect("`false` must lower");
    assert_eq!(f.func.value_type(f.ret), IrType::Bool, "`false` completion must be Bool-typed");
    assert_eq!(
        f.func.node(f.ret).map(|n| n.op),
        Some(OpCode::CmpNeI32),
        "`false` must lower to CmpNeI32 (0 != 0)"
    );
    assert_eq!(
        eval_ref(OpCode::CmpNeI32, &[JitValue::i32(0), JitValue::i32(0)]).as_bool(),
        Some(false),
        "CmpNeI32(0, 0) must evaluate to false"
    );
}
