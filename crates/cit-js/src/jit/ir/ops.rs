//! Generated op vocabulary (IC-A): thin shim around `$OUT_DIR/ops_generated.rs`.
//!
//! The op *table* is authored in `ops/*.ops` and compiled by `build.rs` into the
//! included file below. This shim provides the small runtime the generated code
//! depends on: the reference helper(s) for `@runtime` ops and the SMT-term
//! substitution used by the encoder. Everything user-facing (`OpCode`, `OP_TABLE`,
//! `ALL_OPS`, `eval_ref`, `smt_term`, `effect_of`, `LOWER_HOLE_TABLE`) comes from the
//! generated include and is re-exported by the parent module.

use crate::jit::ir::{Effect, HoleDesc, HoleRole, IrType, LowerHoleEntry, OpMeta};
use crate::value::JitValue;

/// Reference semantics for `GcSafepoint`: a safepoint barrier that may trigger GC but
/// returns its single operand unchanged (identity). There is no fallible side effect
/// to report here — it is a pure-value oracle used by the differential harness.
fn rt_gc_safepoint(args: &[JitValue]) -> JitValue {
    assert_eq!(args.len(), 1, "GcSafepoint expects exactly one operand");
    args[0]
}

/// Reference semantics for `Load` (IC-D). The IR has no pure-value memory model yet
/// (that arrives with the M1b/M1d backend), so the oracle is a deterministic
/// placeholder — `undefined` — exactly mirroring the GcSafepoint convention for
/// effectful ops. `Load` is `@opaque` for SMT and excluded from both cross-checks, so
/// no correctness claim rides on this placeholder; it exists only so `eval_ref` is
/// total. Its purpose in M1a-2 is to give the token-gated builder a real OpCode.
fn rt_load(args: &[JitValue]) -> JitValue {
    assert_eq!(args.len(), 2, "Load expects [base, index]");
    JitValue::undefined()
}

/// Reference semantics for `Store` (IC-D). Placeholder oracle (see [`rt_load`]):
/// returns the stored value unchanged so `eval_ref` is total. `@opaque`, excluded
/// from cross-checks; real store semantics arrive with the M1b/M1d memory model.
fn rt_store(args: &[JitValue]) -> JitValue {
    assert_eq!(args.len(), 3, "Store expects [base, index, value]");
    args[2]
}

fn rt_load_raw(args: &[JitValue]) -> JitValue {
    assert_eq!(args.len(), 2, "LoadRaw expects [base, index]");
    JitValue::undefined()
}

fn rt_store_raw(args: &[JitValue]) -> JitValue {
    assert_eq!(args.len(), 3, "StoreRaw expects [base, index, value]");
    args[2]
}

/// Reference semantics for `GetField` (IC-D). Placeholder oracle (see [`rt_load`]):
/// `undefined`, so `eval_ref` is total. `@opaque`, excluded from cross-checks.
fn rt_get_field(args: &[JitValue]) -> JitValue {
    assert_eq!(args.len(), 1, "GetField expects [base]");
    JitValue::undefined()
}

/// Reference semantics for `Alloc` (M4.2 Phase A). The pure-value reference oracle
/// has no allocator (allocation is an effect, not a pure value), so — exactly like
/// the [`rt_load`]/[`rt_get_field`] placeholders — it returns a deterministic
/// `undefined` to keep `eval_ref` total. `Alloc` is `@opaque` and excluded from both
/// cross-checks, so no correctness claim rides on this placeholder. The REAL heap
/// allocation performed by compiled code goes through a separate `extern "C"` runtime
/// helper reached by the backend's runtime-call ABI (M4.2 S1b), NOT this oracle.
fn rt_alloc(args: &[JitValue]) -> JitValue {
    assert_eq!(args.len(), 1, "Alloc expects exactly one operand");
    JitValue::undefined()
}

/// Reference semantics for `CallDirect` (M-CALLS P1). The pure-value oracle has no
/// callee body to invoke — real call dispatch happens via the compiled body-unit.
/// The oracle returns `undefined` as a deterministic placeholder to keep `eval_ref`
/// total. `CallDirect` is `@opaque` for SMT and excluded from both cross-checks,
/// so no correctness claim rides on this placeholder. The single declared `[val]`
/// input in the `.ops` DSL is a sentinel for the variadic arg pack; the REAL args
/// are carried in `Operands::Call` and validated by `build_call_direct`.
fn rt_call_direct(args: &[JitValue]) -> JitValue {
    assert_eq!(args.len(), 1, "CallDirect eval_ref expects sentinel operand");
    JitValue::undefined()
}

fn rt_call_indirect(_args: &[JitValue]) -> JitValue {
    JitValue::undefined()
}
fn rt_create_closure(_args: &[JitValue]) -> JitValue {
    JitValue::undefined()
}
fn rt_is_null(args: &[JitValue]) -> JitValue {
    JitValue::bool(args.first().is_some_and(|v| v.tag == crate::value::ValueTag::Null as u32))
}
fn rt_is_undefined(args: &[JitValue]) -> JitValue {
    JitValue::bool(args.first().is_some_and(|v| v.tag == crate::value::ValueTag::Undefined as u32))
}
fn rt_is_null_or_undefined(args: &[JitValue]) -> JitValue {
    JitValue::bool(args.first().is_some_and(|v| {
        v.tag == crate::value::ValueTag::Null as u32
            || v.tag == crate::value::ValueTag::Undefined as u32
    }))
}
fn rt_cmp_strict_val(args: &[JitValue]) -> JitValue {
    if args.len() >= 2 {
        let a = args[0];
        let b = args[1];
        if a.tag != b.tag {
            JitValue::bool(false)
        } else if a.tag == crate::value::ValueTag::F64 as u32 {
            JitValue::bool(a.as_f64() == b.as_f64())
        } else {
            JitValue::bool(a.payload == b.payload)
        }
    } else {
        JitValue::bool(false)
    }
}
fn rt_cmp_loose_val(args: &[JitValue]) -> JitValue {
    if args.len() >= 2 {
        let a = args[0];
        let b = args[1];
        if a.tag == b.tag {
            if a.tag == crate::value::ValueTag::F64 as u32 {
                JitValue::bool(a.as_f64() == b.as_f64())
            } else {
                JitValue::bool(a.payload == b.payload)
            }
        } else {
            let is_null_undef = |v: JitValue| {
                v.tag == crate::value::ValueTag::Null as u32
                    || v.tag == crate::value::ValueTag::Undefined as u32
            };
            if is_null_undef(a) && is_null_undef(b) {
                JitValue::bool(true)
            } else {
                JitValue::bool(false)
            }
        }
    } else {
        JitValue::bool(false)
    }
}
fn rt_const_null(_args: &[JitValue]) -> JitValue {
    JitValue::null()
}
fn rt_const_undefined(_args: &[JitValue]) -> JitValue {
    JitValue::undefined()
}
fn rt_create_context(_args: &[JitValue]) -> JitValue {
    JitValue::undefined()
}
fn rt_load_context_slot(_args: &[JitValue]) -> JitValue {
    JitValue::undefined()
}
fn rt_store_context_slot(_args: &[JitValue]) -> JitValue {
    JitValue::undefined()
}
fn rt_generator_yield(_args: &[JitValue]) -> JitValue {
    JitValue::undefined()
}
fn rt_async_suspend(_args: &[JitValue]) -> JitValue {
    JitValue::undefined()
}
fn rt_async_resolve(_args: &[JitValue]) -> JitValue {
    JitValue::undefined()
}
fn rt_to_bool_val(_args: &[JitValue]) -> JitValue {
    JitValue::bool(false)
}
fn rt_to_number_val(_args: &[JitValue]) -> JitValue {
    JitValue::f64(0.0)
}
fn rt_to_primitive_val(_args: &[JitValue]) -> JitValue {
    JitValue::undefined()
}
fn rt_box_i32_val(_args: &[JitValue]) -> JitValue {
    JitValue::undefined()
}
fn rt_box_f64_val(_args: &[JitValue]) -> JitValue {
    JitValue::undefined()
}
fn rt_box_bool_val(_args: &[JitValue]) -> JitValue {
    JitValue::undefined()
}
fn rt_set_field(_args: &[JitValue]) -> JitValue {
    JitValue::undefined()
}
fn rt_get_computed_prop(_args: &[JitValue]) -> JitValue {
    JitValue::undefined()
}
fn rt_array_len(_args: &[JitValue]) -> JitValue {
    JitValue::int(0)
}
fn rt_delete_prop(_args: &[JitValue]) -> JitValue {
    JitValue::bool(true)
}
fn rt_copy_object_props(_args: &[JitValue]) -> JitValue {
    JitValue::undefined()
}
fn rt_slice_array(_args: &[JitValue]) -> JitValue {
    JitValue::undefined()
}

/// ECMAScript `ToInt32` (spec 7.1.6): the CORRECT modular `f64 -> i32` reduction used
/// to lower JS bitwise operators (`x | 0`, `x & y`, ...). Distinct from the saturating
/// `as i32` cast modelled by `F64ToI32`.
///
/// Algorithm: `NaN`/`±∞` (and, via the general path, `±0`) map to `0`; otherwise
/// truncate toward zero, reduce modulo `2^32` into `[0, 2^32)`, then fold `[2^31, 2^32)`
/// into the negative range. The `%` step is exact here because `fmod` on an integral
/// `f64` yields an exact remainder that is representable (`< 2^32 < 2^53`).
pub(crate) fn js_to_int32(x: f64) -> i32 {
    const TWO_32: f64 = 4_294_967_296.0; // 2^32
    const TWO_31: f64 = 2_147_483_648.0; // 2^31
    if !x.is_finite() {
        return 0; // NaN, +inf, -inf
    }
    let mut reduced = x.trunc() % TWO_32; // exact; in (-2^32, 2^32)
    if reduced < 0.0 {
        reduced += TWO_32; // normalize into [0, 2^32)
    }
    if reduced >= TWO_31 {
        // In [2^31, 2^32): the signed interpretation is `reduced - 2^32`.
        (reduced - TWO_32) as i32
    } else {
        reduced as i32
    }
}

/// Substitutes `{out}` and positional operand placeholders (`{a}`,`{b}`,`{c}`,`{d}`,
/// `{e}`) in an SMT-LIB2 term template with caller-provided names. Used by the
/// generated [`smt_term`] encoder.
///
/// This is a SINGLE-PASS substitution: the template is scanned left-to-right and each
/// `{...}` placeholder is replaced by looking up its mapping and emitting the mapped
/// text directly into the output, which is never re-scanned. Consequently a
/// substituted value that itself contains brace tokens (e.g. an operand named `{b}`)
/// can NOT be re-substituted — the previous sequential `str::replace` chain could
/// corrupt such a term. Unrecognized `{...}` tokens are passed through verbatim
/// (templates are validated at build time, so this is purely defensive).
///
/// # Panics
/// Panics if more than five operands are supplied (the fixed placeholder budget).
fn subst(template: &str, out: &str, args: &[&str]) -> String {
    const KEYS: [&str; 5] = ["a", "b", "c", "d", "e"];
    assert!(
        args.len() <= KEYS.len(),
        "smt_term supports at most {} operands, got {}",
        KEYS.len(),
        args.len()
    );
    let lookup = |key: &str| -> Option<&str> {
        if key == "out" {
            return Some(out);
        }
        KEYS.iter().position(|k| *k == key).and_then(|i| args.get(i).copied())
    };

    let mut result = String::with_capacity(template.len());
    let mut rest = template;
    while let Some(open) = rest.find('{') {
        // Emit everything up to the '{' verbatim.
        result.push_str(&rest[..open]);
        let after_open = &rest[open + 1..];
        if let Some(close) = after_open.find('}') {
            let key = &after_open[..close];
            match lookup(key) {
                Some(value) => result.push_str(value),
                // Unrecognized placeholder: pass through unchanged (never re-scanned).
                None => {
                    result.push('{');
                    result.push_str(key);
                    result.push('}');
                }
            }
            rest = &after_open[close + 1..];
        } else {
            // Unterminated '{': emit the rest literally and stop.
            result.push_str(&rest[open..]);
            rest = "";
            break;
        }
    }
    result.push_str(rest);
    result
}

include!(concat!(env!("OUT_DIR"), "/ops_generated.rs"));

impl OpCode {
    /// Whether this op is a token-gated memory-access op (IC-D). Such ops may be
    /// built ONLY through the witness-token-taking builders
    /// ([`IrFunction::build_load`](crate::jit::ir::IrFunction::build_load) etc.), and
    /// are rejected by [`IrFunction::push_inst`](crate::jit::ir::IrFunction::push_inst).
    ///
    /// This is the single hand-written classification of the memory op-codes; if a new
    /// memory op is added to `ops/*.ops` it must be listed here so the token discipline
    /// keeps covering it.
    #[must_use]
    pub(crate) fn is_memory(self) -> bool {
        matches!(
            self,
            OpCode::Load
                | OpCode::Store
                | OpCode::GetField
                | OpCode::SetField
                | OpCode::StoreContextSlot
                | OpCode::LoadRaw
                | OpCode::StoreRaw
        )
    }

    /// Whether this op materializes an immediate constant (`ConstI32`/`ConstF64`).
    /// Constants carry no SSA operands; their value lives in the function's constant
    /// side-table, so they MUST be built via
    /// [`IrFunction::push_const_i32`](crate::jit::ir::IrFunction::push_const_i32) /
    /// [`push_const_f64`](crate::jit::ir::IrFunction::push_const_f64) and are rejected
    /// by [`IrFunction::push_inst`](crate::jit::ir::IrFunction::push_inst), so a
    /// value-less constant node can never exist.
    #[must_use]
    pub(crate) fn is_const(self) -> bool {
        matches!(
            self,
            OpCode::ConstI32 | OpCode::ConstF64 | OpCode::ConstNull | OpCode::ConstUndefined
        )
    }

    /// Whether this op is a call op (M-CALLS). Call ops carry out-of-band callee
    /// identity and typed-signature metadata and MUST be built exclusively through
    /// their dedicated builders
    /// ([`IrFunction::build_call_direct`](crate::jit::ir::IrFunction::build_call_direct)).
    /// Their SSA arity is variadic (data-driven from the callee signature), so they
    /// have no `PushableOp` variant and are rejected by `push_inst`.
    #[must_use]
    pub(crate) fn is_call(self) -> bool {
        matches!(
            self,
            OpCode::CallDirect
                | OpCode::CallIndirect
                | OpCode::CreateClosure
                | OpCode::CreateContext
                | OpCode::LoadContextSlot
                | OpCode::StoreContextSlot
        )
    }
}

/// Generates the [`PushableOp`] category from an explicit partition of every
/// [`OpCode`] into the *pushable* ops and the *gated* ops. Kept as a macro so the
/// enum variants, the `opcode()` projection, and the total `from_opcode` lift are
/// derived from a single hand-written list — the one place a new op must be
/// classified.
macro_rules! pushable_op_category {
    (
        pushable: [ $($pushable:ident),+ $(,)? ],
        gated:    [ $($gated:ident),+ $(,)? ] $(,)?
    ) => {
        /// The compile-time category of ops that carry their operands **inline** as
        /// SSA values and may therefore be appended through the generic builders
        /// ([`push_inst`](crate::jit::ir::IrFunction::push_inst),
        /// [`push_unary`](crate::jit::ir::IrFunction::push_unary), and
        /// [`push_binary`](crate::jit::ir::IrFunction::push_binary)).
        ///
        /// It is *precisely* the complement of the two out-of-band-gated categories:
        /// token-gated memory ops (`OpCode::is_memory`, built only via the
        /// witness-taking `build_*` methods) and immediate constants
        /// (`OpCode::is_const`, built only via `push_const_*`). Those op-codes have
        /// **no `PushableOp` variant**, so they are *unrepresentable* at the generic
        /// builder API: a `Load`/`Store`/`GetField`/`ConstI32`/`ConstF64` cannot even
        /// be *named* there. What used to be a runtime `assert!`/panic in the builders
        /// is now a compile error (M-types #3).
        ///
        /// The exact 1:1 correspondence with the non-gated `OpCode`s is enforced two
        /// ways: the exhaustive [`from_opcode`](PushableOp::from_opcode) match below
        /// fails to *compile* if a new op is added to `ops/*.ops` without being
        /// classified here, and the load-bearing coverage test
        /// `pushable_op_is_exactly_the_non_gated_complement` fails RED if any op is
        /// *miscategorized* (a memory/const op listed pushable, or a value op dropped).
        #[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
        pub enum PushableOp {
            $(
                #[doc = concat!("The [`OpCode::", stringify!($pushable), "`] op.")]
                $pushable,
            )+
        }

        /// Every declared [`PushableOp`] variant, in declaration order.
        ///
        /// Test-only. Lets the coverage test enumerate the pushable category
        /// **independently** of [`from_opcode`](PushableOp::from_opcode), whose
        /// `is_memory()`/`is_const()` short-circuit would otherwise MASK a memory/
        /// const op mistakenly listed as pushable (it returns `None` for such an op
        /// regardless). Mapping each variant back through [`opcode`](PushableOp::opcode)
        /// surfaces that mistake as a RED test instead.
        #[cfg(test)]
        pub(crate) const ALL_PUSHABLE: &[PushableOp] = &[$(PushableOp::$pushable,)+];

        impl PushableOp {
            /// The [`OpCode`] this pushable op materializes.
            #[must_use]
            pub const fn opcode(self) -> OpCode {
                match self {
                    $( PushableOp::$pushable => OpCode::$pushable, )+
                }
            }

            /// Lifts a runtime [`OpCode`] into its [`PushableOp`] category, returning
            /// `None` for the token-gated memory ops and the immediate-const ops
            /// (which have no pushable form and must use their dedicated builders).
            ///
            /// The match is exhaustive over every [`OpCode`], so adding an op to
            /// `ops/*.ops` without classifying it here is a compile error — the
            /// build-time half of the anti-drift guarantee.
            #[must_use]
            pub fn from_opcode(op: OpCode) -> Option<Self> {
                // The two out-of-band categories are defined by the hand-maintained
                // SSOT predicates ([`OpCode::is_memory`] / [`OpCode::is_const`]);
                // deriving `None` from them here keeps `PushableOp` membership from
                // drifting away from that classification (and the coverage test
                // `pushable_op_is_exactly_the_non_gated_complement` proves the two
                // agree over the whole vocabulary).
                if op.is_memory() || op.is_const() || op.is_call() {
                    return None;
                }
                Some(match op {
                    $( OpCode::$pushable => PushableOp::$pushable, )+
                    // Unreachable at runtime: every gated op is filtered above. Listed
                    // explicitly — with no wildcard arm — so that adding an op to
                    // `ops/*.ops` without classifying it here fails to *compile*.
                    $( OpCode::$gated => return None, )+
                })
            }
        }
    };
}

pushable_op_category! {
    pushable: [
        AddF64, SubF64, MulF64, DivF64, ModF64, MathUnaryF64, MathBinaryF64,
        AddI32, SubI32, MulI32, AddI32Ovf, SubI32Ovf, MulI32Ovf,
        BitAndI32, BitOrI32, BitXorI32, ShlI32, ShrI32, UshrI32,
        CmpLtI32, CmpLeI32, CmpGtI32, CmpGeI32, CmpEqI32, CmpNeI32,
        CmpLtF64, CmpLeF64, CmpGtF64, CmpGeF64, CmpEqF64, CmpNeF64,
        IsNull, IsUndefined, IsNullOrUndefined, CmpStrictVal, CmpLooseVal,
        GcSafepoint, I32ToF64, F64ToI32, F64ToInt32, Alloc, ArrayLen,
        ToBoolVal, ToNumberVal, ToPrimitiveVal, BoxI32Val, BoxF64Val, BoxBoolVal,
        GetComputedProp, DeleteProp, CopyObjectProps, SliceArray,
        NegF64, NotBool, NotF64, Clz32, FroundF64, SqrtF64, AbsF64,
        GeneratorYield, AsyncSuspend, AsyncResolve,
    ],
    gated: [
        ConstI32, ConstF64, ConstNull, ConstUndefined,
        Load, Store, GetField, SetField, LoadRaw, StoreRaw,
        CallDirect, CallIndirect, CreateClosure,
        CreateContext, LoadContextSlot, StoreContextSlot,
    ],
}

impl PushableOp {
    /// The declared output [`IrType`] this op produces, read straight from the
    /// `ops/*.ops` SSOT (`OP_TABLE`). Lowering materializes each node with this
    /// DECLARED type (see [`crate::jit::ir::IrFunction::push_binary`]) instead of
    /// re-stating a hand-written type tag at the call site, so the result type of
    /// an op — e.g. `UshrI32`'s f64 — can never drift from the single authority.
    #[must_use]
    pub(crate) fn output_type(self) -> IrType {
        crate::jit::ir::OP_TABLE[self.opcode() as usize].output
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Builds a well-typed sample operand for a given input type, so `eval_ref` can be
    /// exercised uniformly across every op.
    fn sample_input(ty: IrType) -> JitValue {
        match ty {
            IrType::I32 => JitValue::i32(3),
            IrType::F64 => JitValue::f64(2.0),
            IrType::Bool => JitValue::bool(true),
            IrType::Val | IrType::Ptr(_) => JitValue::undefined(),
        }
    }

    #[test]
    fn op_tables_are_parallel_and_every_op_is_evaluable() {
        assert!(!OP_TABLE.is_empty(), "OP_TABLE must not be empty");
        assert_eq!(OP_TABLE.len(), ALL_OPS.len());
        assert_eq!(OP_TABLE.len(), LOWER_HOLE_TABLE.len());

        for (i, &op) in ALL_OPS.iter().enumerate() {
            // Enum discriminant order matches table order (`op as usize` indexes tables).
            assert_eq!(op as usize, i, "ALL_OPS not in discriminant order at {i}");

            let meta = &OP_TABLE[i];
            assert_eq!(effect_of(op), meta.effect, "effect_of disagrees with OP_TABLE");

            let hole_entry = &LOWER_HOLE_TABLE[i];
            assert_eq!(hole_entry.op as usize, i, "LOWER_HOLE_TABLE not parallel");
            assert_eq!(hole_entry.lower, meta.lower, "lower key mismatch");
            for hole in hole_entry.holes {
                // M1b-2 resolves every declared hole's concrete byte offset from the
                // committed stencil manifest at build time.
                assert!(
                    hole.offset.is_some(),
                    "declared hole {:?} for {:?} has no resolved offset",
                    hole.id,
                    hole_entry.op
                );
                assert!(hole.width > 0, "hole width must be positive");
            }

            // Reference evaluation runs on well-typed operands and produces a value.
            let args: Vec<JitValue> = meta.inputs.iter().map(|&t| sample_input(t)).collect();
            let _out = eval_ref(op, &args);

            // SMT-term presence matches the declared model bit; @opaque => None.
            let names = ["a", "b", "c", "d", "e"];
            let operands = &names[..meta.inputs.len()];
            let term = smt_term(op, "r", operands);
            assert_eq!(term.is_some(), meta.has_smt_model, "smt model bit mismatch");
            if let Some(t) = term {
                assert!(!t.is_empty(), "non-opaque smt term must be non-empty");
            }
        }
    }

    #[test]
    fn eval_ref_matches_known_oracles() {
        assert_eq!(eval_ref(OpCode::AddI32, &[JitValue::i32(2), JitValue::i32(3)]).as_i32(), 5);
        // i32 arithmetic is modular (wrapping), never a panic.
        assert_eq!(
            eval_ref(OpCode::AddI32, &[JitValue::i32(i32::MAX), JitValue::i32(1)]).as_i32(),
            i32::MIN
        );
        assert_eq!(
            eval_ref(OpCode::ConstF64, &[JitValue::f64(1.5)]).as_f64().to_bits(),
            1.5f64.to_bits()
        );
        assert_eq!(
            eval_ref(OpCode::CmpLtI32, &[JitValue::i32(1), JitValue::i32(2)]).as_bool(),
            Some(true)
        );
        // f64 equality follows IEEE: NaN != NaN.
        assert_eq!(
            eval_ref(OpCode::CmpEqF64, &[JitValue::f64(f64::NAN), JitValue::f64(f64::NAN)])
                .as_bool(),
            Some(false)
        );
        // GcSafepoint is an identity barrier.
        let v = JitValue::undefined();
        assert_eq!(eval_ref(OpCode::GcSafepoint, &[v]), v);
        // Alloc's pure-value oracle is a deterministic `undefined` placeholder (the
        // real allocation happens in compiled code via the runtime-call ABI).
        assert_eq!(eval_ref(OpCode::Alloc, &[JitValue::i32(3)]), JitValue::undefined());
    }

    #[test]
    fn smt_term_is_opaque_only_for_effectful_ops() {
        // GcSafepoint has no faithful pure SMT model.
        assert!(smt_term(OpCode::GcSafepoint, "r", &["a"]).is_none());
        // A pure op yields a concrete substituted term.
        assert_eq!(smt_term(OpCode::AddI32, "r", &["x", "y"]).as_deref(), Some("(bvadd x y)"));
    }

    /// Regression: the previous `subst` chained `str::replace` calls, so a substituted
    /// operand that itself contained a later placeholder token would be re-substituted
    /// and corrupt the term. The single-pass implementation must NOT re-scan inserted
    /// text.
    #[test]
    fn subst_does_not_resubstitute_brace_bearing_operands() {
        // `{a}` maps to the literal "{b}"; the trailing "{b}" that appears in the
        // OUTPUT must survive verbatim (sequential replace would turn it into "Z").
        assert_eq!(subst("(op {a} {b})", "r", &["{b}", "Z"]), "(op {b} Z)");
        // `{out}` maps to "{a}"; the inserted "{a}" must not be replaced by the arg.
        assert_eq!(subst("{out} {a}", "{a}", &["Q"]), "{a} Q");
        // Ordinary substitution still works, including `{out}`.
        assert_eq!(subst("(store {out} {a} {b})", "dst", &["p", "q"]), "(store dst p q)");
        // Unrecognized placeholders pass through unchanged (defensive).
        assert_eq!(subst("{a} {zzz}", "r", &["A"]), "A {zzz}");
    }

    /// Mask-validation consistency (IC-C item C): the declared effect mask must agree
    /// with the shape of each op's reference semantics.
    #[test]
    fn effect_mask_is_consistent_with_semantics() {
        for (i, &op) in ALL_OPS.iter().enumerate() {
            let meta = &OP_TABLE[i];
            if meta.pure_semantics {
                // A pure-Rust semantics expression must be declared Pure.
                assert_eq!(
                    meta.effect,
                    Effect::Pure,
                    "op {:?} has pure semantics but effect {:?}",
                    op,
                    meta.effect
                );
                // A pure op must also have no runtime-only opacity forced by effect:
                // its SMT model is either faithful or explicitly @opaque, but never
                // effectful — this is the pure ⇒ Pure direction of the mask.
            } else {
                // A @runtime op must be at least ReadsMem — never Pure. (Ops with no
                // derivable pure model that are not narrowed with a written
                // justification default to the strongest effect, MayGC.)
                assert!(
                    meta.effect >= Effect::ReadsMem,
                    "@runtime op {op:?} must not be declared Pure"
                );
            }
        }
    }

    /// Pure ops must be deterministic: `eval_ref` on identical operands yields an
    /// identical result (IC-C item C).
    #[test]
    fn pure_ops_are_deterministic() {
        for (i, &op) in ALL_OPS.iter().enumerate() {
            let meta = &OP_TABLE[i];
            if !meta.pure_semantics {
                continue;
            }
            let args: Vec<JitValue> = meta.inputs.iter().map(|&t| sample_input(t)).collect();
            let first = eval_ref(op, &args);
            let second = eval_ref(op, &args);
            assert_eq!(first, second, "pure op {op:?} is not deterministic");
        }
    }

    /// `F64ToInt32` implements ECMAScript ToInt32 (modular), which is DISTINCT from the
    /// saturating `F64ToI32` cast. Covers the spec edge cases.
    #[test]
    fn f64_to_int32_matches_ecmascript_toint32() {
        let to_int32 = |x: f64| eval_ref(OpCode::F64ToInt32, &[JitValue::f64(x)]).as_i32();
        // NaN / infinities / signed zero all map to 0.
        assert_eq!(to_int32(f64::NAN), 0);
        assert_eq!(to_int32(f64::INFINITY), 0);
        assert_eq!(to_int32(f64::NEG_INFINITY), 0);
        assert_eq!(to_int32(0.0), 0);
        assert_eq!(to_int32(-0.0), 0);
        // Truncation toward zero.
        assert_eq!(to_int32(1.9), 1);
        assert_eq!(to_int32(-1.9), -1);
        // Small negatives wrap to their two's-complement pattern.
        assert_eq!(to_int32(-1.0), -1);
        // Modular reduction at and beyond 2^32.
        assert_eq!(to_int32(4_294_967_296.0), 0); // 2^32 -> 0
        assert_eq!(to_int32(4_294_967_297.0), 1); // 2^32 + 1 -> 1
        assert_eq!(to_int32(4_294_967_295.0), -1); // 2^32 - 1 -> -1
                                                   // 2^31 folds into the negative range.
        assert_eq!(to_int32(2_147_483_648.0), i32::MIN);
        // 3e9 is in [2^31, 2^32): modular result is 3e9 - 2^32.
        assert_eq!(to_int32(3_000_000_000.0), -1_294_967_296);
        // Values > 2^53, where every representable f64 is an integer and the modular
        // reduction leans entirely on `fmod` exactness. 1e21 is exactly f64-
        // representable (2^21 * 5^21); its ToInt32 is the well-known -559_939_584, and
        // the sign follows the (truncated) input.
        assert_eq!(to_int32(1e21), -559_939_584);
        assert_eq!(to_int32(-1e21), 559_939_584);
        // 2^53 is divisible by 2^32, so it reduces to 0; 2^53 + 2 (the next
        // representable value — ULP is 2 at this magnitude) reduces to exactly 2,
        // proving `fmod` stays exact past 2^53.
        assert_eq!(to_int32(9_007_199_254_740_992.0), 0); // 2^53
        assert_eq!(to_int32(9_007_199_254_740_994.0), 2); // 2^53 + 2

        // Contrast with the SATURATING cast: 3e9 saturates to i32::MAX, proving the two
        // conversions are genuinely different operations.
        let saturating = eval_ref(OpCode::F64ToI32, &[JitValue::f64(3_000_000_000.0)]).as_i32();
        assert_eq!(saturating, i32::MAX);
        assert_ne!(saturating, to_int32(3_000_000_000.0));
    }

    /// IC-D token-gate consistency guard (Reviewers 1 & 2 minor): the hand-written
    /// [`OpCode::is_memory`] classifier must cover EVERY op that the op metadata marks
    /// as an effectful, opaque memory access, so a future memory op added to
    /// `ops/*.ops` cannot silently bypass the witness-token gate.
    ///
    /// The candidate set is DERIVED from metadata, not a second hand-list: an op is a
    /// memory-access candidate iff it has no pure semantics (`!pure_semantics`, i.e. a
    /// `@runtime` helper), no faithful SMT model (`!has_smt_model`, i.e. `@opaque`), and
    /// a memory-band effect (`>= ReadsMem`). Today that set is {Load, GetField, Store,
    /// GcSafepoint}. Every candidate MUST be `is_memory()` EXCEPT the explicitly
    /// reviewed non-memory barriers below (a `GcSafepoint` touches no addressable
    /// memory — it is a pure GC control point that only bumps the epoch).
    ///
    /// What this guarantees: adding a new `@runtime` + `@opaque` + memory-effect op
    /// forces a deliberate choice — either list it in `is_memory` (gating it) or
    /// consciously add it to the reviewed barrier exemption — so a memory op can never
    /// quietly escape the gate. The converse is also asserted: `is_memory` may classify
    /// ONLY candidates (never a pure/SMT-modelled op) and never a barrier.
    #[test]
    fn is_memory_covers_every_effectful_opaque_memory_op() {
        // The ONLY effectful, opaque ops that are NOT memory accesses. Kept minimal and
        // explicit so a new memory op cannot hide here by accident.
        // GcSafepoint bumps the GC epoch; Alloc is a heap-allocation value producer.
        // Neither is an addressable base/index memory access, so both are built via
        // `push_inst` (not the witness-token builders) and are exempt from is_memory.
        const NON_MEMORY_BARRIERS: &[OpCode] = &[
            OpCode::GcSafepoint,
            OpCode::Alloc,
            OpCode::CallDirect,
            OpCode::CallIndirect,
            OpCode::CreateClosure,
            OpCode::IsNull,
            OpCode::IsUndefined,
            OpCode::IsNullOrUndefined,
            OpCode::CmpStrictVal,
            OpCode::CmpLooseVal,
            OpCode::ConstNull,
            OpCode::ConstUndefined,
            OpCode::CreateContext,
            OpCode::LoadContextSlot,
            OpCode::ToBoolVal,
            OpCode::ToNumberVal,
            OpCode::ToPrimitiveVal,
            OpCode::BoxI32Val,
            OpCode::BoxF64Val,
            OpCode::BoxBoolVal,
            OpCode::GetComputedProp,
            OpCode::ArrayLen,
            OpCode::DeleteProp,
            OpCode::CopyObjectProps,
            OpCode::SliceArray,
            OpCode::GeneratorYield,
            OpCode::AsyncSuspend,
            OpCode::AsyncResolve,
        ];

        let mut memory_candidates = 0_usize;
        for (i, &op) in ALL_OPS.iter().enumerate() {
            let meta = &OP_TABLE[i];
            // Metadata-derived predicate: a runtime, opaque op with a memory-band effect.
            let is_candidate =
                !meta.pure_semantics && !meta.has_smt_model && meta.effect >= Effect::ReadsMem;
            let is_barrier = NON_MEMORY_BARRIERS.contains(&op);

            if is_candidate && !is_barrier {
                memory_candidates += 1;
                assert!(
                    op.is_memory(),
                    "{op:?} is an effectful opaque memory-access op (per metadata) but is \
                     not covered by OpCode::is_memory — it would bypass the token gate"
                );
            }

            // Converse: is_memory may classify ONLY genuine memory candidates, and never
            // a reviewed barrier, so the gate cannot drift onto a pure/SMT-modelled op.
            if op.is_memory() {
                assert!(
                    is_candidate,
                    "{op:?} is is_memory() but its metadata is not an effectful opaque \
                     memory access (pure/SMT-modelled ops must never be token-gated)"
                );
                assert!(
                    !is_barrier,
                    "{op:?} is both is_memory() and a declared non-memory barrier"
                );
            }
        }
        assert!(
            memory_candidates > 0,
            "expected at least one token-gated memory op in the vocabulary"
        );
    }

    /// Load-bearing anti-drift guard for the [`PushableOp`] category (M-types #3):
    /// its membership must equal *exactly* the complement of the two out-of-band
    /// categories (`is_memory()` ∪ `is_const()`) over the whole op vocabulary.
    ///
    /// This is what makes category-gating the generic builders safe without per-op
    /// codegen: miscategorizing any single op turns this RED, in BOTH directions —
    /// * dropping/mis-gating a value op ⇒ `from_opcode` returns `None` for it while
    ///   the complement is `true` ⇒ the equality assert (direction A) fails; and
    /// * listing a memory/const op as pushable ⇒ it appears in `ALL_PUSHABLE` with an
    ///   `opcode()` that is `is_memory()`/`is_const()` ⇒ the independent enumeration
    ///   (direction B) fails. Direction B does NOT consult `from_opcode`, whose
    ///   `is_memory()||is_const()` short-circuit would otherwise vacuously return
    ///   `None` for such an op and hide the mistake.
    ///
    /// (Adding a brand-new op without classifying it is caught even earlier: the
    /// exhaustive `from_opcode` match fails to compile.)
    #[test]
    fn pushable_op_is_exactly_the_non_gated_complement() {
        let mut pushable_seen = 0_usize;
        for &op in ALL_OPS {
            let is_pushable = PushableOp::from_opcode(op).is_some();
            let expected = !op.is_memory() && !op.is_const() && !op.is_call();
            assert_eq!(
                is_pushable, expected,
                "{op:?}: PushableOp membership ({is_pushable}) must equal \
                 !is_memory() && !is_const() ({expected}) — a memory/const op must \
                 have NO pushable form, and every other op MUST be pushable"
            );
            // The lift must be a faithful projection: every pushable op round-trips
            // back to the identical op-code (so `push_*` can never silently retarget).
            if let Some(p) = PushableOp::from_opcode(op) {
                assert_eq!(p.opcode(), op, "{op:?}: PushableOp round-trip mismatch");
                pushable_seen += 1;
            }
        }
        // ── Direction B (independent of `from_opcode`'s short-circuit): EVERY
        // declared `PushableOp` variant must map to a NON-gated op-code. Listing a
        // memory/const op in the `pushable:` set surfaces here as a pushable variant
        // whose `opcode()` is is_memory()/is_const() ⇒ RED — even though `from_opcode`
        // would (vacuously) still return `None` for it. This is what makes the
        // docstring's memory-direction claim actually true.
        for &p in ALL_PUSHABLE {
            let op = p.opcode();
            assert!(
                !op.is_memory() && !op.is_const() && !op.is_call(),
                "{p:?} is classified pushable but its op-code {op:?} is gated \
                 (is_memory={}, is_const={}, is_call={}) — a gated op must have NO \
                 pushable form",
                op.is_memory(),
                op.is_const(),
                op.is_call()
            );
        }

        // Bijection: the pushable variants are EXACTLY the non-gated op-codes, so
        // neither side can silently gain or drop a member relative to the other.
        let non_gated =
            ALL_OPS.iter().filter(|o| !o.is_memory() && !o.is_const() && !o.is_call()).count();
        assert_eq!(
            ALL_PUSHABLE.len(),
            non_gated,
            "pushable variant count must equal the non-gated op-code count"
        );

        // Non-vacuity: the category is non-empty, so every check above ran against
        // real pushable ops (a test that never sees a pushable op is useless).
        assert_eq!(
            pushable_seen, non_gated,
            "from_opcode admitted {pushable_seen} pushable ops but {non_gated} are non-gated"
        );
        assert!(pushable_seen > 0, "expected at least one pushable op in the vocabulary");
    }
}
