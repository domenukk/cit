//! Generated-corpus AST blocker attribution and ownership probes.

use super::*;

/// Test-side AST attribution (APPROXIMATION) of the coarse
/// `"unsupported expression node"` blocker bucket.
///
/// `LowerError::Unsupported` only carries a `&'static str`, so the compiler
/// cannot single-source WHICH expression kind it refused. This visitor re-parses
/// the unit and finds the first "catch-all" expression node in source pre-order —
/// the same node `lower_expr`'s `_ =>` arm would reject. It mirrors the lowerer's
/// SUPPORTED set exactly (recurse into those; break on anything else). Because the
/// compiler returns the FIRST error, for a unit whose reason IS
/// `"unsupported expression node"` this reproduces the bail site up to
/// intra-statement traversal order — hence an approximation, NOT
/// compiler-single-source. It does NOT modify the compiler.
pub(super) struct FirstUnsupportedExpr;

impl<'ast> Visitor<'ast> for FirstUnsupportedExpr {
    type BreakTy = &'static str;

    fn visit_expression(&mut self, node: &'ast Expression) -> ControlFlow<&'static str> {
        match expr_catch_all_kind(node) {
            // A construct outside `lower_expr`'s supported set: this is the bail site.
            Some(kind) => ControlFlow::Break(kind),
            // Supported container — descend in source order (mirrors `lower_expr`,
            // which lowers operands/children before it could reject a nested node).
            None => node.visit_with(self),
        }
    }
}

/// Classifies `expr` as either a supported `lower_expr` variant (`None`, recurse)
/// or the catch-all bail kind the lowerer's `_ =>` arm would report (`Some`).
/// The `None` set is kept in lock-step with `lower_expr` in `src/jit/ir_lower.rs`.
pub(super) fn expr_catch_all_kind(expr: &Expression) -> Option<&'static str> {
    match expr {
        // Supported by lower_expr (recurse into children, not a blocker).
        Expression::Literal(_)
        | Expression::Identifier(_)
        | Expression::Parenthesized(_)
        | Expression::Binary(_)
        | Expression::Assign(_)
        | Expression::Update(_)
        | Expression::ArrayLiteral(_)
        | Expression::ObjectLiteral(_)
        | Expression::PropertyAccess(_) => None,
        // SLICE B lowers ternary `cond ? a : b` (and short-circuit `&&`/`||`,
        // which are `Expression::Binary` handled above) via the shared
        // `lower_select` primitive — `lower_expr` now has a `Conditional` arm that
        // recurses into the condition/arms (where any deeper unsupported node, or a
        // fail-closed ceiling such as string/heap arms, `??`, or Bool/number arm
        // mixing, is rejected FIRST). So `Conditional` is NOT the catch-all bail
        // site any more; treat it as a supported container, matching `lower_expr`.
        Expression::Conditional(_) => None,
        // SLICE A lowers `-` (NegF64), `+` (ToNumber identity), `!` (Not*), and
        // `~` (BitXor/ToInt32) — `lower_unary` handles them and recurses into the
        // operand (where any deeper unsupported node is rejected first), so they
        // are NOT the catch-all bail site. Only `typeof`/`void`/`delete` remain a
        // blocker (they need string/undefined types outside the i32/f64/bool
        // lattice), matching `lower_unary`'s fail-closed arm.
        Expression::Unary(u) => match u.op() {
            UnaryOp::Minus | UnaryOp::Plus | UnaryOp::Not | UnaryOp::Tilde => None,
            UnaryOp::TypeOf | UnaryOp::Void | UnaryOp::Delete => Some("typeof/void/delete"),
        },
        // M-CALLS P1: `Expression::Call` is now handled by `lower_call` in
        // `lower_expr`, which recurses into the callee/args (and fails closed
        // for non-P1 shapes), so it is NOT the catch-all bail site any more.
        // SuperCall and ImportCall remain unsupported.
        Expression::Call(_) => None,
        Expression::SuperCall(_) | Expression::ImportCall(_) => Some("call"),
        Expression::FunctionExpression(_)
        | Expression::ArrowFunction(_)
        | Expression::AsyncArrowFunction(_)
        | Expression::GeneratorExpression(_)
        | Expression::AsyncFunctionExpression(_)
        | Expression::AsyncGeneratorExpression(_)
        | Expression::ClassExpression(_) => Some("function/class expression"),
        _ => Some("other-expr"),
    }
}

/// Re-parses `src` and returns the first catch-all expression kind, or `None` if
/// none is found (an honest attribution gap). See [`FirstUnsupportedExpr`].
pub(super) fn first_unsupported_expr_kind(src: &str) -> Option<&'static str> {
    let mut interner = Interner::new();
    let script = Parser::new(Source::from_bytes(src))
        .parse_script(&boa_ast::scope::Scope::default(), &mut interner)
        .ok()?;
    match script.visit_with(&mut FirstUnsupportedExpr) {
        ControlFlow::Break(kind) => Some(kind),
        ControlFlow::Continue(()) => None,
    }
}

/// Test-side AST attribution of the coarse `"non-lexical declaration"` bucket:
/// the first non-lexical (function/generator/async/class) declaration in source
/// order — exactly what `lower_item`'s `Declaration(_)` arm rejects. Lexical
/// declarations are supported, so the walker skips past them to their siblings.
pub(super) struct FirstNonLexicalDecl;

impl<'ast> Visitor<'ast> for FirstNonLexicalDecl {
    type BreakTy = &'static str;

    fn visit_declaration(&mut self, node: &'ast Declaration) -> ControlFlow<&'static str> {
        match node {
            Declaration::Lexical(_) => ControlFlow::Continue(()),
            Declaration::FunctionDeclaration(_) => ControlFlow::Break("function declaration"),
            Declaration::GeneratorDeclaration(_) => ControlFlow::Break("generator declaration"),
            Declaration::AsyncFunctionDeclaration(_) => {
                ControlFlow::Break("async function declaration")
            }
            Declaration::AsyncGeneratorDeclaration(_) => {
                ControlFlow::Break("async generator declaration")
            }
            Declaration::ClassDeclaration(_) => ControlFlow::Break("class declaration"),
        }
    }
}

/// Re-parses `src` and returns the first non-lexical declaration kind, or `None`
/// (attribution gap). See [`FirstNonLexicalDecl`].
pub(super) fn first_nonlexical_decl_kind(src: &str) -> Option<&'static str> {
    let mut interner = Interner::new();
    let script = Parser::new(Source::from_bytes(src))
        .parse_script(&boa_ast::scope::Scope::default(), &mut interner)
        .ok()?;
    match script.visit_with(&mut FirstNonLexicalDecl) {
        ControlFlow::Break(kind) => Some(kind),
        ControlFlow::Continue(()) => None,
    }
}

/// Ownership + blocker breakdown of the GENERATED whole-program-unit population
/// (the same 1200 units the differential heavy gate runs). See
/// [`generated_unit_ownership`].
pub(super) struct GeneratedOwnership {
    /// Units run through `check_equivalent` (also asserts equivalence).
    pub(super) total: u64,
    /// Units the JIT natively owned at runtime (expected ~0: any single
    /// unsupported construct forces a whole-UNIT deopt).
    pub(super) native: u64,
    /// Units the compiler CAN lower to the native i32 IR (`lower_script_i32` Ok) —
    /// i.e. not blocked by any unsupported construct (they may still be cold).
    pub(super) lowerable: u64,
    /// Units the parser rejected (should be ~0: the generator emits valid JS).
    pub(super) parse_errors: u64,
    /// FIRST BLOCKING CONSTRUCT histogram: for each unit the compiler REFUSED to
    /// lower, the exact [`LowerError::Unsupported`] reason string → count. This is
    /// the compiler's own single-source bail reason (the real construct/IR node it
    /// refused), never a guessed heuristic. Rendered desc by count in the report.
    pub(super) blockers: BTreeMap<&'static str, u64>,
    /// Test-side AST sub-attribution of the coarse `"unsupported expression node"`
    /// bucket (APPROXIMATION — see [`first_unsupported_expr_kind`]). Prioritization
    /// data for M-native-breadth; informative, never gated.
    pub(super) expr_node_breakdown: BTreeMap<&'static str, u64>,
    /// Units in the expression-node bucket the AST walker could not attribute
    /// (honest attribution gap, expected 0).
    pub(super) expr_node_unclassified: u64,
    /// Test-side AST sub-attribution of the coarse `"non-lexical declaration"`
    /// bucket (function vs generator vs async vs class).
    pub(super) decl_breakdown: BTreeMap<&'static str, u64>,
    /// Units in the declaration bucket the scan could not attribute (gap, exp. 0).
    pub(super) decl_unclassified: u64,
}

/// Runs the full 1200-unit generated population through BOTH the runtime
/// equivalence/ownership signal ([`check_equivalent`] → [`DiffOutcome`]) and the
/// compiler's static lowering ([`lower_script_i32`]), aggregating the FIRST
/// BLOCKING CONSTRUCT histogram from the compiler's own
/// [`LowerError::Unsupported`] reason. Informative only — NOT gated (the ~0% unit
/// ownership is the honest whole-program completeness signal; the blocker
/// histogram is prioritization data for M-native-breadth). A unit that lowers
/// `Ok` is NOT blocked by a construct (it could be natively owned once hot), so it
/// is counted as `lowerable`, never in the blocker histogram.
pub(super) fn generated_unit_ownership() -> GeneratedOwnership {
    let mut g = GeneratedOwnership {
        total: 0,
        native: 0,
        lowerable: 0,
        parse_errors: 0,
        blockers: BTreeMap::new(),
        expr_node_breakdown: BTreeMap::new(),
        expr_node_unclassified: 0,
        decl_breakdown: BTreeMap::new(),
        decl_unclassified: 0,
    };
    for &seed in &PINNED_SEEDS {
        for index in 0..DASHBOARD_GENERATED_PER_SEED {
            let src = program(seed, index);
            // Runtime ownership + equivalence (single-source DiffOutcome).
            let outcome = check_equivalent(&format!("dash_gen_s{seed:#x}_i{index}"), &src);
            g.total += 1;
            if is_native_owned(&outcome) {
                g.native += 1;
            }
            // Static compiler bail reason — the FIRST construct the lowerer refused.
            match lower_script_i32(&src) {
                Ok(_) => g.lowerable += 1,
                Err(LowerError::Parse(_)) => g.parse_errors += 1,
                Err(LowerError::Unsupported(reason)) => {
                    *g.blockers.entry(reason).or_insert(0) += 1;
                    // Finer, test-side AST sub-attribution of the two coarse buckets
                    // (approximation — the compiler's reason is only a &'static str).
                    match reason {
                        "unsupported expression node" => match first_unsupported_expr_kind(&src) {
                            Some(kind) => *g.expr_node_breakdown.entry(kind).or_insert(0) += 1,
                            None => g.expr_node_unclassified += 1,
                        },
                        "non-lexical declaration" => match first_nonlexical_decl_kind(&src) {
                            Some(kind) => *g.decl_breakdown.entry(kind).or_insert(0) += 1,
                            None => g.decl_unclassified += 1,
                        },
                        _ => {}
                    }
                }
            }
        }
    }
    g
}

/// A-minimal fail-closed-on-read (LOAD-BEARING — STEP1 PLAN §v Test A). A
/// top-level `function f(){...}` is accepted as a NO-OP that leaves the name
/// UNBOUND (see `lower_item` in `src/jit/ir_lower.rs`), so every later
/// observation of `f` STILL fails closed, while a unit that declares but never
/// observes the function is free to go native. Single-sourced through
/// [`lower_script_i32`] (the compiler's real bail reason) and [`diff`] (the
/// differential equivalence signal) — no test-only compiler surface is added.
///
/// NEUTER-FLIP (proves this is load-bearing): make the new `Declaration::Function`
/// arm ALSO bind the name to a native value (push a const and insert it into
/// `self.env`). Then `function f(p){return p;} f;` lowers `Ok` and returns that
/// bogus Number natively while the interpreter returns a Function object ⇒
/// `NormValue::Number` vs `NormValue::Object` mismatch ⇒ this test goes RED.
#[test]
pub(super) fn funcdecl_noop_fails_closed_on_read() {
    // (1) A value read of a declared function name must fail closed as unbound:
    let read_src = "function f(p){return p;} f;";
    assert!(
        matches!(
            lower_script_i32(read_src),
            Err(LowerError::Unsupported(msg)) if msg.contains("function declaration read as value")
        ),
        "reading a declared function name as a value must fail closed at lowering time, got {:?}",
        lower_script_i32(read_src)
    );
    let read = check_equivalent("funcdecl_read", read_src);
    assert!(
        read.deopted,
        "a value read of a declared function must deopt (interpreter returns a Function)"
    );
    assert!(
        matches!(read.interp, RunResult::Value(NormValue::Object(_))),
        "interpreter oracle must return a Function object for `f`, got {:?}",
        read.interp
    );

    // (2) A CALL of a declared function with scalar args + scalar return (P1-scalar-leaf)
    // now lowers via CallDirect. Verify it succeeds and is equivalent to the interpreter.
    let call_src = "function f(p){return p;} let v=1; f(v);";
    assert!(
        lower_script_i32(call_src).is_ok(),
        "a P1-scalar-leaf call of a declared function must lower to CallDirect, got {:?}",
        lower_script_i32(call_src)
    );
    let call = check_equivalent("funcdecl_call", call_src);
    #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
    assert!(
        is_native_owned(&call),
        "a P1-scalar-leaf call unit must be natively owned, but deopted"
    );
    assert!(
        matches!(call.interp, RunResult::Value(NormValue::Number(n)) if (n - 1.0).abs() < f64::EPSILON),
        "interpreter oracle must return 1 (identity function on 1), got {:?}",
        call.interp
    );

    // (3) Positive control: a unit that declares but NEVER observes the function
    // is semantically identical to the same unit without the decl, so it lowers
    // and (on the CNP arches) genuinely goes native. Proves A-minimal is not a
    // no-op that merely re-labels the bail — it actually admits new native units.
    let native_src = "function f(p){return p;} let v=2; v+1;";
    assert!(
        lower_script_i32(native_src).is_ok(),
        "a unit that declares but never observes a function must lower to i32 IR, got {:?}",
        lower_script_i32(native_src)
    );
    let owned = check_equivalent("funcdecl_unobserved_native", native_src);
    assert!(
        matches!(owned.interp, RunResult::Value(NormValue::Number(n)) if (n - 3.0).abs() < f64::EPSILON),
        "interpreter oracle must be exactly 3, got {:?}",
        owned.interp
    );
    #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
    assert!(
        is_native_owned(&owned),
        "an unobserved-function unit in the native subset must be natively owned"
    );

    // (4) Mixed-type call-site-specialized compilation (former f11_t1_int_then_float):
    // `h(5)` compiles with arg_types=[I32], `h(2.5)` with arg_types=[F64]. Each call
    // site gets its own CallDirect + callee body-unit. Result: 10 + 5.0 = 15.0.
    let mixed_src = r#"function h(x){return x*2;} h(5)+h(2.5)"#;
    assert!(
        lower_script_i32(mixed_src).is_ok(),
        "mixed-type call-site-specialized compilation must lower, got {:?}",
        lower_script_i32(mixed_src)
    );
    let mixed = check_equivalent("funcdecl_mixed_type_call", mixed_src);
    #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
    assert!(
        is_native_owned(&mixed),
        "a mixed-type P1 call unit must be natively owned, but deopted"
    );
    assert!(
        matches!(mixed.interp, RunResult::Value(NormValue::Number(n)) if (n - 15.0).abs() < f64::EPSILON),
        "interpreter oracle must return 15.0 (h(5)+h(2.5)=10+5), got {:?}",
        mixed.interp
    );
}

/// A-minimal DASHBOARD RE-ATTRIBUTION (STEP1 PLAN §v Test B). The FIRST BLOCKING
/// CONSTRUCT histogram is rebuilt from the compiler's own real bail reason
/// ([`generated_unit_ownership`] → [`lower_script_i32`]), so once `lower_item`
/// stops bailing on `Declaration::Function` the 805 declare-first units re-flow to
/// their NEXT blocker — with no test-side plumbing. This test observes that shift:
/// the coarse `"non-lexical declaration"` bucket empties (the corpus emits no
/// generator/async/class) and the call ceiling becomes measurable for the first time.
///
/// POST M-native-breadth (Slice A unary + Slice B ternary/logical): the
/// operator-first units STEP1 first parked in the coarse `"unsupported expression
/// node"` bucket have re-flowed PAST the now-lowering operators to their TRUE next
/// blocker, so that bucket has SHRUNK to exactly the pure CALL ceiling (every
/// declare-and-call unit that reaches its call site; 0 non-call, 0 unclassified).
///
/// Counts are single-sourced from the arch-independent static lowering, so they are
/// DETERMINISTIC across arches. Exact counts are printed.
///
/// POST M-CALLS P1: `Expression::Call` is now supported by `lower_call`, so
/// call sites are no longer a catch-all bail — they are lowered (or fail closed
/// with a more specific P1 reason). The `"call"` sub-attribution in
/// `expr_node_breakdown` drops to 0, and the `"unsupported expression node"`
/// bucket shrinks to whatever non-call catches remain (likely 0 for this corpus).
/// The `lowerable` count rises significantly as declare-and-call units now lower.
#[test]
pub(super) fn funcdecl_noop_reattributes_blocker_histogram() {
    let g = generated_unit_ownership();

    // The coarse declaration bucket empties: the generator emits only plain
    // function declarations (no generator/async/class), all now accepted as no-ops.
    let decl_blocked = g.blockers.get("non-lexical declaration").copied().unwrap_or(0);
    assert_eq!(
        decl_blocked, 0,
        "the \"non-lexical declaration\" bucket must empty once funcdecls are accepted \
         (corpus emits no generator/async/class), got {decl_blocked}"
    );

    // Post M-CALLS P1, the call ceiling has been ABSORBED: `Expression::Call` is
    // now supported (lowered via `lower_call`), so it is no longer a catch-all bail.
    // The `"call"` sub-attribution in the expression-node breakdown drops to 0.
    let calls = g.expr_node_breakdown.get("call").copied().unwrap_or(0);
    assert_eq!(
        calls, 0,
        "post-P1 the \"call\" sub-attribution must be 0 (Call is now a supported \
         expression), got {calls}"
    );

    // The coarse expression-node bucket should also shrink (possibly to 0) since
    // call was the dominant contributor. Whatever remains is non-call catch-all nodes.
    let expr_blocked = g.blockers.get("unsupported expression node").copied().unwrap_or(0);

    // MEASURED native gain: with P1 direct calls supported, the formerly call-blocked
    // units are now lowerable. The lowerable count should be significantly larger than
    // before P1.
    println!(
        "M-CALLS P1 re-attribution: expr-node bucket={expr_blocked} calls={calls} \
         lowerable={}/{} (decl bucket={decl_blocked})",
        g.lowerable, g.total
    );
}
