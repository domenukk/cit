//! Regression locks for the Tier-2 CSE cross-scope `ReadMem` value-numbering fix.
//!
//! Background: `14_async_promises` was miscompiled at Tier-2 by a pre-existing CSE
//! (value-numbering) correctness bug in [`crate::jit::opt::cse`]: memory reads
//! (`GetField`/`Load`) were value-numbered across dominator scopes, letting a
//! second field read be replaced by a first read's stale value. The bug was
//! exposed once `GetField`/`SetField` were admitted into the Cranelift Tier-2
//! subset (so `optimize_function`/CSE began running on that unit). The fix, in
//! `cse.rs::visit_block`, restricts `ExprKey::ReadMem` value-numbering to the
//! *current block's* scope (`scope_stack.last()`), never ancestor dominator
//! scopes.
//!
//! `cargo test --lib` previously did not catch a re-break because the pinned
//! Tier-2 differential match list excluded `14_async_promises` and any
//! field-mutation-across-inlined-call kernel. These tests close that coverage gap.
//! They are deliberately placed in a dedicated module (not `cse.rs`/`licm.rs`/
//! `differential.rs`) to avoid contention with the concurrently-owned optimizer
//! files; they only consume public APIs of those modules.
//!
//! Each test asserts EXACT numeric equality (interpreter == JIT, bit-for-bit) or
//! an exact IR-node count — never a weak "does not panic". Reverting the load-
//! bearing `is_mem -> scope_stack.last()` gate in `cse.rs` turns them RED.

#[cfg(test)]
mod tests {
    /// #3 — CSE unit test (architecture-independent, pure IR).
    ///
    /// Builds an IR function whose dominator tree mirrors the shape that triggered
    /// the `14_async_promises` miscompile:
    ///
    /// ```text
    ///            entry (B0):  g1 = GetField(base, shape 1, slot 0)
    ///                         Brif -> then (B1) / else (B2)
    ///   then (B1, lower id):  g2 = GetField(base, shape 1, slot 0)   <-- dominated read
    ///   else (B2, higher id): SetField(base, shape 1, slot 0, val)   <-- intervening
    ///                                                                     sibling write
    ///            exit (B3):   return g2
    /// ```
    ///
    /// `entry` dominates `then`, and dominator children are visited in ascending
    /// `BlockId` order, so `then`'s subtree is visited BEFORE `else`'s `SetField`
    /// bumps the field epoch. Under the buggy "search all scopes" rule, `g2`
    /// derives the same `ExprKey` as the dominating `g1` and is wrongly
    /// value-numbered to it (so only ONE `GetField` survives). Under the correct
    /// current-block-scope gate, `g2` cannot be unified with a read in an ancestor
    /// block, so BOTH `GetField`s survive.
    ///
    /// Invalidation: if a future `cse.rs` edit reintroduces cross-scope `ReadMem`
    /// CSE, `g2` is eliminated and the surviving count drops to 1, turning this
    /// test RED.
    #[test]
    fn dominated_getfield_is_not_value_numbered_across_sibling_setfield() {
        use crate::jit::ir::{FieldMeta, IrFunction, IrType, ShapeId, SlotIndex, Terminator};
        use crate::jit::opt::cse::run_cse;

        let mut func = IrFunction::new();
        let entry = func.entry();
        let then_block = func.add_block();
        let else_block = func.add_block();
        let exit = func.add_block();

        // A shared receiver so both field reads have the same base SSA value.
        let base = func.push_const_i32(entry, 100);

        let meta = FieldMeta::mono(ShapeId(1), SlotIndex(0));

        // Dominating read in the entry block (canonical candidate under the bug).
        let g1 = func.build_guarded_field_load::<()>(entry, base, IrType::I32, meta.clone());

        let cond = func.push_const_i32(entry, 1);
        func.set_terminator(
            entry,
            Terminator::Brif { cond, then_block, then_args: vec![], else_block, else_args: vec![] },
        );

        // Dominated read of the SAME field on the merge exit path. It must
        // survive: an intervening SetField exists on the other path.
        let g2 = func.build_guarded_field_load::<()>(exit, base, IrType::I32, meta.clone());
        func.set_terminator(then_block, Terminator::Jump { target: exit, args: vec![] });

        // Intervening write to the SAME shape/slot on the higher-id sibling path.
        let stored = func.push_const_i32(else_block, 7);
        func.build_guarded_field_store::<()>(else_block, base, stored, meta);
        func.set_terminator(else_block, Terminator::Jump { target: exit, args: vec![] });

        func.set_terminator(exit, Terminator::Return { value: Some(g2) });

        // Sanity: two distinct GetField nodes before CSE.
        assert_ne!(g1, g2, "the two field reads must be distinct SSA values");
        let before = count_get_fields(&func);
        assert_eq!(before, 2, "test setup must contain exactly two GetField nodes before CSE");

        run_cse(&mut func);

        let after = count_get_fields(&func);
        assert_eq!(
            after, 2,
            "the dominated GetField (g2) must NOT be value-numbered to the ancestor \
             GetField (g1) across an intervening sibling SetField: cross-scope ReadMem \
             CSE would leave only 1 GetField"
        );
    }

    /// Counts surviving `GetField` instruction nodes across every block of `func`.
    fn count_get_fields(func: &crate::jit::ir::IrFunction) -> usize {
        use crate::jit::ir::OpCode;
        func.blocks()
            .iter()
            .map(|b| {
                b.insts
                    .iter()
                    .filter(|&&id| func.node(id).is_some_and(|n| n.op == OpCode::GetField))
                    .count()
            })
            .sum()
    }

    /// #1 — Differential field-mutation-across-inlined-call kernel mirroring the
    /// shape of `14_async_promises`: an array of `{ val, status }` objects and a
    /// helper `step(o)` that mutates `o.val`/`o.status` based on `o.status`. The
    /// helper is inlined and called TWICE per element inside a loop (first call
    /// takes the `status === 0` branch: `val *= 2`, `status := 1`; second call
    /// takes the `status === 1` branch: `val += 5`, `status := 2`), so each element
    /// advances `val -> val * 2 + 5` per outer iteration.
    ///
    /// The pre-existing cross-scope `ReadMem` CSE bug value-numbers the second
    /// inlined call's `status` read to the first call's stale `0`, making BOTH
    /// calls take the `status === 0` branch (`val *= 2` twice, i.e. `val -> val*4`).
    /// The accumulated total therefore diverges from the interpreter.
    ///
    /// The unit must genuinely reach Tier-2 (else CSE never runs and the assertion
    /// would be vacuous), never deopt, and match the interpreter BIT-FOR-BIT.
    #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
    #[test]
    fn field_mutation_across_inlined_call_matches_interpreter_bitwise() {
        use crate::differential::{run_both_with, TieringRuntime};
        use crate::jit::hotness::JitTier;
        use crate::value::{NormValue, RunResult};

        // Same double-step-per-element shape as 14, with independent constants and
        // a smaller iteration count kept clear of f64 overflow on BOTH the correct
        // (~2^200) and the buggy (~4^200) trajectories.
        const SRC: &str = "\
function step(o) {\n\
    if (o.status === 0) {\n\
        o.val = o.val * 2;\n\
        o.status = 1;\n\
        return 0;\n\
    } else if (o.status === 1) {\n\
        o.val = o.val + 5;\n\
        o.status = 2;\n\
        return 1;\n\
    }\n\
    return 2;\n\
}\n\
var items = [\n\
    { id: 1, val: 3, status: 0 }, { id: 2, val: 7, status: 0 },\n\
    { id: 3, val: 11, status: 0 }, { id: 4, val: 13, status: 0 }\n\
];\n\
var total = 0;\n\
for (var iter = 0; iter < 200; iter = iter + 1) {\n\
    for (var i = 0; i < 4; i = i + 1) {\n\
        items[i].status = 0;\n\
        step(items[i]);\n\
        step(items[i]);\n\
        total = total + items[i].val;\n\
    }\n\
}\n\
total;\n";

        // Precondition: the LIVE Cranelift Tier-2 subset must admit this unit,
        // otherwise the Tier-2 assertion below would be vacuous.
        let lowered = crate::jit::ir_lower::lower_script_i32(SRC)
            .unwrap_or_else(|e| panic!("kernel must lower to i32 IR: {e:?}"));
        assert!(
            crate::jit::backend::cranelift::CraneliftBackend::new()
                .supports_function(&lowered.func),
            "the LIVE Cranelift Tier-2 gate must admit the field-mutation kernel \
             (otherwise CSE never runs and this regression lock is vacuous)"
        );

        // hot threshold = 2 => the unit is promoted to Tier-2 after warmup.
        let rt = TieringRuntime::new(1, 2);
        let mut o = run_both_with(&rt, SRC);
        for _ in 0..3 {
            o = run_both_with(&rt, SRC);
        }

        assert_eq!(
            o.tier,
            JitTier::Tier2Optimized,
            "kernel must genuinely execute on Tier-2 (got {:?}); interp={:?} jit={:?}",
            o.tier,
            o.interp,
            o.jit
        );
        assert!(
            !o.deopted,
            "Tier-2 execution must not deopt (interp={:?} jit={:?})",
            o.interp, o.jit
        );

        // Exact, bit-for-bit numeric equality — not merely `equivalent`.
        let interp = match &o.interp {
            RunResult::Value(NormValue::Number(n)) => *n,
            other => panic!("interpreter oracle must be a JS Number, got {other:?}"),
        };
        let jit = match &o.jit {
            RunResult::Value(NormValue::Number(n)) => *n,
            other => panic!("JIT path must be a JS Number, got {other:?}"),
        };
        assert!(interp.is_finite(), "sanity: interpreter result must be finite, got {interp}");
        assert_eq!(
            jit.to_bits(),
            interp.to_bits(),
            "Tier-2 JIT must be bit-exact vs interpreter for the double-inlined \
             field-mutation kernel (interp={interp} jit={jit}); a cross-scope ReadMem \
             CSE regression forwards a stale `status` read and diverges"
        );
    }

    /// #2 — Pin `14_async_promises` into a Tier-2 differential match check. The
    /// original miscompile lived here but escaped `cargo test --lib` because the
    /// pinned Tier-2 match list excluded it. This test drives the real benchmark
    /// source through the production tiering runtime and asserts it (a) reaches
    /// Tier-2, (b) never deopts, and (c) matches the interpreter bit-for-bit. Any
    /// CSE regression or Tier-2-subset un-flip on this unit turns it RED.
    #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
    #[test]
    fn async_promises_14_is_tier2_and_matches_interpreter_bitwise() {
        use crate::differential::{run_both_with, TieringRuntime};
        use crate::jit::hotness::JitTier;
        use crate::value::{NormValue, RunResult};

        let path = "benches/js_suite/14_async_promises.js";
        let src = std::fs::read_to_string(path)
            .unwrap_or_else(|e| panic!("failed to read bench {path}: {e}"));

        // Precondition: the LIVE Tier-2 subset must admit 14 (its Tier-1->Tier-2
        // promotion via GetField/SetField admission is what exposed the CSE bug).
        let lowered = crate::jit::ir_lower::lower_script_i32(&src)
            .unwrap_or_else(|e| panic!("14_async_promises must lower to i32 IR: {e:?}"));
        assert!(
            crate::jit::backend::cranelift::CraneliftBackend::new()
                .supports_function(&lowered.func),
            "the LIVE Cranelift Tier-2 gate must admit 14_async_promises (a false here \
             is a silent Tier-2-subset un-flip regression)"
        );

        let rt = TieringRuntime::new(1, 2);
        let mut o = run_both_with(&rt, &src);
        for _ in 0..3 {
            o = run_both_with(&rt, &src);
        }

        assert_eq!(
            o.tier,
            JitTier::Tier2Optimized,
            "14_async_promises must run on Tier-2 (got {:?})",
            o.tier
        );
        assert!(!o.deopted, "14_async_promises Tier-2 run must not deopt");

        let interp = match &o.interp {
            RunResult::Value(NormValue::Number(n)) => *n,
            other => panic!("interpreter oracle must be a JS Number, got {other:?}"),
        };
        let jit = match &o.jit {
            RunResult::Value(NormValue::Number(n)) => *n,
            other => panic!("JIT path must be a JS Number, got {other:?}"),
        };
        assert_eq!(
            jit.to_bits(),
            interp.to_bits(),
            "14_async_promises Tier-2 must be bit-exact vs interpreter \
             (interp={interp} jit={jit}); cross-scope ReadMem CSE regression reproduces \
             the interp=1.14e153 vs jit=2.14e303 miscompile"
        );
    }
}
