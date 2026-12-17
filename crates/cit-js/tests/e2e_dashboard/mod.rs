use super::*;

/// Feature names that are DEOPT-BY-DESIGN: F10 (an unsupported feature that MUST
/// cleanly deopt) and F11 (a guard failure that MUST deopt). Their native-owned %
/// is 0 BY DESIGN — correct behavior, not a gap — so they are reported separately
/// and EXCLUDED from the supported-surface aggregate the RATCHET floor gates on.
const DEOPT_BY_DESIGN_FEATURES: [&str; 2] = ["F10", "F11"];

/// RATCHET floor: the minimum fraction (percent) of the SUPPORTED-SURFACE feature
/// aggregate the JIT must NATIVELY OWN on a native arch. The gated denominator is
/// EXACTLY the F1–F9 Tier1+Tier2 curated cases (the feature surface we CLAIM to
/// support); F10/F11 (deopt-by-design) are excluded so the metric is not diluted
/// by features engineered to deopt, and Tier3/Tier4 (cross-feature/real-world
/// lenses) are reported but NOT gated so the gated denominator can never drift.
///
/// Why curated feature tables and NOT the generated corpus: the generated corpus
/// is a whole-program-unit population where a single unsupported node forces a
/// whole-unit deopt, so its per-unit native ownership is ~0% — a vacuous floor.
/// The curated F1–F9 tables isolate single supported constructs/boundaries, so
/// their aggregate ownership is the honest, non-vacuous measure of how much of the
/// supported feature surface the native lane actually executes. This metric is
/// fully DETERMINISTIC (no timing/machine variance); the floor sits conservatively
/// below the first honest measurement (~31.7% = 32/101). It is a floor, NOT the
/// measured coverage: a drop below it means a SUPPORTED feature stopped lowering
/// natively (a real R1 regression to investigate), never a number to lower.
/// Enforced on native arches only (see [`native_coverage_dashboard`]).
const NATIVE_COVERAGE_FLOOR_PCT: f64 = 26.0;

/// A program is NATIVELY OWNED iff the JIT produced its result WITHOUT deopting
/// AND ended on a native tier (not `Tier0Interpreter`). This is single-sourced
/// from the SAME [`DiffOutcome`] `deopted`/`tier` signal the differential suite
/// already trusts — never a separate heuristic — so the dashboard cannot drift
/// from the equivalence gate's notion of reality (PLAN §0.2 attribution).
fn is_native_owned(o: &DiffOutcome) -> bool {
    !o.deopted && o.tier != JitTier::Tier0Interpreter
}

/// True iff `name` is a DEOPT-BY-DESIGN feature (F10/F11) — see
/// [`DEOPT_BY_DESIGN_FEATURES`]. Such features contribute 0% native ownership on
/// purpose and are excluded from the gated supported-surface aggregate.
fn is_deopt_by_design(name: &str) -> bool {
    DEOPT_BY_DESIGN_FEATURES.contains(&name)
}

/// A running native-owned / total tally with a percentage helper.
#[derive(Default)]
struct Tally {
    native: u64,
    total: u64,
}

impl Tally {
    fn add(&mut self, native: u64, total: u64) {
        self.native += native;
        self.total += total;
    }

    fn pct(&self) -> f64 {
        if self.total == 0 {
            0.0
        } else {
            self.native as f64 * 100.0 / self.total as f64
        }
    }
}

/// Index of `tier` in the T0/T1/T2 histogram array.
fn tier_bucket(tier: JitTier) -> usize {
    match tier {
        JitTier::Tier0Interpreter => 0,
        JitTier::Tier1Baseline => 1,
        JitTier::Tier2Optimized => 2,
    }
}

/// The full curated representative workload: every `(label, src)` case across the
/// F1–F11 Tier1+Tier2 feature tables and the Tier3 (cross-feature) and Tier4
/// (real-world) tables. This is the population the RATCHET floor is measured over.
fn curated_cases() -> Vec<(&'static str, &'static str)> {
    let mut cases = Vec::new();
    for feature in FEATURES {
        cases.extend(feature.tier1.iter().copied());
        cases.extend(feature.tier2.iter().copied());
    }
    cases.extend(TIER3.iter().copied());
    cases.extend(TIER4.iter().copied());
    cases
}

/// A syntactic op-class detector: a pure predicate over a program's source.
type OpDetector = fn(&str) -> bool;

/// Op-class SYNTACTIC detectors for the per-op-class coverage lens. Each is a pure
/// predicate over the source; a case may match MANY classes (these are overlapping
/// coverage lenses, NOT a partition). Crucially, native-ownership is ALWAYS
/// attributed from the [`DiffOutcome`] signal via [`is_native_owned`] — the
/// syntactic bucket only decides WHICH lens a case is counted under, never WHETHER
/// it was owned. The lens runs over [`curated_cases`]: over the generated corpus
/// every bucket is ~0% (whole-unit deopts) and cannot resolve per-op ownership.
const OP_CLASSES: &[(&str, OpDetector)] = &[
    ("arith", contains_arith),
    ("cmp", contains_cmp),
    ("logical", contains_logical),
    ("heap-read", contains_heap_read),
    ("call", contains_call),
];

/// True iff `src` contains a binary arithmetic operator (F1).
fn contains_arith(src: &str) -> bool {
    [" + ", " - ", " * ", " / ", " % "].iter().any(|op| src.contains(op))
}

/// True iff `src` contains a comparison/equality operator (F2). Each token is
/// space-delimited so `" < "` never matches inside `" <= "` (the `=` intervenes).
fn contains_cmp(src: &str) -> bool {
    [" < ", " > ", " <= ", " >= ", " == ", " != ", " === ", " !== "]
        .iter()
        .any(|op| src.contains(op))
}

/// True iff `src` contains a boolean-logic operator (F3): `&&`, `||`, or unary `!`.
fn contains_logical(src: &str) -> bool {
    src.contains("&&") || src.contains("||") || src.contains('!')
}

/// True iff `src` contains a heap read (F8/F9): an object property read (`.`) or
/// an array index read (`[`). Curated F8/F9 cases use real member/index syntax.
fn contains_heap_read(src: &str) -> bool {
    // A decimal point is not a property read; require a `.` immediately followed
    // by an identifier char, or any `[` index bracket.
    src.contains('[')
        || src
            .as_bytes()
            .windows(2)
            .any(|w| w[0] == b'.' && (w[1].is_ascii_alphabetic() || w[1] == b'_'))
}

/// True iff `src` contains a function CALL SITE `name(...)`. A `function name(`
/// DECLARATION is excluded so a declared-but-uncalled function is not miscounted.
fn contains_call(src: &str) -> bool {
    let bytes = src.as_bytes();
    for (i, &b) in bytes.iter().enumerate() {
        // Identifier start.
        if !(b.is_ascii_alphabetic() || b == b'_') {
            continue;
        }
        // Skip if this identifier begins a `function ` declaration keyword.
        if src[i..].starts_with("function") {
            continue;
        }
        // Advance to end of identifier.
        let mut j = i + 1;
        while j < bytes.len() && (bytes[j].is_ascii_alphanumeric() || bytes[j] == b'_') {
            j += 1;
        }
        // A call is an identifier immediately followed by `(`, where the
        // identifier is not itself a `function <name>` binding (checked by
        // ensuring the char before `i` is not part of `function `).
        let preceded_by_fn_kw = src[..i].ends_with("function ");
        if j < bytes.len() && bytes[j] == b'(' && !preceded_by_fn_kw && !is_keyword(&src[i..j]) {
            return true;
        }
    }
    false
}

/// JS keywords that may appear as `keyword(` but are not function calls.
fn is_keyword(word: &str) -> bool {
    matches!(word, "if" | "for" | "while" | "switch" | "catch" | "return" | "typeof" | "function")
}

/// Running native-ownership tally for one op-class bucket.
#[derive(Default)]
struct OpClassTally {
    matched: u64,
    native: u64,
}

/// Aggregate outcome of the adversarial corpus (sub-component a): every unit is
/// equivalence-gated via [`check_equivalent`]; ownership + per-class run counts
/// are surfaced to the dashboard (informative — adversarial units are
/// whole-program and overwhelmingly deopt at unit granularity).
struct AdversarialStats {
    total: u64,
    native: u64,
    per_class: [u64; ADVERSARIAL_CLASSES],
}

/// Runs the full adversarial corpus (all classes × pinned seeds), asserting
/// differential equivalence for every unit and returning ownership + per-class
/// coverage counts. Shared by [`adversarial_corpus_is_equivalent`] (coverage
/// assertions) and [`native_coverage_dashboard`] (report section).
fn adversarial_corpus_stats() -> AdversarialStats {
    let mut s = AdversarialStats { total: 0, native: 0, per_class: [0; ADVERSARIAL_CLASSES] };
    for &seed in &PINNED_SEEDS {
        for index in 0..ADVERSARIAL_PER_SEED {
            let src = adversarial_program(seed, index);
            let class = index % ADVERSARIAL_CLASSES;
            let label =
                format!("adversarial[{}] s{seed:#x} i{index}", adversarial_class_name(class));
            let outcome = check_equivalent(&label, &src);
            s.total += 1;
            s.per_class[class] += 1;
            if is_native_owned(&outcome) {
                s.native += 1;
            }
        }
    }
    s
}

/// Sub-component (a): every adversarial corpus class must stay differentially
/// equivalent (equal value OR a clean deopt-then-correct), and EVERY class must
/// be exercised deterministically. Mirrors `division_small_int_domain_*`: the
/// `(seed, index)` cycle guarantees per-class coverage, asserted explicitly so a
/// silently-dropped class turns this RED rather than passing vacuously.
#[test]
fn adversarial_corpus_is_equivalent() {
    assert_eq!(
        ADVERSARIAL_PER_SEED % ADVERSARIAL_CLASSES,
        0,
        "ADVERSARIAL_PER_SEED must be a multiple of ADVERSARIAL_CLASSES for equal per-class coverage"
    );
    let stats = adversarial_corpus_stats();
    for (class, &runs) in stats.per_class.iter().enumerate() {
        assert!(
            runs > 0,
            "adversarial class {class} ({}) was never exercised — deterministic coverage broken",
            adversarial_class_name(class)
        );
    }
    assert!(
        stats.total >= PINNED_SEEDS.len() as u64 * ADVERSARIAL_CLASSES as u64,
        "adversarial corpus too small: {} units",
        stats.total
    );
}

/// NATIVE-COVERAGE DASHBOARD — the honest R1 completeness metric: how much of the
/// SUPPORTED feature surface the native lane actually EXECUTES (not merely that
/// results stay equivalent). Writes `target/e2e-report/native-coverage.txt`.
///
/// THREE AGGREGATES (all single-sourced from [`DiffOutcome`] via
/// [`is_native_owned`], never a separate heuristic — PLAN §0.2):
///  * supported-surface = F1..F9 Tier1+Tier2 (EXCLUDES the deopt-by-design F10/F11)
///    — **the GATED metric**; denominator = every F1..F9 curated case;
///  * all-feature       = F1..F11 Tier1+Tier2 (INCLUDES F10/F11);
///  * deopt-by-design   = F10/F11 only, reported separately at 0% (correct).
///
/// Also reported (NOT gated): a per-op-class lens, the Tier3/Tier4
/// cross-feature/real-world tables, the tier histogram, the ~0% generated
/// whole-program-UNIT ownership (the honest whole-program completeness signal —
/// any single unsupported construct forces a whole-UNIT deopt), and a FIRST
/// BLOCKING CONSTRUCT histogram over the 1200 generated units (single-sourced from
/// the compiler's own [`LowerError::Unsupported`] reason — the real construct the
/// lowerer refused, not a guessed heuristic).
///
/// Every curated case and every generated unit is ALSO asserted equivalent under
/// `run_both` (via [`check_equivalent`]), so the dashboard can never trade
/// correctness for coverage.
///
/// RATCHET FLOOR (gate, not a printout): on a native arch the SUPPORTED-SURFACE
/// aggregate must stay `>= NATIVE_COVERAGE_FLOOR_PCT`. On non-native arches
/// EVERYTHING deopts, so the floor is self-skipped (like the P1/P2 perf gates) and
/// the dashboard only PRINTS — equivalence is still asserted everywhere.
///
/// NEUTER-FLIP HONESTY PROOF (challenger, PLAN §0.2): the metric is non-vacuous.
/// Neuter a SUPPORTED feature's native path — e.g. make an F1 arithmetic op or the
/// F6 variable-read path fail to lower (return `Err` from its `ir_lower` arm) — and
/// BOTH its per-feature % AND the supported-surface aggregate MUST drop (losing
/// F1's 10 owned cases alone takes 32/101 → 22/101 = 21.8%, below the 26% floor →
/// RED). If the numbers do not move, the dashboard is measuring nothing and the
/// change must be rejected. Because ownership is single-sourced from
/// [`DiffOutcome`], this is the SAME signal the differential suite would show.
#[test]
fn native_coverage_dashboard() {
    // --- Per-feature ownership + the three aggregates ----------------------
    // Single-sourced from DiffOutcome; F1..F9 form the GATED supported surface,
    // F10/F11 are deopt-by-design (reported separately, never gated).
    let per_feature = per_feature_native_owned();
    let mut all = Tally::default();
    let mut supported = Tally::default();
    let mut deopt_by_design = Tally::default();
    for (name, native, total) in &per_feature {
        all.add(*native, *total);
        if is_deopt_by_design(name) {
            deopt_by_design.add(*native, *total);
        } else {
            supported.add(*native, *total);
        }
    }
    assert!(
        supported.total >= 90,
        "supported-surface (F1..F9) must be >= 90 cases, got {}",
        supported.total
    );

    // --- Equivalence + tier histogram over the FULL curated workload -------
    // Adds Tier3/Tier4 cross-feature/real-world coverage. Asserts equivalence for
    // every case; feeds the tier histogram and op-class lens (NOT the gate).
    let cases = curated_cases();
    let mut tier_hist = [0u64; 3];
    let mut curated = Tally::default();
    for (label, src) in &cases {
        let outcome = check_equivalent(label, src);
        curated.add(u64::from(is_native_owned(&outcome)), 1);
        tier_hist[tier_bucket(outcome.tier)] += 1;
    }
    let per_op_class = per_op_class_native_owned(&cases);

    // --- Generated whole-program units: ~0% ownership + blocker histogram ---
    let generated = generated_unit_ownership();

    // --- Adversarial corpus (sub-component a): equivalence-gated, counts only --
    let adversarial = adversarial_corpus_stats();

    let sup_pct = supported.pct();
    let report = build_native_coverage_report(&NativeCoverageInputs {
        all: &all,
        supported: &supported,
        deopt_by_design: &deopt_by_design,
        curated: &curated,
        tier_hist: &tier_hist,
        per_feature: &per_feature,
        per_op_class: &per_op_class,
        generated: &generated,
        adversarial: &adversarial,
    });
    write_report("native-coverage.txt", &report);
    println!("\n{report}");
    eprintln!(
        "NATIVE-COVERAGE supported-surface={sup_pct:.1}% ({}/{}) floor={NATIVE_COVERAGE_FLOOR_PCT:.1}% \
         all-feature={:.1}% ({}/{}) gen-units-native={}/{} (native_arch={})",
        supported.native,
        supported.total,
        all.pct(),
        all.native,
        all.total,
        generated.native,
        generated.total,
        cfg!(any(target_arch = "x86_64", target_arch = "aarch64"))
    );

    // RATCHET floor — native arches only, on the SUPPORTED-SURFACE aggregate. On
    // non-native arches everything deopts (sup_pct ~ 0), so asserting there would
    // be a false RED; we still print above and still asserted equivalence.
    #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
    assert!(
        sup_pct >= NATIVE_COVERAGE_FLOOR_PCT,
        "supported-surface native-coverage {sup_pct:.1}% < floor {NATIVE_COVERAGE_FLOOR_PCT:.1}% \
         (real R1 regression: a supported feature stopped lowering natively)"
    );
}

/// Per-feature native-ownership over the full Tier1+Tier2 tables, mirroring
/// [`per_feature_deopt`] but bucketing on [`is_native_owned`] instead of deopt.
/// Returns `(feature_name, native_owned, total)` rows.
fn per_feature_native_owned() -> Vec<(String, u64, u64)> {
    let mut rows = Vec::new();
    for feature in FEATURES {
        let mut total = 0u64;
        let mut native = 0u64;
        for &(_, src) in feature.tier1.iter().chain(feature.tier2.iter()) {
            let outcome = diff(src);
            total += 1;
            if is_native_owned(&outcome) {
                native += 1;
            }
        }
        rows.push((feature.name.to_string(), native, total));
    }
    rows
}

/// Per-op-class native-ownership over the curated workload. Buckets OVERLAP (a
/// case can match several classes); ownership is attributed from
/// [`is_native_owned`], the bucket only selects the lens. Returns
/// `(class_name, native_owned, matched)` rows in `OP_CLASSES` order.
fn per_op_class_native_owned(cases: &[(&'static str, &'static str)]) -> Vec<(String, u64, u64)> {
    let mut tallies: Vec<OpClassTally> =
        (0..OP_CLASSES.len()).map(|_| OpClassTally::default()).collect();
    for (_, src) in cases {
        let owned = is_native_owned(&diff(src));
        for (bucket, (_, detector)) in OP_CLASSES.iter().enumerate() {
            if detector(src) {
                tallies[bucket].matched += 1;
                if owned {
                    tallies[bucket].native += 1;
                }
            }
        }
    }
    OP_CLASSES
        .iter()
        .zip(tallies)
        .map(|((name, _), t)| (name.to_string(), t.native, t.matched))
        .collect()
}

mod ownership;
use ownership::*;

/// Borrowed inputs for [`build_native_coverage_report`], grouped into one struct
/// so the report builder takes a single argument (no `too_many_arguments` lint to
/// suppress). Every field is a distinct aggregate the report renders verbatim.
struct NativeCoverageInputs<'a> {
    all: &'a Tally,
    supported: &'a Tally,
    deopt_by_design: &'a Tally,
    curated: &'a Tally,
    tier_hist: &'a [u64; 3],
    per_feature: &'a [(String, u64, u64)],
    per_op_class: &'a [(String, u64, u64)],
    generated: &'a GeneratedOwnership,
    adversarial: &'a AdversarialStats,
}

fn append_generated_and_adversarial_sections(
    out: &mut String,
    generated: &GeneratedOwnership,
    adversarial: &AdversarialStats,
) {
    let pct = |num: u64, den: u64| -> f64 {
        if den == 0 {
            0.0
        } else {
            num as f64 * 100.0 / den as f64
        }
    };
    out.push_str(
        "\nGENERATED whole-program UNIT ownership (honest completeness signal, NOT gated):\n",
    );
    out.push_str(&format!(
        "  runtime native-owned : {}/{} ({:.1}%)  <- ~0%: any ONE unsupported construct\n",
        generated.native,
        generated.total,
        pct(generated.native, generated.total)
    ));
    out.push_str("                         forces a whole-UNIT deopt (unit-granularity caveat).\n");
    out.push_str(&format!(
        "  compiler-lowerable   : {}/{} ({:.1}%)  (lower_script_i32 == Ok)\n",
        generated.lowerable,
        generated.total,
        pct(generated.lowerable, generated.total)
    ));
    if generated.parse_errors > 0 {
        out.push_str(&format!("  parse errors         : {}\n", generated.parse_errors));
    }

    out.push_str(
        "\nFIRST BLOCKING CONSTRUCT histogram (compiler LowerError::Unsupported, single-source):\n",
    );
    out.push_str(
        "  (CEILING INSTRUMENTATION, NOT a native-% mover: accepting a construct as a fail-closed\n\
         no-op only RE-ATTRIBUTES its units to their next blocker here — it does not by itself\n\
         raise runtime native-owned / compiler-lowerable above.)\n",
    );
    let blocked_total: u64 = generated.blockers.values().sum();
    if blocked_total == 0 {
        out.push_str("  (none — every generated unit lowered)\n");
    } else {
        let mut rows: Vec<(&&'static str, &u64)> = generated.blockers.iter().collect();
        rows.sort_by(|a, b| b.1.cmp(a.1).then_with(|| a.0.cmp(b.0)));
        for (reason, count) in rows {
            out.push_str(&format!(
                "  {count:>5} ({:>4.1}%)  {reason}\n",
                pct(*count, blocked_total)
            ));
        }
        render_sub_breakdown(
            out,
            "unsupported expression node",
            &generated.expr_node_breakdown,
            generated.expr_node_unclassified,
        );
        render_sub_breakdown(
            out,
            "non-lexical declaration",
            &generated.decl_breakdown,
            generated.decl_unclassified,
        );
    }

    out.push_str("\nADVERSARIAL CORPUS (sub-component a) — equivalence-gated; native ownership\n");
    out.push_str("informative (whole-program units, overwhelmingly deopt at unit granularity):\n");
    out.push_str(&format!(
        "  units: {}  native-owned: {} ({:.1}%)\n",
        adversarial.total,
        adversarial.native,
        pct(adversarial.native, adversarial.total)
    ));
    for (class, runs) in adversarial.per_class.iter().enumerate() {
        out.push_str(&format!("  {runs:>5}  {}\n", adversarial_class_name(class)));
    }
}

fn build_native_coverage_report(inputs: &NativeCoverageInputs) -> String {
    let &NativeCoverageInputs {
        all,
        supported,
        deopt_by_design,
        curated,
        tier_hist,
        per_feature,
        per_op_class,
        generated,
        adversarial,
    } = inputs;
    let pct = |num: u64, den: u64| -> f64 {
        if den == 0 {
            0.0
        } else {
            num as f64 * 100.0 / den as f64
        }
    };
    let mut out = String::new();
    out.push_str("boajit E2E — native-coverage dashboard (R1 completeness)\n");
    out.push_str("========================================================\n\n");

    out.push_str("HEADLINE AGGREGATES (native-owned = !deopted && tier != T0):\n");
    out.push_str(&format!(
        "  supported-surface (F1-F9, GATED) : {}/{} ({:.1}%)  floor {NATIVE_COVERAGE_FLOOR_PCT:.1}%\n",
        supported.native,
        supported.total,
        supported.pct()
    ));
    out.push_str(&format!(
        "  all-feature       (F1-F11)       : {}/{} ({:.1}%)\n",
        all.native,
        all.total,
        all.pct()
    ));
    out.push_str(&format!(
        "  deopt-by-design   (F10/F11)      : {}/{} ({:.1}%)  <- 0% is CORRECT behavior\n",
        deopt_by_design.native,
        deopt_by_design.total,
        deopt_by_design.pct()
    ));
    out.push_str("  gated denominator = every F1-F9 Tier1+Tier2 curated case; F10/F11\n");
    out.push_str("  (unsupported-feature / guard-failure) are deopt-by-design and excluded.\n");

    out.push_str("\ncurated workload incl. Tier3/Tier4 (informative, NOT gated):\n");
    out.push_str(&format!(
        "  native-owned {}/{} ({:.1}%)\n",
        curated.native,
        curated.total,
        curated.pct()
    ));
    out.push_str("  tier histogram:\n");
    out.push_str(&format!(
        "    T0-interp    {} ({:.1}%)\n",
        tier_hist[0],
        pct(tier_hist[0], curated.total)
    ));
    out.push_str(&format!(
        "    T1-baseline  {} ({:.1}%)\n",
        tier_hist[1],
        pct(tier_hist[1], curated.total)
    ));
    out.push_str(&format!(
        "    T2-optimized {} ({:.1}%)\n",
        tier_hist[2],
        pct(tier_hist[2], curated.total)
    ));

    out.push_str("\nper-feature native-owned % (Tier1+Tier2 tables):\n");
    for (name, native, tot) in per_feature {
        let tag = if is_deopt_by_design(name) { "  [deopt-by-design]" } else { "" };
        out.push_str(&format!("  {name:<4} {native}/{tot} ({:.1}%){tag}\n", pct(*native, *tot)));
    }

    out.push_str("\nper-op-class native-owned % (curated lens, overlapping buckets):\n");
    for (name, native, matched) in per_op_class {
        out.push_str(&format!(
            "  {name:<10} {native}/{matched} ({:.1}%)\n",
            pct(*native, *matched)
        ));
    }

    append_generated_and_adversarial_sections(&mut out, generated, adversarial);
    out
}

/// Renders a test-side AST sub-attribution table for one coarse blocker bucket
/// (`bucket`). Percentages are within the bucket. An explicit "unattributed" row
/// is printed whenever the AST walker left a gap, so the numbers are always
/// honest about coverage. Emits nothing if the bucket is empty.
fn render_sub_breakdown(
    out: &mut String,
    bucket: &str,
    breakdown: &BTreeMap<&'static str, u64>,
    unclassified: u64,
) {
    let total: u64 = breakdown.values().sum::<u64>() + unclassified;
    if total == 0 {
        return;
    }
    let pct = |num: u64| -> f64 {
        if total == 0 {
            0.0
        } else {
            num as f64 * 100.0 / total as f64
        }
    };
    out.push_str(&format!(
        "\n  sub-breakdown of \"{bucket}\" ({total} units; test-side AST attribution,\n  \
         APPROXIMATION — first catch-all node in source pre-order, NOT compiler-single-source):\n"
    ));
    let mut rows: Vec<(&&'static str, &u64)> = breakdown.iter().collect();
    rows.sort_by(|a, b| b.1.cmp(a.1).then_with(|| a.0.cmp(b.0)));
    for (kind, count) in rows {
        out.push_str(&format!("    {count:>5} ({:>4.1}%)  {kind}\n", pct(*count)));
    }
    if unclassified > 0 {
        out.push_str(&format!(
            "    {unclassified:>5} ({:>4.1}%)  (unattributed — AST walker gap)\n",
            pct(unclassified)
        ));
    }
}

// ---------------------------------------------------------------------------
// Report helpers
// ---------------------------------------------------------------------------

/// Computes per-feature deopt percentage over the full Tier1+Tier2 tables.
pub(super) fn per_feature_deopt() -> Vec<(String, u64, u64)> {
    let mut rows = Vec::new();
    for feature in FEATURES {
        let mut total = 0u64;
        let mut deopted = 0u64;
        for &(_, src) in feature.tier1.iter().chain(feature.tier2.iter()) {
            let outcome = diff(src);
            total += 1;
            if outcome.deopted {
                deopted += 1;
            }
        }
        rows.push((feature.name.to_string(), deopted, total));
    }
    rows
}

pub(super) fn build_generator_report(
    total: u64,
    threw: u64,
    error_hist: &BTreeMap<String, u64>,
    value_hist: &BTreeMap<&'static str, u64>,
) -> String {
    let mut out = String::new();
    out.push_str("boajit E2E — generator self-check coverage report\n");
    out.push_str("=================================================\n");
    out.push_str(&format!("programs generated : {total}\n"));
    out.push_str(&format!("evaluated to value : {}\n", total - threw));
    out.push_str(&format!("threw at runtime   : {threw}\n"));
    out.push_str("\nvalue-kind histogram (non-throwing programs):\n");
    if value_hist.is_empty() {
        out.push_str("  (none)\n");
    } else {
        for (kind, count) in value_hist {
            out.push_str(&format!("  {kind:<10} {count}\n"));
        }
    }
    out.push_str("\nerror-class histogram (throwing programs):\n");
    if error_hist.is_empty() {
        out.push_str("  (none — no runtime throws)\n");
    } else {
        for (class, count) in error_hist {
            out.push_str(&format!("  {class:<16} {count}\n"));
        }
    }
    out.push_str(&format!(
        "\nSyntaxError count  : {}\n",
        error_hist.get(SYNTAX_ERROR).copied().unwrap_or(0)
    ));
    out
}

pub(super) fn build_differential_report(
    total: u64,
    deopted: u64,
    value_hist: &BTreeMap<&'static str, u64>,
    error_hist: &BTreeMap<String, u64>,
    per_feature: &[(String, u64, u64)],
) -> String {
    let pct = |num: u64, den: u64| -> f64 {
        if den == 0 {
            0.0
        } else {
            (num as f64) * 100.0 / (den as f64)
        }
    };
    let mut out = String::new();
    out.push_str("boajit E2E — differential fuzz coverage report\n");
    out.push_str("==============================================\n");
    out.push_str(&format!("programs run       : {total}\n"));
    out.push_str("divergences        : 0 (all equivalent)\n");
    out.push_str(&format!("deopted            : {deopted} ({:.1}%)\n", pct(deopted, total)));
    out.push_str("\nvalue-kind histogram (non-throwing programs):\n");
    if value_hist.is_empty() {
        out.push_str("  (none)\n");
    } else {
        for (kind, count) in value_hist {
            out.push_str(&format!("  {kind:<10} {count}\n"));
        }
    }
    out.push_str("\nerror-class histogram (throwing programs):\n");
    if error_hist.is_empty() {
        out.push_str("  (none — no runtime throws)\n");
    } else {
        for (class, count) in error_hist {
            out.push_str(&format!("  {class:<16} {count}\n"));
        }
    }
    out.push_str("\nper-feature deopt % (Tier1+Tier2 tables):\n");
    for (name, dp, tot) in per_feature {
        out.push_str(&format!("  {name:<4} {dp}/{tot} ({:.1}%)\n", pct(*dp, *tot)));
    }
    out
}
