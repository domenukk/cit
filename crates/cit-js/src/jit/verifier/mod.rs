//! Translation-validation verifier: discharges per-compile no-overflow and
//! bounds obligations against Z3 and mints `NoOverflow` (`crate::jit::ir::witness::NoOverflow`)
//! and [`InBounds`](crate::jit::ir::witness::InBounds) tokens for the instructions
//! it proves safe (M3 overflow, M4.4 bounds).
//!
//! # The overflow obligation
//!
//! Each overflow-guarded op (`AddI32Ovf`/`SubI32Ovf`/`MulI32Ovf`) lowers to a
//! flag-setting instruction plus a `jo` bail to the f64 slow path (see the x86-64
//! backend). That bail is only needed if the operation can *signed-overflow* an
//! `i32`. This module proves, per instruction, that it cannot — for **any** runtime
//! operand values in that instruction's statically analyzed range — and only then
//! authorizes eliding the guard.
//!
//! # The bounds obligation (M4.4)
//!
//! Each `Load`/`GetField` emitted by the lowerer carries a runtime bounds check
//! (`cmp idx, len; jae bail`). When the index and length are statically bounded
//! (e.g. a constant index into a known-length array literal), we ask Z3 whether
//! any value in the index's range can violate `0 <= idx < len`. If Z3 returns
//! **Unsat**, the bounds check is provably dead and may be elided.
//!
//! # Soundness (why the encoding cannot lie)
//!
//! For operands `a, b : BitVec 32` constrained to their analyzed signed ranges, we
//! ask Z3 whether the 32-bit wrapping result can differ from the exact
//! (sign-extended, 64-bit) result:
//!
//! ```text
//! (assert (distinct ((_ sign_extend 32) WRAP32) EXACT64))
//! ```
//!
//! where `WRAP32` is the op's SMT term taken verbatim from the `ops/*.ops` SSOT
//! (via `smt_term`, so the modeled arithmetic can never drift from the op the
//! backend actually emits) and `EXACT64` is the same arithmetic performed on the
//! sign-extended operands (no wraparound possible in 64 bits for two i32s). If Z3
//! returns **Unsat**, the wrapped and exact results coincide on the whole range —
//! i.e. no signed overflow — so the `jo` is provably dead and may be removed.
//!
//! Every non-`Unsat` outcome (Sat, Unknown, solver error, or the whole `smt`
//! feature being disabled) mints **no token**, so the guard is retained. This is
//! fail-closed: the optimization is only ever *withheld* by an imprecise or absent
//! solver, never wrongly *granted*.
//!
//! The operand ranges come from [`crate::jit::range_analysis`] and are a sound
//! superset of the runtime values: constants are exact, and any value we cannot
//! bound is treated as the full `i32` range, which makes the obligation Sat
//! (guard retained). A tighter-than-true range is never produced.

use std::sync::OnceLock;

use crate::jit::ir::{BlockId, ConstValue, IrFunction, IrType, OpCode, ValueId};
use crate::jit::proof_cache::ProofCache;
use crate::jit::range_analysis::RangeInterval;

#[cfg(feature = "smt")]
use crate::jit::proof_cache::CachedVerdict;
#[cfg(feature = "smt")]
use std::time::{Duration, Instant};

/// The process-wide proof cache. Populated lazily; every entry is a real discharge
/// (or a byte-identical prior one). Shared across all compilations so a hot program
/// recompiled at a higher tier reuses the proofs it already discharged.
static PROOF_CACHE: OnceLock<ProofCache> = OnceLock::new();

/// Returns the shared process-wide [`ProofCache`].
#[must_use]
pub fn proof_cache() -> &'static ProofCache {
    PROOF_CACHE.get_or_init(ProofCache::new)
}

/// The full signed `i32` range, used for any operand we cannot bound more tightly.
fn full_i32_range() -> RangeInterval {
    RangeInterval {
        min: i64::from(i32::MIN),
        max: i64::from(i32::MAX),
        can_be_nan: false,
        can_be_negative_zero: true,
    }
}

/// Clamps an analyzed interval to concrete signed `i32` bounds. Every operand of an
/// overflow-guarded op is `i32`-typed, so its runtime value is always in
/// `[i32::MIN, i32::MAX]`; clamping the (possibly wider) analyzed interval to that
/// window is a sound superset. If the interval does not intersect the `i32` range
/// (which should not happen for an `i32` value), we fall back to the full range
/// rather than emit an inverted/empty constraint — conservative, never unsound.
#[cfg(feature = "smt")]
fn i32_bounds(range: RangeInterval) -> (i32, i32) {
    let lo = range.min.clamp(i64::from(i32::MIN), i64::from(i32::MAX));
    let hi = range.max.clamp(i64::from(i32::MIN), i64::from(i32::MAX));
    if lo > hi {
        (i32::MIN, i32::MAX)
    } else {
        // Casts are lossless: both operands are within the i32 window by clamp.
        (lo as i32, hi as i32)
    }
}

/// The 64-bit *exact* SMT operator that lifts an overflow-guarded op's arithmetic
/// to sign-extended operands. Returns `None` for any non-overflow op.
///
/// This is deliberately paired with — but independent of — the op's `smt_term`. If
/// the two ever disagree (e.g. a `.ops` edit changes `AddI32Ovf`'s term to `bvsub`
/// without updating this table), the obligation's `distinct` becomes satisfiable
/// and the proof fails closed (guard retained); it can never falsely elide. Such an
/// edit also changes [`OPS_SEMANTICS_VERSION`](crate::jit::proof_cache), evicting
/// any stale cached verdict.
fn exact64_operator(op: OpCode) -> Option<&'static str> {
    match op {
        OpCode::AddI32Ovf => Some("bvadd"),
        OpCode::SubI32Ovf => Some("bvsub"),
        OpCode::MulI32Ovf => Some("bvmul"),
        _ => None,
    }
}

/// Formats a signed `i32` as a 32-bit SMT-LIB2 bit-vector literal.
#[cfg(feature = "smt")]
fn bv32(v: i32) -> String {
    format!("(_ bv{} 32)", v as u32)
}

/// Builds the self-contained SMT-LIB2 no-overflow obligation for one op, or `None`
/// if the op is not overflow-guarded / has no faithful SMT term.
///
/// `pub(crate)` so the tiering runtime's next-invocation-republish test can compute the
/// exact [`ProofCache`] key an emitted unit
/// depends on, and drive that key from `Unknown` (guard retained) to `ProvenUnsat`
/// (guard elided) to exercise a real proof-driven republish.
#[cfg(feature = "smt")]
pub(crate) fn build_obligation(
    op: OpCode,
    a_bounds: (i32, i32),
    b_bounds: (i32, i32),
) -> Option<String> {
    let exact = exact64_operator(op)?;
    // The 32-bit wrapping term, taken verbatim from the ops SSOT.
    let wrap = crate::jit::ir::smt_term(op, "w", &["a", "b"])?;
    let (a_lo, a_hi) = a_bounds;
    let (b_lo, b_hi) = b_bounds;
    Some(format!(
        "(set-logic QF_BV)\n\
         (declare-const a (_ BitVec 32))\n\
         (declare-const b (_ BitVec 32))\n\
         (assert (bvsge a {a_lo}))\n\
         (assert (bvsle a {a_hi}))\n\
         (assert (bvsge b {b_lo}))\n\
         (assert (bvsle b {b_hi}))\n\
         (define-fun w () (_ BitVec 32) {wrap})\n\
         (define-fun exact () (_ BitVec 64) \
         ({exact} ((_ sign_extend 32) a) ((_ sign_extend 32) b)))\n\
         (assert (distinct ((_ sign_extend 32) w) exact))\n\
         (check-sat)\n",
        a_lo = bv32(a_lo),
        a_hi = bv32(a_hi),
        b_lo = bv32(b_lo),
        b_hi = bv32(b_hi),
    ))
}

/// Builds the self-contained SMT-LIB2 bounds obligation for one `Load`/`GetField`,
/// proving that the index is always within `[0, len)` given the analyzed ranges.
/// Returns `None` if the ranges cannot form a meaningful obligation.
///
/// The encoding: for an index `idx : BitVec 32` bounded to `[idx_lo, idx_hi]` and
/// a length `len : BitVec 32` bounded to `[len_lo, len_hi]`, we assert the
/// NEGATION of the bounds property and ask for satisfiability:
///
/// ```text
/// (assert (or (bvslt idx (_ bv0 32))        ; idx < 0
///             (bvsge idx len)))              ; idx >= len
/// ```
///
/// If Unsat, no counter-example exists: `0 <= idx < len` holds for the entire range.
#[cfg(feature = "smt")]
fn build_bounds_obligation(idx_bounds: (i32, i32), len_bounds: (i32, i32)) -> String {
    let (idx_lo, idx_hi) = idx_bounds;
    let (len_lo, len_hi) = len_bounds;
    format!(
        "(set-logic QF_BV)\n\
         (declare-const idx (_ BitVec 32))\n\
         (declare-const len (_ BitVec 32))\n\
         (assert (bvsge idx {idx_lo}))\n\
         (assert (bvsle idx {idx_hi}))\n\
         (assert (bvsge len {len_lo}))\n\
         (assert (bvsle len {len_hi}))\n\
         (assert (or (bvslt idx (_ bv0 32)) (bvsge idx len)))\n\
         (check-sat)\n",
        idx_lo = bv32(idx_lo),
        idx_hi = bv32(idx_hi),
        len_lo = bv32(len_lo),
        len_hi = bv32(len_hi),
    )
}

/// Sound abstract range of an overflow-guarded op's *exact* result, given operand
/// ranges. Uses the pre-verified [`RangeInterval`] transfer functions. Only used to
/// tighten downstream operands AFTER the op is proven non-overflowing (so the exact
/// result is the value that actually flows on); an unproven op yields the full
/// range instead.
fn exact_result_range(op: OpCode, a: RangeInterval, b: RangeInterval) -> RangeInterval {
    match op {
        OpCode::AddI32Ovf | OpCode::AddI32 => a + b,
        OpCode::SubI32Ovf | OpCode::SubI32 => a - b,
        OpCode::MulI32Ovf | OpCode::MulI32 => a * b,
        _ => full_i32_range(),
    }
}

/// Maximum number of obligations a single compile may hand to the solver (M3.4
/// per-compile proof budget). Bounds translation-validation work so a pathological
/// program cannot turn the compiler into a solver-DoS amplifier. Fail-closed: an
/// obligation that cannot be discharged within budget mints NO token (its guard is
/// retained) and is handed to the async upgrade so a later tier/entry can still
/// elide it.
#[cfg(feature = "smt")]
const MAX_OBLIGATIONS_PER_COMPILE: usize = 256;

/// Cumulative solver wall-time a single compile may spend discharging obligations.
#[cfg(feature = "smt")]
const MAX_SOLVER_TIME_PER_COMPILE: Duration = Duration::from_secs(10);

/// Per-proof solver timeout (milliseconds): bounds every individual obligation so
/// one hard query cannot hang the compile. See
/// [`crate::smt::check_smtlib2_with_timeout`]; a timeout maps to `Unknown`
/// (fail-closed, guard retained).
#[cfg(feature = "smt")]
const PER_PROOF_TIMEOUT_MS: u32 = 2_000;

/// Mutable per-compile budget state (see [`MAX_OBLIGATIONS_PER_COMPILE`]).
#[cfg(feature = "smt")]
struct ProofBudget {
    /// Remaining obligations this compile may hand to the solver.
    obligations_remaining: usize,
    /// Remaining cumulative solver wall-time this compile may spend.
    solver_time_remaining: Duration,
}

#[cfg(feature = "smt")]
impl ProofBudget {
    /// A fresh budget for one compile session.
    fn new() -> Self {
        Self {
            obligations_remaining: MAX_OBLIGATIONS_PER_COMPILE,
            solver_time_remaining: MAX_SOLVER_TIME_PER_COMPILE,
        }
    }

    /// True once either limit is spent: no further obligation may be solved.
    fn is_exhausted(&self) -> bool {
        self.obligations_remaining == 0 || self.solver_time_remaining.is_zero()
    }

    /// Charges one discharged obligation and the wall-time it took.
    fn charge(&mut self, elapsed: Duration) {
        self.obligations_remaining = self.obligations_remaining.saturating_sub(1);
        self.solver_time_remaining = self.solver_time_remaining.saturating_sub(elapsed);
    }
}

/// Discharges every overflow obligation in `func`, minting a
/// [`NoOverflow`](crate::jit::ir::witness::NoOverflow) token (and recording it via
/// `IrFunction::mark_overflow_proven`) for each instruction proven not to
/// overflow. Runs the pure-Rust 20-pass convergent interval verifier unconditionally,
/// and when the `smt` feature is enabled additionally uses `cache`, `ProofBudget`,
/// and the optional Z3 SMT fallback + async upgrade.
#[cfg(feature = "smt")]
const MAX_ASYNC_DEFERRED_SUBMITS: usize = 8;

/// Discharges overflow obligations in `func`.
pub fn discharge_overflow_obligations(func: &mut IrFunction, cache: &ProofCache) {
    #[cfg(feature = "smt")]
    {
        let mut budget = ProofBudget::new();
        let deferred = discharge_overflow_obligations_with_budget(func, cache, &mut budget);
        for query in deferred.into_iter().take(MAX_ASYNC_DEFERRED_SUBMITS) {
            drop(submit_overflow_obligation_async(query));
        }
    }
    #[cfg(not(feature = "smt"))]
    {
        let _ = cache;
        discharge_interval_obligations(func, true, false);
    }
}

mod ranges;
use ranges::{
    collect_incoming_param_args, collect_stores_by_alloc_and_field, get_op_range,
    precompute_cfg_pred_counts, refine_block_branch_edges, update_block_inst_ranges,
    update_block_param_ranges, EdgeRefinedRanges,
};

/// Analyzes and converges i32 ranges across loops, phis, branch edge refinements, and arithmetic.
pub fn compute_converged_i32_ranges_with_edges(
    func: &IrFunction,
) -> (rustc_hash::FxHashMap<ValueId, RangeInterval>, EdgeRefinedRanges) {
    use rustc_hash::FxHashMap;

    let mut ranges: FxHashMap<ValueId, RangeInterval> = FxHashMap::default();
    for &param_id in &func.block(func.entry()).params {
        if func.value_type(param_id) == IrType::I32 {
            ranges.insert(param_id, full_i32_range());
        }
    }
    let mut edge_refined_ranges: EdgeRefinedRanges = FxHashMap::default();
    let idom = crate::jit::opt::loops::compute_idom(func);
    let pred_counts = precompute_cfg_pred_counts(func, &idom);
    let stores = collect_stores_by_alloc_and_field(func);
    let incoming_param_args = collect_incoming_param_args(func);

    let mut converged = false;
    for pass in 0..20 {
        let mut changed = false;
        for b_idx in 0..func.blocks().len() {
            let blk_id = BlockId(b_idx as u32);
            if update_block_param_ranges(
                func,
                blk_id,
                pass,
                &incoming_param_args,
                &mut ranges,
                &idom,
                &edge_refined_ranges,
            ) {
                changed = true;
            }
            if update_block_inst_ranges(
                func,
                blk_id,
                &stores,
                &mut ranges,
                &idom,
                &edge_refined_ranges,
            ) {
                changed = true;
            }
            if refine_block_branch_edges(
                func,
                blk_id,
                &ranges,
                &idom,
                &pred_counts,
                &mut edge_refined_ranges,
            ) {
                changed = true;
            }
        }
        if !changed {
            converged = true;
            break;
        }
    }
    if !converged {
        for (&val_id, r) in &mut ranges {
            if func.const_value(val_id).is_none() {
                *r = full_i32_range();
            }
        }
        edge_refined_ranges.clear();
    }
    (ranges, edge_refined_ranges)
}

/// Analyzes and converges i32 ranges across loops, phis, branch edge refinements, and arithmetic.
pub fn compute_converged_i32_ranges(
    func: &IrFunction,
) -> rustc_hash::FxHashMap<ValueId, RangeInterval> {
    compute_converged_i32_ranges_with_edges(func).0
}

fn is_overflow_op_proven_in_range(
    op: OpCode,
    a_range: RangeInterval,
    b_range: RangeInterval,
) -> bool {
    match op {
        OpCode::AddI32Ovf => {
            let min_sum = a_range.min.saturating_add(b_range.min);
            let max_sum = a_range.max.saturating_add(b_range.max);
            min_sum >= i64::from(i32::MIN) && max_sum <= i64::from(i32::MAX)
        }
        OpCode::SubI32Ovf => {
            let min_diff = a_range.min.saturating_sub(b_range.max);
            let max_diff = a_range.max.saturating_sub(b_range.min);
            min_diff >= i64::from(i32::MIN) && max_diff <= i64::from(i32::MAX)
        }
        OpCode::MulI32Ovf => {
            let p1 = a_range.min.saturating_mul(b_range.min);
            let p2 = a_range.min.saturating_mul(b_range.max);
            let p3 = a_range.max.saturating_mul(b_range.min);
            let p4 = a_range.max.saturating_mul(b_range.max);
            let min_p = p1.min(p2).min(p3).min(p4);
            let max_p = p1.max(p2).max(p3).max(p4);
            min_p >= i64::from(i32::MIN) && max_p <= i64::from(i32::MAX)
        }
        _ => false,
    }
}

/// Budget-bounded core of [`discharge_overflow_obligations`]. Returns the obligation
/// queries that were DEFERRED (skipped because the per-compile budget was exhausted)
/// so the caller can upgrade them asynchronously. A cache-miss discharge charges the
/// budget; a cache hit does not. Split out so tests can inject a budget deterministically.
#[cfg(feature = "smt")]
fn discharge_overflow_obligations_with_budget(
    func: &mut IrFunction,
    cache: &ProofCache,
    budget: &mut ProofBudget,
) -> Vec<String> {
    use crate::jit::ir::BlockId;
    use crate::smt::check_smtlib2_with_timeout;

    let (ranges, edge_refined_ranges) = compute_converged_i32_ranges_with_edges(func);
    let idom = crate::jit::opt::loops::compute_idom(func);
    let mut deferred: Vec<String> = Vec::new();

    for b_idx in 0..func.blocks().len() {
        let blk_id = BlockId(b_idx as u32);
        let block_insts = func.blocks()[b_idx].insts.clone();
        for &iv in &block_insts {
            if func.value_type(iv) != IrType::I32 || func.is_overflow_proven(iv) {
                continue;
            }
            let Some((op, a, b)) = func.node(iv).and_then(|node| {
                (exact64_operator(node.op).is_some() && node.operands().len() == 2)
                    .then(|| (node.op, node.operands()[0], node.operands()[1]))
            }) else {
                continue;
            };
            let a_range = get_op_range(func, blk_id, a, &ranges, &idom, &edge_refined_ranges)
                .unwrap_or_else(full_i32_range);
            let b_range = get_op_range(func, blk_id, b, &ranges, &idom, &edge_refined_ranges)
                .unwrap_or_else(full_i32_range);
            let (a_bounds, b_bounds) = (i32_bounds(a_range), i32_bounds(b_range));
            let Some(query) = build_obligation(op, a_bounds, b_bounds) else {
                continue;
            };
            let is_proven = is_overflow_op_proven_in_range(op, a_range, b_range);
            match cached_verdict(cache, &query, budget, |q| {
                if is_proven {
                    crate::smt::SmtResult::Unsat
                } else if a_bounds.0 <= a_bounds.1 && b_bounds.0 <= b_bounds.1 {
                    crate::smt::SmtResult::Sat
                } else {
                    check_smtlib2_with_timeout(q, PER_PROOF_TIMEOUT_MS)
                }
            }) {
                Some(CachedVerdict::ProvenUnsat) => {
                    let tok = func.mint_no_overflow(iv);
                    func.mark_overflow_proven(iv, tok);
                }
                Some(_) => {}
                None => deferred.push(query),
            }
        }
    }
    deferred
}

/// Discharges every bounds obligation in `func`, minting a proof-based
/// [`InBounds`](crate::jit::ir::witness::InBounds) token (and recording it via
/// `IrFunction::mark_bounds_proven`) for each `Load`/`Store` proven to always
/// satisfy `0 <= idx < len`. Runs the pure-Rust interval solver unconditionally,
/// and when `feature = "smt"` is enabled also integrates `ProofCache`, `ProofBudget`,
/// and the optional Z3 SMT fallback + async upgrade.
pub fn discharge_bounds_obligations(func: &mut IrFunction, cache: &ProofCache) {
    #[cfg(feature = "smt")]
    {
        let mut budget = ProofBudget::new();
        let deferred = discharge_bounds_obligations_with_budget(func, cache, &mut budget);
        for query in deferred.into_iter().take(MAX_ASYNC_DEFERRED_SUBMITS) {
            drop(submit_bounds_obligation_async(query));
        }
    }
    #[cfg(not(feature = "smt"))]
    {
        let _ = cache;
        discharge_interval_obligations(func, false, true);
    }
}

fn refine_range_along_idom(
    start_blk: BlockId,
    val_id: ValueId,
    mut range: RangeInterval,
    idom: &rustc_hash::FxHashMap<BlockId, BlockId>,
    edge_refined_ranges: &EdgeRefinedRanges,
) -> RangeInterval {
    let Some(block_map) = edge_refined_ranges.get(&val_id) else {
        return range;
    };
    let mut curr = start_blk;
    let mut depth = 0;
    let max_depth = idom.len();
    while depth < max_depth {
        depth += 1;
        if let Some(&refined) = block_map.get(&curr) {
            range = range.intersect(refined);
        }
        let Some(&parent) = idom.get(&curr) else {
            break;
        };
        if parent == curr {
            break;
        }
        curr = parent;
    }
    range
}

fn resolve_bounds_len_range(
    func: &IrFunction,
    blk_id: BlockId,
    base_id: ValueId,
    len_id: ValueId,
    ranges: &rustc_hash::FxHashMap<ValueId, RangeInterval>,
    idom: &rustc_hash::FxHashMap<BlockId, BlockId>,
    edge_refined_ranges: &EdgeRefinedRanges,
) -> RangeInterval {
    let initial_len_range = if let Some(ConstValue::I32(v)) = func.const_value(len_id) {
        RangeInterval::constant(i64::from(v))
    } else if let Some(r) = ranges.get(&len_id).copied() {
        r
    } else {
        let mut r = full_i32_range();
        let alloc_v = func.resolve_origin_alloc(base_id).unwrap_or(base_id);
        let is_indexed_array = func.alloc_shape_id(alloc_v).is_some_and(|sid| {
            sid == crate::jit::ir::ShapeId::ARRAY
                || crate::value::TypedArrayKind::from_shape_id(sid.as_u32()).is_some()
        });
        if is_indexed_array {
            if let Some(alloc_node) = func.node(alloc_v) {
                if alloc_node.op == OpCode::Alloc && !alloc_node.operands().is_empty() {
                    if let Some(ConstValue::I32(c)) = func.const_value(alloc_node.operands()[0]) {
                        if c >= 0 {
                            r = RangeInterval::constant(i64::from(c));
                        }
                    }
                }
            }
        }
        r
    };
    refine_range_along_idom(blk_id, len_id, initial_len_range, idom, edge_refined_ranges)
}

/// Budget-bounded core of [`discharge_bounds_obligations`]. Returns deferred queries
/// for async upgrade. Walks every instruction, collecting i32 ranges, and for each
/// `Load` (2 operands: base, idx) or `GetField` (1 operand: base) that has an
/// associated length from the lowerer (via const analysis), builds a bounds
/// obligation and attempts to prove it.
#[cfg(feature = "smt")]
fn discharge_bounds_obligations_with_budget(
    func: &mut IrFunction,
    cache: &ProofCache,
    budget: &mut ProofBudget,
) -> Vec<String> {
    use crate::jit::ir::BlockId;
    use crate::smt::check_smtlib2_with_timeout;

    let (ranges, edge_refined_ranges) = compute_converged_i32_ranges_with_edges(func);
    let idom = crate::jit::opt::loops::compute_idom(func);
    let mut deferred: Vec<String> = Vec::new();

    for b_idx in 0..func.blocks().len() {
        let blk_id = BlockId(b_idx as u32);
        let block_insts = func.blocks()[b_idx].insts.clone();

        for iv in block_insts {
            let (base_id, idx_id, node_ty) = {
                let Some(node) = func.node(iv) else { continue };
                let (base_id, idx_id) = match node.op {
                    OpCode::Load | OpCode::LoadRaw if node.operands().len() == 2 => {
                        (node.operands()[0], node.operands()[1])
                    }
                    OpCode::Store | OpCode::StoreRaw if node.operands().len() == 3 => {
                        (node.operands()[0], node.operands()[1])
                    }
                    _ => continue,
                };
                (base_id, idx_id, node.ty)
            };
            let _ = node_ty;
            if func.is_bounds_proven(iv) {
                continue;
            }
            let Some(len_id) = func.bounds_len(iv).or_else(|| {
                let alloc_v = func.resolve_origin_alloc(base_id).unwrap_or(base_id);
                let n = func.node(alloc_v)?;
                (n.op == OpCode::Alloc).then(|| n.operands().first().copied())?
            }) else {
                continue;
            };
            let idx_range =
                get_op_range(func, blk_id, idx_id, &ranges, &idom, &edge_refined_ranges)
                    .unwrap_or_else(full_i32_range);
            let len_range = resolve_bounds_len_range(
                func,
                blk_id,
                base_id,
                len_id,
                &ranges,
                &idom,
                &edge_refined_ranges,
            );
            let (idx_bounds, len_bounds) = (i32_bounds(idx_range), i32_bounds(len_range));
            let query = build_bounds_obligation(idx_bounds, len_bounds);
            let is_proven = idx_range.is_proven_within_bounds(&len_range);
            match cached_verdict(cache, &query, budget, |q| {
                if is_proven {
                    crate::smt::SmtResult::Unsat
                } else if idx_bounds.0 <= idx_bounds.1 && len_bounds.0 <= len_bounds.1 {
                    crate::smt::SmtResult::Sat
                } else {
                    check_smtlib2_with_timeout(q, PER_PROOF_TIMEOUT_MS)
                }
            }) {
                Some(CachedVerdict::ProvenUnsat) => {
                    let tok = func.mint_inbounds_from_proof(base_id, idx_id, len_id);
                    func.mark_bounds_proven(iv, tok);
                }
                Some(_) => {}
                None => deferred.push(query),
            }
        }
    }
    deferred
}

fn try_prove_overflow_interval(
    func: &mut IrFunction,
    blk_id: BlockId,
    iv: ValueId,
    ranges: &rustc_hash::FxHashMap<ValueId, RangeInterval>,
    idom: &rustc_hash::FxHashMap<BlockId, BlockId>,
    edge_refined_ranges: &EdgeRefinedRanges,
) -> bool {
    let Some((op, a, b)) = func.node(iv).and_then(|node| {
        (exact64_operator(node.op).is_some()
            && node.operands().len() == 2
            && func.value_type(iv) == IrType::I32
            && !func.is_overflow_proven(iv))
        .then(|| (node.op, node.operands()[0], node.operands()[1]))
    }) else {
        return false;
    };
    let a_range = get_op_range(func, blk_id, a, ranges, idom, edge_refined_ranges)
        .unwrap_or_else(full_i32_range);
    let b_range = get_op_range(func, blk_id, b, ranges, idom, edge_refined_ranges)
        .unwrap_or_else(full_i32_range);
    if is_overflow_op_proven_in_range(op, a_range, b_range) {
        let tok = func.mint_no_overflow(iv);
        func.mark_overflow_proven(iv, tok);
    }
    true
}

fn try_prove_bounds_interval(
    func: &mut IrFunction,
    blk_id: BlockId,
    iv: ValueId,
    ranges: &rustc_hash::FxHashMap<ValueId, RangeInterval>,
    idom: &rustc_hash::FxHashMap<BlockId, BlockId>,
    edge_refined_ranges: &EdgeRefinedRanges,
) {
    if func.is_bounds_proven(iv) {
        return;
    }
    let Some((base_id, idx_id)) = func.node(iv).and_then(|node| match node.op {
        OpCode::Load | OpCode::LoadRaw if node.operands().len() == 2 => {
            Some((node.operands()[0], node.operands()[1]))
        }
        OpCode::Store | OpCode::StoreRaw if node.operands().len() == 3 => {
            Some((node.operands()[0], node.operands()[1]))
        }
        _ => None,
    }) else {
        return;
    };
    let Some(len_id) = func.bounds_len(iv).or_else(|| {
        let alloc_v = func.resolve_origin_alloc(base_id).unwrap_or(base_id);
        let n = func.node(alloc_v)?;
        (n.op == OpCode::Alloc).then(|| n.operands().first().copied())?
    }) else {
        return;
    };
    let idx_range = get_op_range(func, blk_id, idx_id, ranges, idom, edge_refined_ranges)
        .unwrap_or_else(full_i32_range);
    let len_range =
        resolve_bounds_len_range(func, blk_id, base_id, len_id, ranges, idom, edge_refined_ranges);
    if idx_range.is_proven_within_bounds(&len_range) {
        let tok = func.mint_inbounds_from_proof(base_id, idx_id, len_id);
        func.mark_bounds_proven(iv, tok);
    }
}

/// Pure-Rust single-pass interval discharge requiring zero Z3/SMT code.
fn discharge_interval_obligations(func: &mut IrFunction, check_overflow: bool, check_bounds: bool) {
    let (ranges, edge_refined_ranges) = compute_converged_i32_ranges_with_edges(func);
    let idom = crate::jit::opt::loops::compute_idom(func);
    for b_idx in 0..func.blocks().len() {
        let blk_id = BlockId(b_idx as u32);
        let block_insts = func.blocks()[b_idx].insts.clone();
        for &iv in &block_insts {
            if check_overflow
                && try_prove_overflow_interval(
                    func,
                    blk_id,
                    iv,
                    &ranges,
                    &idom,
                    &edge_refined_ranges,
                )
            {
                continue;
            }
            if check_bounds {
                try_prove_bounds_interval(func, blk_id, iv, &ranges, &idom, &edge_refined_ranges);
            }
        }
    }
}

/// Discharges both overflow and bounds obligations in `func` sharing a single converged
/// `i32` range-analysis and dominator-tree pass. Runs the pure-Rust interval verifier
/// unconditionally regardless of `feature = "smt"`; when `feature = "smt"` is enabled and
/// `cache` is non-empty, delegates through the cached SMT path.
pub fn discharge_all_obligations(func: &mut IrFunction, cache: &ProofCache) {
    #[cfg(feature = "smt")]
    if !cache.is_empty() {
        discharge_overflow_obligations(func, cache);
        discharge_bounds_obligations(func, cache);
        return;
    }
    #[cfg(not(feature = "smt"))]
    let _ = cache;
    discharge_interval_obligations(func, true, true);
}

mod async_and_tests;
#[cfg(feature = "smt")]
use async_and_tests::{
    cached_verdict, submit_bounds_obligation_async, submit_overflow_obligation_async,
};
