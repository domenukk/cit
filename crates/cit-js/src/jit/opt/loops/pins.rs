//! Loop-invariant heap base and element slot pinning analysis.

use super::*;

/// A loop-invariant array base whose base pointer and slots pointer can be
/// materialized ONCE before the loop and reused across every iteration.
///
/// The backend keeps all per-iteration bounds / tag / overflow guards exactly as
/// before; only the redundant `base` and `slots` pointer *reloads* are collapsed.
#[derive(Debug, Clone)]
pub struct InvariantBasePin {
    /// The out-of-loop origin value whose base+slots pointers are materialized
    /// in the pre-header. It has a stack slot valid at the pre-header.
    pub origin: ValueId,
    /// Every loop-local SSA value (block parameters and the origin itself) that
    /// aliases the same runtime array pointer. A memory op whose base operand is
    /// in this set uses the pinned registers.
    pub aliases: HashSet<ValueId>,
    /// The pre-header block: the pin is materialized at the end of its
    /// instruction list, before its terminator.
    pub preheader: BlockId,
    /// The loop body blocks: the pin is live (usable) exactly in these blocks.
    pub loop_blocks: HashSet<BlockId>,
    /// Number of element memory ops in the loop that use this base (benefit).
    pub use_count: usize,
    /// Loop nesting depth of the owning loop (0 = outermost). Deeper loops
    /// execute more often, so their pins are prioritized for scarce registers.
    pub depth: usize,
}

/// Whether `op` addresses an array via `operands()[0]` as a base pointer.
pub(super) fn is_base_indexed_mem_op(op: OpCode) -> bool {
    matches!(
        op,
        OpCode::Load
            | OpCode::LoadRaw
            | OpCode::Store
            | OpCode::StoreRaw
            | OpCode::GetField
            | OpCode::SetField
    )
}

pub(super) fn loop_contains_may_gc(func: &IrFunction, loop_blocks: &HashSet<BlockId>) -> bool {
    loop_blocks.iter().any(|&b_id| {
        func.block(b_id)
            .insts()
            .iter()
            .filter_map(|&inst| func.node(inst))
            .any(|node| effect_of(node.op) == Effect::MayGC)
    })
}

pub(super) fn resolve_loop_origin_dominating_preheader(
    val: ValueId,
    pre_header: BlockId,
    loop_blocks: &HashSet<BlockId>,
    origins: &HashMap<ValueId, ValueId>,
    def_block: &HashMap<ValueId, BlockId>,
    idom: &FxHashMap<BlockId, BlockId>,
) -> Option<ValueId> {
    let origin = origins.get(&val).copied().or_else(|| match def_block.get(&val) {
        Some(b) if !loop_blocks.contains(b) => Some(val),
        _ => None,
    })?;
    let &origin_def = def_block.get(&origin)?;
    if loop_blocks.contains(&origin_def) || !dominates(origin_def, pre_header, idom) {
        return None;
    }
    Some(origin)
}

/// Analyzes `func` and returns the set of loop-invariant array bases whose
/// base+slots pointer loads are safe to hoist into a pre-header (R1).
///
/// A base qualifies only if ALL of the following hold (fail-closed otherwise):
/// * its loop has a unique out-of-loop pre-header;
/// * the loop contains NO `MayGC` operation, so no garbage collection can
///   relocate the object and no growth can reallocate its slots mid-loop —
///   the cached pointers therefore stay valid across every back-edge;
/// * the base is provably loop-invariant (defined outside the loop, or a phi
///   that collapses to a single out-of-loop origin);
/// * the origin's definition dominates the pre-header, so its stack slot is live
///   where the pin is materialized.
#[must_use]
pub fn analyze_invariant_base_pins(func: &IrFunction) -> Vec<InvariantBasePin> {
    if func.blocks().len() < 2 {
        return Vec::new();
    }
    let idom = compute_idom(func);
    let loops = find_natural_loops(func, &idom);
    let def_block = build_def_blocks(func);

    let mut pins: Vec<InvariantBasePin> = Vec::new();

    for lp in &loops {
        let Some(pre_header) = unique_out_of_loop_pred(func, lp.header, &lp.blocks) else {
            continue;
        };
        // Fail-closed GC/realloc gate: any potential safepoint in the loop means
        // a cached raw pointer could be relocated, so we do not pin here.
        if loop_contains_may_gc(func, &lp.blocks) {
            continue;
        }

        let origins = invariant_param_origins(func, lp.header, pre_header, &lp.blocks, &def_block);

        // depth = number of OTHER loops that strictly contain this loop's header.
        let depth = loops
            .iter()
            .filter(|other| {
                other.header != lp.header
                    && other.blocks.contains(&lp.header)
                    && other.blocks.len() > lp.blocks.len()
            })
            .count();

        // Aggregate per-origin: alias set and use count.
        struct Agg {
            aliases: HashSet<ValueId>,
            use_count: usize,
        }
        let mut by_origin: HashMap<ValueId, Agg> = HashMap::new();

        let latches: Vec<BlockId> = lp
            .blocks
            .iter()
            .copied()
            .filter(|&b_id| match &func.block(b_id).term {
                Terminator::Jump { target, .. } => *target == lp.header,
                Terminator::Brif { then_block, else_block, .. } => {
                    *then_block == lp.header || *else_block == lp.header
                }
                _ => false,
            })
            .collect();
        let block_dom_all_latches = |b_id: BlockId| -> bool {
            !latches.is_empty() && latches.iter().all(|&l| dominates(b_id, l, &idom))
        };

        for &b_id in &lp.blocks {
            if !block_dom_all_latches(b_id) {
                continue;
            }
            for &inst in func.block(b_id).insts() {
                let Some(node) = func.node(inst) else {
                    continue;
                };
                if !is_base_indexed_mem_op(node.op) {
                    continue;
                }
                let base = node.operands()[0];
                // The origin must be a real (slotted) value defined outside the
                // loop and dominating the pre-header. Constants (no def block)
                // are not array pointers and are skipped.
                let Some(origin) = resolve_loop_origin_dominating_preheader(
                    base, pre_header, &lp.blocks, &origins, &def_block, &idom,
                ) else {
                    continue;
                };
                if func.node(origin).is_some_and(|n| {
                    matches!(
                        n.op,
                        OpCode::ConstNull
                            | OpCode::ConstUndefined
                            | OpCode::ConstI32
                            | OpCode::ConstF64
                    )
                }) || !matches!(func.value_type(origin), IrType::Val | IrType::Ptr(_))
                {
                    continue;
                }
                // Never speculatively dereference an unvalidated/possibly-null base in the preheader
                // when the access block is not the unconditionally-executed loop header.
                if b_id != lp.header && !func.is_value_non_null_proven(origin) {
                    continue;
                }
                let entry = by_origin
                    .entry(origin)
                    .or_insert_with(|| Agg { aliases: HashSet::new(), use_count: 0 });
                entry.aliases.insert(base);
                entry.aliases.insert(origin);
                entry.use_count += 1;
            }
        }

        for (origin, agg) in by_origin {
            pins.push(InvariantBasePin {
                origin,
                aliases: agg.aliases,
                preheader: pre_header,
                loop_blocks: lp.blocks.clone(),
                use_count: agg.use_count,
                depth,
            });
        }
    }

    pins
}

/// An invariant indexed array access `base[idx]` whose address calculation is hoisted to a loop preheader.
#[derive(Debug, Clone)]
pub struct InvariantElemPin {
    pub preheader: BlockId,
    pub base_origin: ValueId,
    pub idx_origin: ValueId,
    pub pairs: Vec<(ValueId, ValueId)>,
}

/// Analyzes `func` and returns the set of loop-invariant `(base, idx)` element accesses
/// whose address calculations `slots_ptr + (idx << 4)` are safe to hoist into a loop pre-header.
#[must_use]
pub fn analyze_invariant_elem_pins(func: &IrFunction) -> Vec<InvariantElemPin> {
    if func.blocks().len() < 2 {
        return Vec::new();
    }
    let idom = compute_idom(func);
    let loops = find_natural_loops(func, &idom);
    let def_block = build_def_blocks(func);

    let mut pins: Vec<InvariantElemPin> = Vec::new();

    for lp in &loops {
        let Some(pre_header) = unique_out_of_loop_pred(func, lp.header, &lp.blocks) else {
            continue;
        };
        if loop_contains_may_gc(func, &lp.blocks) {
            continue;
        }

        let origins = invariant_param_origins(func, lp.header, pre_header, &lp.blocks, &def_block);
        let mut pairs_by_origin: HashMap<(ValueId, ValueId), Vec<(ValueId, ValueId)>> =
            HashMap::new();

        let latches: Vec<BlockId> = lp
            .blocks
            .iter()
            .copied()
            .filter(|&b_id| match &func.block(b_id).term {
                Terminator::Jump { target, .. } => *target == lp.header,
                Terminator::Brif { then_block, else_block, .. } => {
                    *then_block == lp.header || *else_block == lp.header
                }
                _ => false,
            })
            .collect();
        let block_dom_all_latches = |b_id: BlockId| -> bool {
            !latches.is_empty() && latches.iter().all(|&l| dominates(b_id, l, &idom))
        };

        for &b_id in &lp.blocks {
            if !block_dom_all_latches(b_id) {
                continue;
            }
            for &inst in func.block(b_id).insts() {
                let Some(node) = func.node(inst) else {
                    continue;
                };
                if !matches!(
                    node.op,
                    OpCode::Load | OpCode::Store | OpCode::LoadRaw | OpCode::StoreRaw
                ) || node.operands().len() < 2
                {
                    continue;
                }
                let base = node.operands()[0];
                let idx = node.operands()[1];

                if matches!(func.const_value(idx), Some(ConstValue::I32(c)) if c >= 0) {
                    continue;
                }

                let (Some(base_origin), Some(idx_origin)) = (
                    resolve_loop_origin_dominating_preheader(
                        base, pre_header, &lp.blocks, &origins, &def_block, &idom,
                    ),
                    resolve_loop_origin_dominating_preheader(
                        idx, pre_header, &lp.blocks, &origins, &def_block, &idom,
                    ),
                ) else {
                    continue;
                };
                if func.node(base_origin).is_some_and(|n| {
                    matches!(
                        n.op,
                        OpCode::ConstNull
                            | OpCode::ConstUndefined
                            | OpCode::ConstI32
                            | OpCode::ConstF64
                    )
                }) || !matches!(func.value_type(base_origin), IrType::Val | IrType::Ptr(_))
                    || func.value_type(idx_origin) != IrType::I32
                {
                    continue;
                }
                if b_id != lp.header && !func.is_value_non_null_proven(base_origin) {
                    continue;
                }

                pairs_by_origin.entry((base_origin, idx_origin)).or_default().push((base, idx));
            }
        }

        for ((base_origin, idx_origin), mut pairs) in pairs_by_origin {
            pairs.push((base_origin, idx_origin));
            pairs.sort_unstable_by_key(|&(b, i)| (b.0, i.0));
            pairs.dedup();
            pins.push(InvariantElemPin { preheader: pre_header, base_origin, idx_origin, pairs });
        }
    }

    pins
}
