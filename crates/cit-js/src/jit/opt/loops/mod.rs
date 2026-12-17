//! Natural-loop analysis for backend loop-invariant pointer forwarding and loop optimizations.
//!
//! Provides:
//! 1. Read-only loop-invariant base analysis (`analyze_invariant_base_pins`) for Tier-1 Copy-and-Patch backends.
//! 2. Basic and derived induction variable analysis (`analyze_loop_induction_variables`).
//! 3. Constant-trip loop unrolling (`run_loop_unroll`) for high-level IR optimization in Tier-2 Cranelift.

use crate::jit::ir::{
    effect_of, BlockId, ConstValue, Effect, IrFunction, IrType, OpCode, Terminator, ValueId,
};
use rustc_hash::FxHashMap;
use std::collections::{HashMap, HashSet};

/// Computes the immediate-dominator map of `func`'s CFG via the iterative RPO
/// data-flow algorithm (Cooper/Harvey/Kennedy) with inline successors and flat
/// RPO-indexed arrays. The entry block is its own immediate dominator.
#[must_use]
pub fn compute_idom(func: &IrFunction) -> FxHashMap<BlockId, BlockId> {
    let blocks = func.blocks();
    let num_blocks = blocks.len();
    if num_blocks == 0 {
        return FxHashMap::default();
    }
    let entry_idx = func.entry().0 as usize;
    if entry_idx >= num_blocks {
        return FxHashMap::default();
    }

    // Iterative DFS to compute reverse postorder (RPO) over reachable blocks.
    let mut visited = vec![false; num_blocks];
    let mut postorder = Vec::with_capacity(num_blocks);
    let mut stack: Vec<(usize, u8)> = Vec::with_capacity(num_blocks);
    visited[entry_idx] = true;
    stack.push((entry_idx, 0));
    while let Some((u, step)) = stack.last_mut() {
        let u_idx = *u;
        let next_succ = match (&blocks[u_idx].term, *step) {
            (Terminator::Jump { target, .. }, 0) => Some(target.0 as usize),
            (Terminator::Brif { then_block, .. }, 0) => Some(then_block.0 as usize),
            (Terminator::Brif { else_block, .. }, 1) => Some(else_block.0 as usize),
            _ => None,
        };
        if let Some(v) = next_succ {
            *step += 1;
            if v < num_blocks && !visited[v] {
                visited[v] = true;
                stack.push((v, 0));
            }
        } else {
            postorder.push(u_idx);
            stack.pop();
        }
    }
    postorder.reverse();
    let rpo = postorder;
    let rpo_len = rpo.len();

    let mut rpo_num = vec![u32::MAX; num_blocks];
    for (r_idx, &blk_idx) in rpo.iter().enumerate() {
        rpo_num[blk_idx] = r_idx as u32;
    }

    // Collect reachable predecessors indexed by RPO number.
    let mut preds_rpo: Vec<Vec<u32>> = vec![Vec::new(); rpo_len];
    for (r_idx, &blk_idx) in rpo.iter().enumerate() {
        let u_rpo = r_idx as u32;
        match &blocks[blk_idx].term {
            Terminator::Jump { target, .. } => {
                let t = target.0 as usize;
                if t < num_blocks && rpo_num[t] != u32::MAX {
                    preds_rpo[rpo_num[t] as usize].push(u_rpo);
                }
            }
            Terminator::Brif { then_block, else_block, .. } => {
                let t1 = then_block.0 as usize;
                if t1 < num_blocks && rpo_num[t1] != u32::MAX {
                    preds_rpo[rpo_num[t1] as usize].push(u_rpo);
                }
                let t2 = else_block.0 as usize;
                if t2 < num_blocks && rpo_num[t2] != u32::MAX {
                    preds_rpo[rpo_num[t2] as usize].push(u_rpo);
                }
            }
            Terminator::Return { .. } | Terminator::EntryBail { .. } => {}
        }
    }

    let mut idom_rpo = vec![u32::MAX; rpo_len];
    idom_rpo[0] = 0;

    let mut changed = true;
    while changed {
        changed = false;
        for b_rpo in 1..rpo_len {
            let mut new_idom = u32::MAX;
            for &p_rpo in &preds_rpo[b_rpo] {
                if idom_rpo[p_rpo as usize] != u32::MAX {
                    new_idom = if new_idom == u32::MAX {
                        p_rpo
                    } else {
                        intersect_rpo(new_idom, p_rpo, &idom_rpo)
                    };
                }
            }
            if new_idom != u32::MAX && idom_rpo[b_rpo] != new_idom {
                idom_rpo[b_rpo] = new_idom;
                changed = true;
            }
        }
    }

    let mut idom: FxHashMap<BlockId, BlockId> =
        FxHashMap::with_capacity_and_hasher(rpo_len, Default::default());
    for (r_idx, &blk_idx) in rpo.iter().enumerate() {
        let dom_rpo = idom_rpo[r_idx];
        if dom_rpo != u32::MAX {
            idom.insert(BlockId(blk_idx as u32), BlockId(rpo[dom_rpo as usize] as u32));
        }
    }
    idom
}

#[inline]
fn intersect_rpo(mut b1: u32, mut b2: u32, idom_rpo: &[u32]) -> u32 {
    while b1 != b2 {
        while b1 > b2 {
            b1 = idom_rpo[b1 as usize];
        }
        while b2 > b1 {
            b2 = idom_rpo[b2 as usize];
        }
    }
    b1
}

/// Returns `true` iff block `a` dominates block `b` (every path from entry to
/// `b` passes through `a`). A block dominates itself.
#[must_use]
pub fn dominates(a: BlockId, b: BlockId, idom: &FxHashMap<BlockId, BlockId>) -> bool {
    let mut curr = b;
    let mut depth = 0;
    let max_depth = idom.len();
    while depth < max_depth {
        depth += 1;
        if curr == a {
            return true;
        }
        let parent = match idom.get(&curr) {
            Some(&p) => p,
            None => return false,
        };
        if parent == curr {
            return false;
        }
        curr = parent;
    }
    false
}

/// A natural loop: its header block and the full set of blocks in its body
/// (including the header and every latch).
#[derive(Debug, Clone)]
pub struct NaturalLoop {
    /// The single-entry loop header (dominates every block in `blocks`).
    pub header: BlockId,
    /// The complete set of blocks that make up the loop body.
    pub blocks: HashSet<BlockId>,
}

/// Identifies every natural loop in `func` from its back-edges (an edge `u -> v`
/// where `v` dominates `u`). Loops sharing a header are merged. The result is
/// sorted by body size ascending, so inner (smaller) loops precede the outer
/// loops that contain them.
#[must_use]
pub fn find_natural_loops(
    func: &IrFunction,
    idom: &FxHashMap<BlockId, BlockId>,
) -> Vec<NaturalLoop> {
    let num_blocks = func.blocks().len();
    let mut preds: Vec<Vec<BlockId>> = vec![Vec::new(); num_blocks];
    let mut succs: Vec<Vec<BlockId>> = vec![Vec::new(); num_blocks];
    for (i, b) in func.blocks().iter().enumerate() {
        let u = BlockId(i as u32);
        match &b.term {
            Terminator::Jump { target, .. } => {
                if (target.0 as usize) < num_blocks {
                    succs[i].push(*target);
                    preds[target.0 as usize].push(u);
                }
            }
            Terminator::Brif { then_block, else_block, .. } => {
                if (then_block.0 as usize) < num_blocks {
                    succs[i].push(*then_block);
                    preds[then_block.0 as usize].push(u);
                }
                if (else_block.0 as usize) < num_blocks {
                    succs[i].push(*else_block);
                    preds[else_block.0 as usize].push(u);
                }
            }
            _ => {}
        }
    }

    let mut loops_by_header: HashMap<BlockId, HashSet<BlockId>> = HashMap::new();

    for (i, succs_i) in succs.iter().enumerate() {
        let u = BlockId(i as u32);
        for &v in succs_i {
            if dominates(v, u, idom) {
                // Back-edge u -> v; v is the header. Collect the natural loop by
                // walking predecessors of u up to (but not past) the header.
                let mut body = HashSet::new();
                body.insert(v);
                body.insert(u);
                let mut stack = vec![u];
                while let Some(w) = stack.pop() {
                    if (w.0 as usize) < num_blocks {
                        for &pred_id in &preds[w.0 as usize] {
                            if dominates(v, pred_id, idom) && body.insert(pred_id) {
                                stack.push(pred_id);
                            }
                        }
                    }
                }
                loops_by_header.entry(v).or_default().extend(body);
            }
        }
    }

    let mut result: Vec<NaturalLoop> = loops_by_header
        .into_iter()
        .map(|(header, blocks)| NaturalLoop { header, blocks })
        .collect();
    result.sort_by_key(|l| l.blocks.len());
    result
}

/// The unique predecessor of `header` that lies OUTSIDE the loop, if there is
/// exactly one. This is the natural pre-header: a block that always executes
/// before the loop is entered and never re-executes across the back-edge. When
/// the loop has zero or several out-of-loop entries, returns `None` (fail-closed:
/// the backend keeps its per-iteration reload).
fn unique_out_of_loop_pred(
    func: &IrFunction,
    header: BlockId,
    loop_blocks: &HashSet<BlockId>,
) -> Option<BlockId> {
    let num_blocks = func.blocks().len();
    let mut outside_preds = Vec::new();
    for i in 0..num_blocks {
        let b_id = BlockId(i as u32);
        if loop_blocks.contains(&b_id) {
            continue;
        }
        let b = func.block(b_id);
        let has_edge = match &b.term {
            Terminator::Jump { target, .. } => *target == header,
            Terminator::Brif { then_block, else_block, .. } => {
                *then_block == header || *else_block == header
            }
            _ => false,
        };
        if has_edge {
            outside_preds.push(b_id);
        }
    }
    match outside_preds.as_slice() {
        [only] => Some(*only),
        _ => None,
    }
}

/// Maps each SSA value to the block that defines it (a block parameter is defined
/// by its owning block; an instruction result by the block that holds it).
/// Constants have no definition site and are absent from the map.
fn build_def_blocks(func: &IrFunction) -> HashMap<ValueId, BlockId> {
    let mut def_block = HashMap::new();
    for (i, block) in func.blocks().iter().enumerate() {
        let b_id = BlockId(i as u32);
        for &p in &block.params {
            def_block.insert(p, b_id);
        }
        for &inst in block.insts() {
            def_block.insert(inst, b_id);
        }
    }
    def_block
}

/// For a single loop, records for every incoming edge into a loop-block
/// parameter the `(predecessor, argument)` pair, plus the initial value each
/// header parameter receives from the pre-header.
struct ParamEdges {
    incoming: HashMap<ValueId, Vec<(BlockId, ValueId)>>,
    pre_header_init: HashMap<ValueId, ValueId>,
}

fn collect_param_edges(
    func: &IrFunction,
    header: BlockId,
    pre_header: BlockId,
    loop_blocks: &HashSet<BlockId>,
) -> ParamEdges {
    let num_blocks = func.blocks().len();
    let mut incoming: HashMap<ValueId, Vec<(BlockId, ValueId)>> = HashMap::new();
    let mut pre_header_init: HashMap<ValueId, ValueId> = HashMap::new();

    for i in 0..num_blocks {
        let pred_id = BlockId(i as u32);
        let pred_block = func.block(pred_id);
        let edges: Vec<(BlockId, &[ValueId])> = match &pred_block.term {
            Terminator::Jump { target, args } => vec![(*target, args.as_slice())],
            Terminator::Brif { then_block, then_args, else_block, else_args, .. } => {
                vec![(*then_block, then_args.as_slice()), (*else_block, else_args.as_slice())]
            }
            Terminator::Return { .. } | Terminator::EntryBail { .. } => Vec::new(),
        };
        for (target, args) in edges {
            if !loop_blocks.contains(&target) {
                continue;
            }
            for (idx, &p) in func.block(target).params.iter().enumerate() {
                if let Some(&arg) = args.get(idx) {
                    incoming.entry(p).or_default().push((pred_id, arg));
                    if pred_id == pre_header && target == header {
                        pre_header_init.insert(p, arg);
                    }
                }
            }
        }
    }

    ParamEdges { incoming, pre_header_init }
}

// `val` collapses to `origin` if, following phi edges, every reachable
// value is `origin`, a constant equal to `origin`, `target_p` itself
// (self-reference on the back-edge), or an already-proven invariant that
// maps to `origin`. All fields except `val`/`visited` are constant across
// the recursion, so they are bundled here to keep the recursive call small.
struct CollapseCtx<'a> {
    func: &'a IrFunction,
    loop_blocks: &'a HashSet<BlockId>,
    known: &'a HashMap<ValueId, ValueId>,
    incoming: &'a HashMap<ValueId, Vec<(BlockId, ValueId)>>,
    target_p: ValueId,
    origin: ValueId,
}

/// True if `arg` on an out-of-loop edge already equals the origin (directly,
/// via a proven invariant, or as an equal constant).
fn out_of_loop_arg_matches(
    func: &IrFunction,
    known: &HashMap<ValueId, ValueId>,
    arg: ValueId,
    origin: ValueId,
) -> bool {
    arg == origin
        || known.get(&arg) == Some(&origin)
        || matches!(
            (func.const_value(arg), func.const_value(origin)),
            (Some(a), Some(b)) if a == b
        )
}

fn collapses_to(ctx: &CollapseCtx, val: ValueId, visited: &mut HashSet<ValueId>) -> bool {
    if val == ctx.target_p || val == ctx.origin {
        return true;
    }
    if let Some(&inv) = ctx.known.get(&val) {
        return inv == ctx.origin;
    }
    if let (Some(c1), Some(c2)) = (ctx.func.const_value(val), ctx.func.const_value(ctx.origin)) {
        return c1 == c2;
    }
    if !visited.insert(val) {
        return true;
    }
    match ctx.incoming.get(&val) {
        Some(edges) => edges.iter().all(|&(pred_id, arg)| {
            if ctx.loop_blocks.contains(&pred_id) {
                collapses_to(ctx, arg, visited)
            } else {
                out_of_loop_arg_matches(ctx.func, ctx.known, arg, ctx.origin)
            }
        }),
        None => false,
    }
}

fn propagate_non_header_param_origins(
    func: &IrFunction,
    header: BlockId,
    loop_blocks: &HashSet<BlockId>,
    def_block: &HashMap<ValueId, BlockId>,
    incoming_map: &HashMap<ValueId, Vec<(BlockId, ValueId)>>,
    known: &mut HashMap<ValueId, ValueId>,
) {
    let mut changed_prop = true;
    while changed_prop {
        changed_prop = false;
        for &b_id in loop_blocks {
            if b_id == header {
                continue;
            }
            for &p in &func.block(b_id).params {
                if known.contains_key(&p) {
                    continue;
                }
                let Some(incoming) = incoming_map.get(&p) else {
                    continue;
                };
                let mut origin: Option<ValueId> = None;
                let mut all_match = true;
                for &(_, arg) in incoming {
                    let arg_origin = known.get(&arg).copied().or_else(|| {
                        // A value defined outside the loop is its own origin.
                        match def_block.get(&arg) {
                            Some(b) if !loop_blocks.contains(b) => Some(arg),
                            _ => None,
                        }
                    });
                    match arg_origin {
                        Some(o) => match origin {
                            None => origin = Some(o),
                            Some(existing) if existing == o => {}
                            Some(_) => {
                                all_match = false;
                                break;
                            }
                        },
                        None => {
                            all_match = false;
                            break;
                        }
                    }
                }
                if all_match {
                    if let Some(o) = origin {
                        known.insert(p, o);
                        changed_prop = true;
                    }
                }
            }
        }
    }
}

/// Computes, for one loop, a map from each loop parameter that is provably
/// loop-invariant to the single out-of-loop value it always equals (its
/// "origin"). A parameter is invariant when, tracing back through the phi
/// network, every value it can take on every edge collapses to that one origin.
///
/// Ported from the Tier-2 LICM invariance analysis, but kept read-only and
/// scoped so both backends can reuse it.
fn invariant_param_origins(
    func: &IrFunction,
    header: BlockId,
    pre_header: BlockId,
    loop_blocks: &HashSet<BlockId>,
    def_block: &HashMap<ValueId, BlockId>,
) -> HashMap<ValueId, ValueId> {
    let mut known: HashMap<ValueId, ValueId> = HashMap::new();
    let header_params = &func.block(header).params;
    if header_params.is_empty() {
        return known;
    }

    let edges = collect_param_edges(func, header, pre_header, loop_blocks);

    let mut changed = true;
    while changed {
        changed = false;
        for &p in header_params {
            if known.contains_key(&p) {
                continue;
            }
            let Some(&origin) = edges.pre_header_init.get(&p) else {
                continue;
            };
            // The origin must be defined outside the loop to be materializable
            // in the pre-header (a constant has no pointer slot and is rejected
            // later by the base collector).
            if def_block.get(&origin).is_some_and(|b| loop_blocks.contains(b)) {
                continue;
            }
            let Some(incoming) = edges.incoming.get(&p) else {
                continue;
            };
            let all_ok = incoming.iter().all(|&(pred_id, arg)| {
                if loop_blocks.contains(&pred_id) {
                    let ctx = CollapseCtx {
                        func,
                        loop_blocks,
                        known: &known,
                        incoming: &edges.incoming,
                        target_p: p,
                        origin,
                    };
                    let mut visited = HashSet::new();
                    collapses_to(&ctx, arg, &mut visited)
                } else {
                    out_of_loop_arg_matches(func, &known, arg, origin)
                }
            });
            if all_ok {
                known.insert(p, origin);
                changed = true;
            }
        }
    }

    // Propagate invariance from header params to non-header loop params that
    // simply forward an already-proven invariant on every edge.
    propagate_non_header_param_origins(
        func,
        header,
        loop_blocks,
        def_block,
        &edges.incoming,
        &mut known,
    );

    known
}

mod pins;
pub use pins::{
    analyze_invariant_base_pins, analyze_invariant_elem_pins, InvariantBasePin, InvariantElemPin,
};

/// A basic or derived induction variable for a natural loop.
#[derive(Debug, Clone)]
pub struct LoopInductionVariable {
    /// The header block parameter representing the induction variable.
    pub param: ValueId,
    /// The 0-based index of this parameter in the loop header's parameter list.
    pub param_idx: usize,
    /// The initial value passed from the pre-header.
    pub init_val: ValueId,
    /// The constant step added on each back-edge.
    pub step: i32,
    /// The limit value the induction variable is compared against at the loop exit/continue branch.
    pub limit_val: ValueId,
    /// The comparison operator in the loop header condition (`CmpLtI32`, `CmpLeI32`, etc.).
    pub cmp_op: OpCode,
    /// Linear multiplier relative to the base condition IV (1 for BIVs).
    pub scale: i32,
    /// Linear constant offset relative to the base condition IV (0 for BIVs).
    pub offset: i32,
    /// True if this IV was inferred from a sibling BIV step rather than tested in `header`'s exit branch.
    pub is_derived: bool,
}

/// Traces a loop-local value back to the header parameter it originated from,
/// along with any constant offset added to it: returns `(origin_header_param, offset)`.
#[must_use]
pub fn resolve_loop_param_alias(
    func: &IrFunction,
    header: BlockId,
    loop_blocks: &HashSet<BlockId>,
    val: ValueId,
) -> Option<(ValueId, i32)> {
    let header_params: HashSet<ValueId> = func.block(header).params.iter().copied().collect();
    let mut in_progress = HashSet::new();
    let mut memo = HashMap::new();
    resolve_loop_param_alias_helper(
        func,
        header,
        loop_blocks,
        &header_params,
        val,
        &mut in_progress,
        &mut memo,
    )
}

fn collect_in_loop_edges_to_block<'a>(
    func: &'a IrFunction,
    loop_blocks: &HashSet<BlockId>,
    target_b: BlockId,
) -> Vec<&'a [ValueId]> {
    let mut all_edges = Vec::new();
    for bi in 0..func.blocks().len() {
        let pred_id = BlockId(bi as u32);
        if !loop_blocks.contains(&pred_id) {
            continue;
        }
        match &func.block(pred_id).term {
            Terminator::Jump { target, args } if *target == target_b => {
                all_edges.push(args.as_slice());
            }
            Terminator::Brif { then_block, then_args, else_block, else_args, .. } => {
                if *then_block == target_b {
                    all_edges.push(then_args.as_slice());
                }
                if *else_block == target_b {
                    all_edges.push(else_args.as_slice());
                }
            }
            _ => {}
        }
    }
    all_edges
}

fn resolve_loop_param_block_arg(
    func: &IrFunction,
    header: BlockId,
    loop_blocks: &HashSet<BlockId>,
    header_params: &HashSet<ValueId>,
    curr: ValueId,
    in_progress: &mut HashSet<ValueId>,
    memo: &mut HashMap<ValueId, Option<(ValueId, i32)>>,
) -> Option<(ValueId, i32)> {
    for &b_id in loop_blocks {
        if b_id == header {
            continue;
        }
        let block = func.block(b_id);
        let Some(pidx) = block.params.iter().position(|&p| p == curr) else {
            continue;
        };
        let mut incoming_res: Option<(ValueId, i32)> = None;
        let mut edge_count = 0;
        for args in collect_in_loop_edges_to_block(func, loop_blocks, b_id) {
            let &arg = args.get(pidx)?;
            edge_count += 1;
            if arg == curr {
                continue;
            }
            let arg_res = resolve_loop_param_alias_helper(
                func,
                header,
                loop_blocks,
                header_params,
                arg,
                in_progress,
                memo,
            )?;
            match incoming_res {
                None => incoming_res = Some(arg_res),
                Some(prev) if prev == arg_res => {}
                _ => return None,
            }
        }
        return if edge_count > 0 { incoming_res } else { None };
    }
    None
}

fn resolve_loop_param_alias_helper(
    func: &IrFunction,
    header: BlockId,
    loop_blocks: &HashSet<BlockId>,
    header_params: &HashSet<ValueId>,
    curr: ValueId,
    in_progress: &mut HashSet<ValueId>,
    memo: &mut HashMap<ValueId, Option<(ValueId, i32)>>,
) -> Option<(ValueId, i32)> {
    if header_params.contains(&curr) {
        return Some((curr, 0));
    }
    if let Some(&cached) = memo.get(&curr) {
        return cached;
    }
    if !in_progress.insert(curr) {
        return None;
    }

    let mut res = None;
    if let Some(node) = func.node(curr) {
        match node.op {
            OpCode::AddI32 | OpCode::AddI32Ovf => {
                let ops = node.operands();
                if ops.len() == 2 {
                    if let Some(crate::jit::ir::ConstValue::I32(c)) = func.const_value(ops[1]) {
                        res = resolve_loop_param_alias_helper(
                            func,
                            header,
                            loop_blocks,
                            header_params,
                            ops[0],
                            in_progress,
                            memo,
                        )
                        .map(|(p, off)| (p, off.wrapping_add(c)));
                    } else if let Some(crate::jit::ir::ConstValue::I32(c)) =
                        func.const_value(ops[0])
                    {
                        res = resolve_loop_param_alias_helper(
                            func,
                            header,
                            loop_blocks,
                            header_params,
                            ops[1],
                            in_progress,
                            memo,
                        )
                        .map(|(p, off)| (p, off.wrapping_add(c)));
                    }
                }
            }
            OpCode::SubI32 | OpCode::SubI32Ovf => {
                let ops = node.operands();
                if ops.len() == 2 {
                    if let Some(crate::jit::ir::ConstValue::I32(c)) = func.const_value(ops[1]) {
                        res = resolve_loop_param_alias_helper(
                            func,
                            header,
                            loop_blocks,
                            header_params,
                            ops[0],
                            in_progress,
                            memo,
                        )
                        .map(|(p, off)| (p, off.wrapping_sub(c)));
                    }
                }
            }
            _ => {}
        }
    }

    if res.is_none() {
        res = resolve_loop_param_block_arg(
            func,
            header,
            loop_blocks,
            header_params,
            curr,
            in_progress,
            memo,
        );
    }

    in_progress.remove(&curr);
    memo.insert(curr, res);
    res
}

/// Traces a loop-local value back to the header parameter it originated from,
/// along with any constant multiplier (scale) and offset: returns `(origin_header_param, scale, offset)`.
/// `val` is equivalent to `origin_header_param * scale + offset`.
#[must_use]
pub fn resolve_scaled_loop_param_alias(
    func: &IrFunction,
    header: BlockId,
    loop_blocks: &HashSet<BlockId>,
    val: ValueId,
) -> Option<(ValueId, i32, i32)> {
    let header_params: HashSet<ValueId> = func.block(header).params.iter().copied().collect();
    let mut in_progress = HashSet::new();
    let mut memo = HashMap::new();
    resolve_scaled_helper(
        func,
        header,
        loop_blocks,
        &header_params,
        val,
        &mut in_progress,
        &mut memo,
    )
}

fn resolve_scaled_block_arg(
    func: &IrFunction,
    header: BlockId,
    loop_blocks: &HashSet<BlockId>,
    header_params: &HashSet<ValueId>,
    curr: ValueId,
    in_progress: &mut HashSet<ValueId>,
    memo: &mut HashMap<ValueId, Option<(ValueId, i32, i32)>>,
) -> Option<(ValueId, i32, i32)> {
    for &b_id in loop_blocks {
        if b_id == header {
            continue;
        }
        let block = func.block(b_id);
        let Some(pidx) = block.params.iter().position(|&p| p == curr) else {
            continue;
        };
        let mut incoming_res: Option<(ValueId, i32, i32)> = None;
        let mut edge_count = 0;
        for args in collect_in_loop_edges_to_block(func, loop_blocks, b_id) {
            let &arg = args.get(pidx)?;
            edge_count += 1;
            if arg == curr {
                continue;
            }
            let arg_res = resolve_scaled_helper(
                func,
                header,
                loop_blocks,
                header_params,
                arg,
                in_progress,
                memo,
            )?;
            match incoming_res {
                None => incoming_res = Some(arg_res),
                Some(prev) if prev == arg_res => {}
                _ => return None,
            }
        }
        return if edge_count > 0 { incoming_res } else { None };
    }
    None
}

fn resolve_scaled_node(
    func: &IrFunction,
    (header, loop_blocks, header_params): (BlockId, &HashSet<BlockId>, &HashSet<ValueId>),
    (val, node): (ValueId, &crate::jit::ir::Node),
    in_progress: &mut HashSet<ValueId>,
    memo: &mut HashMap<ValueId, Option<(ValueId, i32, i32)>>,
) -> Option<(ValueId, i32, i32)> {
    let ops = node.operands();
    if ops.len() != 2 {
        return None;
    }
    let commutative_const = |func: &IrFunction| -> Option<(ValueId, i32)> {
        if let Some(crate::jit::ir::ConstValue::I32(c)) = func.const_value(ops[1]) {
            Some((ops[0], c))
        } else if let Some(crate::jit::ir::ConstValue::I32(c)) = func.const_value(ops[0]) {
            Some((ops[1], c))
        } else {
            None
        }
    };
    let is_ovf_safe = |op: OpCode| -> bool {
        matches!(op, OpCode::AddI32Ovf | OpCode::SubI32Ovf | OpCode::MulI32Ovf)
            || func.is_overflow_proven(val)
    };
    match node.op {
        OpCode::AddI32 | OpCode::AddI32Ovf if is_ovf_safe(node.op) => {
            let (other, c) = commutative_const(func)?;
            let (p, s, off) = resolve_scaled_helper(
                func,
                header,
                loop_blocks,
                header_params,
                other,
                in_progress,
                memo,
            )?;
            Some((p, s, off.checked_add(c)?))
        }
        OpCode::SubI32 | OpCode::SubI32Ovf if is_ovf_safe(node.op) => {
            let Some(crate::jit::ir::ConstValue::I32(c)) = func.const_value(ops[1]) else {
                return None;
            };
            let (p, s, off) = resolve_scaled_helper(
                func,
                header,
                loop_blocks,
                header_params,
                ops[0],
                in_progress,
                memo,
            )?;
            Some((p, s, off.checked_sub(c)?))
        }
        OpCode::MulI32 | OpCode::MulI32Ovf if is_ovf_safe(node.op) => {
            let (other, c) = commutative_const(func)?;
            if c <= 0 {
                return None;
            }
            let (p, s, off) = resolve_scaled_helper(
                func,
                header,
                loop_blocks,
                header_params,
                other,
                in_progress,
                memo,
            )?;
            Some((p, s.checked_mul(c)?, off.checked_mul(c)?))
        }
        // Reject wrapping `ShlI32` and unguarded wrapping `AddI32`/`SubI32`/`MulI32`:
        // 32-bit wrap inside the loop body can diverge from pre-header bounds checks.
        _ => None,
    }
}

fn resolve_scaled_helper(
    func: &IrFunction,
    header: BlockId,
    loop_blocks: &HashSet<BlockId>,
    header_params: &HashSet<ValueId>,
    curr: ValueId,
    in_progress: &mut HashSet<ValueId>,
    memo: &mut HashMap<ValueId, Option<(ValueId, i32, i32)>>,
) -> Option<(ValueId, i32, i32)> {
    if header_params.contains(&curr) {
        return Some((curr, 1, 0));
    }
    if let Some(&cached) = memo.get(&curr) {
        return cached;
    }
    if !in_progress.insert(curr) {
        return None;
    }

    let mut res = func.node(curr).and_then(|node| {
        resolve_scaled_node(
            func,
            (header, loop_blocks, header_params),
            (curr, node),
            in_progress,
            memo,
        )
    });

    if res.is_none() {
        res = resolve_scaled_block_arg(
            func,
            header,
            loop_blocks,
            header_params,
            curr,
            in_progress,
            memo,
        );
    }

    in_progress.remove(&curr);
    memo.insert(curr, res);
    res
}

mod rotate;
mod split;
mod unroll;
pub use rotate::*;
pub use split::*;
pub use unroll::*;
