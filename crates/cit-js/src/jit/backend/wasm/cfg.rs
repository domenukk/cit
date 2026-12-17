//! Dominator-tree structured WebAssembly 2.0 control-flow emitter (`Beyond Relooper`) for
//! `cit-js` (`cit_js::jit::backend::wasm::cfg`).
//!
//! Converts any reducible [`IrFunction`] CFG into direct WebAssembly `block` / `loop` / `if` /
//! `br` / `br_if` control flow with zero `br_table` dispatch overhead, zero code duplication,
//! and pre-loop placement of `v128` SIMD128 prologues. Irreducible CFGs return `Ok(false)` so the
//! caller seamlessly falls back to the `br_table` state-machine dispatcher.

use cit::wasm::wasm_encoder::{BlockType, Function, Instruction};
use rustc_hash::{FxHashMap, FxHashSet};

use super::simd::{emit_wasm_simd_prologue, WasmSimdPlan};
use super::{emit_bail, emit_block_insts, emit_parallel_phi_moves, emit_return_value, WasmEmitCtx};
use crate::jit::backend::BackendError;
use crate::jit::ir::{BlockId, IrFunction, Terminator};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ControlTarget {
    Loop(BlockId),
    Block(BlockId),
    IfArm,
}

struct CfgAnalysis {
    rpo_pos: Vec<Option<usize>>,
    loop_headers: FxHashSet<BlockId>,
    structured_blocks: FxHashSet<BlockId>,
    post_loop_blocks: FxHashMap<BlockId, Vec<BlockId>>,
    in_body_blocks: FxHashMap<BlockId, Vec<BlockId>>,
}

fn block_succs(term: &Terminator) -> [Option<BlockId>; 2] {
    match term {
        Terminator::Jump { target, .. } => [Some(*target), None],
        Terminator::Brif { then_block, else_block, .. } => [Some(*then_block), Some(*else_block)],
        Terminator::Return { .. } | Terminator::EntryBail { .. } => [None, None],
    }
}

fn compute_rpo(func: &IrFunction) -> (Vec<BlockId>, Vec<Option<usize>>) {
    let n = func.blocks().len();
    let entry = func.entry();
    let mut visited = vec![false; n];
    let mut postorder = Vec::with_capacity(n);
    let mut work: Vec<(BlockId, u8)> = vec![(entry, 0)];

    // True DFS postorder: mark a node visited when first popped (stage 0), not when pushed,
    // so shared diamonds (`0 -> {3, 4}`, `3 -> {3, 4}`) visit `4` under `3` first and yield
    // valid reverse postorder `[0, 3, 4]`.
    while let Some((bid, stage)) = work.pop() {
        if stage == 1 {
            postorder.push(bid);
            continue;
        }
        let idx = bid.0 as usize;
        if idx >= n || visited[idx] {
            continue;
        }
        visited[idx] = true;
        work.push((bid, 1));
        for succ in block_succs(&func.block(bid).term).into_iter().flatten().rev() {
            let s_idx = succ.0 as usize;
            if s_idx < n && !visited[s_idx] {
                work.push((succ, 0));
            }
        }
    }

    postorder.reverse();
    let mut rpo_pos = vec![None; n];
    for (pos, &bid) in postorder.iter().enumerate() {
        rpo_pos[bid.0 as usize] = Some(pos);
    }
    (postorder, rpo_pos)
}

fn compute_idom(
    func: &IrFunction,
    rpo: &[BlockId],
    rpo_pos: &[Option<usize>],
) -> (Vec<Option<BlockId>>, Vec<Vec<BlockId>>) {
    let n = func.blocks().len();
    let mut preds: Vec<Vec<BlockId>> = vec![Vec::new(); n];
    for &u in rpo {
        for v in block_succs(&func.block(u).term).into_iter().flatten() {
            let p = &mut preds[v.0 as usize];
            if !p.contains(&u) {
                p.push(u);
            }
        }
    }

    let entry = func.entry();
    let mut idom: Vec<Option<BlockId>> = vec![None; n];
    idom[entry.0 as usize] = Some(entry);

    let intersect = |mut a: BlockId, mut b: BlockId, idom: &[Option<BlockId>]| -> BlockId {
        while a != b {
            while rpo_pos[a.0 as usize] > rpo_pos[b.0 as usize] {
                a = idom[a.0 as usize].expect("reachable block has idom");
            }
            while rpo_pos[b.0 as usize] > rpo_pos[a.0 as usize] {
                b = idom[b.0 as usize].expect("reachable block has idom");
            }
        }
        a
    };

    let mut changed = true;
    while changed {
        changed = false;
        for &b in rpo.iter().skip(1) {
            let mut new_idom: Option<BlockId> = None;
            for &p in &preds[b.0 as usize] {
                if idom[p.0 as usize].is_none() {
                    continue;
                }
                new_idom = Some(match new_idom {
                    None => p,
                    Some(cur) => intersect(p, cur, &idom),
                });
            }
            if new_idom != idom[b.0 as usize] {
                idom[b.0 as usize] = new_idom;
                changed = true;
            }
        }
    }
    (idom, preds)
}

fn dominates(a: BlockId, mut b: BlockId, entry: BlockId, idom: &[Option<BlockId>]) -> bool {
    loop {
        if a == b {
            return true;
        }
        if b == entry {
            return false;
        }
        let Some(parent) = idom[b.0 as usize] else {
            return false;
        };
        if parent == b {
            return false;
        }
        b = parent;
    }
}

fn compute_loop_body(
    header: BlockId,
    back_srcs: &[BlockId],
    preds: &[Vec<BlockId>],
) -> FxHashSet<BlockId> {
    let mut body = FxHashSet::default();
    body.insert(header);
    let mut work = Vec::new();
    for &src in back_srcs {
        if body.insert(src) {
            work.push(src);
        }
    }
    while let Some(cur) = work.pop() {
        for &p in &preds[cur.0 as usize] {
            if body.insert(p) {
                work.push(p);
            }
        }
    }
    body
}

impl CfgAnalysis {
    fn analyze(func: &IrFunction) -> Option<Self> {
        let entry = func.entry();
        let n = func.blocks().len();
        let (rpo, rpo_pos) = compute_rpo(func);
        let (idom, preds) = compute_idom(func, &rpo, &rpo_pos);

        let mut loop_headers = FxHashSet::default();
        let mut back_srcs: FxHashMap<BlockId, Vec<BlockId>> = FxHashMap::default();
        let mut forward_preds = vec![0u32; n];

        for &u in &rpo {
            let u_pos = rpo_pos[u.0 as usize]?;
            for v in block_succs(&func.block(u).term).into_iter().flatten() {
                let v_pos = rpo_pos[v.0 as usize]?;
                if v_pos <= u_pos {
                    if !dominates(v, u, entry, &idom) {
                        return None; // Irreducible CFG -> fall back to `br_table`.
                    }
                    loop_headers.insert(v);
                    back_srcs.entry(v).or_default().push(u);
                } else {
                    forward_preds[v.0 as usize] += 1;
                }
            }
        }

        let mut dom_children: FxHashMap<BlockId, Vec<BlockId>> = FxHashMap::default();
        for &b in rpo.iter().skip(1) {
            let p = idom[b.0 as usize]?;
            dom_children.entry(p).or_default().push(b);
        }
        for kids in dom_children.values_mut() {
            kids.sort_by_key(|k| rpo_pos[k.0 as usize].unwrap_or(usize::MAX));
        }

        let mut loop_bodies: FxHashMap<BlockId, FxHashSet<BlockId>> = FxHashMap::default();
        for (&h, srcs) in &back_srcs {
            loop_bodies.insert(h, compute_loop_body(h, srcs, &preds));
        }

        let mut structured_blocks = FxHashSet::default();
        for &b in &rpo {
            if forward_preds[b.0 as usize] >= 2 {
                structured_blocks.insert(b);
            }
        }

        let mut post_loop_blocks: FxHashMap<BlockId, Vec<BlockId>> = FxHashMap::default();
        let mut in_body_blocks: FxHashMap<BlockId, Vec<BlockId>> = FxHashMap::default();
        for (&p, kids) in &dom_children {
            if let Some(lbody) = loop_bodies.get(&p) {
                let mut post = Vec::new();
                let mut inside = Vec::new();
                for &c in kids {
                    if !lbody.contains(&c) {
                        structured_blocks.insert(c);
                        post.push(c);
                    } else if structured_blocks.contains(&c) {
                        inside.push(c);
                    }
                }
                if !post.is_empty() {
                    post_loop_blocks.insert(p, post);
                }
                if !inside.is_empty() {
                    in_body_blocks.insert(p, inside);
                }
            } else {
                let merges: Vec<BlockId> =
                    kids.iter().copied().filter(|c| structured_blocks.contains(c)).collect();
                if !merges.is_empty() {
                    in_body_blocks.insert(p, merges);
                }
            }
        }

        Some(Self { rpo_pos, loop_headers, structured_blocks, post_loop_blocks, in_body_blocks })
    }

    #[inline]
    fn is_backedge(&self, src: BlockId, dst: BlockId) -> bool {
        matches!(
            (self.rpo_pos[src.0 as usize], self.rpo_pos[dst.0 as usize]),
            (Some(s), Some(d)) if d <= s
        )
    }

    fn branch_depth(&self, src: BlockId, dst: BlockId, stack: &[ControlTarget]) -> Option<u32> {
        let wanted = if self.is_backedge(src, dst) {
            ControlTarget::Loop(dst)
        } else if self.structured_blocks.contains(&dst) {
            ControlTarget::Block(dst)
        } else {
            return None;
        };
        stack.iter().rev().position(|&t| t == wanted).map(|d| d as u32)
    }
}

/// Emits `ctx.func` using structured WebAssembly control flow (`block`/`loop`/`if`/`br_if`).
///
/// Returns `Ok(true)` if the CFG is reducible and was emitted, or `Ok(false)` if irreducible (so
/// the caller should emit the fallback `br_table` dispatcher).
pub(super) fn try_emit_structured_cfg(
    f: &mut Function,
    ctx: &mut WasmEmitCtx<'_>,
    simd_plans: &FxHashMap<u32, WasmSimdPlan>,
) -> Result<bool, BackendError> {
    let Some(analysis) = CfgAnalysis::analyze(ctx.func) else {
        return Ok(false);
    };
    let mut emitter = CfgEmitter { analysis, simd_plans, stack: Vec::new() };
    emitter.emit_tree(f, ctx, ctx.func.entry())?;
    Ok(true)
}

struct CfgEmitter<'a> {
    analysis: CfgAnalysis,
    simd_plans: &'a FxHashMap<u32, WasmSimdPlan>,
    stack: Vec<ControlTarget>,
}

impl CfgEmitter<'_> {
    fn emit_tree(
        &mut self,
        f: &mut Function,
        ctx: &mut WasmEmitCtx<'_>,
        b: BlockId,
    ) -> Result<(), BackendError> {
        let post: Vec<BlockId> =
            self.analysis.post_loop_blocks.get(&b).cloned().unwrap_or_default();
        self.emit_with_post_blocks(f, ctx, b, &post)
    }

    fn emit_with_post_blocks(
        &mut self,
        f: &mut Function,
        ctx: &mut WasmEmitCtx<'_>,
        b: BlockId,
        post: &[BlockId],
    ) -> Result<(), BackendError> {
        if let Some((&last, rest)) = post.split_last() {
            f.instruction(&Instruction::Block(BlockType::Empty));
            self.stack.push(ControlTarget::Block(last));
            self.emit_with_post_blocks(f, ctx, b, rest)?;
            self.stack.pop();
            f.instruction(&Instruction::End);
            self.emit_tree(f, ctx, last)
        } else {
            self.emit_loop_or_node(f, ctx, b)
        }
    }

    fn emit_loop_or_node(
        &mut self,
        f: &mut Function,
        ctx: &mut WasmEmitCtx<'_>,
        b: BlockId,
    ) -> Result<(), BackendError> {
        let in_body: Vec<BlockId> =
            self.analysis.in_body_blocks.get(&b).cloned().unwrap_or_default();
        if self.analysis.loop_headers.contains(&b) {
            if let Some(plan) = self.simd_plans.get(&b.0) {
                emit_wasm_simd_prologue(f, ctx, plan)?;
            }
            f.instruction(&Instruction::Loop(BlockType::Empty));
            self.stack.push(ControlTarget::Loop(b));
            self.emit_within_blocks(f, ctx, b, &in_body)?;
            self.stack.pop();
            f.instruction(&Instruction::End);
            Ok(())
        } else {
            self.emit_within_blocks(f, ctx, b, &in_body)
        }
    }

    fn emit_within_blocks(
        &mut self,
        f: &mut Function,
        ctx: &mut WasmEmitCtx<'_>,
        b: BlockId,
        merges: &[BlockId],
    ) -> Result<(), BackendError> {
        if let Some((&last, rest)) = merges.split_last() {
            f.instruction(&Instruction::Block(BlockType::Empty));
            self.stack.push(ControlTarget::Block(last));
            self.emit_within_blocks(f, ctx, b, rest)?;
            self.stack.pop();
            f.instruction(&Instruction::End);
            self.emit_tree(f, ctx, last)
        } else {
            emit_block_insts(f, ctx, b)?;
            self.emit_structured_term(f, ctx, b)
        }
    }

    fn emit_branch(
        &mut self,
        f: &mut Function,
        ctx: &mut WasmEmitCtx<'_>,
        src: BlockId,
        dst: BlockId,
        args: &[crate::jit::ir::ValueId],
    ) -> Result<(), BackendError> {
        emit_parallel_phi_moves(f, ctx, dst, args)?;
        if let Some(depth) = self.analysis.branch_depth(src, dst, &self.stack) {
            f.instruction(&Instruction::Br(depth));
            Ok(())
        } else if self.analysis.is_backedge(src, dst)
            || self.analysis.structured_blocks.contains(&dst)
        {
            Err(BackendError::UnsupportedShape("wasm cfg: structured branch target not on stack"))
        } else {
            self.emit_tree(f, ctx, dst)
        }
    }

    fn emit_structured_term(
        &mut self,
        f: &mut Function,
        ctx: &mut WasmEmitCtx<'_>,
        b: BlockId,
    ) -> Result<(), BackendError> {
        match &ctx.func.block(b).term {
            Terminator::Return { value } => emit_return_value(f, ctx, *value),
            Terminator::EntryBail { .. } => {
                emit_bail(f, ctx);
                Ok(())
            }
            Terminator::Jump { target, args } => self.emit_branch(f, ctx, b, *target, args),
            Terminator::Brif { cond, then_block, then_args, else_block, else_args } => {
                let then_d = self.analysis.branch_depth(b, *then_block, &self.stack);
                let else_d = self.analysis.branch_depth(b, *else_block, &self.stack);
                if else_args.is_empty() && else_d.is_some() {
                    ctx.emit_val_get(f, *cond)?;
                    f.instruction(&Instruction::I32Eqz);
                    f.instruction(&Instruction::BrIf(else_d.unwrap_or(0)));
                    self.emit_branch(f, ctx, b, *then_block, then_args)
                } else if then_args.is_empty() && then_d.is_some() {
                    ctx.emit_val_get(f, *cond)?;
                    f.instruction(&Instruction::BrIf(then_d.unwrap_or(0)));
                    self.emit_branch(f, ctx, b, *else_block, else_args)
                } else {
                    ctx.emit_val_get(f, *cond)?;
                    f.instruction(&Instruction::If(BlockType::Empty));
                    self.stack.push(ControlTarget::IfArm);
                    self.emit_branch(f, ctx, b, *then_block, then_args)?;
                    self.stack.pop();
                    f.instruction(&Instruction::Else);
                    self.stack.push(ControlTarget::IfArm);
                    self.emit_branch(f, ctx, b, *else_block, else_args)?;
                    self.stack.pop();
                    f.instruction(&Instruction::End);
                    Ok(())
                }
            }
        }
    }
}
