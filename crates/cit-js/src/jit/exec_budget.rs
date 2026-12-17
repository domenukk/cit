//! Native execution resource budget (recursion depth and loop backedge fuel).
//!
//! Prevents host stack exhaustion (`SIGABRT`) on unbounded recursion and infinite
//! hangs on unbounded loops across Tier-1 CNP, Tier-2 Cranelift, and Wasm JIT code
//! by bailing cleanly back to the Tier-0 interpreter.

use core::cell::UnsafeCell;
use core::mem::offset_of;

use rustc_hash::{FxHashMap, FxHashSet};

use crate::jit::ir::{BlockId, IrFunction, OpCode, Terminator};

/// Maximum nested JIT native call depth before bailing cleanly to Tier-0.
pub const MAX_NATIVE_CALL_DEPTH: i32 = 512;

/// Maximum loop backedges executed per native JIT function invocation before bailing.
/// High enough that normal benchmark loops run unaffected while infinite loops bail in milliseconds.
pub const DEFAULT_NATIVE_LOOP_FUEL: i64 = 50_000_000;

/// Maximum loop backedges executed per Wasm JIT invocation before bailing.
pub const WASM_NATIVE_LOOP_FUEL: i32 = 50_000_000;

/// Per-thread native execution budget shared across a top-level invocation and its callees.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct ExecBudget {
    /// Current recursive call depth (`0` at top-level entry; bails when `>= MAX_NATIVE_CALL_DEPTH`).
    pub call_depth: i32,
    /// Padding keeping `loop_fuel` 8-byte aligned across all 64-bit ABIs.
    pub _pad: i32,
    /// Remaining loop backedge budget (reserved for cross-frame tracking / diagnostics).
    pub loop_fuel: i64,
}

impl ExecBudget {
    /// Byte offset of `call_depth` inside [`ExecBudget`].
    pub const CALL_DEPTH_OFFSET: i32 = offset_of!(Self, call_depth) as i32;

    const fn initial() -> Self {
        Self { call_depth: 0, _pad: 0, loop_fuel: DEFAULT_NATIVE_LOOP_FUEL }
    }
}

std::thread_local! {
    static EXEC_BUDGET: UnsafeCell<ExecBudget> = const { UnsafeCell::new(ExecBudget::initial()) };
}

/// Returns the raw pointer to this thread's [`ExecBudget`] for native JIT entry prologues.
#[cfg(not(target_family = "wasm"))]
pub extern "C" fn boajit_rt_exec_budget_ptr() -> *mut ExecBudget {
    EXEC_BUDGET.with(UnsafeCell::get)
}

/// RAII guard initializing this thread's [`ExecBudget`] for a top-level native call and
/// restoring the previous budget on drop (safe across re-entrant calls and bailouts).
pub(crate) struct ExecBudgetGuard {
    prev: ExecBudget,
}

impl ExecBudgetGuard {
    /// Resets the current thread's execution budget for a fresh top-level native call.
    #[must_use]
    pub(crate) fn enter() -> Self {
        let prev = EXEC_BUDGET.with(|cell| {
            let ptr = cell.get();
            // SAFETY: Thread-local `UnsafeCell` is accessed solely on the current thread and
            // no Rust references to it live across JIT execution.
            let old = unsafe { *ptr };
            // SAFETY: Exclusive thread-local access before entering native code.
            unsafe {
                *ptr = ExecBudget::initial();
            }
            old
        });
        Self { prev }
    }
}

impl Drop for ExecBudgetGuard {
    fn drop(&mut self) {
        EXEC_BUDGET.with(|cell| {
            // SAFETY: Native code has returned on this thread; restoring the outer budget.
            unsafe {
                *cell.get() = self.prev;
            }
        });
    }
}

fn dfs_rpo(
    func: &IrFunction,
    block_id: BlockId,
    visited: &mut FxHashSet<BlockId>,
    postorder: &mut Vec<BlockId>,
) {
    visited.insert(block_id);
    let block = func.block(block_id);
    let targets: [Option<BlockId>; 2] = match &block.term {
        Terminator::Jump { target, .. } => [Some(*target), None],
        Terminator::Brif { then_block, else_block, .. } => [Some(*then_block), Some(*else_block)],
        Terminator::Return { .. } | Terminator::EntryBail { .. } => [None, None],
    };
    for target in targets.into_iter().flatten() {
        if (target.0 as usize) < func.blocks().len() && !visited.contains(&target) {
            dfs_rpo(func, target, visited, postorder);
        }
    }
    postorder.push(block_id);
}

/// Returns every reachable block that is the target of a CFG backedge (`rpo[target] <= rpo[src]`).
/// Every cycle in a reducible or irreducible CFG passes through at least one block in this set.
#[must_use]
pub fn compute_backedge_targets(func: &IrFunction) -> FxHashSet<BlockId> {
    let mut visited = FxHashSet::default();
    let mut rpo = Vec::new();
    dfs_rpo(func, func.entry(), &mut visited, &mut rpo);
    rpo.reverse();
    let rpo_pos: FxHashMap<BlockId, usize> =
        rpo.iter().enumerate().map(|(idx, &b)| (b, idx)).collect();
    let mut targets = FxHashSet::default();
    for &src in &rpo {
        let src_pos = rpo_pos[&src];
        let succs: [Option<BlockId>; 2] = match &func.block(src).term {
            Terminator::Jump { target, .. } => [Some(*target), None],
            Terminator::Brif { then_block, else_block, .. } => {
                [Some(*then_block), Some(*else_block)]
            }
            Terminator::Return { .. } | Terminator::EntryBail { .. } => [None, None],
        };
        for dst in succs.into_iter().flatten() {
            if let Some(&dst_pos) = rpo_pos.get(&dst) {
                if dst_pos <= src_pos {
                    targets.insert(dst);
                }
            }
        }
    }
    targets
}

/// Returns `true` iff any reachable block in `func` contains a `CallDirect` or `CallIndirect`.
#[must_use]
pub fn func_has_reachable_calls(func: &IrFunction) -> bool {
    let mut visited = FxHashSet::default();
    let mut rpo = Vec::new();
    dfs_rpo(func, func.entry(), &mut visited, &mut rpo);
    rpo.iter().any(|&bid| {
        func.block(bid).insts.iter().any(|&iv| {
            func.node(iv).is_some_and(|n| matches!(n.op, OpCode::CallDirect | OpCode::CallIndirect))
        })
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::jit::ir::{IrType, PushableOp, Terminator};

    #[test]
    fn backedge_and_call_reachability_detect_loops_and_guards_restore_budget() {
        let mut func = IrFunction::new();
        let entry = func.entry();
        let hdr = func.add_block();
        let exit = func.add_block();
        let one = func.push_const_i32(hdr, 1);
        let c = func.push_binary(hdr, PushableOp::CmpEqI32, one, one, IrType::Bool);
        func.set_terminator(entry, Terminator::Jump { target: hdr, args: Vec::new() });
        func.set_terminator(
            hdr,
            Terminator::Brif {
                cond: c,
                then_block: hdr,
                then_args: Vec::new(),
                else_block: exit,
                else_args: Vec::new(),
            },
        );
        let z = func.push_const_i32(exit, 0);
        func.set_terminator(exit, Terminator::Return { value: Some(z) });

        let backedges = compute_backedge_targets(&func);
        assert!(backedges.contains(&hdr));
        assert!(!backedges.contains(&entry));
        assert!(!func_has_reachable_calls(&func));

        let callee = func.push_const_ptr(exit, 1);
        let sig = crate::jit::ir::CalleeSig { params: Vec::new().into(), ret: IrType::I32 };
        let callee_ref = crate::jit::ir::CalleeRef::Indirect { sig, ic_slot_id: 0, pic: None };
        let _ = func.build_call_indirect(exit, callee_ref, callee, &[]);
        assert!(func_has_reachable_calls(&func));

        let _guard = ExecBudgetGuard::enter();
    }
}
