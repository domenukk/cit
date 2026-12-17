//! Flat CFG basic-block `loop` + `br_table` WebAssembly emitter for Lua 5.4 functions using
//! `goto` / `::label::` (`cit_lua::mutator_jit::general::wasm_codegen::cfg_labels`).
//!
//! Lowers arbitrary forward/backward jumps including `goto` inside `if`, `while`, `repeat..until`,
//! and numeric `for` loops (such as Lua's idiomatic `goto continue` / `goto break_outer` pattern)
//! into valid structured WebAssembly 2.0.

use std::collections::BTreeMap;

use cit::wasm::wasm_encoder::{BlockType, Function, Instruction, ValType};

use super::expr::{emit_box_int_guard, emit_check_abort, emit_expr, emit_is_truthy, mem_arg};
use super::helpers::WasmGenHelper;
use super::stmts::{emit_loop_fuel_check, emit_stmt};
use super::WasmFuncEmit;
use crate::jit::mutator_jit::general::{GeneralExpr, GeneralForInKind, GeneralStmt, DYN_NIL};
use crate::jit::mutator_jit::{JitMutatorContext, JitMutatorError};

#[derive(Clone, Copy)]
struct ForSlotLocals {
    mode: u32,
    cur_i: u32,
    step_i: u32,
    rem_i: u32,
    cur_f: u32,
    lim_f: u32,
    step_f: u32,
}

enum CfgOp {
    Stmt(GeneralStmt),
    ForPrep {
        start: GeneralExpr,
        end: GeneralExpr,
        step: GeneralExpr,
        slot: usize,
    },
    ForBind {
        loop_var: u32,
        slot: usize,
    },
    ForInInit {
        iter_arg: GeneralExpr,
        iter_kind: GeneralForInKind,
        closer_var: Option<u32>,
        slot: usize,
    },
    ForInRelease {
        slot: usize,
    },
    FinishPreambleInit,
}

enum CfgTerm {
    Jump(usize),
    BranchCond { cond: GeneralExpr, then_bb: usize, else_bb: usize },
    BranchPreambleNotHydrated { then_bb: usize, else_bb: usize },
    ForEntryCheck { slot: usize, body_bb: usize, after_bb: usize },
    ForStep { slot: usize, body_bb: usize, after_bb: usize },
    ForInEntryCheck { slot: usize, step_bb: usize, after_bb: usize },
    ForInStep { slot: usize, key_var: u32, val_vars: Vec<u32>, body_bb: usize, release_bb: usize },
    UnresolvedGoto(u32),
}

struct CfgBlock {
    ops: Vec<CfgOp>,
    term: CfgTerm,
}

fn stmts_contain_goto_or_label(stmts: &[GeneralStmt]) -> bool {
    stmts.iter().any(|s| match s {
        GeneralStmt::Goto(_) | GeneralStmt::Label(_) => true,
        GeneralStmt::If { then_body, else_body, .. } => {
            stmts_contain_goto_or_label(then_body) || stmts_contain_goto_or_label(else_body)
        }
        GeneralStmt::While { body, .. }
        | GeneralStmt::RepeatUntil { body, .. }
        | GeneralStmt::ForRange { body, .. }
        | GeneralStmt::ForIn { body, .. }
        | GeneralStmt::IfPreambleNotHydrated(body) => stmts_contain_goto_or_label(body),
        _ => false,
    })
}

struct LabelCfgBuilder {
    blocks: Vec<CfgBlock>,
    label_bb: BTreeMap<u32, usize>,
    for_slot_count: usize,
    for_in_slot_count: usize,
}

impl LabelCfgBuilder {
    fn new() -> Self {
        Self {
            blocks: Vec::new(),
            label_bb: BTreeMap::new(),
            for_slot_count: 0,
            for_in_slot_count: 0,
        }
    }

    fn new_block(&mut self) -> usize {
        let id = self.blocks.len();
        self.blocks.push(CfgBlock { ops: Vec::new(), term: CfgTerm::Jump(id) });
        id
    }

    fn set_term(&mut self, bb: usize, term: CfgTerm) {
        self.blocks[bb].term = term;
    }

    fn resolve_gotos(&mut self) {
        for blk in &mut self.blocks {
            if let CfgTerm::UnresolvedGoto(lbl) = blk.term {
                if let Some(&target) = self.label_bb.get(&lbl) {
                    blk.term = CfgTerm::Jump(target);
                }
            }
        }
    }

    fn lower_for_range_cfg(
        &mut self,
        cur: usize,
        loop_var: u32,
        bounds: (&GeneralExpr, &GeneralExpr, &GeneralExpr),
        body: &[GeneralStmt],
        exit: usize,
    ) -> usize {
        let slot = self.for_slot_count;
        self.for_slot_count += 1;
        self.blocks[cur].ops.push(CfgOp::ForPrep {
            start: bounds.0.clone(),
            end: bounds.1.clone(),
            step: bounds.2.clone(),
            slot,
        });
        let body_bb = self.new_block();
        let step_bb = self.new_block();
        let after = self.new_block();
        self.set_term(cur, CfgTerm::ForEntryCheck { slot, body_bb, after_bb: after });
        self.blocks[body_bb].ops.push(CfgOp::ForBind { loop_var, slot });
        let b_end = self.lower_list(body_bb, body, exit, Some(after));
        self.set_term(b_end, CfgTerm::Jump(step_bb));
        self.set_term(step_bb, CfgTerm::ForStep { slot, body_bb, after_bb: after });
        after
    }

    fn lower_for_in_cfg(
        &mut self,
        cur: usize,
        vars: (u32, &[u32], Option<u32>),
        iter: (GeneralForInKind, &GeneralExpr),
        body: &[GeneralStmt],
        exit: usize,
    ) -> usize {
        let slot = self.for_in_slot_count;
        self.for_in_slot_count += 1;
        self.blocks[cur].ops.push(CfgOp::ForInInit {
            iter_arg: iter.1.clone(),
            iter_kind: iter.0,
            closer_var: vars.2,
            slot,
        });
        let step_bb = self.new_block();
        let body_bb = self.new_block();
        let release_bb = self.new_block();
        let after = self.new_block();
        self.set_term(cur, CfgTerm::ForInEntryCheck { slot, step_bb, after_bb: after });
        self.set_term(
            step_bb,
            CfgTerm::ForInStep {
                slot,
                key_var: vars.0,
                val_vars: vars.1.to_vec(),
                body_bb,
                release_bb,
            },
        );
        let b_end = self.lower_list(body_bb, body, exit, Some(release_bb));
        self.set_term(b_end, CfgTerm::Jump(step_bb));
        self.blocks[release_bb].ops.push(CfgOp::ForInRelease { slot });
        self.set_term(release_bb, CfgTerm::Jump(after));
        after
    }

    fn lower_list(
        &mut self,
        mut cur: usize,
        stmts: &[GeneralStmt],
        exit: usize,
        break_bb: Option<usize>,
    ) -> usize {
        for stmt in stmts {
            match stmt {
                GeneralStmt::Label(lbl) => {
                    let lbl_bb = self.new_block();
                    self.label_bb.insert(*lbl, lbl_bb);
                    self.set_term(cur, CfgTerm::Jump(lbl_bb));
                    cur = lbl_bb;
                }
                GeneralStmt::Goto(lbl) => {
                    self.set_term(cur, CfgTerm::UnresolvedGoto(*lbl));
                    cur = self.new_block();
                }
                GeneralStmt::Break => {
                    let target = break_bb.unwrap_or(exit);
                    self.set_term(cur, CfgTerm::Jump(target));
                    cur = self.new_block();
                }
                GeneralStmt::If { cond, then_body, else_body } => {
                    let then_bb = self.new_block();
                    let else_bb = self.new_block();
                    let merge_bb = self.new_block();
                    self.set_term(
                        cur,
                        CfgTerm::BranchCond { cond: cond.clone(), then_bb, else_bb },
                    );
                    let t_end = self.lower_list(then_bb, then_body, exit, break_bb);
                    self.set_term(t_end, CfgTerm::Jump(merge_bb));
                    let e_end = self.lower_list(else_bb, else_body, exit, break_bb);
                    self.set_term(e_end, CfgTerm::Jump(merge_bb));
                    cur = merge_bb;
                }
                GeneralStmt::While { cond, body } => {
                    let hdr = self.new_block();
                    let body_bb = self.new_block();
                    let after = self.new_block();
                    self.set_term(cur, CfgTerm::Jump(hdr));
                    self.set_term(
                        hdr,
                        CfgTerm::BranchCond {
                            cond: cond.clone(),
                            then_bb: body_bb,
                            else_bb: after,
                        },
                    );
                    let b_end = self.lower_list(body_bb, body, exit, Some(after));
                    self.set_term(b_end, CfgTerm::Jump(hdr));
                    cur = after;
                }
                GeneralStmt::RepeatUntil { body, cond } => {
                    let body_bb = self.new_block();
                    let after = self.new_block();
                    self.set_term(cur, CfgTerm::Jump(body_bb));
                    let b_end = self.lower_list(body_bb, body, exit, Some(after));
                    self.set_term(
                        b_end,
                        CfgTerm::BranchCond {
                            cond: cond.clone(),
                            then_bb: after,
                            else_bb: body_bb,
                        },
                    );
                    cur = after;
                }
                GeneralStmt::ForRange { loop_var, start, end, step, body }
                    if stmts_contain_goto_or_label(body) =>
                {
                    cur = self.lower_for_range_cfg(cur, *loop_var, (start, end, step), body, exit);
                }
                GeneralStmt::ForIn { key_var, val_vars, closer_var, iter_kind, iter_arg, body }
                    if stmts_contain_goto_or_label(body) =>
                {
                    cur = self.lower_for_in_cfg(
                        cur,
                        (*key_var, val_vars, *closer_var),
                        (*iter_kind, iter_arg),
                        body,
                        exit,
                    );
                }
                GeneralStmt::IfPreambleNotHydrated(body) if stmts_contain_goto_or_label(body) => {
                    let body_bb = self.new_block();
                    let after = self.new_block();
                    self.set_term(
                        cur,
                        CfgTerm::BranchPreambleNotHydrated { then_bb: body_bb, else_bb: after },
                    );
                    let b_end = self.lower_list(body_bb, body, exit, break_bb);
                    self.blocks[b_end].ops.push(CfgOp::FinishPreambleInit);
                    self.set_term(b_end, CfgTerm::Jump(after));
                    cur = after;
                }
                other => {
                    self.blocks[cur].ops.push(CfgOp::Stmt(other.clone()));
                }
            }
        }
        cur
    }
}

fn emit_for_prep_op(
    f: &mut Function,
    st: &mut WasmFuncEmit<'_>,
    bounds: (&GeneralExpr, &GeneralExpr, &GeneralExpr),
    slot: ForSlotLocals,
) -> Result<(), JitMutatorError> {
    let s_tmp = st.alloc_temp_i64();
    let e_tmp = st.alloc_temp_i64();
    let st_tmp = st.alloc_temp_i64();
    emit_expr(f, st, bounds.0)?;
    f.instruction(&Instruction::LocalSet(s_tmp));
    let s_gc = super::wasm_expr_may_gc(bounds.1) || super::wasm_expr_may_gc(bounds.2);
    if s_gc {
        st.emit_temp_root_push_local(f, s_tmp);
    }
    emit_expr(f, st, bounds.1)?;
    f.instruction(&Instruction::LocalSet(e_tmp));
    let e_gc = super::wasm_expr_may_gc(bounds.2);
    if e_gc {
        st.emit_temp_root_push_local(f, e_tmp);
    }
    emit_expr(f, st, bounds.2)?;
    f.instruction(&Instruction::LocalSet(st_tmp));
    st.emit_temp_root_pop(f, usize::from(s_gc) + usize::from(e_gc));

    f.instruction(&Instruction::LocalGet(st.ctx_local));
    f.instruction(&Instruction::LocalGet(s_tmp));
    f.instruction(&Instruction::LocalGet(e_tmp));
    f.instruction(&Instruction::LocalGet(st_tmp));
    f.instruction(&Instruction::Call(st.helper(WasmGenHelper::ForprepCtx)));
    f.instruction(&Instruction::LocalSet(slot.mode));
    emit_check_abort(f, st);

    let off0 = JitMutatorContext::FORPREP_SCRATCH_OFFSET;
    let off1 = off0 + 8;
    let off2 = off0 + 16;

    f.instruction(&Instruction::LocalGet(slot.mode));
    f.instruction(&Instruction::I64Const(1));
    f.instruction(&Instruction::I64Eq);
    f.instruction(&Instruction::If(BlockType::Empty));
    f.instruction(&Instruction::LocalGet(st.ctx_local));
    f.instruction(&Instruction::I64Load(mem_arg(off0, 3)));
    f.instruction(&Instruction::LocalSet(slot.cur_i));
    f.instruction(&Instruction::LocalGet(st.ctx_local));
    f.instruction(&Instruction::I64Load(mem_arg(off1, 3)));
    f.instruction(&Instruction::LocalSet(slot.step_i));
    f.instruction(&Instruction::LocalGet(st.ctx_local));
    f.instruction(&Instruction::I64Load(mem_arg(off2, 3)));
    f.instruction(&Instruction::LocalSet(slot.rem_i));
    f.instruction(&Instruction::Else);
    f.instruction(&Instruction::LocalGet(slot.mode));
    f.instruction(&Instruction::I64Const(2));
    f.instruction(&Instruction::I64Eq);
    f.instruction(&Instruction::If(BlockType::Empty));
    f.instruction(&Instruction::LocalGet(st.ctx_local));
    f.instruction(&Instruction::F64Load(mem_arg(off0, 3)));
    f.instruction(&Instruction::LocalSet(slot.cur_f));
    f.instruction(&Instruction::LocalGet(st.ctx_local));
    f.instruction(&Instruction::F64Load(mem_arg(off1, 3)));
    f.instruction(&Instruction::LocalSet(slot.lim_f));
    f.instruction(&Instruction::LocalGet(st.ctx_local));
    f.instruction(&Instruction::F64Load(mem_arg(off2, 3)));
    f.instruction(&Instruction::LocalSet(slot.step_f));
    f.instruction(&Instruction::End);
    f.instruction(&Instruction::End);
    Ok(())
}

fn emit_for_bind_op(
    f: &mut Function,
    st: &mut WasmFuncEmit<'_>,
    loop_var: u32,
    slot: ForSlotLocals,
) {
    f.instruction(&Instruction::LocalGet(slot.mode));
    f.instruction(&Instruction::I64Const(1));
    f.instruction(&Instruction::I64Eq);
    f.instruction(&Instruction::If(BlockType::Result(ValType::I64)));
    emit_box_int_guard(f, st, slot.cur_i);
    f.instruction(&Instruction::Else);
    let raw_tmp = st.alloc_temp_i64();
    f.instruction(&Instruction::LocalGet(slot.cur_f));
    super::table_loops::emit_wasm_box_f64_on_stack(f, raw_tmp);
    f.instruction(&Instruction::End);
    st.emit_set_var(f, loop_var);
}

fn emit_float_in_bounds(f: &mut Function, slot: ForSlotLocals) {
    f.instruction(&Instruction::LocalGet(slot.step_f));
    f.instruction(&Instruction::F64Const(0.0.into()));
    f.instruction(&Instruction::F64Gt);
    f.instruction(&Instruction::If(BlockType::Result(ValType::I32)));
    f.instruction(&Instruction::LocalGet(slot.cur_f));
    f.instruction(&Instruction::LocalGet(slot.lim_f));
    f.instruction(&Instruction::F64Le);
    f.instruction(&Instruction::Else);
    f.instruction(&Instruction::LocalGet(slot.cur_f));
    f.instruction(&Instruction::LocalGet(slot.lim_f));
    f.instruction(&Instruction::F64Ge);
    f.instruction(&Instruction::End);
}

fn emit_for_step_term(
    f: &mut Function,
    st: &mut WasmFuncEmit<'_>,
    slot: ForSlotLocals,
    body_bb: usize,
    after_bb: usize,
    pc_local: u32,
) {
    f.instruction(&Instruction::LocalGet(slot.mode));
    f.instruction(&Instruction::I64Const(1));
    f.instruction(&Instruction::I64Eq);
    f.instruction(&Instruction::If(BlockType::Empty));
    f.instruction(&Instruction::LocalGet(slot.rem_i));
    f.instruction(&Instruction::I64Eqz);
    f.instruction(&Instruction::If(BlockType::Empty));
    f.instruction(&Instruction::I32Const(after_bb as i32));
    f.instruction(&Instruction::LocalSet(pc_local));
    f.instruction(&Instruction::Else);
    emit_loop_fuel_check(f, st);
    f.instruction(&Instruction::LocalGet(slot.rem_i));
    f.instruction(&Instruction::I64Const(1));
    f.instruction(&Instruction::I64Sub);
    f.instruction(&Instruction::LocalSet(slot.rem_i));
    f.instruction(&Instruction::LocalGet(slot.cur_i));
    f.instruction(&Instruction::LocalGet(slot.step_i));
    f.instruction(&Instruction::I64Add);
    f.instruction(&Instruction::LocalSet(slot.cur_i));
    f.instruction(&Instruction::I32Const(body_bb as i32));
    f.instruction(&Instruction::LocalSet(pc_local));
    f.instruction(&Instruction::End);
    f.instruction(&Instruction::Else);
    f.instruction(&Instruction::LocalGet(slot.cur_f));
    f.instruction(&Instruction::LocalGet(slot.step_f));
    f.instruction(&Instruction::F64Add);
    f.instruction(&Instruction::LocalSet(slot.cur_f));
    emit_float_in_bounds(f, slot);
    f.instruction(&Instruction::If(BlockType::Empty));
    emit_loop_fuel_check(f, st);
    f.instruction(&Instruction::I32Const(body_bb as i32));
    f.instruction(&Instruction::LocalSet(pc_local));
    f.instruction(&Instruction::Else);
    f.instruction(&Instruction::I32Const(after_bb as i32));
    f.instruction(&Instruction::LocalSet(pc_local));
    f.instruction(&Instruction::End);
    f.instruction(&Instruction::End);
}

/// Lowers a function containing Lua 5.4 `goto`/`::label::` statements via a flat CFG basic-block
/// `loop` + `br_table` dispatcher so arbitrary forward and backward jumps validate in Wasm 2.0.
pub(super) fn emit_stmts_with_labels(
    f: &mut Function,
    st: &mut WasmFuncEmit<'_>,
    stmts: &[GeneralStmt],
) -> Result<(), JitMutatorError> {
    let mut cfg = LabelCfgBuilder::new();
    let entry = cfg.new_block();
    let exit = cfg.new_block();
    let tail = cfg.lower_list(entry, stmts, exit, None);
    cfg.set_term(tail, CfgTerm::Jump(exit));
    cfg.resolve_gotos();

    let for_slots: Vec<ForSlotLocals> = (0..cfg.for_slot_count)
        .map(|_| ForSlotLocals {
            mode: st.alloc_temp_i64(),
            cur_i: st.alloc_temp_i64(),
            step_i: st.alloc_temp_i64(),
            rem_i: st.alloc_temp_i64(),
            cur_f: st.alloc_temp_f64(),
            lim_f: st.alloc_temp_f64(),
            step_f: st.alloc_temp_f64(),
        })
        .collect();
    let for_in_slots: Vec<u32> = (0..cfg.for_in_slot_count).map(|_| st.alloc_temp_i64()).collect();

    let n_blocks = cfg.blocks.len();
    let pc_local = st.alloc_temp_i32();
    f.instruction(&Instruction::I32Const(entry as i32));
    f.instruction(&Instruction::LocalSet(pc_local));

    f.instruction(&Instruction::Block(BlockType::Empty));
    f.instruction(&Instruction::Loop(BlockType::Empty));
    for _ in 0..n_blocks {
        f.instruction(&Instruction::Block(BlockType::Empty));
    }
    f.instruction(&Instruction::LocalGet(pc_local));
    let targets: Vec<u32> = (0..n_blocks as u32).collect();
    f.instruction(&Instruction::BrTable(targets.into(), (n_blocks + 1) as u32));

    for (bid, blk) in cfg.blocks.into_iter().enumerate() {
        f.instruction(&Instruction::End);
        if bid == exit {
            f.instruction(&Instruction::Br(n_blocks as u32 - bid as u32));
            continue;
        }
        for op in &blk.ops {
            match op {
                CfgOp::Stmt(s) => emit_stmt(f, st, s)?,
                CfgOp::ForPrep { start, end, step, slot } => {
                    emit_for_prep_op(f, st, (start, end, step), for_slots[*slot])?;
                }
                CfgOp::ForBind { loop_var, slot } => {
                    emit_for_bind_op(f, st, *loop_var, for_slots[*slot]);
                }
                CfgOp::ForInInit { iter_arg, iter_kind, closer_var, slot } => {
                    emit_expr(f, st, iter_arg)?;
                    let arg_tmp = st.alloc_temp_i64();
                    f.instruction(&Instruction::LocalSet(arg_tmp));
                    st.sync_cached_fuel(f);
                    f.instruction(&Instruction::LocalGet(st.ctx_local));
                    f.instruction(&Instruction::LocalGet(arg_tmp));
                    let kind_code = match iter_kind {
                        GeneralForInKind::Pairs => 0i64,
                        GeneralForInKind::Ipairs => 1i64,
                        GeneralForInKind::CustomCallable => 2i64,
                    };
                    f.instruction(&Instruction::I64Const(kind_code));
                    f.instruction(&Instruction::Call(st.helper(WasmGenHelper::IterInit)));
                    f.instruction(&Instruction::LocalSet(for_in_slots[*slot]));
                    st.reload_cached_fuel(f);
                    emit_check_abort(f, st);
                    if let Some(cv) = closer_var {
                        f.instruction(&Instruction::LocalGet(st.ctx_local));
                        f.instruction(&Instruction::I64Load(mem_arg(
                            JitMutatorContext::LAST_ITER_CLOSER_OFFSET,
                            3,
                        )));
                        st.emit_set_var(f, *cv);
                    }
                }
                CfgOp::ForInRelease { slot } => {
                    f.instruction(&Instruction::LocalGet(st.ctx_local));
                    f.instruction(&Instruction::LocalGet(for_in_slots[*slot]));
                    f.instruction(&Instruction::Call(st.helper(WasmGenHelper::IterRelease)));
                }
                CfgOp::FinishPreambleInit => {
                    f.instruction(&Instruction::LocalGet(st.ctx_local));
                    f.instruction(&Instruction::Call(st.helper(WasmGenHelper::FinishPreambleInit)));
                    emit_check_abort(f, st);
                }
            }
        }
        emit_cfg_term(f, st, blk.term, (bid, exit, n_blocks, pc_local), &for_slots, &for_in_slots)?;
    }
    f.instruction(&Instruction::End); // Loop
    f.instruction(&Instruction::End); // Exit Block
    Ok(())
}

fn emit_for_entry_check_term(
    f: &mut Function,
    st: &mut WasmFuncEmit<'_>,
    sl: ForSlotLocals,
    body_bb: usize,
    after_bb: usize,
    pc_local: u32,
) {
    f.instruction(&Instruction::LocalGet(sl.mode));
    f.instruction(&Instruction::I64Const(1));
    f.instruction(&Instruction::I64Eq);
    f.instruction(&Instruction::If(BlockType::Empty));
    emit_loop_fuel_check(f, st);
    f.instruction(&Instruction::I32Const(body_bb as i32));
    f.instruction(&Instruction::LocalSet(pc_local));
    f.instruction(&Instruction::Else);
    f.instruction(&Instruction::LocalGet(sl.mode));
    f.instruction(&Instruction::I64Const(2));
    f.instruction(&Instruction::I64Eq);
    f.instruction(&Instruction::If(BlockType::Empty));
    emit_float_in_bounds(f, sl);
    f.instruction(&Instruction::If(BlockType::Empty));
    emit_loop_fuel_check(f, st);
    f.instruction(&Instruction::I32Const(body_bb as i32));
    f.instruction(&Instruction::LocalSet(pc_local));
    f.instruction(&Instruction::Else);
    f.instruction(&Instruction::I32Const(after_bb as i32));
    f.instruction(&Instruction::LocalSet(pc_local));
    f.instruction(&Instruction::End);
    f.instruction(&Instruction::Else);
    f.instruction(&Instruction::I32Const(after_bb as i32));
    f.instruction(&Instruction::LocalSet(pc_local));
    f.instruction(&Instruction::End);
    f.instruction(&Instruction::End);
}

fn emit_for_in_step_term(
    f: &mut Function,
    st: &mut WasmFuncEmit<'_>,
    slot_local: u32,
    key_var: u32,
    val_vars: &[u32],
    (body_bb, release_bb, pc_local): (usize, usize, u32),
) {
    emit_loop_fuel_check(f, st);
    st.sync_cached_fuel(f);
    f.instruction(&Instruction::LocalGet(st.ctx_local));
    f.instruction(&Instruction::LocalGet(slot_local));
    f.instruction(&Instruction::Call(st.helper(WasmGenHelper::IterNext)));
    let k_tmp = st.alloc_temp_i64();
    f.instruction(&Instruction::LocalSet(k_tmp));
    st.reload_cached_fuel(f);
    emit_check_abort(f, st);
    f.instruction(&Instruction::LocalGet(k_tmp));
    f.instruction(&Instruction::I64Const(DYN_NIL as i64));
    f.instruction(&Instruction::I64Eq);
    f.instruction(&Instruction::If(BlockType::Empty));
    f.instruction(&Instruction::I32Const(release_bb as i32));
    f.instruction(&Instruction::LocalSet(pc_local));
    f.instruction(&Instruction::Else);
    f.instruction(&Instruction::LocalGet(k_tmp));
    st.emit_set_var(f, key_var);
    for (idx, vv) in val_vars.iter().enumerate() {
        f.instruction(&Instruction::LocalGet(st.ctx_local));
        f.instruction(&Instruction::I64Const(idx as i64));
        f.instruction(&Instruction::Call(st.helper(WasmGenHelper::GetMultiRet)));
        st.emit_set_var(f, *vv);
    }
    f.instruction(&Instruction::I32Const(body_bb as i32));
    f.instruction(&Instruction::LocalSet(pc_local));
    f.instruction(&Instruction::End);
}

fn emit_cfg_term(
    f: &mut Function,
    st: &mut WasmFuncEmit<'_>,
    term: CfgTerm,
    (bid, exit, n_blocks, pc_local): (usize, usize, usize, u32),
    for_slots: &[ForSlotLocals],
    for_in_slots: &[u32],
) -> Result<(), JitMutatorError> {
    let loop_rel = (n_blocks - 1 - bid) as u32;
    match term {
        CfgTerm::Jump(target) => {
            if target <= bid {
                emit_loop_fuel_check(f, st);
            }
            f.instruction(&Instruction::I32Const(target as i32));
            f.instruction(&Instruction::LocalSet(pc_local));
            f.instruction(&Instruction::Br(loop_rel));
        }
        CfgTerm::BranchCond { cond, then_bb, else_bb } => {
            emit_expr(f, st, &cond)?;
            emit_is_truthy(f);
            f.instruction(&Instruction::If(BlockType::Empty));
            if then_bb <= bid {
                emit_loop_fuel_check(f, st);
            }
            f.instruction(&Instruction::I32Const(then_bb as i32));
            f.instruction(&Instruction::LocalSet(pc_local));
            f.instruction(&Instruction::Else);
            if else_bb <= bid {
                emit_loop_fuel_check(f, st);
            }
            f.instruction(&Instruction::I32Const(else_bb as i32));
            f.instruction(&Instruction::LocalSet(pc_local));
            f.instruction(&Instruction::End);
            f.instruction(&Instruction::Br(loop_rel));
        }
        CfgTerm::ForEntryCheck { slot, body_bb, after_bb } => {
            emit_for_entry_check_term(f, st, for_slots[slot], body_bb, after_bb, pc_local);
            f.instruction(&Instruction::Br(loop_rel));
        }
        CfgTerm::ForStep { slot, body_bb, after_bb } => {
            emit_for_step_term(f, st, for_slots[slot], body_bb, after_bb, pc_local);
            f.instruction(&Instruction::Br(loop_rel));
        }
        CfgTerm::BranchPreambleNotHydrated { then_bb, else_bb } => {
            f.instruction(&Instruction::LocalGet(st.ctx_local));
            f.instruction(&Instruction::I32Load8U(mem_arg(
                JitMutatorContext::PREAMBLE_HYDRATED_OFFSET,
                0,
            )));
            f.instruction(&Instruction::I32Eqz);
            f.instruction(&Instruction::If(BlockType::Empty));
            f.instruction(&Instruction::I32Const(then_bb as i32));
            f.instruction(&Instruction::LocalSet(pc_local));
            f.instruction(&Instruction::Else);
            f.instruction(&Instruction::I32Const(else_bb as i32));
            f.instruction(&Instruction::LocalSet(pc_local));
            f.instruction(&Instruction::End);
            f.instruction(&Instruction::Br(loop_rel));
        }
        CfgTerm::ForInEntryCheck { slot, step_bb, after_bb } => {
            f.instruction(&Instruction::LocalGet(for_in_slots[slot]));
            f.instruction(&Instruction::I64Const(-1));
            f.instruction(&Instruction::I64Eq);
            f.instruction(&Instruction::If(BlockType::Empty));
            f.instruction(&Instruction::I32Const(after_bb as i32));
            f.instruction(&Instruction::LocalSet(pc_local));
            f.instruction(&Instruction::Else);
            f.instruction(&Instruction::I32Const(step_bb as i32));
            f.instruction(&Instruction::LocalSet(pc_local));
            f.instruction(&Instruction::End);
            f.instruction(&Instruction::Br(loop_rel));
        }
        CfgTerm::ForInStep { slot, key_var, val_vars, body_bb, release_bb } => {
            emit_for_in_step_term(
                f,
                st,
                for_in_slots[slot],
                key_var,
                &val_vars,
                (body_bb, release_bb, pc_local),
            );
            f.instruction(&Instruction::Br(loop_rel));
        }
        CfgTerm::UnresolvedGoto(_) => {
            f.instruction(&Instruction::I32Const(exit as i32));
            f.instruction(&Instruction::LocalSet(pc_local));
            f.instruction(&Instruction::Br(loop_rel));
        }
    }
    Ok(())
}
