//! Unboxed 64-bit integer `ForRange` loop specialization (with range-guarded `% d` reduction)
//! and private direct-`call` unboxed `i64` self-recursion for the Tier-B WebAssembly 2.0 JIT.

use std::collections::{HashMap, HashSet};

use cit::wasm::wasm_encoder::{BlockType, Function, Instruction, ValType};

use super::super::fast_types::{CLOSURE_TAG_HI_S, MULTI_RET_ONE};
use super::super::self_rec_analysis::SelfRecPlan;
use super::super::vm_meta::{
    FRAME_TAG_BUILTIN_BIT, FRAME_TAG_LUA_FLAGS_MASK, FRAME_TAG_MAIN_CHUNK,
};
use super::super::{
    GeneralExpr, GeneralFuncIr, GeneralStmt, DYN_NIL, INT48_PREFIX_VAL, MAX_LUA_CALL_DEPTH,
};
use super::expr::{emit_box_int_guard, mem_arg};
use super::helpers::{WasmGenHelper, WasmHelperIds};
use super::WasmFuncEmit;
use crate::jit::mutator_jit::lua_parser::LuaTok;
use crate::jit::mutator_jit::{JitMutatorContext, JitMutatorError, JIT_STATUS_TIMEOUT};

const MAX_WASM_INT_LOOP_STMTS: usize = 8;
pub(super) const INT48_TAG_HI_I64: i64 = (INT48_PREFIX_VAL as i64) >> 48;

struct WasmIntLoopPlan {
    acc_vars: Vec<u32>,
    live_in: Vec<u32>,
    bounded_mod: Option<WasmBoundedMod>,
}

struct WasmBoundedMod {
    acc_var: u32,
    mod_stmt_idx: usize,
    modulus: i64,
    mul_k: i64,
    add_c: i64,
}

#[derive(Clone, Copy)]
enum SymLin {
    Lin { k: i64, c: i64 },
    AccPlus { acc: u32, k: i64, c: i64 },
}

fn check_pure_i64_expr(expr: &GeneralExpr, used_vars: &mut HashSet<u32>) -> bool {
    match expr {
        GeneralExpr::Int(_) => true,
        GeneralExpr::Var(v) => {
            used_vars.insert(*v);
            true
        }
        GeneralExpr::SingleVal(inner)
        | GeneralExpr::Unary { op: LuaTok::Minus | LuaTok::Tilde, expr: inner } => {
            check_pure_i64_expr(inner, used_vars)
        }
        GeneralExpr::Binary {
            op:
                LuaTok::Plus
                | LuaTok::Minus
                | LuaTok::Star
                | LuaTok::Amp
                | LuaTok::Pipe
                | LuaTok::Tilde
                | LuaTok::Shl
                | LuaTok::Shr,
            lhs,
            rhs,
        } => check_pure_i64_expr(lhs, used_vars) && check_pure_i64_expr(rhs, used_vars),
        GeneralExpr::Binary { op: LuaTok::FloorDiv | LuaTok::Percent, lhs, rhs } => {
            matches!(**rhs, GeneralExpr::Int(d) if d > 0) && check_pure_i64_expr(lhs, used_vars)
        }
        _ => false,
    }
}

fn eval_sym_lin(
    expr: &GeneralExpr,
    loop_var: u32,
    live_in: &[u32],
    temps: &HashMap<u32, SymLin>,
) -> Option<SymLin> {
    match expr {
        GeneralExpr::Int(c) if *c >= 0 => Some(SymLin::Lin { k: 0, c: *c }),
        GeneralExpr::Var(v) if *v == loop_var => Some(SymLin::Lin { k: 1, c: 0 }),
        GeneralExpr::Var(v) => temps
            .get(v)
            .copied()
            .or_else(|| live_in.contains(v).then_some(SymLin::AccPlus { acc: *v, k: 0, c: 0 })),
        GeneralExpr::Binary { op: LuaTok::Star, lhs, rhs } => {
            match (
                eval_sym_lin(lhs, loop_var, live_in, temps)?,
                eval_sym_lin(rhs, loop_var, live_in, temps)?,
            ) {
                (SymLin::Lin { k: 0, c: m }, SymLin::Lin { k, c })
                | (SymLin::Lin { k, c }, SymLin::Lin { k: 0, c: m }) => {
                    Some(SymLin::Lin { k: k.checked_mul(m)?, c: c.checked_mul(m)? })
                }
                _ => None,
            }
        }
        GeneralExpr::Binary { op: LuaTok::Plus, lhs, rhs } => {
            match (
                eval_sym_lin(lhs, loop_var, live_in, temps)?,
                eval_sym_lin(rhs, loop_var, live_in, temps)?,
            ) {
                (SymLin::Lin { k: k1, c: c1 }, SymLin::Lin { k: k2, c: c2 }) => {
                    Some(SymLin::Lin { k: k1.checked_add(k2)?, c: c1.checked_add(c2)? })
                }
                (SymLin::AccPlus { acc, k: k1, c: c1 }, SymLin::Lin { k: k2, c: c2 })
                | (SymLin::Lin { k: k2, c: c2 }, SymLin::AccPlus { acc, k: k1, c: c1 }) => {
                    Some(SymLin::AccPlus { acc, k: k1.checked_add(k2)?, c: c1.checked_add(c2)? })
                }
                _ => None,
            }
        }
        _ => None,
    }
}

fn find_wasm_bounded_mod(
    loop_var: u32,
    live_in: &[u32],
    body: &[GeneralStmt],
) -> Option<WasmBoundedMod> {
    let mut counts: HashMap<u32, usize> = HashMap::new();
    for s in body {
        if let GeneralStmt::AssignVar { var, .. } = s {
            *counts.entry(*var).or_insert(0) += 1;
        }
    }
    let mut temps: HashMap<u32, SymLin> = HashMap::new();
    let mut found = None;
    for (idx, s) in body.iter().enumerate() {
        if s.is_meta() {
            continue;
        }
        let GeneralStmt::AssignVar { var, expr } = s else { return None };
        if let GeneralExpr::Binary { op: LuaTok::Percent, lhs, rhs } = expr {
            if let GeneralExpr::Int(d) = **rhs {
                if (2..=i64::MAX / 2).contains(&d)
                    && !(d as u64).is_power_of_two()
                    && live_in.contains(var)
                    && counts.get(var).copied() == Some(1)
                {
                    if let Some(SymLin::AccPlus { acc, k, c }) =
                        eval_sym_lin(lhs, loop_var, live_in, &temps)
                    {
                        if acc == *var && c <= d {
                            found = Some(WasmBoundedMod {
                                acc_var: acc,
                                mod_stmt_idx: idx,
                                modulus: d,
                                mul_k: k,
                                add_c: c,
                            });
                            temps.remove(var);
                            continue;
                        }
                    }
                }
            }
        }
        if let Some(sym) = eval_sym_lin(expr, loop_var, live_in, &temps) {
            temps.insert(*var, sym);
        } else {
            temps.remove(var);
        }
    }
    found
}

fn analyze_wasm_int_loop(loop_var: u32, body: &[GeneralStmt]) -> Option<WasmIntLoopPlan> {
    let real_count = body.iter().filter(|s| !s.is_meta()).count();
    if real_count == 0 || real_count > MAX_WASM_INT_LOOP_STMTS {
        return None;
    }
    let mut assigned = HashSet::new();
    let mut live_in_set = HashSet::new();
    for s in body {
        if s.is_meta() {
            continue;
        }
        let GeneralStmt::AssignVar { var, expr } = s else { return None };
        if *var == loop_var {
            return None;
        }
        let mut used = HashSet::new();
        if !check_pure_i64_expr(expr, &mut used) {
            return None;
        }
        for u in used {
            if u != loop_var && !assigned.contains(&u) {
                live_in_set.insert(u);
            }
        }
        assigned.insert(*var);
    }
    let mut acc_vars: Vec<u32> = assigned.into_iter().collect();
    acc_vars.sort_unstable();
    let mut live_in: Vec<u32> = live_in_set.into_iter().collect();
    live_in.sort_unstable();
    let bounded_mod = find_wasm_bounded_mod(loop_var, &live_in, body);
    Some(WasmIntLoopPlan { acc_vars, live_in, bounded_mod })
}

pub(super) fn emit_wasm_is_int48(f: &mut Function, dyn_local: u32) {
    f.instruction(&Instruction::LocalGet(dyn_local));
    f.instruction(&Instruction::I64Const(48));
    f.instruction(&Instruction::I64ShrS);
    f.instruction(&Instruction::I64Const(INT48_TAG_HI_I64));
    f.instruction(&Instruction::I64Eq);
}

pub(super) fn emit_wasm_unbox_int48(f: &mut Function, dyn_local: u32) {
    f.instruction(&Instruction::LocalGet(dyn_local));
    f.instruction(&Instruction::I64Const(16));
    f.instruction(&Instruction::I64Shl);
    f.instruction(&Instruction::I64Const(16));
    f.instruction(&Instruction::I64ShrS);
}

pub(super) fn emit_wasm_i64_divmod(f: &mut Function, d: i64, is_mod: bool, tmp_l: u32, tmp_r: u32) {
    if d == 1 {
        if is_mod {
            f.instruction(&Instruction::Drop);
            f.instruction(&Instruction::I64Const(0));
        }
        return;
    }
    if (d as u64).is_power_of_two() {
        if is_mod {
            f.instruction(&Instruction::I64Const(d - 1));
            f.instruction(&Instruction::I64And);
        } else {
            f.instruction(&Instruction::I64Const((d as u64).trailing_zeros() as i64));
            f.instruction(&Instruction::I64ShrS);
        }
        return;
    }
    f.instruction(&Instruction::LocalTee(tmp_l));
    f.instruction(&Instruction::I64Const(d));
    if is_mod {
        f.instruction(&Instruction::I64RemS);
        f.instruction(&Instruction::LocalTee(tmp_r));
        f.instruction(&Instruction::I64Const(d));
        f.instruction(&Instruction::I64Add);
        f.instruction(&Instruction::LocalGet(tmp_r));
        f.instruction(&Instruction::LocalGet(tmp_r));
        f.instruction(&Instruction::I64Const(0));
        f.instruction(&Instruction::I64LtS);
        f.instruction(&Instruction::Select);
    } else {
        f.instruction(&Instruction::I64DivS);
        f.instruction(&Instruction::LocalTee(tmp_r));
        f.instruction(&Instruction::I64Const(1));
        f.instruction(&Instruction::I64Sub);
        f.instruction(&Instruction::LocalGet(tmp_r));
        f.instruction(&Instruction::LocalGet(tmp_l));
        f.instruction(&Instruction::LocalGet(tmp_r));
        f.instruction(&Instruction::I64Const(d));
        f.instruction(&Instruction::I64Mul);
        f.instruction(&Instruction::I64Sub);
        f.instruction(&Instruction::I64Const(0));
        f.instruction(&Instruction::I64LtS);
        f.instruction(&Instruction::Select);
    }
}

pub(super) fn emit_wasm_i64_shift(f: &mut Function, is_left: bool, lv_loc: u32, rv_loc: u32) {
    f.instruction(&Instruction::LocalSet(rv_loc));
    f.instruction(&Instruction::LocalSet(lv_loc));
    f.instruction(&Instruction::LocalGet(rv_loc));
    f.instruction(&Instruction::I64Const(0));
    f.instruction(&Instruction::I64GeS);
    f.instruction(&Instruction::If(BlockType::Result(ValType::I64)));
    f.instruction(&Instruction::LocalGet(rv_loc));
    f.instruction(&Instruction::I64Const(64));
    f.instruction(&Instruction::I64LtU);
    f.instruction(&Instruction::If(BlockType::Result(ValType::I64)));
    f.instruction(&Instruction::LocalGet(lv_loc));
    f.instruction(&Instruction::LocalGet(rv_loc));
    f.instruction(if is_left { &Instruction::I64Shl } else { &Instruction::I64ShrU });
    f.instruction(&Instruction::Else);
    f.instruction(&Instruction::I64Const(0));
    f.instruction(&Instruction::End);
    f.instruction(&Instruction::Else);
    f.instruction(&Instruction::I64Const(0));
    f.instruction(&Instruction::LocalGet(rv_loc));
    f.instruction(&Instruction::I64Sub);
    f.instruction(&Instruction::LocalTee(rv_loc));
    f.instruction(&Instruction::I64Const(64));
    f.instruction(&Instruction::I64LtU);
    f.instruction(&Instruction::If(BlockType::Result(ValType::I64)));
    f.instruction(&Instruction::LocalGet(lv_loc));
    f.instruction(&Instruction::LocalGet(rv_loc));
    f.instruction(if is_left { &Instruction::I64ShrU } else { &Instruction::I64Shl });
    f.instruction(&Instruction::Else);
    f.instruction(&Instruction::I64Const(0));
    f.instruction(&Instruction::End);
    f.instruction(&Instruction::End);
}

fn emit_wasm_i64_expr(
    f: &mut Function,
    expr: &GeneralExpr,
    var_locals: &HashMap<u32, u32>,
    tmp_a: u32,
    tmp_b: u32,
) {
    match expr {
        GeneralExpr::Int(i) => {
            f.instruction(&Instruction::I64Const(*i));
        }
        GeneralExpr::Var(v) => {
            f.instruction(&Instruction::LocalGet(var_locals[v]));
        }
        GeneralExpr::SingleVal(inner) => emit_wasm_i64_expr(f, inner, var_locals, tmp_a, tmp_b),
        GeneralExpr::Unary { op: LuaTok::Minus, expr: inner } => {
            f.instruction(&Instruction::I64Const(0));
            emit_wasm_i64_expr(f, inner, var_locals, tmp_a, tmp_b);
            f.instruction(&Instruction::I64Sub);
        }
        GeneralExpr::Unary { op: LuaTok::Tilde, expr: inner } => {
            emit_wasm_i64_expr(f, inner, var_locals, tmp_a, tmp_b);
            f.instruction(&Instruction::I64Const(-1));
            f.instruction(&Instruction::I64Xor);
        }
        GeneralExpr::Binary { op: op @ (LuaTok::FloorDiv | LuaTok::Percent), lhs, rhs } => {
            emit_wasm_i64_expr(f, lhs, var_locals, tmp_a, tmp_b);
            if let GeneralExpr::Int(d) = **rhs {
                emit_wasm_i64_divmod(f, d, *op == LuaTok::Percent, tmp_a, tmp_b);
            }
        }
        GeneralExpr::Binary { op, lhs, rhs } => {
            emit_wasm_i64_expr(f, lhs, var_locals, tmp_a, tmp_b);
            emit_wasm_i64_expr(f, rhs, var_locals, tmp_a, tmp_b);
            match op {
                LuaTok::Plus => {
                    f.instruction(&Instruction::I64Add);
                }
                LuaTok::Minus => {
                    f.instruction(&Instruction::I64Sub);
                }
                LuaTok::Star => {
                    f.instruction(&Instruction::I64Mul);
                }
                LuaTok::Amp => {
                    f.instruction(&Instruction::I64And);
                }
                LuaTok::Pipe => {
                    f.instruction(&Instruction::I64Or);
                }
                LuaTok::Tilde => {
                    f.instruction(&Instruction::I64Xor);
                }
                LuaTok::Shl => emit_wasm_i64_shift(f, true, tmp_a, tmp_b),
                LuaTok::Shr => emit_wasm_i64_shift(f, false, tmp_a, tmp_b),
                _ => {}
            }
        }
        _ => {}
    }
}

fn emit_wasm_int_loop_body(
    f: &mut Function,
    body: &[GeneralStmt],
    var_locals: &HashMap<u32, u32>,
    (cur_i, step_i, rem_i, tmp_a, tmp_b): (u32, u32, u32, u32, u32),
    bounded_mod: Option<(usize, i64)>,
) {
    f.instruction(&Instruction::Loop(BlockType::Empty));
    for (idx, s) in body.iter().enumerate() {
        if s.is_meta() {
            continue;
        }
        if let GeneralStmt::AssignVar { var, expr } = s {
            if let Some((m_idx, d)) = bounded_mod {
                if idx == m_idx {
                    if let GeneralExpr::Binary { op: LuaTok::Percent, lhs, .. } = expr {
                        emit_wasm_i64_expr(f, lhs, var_locals, tmp_a, tmp_b);
                        f.instruction(&Instruction::LocalTee(tmp_a));
                        f.instruction(&Instruction::I64Const(d));
                        f.instruction(&Instruction::I64Sub);
                        f.instruction(&Instruction::LocalGet(tmp_a));
                        f.instruction(&Instruction::LocalGet(tmp_a));
                        f.instruction(&Instruction::I64Const(d));
                        f.instruction(&Instruction::I64GeS);
                        f.instruction(&Instruction::Select);
                        f.instruction(&Instruction::LocalSet(var_locals[var]));
                        continue;
                    }
                }
            }
            emit_wasm_i64_expr(f, expr, var_locals, tmp_a, tmp_b);
            f.instruction(&Instruction::LocalSet(var_locals[var]));
        }
    }
    f.instruction(&Instruction::LocalGet(rem_i));
    f.instruction(&Instruction::I64Const(0));
    f.instruction(&Instruction::I64Ne);
    f.instruction(&Instruction::If(BlockType::Empty));
    f.instruction(&Instruction::LocalGet(rem_i));
    f.instruction(&Instruction::I64Const(1));
    f.instruction(&Instruction::I64Sub);
    f.instruction(&Instruction::LocalSet(rem_i));
    f.instruction(&Instruction::LocalGet(cur_i));
    f.instruction(&Instruction::LocalGet(step_i));
    f.instruction(&Instruction::I64Add);
    f.instruction(&Instruction::LocalSet(cur_i));
    f.instruction(&Instruction::Br(1));
    f.instruction(&Instruction::End);
    f.instruction(&Instruction::End);
}

fn emit_wasm_bounded_mod_cond(
    f: &mut Function,
    bm: &WasmBoundedMod,
    acc_loc: u32,
    (cur_i, step_i, rem_i): (u32, u32, u32),
) {
    f.instruction(&Instruction::LocalGet(acc_loc));
    f.instruction(&Instruction::I64Const(bm.modulus));
    f.instruction(&Instruction::I64LtU);
    if bm.mul_k == 0 {
        return;
    }
    let max_i = (bm.modulus - bm.add_c) / bm.mul_k;
    f.instruction(&Instruction::LocalGet(step_i));
    f.instruction(&Instruction::I64Const(0));
    f.instruction(&Instruction::I64GtS);
    f.instruction(&Instruction::I32And);
    f.instruction(&Instruction::LocalGet(cur_i));
    f.instruction(&Instruction::I64Const(0));
    f.instruction(&Instruction::I64GeS);
    f.instruction(&Instruction::I32And);
    f.instruction(&Instruction::LocalGet(cur_i));
    f.instruction(&Instruction::I64Const(max_i));
    f.instruction(&Instruction::I64LeS);
    f.instruction(&Instruction::I32And);
    f.instruction(&Instruction::If(BlockType::Result(ValType::I32)));
    f.instruction(&Instruction::LocalGet(rem_i));
    f.instruction(&Instruction::I64Const(max_i));
    f.instruction(&Instruction::LocalGet(cur_i));
    f.instruction(&Instruction::I64Sub);
    f.instruction(&Instruction::LocalGet(step_i));
    f.instruction(&Instruction::I64DivU);
    f.instruction(&Instruction::I64LeU);
    f.instruction(&Instruction::Else);
    f.instruction(&Instruction::I32Const(0));
    f.instruction(&Instruction::End);
}

/// Emits an unboxed `i64` fast path around `emit_for_range_int` (zero `wasm_frame_roots` writes,
/// single precharged fuel check, and branchless bounded `% d` reduction), opening an `Else` branch
/// when returning `true` for the caller to emit the boxed fallback and closing `End`.
pub(super) fn try_begin_wasm_fast_int_for_range(
    f: &mut Function,
    st: &mut WasmFuncEmit<'_>,
    loop_var: u32,
    (cur_i, step_i, rem_i): (u32, u32, u32),
    body: &[GeneralStmt],
) -> bool {
    let Some(plan) = analyze_wasm_int_loop(loop_var, body) else {
        return false;
    };
    let tmp_a = st.alloc_temp_i64();
    let tmp_b = st.alloc_temp_i64();
    let fuel_tmp = st.alloc_temp_i64();
    // Guard: hook_mask == 0 && all live-in vars are int48 && fuel > rem_i + 1 (no overflow).
    f.instruction(&Instruction::LocalGet(st.ctx_local));
    f.instruction(&Instruction::I32Load8U(mem_arg(JitMutatorContext::HOOK_MASK_OFFSET, 0)));
    f.instruction(&Instruction::I32Eqz);
    for &lv in &plan.live_in {
        emit_wasm_is_int48(f, st.var_local(lv));
        f.instruction(&Instruction::I32And);
    }
    f.instruction(&Instruction::LocalGet(rem_i));
    f.instruction(&Instruction::I64Const(i64::MAX - 1));
    f.instruction(&Instruction::I64LtU);
    f.instruction(&Instruction::I32And);
    if let Some(fl) = st.fuel_local {
        f.instruction(&Instruction::LocalGet(fl));
    } else {
        f.instruction(&Instruction::LocalGet(st.ctx_local));
        f.instruction(&Instruction::I64Load(mem_arg(JitMutatorContext::FUEL_OFFSET, 3)));
    }
    f.instruction(&Instruction::LocalTee(fuel_tmp));
    f.instruction(&Instruction::LocalGet(rem_i));
    f.instruction(&Instruction::I64Const(1));
    f.instruction(&Instruction::I64Add);
    f.instruction(&Instruction::I64GtS);
    f.instruction(&Instruction::I32And);

    f.instruction(&Instruction::If(BlockType::Empty));
    // Deduct `rem_i + 1` fuel once before the loop, keeping `st.fuel_local` and `ctx.fuel` in sync.
    f.instruction(&Instruction::LocalGet(st.ctx_local));
    f.instruction(&Instruction::LocalGet(fuel_tmp));
    f.instruction(&Instruction::LocalGet(rem_i));
    f.instruction(&Instruction::I64Sub);
    f.instruction(&Instruction::I64Const(1));
    f.instruction(&Instruction::I64Sub);
    if let Some(fl) = st.fuel_local {
        f.instruction(&Instruction::LocalTee(fl));
    }
    f.instruction(&Instruction::I64Store(mem_arg(JitMutatorContext::FUEL_OFFSET, 3)));

    let mut var_locals: HashMap<u32, u32> = HashMap::new();
    var_locals.insert(loop_var, cur_i);
    for &lv in &plan.live_in {
        let loc = st.alloc_temp_i64();
        emit_wasm_unbox_int48(f, st.var_local(lv));
        f.instruction(&Instruction::LocalSet(loc));
        var_locals.insert(lv, loc);
    }
    for &av in &plan.acc_vars {
        var_locals.entry(av).or_insert_with(|| st.alloc_temp_i64());
    }

    let regs = (cur_i, step_i, rem_i, tmp_a, tmp_b);
    if let Some(ref bm) = plan.bounded_mod {
        emit_wasm_bounded_mod_cond(f, bm, var_locals[&bm.acc_var], (cur_i, step_i, rem_i));
        f.instruction(&Instruction::If(BlockType::Empty));
        emit_wasm_int_loop_body(f, body, &var_locals, regs, Some((bm.mod_stmt_idx, bm.modulus)));
        f.instruction(&Instruction::Else);
        emit_wasm_int_loop_body(f, body, &var_locals, regs, None);
        f.instruction(&Instruction::End);
    } else {
        emit_wasm_int_loop_body(f, body, &var_locals, regs, None);
    }
    for &av in &plan.acc_vars {
        emit_box_int_guard(f, st, var_locals[&av]);
        st.emit_set_var(f, av);
    }
    emit_box_int_guard(f, st, cur_i);
    st.emit_set_var(f, loop_var);
    f.instruction(&Instruction::Else);
    st.block_depth += 1;
    true
}

/// Emits a private unboxed Wasm function `(ctx: i32, p0: i64, ..., depth: i32) -> i64` for a pure
/// integer self-recursive Lua sub-function, invoking itself via direct `Instruction::Call`.
pub(super) fn emit_wasm_fast_self_rec_kernel(
    func_ir: &GeneralFuncIr,
    plan: &SelfRecPlan,
    self_fn_idx: u32,
    helpers: &WasmHelperIds,
) -> Result<Function, JitMutatorError> {
    let p_cnt = plan.param_count as u32;
    let ctx_l = 0u32;
    let depth_l = 1 + p_cnt;
    let vars_base = depth_l + 1;
    let mut var_map: HashMap<u32, u32> = HashMap::new();
    let mut next_i64 = vars_base;
    for v in 0..func_ir.num_vars {
        if !plan.callee_alias_vars.contains(&v) {
            var_map.insert(v, next_i64);
            next_i64 += 1;
        }
    }
    let tmp_a = next_i64;
    let tmp_b = next_i64 + 1;
    let fuel_l = next_i64 + 2;
    let n_i64_locals = (next_i64 + 3) - vars_base;
    let mut f = Function::new([(n_i64_locals, ValType::I64)]);
    for (i, &pv) in func_ir.param_vars.iter().enumerate() {
        if let Some(&loc) = var_map.get(&pv) {
            f.instruction(&Instruction::LocalGet(1 + i as u32));
            f.instruction(&Instruction::LocalSet(loc));
        }
    }
    let kctx = WasmSelfRecCtx {
        ctx_l,
        depth_l,
        self_fn_idx,
        call_reg_helper: helpers.try_get(WasmGenHelper::CallReg).ok_or_else(|| {
            JitMutatorError::CodegenError(String::from("unmarked CallReg Wasm helper"))
        })?,
        self_uv: plan.self_uv,
        var_map,
        alias_vars: &plan.callee_alias_vars,
        tmp_a,
        tmp_b,
        fuel_l,
    };
    emit_wrec_stmts(&mut f, &kctx, &func_ir.stmts)?;
    f.instruction(&Instruction::I64Const(0));
    f.instruction(&Instruction::End);
    Ok(f)
}

struct WasmSelfRecCtx<'a> {
    ctx_l: u32,
    depth_l: u32,
    self_fn_idx: u32,
    call_reg_helper: u32,
    self_uv: u32,
    var_map: HashMap<u32, u32>,
    alias_vars: &'a HashSet<u32>,
    tmp_a: u32,
    tmp_b: u32,
    fuel_l: u32,
}

fn emit_wrec_stmts(
    f: &mut Function,
    k: &WasmSelfRecCtx<'_>,
    stmts: &[GeneralStmt],
) -> Result<(), JitMutatorError> {
    for s in stmts {
        if s.is_meta() {
            continue;
        }
        match s {
            GeneralStmt::AssignVar { var, expr } => {
                if k.alias_vars.contains(var) {
                    continue;
                }
                emit_wrec_expr(f, k, expr)?;
                f.instruction(&Instruction::LocalSet(k.var_map[var]));
            }
            GeneralStmt::If { cond, then_body, else_body } => {
                emit_wrec_cond(f, k, cond)?;
                f.instruction(&Instruction::If(BlockType::Empty));
                emit_wrec_stmts(f, k, then_body)?;
                if !else_body.is_empty() {
                    f.instruction(&Instruction::Else);
                    emit_wrec_stmts(f, k, else_body)?;
                }
                f.instruction(&Instruction::End);
            }
            GeneralStmt::Return(exprs) => {
                emit_wrec_expr(f, k, &exprs[0])?;
                f.instruction(&Instruction::Return);
            }
            _ => {
                return Err(JitMutatorError::CodegenError(String::from(
                    "unexpected stmt in wasm self-rec kernel",
                )));
            }
        }
    }
    Ok(())
}

fn emit_wrec_expr(
    f: &mut Function,
    k: &WasmSelfRecCtx<'_>,
    expr: &GeneralExpr,
) -> Result<(), JitMutatorError> {
    match expr {
        GeneralExpr::Int(i) => {
            f.instruction(&Instruction::I64Const(*i));
        }
        GeneralExpr::Var(v) => {
            f.instruction(&Instruction::LocalGet(k.var_map[v]));
        }
        GeneralExpr::SingleVal(inner) => emit_wrec_expr(f, k, inner)?,
        GeneralExpr::Unary { op: LuaTok::Minus, expr: inner } => {
            f.instruction(&Instruction::I64Const(0));
            emit_wrec_expr(f, k, inner)?;
            f.instruction(&Instruction::I64Sub);
        }
        GeneralExpr::Unary { op: LuaTok::Tilde, expr: inner } => {
            emit_wrec_expr(f, k, inner)?;
            f.instruction(&Instruction::I64Const(-1));
            f.instruction(&Instruction::I64Xor);
        }
        GeneralExpr::Binary { op: op @ (LuaTok::FloorDiv | LuaTok::Percent), lhs, rhs } => {
            emit_wrec_expr(f, k, lhs)?;
            if let GeneralExpr::Int(d) = **rhs {
                emit_wasm_i64_divmod(f, d, *op == LuaTok::Percent, k.tmp_a, k.tmp_b);
            }
        }
        GeneralExpr::Binary { op, lhs, rhs } => {
            emit_wrec_expr(f, k, lhs)?;
            emit_wrec_expr(f, k, rhs)?;
            match op {
                LuaTok::Plus => {
                    f.instruction(&Instruction::I64Add);
                }
                LuaTok::Minus => {
                    f.instruction(&Instruction::I64Sub);
                }
                LuaTok::Star => {
                    f.instruction(&Instruction::I64Mul);
                }
                LuaTok::Amp => {
                    f.instruction(&Instruction::I64And);
                }
                LuaTok::Pipe => {
                    f.instruction(&Instruction::I64Or);
                }
                LuaTok::Tilde => {
                    f.instruction(&Instruction::I64Xor);
                }
                LuaTok::Shl => emit_wasm_i64_shift(f, true, k.tmp_a, k.tmp_b),
                LuaTok::Shr => emit_wasm_i64_shift(f, false, k.tmp_a, k.tmp_b),
                _ => {}
            }
        }
        GeneralExpr::Call { args, .. } => emit_wrec_self_call(f, k, args)?,
        _ => {
            return Err(JitMutatorError::CodegenError(String::from(
                "unexpected expr in wasm self-rec kernel",
            )));
        }
    }
    Ok(())
}

fn emit_wrec_self_call(
    f: &mut Function,
    k: &WasmSelfRecCtx<'_>,
    args: &[GeneralExpr],
) -> Result<(), JitMutatorError> {
    // Depth guard: delegate once to `CallReg` with `call_depth = MAX_LUA_CALL_DEPTH` and the live
    // self closure so runtime raises `"C stack overflow (max recursion depth 512)"`.
    f.instruction(&Instruction::LocalGet(k.depth_l));
    f.instruction(&Instruction::I32Const(MAX_LUA_CALL_DEPTH as i32));
    f.instruction(&Instruction::I32GeU);
    f.instruction(&Instruction::If(BlockType::Empty));
    f.instruction(&Instruction::LocalGet(k.ctx_l));
    f.instruction(&Instruction::LocalGet(k.depth_l));
    f.instruction(&Instruction::I32Store(mem_arg(JitMutatorContext::CALL_DEPTH_OFFSET, 2)));
    f.instruction(&Instruction::LocalGet(k.ctx_l));
    f.instruction(&Instruction::LocalGet(k.ctx_l));
    f.instruction(&Instruction::I32Load(mem_arg(JitMutatorContext::UPVALUES_PTR_OFFSET, 2)));
    f.instruction(&Instruction::LocalGet(k.ctx_l));
    f.instruction(&Instruction::I32Load(mem_arg(JitMutatorContext::UPVAL_REMAP_PTR_OFFSET, 2)));
    f.instruction(&Instruction::I32Load(mem_arg((k.self_uv as i32).saturating_mul(4), 2)));
    f.instruction(&Instruction::I32Const(3));
    f.instruction(&Instruction::I32Shl);
    f.instruction(&Instruction::I32Add);
    f.instruction(&Instruction::I64Load(mem_arg(0, 3)));
    f.instruction(&Instruction::I64Const(0));
    f.instruction(&Instruction::I64Const(DYN_NIL as i64));
    f.instruction(&Instruction::I64Const(DYN_NIL as i64));
    f.instruction(&Instruction::I64Const(DYN_NIL as i64));
    f.instruction(&Instruction::Call(k.call_reg_helper));
    f.instruction(&Instruction::Drop);
    f.instruction(&Instruction::I64Const(0));
    f.instruction(&Instruction::Return);
    f.instruction(&Instruction::End);
    // Fuel guard.
    f.instruction(&Instruction::LocalGet(k.ctx_l));
    f.instruction(&Instruction::I64Load(mem_arg(JitMutatorContext::FUEL_OFFSET, 3)));
    f.instruction(&Instruction::I64Const(1));
    f.instruction(&Instruction::I64Sub);
    f.instruction(&Instruction::LocalTee(k.fuel_l));
    f.instruction(&Instruction::I64Const(0));
    f.instruction(&Instruction::I64LeS);
    f.instruction(&Instruction::If(BlockType::Empty));
    f.instruction(&Instruction::LocalGet(k.ctx_l));
    f.instruction(&Instruction::I64Const(0));
    f.instruction(&Instruction::I64Store(mem_arg(JitMutatorContext::FUEL_OFFSET, 3)));
    f.instruction(&Instruction::LocalGet(k.ctx_l));
    f.instruction(&Instruction::I32Const(JIT_STATUS_TIMEOUT as i32));
    f.instruction(&Instruction::I32Store(mem_arg(JitMutatorContext::STATUS_OFFSET, 2)));
    f.instruction(&Instruction::I64Const(0));
    f.instruction(&Instruction::Return);
    f.instruction(&Instruction::End);
    f.instruction(&Instruction::LocalGet(k.ctx_l));
    f.instruction(&Instruction::LocalGet(k.fuel_l));
    f.instruction(&Instruction::I64Store(mem_arg(JitMutatorContext::FUEL_OFFSET, 3)));
    // Direct recursive Wasm call.
    f.instruction(&Instruction::LocalGet(k.ctx_l));
    for a in args {
        emit_wrec_expr(f, k, a)?;
    }
    f.instruction(&Instruction::LocalGet(k.depth_l));
    f.instruction(&Instruction::I32Const(1));
    f.instruction(&Instruction::I32Add);
    f.instruction(&Instruction::Call(k.self_fn_idx));
    f.instruction(&Instruction::LocalGet(k.ctx_l));
    f.instruction(&Instruction::I32Load(mem_arg(JitMutatorContext::STATUS_OFFSET, 2)));
    f.instruction(&Instruction::If(BlockType::Empty));
    f.instruction(&Instruction::I64Const(0));
    f.instruction(&Instruction::Return);
    f.instruction(&Instruction::End);
    Ok(())
}

fn emit_wrec_cond(
    f: &mut Function,
    k: &WasmSelfRecCtx<'_>,
    expr: &GeneralExpr,
) -> Result<(), JitMutatorError> {
    match expr {
        GeneralExpr::SingleVal(inner) => emit_wrec_cond(f, k, inner),
        GeneralExpr::Unary { op: LuaTok::KwNot, expr: inner } => {
            emit_wrec_cond(f, k, inner)?;
            f.instruction(&Instruction::I32Eqz);
            Ok(())
        }
        GeneralExpr::Binary { op: LuaTok::KwAnd, lhs, rhs } => {
            emit_wrec_cond(f, k, lhs)?;
            f.instruction(&Instruction::If(BlockType::Result(ValType::I32)));
            emit_wrec_cond(f, k, rhs)?;
            f.instruction(&Instruction::Else);
            f.instruction(&Instruction::I32Const(0));
            f.instruction(&Instruction::End);
            Ok(())
        }
        GeneralExpr::Binary { op: LuaTok::KwOr, lhs, rhs } => {
            emit_wrec_cond(f, k, lhs)?;
            f.instruction(&Instruction::If(BlockType::Result(ValType::I32)));
            f.instruction(&Instruction::I32Const(1));
            f.instruction(&Instruction::Else);
            emit_wrec_cond(f, k, rhs)?;
            f.instruction(&Instruction::End);
            Ok(())
        }
        GeneralExpr::Binary { op, lhs, rhs } => {
            emit_wrec_expr(f, k, lhs)?;
            emit_wrec_expr(f, k, rhs)?;
            let instr = match op {
                LuaTok::Lt => Instruction::I64LtS,
                LuaTok::LtEq => Instruction::I64LeS,
                LuaTok::Gt => Instruction::I64GtS,
                LuaTok::GtEq => Instruction::I64GeS,
                LuaTok::EqEq => Instruction::I64Eq,
                _ => Instruction::I64Ne,
            };
            f.instruction(&instr);
            Ok(())
        }
        _ => Err(JitMutatorError::CodegenError(String::from(
            "unexpected cond in wasm self-rec kernel",
        ))),
    }
}

fn emit_self_rec_pre_check(
    f: &mut Function,
    st: &WasmFuncEmit<'_>,
    param_count: usize,
    (remap_p, upvals_p, trace_p, depth_l): (u32, u32, u32, u32),
) {
    f.instruction(&Instruction::LocalGet(st.ctx_local));
    f.instruction(&Instruction::I32Load8U(mem_arg(JitMutatorContext::HOOK_MASK_OFFSET, 0)));
    f.instruction(&Instruction::I32Eqz);
    f.instruction(&Instruction::LocalGet(5));
    f.instruction(&Instruction::I64Const(param_count as i64));
    f.instruction(&Instruction::I64GeU);
    f.instruction(&Instruction::I32And);
    for i in 0..param_count {
        emit_wasm_is_int48(f, 1 + i as u32);
        f.instruction(&Instruction::I32And);
    }
    for (off, loc) in [
        (JitMutatorContext::UPVAL_REMAP_PTR_OFFSET, remap_p),
        (JitMutatorContext::UPVALUES_PTR_OFFSET, upvals_p),
        (JitMutatorContext::FRAME_TRACE_PTR_OFFSET, trace_p),
    ] {
        f.instruction(&Instruction::LocalGet(st.ctx_local));
        f.instruction(&Instruction::I32Load(mem_arg(off, 2)));
        f.instruction(&Instruction::LocalTee(loc));
        f.instruction(&Instruction::I32Const(0));
        f.instruction(&Instruction::I32Ne);
        f.instruction(&Instruction::I32And);
    }
    f.instruction(&Instruction::LocalGet(st.ctx_local));
    f.instruction(&Instruction::I32Load(mem_arg(JitMutatorContext::CALL_DEPTH_OFFSET, 2)));
    f.instruction(&Instruction::LocalTee(depth_l));
    f.instruction(&Instruction::I32Const(0));
    f.instruction(&Instruction::I32GtU);
    f.instruction(&Instruction::I32And);
    f.instruction(&Instruction::LocalGet(depth_l));
    f.instruction(&Instruction::I32Const(MAX_LUA_CALL_DEPTH as i32));
    f.instruction(&Instruction::I32LtU);
    f.instruction(&Instruction::I32And);
}

/// Emits the fast-path guard BEFORE `WasmRootsPush` at the top of an exported Wasm sub-function
/// wrapper when paired with a private unboxed `i64` self-recursive kernel `fast_fn_idx`.
pub(super) fn emit_wasm_self_rec_guard_prefix(
    f: &mut Function,
    st: &mut WasmFuncEmit<'_>,
    plan: &SelfRecPlan,
    fast_fn_idx: u32,
) {
    let remap_p = st.alloc_temp_i32();
    let upvals_p = st.alloc_temp_i32();
    let trace_p = st.alloc_temp_i32();
    let depth_l = st.alloc_temp_i32();
    let tag_l = st.alloc_temp_i32();
    let raw_res = st.alloc_temp_i64();

    emit_self_rec_pre_check(f, st, plan.param_count, (remap_p, upvals_p, trace_p, depth_l));

    f.instruction(&Instruction::If(BlockType::Empty));
    f.instruction(&Instruction::LocalGet(trace_p));
    f.instruction(&Instruction::LocalGet(depth_l));
    f.instruction(&Instruction::I32Const(1));
    f.instruction(&Instruction::I32Sub);
    f.instruction(&Instruction::I32Const(3));
    f.instruction(&Instruction::I32Shl);
    f.instruction(&Instruction::I32Add);
    f.instruction(&Instruction::I32Load(mem_arg(0, 2)));
    f.instruction(&Instruction::LocalTee(tag_l));
    f.instruction(&Instruction::I32Const(FRAME_TAG_BUILTIN_BIT as i32));
    f.instruction(&Instruction::I32And);
    f.instruction(&Instruction::I32Eqz);
    f.instruction(&Instruction::LocalGet(tag_l));
    f.instruction(&Instruction::I32Const(FRAME_TAG_MAIN_CHUNK as i32));
    f.instruction(&Instruction::I32Ne);
    f.instruction(&Instruction::I32And);
    // Compare `upvalues[upval_remap[self_uv]] == make_tagged(KIND_CLOSURE, cur_pid)`.
    f.instruction(&Instruction::LocalGet(upvals_p));
    f.instruction(&Instruction::LocalGet(remap_p));
    f.instruction(&Instruction::I32Load(mem_arg((plan.self_uv as i32).saturating_mul(4), 2)));
    f.instruction(&Instruction::I32Const(3));
    f.instruction(&Instruction::I32Shl);
    f.instruction(&Instruction::I32Add);
    f.instruction(&Instruction::I64Load(mem_arg(0, 3)));
    f.instruction(&Instruction::I64Const(CLOSURE_TAG_HI_S << 32));
    f.instruction(&Instruction::LocalGet(tag_l));
    f.instruction(&Instruction::I32Const((!FRAME_TAG_LUA_FLAGS_MASK) as i32));
    f.instruction(&Instruction::I32And);
    f.instruction(&Instruction::I64ExtendI32U);
    f.instruction(&Instruction::I64Or);
    f.instruction(&Instruction::I64Eq);
    f.instruction(&Instruction::I32And);

    f.instruction(&Instruction::If(BlockType::Empty));
    f.instruction(&Instruction::LocalGet(st.ctx_local));
    for i in 0..plan.param_count {
        emit_wasm_unbox_int48(f, 1 + i as u32);
    }
    f.instruction(&Instruction::LocalGet(depth_l));
    f.instruction(&Instruction::Call(fast_fn_idx));
    f.instruction(&Instruction::LocalSet(raw_res));
    f.instruction(&Instruction::LocalGet(st.ctx_local));
    f.instruction(&Instruction::I32Load(mem_arg(JitMutatorContext::STATUS_OFFSET, 2)));
    f.instruction(&Instruction::If(BlockType::Empty));
    // Restore entry `call_depth` if the unboxed kernel stored `MAX_LUA_CALL_DEPTH` on overflow.
    f.instruction(&Instruction::LocalGet(st.ctx_local));
    f.instruction(&Instruction::LocalGet(depth_l));
    f.instruction(&Instruction::I32Store(mem_arg(JitMutatorContext::CALL_DEPTH_OFFSET, 2)));
    f.instruction(&Instruction::I64Const(DYN_NIL as i64));
    f.instruction(&Instruction::Return);
    f.instruction(&Instruction::End);
    f.instruction(&Instruction::LocalGet(st.ctx_local));
    f.instruction(&Instruction::I32Const(i32::from(MULTI_RET_ONE)));
    f.instruction(&Instruction::I32Store8(mem_arg(JitMutatorContext::MULTI_RETS_DIRTY_OFFSET, 0)));
    emit_box_int_guard(f, st, raw_res);
    f.instruction(&Instruction::Return);
    f.instruction(&Instruction::End);
    f.instruction(&Instruction::End);
}
