//! Tier-B full ISO Lua 5.4 WebAssembly 2.0 JIT compiler
//! (`cit_lua::mutator_jit::general::wasm_codegen`).
//!
//! Compiles validated [`GeneralIrProgram`]s (including standalone mutators, incremental [`crate::Lua`]
//! VM chunks, and [`crate::LuaFunction`]s) into compact binary `.wasm` modules via
//! [`cit::wasm::WasmJitModuleBuilder`], publishing them through [`cit::wasm::WasmJitArena`] when
//! a host compiler is active and transparently falling back to the portable IR interpreter when
//! running in environments without dynamic Wasm compilation (such as standalone `wasm32-wasip1`
//! CLIs).

mod cfg_labels;
mod expr;
mod fast_loops;
mod helpers;
mod ops;
mod stmts;
mod table_loops;
#[cfg(all(test, not(target_family = "wasm")))]
mod tests;

#[cfg(target_family = "wasm")]
use std::sync::Arc;

use cit::sandbox::FunctionKind;
use cit::wasm::wasm_encoder::{Function, Instruction, ValType};
use cit::wasm::{is_wasm_jit_available, BuiltWasmJitModule, WasmJitModuleBuilder, WasmJitSlot};

use self::cfg_labels::emit_stmts_with_labels;
use self::expr::{emit_check_abort, mem_arg};
use self::helpers::{WasmGenHelper, WasmHelperIds};
use self::stmts::{emit_main_exit_status, emit_stmts};
use super::runtime_builtins::GeneralBuiltin;
use super::{GeneralExpr, GeneralFuncIr, GeneralIrProgram, GeneralStmt, DYN_NIL};
use crate::jit::mutator_jit::{CompiledJitMutator, JitMutatorContext, JitMutatorError};

struct WasmFuncEmit<'a> {
    helpers: &'a WasmHelperIds,
    missing_helper: core::cell::Cell<Option<WasmGenHelper>>,
    sub_fn_type_idx: Option<u32>,
    is_main: bool,
    needs_temp_roots: bool,
    num_vars: u32,
    num_params: u32,
    ctx_local: u32,
    vars_base: u32,
    trail_mark_local: Option<u32>,
    gc_root_base_local: Option<u32>,
    fuel_local: Option<u32>,
    extra_i64_locals: u32,
    extra_f64_locals: u32,
    extra_i32_locals: u32,
    temp_i64_base: u32,
    temp_f64_base: u32,
    temp_i32_base: u32,
    block_depth: u32,
    break_depths: Vec<u32>,
}

impl<'a> WasmFuncEmit<'a> {
    #[inline]
    fn helper(&self, h: WasmGenHelper) -> u32 {
        if let Some(id) = self.helpers.try_get(h) {
            id
        } else {
            if self.missing_helper.get().is_none() {
                self.missing_helper.set(Some(h));
            }
            0
        }
    }

    #[inline]
    fn var_local(&self, var_id: u32) -> u32 {
        assert!(
            var_id < self.num_vars,
            "out-of-bounds General IR var_id {var_id} >= {}",
            self.num_vars
        );
        self.vars_base + var_id
    }

    fn alloc_temp_i64(&mut self) -> u32 {
        let idx = self.temp_i64_base + self.extra_i64_locals;
        self.extra_i64_locals += 1;
        idx
    }

    fn alloc_temp_f64(&mut self) -> u32 {
        let idx = self.temp_f64_base + self.extra_f64_locals;
        self.extra_f64_locals += 1;
        idx
    }

    fn alloc_temp_i32(&mut self) -> u32 {
        let idx = self.temp_i32_base + self.extra_i32_locals;
        self.extra_i32_locals += 1;
        idx
    }

    /// Writes any register-cached pure-loop fuel counter back to `ctx.fuel`.
    fn sync_cached_fuel(&self, f: &mut Function) {
        if let Some(fl) = self.fuel_local {
            f.instruction(&Instruction::LocalGet(self.ctx_local));
            f.instruction(&Instruction::LocalGet(fl));
            f.instruction(&Instruction::I64Store(mem_arg(JitMutatorContext::FUEL_OFFSET, 3)));
        }
    }

    /// Reloads any register-cached pure-loop fuel counter from `ctx.fuel` after a cold slow-path call.
    fn reload_cached_fuel(&self, f: &mut Function) {
        if let Some(fl) = self.fuel_local {
            f.instruction(&Instruction::LocalGet(self.ctx_local));
            f.instruction(&Instruction::I64Load(mem_arg(JitMutatorContext::FUEL_OFFSET, 3)));
            f.instruction(&Instruction::LocalSet(fl));
        }
    }

    fn emit_epilogue_unwind(&self, f: &mut Function) {
        self.sync_cached_fuel(f);
        if let Some(root_base) = self.gc_root_base_local {
            f.instruction(&Instruction::LocalGet(self.ctx_local));
            f.instruction(&Instruction::LocalGet(root_base));
            f.instruction(&Instruction::Call(self.helper(WasmGenHelper::WasmRootsTruncate)));
        }
        if let Some(mark) = self.trail_mark_local {
            f.instruction(&Instruction::LocalGet(self.ctx_local));
            f.instruction(&Instruction::LocalGet(mark));
            f.instruction(&Instruction::Call(self.helper(WasmGenHelper::UnwindUpvalTrail)));
        }
    }

    pub(super) fn emit_set_var(&mut self, f: &mut Function, var_id: u32) {
        let loc = self.var_local(var_id);
        f.instruction(&Instruction::LocalSet(loc));
        if let Some(root_base) = self.gc_root_base_local {
            let slot_i32 = self.alloc_temp_i32();
            let ptr_i32 = self.alloc_temp_i32();
            f.instruction(&Instruction::LocalGet(root_base));
            f.instruction(&Instruction::I32WrapI64);
            if var_id > 0 {
                f.instruction(&Instruction::I32Const(var_id as i32));
                f.instruction(&Instruction::I32Add);
            }
            f.instruction(&Instruction::LocalTee(slot_i32));
            f.instruction(&Instruction::LocalGet(self.ctx_local));
            f.instruction(&Instruction::I32Load(mem_arg(
                JitMutatorContext::WASM_ROOTS_LEN_OFFSET,
                2,
            )));
            f.instruction(&Instruction::I32LtU);
            f.instruction(&Instruction::LocalGet(self.ctx_local));
            f.instruction(&Instruction::I32Load(mem_arg(
                JitMutatorContext::WASM_ROOTS_PTR_OFFSET,
                2,
            )));
            f.instruction(&Instruction::LocalTee(ptr_i32));
            f.instruction(&Instruction::I32Const(0));
            f.instruction(&Instruction::I32Ne);
            f.instruction(&Instruction::I32And);
            f.instruction(&Instruction::If(cit::wasm::wasm_encoder::BlockType::Empty));
            f.instruction(&Instruction::LocalGet(ptr_i32));
            f.instruction(&Instruction::LocalGet(slot_i32));
            f.instruction(&Instruction::I32Const(3));
            f.instruction(&Instruction::I32Shl);
            f.instruction(&Instruction::I32Add);
            f.instruction(&Instruction::LocalGet(loc));
            f.instruction(&Instruction::I64Store(mem_arg(0, 3)));
            f.instruction(&Instruction::End);
        }
    }

    pub(super) fn emit_temp_root_push_if_heap(
        &mut self,
        f: &mut Function,
        val_local: u32,
        skip_non_collectable_closure: bool,
    ) -> Option<u32> {
        const GC_TAG_RANGE_START: u64 = super::make_tagged(super::KIND_BOXED_INT, 0);
        const GC_TAG_RANGE_LEN: u64 = super::INT48_PREFIX_VAL - GC_TAG_RANGE_START;
        const NON_COLLECTABLE_CLOSURE_BITS: i64 =
            (super::fast_types::BUILTIN_CLOSURE_BIT | super::fast_types::HOST_CLOSURE_BIT) as i64;
        if !self.needs_temp_roots {
            return None;
        }
        let flag = self.alloc_temp_i32();
        f.instruction(&Instruction::LocalGet(val_local));
        f.instruction(&Instruction::I64Const(GC_TAG_RANGE_START as i64));
        f.instruction(&Instruction::I64Sub);
        f.instruction(&Instruction::I64Const(GC_TAG_RANGE_LEN as i64));
        f.instruction(&Instruction::I64LtU);
        if skip_non_collectable_closure {
            // Skip only static builtin/host closures; all Lua/coro/iter closures remain rooted.
            f.instruction(&Instruction::LocalGet(val_local));
            f.instruction(&Instruction::I64Const(32));
            f.instruction(&Instruction::I64ShrU);
            f.instruction(&Instruction::I64Const(super::fast_types::CLOSURE_TAG_HI));
            f.instruction(&Instruction::I64Eq);
            f.instruction(&Instruction::LocalGet(val_local));
            f.instruction(&Instruction::I64Const(NON_COLLECTABLE_CLOSURE_BITS));
            f.instruction(&Instruction::I64And);
            f.instruction(&Instruction::I64Const(0));
            f.instruction(&Instruction::I64Ne);
            f.instruction(&Instruction::I32And);
            f.instruction(&Instruction::I32Eqz);
            f.instruction(&Instruction::I32And);
        }
        f.instruction(&Instruction::LocalTee(flag));
        f.instruction(&Instruction::If(cit::wasm::wasm_encoder::BlockType::Empty));
        f.instruction(&Instruction::LocalGet(self.ctx_local));
        f.instruction(&Instruction::LocalGet(val_local));
        f.instruction(&Instruction::Call(self.helper(WasmGenHelper::TempRootPush)));
        f.instruction(&Instruction::End);
        Some(flag)
    }

    pub(super) fn emit_temp_root_pop_if(&self, f: &mut Function, flag_opt: Option<u32>) {
        if let Some(flag) = flag_opt {
            f.instruction(&Instruction::LocalGet(flag));
            f.instruction(&Instruction::If(cit::wasm::wasm_encoder::BlockType::Empty));
            f.instruction(&Instruction::LocalGet(self.ctx_local));
            f.instruction(&Instruction::I64Const(1));
            f.instruction(&Instruction::Call(self.helper(WasmGenHelper::TempRootPop)));
            f.instruction(&Instruction::End);
        }
    }

    pub(super) fn emit_temp_root_push_local(&self, f: &mut Function, val_local: u32) {
        if self.needs_temp_roots {
            f.instruction(&Instruction::LocalGet(self.ctx_local));
            f.instruction(&Instruction::LocalGet(val_local));
            f.instruction(&Instruction::Call(self.helper(WasmGenHelper::TempRootPush)));
        }
    }

    pub(super) fn emit_temp_root_pop(&self, f: &mut Function, count: usize) {
        if self.needs_temp_roots && count > 0 {
            f.instruction(&Instruction::LocalGet(self.ctx_local));
            f.instruction(&Instruction::I64Const(count as i64));
            f.instruction(&Instruction::Call(self.helper(WasmGenHelper::TempRootPop)));
        }
    }
}

#[inline]
pub(super) fn wasm_expr_may_gc(expr: &GeneralExpr) -> bool {
    super::expr_may_gc(expr)
}

/// Pre-scans `ir` to determine the exact bitmask of `jit_gen_*` runtime helpers referenced.
fn scan_used_helpers(ir: &GeneralIrProgram, include_main: bool) -> u64 {
    let mut mask = 0u64;
    let mut mark = |h: WasmGenHelper| {
        mask |= 1u64 << (h as usize);
    };
    if include_main {
        scan_func_helpers(&ir.main_func, true, &mut mark);
    }
    for sf in &ir.sub_funcs {
        if !(sf.stmts.is_empty() && sf.local_upvals.is_empty() && sf.param_upvals.is_empty()) {
            scan_func_helpers(sf, false, &mut mark);
        }
    }
    mask
}

fn scan_func_helpers(func: &GeneralFuncIr, is_main: bool, mark: &mut impl FnMut(WasmGenHelper)) {
    let can_gc = super::stmts_can_gc_or_call(&func.stmts);
    if can_gc {
        mark(WasmGenHelper::TempRootPush);
        mark(WasmGenHelper::TempRootPop);
        mark(WasmGenHelper::WasmRootsPush);
        mark(WasmGenHelper::WasmRootsTruncate);
    }
    if !is_main {
        if super::self_rec_analysis::analyze_fast_i64_self_rec(func).is_some() {
            mark(WasmGenHelper::BoxInt);
            mark(WasmGenHelper::CallReg);
        }
        if !func.local_upvals.is_empty() || !func.param_upvals.is_empty() {
            mark(WasmGenHelper::AllocLocalUpval);
            mark(WasmGenHelper::UnwindUpvalTrail);
        }
        if !func.param_upvals.is_empty() {
            mark(WasmGenHelper::UpvalSet);
        }
        if func.param_vars.len() > 3 {
            mark(WasmGenHelper::GetArg);
        }
    }
    scan_stmts_helpers(&func.stmts, is_main, mark);
}

fn scan_stmts_helpers(stmts: &[GeneralStmt], is_main: bool, mark: &mut impl FnMut(WasmGenHelper)) {
    for stmt in stmts {
        match stmt {
            GeneralStmt::AssignVar { expr, .. } | GeneralStmt::ExprStmt(expr) => {
                scan_expr_helpers(expr, mark);
            }
            GeneralStmt::AssignUpval { expr, .. } => {
                mark(WasmGenHelper::UpvalSet);
                scan_expr_helpers(expr, mark);
            }
            GeneralStmt::AssignBuf { expr } => {
                mark(WasmGenHelper::SetBuf);
                scan_expr_helpers(expr, mark);
            }
            GeneralStmt::TableSet { table, key, val } => {
                if matches!(table, GeneralExpr::GetBuf) {
                    mark(WasmGenHelper::BufSetByte);
                } else {
                    mark(WasmGenHelper::TableSet);
                    scan_expr_helpers(table, mark);
                }
                scan_expr_helpers(key, mark);
                scan_expr_helpers(val, mark);
            }
            GeneralStmt::MultiAssignCall { call, targets } => {
                scan_expr_helpers(call, mark);
                if targets.len() > 1 {
                    mark(WasmGenHelper::GetMultiRet);
                }
                for t in targets {
                    match t {
                        super::GeneralAssignTarget::Upval(_) => mark(WasmGenHelper::UpvalSet),
                        super::GeneralAssignTarget::Buf => mark(WasmGenHelper::SetBuf),
                        super::GeneralAssignTarget::TableField { .. } => {
                            mark(WasmGenHelper::TableSet)
                        }
                        super::GeneralAssignTarget::Var(_)
                        | super::GeneralAssignTarget::Discard => {}
                    }
                }
            }
            GeneralStmt::If { cond, then_body, else_body } => {
                scan_expr_helpers(cond, mark);
                scan_stmts_helpers(then_body, is_main, mark);
                scan_stmts_helpers(else_body, is_main, mark);
            }
            GeneralStmt::While { cond, body } | GeneralStmt::RepeatUntil { body, cond } => {
                scan_expr_helpers(cond, mark);
                scan_stmts_helpers(body, is_main, mark);
            }
            GeneralStmt::ForRange { loop_var, start, end, step, body } => {
                mark(WasmGenHelper::ForprepCtx);
                mark(WasmGenHelper::BoxInt);
                if table_loops::for_range_uses_table_reserve_helper(*loop_var, body) {
                    mark(WasmGenHelper::TableReserveNilArray);
                }
                scan_expr_helpers(start, mark);
                scan_expr_helpers(end, mark);
                scan_expr_helpers(step, mark);
                scan_stmts_helpers(body, is_main, mark);
            }
            GeneralStmt::ForIn { val_vars, iter_arg, body, .. } => {
                mark(WasmGenHelper::IterInit);
                mark(WasmGenHelper::IterNext);
                mark(WasmGenHelper::IterRelease);
                if !val_vars.is_empty() {
                    mark(WasmGenHelper::GetMultiRet);
                }
                scan_expr_helpers(iter_arg, mark);
                scan_stmts_helpers(body, is_main, mark);
            }
            GeneralStmt::AllocUpvalCell(_) => {
                mark(WasmGenHelper::AllocLocalUpval);
                mark(WasmGenHelper::UnwindUpvalTrail);
            }
            GeneralStmt::CloseVar(_) => mark(WasmGenHelper::CloseVar),
            GeneralStmt::IfPreambleNotHydrated(body) => {
                mark(WasmGenHelper::FinishPreambleInit);
                scan_stmts_helpers(body, is_main, mark);
            }
            GeneralStmt::Return(exprs) => scan_return_helpers(exprs, is_main, mark),
            GeneralStmt::TailCall { callee, args } => {
                scan_tail_call_helpers(callee, args, is_main, mark);
            }
            GeneralStmt::SetLine(_) => {
                if !is_main {
                    mark(WasmGenHelper::LineHook);
                }
            }
            GeneralStmt::Break
            | GeneralStmt::Goto(_)
            | GeneralStmt::Label(_)
            | GeneralStmt::ClearVar(_)
            | GeneralStmt::SetDiag(_) => {}
        }
    }
}

fn scan_return_helpers(exprs: &[GeneralExpr], is_main: bool, mark: &mut impl FnMut(WasmGenHelper)) {
    if is_main && !exprs.is_empty() {
        mark(WasmGenHelper::SetBuf);
    } else if !is_main && exprs.len() > 1 {
        if exprs.last().is_some_and(expr::is_multi_val_expr) {
            mark(WasmGenHelper::PrependMultiRet);
        } else {
            mark(WasmGenHelper::PushMultiRet);
        }
    }
    for e in exprs {
        scan_expr_helpers(e, mark);
    }
}

fn scan_tail_call_helpers(
    callee: &GeneralExpr,
    args: &[GeneralExpr],
    is_main: bool,
    mark: &mut impl FnMut(WasmGenHelper),
) {
    scan_expr_helpers(callee, mark);
    for a in args {
        scan_expr_helpers(a, mark);
    }
    let has_multi_tail = args.last().is_some_and(expr::is_multi_val_expr);
    if is_main {
        mark(WasmGenHelper::SetBuf);
        if args.len() <= 3 && !has_multi_tail {
            mark(WasmGenHelper::CallReg);
        } else {
            mark(WasmGenHelper::Call);
            scan_call_args_helpers(args, mark);
        }
    } else if args.len() <= 3 && !has_multi_tail {
        mark(WasmGenHelper::PrepareTailCallReg);
    } else {
        mark(WasmGenHelper::PrepareTailCall);
        scan_call_args_helpers(args, mark);
    }
}

fn scan_expr_helpers(expr: &GeneralExpr, mark: &mut impl FnMut(WasmGenHelper)) {
    use crate::jit::mutator_jit::lua_parser::LuaTok;
    match expr {
        GeneralExpr::Int(i) => {
            if !super::fits_inline_int(*i) {
                mark(WasmGenHelper::BoxInt);
            }
        }
        GeneralExpr::FloatBits(_) => {}
        GeneralExpr::Upval(_) => mark(WasmGenHelper::UpvalGet),
        GeneralExpr::GetBuf => mark(WasmGenHelper::GetBuf),
        GeneralExpr::GetGlobalEnv => mark(WasmGenHelper::GetGlobalEnv),
        GeneralExpr::VarargFirst => mark(WasmGenHelper::VarargFirst),
        GeneralExpr::SingleVal(inner) => scan_expr_helpers(inner, mark),
        GeneralExpr::ClosureNew { .. } => mark(WasmGenHelper::ClosureNew),
        GeneralExpr::TableNew { array_items, map_items } => {
            mark(WasmGenHelper::TableNew);
            let last_idx = array_items.len().saturating_sub(1);
            for (idx, item) in array_items.iter().enumerate() {
                scan_expr_helpers(item, mark);
                if idx == last_idx && matches!(item, GeneralExpr::VarargFirst) {
                    mark(WasmGenHelper::TableAppendVarargs);
                } else if idx == last_idx && expr::is_multi_val_expr(item) {
                    mark(WasmGenHelper::TableAppendMultirets);
                } else {
                    mark(WasmGenHelper::TableSet);
                }
            }
            if !map_items.is_empty() {
                mark(WasmGenHelper::TableSet);
            }
            for (k, v) in map_items {
                scan_expr_helpers(k, mark);
                scan_expr_helpers(v, mark);
            }
        }
        GeneralExpr::TableGet { table, key } => {
            if matches!(table.as_ref(), GeneralExpr::GetBuf) {
                mark(WasmGenHelper::BufGet);
            } else {
                mark(WasmGenHelper::TableGet);
                scan_expr_helpers(table, mark);
            }
            scan_expr_helpers(key, mark);
        }
        GeneralExpr::Unary { op, expr: inner } => {
            if !matches!(op, LuaTok::KwNot) {
                mark(WasmGenHelper::Unary);
                if matches!(op, LuaTok::Minus) {
                    mark(WasmGenHelper::BoxInt);
                }
            }
            scan_expr_helpers(inner, mark);
        }
        GeneralExpr::Binary { op, lhs, rhs } => {
            scan_binary_op_helpers(op, mark);
            scan_expr_helpers(lhs, mark);
            scan_expr_helpers(rhs, mark);
        }
        GeneralExpr::Call { callee, args } => {
            scan_expr_helpers(callee, mark);
            let has_multi_tail = args.last().is_some_and(expr::is_multi_val_expr);
            if args.len() <= 3 && !has_multi_tail {
                mark(WasmGenHelper::CallReg);
            } else {
                mark(WasmGenHelper::Call);
                scan_call_args_helpers(args, mark);
            }
            for a in args {
                scan_expr_helpers(a, mark);
            }
        }
        GeneralExpr::BuiltinCall { name, args } => {
            let is_pcall = GeneralBuiltin::from_name(name)
                .is_some_and(|b| matches!(b, GeneralBuiltin::Pcall | GeneralBuiltin::Xpcall));
            let needs_stack =
                is_pcall || args.len() > 4 || args.last().is_some_and(expr::is_multi_val_expr);
            if needs_stack {
                mark(WasmGenHelper::BuiltinCall);
                scan_call_args_helpers(args, mark);
            } else {
                mark(WasmGenHelper::BuiltinCallReg);
            }
            for a in args {
                scan_expr_helpers(a, mark);
            }
        }
        GeneralExpr::GetMultiRet(_) => mark(WasmGenHelper::GetMultiRet),
        GeneralExpr::Nil
        | GeneralExpr::Bool(_)
        | GeneralExpr::ConstStr(_)
        | GeneralExpr::Var(_)
        | GeneralExpr::GetMaxSize => {}
    }
}

fn scan_binary_op_helpers(
    op: &crate::jit::mutator_jit::lua_parser::LuaTok,
    mark: &mut impl FnMut(WasmGenHelper),
) {
    use crate::jit::mutator_jit::lua_parser::LuaTok;
    match op {
        LuaTok::Plus | LuaTok::Minus | LuaTok::Star => {
            mark(WasmGenHelper::Arith);
            mark(WasmGenHelper::BoxInt);
        }
        LuaTok::Slash | LuaTok::FloorDiv | LuaTok::Percent | LuaTok::Caret => {
            mark(WasmGenHelper::Arith);
        }
        LuaTok::Amp | LuaTok::Pipe | LuaTok::Tilde => {
            mark(WasmGenHelper::Bitop);
        }
        LuaTok::Shl | LuaTok::Shr => {
            mark(WasmGenHelper::Bitop);
            mark(WasmGenHelper::BoxInt);
        }
        LuaTok::EqEq | LuaTok::TildeEq | LuaTok::Lt | LuaTok::LtEq | LuaTok::Gt | LuaTok::GtEq => {
            mark(WasmGenHelper::Cmp)
        }
        LuaTok::Concat => mark(WasmGenHelper::Concat),
        _ => {}
    }
}

fn scan_call_args_helpers(args: &[GeneralExpr], mark: &mut impl FnMut(WasmGenHelper)) {
    let last_idx = args.len().saturating_sub(1);
    for (idx, a) in args.iter().enumerate() {
        if idx == last_idx && matches!(a, GeneralExpr::VarargFirst) {
            mark(WasmGenHelper::PushVarargs);
        } else if idx == last_idx && expr::is_multi_val_expr(a) {
            mark(WasmGenHelper::PushMultirets);
        } else {
            mark(WasmGenHelper::PushArg);
        }
    }
}

fn emit_general_wasm_function(
    func_ir: &GeneralFuncIr,
    is_main: bool,
    helpers: &WasmHelperIds,
    sub_fn_type_idx: Option<u32>,
    fast_self_rec: Option<(&super::self_rec_analysis::SelfRecPlan, u32)>,
) -> Result<Function, JitMutatorError> {
    let needs_trail_unwind = !is_main
        && (!func_ir.local_upvals.is_empty()
            || !func_ir.param_upvals.is_empty()
            || stmts_alloc_upval(&func_ir.stmts));
    let can_gc = super::stmts_can_gc_or_call(&func_ir.stmts);
    let needs_frame_roots = can_gc;

    // Parameter layout:
    // - main_func: `(ctx_ptr: i32) -> i64`
    // - sub_func:  `(ctx_ptr: i32, a0: i64, a1: i64, a2: i64, args_base: i64, nargs: i64) -> i64`
    let param_count: u32 = if is_main { 1 } else { 6 };
    let vars_base = param_count;
    let trail_mark_local = needs_trail_unwind.then_some(vars_base + func_ir.num_vars);
    let gc_root_base_local =
        needs_frame_roots.then_some(vars_base + func_ir.num_vars + u32::from(needs_trail_unwind));
    let fixed_extra = u32::from(needs_trail_unwind) + u32::from(needs_frame_roots);
    let after_vars = vars_base + func_ir.num_vars + fixed_extra;

    // Two-pass local sizing: emit into a scratch `Function` to count exact temps, then build final
    // `Function` with exact local counts (compact Wasm locals section, zero wasted slots).
    let (n_i64, n_f64, n_i32) = {
        let mut dry = Function::new([]);
        let mut st = WasmFuncEmit {
            helpers,
            missing_helper: core::cell::Cell::new(None),
            sub_fn_type_idx,
            is_main,
            needs_temp_roots: can_gc,
            num_vars: func_ir.num_vars,
            num_params: func_ir.num_params,
            ctx_local: 0,
            vars_base,
            trail_mark_local,
            gc_root_base_local,
            fuel_local: None,
            extra_i64_locals: 0,
            extra_f64_locals: 0,
            extra_i32_locals: 0,
            temp_i64_base: after_vars,
            temp_f64_base: after_vars,
            temp_i32_base: after_vars,
            block_depth: 0,
            break_depths: Vec::new(),
        };
        emit_func_body(&mut dry, &mut st, func_ir, fast_self_rec)?;
        if let Some(h) = st.missing_helper.get() {
            return Err(JitMutatorError::CodegenError(format!(
                "unmarked Wasm helper in pre-scan mask: {}",
                h.import_name()
            )));
        }
        (st.extra_i64_locals, st.extra_f64_locals, st.extra_i32_locals)
    };

    let mut local_decls = Vec::new();
    let total_i64 = func_ir.num_vars + fixed_extra + n_i64;
    if total_i64 > 0 {
        local_decls.push((total_i64, ValType::I64));
    }
    if n_f64 > 0 {
        local_decls.push((n_f64, ValType::F64));
    }
    if n_i32 > 0 {
        local_decls.push((n_i32, ValType::I32));
    }

    let mut func = Function::new(local_decls);
    let mut st = WasmFuncEmit {
        helpers,
        missing_helper: core::cell::Cell::new(None),
        sub_fn_type_idx,
        is_main,
        needs_temp_roots: can_gc,
        num_vars: func_ir.num_vars,
        num_params: func_ir.num_params,
        ctx_local: 0,
        vars_base,
        trail_mark_local,
        gc_root_base_local,
        fuel_local: None,
        extra_i64_locals: 0,
        extra_f64_locals: 0,
        extra_i32_locals: 0,
        temp_i64_base: after_vars,
        temp_f64_base: after_vars + n_i64,
        temp_i32_base: after_vars + n_i64 + n_f64,
        block_depth: 0,
        break_depths: Vec::new(),
    };
    emit_func_body(&mut func, &mut st, func_ir, fast_self_rec)?;
    if let Some(h) = st.missing_helper.get() {
        return Err(JitMutatorError::CodegenError(format!(
            "unmarked Wasm helper in pre-scan mask: {}",
            h.import_name()
        )));
    }
    func.instruction(&Instruction::End);
    Ok(func)
}

fn stmts_alloc_upval(stmts: &[GeneralStmt]) -> bool {
    stmts.iter().any(|s| match s {
        GeneralStmt::AllocUpvalCell(_) => true,
        GeneralStmt::If { then_body, else_body, .. } => {
            stmts_alloc_upval(then_body) || stmts_alloc_upval(else_body)
        }
        GeneralStmt::While { body, .. }
        | GeneralStmt::RepeatUntil { body, .. }
        | GeneralStmt::ForRange { body, .. }
        | GeneralStmt::ForIn { body, .. }
        | GeneralStmt::IfPreambleNotHydrated(body) => stmts_alloc_upval(body),
        _ => false,
    })
}

fn emit_func_body(
    f: &mut Function,
    st: &mut WasmFuncEmit<'_>,
    func_ir: &GeneralFuncIr,
    fast_self_rec: Option<(&super::self_rec_analysis::SelfRecPlan, u32)>,
) -> Result<(), JitMutatorError> {
    if let Some((plan, fast_fn_idx)) = fast_self_rec {
        fast_loops::emit_wasm_self_rec_guard_prefix(f, st, plan, fast_fn_idx);
    }
    for v in 0..func_ir.num_vars {
        f.instruction(&Instruction::I64Const(DYN_NIL as i64));
        f.instruction(&Instruction::LocalSet(st.var_local(v)));
    }
    if let Some(mark) = st.trail_mark_local {
        f.instruction(&Instruction::LocalGet(st.ctx_local));
        f.instruction(&Instruction::I32Load(mem_arg(JitMutatorContext::UPVAL_TRAIL_LEN_OFFSET, 2)));
        f.instruction(&Instruction::I64ExtendI32U);
        f.instruction(&Instruction::LocalSet(mark));
    }
    if let Some(root_base) = st.gc_root_base_local {
        f.instruction(&Instruction::LocalGet(st.ctx_local));
        f.instruction(&Instruction::I64Const(i64::from(func_ir.num_vars)));
        f.instruction(&Instruction::Call(st.helper(WasmGenHelper::WasmRootsPush)));
        f.instruction(&Instruction::LocalSet(root_base));
    }
    if !st.is_main {
        for &uv in &func_ir.local_upvals {
            f.instruction(&Instruction::LocalGet(st.ctx_local));
            f.instruction(&Instruction::I64Const(i64::from(uv)));
            f.instruction(&Instruction::Call(st.helper(WasmGenHelper::AllocLocalUpval)));
        }
        for (i, &pv) in func_ir.param_vars.iter().enumerate() {
            // nargs is param 5; args_base is param 4; a0..a2 are params 1..3.
            f.instruction(&Instruction::LocalGet(5));
            f.instruction(&Instruction::I64Const(i as i64));
            f.instruction(&Instruction::I64GtU);
            f.instruction(&Instruction::If(cit::wasm::wasm_encoder::BlockType::Result(
                ValType::I64,
            )));
            if i < 3 {
                f.instruction(&Instruction::LocalGet((i + 1) as u32));
            } else {
                f.instruction(&Instruction::LocalGet(st.ctx_local));
                f.instruction(&Instruction::LocalGet(4));
                f.instruction(&Instruction::LocalGet(5));
                f.instruction(&Instruction::I64Const(i as i64));
                f.instruction(&Instruction::Call(st.helper(WasmGenHelper::GetArg)));
            }
            f.instruction(&Instruction::Else);
            f.instruction(&Instruction::I64Const(DYN_NIL as i64));
            f.instruction(&Instruction::End);
            st.emit_set_var(f, pv);
        }
        for &(param_var, uv) in &func_ir.param_upvals {
            if !func_ir.local_upvals.contains(&uv) {
                f.instruction(&Instruction::LocalGet(st.ctx_local));
                f.instruction(&Instruction::I64Const(i64::from(uv)));
                f.instruction(&Instruction::Call(st.helper(WasmGenHelper::AllocLocalUpval)));
            }
            if param_var < func_ir.num_vars {
                f.instruction(&Instruction::LocalGet(st.ctx_local));
                f.instruction(&Instruction::I64Const(i64::from(uv)));
                f.instruction(&Instruction::LocalGet(st.var_local(param_var)));
                f.instruction(&Instruction::Call(st.helper(WasmGenHelper::UpvalSet)));
            }
        }
    }

    if func_ir.num_labels > 0 {
        emit_stmts_with_labels(f, st, &func_ir.stmts)?;
    } else {
        emit_stmts(f, st, &func_ir.stmts)?;
    }

    if st.is_main {
        st.emit_epilogue_unwind(f);
        emit_main_exit_status(f, st);
    } else {
        emit_check_abort(f, st);
        expr::emit_zero_multi_rets(f, st);
        st.emit_epilogue_unwind(f);
        f.instruction(&Instruction::I64Const(DYN_NIL as i64));
    }
    Ok(())
}

/// Encodes `ir` into a complete, valid binary WebAssembly 2.0 JIT module (`include_main = true`
/// exports `"main"` plus `"s{i}"` for active sub-functions; `include_main = false` exports only
/// active sub-functions for incremental [`crate::Lua`] VM chunks and [`crate::LuaFunction`]).
pub fn build_general_wasm_module(
    ir: &GeneralIrProgram,
    include_main: bool,
) -> Result<(BuiltWasmJitModule, Vec<usize>), JitMutatorError> {
    if include_main {
        super::validate::validate_general_program(ir)?;
    }
    let used_mask = scan_used_helpers(ir, include_main);
    let mut builder = WasmJitModuleBuilder::new(1);
    let helpers = WasmHelperIds::import_used(&mut builder, used_mask);
    let sub_params =
        [ValType::I32, ValType::I64, ValType::I64, ValType::I64, ValType::I64, ValType::I64];
    let sub_fn_type_idx = if (used_mask & (1u64 << (WasmGenHelper::CallReg as usize))) != 0 {
        builder.import_indirect_table(1);
        Some(builder.intern_type(&sub_params, &[ValType::I64]))
    } else {
        None
    };

    let mut next_fn_idx = builder.imported_function_count();
    if include_main {
        let main_fn =
            emit_general_wasm_function(&ir.main_func, true, &helpers, sub_fn_type_idx, None)?;
        let assigned = builder.add_function(
            Some("main"),
            FunctionKind::JitEntry,
            &[ValType::I32],
            &[ValType::I64],
            &main_fn,
        );
        debug_assert_eq!(assigned, next_fn_idx);
        next_fn_idx += 1;
    }

    let mut active_sub_indices = Vec::new();
    for (idx, sf) in ir.sub_funcs.iter().enumerate() {
        let is_empty =
            sf.stmts.is_empty() && sf.local_upvals.is_empty() && sf.param_upvals.is_empty();
        if is_empty {
            continue;
        }
        let self_rec_plan = super::self_rec_analysis::analyze_fast_i64_self_rec(sf);
        let fast_pair = if let Some(ref plan) = self_rec_plan {
            let mut kparams = Vec::with_capacity(plan.param_count + 2);
            kparams.push(ValType::I32);
            for _ in 0..plan.param_count {
                kparams.push(ValType::I64);
            }
            kparams.push(ValType::I32);
            let kernel_fn =
                fast_loops::emit_wasm_fast_self_rec_kernel(sf, plan, next_fn_idx, &helpers)?;
            let assigned = builder.add_function(
                None,
                FunctionKind::ClosureEntry,
                &kparams,
                &[ValType::I64],
                &kernel_fn,
            );
            debug_assert_eq!(assigned, next_fn_idx);
            next_fn_idx += 1;
            Some((plan, assigned))
        } else {
            None
        };
        let body = emit_general_wasm_function(sf, false, &helpers, sub_fn_type_idx, fast_pair)?;
        let export_name = format!("s{idx}");
        let assigned = builder.add_function(
            Some(&export_name),
            FunctionKind::ClosureEntry,
            &sub_params,
            &[ValType::I64],
            &body,
        );
        debug_assert_eq!(assigned, next_fn_idx);
        next_fn_idx += 1;
        active_sub_indices.push(idx);
    }

    Ok((builder.finish(), active_sub_indices))
}

/// Compiles `ir` to a live [`CompiledJitMutator`] using the active WebAssembly JIT host compiler,
/// automatically falling back to the portable IR interpreter (`general::interp`) when no host
/// compiler is installed (such as standalone `wasm32-wasip1` or strict CSP environments).
pub fn compile_general_for_wasm(
    ir: GeneralIrProgram,
) -> Result<CompiledJitMutator, JitMutatorError> {
    super::validate::validate_general_program(&ir)?;
    if is_wasm_jit_available() {
        let (module, active_subs) = build_general_wasm_module(&ir, true)?;
        if let Ok(slots) = WasmJitSlot::publish_module(&module) {
            let mut sub_ptrs = vec![0usize; ir.sub_funcs.len()];
            for (slot, &sub_idx) in slots[1..].iter().zip(active_subs.iter()) {
                sub_ptrs[sub_idx] = slot.as_fn_addr();
            }
            let entry_addr = slots[0].as_fn_addr();
            let code_len = module.len();
            return Ok(CompiledJitMutator::from_general_wasm_slots(
                entry_addr, code_len, ir, slots, sub_ptrs,
            ));
        }
    }
    Ok(CompiledJitMutator::from_general_interpreted(ir))
}

/// Batch output for incremental [`crate::Lua`] VM chunks and [`crate::LuaFunction`] on `wasm32`.
#[cfg(target_family = "wasm")]
pub(crate) struct WasmSubFuncBatch {
    pub(crate) wasm_slots: Vec<Option<WasmJitSlot>>,
    pub(crate) interp_funcs: Vec<Arc<GeneralFuncIr>>,
    pub(crate) fn_ptrs: Vec<usize>,
    pub(crate) is_vararg: Vec<bool>,
    pub(crate) is_slow_call: Vec<bool>,
    pub(crate) captured_upvals: Vec<Vec<u32>>,
}

/// Compiles active `ir.sub_funcs` for `Lua` VM / `LuaFunction` on `wasm32` (emitting a dynamic
/// `.wasm` JIT module when [`is_wasm_jit_available`] holds, or packaging `interp_funcs` tagged
/// with [`super::interp::INTERP_SUBFUNC_BIT`] otherwise).
#[cfg(target_family = "wasm")]
pub(crate) fn compile_rebased_sub_funcs_wasm(
    ir: &GeneralIrProgram,
    num_consts: usize,
    proto_base: u32,
    interp_base: usize,
    chunk_upval_base: Option<u32>,
) -> Result<WasmSubFuncBatch, JitMutatorError> {
    super::validate::validate_general_program_rebased(ir, num_consts, proto_base)?;
    let is_vararg: Vec<bool> = ir.sub_funcs.iter().map(|f| f.is_vararg).collect();
    let captured_upvals =
        super::rebase::compute_vm_chunk_captured_upvals(ir, proto_base, chunk_upval_base);
    let mut is_slow_call: Vec<bool> = ir
        .sub_funcs
        .iter()
        .map(|f| {
            f.is_vararg
                || !f.local_upvals.is_empty()
                || !f.param_upvals.is_empty()
                || stmts_alloc_upval(&f.stmts)
                || super::stmts_have_tail_call(&f.stmts)
        })
        .collect();
    let mut fn_ptrs = vec![0usize; ir.sub_funcs.len()];
    let mut wasm_slots: Vec<Option<WasmJitSlot>> = (0..ir.sub_funcs.len()).map(|_| None).collect();

    if is_wasm_jit_available() {
        let (module, active_subs) = build_general_wasm_module(ir, false)?;
        if active_subs.is_empty() {
            return Ok(WasmSubFuncBatch {
                wasm_slots,
                interp_funcs: Vec::new(),
                fn_ptrs,
                is_vararg,
                is_slow_call,
                captured_upvals,
            });
        }
        if let Ok(slots) = WasmJitSlot::publish_module(&module) {
            for (slot, &sub_idx) in slots.into_iter().zip(active_subs.iter()) {
                fn_ptrs[sub_idx] = slot.as_fn_addr();
                wasm_slots[sub_idx] = Some(slot);
            }
            return Ok(WasmSubFuncBatch {
                wasm_slots,
                interp_funcs: Vec::new(),
                fn_ptrs,
                is_vararg,
                is_slow_call,
                captured_upvals,
            });
        }
    }

    let mut interp_funcs = Vec::new();
    for (idx, sf) in ir.sub_funcs.iter().enumerate() {
        let is_empty =
            sf.stmts.is_empty() && sf.local_upvals.is_empty() && sf.param_upvals.is_empty();
        if is_empty {
            continue;
        }
        let interp_id = interp_base + interp_funcs.len();
        interp_funcs.push(Arc::new(sf.clone()));
        fn_ptrs[idx] = super::interp::INTERP_SUBFUNC_BIT | interp_id;
        is_slow_call[idx] = true;
    }
    Ok(WasmSubFuncBatch {
        wasm_slots,
        interp_funcs,
        fn_ptrs,
        is_vararg,
        is_slow_call,
        captured_upvals,
    })
}
