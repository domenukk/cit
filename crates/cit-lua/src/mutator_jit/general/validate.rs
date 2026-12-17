//! Upfront structural & bounds validation for [`GeneralIrProgram`] before Cranelift emission.
//!
//! Ensures arbitrary programmatic callers of [`super::compile_general_to_cranelift`] can never
//! trigger out-of-bounds panics or emit unchecked memory loads/stores via malformed IR indices.

use super::fast_types::MAX_ARENA_UPVALUES;
use super::runtime_builtins::GeneralBuiltin;
use super::{
    GeneralAssignTarget, GeneralExpr, GeneralFuncIr, GeneralIrProgram, GeneralStmt, MAX_ARENA_ITEMS,
};
use crate::jit::mutator_jit::lua_parser::LuaTok;
use crate::jit::mutator_jit::JitMutatorError;

/// Maximum local variables or labels allowed in a single compiled Tier-B function.
const MAX_FUNC_SLOTS: u32 = 65_536;
/// Maximum nested AST/IR depth validated before rejecting malformed deeply nested IR.
const MAX_IR_VALIDATE_DEPTH: u32 = 512;

struct FuncValidateLimits {
    num_vars: u32,
    num_labels: u32,
    num_upvalues: u32,
    num_consts: usize,
    proto_base: u32,
    num_sub_funcs: usize,
}

fn err(msg: impl Into<String>) -> JitMutatorError {
    JitMutatorError::CodegenError(msg.into())
}

/// Validate every variable, upvalue, label, constant-string, closure-prototype, operator, and
/// builtin reference in `ir` prior to emitting native Cranelift instructions.
pub(crate) fn validate_general_program(ir: &GeneralIrProgram) -> Result<(), JitMutatorError> {
    validate_general_program_rebased(ir, ir.constants.len(), 0)
}

/// Validate a [`GeneralIrProgram`] whose `ConstStr` and `ClosureNew` IDs have been rebased into a
/// persistent VM arena with `num_consts` interned constants starting at `proto_base`.
pub(crate) fn validate_general_program_rebased(
    ir: &GeneralIrProgram,
    num_consts: usize,
    proto_base: u32,
) -> Result<(), JitMutatorError> {
    if ir.num_persistent_upvalues > ir.num_upvalues {
        return Err(err(format!(
            "invalid GeneralIrProgram: num_persistent_upvalues ({}) > num_upvalues ({})",
            ir.num_persistent_upvalues, ir.num_upvalues
        )));
    }
    if (ir.num_upvalues as usize) > MAX_ARENA_UPVALUES {
        return Err(err(format!(
            "invalid GeneralIrProgram: num_upvalues ({}) exceeds limit ({MAX_ARENA_UPVALUES})",
            ir.num_upvalues
        )));
    }
    if num_consts > MAX_ARENA_ITEMS {
        return Err(err(format!(
            "invalid GeneralIrProgram: constants len ({num_consts}) exceeds limit ({MAX_ARENA_ITEMS})"
        )));
    }
    validate_single_func_ir(
        &ir.main_func,
        ir.num_upvalues,
        num_consts,
        proto_base,
        ir.sub_funcs.len(),
        true,
    )?;
    for sub in &ir.sub_funcs {
        validate_single_func_ir(
            sub,
            ir.num_upvalues,
            num_consts,
            proto_base,
            ir.sub_funcs.len(),
            false,
        )?;
    }
    Ok(())
}

/// Validate a single [`GeneralFuncIr`] against arena bounds before interpretation or JIT codegen.
pub(crate) fn validate_single_func_ir(
    func: &GeneralFuncIr,
    num_upvalues: u32,
    num_consts: usize,
    proto_base: u32,
    num_sub_funcs: usize,
    is_main: bool,
) -> Result<(), JitMutatorError> {
    if func.num_vars > MAX_FUNC_SLOTS {
        return Err(err(format!(
            "invalid GeneralFuncIr: num_vars ({}) exceeds limit ({MAX_FUNC_SLOTS})",
            func.num_vars
        )));
    }
    if func.num_labels > MAX_FUNC_SLOTS {
        return Err(err(format!(
            "invalid GeneralFuncIr: num_labels ({}) exceeds limit ({MAX_FUNC_SLOTS})",
            func.num_labels
        )));
    }
    if !is_main && func.param_vars.len() != func.num_params as usize {
        return Err(err(format!(
            "invalid sub-function: param_vars len ({}) != num_params ({})",
            func.param_vars.len(),
            func.num_params
        )));
    }
    let lim = FuncValidateLimits {
        num_vars: func.num_vars,
        num_labels: func.num_labels,
        num_upvalues,
        num_consts,
        proto_base,
        num_sub_funcs,
    };
    for &pv in &func.param_vars {
        check_var(pv, &lim)?;
    }
    for &(pv, uv) in &func.param_upvals {
        check_var(pv, &lim)?;
        check_upval(uv, &lim)?;
    }
    for &uv in &func.local_upvals {
        check_upval(uv, &lim)?;
    }
    let mut tracker = LabelScopeTracker::new(func.num_labels as usize);
    validate_stmts(&func.stmts, &lim, 0, 0, &mut tracker)?;
    tracker.verify_gotos()
}

struct LabelScopeTracker {
    /// Flat lexical-block tree (`parents[0] == None` for the function root block) so label/goto
    /// scope checks never clone a `Vec<u32>` per statement.
    parents: Vec<Option<u32>>,
    current_block: u32,
    label_blocks: Vec<Option<u32>>,
    goto_sites: Vec<(u32, u32)>,
}

impl LabelScopeTracker {
    fn new(num_labels: usize) -> Self {
        Self {
            parents: vec![None],
            current_block: 0,
            label_blocks: vec![None; num_labels],
            goto_sites: Vec::new(),
        }
    }

    fn enter_block(&mut self) -> Result<u32, JitMutatorError> {
        let bid = u32::try_from(self.parents.len())
            .map_err(|_| err("GeneralIrProgram exceeds maximum block count"))?;
        let prev = self.current_block;
        self.parents.push(Some(prev));
        self.current_block = bid;
        Ok(prev)
    }

    fn is_ancestor_or_same(&self, ancestor: u32, mut node: u32) -> bool {
        loop {
            if node == ancestor {
                return true;
            }
            match self.parents.get(node as usize).copied().flatten() {
                Some(parent) => node = parent,
                None => return false,
            }
        }
    }

    fn verify_gotos(&self) -> Result<(), JitMutatorError> {
        for &(lbl, goto_block) in &self.goto_sites {
            let Some(target_block) = self.label_blocks[lbl as usize] else {
                return Err(err(format!("goto targets undefined label {lbl}")));
            };
            if !self.is_ancestor_or_same(target_block, goto_block) {
                return Err(err(format!("goto jumps into nested block for label {lbl}")));
            }
        }
        Ok(())
    }
}

#[inline]
fn check_var(v: u32, lim: &FuncValidateLimits) -> Result<(), JitMutatorError> {
    if v < lim.num_vars {
        Ok(())
    } else {
        Err(err(format!("out-of-bounds local var {v} (num_vars = {})", lim.num_vars)))
    }
}

#[inline]
fn check_upval(u: u32, lim: &FuncValidateLimits) -> Result<(), JitMutatorError> {
    if u < lim.num_upvalues {
        Ok(())
    } else {
        Err(err(format!("out-of-bounds upvalue {u} (num_upvalues = {})", lim.num_upvalues)))
    }
}

fn validate_assign_targets(
    targets: &[GeneralAssignTarget],
    lim: &FuncValidateLimits,
) -> Result<(), JitMutatorError> {
    for t in targets {
        match t {
            GeneralAssignTarget::Var(v) => check_var(*v, lim)?,
            GeneralAssignTarget::Upval(u) => check_upval(*u, lim)?,
            GeneralAssignTarget::Buf | GeneralAssignTarget::Discard => {}
            GeneralAssignTarget::TableField { table_var, key_var } => {
                check_var(*table_var, lim)?;
                check_var(*key_var, lim)?;
            }
        }
    }
    Ok(())
}

fn check_label(lbl: u32, lim: &FuncValidateLimits) -> Result<(), JitMutatorError> {
    if lbl >= lim.num_labels {
        return Err(err(format!("out-of-bounds label {lbl} (num_labels = {})", lim.num_labels)));
    }
    Ok(())
}

fn validate_nested_stmts(
    stmts: &[GeneralStmt],
    lim: &FuncValidateLimits,
    loop_depth: u32,
    depth: u32,
    tracker: &mut LabelScopeTracker,
) -> Result<(), JitMutatorError> {
    let prev = tracker.enter_block()?;
    let res = validate_stmts(stmts, lim, loop_depth, depth, tracker);
    tracker.current_block = prev;
    res
}

fn validate_stmts(
    stmts: &[GeneralStmt],
    lim: &FuncValidateLimits,
    loop_depth: u32,
    depth: u32,
    tracker: &mut LabelScopeTracker,
) -> Result<(), JitMutatorError> {
    if depth > MAX_IR_VALIDATE_DEPTH {
        return Err(err("GeneralIrProgram exceeds maximum nesting depth"));
    }
    let nd = depth + 1;
    for stmt in stmts {
        match stmt {
            GeneralStmt::AssignVar { var, expr } => {
                check_var(*var, lim)?;
                validate_expr(expr, lim, nd)?;
            }
            GeneralStmt::AssignUpval { upval, expr } => {
                check_upval(*upval, lim)?;
                validate_expr(expr, lim, nd)?;
            }
            GeneralStmt::AllocUpvalCell(upval) => check_upval(*upval, lim)?,
            GeneralStmt::AssignBuf { expr } | GeneralStmt::ExprStmt(expr) => {
                validate_expr(expr, lim, nd)?;
            }
            GeneralStmt::TableSet { table, key, val } => {
                validate_expr(table, lim, nd)?;
                validate_expr(key, lim, nd)?;
                validate_expr(val, lim, nd)?;
            }
            GeneralStmt::MultiAssignCall { call, targets } => {
                validate_expr(call, lim, nd)?;
                validate_assign_targets(targets, lim)?;
            }
            GeneralStmt::If { cond, then_body, else_body } => {
                validate_expr(cond, lim, nd)?;
                validate_nested_stmts(then_body, lim, loop_depth, nd, tracker)?;
                validate_nested_stmts(else_body, lim, loop_depth, nd, tracker)?;
            }
            GeneralStmt::While { cond, body } | GeneralStmt::RepeatUntil { body, cond } => {
                validate_expr(cond, lim, nd)?;
                validate_nested_stmts(body, lim, loop_depth + 1, nd, tracker)?;
            }
            GeneralStmt::ForRange { loop_var, start, end, step, body } => {
                check_var(*loop_var, lim)?;
                validate_expr(start, lim, nd)?;
                validate_expr(end, lim, nd)?;
                validate_expr(step, lim, nd)?;
                validate_nested_stmts(body, lim, loop_depth + 1, nd, tracker)?;
            }
            GeneralStmt::ForIn { key_var, val_vars, closer_var, iter_arg, body, .. } => {
                check_var(*key_var, lim)?;
                for &vv in val_vars {
                    check_var(vv, lim)?;
                }
                if let Some(cv) = *closer_var {
                    check_var(cv, lim)?;
                }
                validate_expr(iter_arg, lim, nd)?;
                validate_nested_stmts(body, lim, loop_depth + 1, nd, tracker)?;
            }
            GeneralStmt::CloseVar(v) | GeneralStmt::ClearVar(v) => check_var(*v, lim)?,
            GeneralStmt::SetLine(_) | GeneralStmt::SetDiag(_) => {}
            GeneralStmt::Break => {
                if loop_depth == 0 {
                    return Err(err("break statement outside of loop"));
                }
            }
            GeneralStmt::Goto(lbl) => {
                check_label(*lbl, lim)?;
                tracker.goto_sites.push((*lbl, tracker.current_block));
            }
            GeneralStmt::Label(lbl) => {
                check_label(*lbl, lim)?;
                if tracker.label_blocks[*lbl as usize].is_some() {
                    return Err(err(format!("duplicate label {lbl} in GeneralFuncIr")));
                }
                tracker.label_blocks[*lbl as usize] = Some(tracker.current_block);
            }
            GeneralStmt::Return(exprs) => {
                for e in exprs {
                    validate_expr(e, lim, nd)?;
                }
            }
            GeneralStmt::TailCall { callee, args } => {
                validate_expr(callee, lim, nd)?;
                for a in args {
                    validate_expr(a, lim, nd)?;
                }
            }
            GeneralStmt::IfPreambleNotHydrated(body) => {
                validate_nested_stmts(body, lim, loop_depth, nd, tracker)?;
            }
        }
    }
    Ok(())
}

fn validate_expr(
    expr: &GeneralExpr,
    lim: &FuncValidateLimits,
    depth: u32,
) -> Result<(), JitMutatorError> {
    if depth > MAX_IR_VALIDATE_DEPTH {
        return Err(err("GeneralExpr exceeds maximum nesting depth"));
    }
    let nd = depth + 1;
    match expr {
        GeneralExpr::Nil
        | GeneralExpr::Bool(_)
        | GeneralExpr::Int(_)
        | GeneralExpr::FloatBits(_)
        | GeneralExpr::GetBuf
        | GeneralExpr::GetMaxSize
        | GeneralExpr::VarargFirst
        | GeneralExpr::GetGlobalEnv
        | GeneralExpr::GetMultiRet(_) => Ok(()),
        GeneralExpr::Var(v) => check_var(*v, lim),
        GeneralExpr::Upval(u) => check_upval(*u, lim),
        GeneralExpr::ConstStr(sid) => {
            if (*sid as usize) < lim.num_consts {
                Ok(())
            } else {
                Err(err(format!(
                    "out-of-bounds constant string {sid} (constants len = {})",
                    lim.num_consts
                )))
            }
        }
        GeneralExpr::ClosureNew { proto_id } => {
            if *proto_id >= lim.proto_base
                && ((*proto_id - lim.proto_base) as usize) < lim.num_sub_funcs
            {
                Ok(())
            } else {
                Err(err(format!(
                    "out-of-bounds closure proto_id {proto_id} (range {}..{})",
                    lim.proto_base,
                    lim.proto_base.saturating_add(lim.num_sub_funcs as u32)
                )))
            }
        }
        GeneralExpr::SingleVal(inner) => validate_expr(inner, lim, nd),
        GeneralExpr::Unary { op, expr: inner } => {
            if !matches!(op, LuaTok::KwNot | LuaTok::Hash | LuaTok::Minus | LuaTok::Tilde) {
                return Err(JitMutatorError::UnsupportedConstruct(format!(
                    "unsupported unary op {op:?}"
                )));
            }
            validate_expr(inner, lim, nd)
        }
        GeneralExpr::Binary { op, lhs, rhs } => {
            if !is_supported_binary_op(op) {
                return Err(JitMutatorError::UnsupportedConstruct(format!(
                    "unsupported binary operator {op:?}"
                )));
            }
            validate_expr(lhs, lim, nd)?;
            validate_expr(rhs, lim, nd)
        }
        GeneralExpr::TableNew { array_items, map_items } => {
            for a in array_items {
                validate_expr(a, lim, nd)?;
            }
            for (k, v) in map_items {
                validate_expr(k, lim, nd)?;
                validate_expr(v, lim, nd)?;
            }
            Ok(())
        }
        GeneralExpr::TableGet { table, key } => {
            validate_expr(table, lim, nd)?;
            validate_expr(key, lim, nd)
        }
        GeneralExpr::Call { callee, args } => {
            validate_expr(callee, lim, nd)?;
            for a in args {
                validate_expr(a, lim, nd)?;
            }
            Ok(())
        }
        GeneralExpr::BuiltinCall { name, args } => {
            if GeneralBuiltin::from_name(name).is_none() {
                return Err(JitMutatorError::UnsupportedConstruct(format!(
                    "unknown builtin '{name}'"
                )));
            }
            for a in args {
                validate_expr(a, lim, nd)?;
            }
            Ok(())
        }
    }
}

fn is_supported_binary_op(op: &LuaTok) -> bool {
    matches!(
        op,
        LuaTok::KwAnd
            | LuaTok::KwOr
            | LuaTok::Concat
            | LuaTok::Plus
            | LuaTok::Minus
            | LuaTok::Star
            | LuaTok::Slash
            | LuaTok::FloorDiv
            | LuaTok::Percent
            | LuaTok::Caret
            | LuaTok::Amp
            | LuaTok::Pipe
            | LuaTok::Tilde
            | LuaTok::Shl
            | LuaTok::Shr
            | LuaTok::EqEq
            | LuaTok::TildeEq
            | LuaTok::Lt
            | LuaTok::LtEq
            | LuaTok::Gt
            | LuaTok::GtEq
    )
}
