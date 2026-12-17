//! Target-neutral analysis for pure 64-bit integer self-recursive Lua sub-functions, shared
//! between native Cranelift (`codegen::fast_self_rec`) and WebAssembly (`wasm_codegen::fast_loops`).

use std::collections::HashSet;

use super::{GeneralExpr, GeneralFuncIr, GeneralStmt};
use crate::jit::mutator_jit::lua_parser::LuaTok;

/// Verified structural summary for a pure integer self-recursive Lua sub-function.
#[derive(Debug, Clone)]
pub(super) struct SelfRecPlan {
    pub(super) self_uv: u32,
    pub(super) param_count: usize,
    pub(super) callee_alias_vars: HashSet<u32>,
}

struct SelfRecAnalyzeState {
    param_count: usize,
    self_uv: Option<u32>,
    ever_alias_vars: HashSet<u32>,
    ever_i64_vars: HashSet<u32>,
    call_count: usize,
}

impl SelfRecAnalyzeState {
    fn bind_self_uv(&mut self, u: u32) -> bool {
        match self.self_uv {
            None => {
                self.self_uv = Some(u);
                true
            }
            Some(prev) => prev == u,
        }
    }

    fn check_stmts(
        &mut self,
        stmts: &[GeneralStmt],
        alias_vars: &mut HashSet<u32>,
        init_i64_vars: &mut HashSet<u32>,
    ) -> Option<bool> {
        let mut returned = false;
        for stmt in stmts {
            if stmt.is_meta() {
                continue;
            }
            if returned {
                return None;
            }
            match stmt {
                GeneralStmt::AssignVar { var, expr } => {
                    if let GeneralExpr::Upval(u) = expr {
                        if self.ever_i64_vars.contains(var) || !self.bind_self_uv(*u) {
                            return None;
                        }
                        alias_vars.insert(*var);
                        self.ever_alias_vars.insert(*var);
                        continue;
                    }
                    if self.ever_alias_vars.contains(var) {
                        return None;
                    }
                    self.check_i64_expr(expr, alias_vars, init_i64_vars)?;
                    init_i64_vars.insert(*var);
                    self.ever_i64_vars.insert(*var);
                }
                GeneralStmt::If { cond, then_body, else_body } => {
                    self.check_cond_expr(cond, alias_vars, init_i64_vars)?;
                    let mut t_alias = alias_vars.clone();
                    let mut e_alias = alias_vars.clone();
                    let mut t_init = init_i64_vars.clone();
                    let mut e_init = init_i64_vars.clone();
                    let t_ret = self.check_stmts(then_body, &mut t_alias, &mut t_init)?;
                    let e_ret = self.check_stmts(else_body, &mut e_alias, &mut e_init)?;
                    if t_ret && e_ret {
                        returned = true;
                    } else if !t_ret && !e_ret {
                        alias_vars.retain(|v| t_alias.contains(v) && e_alias.contains(v));
                        init_i64_vars.retain(|v| t_init.contains(v) && e_init.contains(v));
                    } else if t_ret {
                        *alias_vars = e_alias;
                        *init_i64_vars = e_init;
                    } else {
                        *alias_vars = t_alias;
                        *init_i64_vars = t_init;
                    }
                }
                GeneralStmt::Return(exprs) => {
                    if exprs.len() != 1 {
                        return None;
                    }
                    self.check_i64_expr(&exprs[0], alias_vars, init_i64_vars)?;
                    returned = true;
                }
                _ => return None,
            }
        }
        Some(returned)
    }

    fn check_i64_expr(
        &mut self,
        expr: &GeneralExpr,
        alias_vars: &HashSet<u32>,
        init_i64_vars: &HashSet<u32>,
    ) -> Option<()> {
        match expr {
            GeneralExpr::Int(_) => Some(()),
            GeneralExpr::Var(v)
                if init_i64_vars.contains(v) && !self.ever_alias_vars.contains(v) =>
            {
                Some(())
            }
            GeneralExpr::SingleVal(inner)
            | GeneralExpr::Unary { op: LuaTok::Minus | LuaTok::Tilde, expr: inner } => {
                self.check_i64_expr(inner, alias_vars, init_i64_vars)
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
            } => {
                self.check_i64_expr(lhs, alias_vars, init_i64_vars)?;
                self.check_i64_expr(rhs, alias_vars, init_i64_vars)
            }
            GeneralExpr::Binary { op: LuaTok::FloorDiv | LuaTok::Percent, lhs, rhs } => {
                let GeneralExpr::Int(d) = **rhs else { return None };
                if d <= 0 {
                    return None;
                }
                self.check_i64_expr(lhs, alias_vars, init_i64_vars)
            }
            GeneralExpr::Call { callee, args } if args.len() == self.param_count => {
                let is_self = match &**callee {
                    GeneralExpr::Upval(u) => self.bind_self_uv(*u),
                    GeneralExpr::Var(v) => alias_vars.contains(v),
                    _ => false,
                };
                if !is_self {
                    return None;
                }
                for a in args {
                    self.check_i64_expr(a, alias_vars, init_i64_vars)?;
                }
                self.call_count += 1;
                Some(())
            }
            _ => None,
        }
    }

    fn check_cond_expr(
        &mut self,
        expr: &GeneralExpr,
        alias_vars: &HashSet<u32>,
        init_i64_vars: &HashSet<u32>,
    ) -> Option<()> {
        match expr {
            GeneralExpr::SingleVal(inner)
            | GeneralExpr::Unary { op: LuaTok::KwNot, expr: inner } => {
                self.check_cond_expr(inner, alias_vars, init_i64_vars)
            }
            GeneralExpr::Binary { op: LuaTok::KwAnd | LuaTok::KwOr, lhs, rhs } => {
                self.check_cond_expr(lhs, alias_vars, init_i64_vars)?;
                self.check_cond_expr(rhs, alias_vars, init_i64_vars)
            }
            GeneralExpr::Binary {
                op:
                    LuaTok::Lt
                    | LuaTok::LtEq
                    | LuaTok::Gt
                    | LuaTok::GtEq
                    | LuaTok::EqEq
                    | LuaTok::TildeEq,
                lhs,
                rhs,
            } => {
                self.check_i64_expr(lhs, alias_vars, init_i64_vars)?;
                self.check_i64_expr(rhs, alias_vars, init_i64_vars)
            }
            _ => None,
        }
    }
}

/// Analyzes `func_ir` for unboxed `i64` self-recursion eligibility.
#[must_use]
pub(super) fn analyze_fast_i64_self_rec(func_ir: &GeneralFuncIr) -> Option<SelfRecPlan> {
    if func_ir.is_vararg
        || func_ir.num_labels != 0
        || !func_ir.local_upvals.is_empty()
        || !func_ir.param_upvals.is_empty()
        || !(1..=3).contains(&func_ir.param_vars.len())
        || func_ir.param_vars.len() != func_ir.num_params as usize
    {
        return None;
    }
    let mut init_i64_vars: HashSet<u32> = func_ir.param_vars.iter().copied().collect();
    let mut alias_vars: HashSet<u32> = HashSet::new();
    let mut state = SelfRecAnalyzeState {
        param_count: func_ir.param_vars.len(),
        self_uv: None,
        ever_alias_vars: HashSet::new(),
        ever_i64_vars: init_i64_vars.clone(),
        call_count: 0,
    };
    let always_ret = state.check_stmts(&func_ir.stmts, &mut alias_vars, &mut init_i64_vars)?;
    if !always_ret || state.call_count == 0 {
        return None;
    }
    Some(SelfRecPlan {
        self_uv: state.self_uv?,
        param_count: state.param_count,
        callee_alias_vars: state.ever_alias_vars,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn base_rec_ir(stmts: Vec<GeneralStmt>, num_vars: u32) -> GeneralFuncIr {
        GeneralFuncIr {
            num_vars,
            num_params: 1,
            param_vars: vec![0],
            param_upvals: Vec::new(),
            local_upvals: Vec::new(),
            is_vararg: false,
            num_labels: 0,
            debug_name: Some("f".to_string()),
            linedefined: 1,
            lastlinedefined: 10,
            param_names: vec!["n".to_string()],
            local_debug: Vec::new(),
            stmts,
        }
    }

    #[test]
    fn rejects_branch_leaking_or_dual_role_alias_vars() {
        let cond = GeneralExpr::Binary {
            op: LuaTok::Gt,
            lhs: Box::new(GeneralExpr::Var(0)),
            rhs: Box::new(GeneralExpr::Int(0)),
        };
        let dec = GeneralExpr::Binary {
            op: LuaTok::Minus,
            lhs: Box::new(GeneralExpr::Var(0)),
            rhs: Box::new(GeneralExpr::Int(1)),
        };
        // Dual role: var 1 is `i64` in `then`, callee alias in `else`.
        let dual_ir = base_rec_ir(
            vec![GeneralStmt::If {
                cond: cond.clone(),
                then_body: vec![
                    GeneralStmt::AssignVar { var: 1, expr: GeneralExpr::Int(42) },
                    GeneralStmt::Return(vec![GeneralExpr::Var(1)]),
                ],
                else_body: vec![
                    GeneralStmt::AssignVar { var: 1, expr: GeneralExpr::Upval(0) },
                    GeneralStmt::Return(vec![GeneralExpr::Call {
                        callee: Box::new(GeneralExpr::Var(1)),
                        args: vec![dec.clone()],
                    }]),
                ],
            }],
            2,
        );
        assert!(analyze_fast_i64_self_rec(&dual_ir).is_none());

        // Branch leak: var 1 assigned `Upval(0)` only in `then`, called after `if`.
        let leak_ir = base_rec_ir(
            vec![
                GeneralStmt::If {
                    cond,
                    then_body: vec![GeneralStmt::AssignVar { var: 1, expr: GeneralExpr::Upval(0) }],
                    else_body: Vec::new(),
                },
                GeneralStmt::Return(vec![GeneralExpr::Call {
                    callee: Box::new(GeneralExpr::Var(1)),
                    args: vec![dec],
                }]),
            ],
            2,
        );
        assert!(analyze_fast_i64_self_rec(&leak_ir).is_none());
    }
}
