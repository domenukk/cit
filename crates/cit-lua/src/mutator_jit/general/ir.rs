//! Tagged-value Tier-B IR definitions ([`GeneralExpr`], [`GeneralStmt`], [`GeneralFuncIr`],
//! [`GeneralIrProgram`]) shared by Cranelift, WebAssembly 2.0, and the portable IR interpreter.

use crate::jit::mutator_jit::lua_parser::LuaTok;

/// Expression in the General Tagged-Value IR.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum GeneralExpr {
    Nil,
    Bool(bool),
    Int(i64),
    FloatBits(u64),
    ConstStr(u32),
    Var(u32),
    Upval(u32),
    GetBuf,
    GetMaxSize,
    GetGlobalEnv,
    VarargFirst,
    SingleVal(Box<GeneralExpr>),
    ClosureNew { proto_id: u32 },
    TableNew { array_items: Vec<GeneralExpr>, map_items: Vec<(GeneralExpr, GeneralExpr)> },
    TableGet { table: Box<GeneralExpr>, key: Box<GeneralExpr> },
    Unary { op: LuaTok, expr: Box<GeneralExpr> },
    Binary { op: LuaTok, lhs: Box<GeneralExpr>, rhs: Box<GeneralExpr> },
    Call { callee: Box<GeneralExpr>, args: Vec<GeneralExpr> },
    BuiltinCall { name: String, args: Vec<GeneralExpr> },
    GetMultiRet(u32),
}

/// Statement in the General Tagged-Value IR.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum GeneralStmt {
    AssignVar {
        var: u32,
        expr: GeneralExpr,
    },
    AssignUpval {
        upval: u32,
        expr: GeneralExpr,
    },
    AssignBuf {
        expr: GeneralExpr,
    },
    TableSet {
        table: GeneralExpr,
        key: GeneralExpr,
        val: GeneralExpr,
    },
    MultiAssignCall {
        call: GeneralExpr,
        targets: Vec<GeneralAssignTarget>,
    },
    ExprStmt(GeneralExpr),
    If {
        cond: GeneralExpr,
        then_body: Vec<GeneralStmt>,
        else_body: Vec<GeneralStmt>,
    },
    While {
        cond: GeneralExpr,
        body: Vec<GeneralStmt>,
    },
    RepeatUntil {
        body: Vec<GeneralStmt>,
        cond: GeneralExpr,
    },
    ForRange {
        loop_var: u32,
        start: GeneralExpr,
        end: GeneralExpr,
        step: GeneralExpr,
        body: Vec<GeneralStmt>,
    },
    ForIn {
        key_var: u32,
        val_vars: Vec<u32>,
        closer_var: Option<u32>,
        iter_kind: GeneralForInKind,
        iter_arg: GeneralExpr,
        body: Vec<GeneralStmt>,
    },
    AllocUpvalCell(u32),
    CloseVar(u32),
    /// Clear a dead block-scoped local's GC root slot without altering numeric SSA eligibility.
    ClearVar(u32),
    /// Update `ctx.current_line` for Lua 5.4 `file:line` error locations and `debug.traceback`.
    SetLine(u32),
    /// Update `ctx.diag_hint` with packed `(hint0: u32, hint1: u32)` source provenance for VM runtime errors.
    SetDiag(u64),
    Break,
    Goto(u32),
    Label(u32),
    Return(Vec<GeneralExpr>),
    TailCall {
        callee: GeneralExpr,
        args: Vec<GeneralExpr>,
    },
    IfPreambleNotHydrated(Vec<GeneralStmt>),
}

impl GeneralStmt {
    /// Return `true` for non-semantic metadata statements (`SetLine`, `SetDiag`, `ClearVar`).
    #[inline]
    #[must_use]
    pub const fn is_meta(&self) -> bool {
        matches!(self, Self::SetLine(_) | Self::SetDiag(_) | Self::ClearVar(_))
    }
}

fn expr_is_non_mm_int(expr: &GeneralExpr) -> bool {
    matches!(expr, GeneralExpr::Int(_) | GeneralExpr::GetMaxSize)
}

fn expr_is_non_mm_num(expr: &GeneralExpr) -> bool {
    matches!(expr, GeneralExpr::Int(_) | GeneralExpr::FloatBits(_) | GeneralExpr::GetMaxSize)
}

/// Return `true` if evaluating `expr` can invoke Lua/builtin code, metamethods, or GC allocation.
#[must_use]
pub fn expr_may_gc(expr: &GeneralExpr) -> bool {
    match expr {
        GeneralExpr::Call { .. }
        | GeneralExpr::BuiltinCall { .. }
        | GeneralExpr::ClosureNew { .. }
        | GeneralExpr::TableNew { .. } => true,
        GeneralExpr::TableGet { table, key } => {
            if matches!(&**table, GeneralExpr::GetBuf) {
                expr_may_gc(key)
            } else {
                true
            }
        }
        GeneralExpr::SingleVal(inner) => expr_may_gc(inner),
        GeneralExpr::Unary { op, expr: inner } => match op {
            LuaTok::KwNot => expr_may_gc(inner),
            LuaTok::Hash => !matches!(&**inner, GeneralExpr::ConstStr(_) | GeneralExpr::GetBuf),
            LuaTok::Minus => !expr_is_non_mm_num(inner),
            LuaTok::Tilde => !expr_is_non_mm_int(inner),
            _ => true,
        },
        GeneralExpr::Binary { op, lhs, rhs } => match op {
            LuaTok::KwAnd | LuaTok::KwOr => expr_may_gc(lhs) || expr_may_gc(rhs),
            LuaTok::Concat => true,
            LuaTok::Amp | LuaTok::Pipe | LuaTok::Tilde | LuaTok::Shl | LuaTok::Shr => {
                !(expr_is_non_mm_int(lhs) && expr_is_non_mm_int(rhs))
            }
            LuaTok::EqEq | LuaTok::TildeEq => {
                !(matches!(
                    lhs.as_ref(),
                    GeneralExpr::Nil
                        | GeneralExpr::Bool(_)
                        | GeneralExpr::Int(_)
                        | GeneralExpr::FloatBits(_)
                        | GeneralExpr::ConstStr(_)
                ) && matches!(
                    rhs.as_ref(),
                    GeneralExpr::Nil
                        | GeneralExpr::Bool(_)
                        | GeneralExpr::Int(_)
                        | GeneralExpr::FloatBits(_)
                        | GeneralExpr::ConstStr(_)
                ))
            }
            _ => !(expr_is_non_mm_num(lhs) && expr_is_non_mm_num(rhs)),
        },
        _ => false,
    }
}

/// Return `true` if `stmts` can invoke a Lua/builtin call, allocate GC objects, close a `<close>`
/// variable, or run a loop backedge safepoint (requiring a `GcShadowFrame` when active).
#[must_use]
pub fn stmts_can_gc_or_call(stmts: &[GeneralStmt]) -> bool {
    stmts.iter().any(|s| match s {
        GeneralStmt::While { .. }
        | GeneralStmt::RepeatUntil { .. }
        | GeneralStmt::ForRange { .. }
        | GeneralStmt::ForIn { .. }
        | GeneralStmt::MultiAssignCall { .. }
        | GeneralStmt::CloseVar(_)
        | GeneralStmt::TailCall { .. }
        | GeneralStmt::Goto(_) => true,
        GeneralStmt::TableSet { .. } => true,
        GeneralStmt::AssignVar { expr, .. }
        | GeneralStmt::AssignUpval { expr, .. }
        | GeneralStmt::AssignBuf { expr }
        | GeneralStmt::ExprStmt(expr) => expr_may_gc(expr),
        GeneralStmt::Return(exprs) => exprs.iter().any(expr_may_gc),
        GeneralStmt::If { cond, then_body, else_body } => {
            expr_may_gc(cond) || stmts_can_gc_or_call(then_body) || stmts_can_gc_or_call(else_body)
        }
        GeneralStmt::IfPreambleNotHydrated(body) => stmts_can_gc_or_call(body),
        GeneralStmt::AllocUpvalCell(_)
        | GeneralStmt::ClearVar(_)
        | GeneralStmt::SetLine(_)
        | GeneralStmt::SetDiag(_)
        | GeneralStmt::Break
        | GeneralStmt::Label(_) => false,
    })
}

/// Kind of iterator in a generic `for` loop.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum GeneralForInKind {
    Ipairs,
    Pairs,
    CustomCallable,
}

/// Target slot in a multi-assignment (`local a, b = f()` or `a, t[k] = f()`).
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum GeneralAssignTarget {
    Var(u32),
    Upval(u32),
    Buf,
    TableField {
        table_var: u32,
        key_var: u32,
    },
    /// Intentionally dropped target (e.g. non-writable ABI slot) that never clobbers `Var(0)`.
    Discard,
}

/// Storage location of a lexical local variable or generic-`for` state slot for `debug.getlocal`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum DebugLocalSlot {
    /// Local variable register `var_id`.
    Var(u32),
    /// Heap-promoted upvalue cell index `upval_id` (resolved via `arena.upval_remap[upval_id]`).
    Upval(u32),
    /// Placeholder hidden generic-`for` control state slot (`nil` value).
    NilState,
}

/// Source-level local variable lifetime metadata used by `debug.getlocal` and `debug.setlocal`.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct LocalVarDebug {
    pub name: String,
    pub slot: DebugLocalSlot,
    /// 1-based source line where the variable enters scope (after its initializer).
    pub start_line: u32,
    /// Inclusive 1-based source line where the variable leaves scope (`u32::MAX` for open end).
    pub end_line: u32,
}

/// Lowered IR for a single Lua function (main entry or nested `local function` / `FuncLit`).
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct GeneralFuncIr {
    pub num_vars: u32,
    pub num_params: u32,
    pub param_vars: Vec<u32>,
    pub param_upvals: Vec<(u32, u32)>,
    pub local_upvals: Vec<u32>,
    pub is_vararg: bool,
    pub num_labels: u32,
    pub debug_name: Option<String>,
    pub linedefined: u32,
    pub lastlinedefined: u32,
    pub param_names: Vec<String>,
    pub local_debug: Vec<LocalVarDebug>,
    pub stmts: Vec<GeneralStmt>,
}

/// Complete multi-function program ready for Cranelift compilation.
#[derive(Debug, Clone)]
pub struct GeneralIrProgram {
    pub main_func: GeneralFuncIr,
    pub sub_funcs: Vec<GeneralFuncIr>,
    pub num_upvalues: u32,
    pub num_persistent_upvalues: u32,
    pub uses_cross_call_state: bool,
    pub uses_testcase_state: bool,
    pub constants: Vec<Vec<u8>>,
    pub uses_donors: bool,
    pub upval_names: Vec<String>,
}

impl GeneralIrProgram {
    /// Compute bitmask of `proto_id < 64` sub-functions with `is_vararg == true`.
    #[must_use]
    pub fn vararg_subfunc_mask(&self) -> u64 {
        let mut mask = 0u64;
        for (i, f) in self.sub_funcs.iter().enumerate().take(64) {
            if f.is_vararg {
                mask |= 1u64 << i;
            }
        }
        mask
    }

    /// Compute bitmask of `proto_id < 64` sub-functions that require `jit_gen_call_reg`
    /// (`is_vararg` or contains a proper tail call `GeneralStmt::TailCall`).
    #[must_use]
    pub fn slow_call_subfunc_mask(&self) -> u64 {
        let mut mask = 0u64;
        for (i, f) in self.sub_funcs.iter().enumerate().take(64) {
            if f.is_vararg || stmts_have_tail_call(&f.stmts) {
                mask |= 1u64 << i;
            }
        }
        mask
    }

    /// Compute exact per-sub-function `is_vararg` flags (for `proto_id >= 64`).
    #[must_use]
    pub fn vararg_subfuncs(&self) -> Vec<bool> {
        self.sub_funcs.iter().map(|f| f.is_vararg).collect()
    }

    /// Compute exact per-sub-function slow-call flags (mirroring `slow_call_subfunc_mask` for `proto_id >= 64`).
    #[must_use]
    pub fn slow_call_subfuncs(&self) -> Vec<bool> {
        self.sub_funcs.iter().map(|f| f.is_vararg || stmts_have_tail_call(&f.stmts)).collect()
    }
}

/// Return `true` if `stmts` contains any [`GeneralStmt::TailCall`].
#[must_use]
pub fn stmts_have_tail_call(stmts: &[GeneralStmt]) -> bool {
    stmts.iter().any(|s| match s {
        GeneralStmt::TailCall { .. } => true,
        GeneralStmt::If { then_body, else_body, .. } => {
            stmts_have_tail_call(then_body) || stmts_have_tail_call(else_body)
        }
        GeneralStmt::While { body, .. }
        | GeneralStmt::RepeatUntil { body, .. }
        | GeneralStmt::ForRange { body, .. }
        | GeneralStmt::ForIn { body, .. }
        | GeneralStmt::IfPreambleNotHydrated(body) => stmts_have_tail_call(body),
        _ => false,
    })
}
