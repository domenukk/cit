//! Genuine Lua 5.4 AST-to-Cranelift IR Lowerer (`boajit::jit::mutator_jit::lua_lower`).
//!
//! Lowers parsed [`LuaAstStmt`] / [`LuaAstExpr`] nodes into [`MutatorIrProgram`] for Cranelift
//! x86-64 native code generation. Fails closed with [`JitMutatorError::UnsupportedConstruct`] on
//! any Lua construct outside the native Cranelift IR subset.

mod assign;

use std::collections::{HashMap, HashSet};

use rustc_hash::FxHashMap;

use super::lua_parser::{parse_lua_mutator_chunk_parts, LuaAstExpr, LuaAstStmt};
use super::{
    compile_general_for_target, compile_ir_for_target, CompiledJitMutator, JitMutatorError,
    MutatorExpr, MutatorIrProgram, MutatorStmt,
};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(super) struct SymbolId(pub(super) usize);

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct SliceVarBinding {
    pub(super) start_var: u32,
    pub(super) end_var: u32,
    pub(super) declared_at_mutation_count: u32,
    pub(super) dyn_slot: Option<u32>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct PatternChoiceEntry {
    pub(super) pat_const_idx: u32,
    pub(super) choices_pool_idx: u32,
}

/// Lua 5.4 truthiness and value domain of a Tier-A unboxed 64-bit scalar variable.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum ScalarKind {
    /// Non-nil Lua integer (every value including `0` is truthy in Lua 5.4).
    Int,
    /// Lua boolean (`0` = `false`, non-zero = `true`).
    Bool,
    /// Statically `nil` (`0`, always falsy).
    AlwaysNil,
    /// `nil` (`0`) or positive integer (`>= 1`, e.g. `string.find` index).
    NullablePosInt,
    /// Mixed domain where `0` could represent either `false`/`nil` or integer `0`; fails closed on truthiness tests.
    Ambiguous,
}

impl ScalarKind {
    #[inline]
    #[must_use]
    pub(super) const fn join(self, other: Self) -> Self {
        match (self, other) {
            (Self::Int, Self::Int) => Self::Int,
            (Self::Bool, Self::Bool) => Self::Bool,
            (Self::AlwaysNil, Self::AlwaysNil) => Self::AlwaysNil,
            (Self::NullablePosInt, Self::NullablePosInt)
            | (Self::AlwaysNil, Self::NullablePosInt)
            | (Self::NullablePosInt, Self::AlwaysNil) => Self::NullablePosInt,
            _ => Self::Ambiguous,
        }
    }
}

/// Compile-time constant value stored inside a string-keyed scalar enum table (`local K = { MIN = 8 }`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) enum ConstScalarVal {
    Int(i64),
    Bool(bool),
    Bytes(Vec<u8>),
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) enum SymbolState {
    Scalar { var: u32, kind: ScalarKind },
    SingleByte { var: u32 },
    Slice(SliceVarBinding),
    ConstString { bytes: Vec<u8>, slot: Option<u32> },
    DynBytes { slot: u32 },
    DynStrTuple { base_slot: u32, len: u32 },
    DynIntList { list_id: u32, tuple_arity: usize, str_arena_slot: Option<u32> },
    CondIntList { cond_var: u32, then_list_id: u32, else_list_id: u32, tuple_arity: usize },
    IntTuple(Vec<u32>),
    ConstIntMap { pairs: Vec<(i64, i64)>, default_val: i64 },
    ConstStrMap(FxHashMap<Vec<u8>, ConstScalarVal>),
    ConstStrPool(u32),
    ConstPatternChoicesList(Vec<PatternChoiceEntry>),
    ConstPatternChoicePair(PatternChoiceEntry),
    Divergent(String),
}

#[derive(Clone, Debug)]
pub(super) struct SymbolEntry {
    pub(super) name: String,
    pub(super) state: SymbolState,
    pub(super) is_const: bool,
    pub(super) scalar_var: Option<u32>,
    pub(super) single_byte_var: Option<u32>,
    pub(super) slice_vars: Option<(u32, u32)>,
    pub(super) dyn_slot: Option<u32>,
    pub(super) buf_len_at_mut: Option<u32>,
    pub(super) nullable_guard_var: Option<u32>,
}

/// Arena index of a declared Tier-A local helper function in [`LuaMutatorLowerer::local_func_defs`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(super) struct LocalFuncId(pub(super) usize);

/// Snapshot of lexical identifier resolution, buffer aliases, and local helper declarations.
#[derive(Clone, Debug)]
pub(super) struct LexicalScopeSnapshot {
    scope: HashMap<String, SymbolId>,
    buf_aliases: HashSet<String>,
    const_buf_aliases: HashSet<String>,
    local_funcs: HashMap<String, LocalFuncId>,
}

/// Complete mutable per-symbol and static-bound snapshot captured across control-flow branches.
#[derive(Clone, Debug)]
pub(super) struct SymbolBranchSnapshot {
    pub(super) symbols: Vec<SymbolEntry>,
    pub(super) var_static_bounds: HashMap<u32, (i64, i64)>,
    pub(super) buf_mutation_count: u32,
}

#[derive(Clone, Debug)]
pub(super) struct LocalFuncDef {
    pub(super) params: Vec<String>,
    pub(super) body: Vec<LuaAstStmt>,
    pub(super) decl_scope: LexicalScopeSnapshot,
}

pub(super) enum PreparedAssignTarget {
    BufNoop,
    Scalar(SymbolId),
    BufAppend,
    BufIndex(u32),
    IntListIndex(u32, u32, SymbolId),
}

pub(super) const MAX_INLINED_CALLS: usize = 256;

pub(crate) struct LuaMutatorLowerer {
    pub(super) buf_aliases: HashSet<String>,
    pub(super) const_buf_aliases: HashSet<String>,
    pub(super) max_size_ident: Option<String>,
    pub(super) scope: HashMap<String, SymbolId>,
    pub(super) symbols: Vec<SymbolEntry>,
    pub(super) var_static_bounds: HashMap<u32, (i64, i64)>,
    pub(super) loop_outer_symbol_watermark: usize,
    pub(super) used_slice_start_vars: HashSet<u32>,
    pub(super) buf_mutation_count: u32,
    pub(super) local_funcs: HashMap<String, LocalFuncId>,
    pub(super) local_func_defs: Vec<LocalFuncDef>,
    pub(super) inlining_funcs: HashSet<String>,
    pub(super) inlined_calls: usize,
    pub(super) next_var: u32,
    pub(super) next_dyn_bytes: u32,
    pub(super) next_int_list: u32,
    pub(super) constants: Vec<Vec<u8>>,
    pub(super) const_map: FxHashMap<Vec<u8>, u32>,
    pub(super) snippet_pools: Vec<Vec<Vec<u8>>>,
    pub(super) error_messages: Vec<String>,
    pub(super) may_resize: bool,
    pub(super) has_str_find: bool,
    pub(super) eager_dyn_strings: bool,
    pub(super) saw_deferred_string_symbol: bool,
    pub(super) lazy_expr_depth: u32,
    pub(super) pending_cond_stmts: Vec<MutatorStmt>,
    pub(super) continue_label: Option<String>,
    pub(super) mutated_int_table_names: HashSet<String>,
}

impl LuaMutatorLowerer {
    pub(crate) fn new(params: &[String], eager_dyn_strings: bool) -> Self {
        let mut buf_aliases = HashSet::new();
        if let Some(p0) = params.first() {
            buf_aliases.insert(p0.clone());
        } else {
            buf_aliases.insert(String::from("buf"));
            buf_aliases.insert(String::from("input"));
        }
        let max_size_ident = params.get(1).cloned();
        Self {
            buf_aliases,
            const_buf_aliases: HashSet::new(),
            max_size_ident,
            scope: HashMap::new(),
            symbols: Vec::new(),
            var_static_bounds: HashMap::new(),
            loop_outer_symbol_watermark: 0,
            used_slice_start_vars: HashSet::new(),
            buf_mutation_count: 0,
            local_funcs: HashMap::new(),
            local_func_defs: Vec::new(),
            inlining_funcs: HashSet::new(),
            inlined_calls: 0,
            next_var: 0,
            next_dyn_bytes: 0,
            next_int_list: 0,
            constants: Vec::new(),
            const_map: FxHashMap::default(),
            snippet_pools: Vec::new(),
            error_messages: Vec::new(),
            may_resize: false,
            has_str_find: false,
            eager_dyn_strings,
            saw_deferred_string_symbol: false,
            lazy_expr_depth: 0,
            pending_cond_stmts: Vec::new(),
            continue_label: None,
            mutated_int_table_names: HashSet::new(),
        }
    }

    pub(crate) fn lower_program(
        params: &[String],
        full_body: &[LuaAstStmt],
    ) -> Result<MutatorIrProgram, JitMutatorError> {
        let mut first = Self::new(params, false);
        match first.lower_body_stmts(full_body) {
            Ok(stmts) => Ok(first.finish_ir(stmts)),
            Err(err @ JitMutatorError::SyntaxError(_)) => Err(err),
            Err(err) if !first.saw_deferred_string_symbol => Err(err),
            Err(_) => Self::new(params, true).lower_body(full_body),
        }
    }

    pub(super) fn get_local_func(&self, name: &str) -> Option<&LocalFuncDef> {
        let &fid = self.local_funcs.get(name)?;
        self.local_func_defs.get(fid.0)
    }

    pub(super) fn snapshot_scope(&self) -> LexicalScopeSnapshot {
        LexicalScopeSnapshot {
            scope: self.scope.clone(),
            buf_aliases: self.buf_aliases.clone(),
            const_buf_aliases: self.const_buf_aliases.clone(),
            local_funcs: self.local_funcs.clone(),
        }
    }

    pub(super) fn restore_scope(&mut self, snap: LexicalScopeSnapshot) {
        self.scope = snap.scope;
        self.buf_aliases = snap.buf_aliases;
        self.const_buf_aliases = snap.const_buf_aliases;
        self.local_funcs = snap.local_funcs;
    }

    pub(super) fn snapshot_branch_state(&self) -> SymbolBranchSnapshot {
        SymbolBranchSnapshot {
            symbols: self.symbols.clone(),
            var_static_bounds: self.var_static_bounds.clone(),
            buf_mutation_count: self.buf_mutation_count,
        }
    }

    pub(super) fn restore_branch_state(&mut self, snap: &SymbolBranchSnapshot) {
        for (idx, pre_sym) in snap.symbols.iter().enumerate() {
            if let Some(cur) = self.symbols.get_mut(idx) {
                cur.state = pre_sym.state.clone();
                cur.nullable_guard_var = pre_sym.nullable_guard_var;
                cur.buf_len_at_mut = pre_sym.buf_len_at_mut;
            }
        }
        self.var_static_bounds = snap.var_static_bounds.clone();
        self.buf_mutation_count = snap.buf_mutation_count;
    }

    pub(super) fn declare_symbol(&mut self, name: &str, state: SymbolState) -> SymbolId {
        let scalar_var = match &state {
            SymbolState::Scalar { var, .. } => Some(*var),
            _ => None,
        };
        let single_byte_var = match &state {
            SymbolState::SingleByte { var } => Some(*var),
            _ => None,
        };
        let slice_vars = match &state {
            SymbolState::Slice(b) => Some((b.start_var, b.end_var)),
            _ => None,
        };
        let dyn_slot = match &state {
            SymbolState::ConstString { slot, .. } => *slot,
            SymbolState::DynBytes { slot } => Some(*slot),
            SymbolState::Slice(b) => b.dyn_slot,
            _ => None,
        };
        let id = SymbolId(self.symbols.len());
        self.symbols.push(SymbolEntry {
            name: name.to_string(),
            state,
            is_const: false,
            scalar_var,
            single_byte_var,
            slice_vars,
            dyn_slot,
            buf_len_at_mut: None,
            nullable_guard_var: None,
        });
        self.buf_aliases.remove(name);
        self.const_buf_aliases.remove(name);
        self.local_funcs.remove(name);
        self.scope.insert(name.to_string(), id);
        id
    }

    #[inline]
    pub(super) fn flush_pending_stmts(&mut self, out: &mut Vec<MutatorStmt>) {
        if !self.pending_cond_stmts.is_empty() {
            out.append(&mut self.pending_cond_stmts);
        }
    }

    pub(super) fn declare_const_string_symbol(
        &mut self,
        name: &str,
        bytes: Vec<u8>,
        out: &mut Vec<MutatorStmt>,
    ) -> SymbolId {
        let slot = self.alloc_dyn_bytes_slot();
        out.push(MutatorStmt::DynBytesClear { slot });
        if !bytes.is_empty() {
            let const_idx = self.intern_const(bytes.clone());
            out.push(MutatorStmt::DynBytesAppendConst { slot, const_idx });
        }
        self.declare_symbol(name, SymbolState::ConstString { bytes, slot: Some(slot) })
    }

    pub(super) fn bind_fresh_local_var(&mut self, name: &str) -> u32 {
        self.bind_fresh_local_var_kind(name, ScalarKind::Int)
    }

    pub(super) fn bind_fresh_local_var_kind(&mut self, name: &str, kind: ScalarKind) -> u32 {
        let vid = self.alloc_anon_var();
        self.declare_symbol(name, SymbolState::Scalar { var: vid, kind });
        vid
    }

    pub(super) fn declare_local_slice_var(
        &mut self,
        name: &str,
        raw_s: MutatorExpr,
        raw_e: MutatorExpr,
        out: &mut Vec<MutatorStmt>,
    ) -> Result<(), JitMutatorError> {
        let (eff_s, eff_e) = self.resolve_lua_slice_bounds(raw_s, raw_e)?;
        self.flush_pending_stmts(out);
        let (start_var, end_var) = (self.alloc_anon_var(), self.alloc_anon_var());
        out.push(MutatorStmt::AssignVar { var: start_var, expr: eff_s });
        out.push(MutatorStmt::AssignVar { var: end_var, expr: eff_e });
        let dyn_slot = if self.has_str_find {
            let slot = self.alloc_dyn_bytes_slot();
            out.push(MutatorStmt::DynBytesClear { slot });
            out.push(MutatorStmt::DynBytesAppendBufSub1 {
                slot,
                start: MutatorExpr::Var(start_var),
                end: MutatorExpr::Var(end_var),
            });
            Some(slot)
        } else {
            None
        };
        self.declare_symbol(
            name,
            SymbolState::Slice(SliceVarBinding {
                start_var,
                end_var,
                declared_at_mutation_count: self.buf_mutation_count,
                dyn_slot,
            }),
        );
        Ok(())
    }

    pub(super) fn lookup_assign_symbol(&self, name: &str) -> Result<SymbolId, JitMutatorError> {
        let sym_id = self.scope.get(name).copied().ok_or_else(|| {
            JitMutatorError::UnsupportedConstruct(format!(
                "assignment to undeclared variable '{name}' in Lua mutator"
            ))
        })?;
        if self.symbols[sym_id.0].is_const {
            return Err(JitMutatorError::SyntaxError(format!(
                "attempt to assign to const variable '{name}'"
            )));
        }
        Ok(sym_id)
    }

    pub(super) fn symbol_state(&self, name: &str) -> Result<Option<&SymbolState>, JitMutatorError> {
        let Some(&sym_id) = self.scope.get(name) else {
            return Ok(None);
        };
        match &self.symbols[sym_id.0].state {
            SymbolState::Divergent(reason) => {
                Err(JitMutatorError::UnsupportedConstruct(reason.clone()))
            }
            state => Ok(Some(state)),
        }
    }

    pub(super) fn symbol_nullable_guard_var(&self, name: &str) -> Option<u32> {
        let sym_id = *self.scope.get(name)?;
        self.symbols.get(sym_id.0)?.nullable_guard_var
    }

    pub(super) fn single_byte_var(&self, name: &str) -> Result<Option<u32>, JitMutatorError> {
        Ok(match self.symbol_state(name)? {
            Some(SymbolState::SingleByte { var }) => Some(*var),
            _ => None,
        })
    }

    pub(super) fn alloc_anon_var(&mut self) -> u32 {
        let id = self.next_var;
        self.next_var = self.next_var.saturating_add(1);
        id
    }

    pub(super) fn alloc_dyn_bytes_slot(&mut self) -> u32 {
        let id = self.next_dyn_bytes;
        self.next_dyn_bytes = self.next_dyn_bytes.saturating_add(1);
        id
    }

    pub(super) fn alloc_int_list_id(&mut self) -> u32 {
        let id = self.next_int_list;
        self.next_int_list = self.next_int_list.saturating_add(1);
        id
    }

    pub(super) fn record_buf_mutation(&mut self) {
        self.buf_mutation_count = self.buf_mutation_count.saturating_add(1);
    }

    pub(super) fn ensure_symbol_dyn_slot(&mut self, sym_id: SymbolId) -> u32 {
        match self.symbols[sym_id.0].dyn_slot {
            Some(s) => s,
            None => {
                let s = self.alloc_dyn_bytes_slot();
                self.symbols[sym_id.0].dyn_slot = Some(s);
                s
            }
        }
    }

    pub(super) fn assign_symbol_slice(
        &mut self,
        sym_id: SymbolId,
        raw_s: MutatorExpr,
        raw_e: MutatorExpr,
        out: &mut Vec<MutatorStmt>,
    ) -> Result<(), JitMutatorError> {
        if sym_id.0 < self.loop_outer_symbol_watermark
            && !matches!(self.symbols[sym_id.0].state, SymbolState::Slice(_))
        {
            return Err(JitMutatorError::UnsupportedConstruct(format!(
                "outer variable '{}' cannot transition to slice inside loop body",
                self.symbols[sym_id.0].name
            )));
        }
        let (eff_s, eff_e) = self.resolve_lua_slice_bounds(raw_s, raw_e)?;
        self.flush_pending_stmts(out);
        let (start_var, end_var) = match self.symbols[sym_id.0].slice_vars {
            Some(pair) => pair,
            None => {
                let sv = self.alloc_anon_var();
                let ev = self.alloc_anon_var();
                self.symbols[sym_id.0].slice_vars = Some((sv, ev));
                (sv, ev)
            }
        };
        let tmp_e = self.alloc_anon_var();
        out.push(MutatorStmt::AssignVar { var: tmp_e, expr: eff_e });
        out.push(MutatorStmt::AssignVar { var: start_var, expr: eff_s });
        out.push(MutatorStmt::AssignVar { var: end_var, expr: MutatorExpr::Var(tmp_e) });
        let dyn_slot = if self.has_str_find {
            let slot = self.ensure_symbol_dyn_slot(sym_id);
            out.push(MutatorStmt::DynBytesClear { slot });
            out.push(MutatorStmt::DynBytesAppendBufSub1 {
                slot,
                start: MutatorExpr::Var(start_var),
                end: MutatorExpr::Var(end_var),
            });
            Some(slot)
        } else {
            None
        };
        self.symbols[sym_id.0].state = SymbolState::Slice(SliceVarBinding {
            start_var,
            end_var,
            declared_at_mutation_count: self.buf_mutation_count,
            dyn_slot,
        });
        self.symbols[sym_id.0].buf_len_at_mut = None;
        self.symbols[sym_id.0].nullable_guard_var = None;
        Ok(())
    }

    pub(super) fn assign_symbol_single_byte(
        &mut self,
        sym_id: SymbolId,
        expr: MutatorExpr,
        out: &mut Vec<MutatorStmt>,
    ) -> Result<(), JitMutatorError> {
        if sym_id.0 < self.loop_outer_symbol_watermark
            && !matches!(self.symbols[sym_id.0].state, SymbolState::SingleByte { .. })
        {
            return Err(JitMutatorError::UnsupportedConstruct(format!(
                "outer variable '{}' cannot transition to single-byte string inside loop body",
                self.symbols[sym_id.0].name
            )));
        }
        let vid = match self.symbols[sym_id.0].single_byte_var {
            Some(v) => v,
            None => {
                let v = self.alloc_anon_var();
                self.symbols[sym_id.0].single_byte_var = Some(v);
                v
            }
        };
        self.flush_pending_stmts(out);
        out.push(MutatorStmt::AssignVar { var: vid, expr });
        self.symbols[sym_id.0].state = SymbolState::SingleByte { var: vid };
        self.symbols[sym_id.0].buf_len_at_mut = None;
        self.symbols[sym_id.0].nullable_guard_var = None;
        Ok(())
    }

    pub(super) fn assign_symbol_scalar(
        &mut self,
        sym_id: SymbolId,
        expr: MutatorExpr,
        out: &mut Vec<MutatorStmt>,
    ) -> Result<(), JitMutatorError> {
        self.assign_symbol_scalar_kind(sym_id, expr, ScalarKind::Int, out)
    }

    pub(super) fn assign_symbol_scalar_kind(
        &mut self,
        sym_id: SymbolId,
        expr: MutatorExpr,
        kind: ScalarKind,
        out: &mut Vec<MutatorStmt>,
    ) -> Result<(), JitMutatorError> {
        if sym_id.0 < self.loop_outer_symbol_watermark {
            match self.symbols[sym_id.0].state {
                SymbolState::Scalar { kind: old_kind, .. } if old_kind == kind => {}
                _ => {
                    return Err(JitMutatorError::UnsupportedConstruct(format!(
                        "outer variable '{}' cannot change scalar kind inside loop body",
                        self.symbols[sym_id.0].name
                    )));
                }
            }
        }
        let vid = match self.symbols[sym_id.0].scalar_var {
            Some(v) => v,
            None => {
                let v = self.alloc_anon_var();
                self.symbols[sym_id.0].scalar_var = Some(v);
                v
            }
        };
        self.var_static_bounds.remove(&vid);
        self.flush_pending_stmts(out);
        out.push(MutatorStmt::AssignVar { var: vid, expr });
        self.symbols[sym_id.0].state = SymbolState::Scalar { var: vid, kind };
        self.symbols[sym_id.0].buf_len_at_mut = None;
        self.symbols[sym_id.0].nullable_guard_var = None;
        Ok(())
    }

    pub(super) fn assign_symbol_const_string(
        &mut self,
        sym_id: SymbolId,
        bytes: Vec<u8>,
        out: &mut Vec<MutatorStmt>,
    ) -> Result<(), JitMutatorError> {
        if sym_id.0 < self.loop_outer_symbol_watermark {
            match &self.symbols[sym_id.0].state {
                SymbolState::DynBytes { .. } => {}
                SymbolState::ConstString { bytes: old_b, .. } if *old_b == bytes => {}
                _ => {
                    return Err(JitMutatorError::UnsupportedConstruct(format!(
                        "outer variable '{}' cannot change constant string inside loop body",
                        self.symbols[sym_id.0].name
                    )));
                }
            }
        }
        let slot = self.ensure_symbol_dyn_slot(sym_id);
        out.push(MutatorStmt::DynBytesClear { slot });
        if !bytes.is_empty() {
            let const_idx = self.intern_const(bytes.clone());
            out.push(MutatorStmt::DynBytesAppendConst { slot, const_idx });
        }
        if matches!(self.symbols[sym_id.0].state, SymbolState::DynBytes { .. }) {
            self.symbols[sym_id.0].state = SymbolState::DynBytes { slot };
        } else {
            self.symbols[sym_id.0].state = SymbolState::ConstString { bytes, slot: Some(slot) };
        }
        self.symbols[sym_id.0].buf_len_at_mut = None;
        self.symbols[sym_id.0].nullable_guard_var = None;
        Ok(())
    }

    pub(super) fn assign_symbol_dyn_bytes(
        &mut self,
        sym_id: SymbolId,
        rhs: &LuaAstExpr,
        out: &mut Vec<MutatorStmt>,
    ) -> Result<(), JitMutatorError> {
        if sym_id.0 < self.loop_outer_symbol_watermark
            && !matches!(self.symbols[sym_id.0].state, SymbolState::DynBytes { .. })
        {
            return Err(JitMutatorError::UnsupportedConstruct(format!(
                "outer variable '{}' cannot transition to dynamic string inside loop body",
                self.symbols[sym_id.0].name
            )));
        }
        let dst_slot = self.ensure_symbol_dyn_slot(sym_id);
        let tmp_slot = self.alloc_dyn_bytes_slot();
        self.lower_dyn_bytes_into(tmp_slot, rhs, out)?;
        out.push(MutatorStmt::DynBytesClear { slot: dst_slot });
        out.push(MutatorStmt::DynBytesAppendDyn { dst_slot, src_slot: tmp_slot });
        self.symbols[sym_id.0].state = SymbolState::DynBytes { slot: dst_slot };
        self.symbols[sym_id.0].nullable_guard_var = None;
        Ok(())
    }

    pub(super) fn use_slice_var(
        &mut self,
        name: &str,
    ) -> Result<Option<(MutatorExpr, MutatorExpr)>, JitMutatorError> {
        let Some(SymbolState::Slice(binding)) = self.symbol_state(name)?.cloned() else {
            return Ok(None);
        };
        if binding.declared_at_mutation_count != self.buf_mutation_count {
            return Err(JitMutatorError::UnsupportedConstruct(format!(
                "slice variable '{name}' used after buffer mutation requires pass-by-value copy"
            )));
        }
        self.used_slice_start_vars.insert(binding.start_var);
        Ok(Some((MutatorExpr::Var(binding.start_var), MutatorExpr::Var(binding.end_var))))
    }

    pub(super) fn intern_const(&mut self, bytes: Vec<u8>) -> u32 {
        if let Some(&idx) = self.const_map.get(&bytes) {
            return idx;
        }
        let idx = self.constants.len() as u32;
        self.const_map.insert(bytes.clone(), idx);
        self.constants.push(bytes);
        idx
    }

    pub(super) fn intern_error(&mut self, msg: String) -> u32 {
        if let Some(pos) = self.error_messages.iter().position(|m| *m == msg) {
            return pos as u32;
        }
        let idx = self.error_messages.len() as u32;
        self.error_messages.push(msg);
        idx
    }

    pub(super) fn is_buf_expr(&self, expr: &LuaAstExpr) -> bool {
        matches!(expr, LuaAstExpr::Ident(name) if self.buf_aliases.contains(name))
    }

    pub(super) fn is_max_size_name(&self, name: &str) -> bool {
        !self.scope.contains_key(name)
            && !self.buf_aliases.contains(name)
            && (self.max_size_ident.as_deref() == Some(name) || name == "max_size")
    }

    fn lower_body_stmts(
        &mut self,
        ast_stmts: &[LuaAstStmt],
    ) -> Result<Vec<MutatorStmt>, JitMutatorError> {
        self.has_str_find = super::lua_builtins::stmts_contain_str_find(ast_stmts);
        self.mutated_int_table_names.clear();
        collect_mutated_table_names(ast_stmts, &mut self.mutated_int_table_names);
        let mut stmts = Vec::new();
        for s in ast_stmts {
            self.lower_stmt(s, &mut stmts)?;
        }
        if self.next_dyn_bytes > super::MAX_DYN_BYTES_SLOTS {
            return Err(JitMutatorError::UnsupportedConstruct(format!(
                "Tier-A dynamic byte slots ({}) exceeded max ({})",
                self.next_dyn_bytes,
                super::MAX_DYN_BYTES_SLOTS
            )));
        }
        if stmts.is_empty() {
            return Err(JitMutatorError::UnsupportedConstruct(String::from(
                "empty Lua mutator body",
            )));
        }
        Ok(stmts)
    }

    fn finish_ir(self, stmts: Vec<MutatorStmt>) -> MutatorIrProgram {
        let may_resize = self.may_resize
            || super::range_analysis::has_unproven_packed_int_writes(&stmts, self.next_var);
        MutatorIrProgram {
            num_vars: self.next_var,
            num_dyn_bytes: self.next_dyn_bytes,
            num_int_lists: self.next_int_list,
            stmts,
            constants: self.constants,
            snippet_pools: self.snippet_pools,
            error_messages: self.error_messages,
            may_resize,
        }
    }

    pub(crate) fn lower_body(
        mut self,
        ast_stmts: &[LuaAstStmt],
    ) -> Result<MutatorIrProgram, JitMutatorError> {
        let stmts = self.lower_body_stmts(ast_stmts)?;
        Ok(self.finish_ir(stmts))
    }

    pub(super) fn lower_stmt(
        &mut self,
        stmt: &LuaAstStmt,
        out: &mut Vec<MutatorStmt>,
    ) -> Result<(), JitMutatorError> {
        let mut stmt_out = Vec::new();
        self.lower_stmt_inner(stmt, &mut stmt_out)?;
        if !self.pending_cond_stmts.is_empty() {
            out.append(&mut self.pending_cond_stmts);
        }
        out.append(&mut stmt_out);
        Ok(())
    }

    fn lower_stmt_inner(
        &mut self,
        stmt: &LuaAstStmt,
        out: &mut Vec<MutatorStmt>,
    ) -> Result<(), JitMutatorError> {
        match stmt {
            LuaAstStmt::FuncDecl { name, params, body } => {
                if params.last().map(String::as_str) == Some("...") {
                    return Err(JitMutatorError::UnsupportedConstruct(String::from(
                        "vararg function requires general tier",
                    )));
                }
                let decl_scope = self.snapshot_scope();
                let fid = LocalFuncId(self.local_func_defs.len());
                self.local_func_defs.push(LocalFuncDef {
                    params: params.clone(),
                    body: body.clone(),
                    decl_scope,
                });
                self.local_funcs.insert(name.clone(), fid);
                Ok(())
            }
            LuaAstStmt::DoBlock(body) => {
                let snap = self.snapshot_scope();
                for s in body {
                    self.lower_stmt(s, out)?;
                }
                self.restore_scope(snap);
                Ok(())
            }
            LuaAstStmt::Break => {
                out.push(MutatorStmt::Break);
                Ok(())
            }
            LuaAstStmt::Local { names, inits } => self.lower_local(names, inits, out),
            LuaAstStmt::Assign { targets, values } => self.lower_assign(targets, values, out),
            LuaAstStmt::If { cond, then_body, else_body } => {
                self.lower_if(cond, then_body, else_body, out)
            }
            LuaAstStmt::While { cond, body } => {
                self.lazy_expr_depth += 1;
                let c_res = self.lower_cond_expr(cond);
                self.lazy_expr_depth -= 1;
                let c = c_res?;
                if !self.pending_cond_stmts.is_empty() {
                    return Err(JitMutatorError::UnsupportedConstruct(String::from(
                        "dynamic string.sub haystack in while condition requires general tier",
                    )));
                }
                let snap = self.snapshot_scope();
                let b = self.lower_loop_body(body)?;
                self.restore_scope(snap);
                out.push(MutatorStmt::While { cond: c, body: b });
                Ok(())
            }
            LuaAstStmt::RepeatUntil { body, cond } => self.lower_repeat_until(body, cond, out),
            LuaAstStmt::ForRange { var, start, end, step, body } => {
                self.lower_for_range(var, start, end, step.as_ref(), body, out)
            }
            LuaAstStmt::ForIn { vars, iter, body } => self.lower_for_in(vars, iter, body, out),
            LuaAstStmt::Return(ret_opt) => self.lower_return(ret_opt.as_ref(), out),
            LuaAstStmt::ReturnMulti(_) => Err(JitMutatorError::UnsupportedConstruct(String::from(
                "multiple return values in top-level mutator",
            ))),
            LuaAstStmt::CallStmt(call_expr) => self.lower_call_stmt(call_expr, out),
            LuaAstStmt::Goto(lbl) => {
                if self.continue_label.as_deref() == Some(lbl.as_str()) {
                    out.push(MutatorStmt::Continue);
                    Ok(())
                } else {
                    Err(JitMutatorError::UnsupportedConstruct(String::from(
                        "goto/label statements use general tier",
                    )))
                }
            }
            LuaAstStmt::Label(_) => Err(JitMutatorError::UnsupportedConstruct(String::from(
                "goto/label statements use general tier",
            ))),
            LuaAstStmt::Line(_) => Ok(()),
        }
    }
}

/// Parse an on-the-fly Lua 5.4 mutator script (`return function(buf, max_size) ... end`),
/// lower its AST to [`MutatorIrProgram`], and compile it to native x86-64 machine code via
/// Cranelift (using the sharded singleflight compile cache). Fails closed on any unsupported Lua construct.
#[inline]
pub fn compile_lua_mutator(src: &str) -> Result<CompiledJitMutator, JitMutatorError> {
    if let Some((hit, _)) =
        super::cache::try_get_l1_cached(super::cache::MutatorCompileKind::LuaAuto, src, true)
    {
        return Ok(hit);
    }
    compile_lua_mutator_with_libs(src, None, &std::collections::BTreeMap::new())
}

/// Parse an on-the-fly Lua 5.4 mutator script after expanding any `local <alias> = require("<lib>")`
/// statements from `in_memory_libs` or `lib_dir`, lower its AST to [`MutatorIrProgram`], and compile
/// it to native x86-64 machine code via Cranelift (using the sharded singleflight compile cache).
pub fn compile_lua_mutator_with_libs(
    src: &str,
    lib_dir: Option<&std::path::Path>,
    in_memory_libs: &std::collections::BTreeMap<String, String>,
) -> Result<CompiledJitMutator, JitMutatorError> {
    if lib_dir.is_none() && in_memory_libs.is_empty() {
        if let Some((hit, _)) =
            super::cache::try_get_l1_cached(super::cache::MutatorCompileKind::LuaAuto, src, true)
        {
            return Ok(hit);
        }
    }
    let expanded_cow = if src.contains("require") {
        std::borrow::Cow::Owned(super::lua_intrinsics::expand_lua_requires(
            src,
            lib_dir,
            in_memory_libs,
        )?)
    } else {
        std::borrow::Cow::Borrowed(src)
    };
    super::cache::get_or_compile_simple(
        super::cache::MutatorCompileKind::LuaAuto,
        &expanded_cow,
        || compile_expanded_lua_mutator_uncached(&expanded_cow),
    )
}

fn expr_requires_tier_b(expr: &LuaAstExpr) -> Option<&'static str> {
    match expr {
        LuaAstExpr::FuncLit { .. } => Some("anonymous closures require general tier"),
        LuaAstExpr::Vararg => Some("varargs require general tier"),
        LuaAstExpr::Call { callee, method: None, args } => {
            match &**callee {
                LuaAstExpr::Ident(id)
                    if matches!(
                        id.as_str(),
                        "pcall" | "xpcall" | "setmetatable" | "getmetatable" | "rawget" | "rawset"
                    ) =>
                {
                    return Some("stdlib metatable/pcall requires general tier");
                }
                LuaAstExpr::Field(obj, field) => {
                    if let LuaAstExpr::Ident(ns) = &**obj {
                        if ns == "coroutine" || ns == "utf8" {
                            return Some("coroutine/utf8 library requires general tier");
                        }
                        if matches!(ns.as_str(), "cit" | "luafl" | "boajit")
                            && matches!(
                                field.as_str(),
                                "lex"
                                    | "extract_idents"
                                    | "grammar_expand"
                                    | "remap_idents"
                                    | "pick"
                                    | "bw_new"
                                    | "bit_writer"
                                    | "br_new"
                                    | "bit_reader"
                                    | "w_new"
                                    | "byte_writer"
                                    | "deflate_raw"
                                    | "inflate_raw"
                                    | "zlib_compress"
                                    | "zlib_decompress"
                                    | "ir_get"
                                    | "ir_set"
                                    | "donor_ir"
                            )
                        {
                            return Some("compositional/stream intrinsic requires general tier");
                        }
                    }
                }
                _ => {}
            }
            expr_requires_tier_b(callee).or_else(|| args.iter().find_map(expr_requires_tier_b))
        }
        LuaAstExpr::Call { callee, args, .. } => {
            expr_requires_tier_b(callee).or_else(|| args.iter().find_map(expr_requires_tier_b))
        }
        LuaAstExpr::Unary { expr: e, .. } | LuaAstExpr::Field(e, _) => expr_requires_tier_b(e),
        LuaAstExpr::Binary { lhs, rhs, .. } | LuaAstExpr::Index(lhs, rhs) => {
            expr_requires_tier_b(lhs).or_else(|| expr_requires_tier_b(rhs))
        }
        LuaAstExpr::TableLit(items) => items.iter().find_map(expr_requires_tier_b),
        LuaAstExpr::TableMap(pairs) => pairs.iter().find_map(|(k_opt, v)| {
            if matches!(v, LuaAstExpr::TableLit(_) | LuaAstExpr::TableMap(_)) {
                return Some("nested map-of-tables requires general tier");
            }
            k_opt.as_ref().and_then(expr_requires_tier_b).or_else(|| expr_requires_tier_b(v))
        }),
        _ => None,
    }
}

pub(super) fn extract_loop_continue_label(body: &[LuaAstStmt]) -> (&[LuaAstStmt], Option<&str>) {
    if let Some((LuaAstStmt::Label(lbl), rest)) = body.split_last() {
        (rest, Some(lbl.as_str()))
    } else {
        (body, None)
    }
}

fn collect_mutated_table_names(stmts: &[LuaAstStmt], out: &mut HashSet<String>) {
    for stmt in stmts {
        match stmt {
            LuaAstStmt::Assign { targets, .. } => {
                for tgt in targets {
                    if let LuaAstExpr::Index(base, _) = tgt {
                        if let LuaAstExpr::Ident(name) = &**base {
                            out.insert(name.clone());
                        }
                    }
                }
            }
            LuaAstStmt::CallStmt(LuaAstExpr::Call { callee, method: None, args }) => {
                if let LuaAstExpr::Field(obj, field) = &**callee {
                    if matches!(&**obj, LuaAstExpr::Ident(o) if o == "table") && field == "insert" {
                        if let Some(LuaAstExpr::Ident(name)) = args.first() {
                            out.insert(name.clone());
                        }
                    }
                }
            }
            LuaAstStmt::If { then_body, else_body, .. } => {
                collect_mutated_table_names(then_body, out);
                collect_mutated_table_names(else_body, out);
            }
            LuaAstStmt::While { body, .. }
            | LuaAstStmt::RepeatUntil { body, .. }
            | LuaAstStmt::ForRange { body, .. }
            | LuaAstStmt::ForIn { body, .. }
            | LuaAstStmt::DoBlock(body)
            | LuaAstStmt::FuncDecl { body, .. } => collect_mutated_table_names(body, out),
            _ => {}
        }
    }
}

fn stmts_requires_tier_b(
    stmts: &[LuaAstStmt],
    is_top: bool,
    active_continue: Option<&str>,
) -> Option<&'static str> {
    stmts.iter().find_map(|s| match s {
        LuaAstStmt::Goto(lbl) if active_continue == Some(lbl.as_str()) => None,
        LuaAstStmt::Goto(_) | LuaAstStmt::Label(_) => Some("goto/label uses general tier"),
        LuaAstStmt::ReturnMulti(_) if is_top => Some("multiple return values in top-level mutator"),
        LuaAstStmt::FuncDecl { body, .. } => stmts_requires_tier_b(body, false, None),
        LuaAstStmt::DoBlock(body) => stmts_requires_tier_b(body, false, active_continue),
        LuaAstStmt::Local { inits, .. } => inits.iter().find_map(expr_requires_tier_b),
        LuaAstStmt::Assign { targets, values } => {
            targets.iter().chain(values.iter()).find_map(expr_requires_tier_b)
        }
        LuaAstStmt::If { cond, then_body, else_body } => expr_requires_tier_b(cond)
            .or_else(|| stmts_requires_tier_b(then_body, is_top, active_continue))
            .or_else(|| stmts_requires_tier_b(else_body, is_top, active_continue)),
        LuaAstStmt::While { cond, body } | LuaAstStmt::RepeatUntil { body, cond } => {
            let (inner, cont) = extract_loop_continue_label(body);
            expr_requires_tier_b(cond).or_else(|| stmts_requires_tier_b(inner, is_top, cont))
        }
        LuaAstStmt::ForRange { start, end, step, body, .. } => {
            let (inner, cont) = extract_loop_continue_label(body);
            expr_requires_tier_b(start)
                .or_else(|| expr_requires_tier_b(end))
                .or_else(|| step.as_ref().and_then(expr_requires_tier_b))
                .or_else(|| stmts_requires_tier_b(inner, is_top, cont))
        }
        LuaAstStmt::ForIn { iter, body, .. } => {
            let (inner, cont) = extract_loop_continue_label(body);
            expr_requires_tier_b(iter).or_else(|| stmts_requires_tier_b(inner, is_top, cont))
        }
        LuaAstStmt::Return(Some(e)) | LuaAstStmt::CallStmt(e) => expr_requires_tier_b(e),
        LuaAstStmt::ReturnMulti(es) => es.iter().find_map(expr_requires_tier_b),
        LuaAstStmt::Break | LuaAstStmt::Return(None) | LuaAstStmt::Line(_) => None,
    })
}

/// Zero-allocation AST pre-screen identifying constructs that unconditionally require Tier-B.
pub(crate) fn ast_requires_tier_b(
    pre_stmts: &[LuaAstStmt],
    body: &[LuaAstStmt],
) -> Option<&'static str> {
    stmts_requires_tier_b(pre_stmts, false, None)
        .or_else(|| stmts_requires_tier_b(body, true, None))
}

pub(crate) fn compile_expanded_lua_mutator_uncached(
    expanded: &str,
) -> Result<CompiledJitMutator, JitMutatorError> {
    crate::jit::with_compile_stack(|| {
        let (params, mut pre_stmts, mut body) = parse_lua_mutator_chunk_parts(expanded)?;
        super::general::opt::prune_unreachable_ast_funcs(&mut pre_stmts, &mut body);
        if let Some(reason) = ast_requires_tier_b(&pre_stmts, &body) {
            super::jit_profile::record_tier_a_fallback_reason(reason);
        } else if super::state_store::preamble_has_mutable_state(&pre_stmts, &body) {
            super::jit_profile::record_tier_a_fallback_reason(
                "script has mutable module-level preamble state",
            );
        } else {
            let mut combined_storage = Vec::new();
            let full_body: &[LuaAstStmt] = if pre_stmts.is_empty() {
                &body
            } else {
                combined_storage.reserve(pre_stmts.len() + body.len());
                combined_storage.extend(pre_stmts.iter().cloned());
                combined_storage.extend(body.iter().cloned());
                &combined_storage
            };
            match LuaMutatorLowerer::lower_program(&params, full_body) {
                Ok(ir) => match compile_ir_for_target(ir) {
                    Ok(compiled) => return Ok(compiled),
                    Err(tier_a_err) => {
                        super::jit_profile::record_tier_a_fallback_reason(tier_a_err.to_string());
                    }
                },
                Err(err @ JitMutatorError::SyntaxError(_)) => return Err(err),
                Err(tier_a_err) => {
                    super::jit_profile::record_tier_a_fallback_reason(tier_a_err.to_string());
                }
            }
        }
        let mut gen_ir = super::general::lower::lower_general_lua_program_with_preamble(
            &params, &pre_stmts, &body,
        )?;
        super::general::opt::optimize_general_program(&mut gen_ir);
        compile_general_for_target(gen_ir)
    })
}
