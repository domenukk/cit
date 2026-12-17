//! Block-scoped Lua 5.4 `::label::` and `goto` resolution for [`super::FuncLowerer`].
//!
//! Enforces Lua 5.4 §3.3.4 lexical label visibility:
//! - Labels are scoped to the enclosing lexical block (so sibling blocks may reuse label names
//!   with distinct `label_id`s without colliding in Cranelift).
//! - Duplicate labels in the same block or shadowing a visible outer label return a clean
//!   [`JitMutatorError::SyntaxError`].
//! - `goto` targeting an undefined or out-of-scope label returns a clean
//!   [`JitMutatorError::SyntaxError`].
//! - `goto` exiting inner blocks or jumping backward past `<close>` variables emits
//!   [`GeneralStmt::CloseVar`] in strict LIFO order before transferring control.

use super::{split_local_attr, FuncLowerer};
use crate::jit::mutator_jit::general::GeneralStmt;
use crate::jit::mutator_jit::lua_parser::LuaAstStmt;
use crate::jit::mutator_jit::JitMutatorError;

/// Metadata for a single lexically-scoped `::label::` declaration.
#[derive(Debug, Clone)]
pub(super) struct LabelInfo {
    /// Function-local unique numeric label ID consumed by Cranelift codegen.
    pub(super) id: u32,
    /// Depth of `FuncLowerer::close_scopes` (`>= 1`) for the block declaring this label.
    pub(super) close_scope_depth: usize,
    /// Number of `<close>` variables already declared in that block before this label.
    pub(super) close_var_count_at_label: usize,
    /// Number of local bindings declared in that block before this label.
    pub(super) local_count_at_label: usize,
    /// Ordered base names of locals declared in this block before this label (for diagnostics).
    pub(super) local_names_at_label: Vec<String>,
    /// True when only labels follow this label at the end of its block (Lua 5.4 §3.3.4).
    pub(super) is_terminal: bool,
    /// True once lowering has reached this label's textual declaration point in its block.
    pub(super) declared: bool,
    /// 1-based source line where this label was defined (`0` when untracked).
    pub(super) def_line: u32,
}

impl FuncLowerer<'_, '_> {
    /// Look up the innermost visible `::label::` named `name` across active lexical blocks.
    #[inline]
    pub(super) fn lookup_label(&self, name: &str) -> Option<&LabelInfo> {
        self.label_scopes.iter().rev().find_map(|scope| scope.get(name))
    }

    /// Predeclare all direct `::label::` statements in `stmts` inside the current lexical block.
    ///
    /// Does not recurse into child blocks (`do`, `if`, `while`, `repeat`, `for`, functions) so
    /// sibling blocks receive distinct `label_id`s and outer `goto`s cannot see inner labels.
    pub(super) fn predeclare_block_labels(
        &mut self,
        stmts: &[LuaAstStmt],
    ) -> Result<(), JitMutatorError> {
        let base_close_count = self.close_scopes.last().map_or(0, Vec::len);
        let base_local_count = self.local_counts.last().copied().unwrap_or(0);
        let _ = self.predeclare_block_labels_with_offset(
            stmts,
            base_close_count,
            base_local_count,
            Vec::new(),
        )?;
        Ok(())
    }

    /// Predeclare direct `::label::` statements in `stmts`, tracking cumulative `<close>` and local
    /// counts starting at `(seen_close_vars, seen_locals)`, and returning the updated counts.
    pub(super) fn predeclare_block_labels_with_offset(
        &mut self,
        stmts: &[LuaAstStmt],
        mut seen_close_vars: usize,
        mut seen_locals: usize,
        mut seen_local_names: Vec<String>,
    ) -> Result<(usize, usize, Vec<String>), JitMutatorError> {
        let scope_depth = self.close_scopes.len();
        let mut scan_line = self.current_line;
        for (idx, stmt) in stmts.iter().enumerate() {
            match stmt {
                LuaAstStmt::Line(ln) => {
                    scan_line = *ln;
                }
                LuaAstStmt::Local { names, .. } => {
                    seen_locals = seen_locals.saturating_add(names.len());
                    for raw_name in names {
                        let (base, attr) = split_local_attr(raw_name);
                        seen_local_names.push(base.to_string());
                        if attr == Some("close") {
                            seen_close_vars = seen_close_vars.saturating_add(1);
                        }
                    }
                }
                LuaAstStmt::FuncDecl { name, .. } => {
                    seen_locals = seen_locals.saturating_add(1);
                    seen_local_names.push(name.clone());
                }
                LuaAstStmt::Label(name) => {
                    let existing_line = self
                        .label_scopes
                        .last()
                        .and_then(|s| s.get(name))
                        .map(|info| info.def_line)
                        .or_else(|| {
                            if self.label_scopes.len() <= 1 {
                                return None;
                            }
                            self.label_scopes[..self.label_scopes.len() - 1]
                                .iter()
                                .rev()
                                .find_map(|s| s.get(name).filter(|info| info.declared))
                                .map(|info| info.def_line)
                        });
                    if let Some(prev_line) = existing_line {
                        let line_sfx = if prev_line > 0 {
                            format!(" on line {prev_line}")
                        } else {
                            String::new()
                        };
                        let err_msg = if scan_line > 0 {
                            format!(":{scan_line}: label '{name}' already defined{line_sfx}")
                        } else {
                            format!("label '{name}' already defined{line_sfx}")
                        };
                        return Err(JitMutatorError::SyntaxError(err_msg));
                    }
                    let id = self.next_label;
                    self.next_label = self.next_label.saturating_add(1);
                    let is_terminal = stmts[idx + 1..]
                        .iter()
                        .all(|s| matches!(s, LuaAstStmt::Label(_) | LuaAstStmt::Line(_)));
                    if let Some(top) = self.label_scopes.last_mut() {
                        top.insert(
                            name.clone(),
                            LabelInfo {
                                id,
                                close_scope_depth: scope_depth,
                                close_var_count_at_label: seen_close_vars,
                                local_count_at_label: seen_locals,
                                local_names_at_label: seen_local_names.clone(),
                                is_terminal,
                                declared: false,
                                def_line: scan_line,
                            },
                        );
                    }
                }
                _ => {}
            }
        }
        Ok((seen_close_vars, seen_locals, seen_local_names))
    }

    /// Emit [`GeneralStmt::Label`] for a predeclared `::name::` in the current block.
    pub(super) fn lower_label_stmt(
        &mut self,
        name: &str,
        out: &mut Vec<GeneralStmt>,
    ) -> Result<(), JitMutatorError> {
        let info = self.label_scopes.last_mut().and_then(|s| s.get_mut(name)).ok_or_else(|| {
            JitMutatorError::SyntaxError(format!("label '{name}' not declared in current block"))
        })?;
        info.declared = true;
        out.push(GeneralStmt::Label(info.id));
        Ok(())
    }

    /// Resolve `goto name` against visible lexical label scopes, enforcing Lua 5.4 §3.3.4 local
    /// scope entry rules and emitting LIFO `CloseVar` statements before [`GeneralStmt::Goto`].
    pub(super) fn lower_goto_stmt(
        &self,
        name: &str,
        out: &mut Vec<GeneralStmt>,
    ) -> Result<(), JitMutatorError> {
        let cur_line = self.current_line;
        let info = self.lookup_label(name).ok_or_else(|| {
            let msg = if cur_line > 0 {
                format!(":{cur_line}: no visible label '{name}' for <goto> at line {cur_line}")
            } else {
                format!("no visible label '{name}' for <goto>")
            };
            JitMutatorError::SyntaxError(msg)
        })?;
        if let Some(target_idx) = info.close_scope_depth.checked_sub(1) {
            let cur_locals = self.local_counts.get(target_idx).copied().unwrap_or(0);
            if info.local_count_at_label > cur_locals && !info.is_terminal {
                let first_local =
                    info.local_names_at_label.get(cur_locals).map_or("?", String::as_str);
                let msg = if cur_line > 0 {
                    format!(
                        ":{cur_line}: <goto {name}> at line {cur_line} jumps into the scope of local '{first_local}'"
                    )
                } else {
                    format!("<goto {name}> jumps into the scope of local '{first_local}'")
                };
                return Err(JitMutatorError::SyntaxError(msg));
            }
        }
        // 1. Close all `<close>` variables in nested scopes strictly deeper than the label's block.
        if info.close_scope_depth < self.close_scopes.len() {
            for &cv in self.close_scopes[info.close_scope_depth..]
                .iter()
                .rev()
                .flat_map(|scope| scope.iter().rev())
            {
                out.push(GeneralStmt::CloseVar(cv));
            }
        }
        // 2. For backward jumps within the target block, close any `<close>` variables declared
        //    after the label in that same block (reverse LIFO order).
        if let Some(target_idx) = info.close_scope_depth.checked_sub(1) {
            if let Some(target_closes) = self.close_scopes.get(target_idx) {
                if target_closes.len() > info.close_var_count_at_label {
                    for &cv in target_closes[info.close_var_count_at_label..].iter().rev() {
                        out.push(GeneralStmt::CloseVar(cv));
                    }
                }
            }
        }
        out.push(GeneralStmt::Goto(info.id));
        Ok(())
    }
}
