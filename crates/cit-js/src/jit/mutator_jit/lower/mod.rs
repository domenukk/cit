//! Genuine `boa_ast` JavaScript Mutator AST Lowering (`boajit::jit::mutator_jit::lower`).
//!
//! Walks `boa_ast::Script` AST nodes (`FunctionDeclaration`, `LexicalDeclaration`, `VarDeclaration`,
//! `Statement::Block`, `Statement::If`, `Statement::WhileLoop`, `Statement::ForLoop`,
//! `Statement::Break`, `Statement::Expression`, `Statement::Return`, `Expression::Assign`,
//! `Expression::Update`, `Expression::Binary`, `Expression::Unary`, `Expression::Conditional`,
//! `Expression::PropertyAccess`, `Expression::Call`, `Expression::Identifier`, `Expression::Literal`)
//! to construct a [`MutatorIrProgram`] for Cranelift x86-64 compilation. Fails closed with
//! [`JitMutatorError::UnsupportedConstruct`] on any AST node outside the supported mutator grammar.

use std::collections::HashMap;

use boa_ast::declaration::{Binding, Declaration, LexicalDeclaration, VarDeclaration};
use boa_ast::expression::access::{PropertyAccess, PropertyAccessField};
use boa_ast::expression::literal::LiteralKind;
use boa_ast::expression::operator::assign::{Assign, AssignOp, AssignTarget};
use boa_ast::expression::operator::binary::{
    ArithmeticOp, Binary, BinaryOp, BitwiseOp, LogicalOp, RelationalOp,
};
use boa_ast::expression::operator::unary::UnaryOp;
use boa_ast::expression::operator::update::{Update, UpdateOp, UpdateTarget};
use boa_ast::function::FunctionDeclaration;
use boa_ast::statement::iteration::{DoWhileLoop, ForLoop, ForLoopInitializer, WhileLoop};
use boa_ast::statement::Switch;
use boa_ast::{Expression, Statement, StatementListItem};
use boa_interner::{Interner, Sym};
use boa_parser::Parser;

use super::{
    compile_ir_for_target, CompiledJitMutator, JitMutatorError, MutatorExpr, MutatorIrProgram,
    MutatorStmt,
};

/// Maximum expression tree nodes permitted during Tier-A JS mutator lowering.
/// Prevents exponential AST expansion across nested helper calls or conditionals.
pub(super) const MAX_TIER_A_EXPR_NODES: usize = 4096;

#[derive(Clone)]
pub(super) struct JsHelperFunc {
    pub(super) params: Vec<Sym>,
    pub(super) items: Vec<StatementListItem>,
}

/// AST-to-MutatorIr lowerer walking a parsed `boa_ast::Script`.
pub(super) struct JsMutatorLowerer<'a> {
    interner: &'a Interner,
    buf_sym: Option<Sym>,
    pub(super) buf_aliases: std::collections::HashSet<Sym>,
    max_size_sym: Option<Sym>,
    vars: HashMap<Sym, u32>,
    pub(super) param_subst: HashMap<Sym, (MutatorExpr, usize)>,
    pub(super) pending_helper_stmts: Vec<MutatorStmt>,
    const_arrays: HashMap<Sym, Vec<i64>>,
    pub(super) helpers: HashMap<String, JsHelperFunc>,
    pub(super) helper_call_depth: u32,
    pub(super) helper_cond_depth: u32,
    pub(super) expr_nodes: usize,
    next_var: u32,
    constants: Vec<Vec<u8>>,
    error_messages: Vec<String>,
    pub(super) may_resize: bool,
}

impl<'a> JsMutatorLowerer<'a> {
    fn new(interner: &'a Interner) -> Self {
        Self {
            interner,
            buf_sym: None,
            buf_aliases: std::collections::HashSet::new(),
            max_size_sym: None,
            vars: HashMap::new(),
            param_subst: HashMap::new(),
            pending_helper_stmts: Vec::new(),
            const_arrays: HashMap::new(),
            helpers: HashMap::new(),
            helper_call_depth: 0,
            helper_cond_depth: 0,
            expr_nodes: 0,
            next_var: 0,
            constants: Vec::new(),
            error_messages: Vec::new(),
            may_resize: false,
        }
    }

    pub(super) fn bump_expr_nodes(&mut self, count: usize) -> Result<(), JitMutatorError> {
        self.expr_nodes = self.expr_nodes.saturating_add(count.max(1));
        if self.expr_nodes > MAX_TIER_A_EXPR_NODES {
            return Err(JitMutatorError::UnsupportedConstruct(String::from(
                "JS mutator expression complexity exceeds MAX_TIER_A_EXPR_NODES",
            )));
        }
        Ok(())
    }

    pub(super) fn sym_str(&self, sym: Sym) -> Option<&str> {
        self.interner.resolve(sym)?.utf8()
    }

    fn alloc_var(&mut self, sym: Sym) -> u32 {
        if let Some(&existing) = self.vars.get(&sym) {
            return existing;
        }
        let id = self.next_var;
        self.next_var = self.next_var.saturating_add(1);
        self.vars.insert(sym, id);
        id
    }

    pub(super) fn alloc_fresh_var(&mut self) -> u32 {
        let id = self.next_var;
        self.next_var = self.next_var.saturating_add(1);
        id
    }

    pub(super) fn materialize_single_eval(&mut self, expr: MutatorExpr) -> MutatorExpr {
        if matches!(
            expr,
            MutatorExpr::Const(_)
                | MutatorExpr::Var(_)
                | MutatorExpr::BufLen
                | MutatorExpr::MaxSize
        ) {
            return expr;
        }
        let tmp = self.alloc_fresh_var();
        self.pending_helper_stmts.push(MutatorStmt::AssignVar { var: tmp, expr });
        MutatorExpr::Var(tmp)
    }

    pub(super) fn intern_const(&mut self, bytes: Vec<u8>) -> u32 {
        if let Some(pos) = self.constants.iter().position(|c| *c == bytes) {
            return pos as u32;
        }
        let idx = self.constants.len() as u32;
        self.constants.push(bytes);
        idx
    }

    fn register_helper_fn(
        &mut self,
        fn_decl: &FunctionDeclaration,
    ) -> Result<bool, JitMutatorError> {
        let name = self
            .sym_str(fn_decl.name().sym())
            .ok_or_else(|| {
                JitMutatorError::UnsupportedConstruct(String::from("non-UTF8 helper function name"))
            })?
            .to_string();
        if name == "mutate" {
            return Ok(false);
        }
        let stmts = fn_decl.body().statement_list().statements();
        if stmts.is_empty() {
            return Ok(false);
        }
        if let Some(StatementListItem::Statement(stmt_box)) = stmts.last() {
            if let Statement::Return(ret) = &**stmt_box {
                if let Some(ret_expr) = ret.target() {
                    if self.is_buf_ident(ret_expr) {
                        return Ok(false);
                    }
                }
            } else {
                return Ok(false);
            }
        } else {
            return Ok(false);
        }
        let mut params = Vec::new();
        for p in fn_decl.parameters().as_ref() {
            let Binding::Identifier(id) = p.variable().binding() else {
                return Err(JitMutatorError::UnsupportedConstruct(String::from(
                    "destructured helper parameter not supported",
                )));
            };
            params.push(id.sym());
        }
        self.helpers.insert(name, JsHelperFunc { params, items: stmts.to_vec() });
        Ok(true)
    }

    fn lower_script(
        mut self,
        script: &boa_ast::Script,
    ) -> Result<MutatorIrProgram, JitMutatorError> {
        let items = script.statements().statements();
        let mut stmts = Vec::new();

        let mut found_fn = false;
        for item in items {
            if let StatementListItem::Declaration(decl) = item {
                if let Declaration::FunctionDeclaration(fn_decl) = &**decl {
                    if self.register_helper_fn(fn_decl)? {
                        continue;
                    }
                    if found_fn {
                        return Err(JitMutatorError::UnsupportedConstruct(String::from(
                            "multiple entry function declarations in mutator script",
                        )));
                    }
                    found_fn = true;
                    self.bind_entry_fn_params(fn_decl)?;
                    for body_item in fn_decl.body().statement_list().statements() {
                        self.lower_item(body_item, &mut stmts)?;
                    }
                } else if let Declaration::Lexical(lex) = &**decl {
                    self.lower_lexical(lex, &mut stmts)?;
                }
            }
        }

        if !found_fn {
            for item in items {
                self.lower_item(item, &mut stmts)?;
            }
        }

        if stmts.is_empty() {
            return Err(JitMutatorError::UnsupportedConstruct(String::from("empty mutator body")));
        }

        Ok(MutatorIrProgram {
            num_vars: self.next_var,
            num_dyn_bytes: 0,
            num_int_lists: 0,
            stmts,
            constants: self.constants,
            snippet_pools: Vec::new(),
            error_messages: self.error_messages,
            may_resize: self.may_resize,
        })
    }

    fn bind_entry_fn_params(
        &mut self,
        fn_decl: &FunctionDeclaration,
    ) -> Result<(), JitMutatorError> {
        let params = fn_decl.parameters().as_ref();
        if let Some(p0) = params.first() {
            let Binding::Identifier(id0) = p0.variable().binding() else {
                return Err(JitMutatorError::UnsupportedConstruct(String::from(
                    "destructured parameter 0 not supported",
                )));
            };
            self.buf_sym = Some(id0.sym());
        }
        if let Some(p1) = params.get(1) {
            let Binding::Identifier(id1) = p1.variable().binding() else {
                return Err(JitMutatorError::UnsupportedConstruct(String::from(
                    "destructured parameter 1 not supported",
                )));
            };
            self.max_size_sym = Some(id1.sym());
        }
        Ok(())
    }

    pub(super) fn is_buf_ident(&self, expr: &Expression) -> bool {
        let Expression::Identifier(id) = expr else {
            return false;
        };
        if self.buf_aliases.contains(&id.sym()) {
            return true;
        }
        if let Some(bs) = self.buf_sym {
            id.sym() == bs
        } else {
            self.sym_str(id.sym()) == Some("buf") || self.sym_str(id.sym()) == Some("input")
        }
    }

    fn is_max_size_ident(&self, sym: Sym) -> bool {
        if let Some(ms) = self.max_size_sym {
            sym == ms
        } else {
            self.sym_str(sym) == Some("max_size")
        }
    }

    fn lower_item(
        &mut self,
        item: &StatementListItem,
        out: &mut Vec<MutatorStmt>,
    ) -> Result<(), JitMutatorError> {
        match item {
            StatementListItem::Statement(stmt) => self.lower_stmt(stmt, out),
            StatementListItem::Declaration(decl) => match &**decl {
                Declaration::Lexical(lex) => self.lower_lexical(lex, out),
                Declaration::FunctionDeclaration(_) => Ok(()),
                other => Err(JitMutatorError::UnsupportedConstruct(format!(
                    "unsupported declaration: {other:?}"
                ))),
            },
        }
    }

    fn try_extract_const_int_array(&self, expr: &Expression) -> Option<Vec<i64>> {
        let Expression::ArrayLiteral(arr) = expr else {
            return None;
        };
        let mut out = Vec::with_capacity(arr.as_ref().len());
        for elem_opt in arr.as_ref() {
            let elem = elem_opt.as_ref()?;
            let val = match elem {
                Expression::Literal(lit) => match lit.kind() {
                    LiteralKind::Int(i) => i64::from(*i),
                    LiteralKind::Num(n) if n.fract() == 0.0 => *n as i64,
                    _ => return None,
                },
                Expression::Unary(u) if u.op() == UnaryOp::Minus => {
                    let Expression::Literal(lit) = u.target() else {
                        return None;
                    };
                    match lit.kind() {
                        LiteralKind::Int(i) => -i64::from(*i),
                        LiteralKind::Num(n) if n.fract() == 0.0 => -(*n as i64),
                        _ => return None,
                    }
                }
                _ => return None,
            };
            out.push(val);
        }
        Some(out)
    }

    fn lower_lexical(
        &mut self,
        lex: &LexicalDeclaration,
        out: &mut Vec<MutatorStmt>,
    ) -> Result<(), JitMutatorError> {
        for var in lex.variable_list().as_ref() {
            let Binding::Identifier(ident) = var.binding() else {
                return Err(JitMutatorError::UnsupportedConstruct(String::from(
                    "pattern binding in lexical declaration not supported",
                )));
            };
            if let Some(init_expr) = var.init() {
                if let Some(vals) = self.try_extract_const_int_array(init_expr) {
                    self.const_arrays.insert(ident.sym(), vals);
                    continue;
                }
            }
            let var_id = self.alloc_var(ident.sym());
            let expr = match var.init() {
                Some(init_expr) => self.lower_expr(init_expr)?,
                None => MutatorExpr::Const(0),
            };
            if !self.pending_helper_stmts.is_empty() {
                out.append(&mut self.pending_helper_stmts);
            }
            out.push(MutatorStmt::AssignVar { var: var_id, expr });
        }
        Ok(())
    }

    fn lower_var_decl(
        &mut self,
        var_decl: &VarDeclaration,
        out: &mut Vec<MutatorStmt>,
    ) -> Result<(), JitMutatorError> {
        for var in var_decl.0.as_ref() {
            let Binding::Identifier(ident) = var.binding() else {
                return Err(JitMutatorError::UnsupportedConstruct(String::from(
                    "pattern binding in var declaration not supported",
                )));
            };
            if let Some(init_expr) = var.init() {
                if let Some(vals) = self.try_extract_const_int_array(init_expr) {
                    self.const_arrays.insert(ident.sym(), vals);
                    continue;
                }
            }
            let var_id = self.alloc_var(ident.sym());
            let expr = match var.init() {
                Some(init_expr) => self.lower_expr(init_expr)?,
                None => MutatorExpr::Const(0),
            };
            if !self.pending_helper_stmts.is_empty() {
                out.append(&mut self.pending_helper_stmts);
            }
            out.push(MutatorStmt::AssignVar { var: var_id, expr });
        }
        Ok(())
    }

    pub(super) fn lower_stmt(
        &mut self,
        stmt: &Statement,
        out: &mut Vec<MutatorStmt>,
    ) -> Result<(), JitMutatorError> {
        match stmt {
            Statement::Empty => Ok(()),
            Statement::Block(block) => {
                for item in block.statement_list().statements() {
                    self.lower_item(item, out)?;
                }
                Ok(())
            }
            Statement::Var(var_decl) => self.lower_var_decl(var_decl, out),
            Statement::If(if_stmt) => {
                let cond = self.lower_expr(if_stmt.cond())?;
                if !self.pending_helper_stmts.is_empty() {
                    out.append(&mut self.pending_helper_stmts);
                }
                let mut then_body = Vec::new();
                self.lower_stmt(if_stmt.body(), &mut then_body)?;
                let mut else_body = Vec::new();
                if let Some(else_node) = if_stmt.else_node() {
                    self.lower_stmt(else_node, &mut else_body)?;
                }
                out.push(MutatorStmt::If { cond, then_body, else_body });
                Ok(())
            }
            Statement::WhileLoop(while_loop) => self.lower_while(while_loop, out),
            Statement::DoWhileLoop(do_while) => self.lower_do_while(do_while, out),
            Statement::ForLoop(for_loop) => self.lower_for(for_loop, out),
            Statement::Switch(switch_stmt) => self.lower_switch(switch_stmt, out),
            Statement::Break(_) => {
                out.push(MutatorStmt::Break);
                Ok(())
            }
            Statement::Return(ret_stmt) => {
                match ret_stmt.target() {
                    None => out.push(MutatorStmt::ReturnSkipped),
                    Some(Expression::Literal(lit)) if matches!(lit.kind(), LiteralKind::Null) => {
                        out.push(MutatorStmt::ReturnSkipped);
                    }
                    Some(expr) if self.is_buf_ident(expr) => out.push(MutatorStmt::ReturnCurrent),
                    Some(other) => {
                        return Err(JitMutatorError::UnsupportedConstruct(format!(
                            "unsupported return expression: {other:?}"
                        )));
                    }
                }
                Ok(())
            }
            Statement::Expression(expr) => self.lower_expr_stmt(expr, out),
            other => Err(JitMutatorError::UnsupportedConstruct(format!(
                "unsupported statement: {other:?}"
            ))),
        }
    }

    fn lower_while(
        &mut self,
        while_loop: &WhileLoop,
        out: &mut Vec<MutatorStmt>,
    ) -> Result<(), JitMutatorError> {
        let cond = self.lower_expr(while_loop.condition())?;
        let cond_stmts = std::mem::take(&mut self.pending_helper_stmts);
        let mut body = Vec::new();
        self.lower_stmt(while_loop.body(), &mut body)?;
        if cond_stmts.is_empty() {
            out.push(MutatorStmt::While { cond, body });
        } else {
            let mut full_body = cond_stmts;
            full_body.push(MutatorStmt::If {
                cond: MutatorExpr::CmpEq(Box::new(cond), Box::new(MutatorExpr::Const(0))),
                then_body: vec![MutatorStmt::Break],
                else_body: Vec::new(),
            });
            full_body.extend(body);
            out.push(MutatorStmt::While { cond: MutatorExpr::Const(1), body: full_body });
        }
        Ok(())
    }

    fn lower_do_while(
        &mut self,
        do_while: &DoWhileLoop,
        out: &mut Vec<MutatorStmt>,
    ) -> Result<(), JitMutatorError> {
        let mut body = Vec::new();
        self.lower_stmt(do_while.body(), &mut body)?;
        let keep_cond = self.lower_expr(do_while.cond())?;
        if !self.pending_helper_stmts.is_empty() {
            body.append(&mut self.pending_helper_stmts);
        }
        out.push(MutatorStmt::RepeatUntil {
            body,
            cond: MutatorExpr::CmpEq(Box::new(keep_cond), Box::new(MutatorExpr::Const(0))),
        });
        Ok(())
    }

    fn lower_switch(
        &mut self,
        switch_stmt: &Switch,
        out: &mut Vec<MutatorStmt>,
    ) -> Result<(), JitMutatorError> {
        let val_expr = self.lower_expr(switch_stmt.val())?;
        if !self.pending_helper_stmts.is_empty() {
            out.append(&mut self.pending_helper_stmts);
        }
        let disc_var = self.alloc_fresh_var();
        out.push(MutatorStmt::AssignVar { var: disc_var, expr: val_expr });
        let mut else_chain = Vec::new();
        if let Some(def_stmts) = switch_stmt.default() {
            for item in def_stmts.statements() {
                if let StatementListItem::Statement(s) = item {
                    if matches!(&**s, Statement::Break(_)) {
                        break;
                    }
                }
                self.lower_item(item, &mut else_chain)?;
            }
        }
        for case in switch_stmt.cases() {
            if case.condition().is_none() && else_chain.is_empty() {
                for item in case.body().statements() {
                    if let StatementListItem::Statement(s) = item {
                        if matches!(&**s, Statement::Break(_)) {
                            break;
                        }
                    }
                    self.lower_item(item, &mut else_chain)?;
                }
            }
        }
        for case in switch_stmt.cases().iter().rev() {
            let Some(cond_e) = case.condition() else {
                continue;
            };
            let cond_val = self.lower_expr(cond_e)?;
            let cond = MutatorExpr::CmpEq(Box::new(MutatorExpr::Var(disc_var)), Box::new(cond_val));
            let mut then_body = Vec::new();
            for item in case.body().statements() {
                if let StatementListItem::Statement(s) = item {
                    if matches!(&**s, Statement::Break(_)) {
                        break;
                    }
                }
                self.lower_item(item, &mut then_body)?;
            }
            else_chain = vec![MutatorStmt::If { cond, then_body, else_body: else_chain }];
        }
        out.extend(else_chain);
        Ok(())
    }
}

mod stmts;

fn apply_assign_op(
    op: AssignOp,
    lhs: MutatorExpr,
    rhs: MutatorExpr,
) -> Result<MutatorExpr, JitMutatorError> {
    let l = Box::new(lhs);
    let r = Box::new(rhs);
    match op {
        AssignOp::Assign => Ok(*r),
        AssignOp::Add => Ok(MutatorExpr::Add(l, r)),
        AssignOp::Sub => Ok(MutatorExpr::Sub(l, r)),
        AssignOp::Mul => Ok(MutatorExpr::Mul(l, r)),
        AssignOp::Div => Ok(MutatorExpr::Div(l, r)),
        AssignOp::Mod => Ok(MutatorExpr::Mod(l, r)),
        AssignOp::And => Ok(MutatorExpr::BitAnd(l, r)),
        AssignOp::Or => Ok(MutatorExpr::BitOr(l, r)),
        AssignOp::Xor => Ok(MutatorExpr::BitXor(l, r)),
        AssignOp::Shl => Ok(MutatorExpr::Shl(l, r)),
        AssignOp::Shr => Ok(MutatorExpr::Shr(l, r)),
        AssignOp::Ushr => Ok(MutatorExpr::Ushr(l, r)),
        other => Err(JitMutatorError::UnsupportedConstruct(format!(
            "unsupported compound assignment operator: {other:?}"
        ))),
    }
}

/// Parse a JavaScript mutator (`function mutate(buf, max_size) { ... }`) using `boa_parser`,
/// lower its `boa_ast::Script` AST to [`MutatorIrProgram`], and compile it to native x86-64
/// machine code via Cranelift (using the sharded singleflight compile cache). Fails closed on any unsupported AST node.
pub fn compile_js_mutator(src: &str) -> Result<CompiledJitMutator, JitMutatorError> {
    super::cache::get_or_compile_simple(super::cache::MutatorCompileKind::JsMutator, src, || {
        compile_js_mutator_uncached(src)
    })
}

/// Compile a JavaScript mutator directly via Cranelift without consulting the compile cache.
pub fn compile_js_mutator_uncached(src: &str) -> Result<CompiledJitMutator, JitMutatorError> {
    crate::jit::with_compile_stack(|| {
        let mut interner = Interner::default();
        let script = Parser::new(boa_engine::Source::from_bytes(src))
            .parse_script(&boa_ast::scope::Scope::default(), &mut interner)
            .map_err(|e| JitMutatorError::UnsupportedConstruct(format!("JS syntax error: {e}")))?;

        let lowerer = JsMutatorLowerer::new(&interner);
        let ir = lowerer.lower_script(&script)?;
        compile_ir_for_target(ir)
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::jit::mutator_jit::{JitMutationOutcome, JitStateMap};

    #[test]
    fn test_comprehensive_js_mutator_in_place_structural_and_stateful(
    ) -> Result<(), Box<dyn std::error::Error>> {
        // 1. In-place JS mutator (may_resize == false): C-style for loop, write_u32_le, crc32, adler32.
        let inplace_js = r#"
            function mutate(buf, max_size) {
                let n = buf.length;
                if (n < 64) { return null; }
                for (let i = 0; i < 32; i++) {
                    buf[i] = (buf[i] ^ 0x5A) & 0xFF;
                }
                let c = cit.crc32(buf, 1, 32);
                let a = cit.adler32(buf, 1, 64);
                cit.write_u32_le(buf, 1, c ^ a);
                return buf;
            }
        "#;
        let jit_in = compile_js_mutator(inplace_js)?;
        assert!(!jit_in.may_resize(), "in-place JS mutator must have may_resize = false");
        let mut raw_buf = (0..128u8).collect::<Vec<u8>>();
        let orig = raw_buf.clone();
        let mut seed = 0xCAFE_BABE_1234_5678u64;
        assert_eq!(
            jit_in.mutate_slice_in_place(&mut raw_buf, 256, &mut seed, 50_000)?,
            JitMutationOutcome::Mutated
        );
        assert_ne!(&raw_buf[..32], &orig[..32]);

        // 2. Structural + Bitstream + Stateful JS mutator: helper inlining, switch, find_balanced, bit_read/bit_patch, tc_inc/meta_inc.
        let struct_js = r#"
            const EDGES = [11, 22, 33, 44];
            function bump_header(b, v) {
                cit.bit_patch(b, 0, 6, v);
                return cit.bit_read(b, 0, 6);
            }
            function mutate(buf, max_size) {
                if (buf.length < 8) { return null; }
                let step = cit.tc_inc("runs", 1);
                let global_runs = cit.meta_inc("total", 1);
                let idx = (step + global_runs) & 3;
                let chosen = EDGES[idx];
                let rd = bump_header(buf, chosen & 0x3F);
                switch (rd & 1) {
                    case 0:
                        buf[4] = (rd + chosen) & 0xFF;
                        break;
                    default:
                        buf[4] = (rd ^ chosen) & 0xFF;
                        break;
                }
                let span = cit.find_balanced(buf, 40, 41);
                if (span > 0) {
                    cit.append_const(buf, ";/*ok*/");
                }
                return buf;
            }
        "#;
        let jit_st = compile_js_mutator(struct_js)?;
        assert!(jit_st.uses_testcase_state() && jit_st.uses_cross_call_state());
        let mut js_buf = b"hdr_0123(inner_expr)".to_vec();
        let mut meta = JitStateMap::new();
        let mut tc = JitStateMap::new();
        assert_eq!(
            jit_st.mutate_vec_with_states_in_place(
                &mut js_buf,
                256,
                &mut seed,
                50_000,
                &[],
                (Some(&mut meta), Some(&mut tc)),
            )?,
            JitMutationOutcome::Mutated
        );
        assert!(js_buf.ends_with(b";/*ok*/"));
        assert_eq!(tc.get_int(b"runs"), Some(1));
        assert_eq!(meta.get_int(b"total"), Some(1));
        Ok(())
    }
}
