//! Static AST purity, free-variable, call-graph, and parameter-mutation analyzer for
//! [`super::BoaJitEngine`] whole-script and per-function selective JIT compilation.

use std::collections::{HashMap, HashSet};
use std::ops::ControlFlow;

use boa_ast::declaration::{Binding, Declaration, LexicalDeclaration, VarDeclaration};
use boa_ast::expression::access::{PropertyAccess, PropertyAccessField};
use boa_ast::expression::literal::PropertyDefinition;
use boa_ast::expression::operator::assign::AssignTarget;
use boa_ast::expression::operator::binary::BinaryOp;
use boa_ast::expression::operator::unary::UnaryOp;
use boa_ast::expression::operator::update::UpdateTarget;
use boa_ast::expression::{Call, Expression, Identifier, Optional, OptionalOperationKind, This};
use boa_ast::function::{
    ArrowFunction, AsyncArrowFunction, AsyncFunctionDeclaration, AsyncFunctionExpression,
    AsyncGeneratorDeclaration, AsyncGeneratorExpression, ClassDeclaration, ClassExpression,
    FormalParameterList, FunctionDeclaration, FunctionExpression, GeneratorDeclaration,
    GeneratorExpression,
};
use boa_ast::pattern::{ArrayPatternElement, ObjectPatternElement, Pattern};
use boa_ast::statement::iteration::{ForLoop, ForLoopInitializer, IterableLoopInitializer};
use boa_ast::statement::{Block, Statement, Throw, Try, With};
use boa_ast::visitor::{VisitWith, Visitor};
use boa_ast::StatementListItem;
use boa_interner::{Interner, Sym, ToInternedString};

const ALLOWED_PURE_GLOBALS: &[&str] = &[
    "Math",
    "Array",
    "Number",
    "NaN",
    "Infinity",
    "undefined",
    "isNaN",
    "isFinite",
    "Int8Array",
    "Uint8Array",
    "Uint8ClampedArray",
    "Int16Array",
    "Uint16Array",
    "Int32Array",
    "Uint32Array",
    "Float32Array",
    "Float64Array",
];

const FORBIDDEN_IDENT_ARGUMENTS: &str = "arguments";
const FORBIDDEN_IDENT_EVAL: &str = "eval";

/// Analyzed metadata for one pure, self-contained top-level JS `function` declaration.
#[derive(Debug, Clone)]
pub(super) struct PureFunctionPlan {
    pub name: String,
    pub js_length: usize,
    pub min_args: usize,
    pub max_args: Option<usize>,
    pub bundle_src: String,
    pub sibling_deps: Vec<String>,
    pub used_pure_globals: Vec<String>,
    pub mutated_params: Vec<bool>,
}

/// Combined static analysis of an evaluated ECMAScript source unit.
#[derive(Debug, Default)]
pub(super) struct ScriptAnalysis {
    pub is_pure_whole_script: bool,
    pub is_strict: bool,
    pub top_level_tainted_names: HashSet<String>,
    pub raw_fn_decls: HashMap<String, RawFnInfo>,
    pub top_level_fn_spans: Vec<(String, usize, usize)>,
    pub source_u16: Vec<u16>,
}

#[derive(Debug, Clone)]
pub(super) struct RawFnInfo {
    pub name: String,
    pub source_text: String,
    pub js_length: usize,
    pub min_args: usize,
    pub max_args: Option<usize>,
    pub free_idents: HashSet<String>,
    pub direct_mutated_params: Vec<bool>,
    pub param_call_edges: Vec<(usize, String, usize)>,
    pub disqualified: bool,
}

fn collect_binding_syms(binding: &Binding, out: &mut Vec<Sym>) {
    match binding {
        Binding::Identifier(id) => out.push(id.sym()),
        Binding::Pattern(pat) => collect_pattern_syms(pat, out),
    }
}

fn collect_pattern_syms(pat: &Pattern, out: &mut Vec<Sym>) {
    match pat {
        Pattern::Array(arr) => {
            for elem in arr.bindings() {
                match elem {
                    ArrayPatternElement::SingleName { ident, .. }
                    | ArrayPatternElement::SingleNameRest { ident } => out.push(ident.sym()),
                    ArrayPatternElement::Pattern { pattern, .. }
                    | ArrayPatternElement::PatternRest { pattern } => {
                        collect_pattern_syms(pattern, out);
                    }
                    _ => {}
                }
            }
        }
        Pattern::Object(obj) => {
            for elem in obj.bindings() {
                match elem {
                    ObjectPatternElement::SingleName { ident, .. }
                    | ObjectPatternElement::RestProperty { ident, .. } => out.push(ident.sym()),
                    ObjectPatternElement::Pattern { pattern, .. } => {
                        collect_pattern_syms(pattern, out);
                    }
                    _ => {}
                }
            }
        }
    }
}

fn collect_hoisted_vars_in_stmt(stmt: &Statement, out: &mut HashSet<Sym>) {
    match stmt {
        Statement::Var(v) => {
            for var in v.0.as_ref() {
                let mut syms = Vec::new();
                collect_binding_syms(var.binding(), &mut syms);
                out.extend(syms);
            }
        }
        Statement::Block(b) => {
            for item in b.statement_list().statements() {
                collect_hoisted_vars_in_item(item, out);
            }
        }
        Statement::If(i) => {
            collect_hoisted_vars_in_stmt(i.body(), out);
            if let Some(e) = i.else_node() {
                collect_hoisted_vars_in_stmt(e, out);
            }
        }
        Statement::ForLoop(f) => {
            if let Some(ForLoopInitializer::Var(v)) = f.init() {
                for var in v.0.as_ref() {
                    let mut syms = Vec::new();
                    collect_binding_syms(var.binding(), &mut syms);
                    out.extend(syms);
                }
            }
            collect_hoisted_vars_in_stmt(f.body(), out);
        }
        Statement::WhileLoop(w) => collect_hoisted_vars_in_stmt(w.body(), out),
        Statement::DoWhileLoop(d) => collect_hoisted_vars_in_stmt(d.body(), out),
        Statement::ForInLoop(fi) => {
            if let IterableLoopInitializer::Var(v) = fi.initializer() {
                let mut syms = Vec::new();
                collect_binding_syms(v.binding(), &mut syms);
                out.extend(syms);
            }
            collect_hoisted_vars_in_stmt(fi.body(), out);
        }
        Statement::ForOfLoop(fo) => {
            if let IterableLoopInitializer::Var(v) = fo.initializer() {
                let mut syms = Vec::new();
                collect_binding_syms(v.binding(), &mut syms);
                out.extend(syms);
            }
            collect_hoisted_vars_in_stmt(fo.body(), out);
        }
        Statement::Try(t) => {
            for item in t.block().statement_list().statements() {
                collect_hoisted_vars_in_item(item, out);
            }
            if let Some(c) = t.catch() {
                for item in c.block().statement_list().statements() {
                    collect_hoisted_vars_in_item(item, out);
                }
            }
            if let Some(f) = t.finally() {
                for item in f.block().statement_list().statements() {
                    collect_hoisted_vars_in_item(item, out);
                }
            }
        }
        Statement::With(w) => collect_hoisted_vars_in_stmt(w.statement(), out),
        Statement::Switch(sw) => {
            for c in sw.cases() {
                for item in c.body().statements() {
                    collect_hoisted_vars_in_item(item, out);
                }
            }
        }
        Statement::Labelled(l) => {
            if let boa_ast::statement::LabelledItem::Statement(s) = l.item() {
                collect_hoisted_vars_in_stmt(s, out);
            }
        }
        _ => {}
    }
}

fn collect_hoisted_vars_in_item(item: &StatementListItem, out: &mut HashSet<Sym>) {
    match item {
        StatementListItem::Statement(s) => collect_hoisted_vars_in_stmt(s, out),
        StatementListItem::Declaration(d) => match &**d {
            Declaration::FunctionDeclaration(f) => {
                out.insert(f.name().sym());
            }
            Declaration::GeneratorDeclaration(g) => {
                out.insert(g.name().sym());
            }
            Declaration::AsyncFunctionDeclaration(af) => {
                out.insert(af.name().sym());
            }
            Declaration::AsyncGeneratorDeclaration(ag) => {
                out.insert(ag.name().sym());
            }
            _ => {}
        },
    }
}

struct ScopeAnalyzer<'a> {
    interner: &'a Interner,
    scopes: Vec<HashSet<Sym>>,
    param_index_by_sym: HashMap<Sym, usize>,
    direct_mutated_params: Vec<bool>,
    param_call_edges: Vec<(usize, String, usize)>,
    free_idents: HashSet<String>,
    nested_callable_depth: usize,
    disqualified: bool,
}

impl<'a> ScopeAnalyzer<'a> {
    fn new(interner: &'a Interner, param_count: usize) -> Self {
        Self {
            interner,
            scopes: vec![HashSet::new()],
            param_index_by_sym: HashMap::new(),
            direct_mutated_params: vec![false; param_count],
            param_call_edges: Vec::new(),
            free_idents: HashSet::new(),
            nested_callable_depth: 0,
            disqualified: false,
        }
    }

    fn is_bound(&self, sym: Sym) -> bool {
        self.scopes.iter().rev().any(|s| s.contains(&sym))
    }

    fn bind_in_current(&mut self, sym: Sym) {
        if let Some(top) = self.scopes.last_mut() {
            top.insert(sym);
        }
    }

    fn is_unshadowed_param(&self, sym: Sym) -> Option<usize> {
        let idx = *self.param_index_by_sym.get(&sym)?;
        let shadowed = self.scopes.iter().skip(1).any(|s| s.contains(&sym));
        (!shadowed).then_some(idx)
    }

    fn record_sym_use(&mut self, sym: Sym) {
        if self.is_bound(sym) {
            return;
        }
        if let Some(s) = self.interner.resolve(sym).and_then(|r| r.utf8()) {
            if s == FORBIDDEN_IDENT_ARGUMENTS || s == FORBIDDEN_IDENT_EVAL {
                self.disqualified = true;
            }
            self.free_idents.insert(s.to_string());
        } else {
            self.disqualified = true;
        }
    }

    /// Conservatively marks any unshadowed parameter whose object/array reference can
    /// escape as the evaluated result of `expr` (aliases, literals, ternaries, short-circuit,
    /// comma, assignment RHS, spreads, or non-readonly calls).
    fn mark_escaping_params(&mut self, expr: &Expression) {
        match expr {
            Expression::Identifier(id) => {
                if let Some(p_idx) = self.is_unshadowed_param(id.sym()) {
                    self.direct_mutated_params[p_idx] = true;
                }
            }
            Expression::Parenthesized(p) => self.mark_escaping_params(p.expression()),
            Expression::Conditional(c) => {
                self.mark_escaping_params(c.if_true());
                self.mark_escaping_params(c.if_false());
            }
            Expression::Binary(b) => {
                if matches!(b.op(), BinaryOp::Logical(_) | BinaryOp::Comma) {
                    self.mark_escaping_params(b.lhs());
                    self.mark_escaping_params(b.rhs());
                }
            }
            Expression::Assign(a) => self.mark_escaping_params(a.rhs()),
            Expression::Spread(s) => self.mark_escaping_params(s.target()),
            _ => {}
        }
    }

    /// Marks any unshadowed parameter mutated through a property-access chain (including
    /// ternary/short-circuit/comma bases) and disqualifies mutations on unbound globals
    /// (such as `Math.abs = ...` or `Int32Array.prototype.x = ...`).
    fn check_root_param_or_global_mutation(&mut self, expr: &Expression) {
        match expr {
            Expression::Parenthesized(p) => {
                self.check_root_param_or_global_mutation(p.expression());
            }
            Expression::Identifier(id) => {
                if let Some(p_idx) = self.is_unshadowed_param(id.sym()) {
                    self.direct_mutated_params[p_idx] = true;
                } else if !self.is_bound(id.sym()) {
                    self.disqualified = true;
                    self.record_sym_use(id.sym());
                }
            }
            Expression::PropertyAccess(PropertyAccess::Simple(s)) => {
                self.check_root_param_or_global_mutation(s.target());
            }
            Expression::Optional(opt) => {
                self.check_root_param_or_global_mutation(opt.target());
            }
            Expression::Conditional(c) => {
                self.check_root_param_or_global_mutation(c.if_true());
                self.check_root_param_or_global_mutation(c.if_false());
            }
            Expression::Binary(b) => {
                if matches!(b.op(), BinaryOp::Logical(_) | BinaryOp::Comma) {
                    self.check_root_param_or_global_mutation(b.lhs());
                    self.check_root_param_or_global_mutation(b.rhs());
                }
            }
            Expression::Assign(a) => {
                self.check_root_param_or_global_mutation(a.rhs());
            }
            _ => {}
        }
    }

    fn check_assign_target_pattern(&mut self, pat: &Pattern) {
        match pat {
            Pattern::Array(arr) => {
                for elem in arr.bindings() {
                    match elem {
                        ArrayPatternElement::SingleName { ident, .. }
                        | ArrayPatternElement::SingleNameRest { ident } => {
                            if !self.is_bound(ident.sym()) {
                                self.disqualified = true;
                                self.record_sym_use(ident.sym());
                            }
                        }
                        ArrayPatternElement::PropertyAccess { access, .. }
                        | ArrayPatternElement::PropertyAccessRest { access } => {
                            if let PropertyAccess::Simple(s) = access {
                                self.check_root_param_or_global_mutation(s.target());
                            } else {
                                self.disqualified = true;
                            }
                        }
                        ArrayPatternElement::Pattern { pattern, .. }
                        | ArrayPatternElement::PatternRest { pattern } => {
                            self.check_assign_target_pattern(pattern);
                        }
                        ArrayPatternElement::Elision => {}
                    }
                }
            }
            Pattern::Object(obj) => {
                for elem in obj.bindings() {
                    match elem {
                        ObjectPatternElement::SingleName { ident, .. }
                        | ObjectPatternElement::RestProperty { ident, .. } => {
                            if !self.is_bound(ident.sym()) {
                                self.disqualified = true;
                                self.record_sym_use(ident.sym());
                            }
                        }
                        ObjectPatternElement::AssignmentPropertyAccess { access, .. }
                        | ObjectPatternElement::AssignmentRestPropertyAccess { access, .. } => {
                            if let PropertyAccess::Simple(s) = access {
                                self.check_root_param_or_global_mutation(s.target());
                            } else {
                                self.disqualified = true;
                            }
                        }
                        ObjectPatternElement::Pattern { pattern, .. } => {
                            self.check_assign_target_pattern(pattern);
                        }
                    }
                }
            }
        }
    }

    fn visit_nested_callable(
        &mut self,
        name: Option<Identifier>,
        params: &FormalParameterList,
        body: &boa_ast::function::FunctionBody,
    ) {
        let mut inner = HashSet::new();
        if let Some(id) = name {
            inner.insert(id.sym());
        }
        for p in params.as_ref() {
            let mut syms = Vec::new();
            collect_binding_syms(p.variable().binding(), &mut syms);
            inner.extend(syms);
        }
        for item in body.statements() {
            collect_hoisted_vars_in_item(item, &mut inner);
        }
        self.scopes.push(inner);
        self.nested_callable_depth += 1;
        let _ = params.visit_with(self);
        let _ = body.visit_with(self);
        self.nested_callable_depth -= 1;
        self.scopes.pop();
    }
}

impl<'ast> Visitor<'ast> for ScopeAnalyzer<'_> {
    type BreakTy = ();

    fn visit_this(&mut self, _node: &'ast This) -> ControlFlow<Self::BreakTy> {
        self.disqualified = true;
        ControlFlow::Continue(())
    }

    fn visit_with(&mut self, _node: &'ast With) -> ControlFlow<Self::BreakTy> {
        self.disqualified = true;
        ControlFlow::Continue(())
    }

    fn visit_try(&mut self, _node: &'ast Try) -> ControlFlow<Self::BreakTy> {
        self.disqualified = true;
        ControlFlow::Continue(())
    }

    fn visit_throw(&mut self, _node: &'ast Throw) -> ControlFlow<Self::BreakTy> {
        self.disqualified = true;
        ControlFlow::Continue(())
    }

    fn visit_identifier(&mut self, node: &'ast Identifier) -> ControlFlow<Self::BreakTy> {
        if self.nested_callable_depth > 0 {
            if let Some(p_idx) = self.is_unshadowed_param(node.sym()) {
                self.direct_mutated_params[p_idx] = true;
            }
        }
        self.record_sym_use(node.sym());
        ControlFlow::Continue(())
    }

    fn visit_property_access(&mut self, node: &'ast PropertyAccess) -> ControlFlow<Self::BreakTy> {
        match node {
            PropertyAccess::Simple(s) => {
                let _ = self.visit_expression(s.target());
                if let PropertyAccessField::Expr(e) = s.field() {
                    let _ = self.visit_expression(e);
                }
            }
            PropertyAccess::Private(p) => {
                self.disqualified = true;
                let _ = self.visit_expression(p.target());
            }
            PropertyAccess::Super(_) => {
                self.disqualified = true;
            }
        }
        ControlFlow::Continue(())
    }

    fn visit_optional(&mut self, node: &'ast Optional) -> ControlFlow<Self::BreakTy> {
        let _ = self.visit_expression(node.target());
        for step in node.chain() {
            match step.kind() {
                OptionalOperationKind::SimplePropertyAccess { field } => {
                    if let PropertyAccessField::Expr(e) = field {
                        let _ = self.visit_expression(e);
                    }
                }
                OptionalOperationKind::PrivatePropertyAccess { .. } => {
                    self.disqualified = true;
                }
                OptionalOperationKind::Call { args } => {
                    self.mark_escaping_params(node.target());
                    for arg in args {
                        self.mark_escaping_params(arg);
                        let _ = self.visit_expression(arg);
                    }
                }
            }
        }
        ControlFlow::Continue(())
    }

    fn visit_call(&mut self, node: &'ast Call) -> ControlFlow<Self::BreakTy> {
        let mut callee_expr = node.function();
        while let Expression::Parenthesized(p) = callee_expr {
            callee_expr = p.expression();
        }
        let mut handled_sibling_call = false;
        if let Expression::Identifier(callee_id) = callee_expr {
            if !self.is_bound(callee_id.sym()) {
                if let Some(callee_name) =
                    self.interner.resolve(callee_id.sym()).and_then(|r| r.utf8())
                {
                    handled_sibling_call = true;
                    if callee_name == FORBIDDEN_IDENT_EVAL {
                        self.disqualified = true;
                    }
                    for (arg_pos, arg_expr) in node.args().iter().enumerate() {
                        let mut unwrapped = arg_expr;
                        while let Expression::Parenthesized(p) = unwrapped {
                            unwrapped = p.expression();
                        }
                        if let Expression::Identifier(arg_id) = unwrapped {
                            if let Some(p_idx) = self.is_unshadowed_param(arg_id.sym()) {
                                self.param_call_edges.push((
                                    p_idx,
                                    callee_name.to_string(),
                                    arg_pos,
                                ));
                            }
                        } else {
                            self.mark_escaping_params(arg_expr);
                        }
                    }
                }
            }
        }
        if !handled_sibling_call {
            if let Expression::PropertyAccess(PropertyAccess::Simple(s)) = callee_expr {
                self.mark_escaping_params(s.target());
            }
            for arg_expr in node.args() {
                self.mark_escaping_params(arg_expr);
            }
        }
        node.visit_with(self)
    }

    fn visit_expression(&mut self, node: &'ast Expression) -> ControlFlow<Self::BreakTy> {
        match node {
            Expression::Assign(assign) => {
                match assign.lhs() {
                    AssignTarget::Access(PropertyAccess::Simple(s)) => {
                        self.check_root_param_or_global_mutation(s.target());
                    }
                    AssignTarget::Access(_) => {
                        self.disqualified = true;
                    }
                    AssignTarget::Identifier(id) => {
                        if !self.is_bound(id.sym()) {
                            self.disqualified = true;
                            self.record_sym_use(id.sym());
                        }
                    }
                    AssignTarget::Pattern(pat) => {
                        self.check_assign_target_pattern(pat);
                    }
                }
                self.mark_escaping_params(assign.rhs());
                assign.visit_with(self)
            }
            Expression::Update(upd) => {
                match upd.target() {
                    UpdateTarget::PropertyAccess(PropertyAccess::Simple(s)) => {
                        self.check_root_param_or_global_mutation(s.target());
                    }
                    UpdateTarget::PropertyAccess(_) => {
                        self.disqualified = true;
                    }
                    UpdateTarget::Identifier(id) => {
                        if !self.is_bound(id.sym()) {
                            self.disqualified = true;
                            self.record_sym_use(id.sym());
                        }
                    }
                }
                upd.visit_with(self)
            }
            Expression::Unary(u) if u.op() == UnaryOp::Delete => {
                if let Expression::PropertyAccess(PropertyAccess::Simple(s)) = u.target() {
                    self.check_root_param_or_global_mutation(s.target());
                }
                u.visit_with(self)
            }
            Expression::ObjectLiteral(obj) => {
                for prop in obj.properties() {
                    match prop {
                        PropertyDefinition::IdentifierReference(id) => {
                            if let Some(p_idx) = self.is_unshadowed_param(id.sym()) {
                                self.direct_mutated_params[p_idx] = true;
                            }
                        }
                        PropertyDefinition::Property(_, val)
                        | PropertyDefinition::SpreadObject(val)
                        | PropertyDefinition::CoverInitializedName(_, val) => {
                            self.mark_escaping_params(val);
                        }
                        PropertyDefinition::MethodDefinition(_) => {}
                    }
                }
                obj.visit_with(self)
            }
            Expression::ArrayLiteral(arr) => {
                for elem in arr.as_ref().iter().flatten() {
                    self.mark_escaping_params(elem);
                }
                arr.visit_with(self)
            }
            Expression::New(new_expr) => {
                for arg in new_expr.call().args() {
                    self.mark_escaping_params(arg);
                }
                new_expr.visit_with(self)
            }
            Expression::SuperCall(_)
            | Expression::NewTarget(_)
            | Expression::ImportCall(_)
            | Expression::ImportMeta(_) => {
                self.disqualified = true;
                ControlFlow::Continue(())
            }
            _ => node.visit_with(self),
        }
    }

    fn visit_block(&mut self, node: &'ast Block) -> ControlFlow<Self::BreakTy> {
        let mut frame = HashSet::new();
        for item in node.statement_list().statements() {
            if let StatementListItem::Declaration(d) = item {
                match &**d {
                    Declaration::Lexical(lex) => {
                        if matches!(
                            lex,
                            LexicalDeclaration::Using(_) | LexicalDeclaration::AwaitUsing(_)
                        ) {
                            self.disqualified = true;
                        }
                        for v in lex.variable_list().as_ref() {
                            let mut syms = Vec::new();
                            collect_binding_syms(v.binding(), &mut syms);
                            frame.extend(syms);
                        }
                    }
                    Declaration::ClassDeclaration(c) => {
                        frame.insert(c.name().sym());
                    }
                    Declaration::FunctionDeclaration(f) => {
                        frame.insert(f.name().sym());
                    }
                    _ => {}
                }
            }
        }
        self.scopes.push(frame);
        let res = node.visit_with(self);
        self.scopes.pop();
        res
    }

    fn visit_for_loop(&mut self, node: &'ast ForLoop) -> ControlFlow<Self::BreakTy> {
        let mut frame = HashSet::new();
        if let Some(ForLoopInitializer::Lexical(lex)) = node.init() {
            for v in lex.declaration().variable_list().as_ref() {
                let mut syms = Vec::new();
                collect_binding_syms(v.binding(), &mut syms);
                frame.extend(syms);
            }
        }
        self.scopes.push(frame);
        let res = node.visit_with(self);
        self.scopes.pop();
        res
    }

    fn visit_lexical_declaration(
        &mut self,
        node: &'ast LexicalDeclaration,
    ) -> ControlFlow<Self::BreakTy> {
        if matches!(node, LexicalDeclaration::Using(_) | LexicalDeclaration::AwaitUsing(_)) {
            self.disqualified = true;
        }
        for v in node.variable_list().as_ref() {
            if let Some(init) = v.init() {
                self.mark_escaping_params(init);
                let _ = self.visit_expression(init);
            }
            let mut syms = Vec::new();
            collect_binding_syms(v.binding(), &mut syms);
            for s in syms {
                self.bind_in_current(s);
            }
        }
        ControlFlow::Continue(())
    }

    fn visit_var_declaration(&mut self, node: &'ast VarDeclaration) -> ControlFlow<Self::BreakTy> {
        for v in node.0.as_ref() {
            if let Some(init) = v.init() {
                self.mark_escaping_params(init);
                let _ = self.visit_expression(init);
            }
            let mut syms = Vec::new();
            collect_binding_syms(v.binding(), &mut syms);
            for s in syms {
                self.bind_in_current(s);
            }
        }
        ControlFlow::Continue(())
    }

    fn visit_function_declaration(
        &mut self,
        node: &'ast FunctionDeclaration,
    ) -> ControlFlow<Self::BreakTy> {
        self.bind_in_current(node.name().sym());
        self.visit_nested_callable(Some(node.name()), node.parameters(), node.body());
        ControlFlow::Continue(())
    }

    fn visit_function_expression(
        &mut self,
        node: &'ast FunctionExpression,
    ) -> ControlFlow<Self::BreakTy> {
        self.visit_nested_callable(node.name(), node.parameters(), node.body());
        ControlFlow::Continue(())
    }

    fn visit_arrow_function(&mut self, node: &'ast ArrowFunction) -> ControlFlow<Self::BreakTy> {
        self.visit_nested_callable(node.name(), node.parameters(), node.body());
        ControlFlow::Continue(())
    }

    fn visit_async_arrow_function(
        &mut self,
        _node: &'ast AsyncArrowFunction,
    ) -> ControlFlow<Self::BreakTy> {
        self.disqualified = true;
        ControlFlow::Continue(())
    }

    fn visit_generator_declaration(
        &mut self,
        _node: &'ast GeneratorDeclaration,
    ) -> ControlFlow<Self::BreakTy> {
        self.disqualified = true;
        ControlFlow::Continue(())
    }

    fn visit_generator_expression(
        &mut self,
        _node: &'ast GeneratorExpression,
    ) -> ControlFlow<Self::BreakTy> {
        self.disqualified = true;
        ControlFlow::Continue(())
    }

    fn visit_async_function_declaration(
        &mut self,
        _node: &'ast AsyncFunctionDeclaration,
    ) -> ControlFlow<Self::BreakTy> {
        self.disqualified = true;
        ControlFlow::Continue(())
    }

    fn visit_async_function_expression(
        &mut self,
        _node: &'ast AsyncFunctionExpression,
    ) -> ControlFlow<Self::BreakTy> {
        self.disqualified = true;
        ControlFlow::Continue(())
    }

    fn visit_async_generator_declaration(
        &mut self,
        _node: &'ast AsyncGeneratorDeclaration,
    ) -> ControlFlow<Self::BreakTy> {
        self.disqualified = true;
        ControlFlow::Continue(())
    }

    fn visit_async_generator_expression(
        &mut self,
        _node: &'ast AsyncGeneratorExpression,
    ) -> ControlFlow<Self::BreakTy> {
        self.disqualified = true;
        ControlFlow::Continue(())
    }

    fn visit_class_declaration(
        &mut self,
        node: &'ast ClassDeclaration,
    ) -> ControlFlow<Self::BreakTy> {
        self.bind_in_current(node.name().sym());
        node.visit_with(self)
    }

    fn visit_class_expression(
        &mut self,
        _node: &'ast ClassExpression,
    ) -> ControlFlow<Self::BreakTy> {
        self.disqualified = true;
        ControlFlow::Continue(())
    }
}

fn analyze_one_function(f: &FunctionDeclaration, interner: &Interner) -> Option<RawFnInfo> {
    let name = interner.resolve(f.name().sym())?.utf8()?.to_string();
    let params = f.parameters();
    let has_rest = params.has_rest_parameter();
    let param_slice = params.as_ref();
    let fixed_count =
        if has_rest { param_slice.len().saturating_sub(1) } else { param_slice.len() };
    if param_slice.len() > 6 || has_rest {
        return None;
    }
    let js_length = param_slice[..fixed_count].iter().take_while(|p| p.init().is_none()).count();

    let mut analyzer = ScopeAnalyzer::new(interner, fixed_count);
    let mut param_syms_seen = HashSet::new();
    for (idx, p) in param_slice.iter().enumerate() {
        if let Some(init) = p.init() {
            analyzer.mark_escaping_params(init);
            let _ = analyzer.visit_expression(init);
        }
        let mut syms = Vec::new();
        collect_binding_syms(p.variable().binding(), &mut syms);
        if let Binding::Identifier(id) = p.variable().binding() {
            analyzer.param_index_by_sym.insert(id.sym(), idx);
        } else if idx < analyzer.direct_mutated_params.len() {
            // Destructured object/array parameter is treated conservatively as potentially mutated.
            analyzer.direct_mutated_params[idx] = true;
        }
        for s in syms {
            if !param_syms_seen.insert(s) {
                return None;
            }
            analyzer.bind_in_current(s);
        }
    }

    let mut body_hoisted = HashSet::new();
    for item in f.body().statements() {
        collect_hoisted_vars_in_item(item, &mut body_hoisted);
        if let StatementListItem::Declaration(d) = item {
            if let Declaration::Lexical(lex) = &**d {
                for v in lex.variable_list().as_ref() {
                    let mut syms = Vec::new();
                    collect_binding_syms(v.binding(), &mut syms);
                    body_hoisted.extend(syms);
                }
            }
        }
    }
    for s in body_hoisted {
        analyzer.bind_in_current(s);
    }
    for item in f.body().statements() {
        let _ = analyzer.visit_statement_list_item(item);
    }

    Some(RawFnInfo {
        name,
        source_text: f.to_interned_string(interner),
        js_length,
        min_args: js_length,
        max_args: Some(fixed_count),
        free_idents: analyzer.free_idents,
        direct_mutated_params: analyzer.direct_mutated_params,
        param_call_edges: analyzer.param_call_edges,
        disqualified: analyzer.disqualified,
    })
}

fn record_tainted_syms(syms: &[Sym], interner: &Interner, out: &mut HashSet<String>) {
    for &s in syms {
        if let Some(name) = interner.resolve(s).and_then(|r| r.utf8()) {
            out.insert(name.to_string());
        }
    }
}

fn scan_top_level_decl(
    decl: &Declaration,
    interner: &Interner,
    analysis: &mut ScriptAnalysis,
    fn_count_by_name: &mut HashMap<String, usize>,
) {
    match decl {
        Declaration::FunctionDeclaration(f) => {
            if let Some(name) = interner.resolve(f.name().sym()).and_then(|r| r.utf8()) {
                let sp = f.linear_span();
                analysis.top_level_fn_spans.push((
                    name.to_string(),
                    sp.start().pos(),
                    sp.end().pos(),
                ));
                *fn_count_by_name.entry(name.to_string()).or_insert(0) += 1;
            }
            if let Some(info) = analyze_one_function(f, interner) {
                analysis.raw_fn_decls.insert(info.name.clone(), info);
            }
        }
        Declaration::Lexical(lex) => {
            let mut syms = Vec::new();
            for v in lex.variable_list().as_ref() {
                collect_binding_syms(v.binding(), &mut syms);
            }
            record_tainted_syms(&syms, interner, &mut analysis.top_level_tainted_names);
        }
        Declaration::ClassDeclaration(c) => {
            record_tainted_syms(&[c.name().sym()], interner, &mut analysis.top_level_tainted_names);
        }
        Declaration::GeneratorDeclaration(g) => {
            record_tainted_syms(&[g.name().sym()], interner, &mut analysis.top_level_tainted_names);
        }
        Declaration::AsyncFunctionDeclaration(af) => {
            record_tainted_syms(
                &[af.name().sym()],
                interner,
                &mut analysis.top_level_tainted_names,
            );
        }
        Declaration::AsyncGeneratorDeclaration(ag) => {
            record_tainted_syms(
                &[ag.name().sym()],
                interner,
                &mut analysis.top_level_tainted_names,
            );
        }
    }
}

/// Parses `source_str` once and extracts whole-script purity + per-function AST metadata.
pub(super) fn analyze_script_source(source_str: &str) -> Option<ScriptAnalysis> {
    cit::with_compile_stack(|| analyze_script_source_inner(source_str))
}

fn analyze_script_source_inner(source_str: &str) -> Option<ScriptAnalysis> {
    let mut interner = Interner::default();
    let (script, source_text) = boa_parser::Parser::new(boa_engine::Source::from_bytes(source_str))
        .parse_script_with_source(&boa_ast::scope::Scope::default(), &mut interner)
        .ok()?;

    let mut analysis = ScriptAnalysis { is_strict: script.strict(), ..ScriptAnalysis::default() };
    let mut has_top_level_decl = false;
    let mut fn_count_by_name: HashMap<String, usize> = HashMap::new();

    for item in script.statements().statements() {
        match item {
            StatementListItem::Statement(stmt) => {
                if let Statement::Var(v) = &**stmt {
                    has_top_level_decl = true;
                    let mut syms = Vec::new();
                    for var in v.0.as_ref() {
                        collect_binding_syms(var.binding(), &mut syms);
                    }
                    record_tainted_syms(&syms, &interner, &mut analysis.top_level_tainted_names);
                } else {
                    let mut hoisted = HashSet::new();
                    collect_hoisted_vars_in_stmt(stmt, &mut hoisted);
                    if !hoisted.is_empty() {
                        has_top_level_decl = true;
                        let vec_syms: Vec<Sym> = hoisted.into_iter().collect();
                        record_tainted_syms(
                            &vec_syms,
                            &interner,
                            &mut analysis.top_level_tainted_names,
                        );
                    }
                }
            }
            StatementListItem::Declaration(decl) => {
                has_top_level_decl = true;
                scan_top_level_decl(decl, &interner, &mut analysis, &mut fn_count_by_name);
            }
        }
    }

    super::taint::collect_top_level_mutations(
        &script,
        &interner,
        &mut analysis.top_level_tainted_names,
    );

    for (fn_name, count) in fn_count_by_name {
        if count > 1 {
            analysis.raw_fn_decls.remove(&fn_name);
            analysis.top_level_tainted_names.insert(fn_name);
        }
    }

    if !has_top_level_decl && analysis.top_level_tainted_names.is_empty() {
        let mut whole = ScopeAnalyzer::new(&interner, 0);
        for item in script.statements().statements() {
            let _ = whole.visit_statement_list_item(item);
        }
        analysis.is_pure_whole_script = !whole.disqualified
            && whole.free_idents.iter().all(|id| ALLOWED_PURE_GLOBALS.contains(&id.as_str()));
    }

    if !analysis.raw_fn_decls.is_empty() {
        analysis.source_u16 =
            source_text.get_code_points_from_pos(boa_ast::LinearPosition::new(0)).to_vec();
    }

    Some(analysis)
}

fn propagate_mutated_params(
    known_fns: &HashMap<String, RawFnInfo>,
    eligible: &HashSet<String>,
) -> HashMap<String, Vec<bool>> {
    let mut mutated_map: HashMap<String, Vec<bool>> =
        eligible.iter().map(|n| (n.clone(), known_fns[n].direct_mutated_params.clone())).collect();
    loop {
        let mut changed = false;
        for name in eligible {
            let info = &known_fns[name];
            for &(caller_p, ref callee_name, callee_arg_pos) in &info.param_call_edges {
                let callee_mutates = mutated_map
                    .get(callee_name)
                    .and_then(|v| v.get(callee_arg_pos))
                    .copied()
                    .unwrap_or(true);
                if callee_mutates {
                    if let Some(flags) = mutated_map.get_mut(name) {
                        if caller_p < flags.len() && !flags[caller_p] {
                            flags[caller_p] = true;
                            changed = true;
                        }
                    }
                }
            }
        }
        if !changed {
            break;
        }
    }
    mutated_map
}

/// Resolves the closed-world set of pure functions across all accumulated top-level declarations,
/// computing transitive call-graph bundles and inter-procedural parameter mutation flags.
pub(super) fn resolve_pure_function_plans(
    known_fns: &HashMap<String, RawFnInfo>,
    tainted_globals: &HashSet<String>,
    candidate_names: &[String],
) -> Vec<PureFunctionPlan> {
    let mut eligible: HashSet<String> = known_fns
        .iter()
        .filter(|(name, info)| !info.disqualified && !tainted_globals.contains(*name))
        .map(|(k, _)| k.clone())
        .collect();

    loop {
        let to_remove: Vec<String> = eligible
            .iter()
            .filter(|name| {
                let info = &known_fns[*name];
                !info.free_idents.iter().all(|free| {
                    (!tainted_globals.contains(free)
                        && ALLOWED_PURE_GLOBALS.contains(&free.as_str()))
                        || eligible.contains(free)
                })
            })
            .cloned()
            .collect();
        if to_remove.is_empty() {
            break;
        }
        for name in to_remove {
            eligible.remove(&name);
        }
    }

    let mutated_map = propagate_mutated_params(known_fns, &eligible);
    let mut plans = Vec::new();
    for target in candidate_names {
        if !eligible.contains(target) {
            continue;
        }
        let mut reachable = Vec::new();
        let mut visited = HashSet::new();
        let mut stack = vec![target.clone()];
        visited.insert(target.clone());
        while let Some(cur) = stack.pop() {
            reachable.push(cur.clone());
            if let Some(info) = known_fns.get(&cur) {
                for free in &info.free_idents {
                    if eligible.contains(free) && visited.insert(free.clone()) {
                        stack.push(free.clone());
                    }
                }
            }
        }
        reachable.sort();
        let mut bundle = String::new();
        let mut sibling_deps = Vec::new();
        let mut used_globals_set = HashSet::new();
        for dep in &reachable {
            if dep != target {
                sibling_deps.push(dep.clone());
            }
            let dep_info = &known_fns[dep];
            for free in &dep_info.free_idents {
                if ALLOWED_PURE_GLOBALS.contains(&free.as_str()) {
                    used_globals_set.insert(free.clone());
                }
            }
            bundle.push_str(&dep_info.source_text);
            bundle.push('\n');
        }
        let mut used_pure_globals: Vec<String> = used_globals_set.into_iter().collect();
        used_pure_globals.sort();
        let info = &known_fns[target];
        plans.push(PureFunctionPlan {
            name: info.name.clone(),
            js_length: info.js_length,
            min_args: info.min_args,
            max_args: info.max_args,
            bundle_src: bundle,
            sibling_deps,
            used_pure_globals,
            mutated_params: mutated_map.get(target).cloned().unwrap_or_default(),
        });
    }
    plans
}
