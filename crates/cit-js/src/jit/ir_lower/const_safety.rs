//! Whole-script AST mutation and escape pre-scan for sound constant folding of
//! `class static` fields/methods and top-level `const` bindings.

use std::collections::{HashMap, HashSet};
use std::ops::ControlFlow;

use boa_ast::declaration::{Binding, LexicalDeclaration, VarDeclaration};
use boa_ast::expression::access::{PropertyAccess, PropertyAccessField};
use boa_ast::expression::literal::PropertyDefinition;
use boa_ast::expression::operator::assign::AssignTarget;
use boa_ast::expression::operator::unary::UnaryOp;
use boa_ast::expression::operator::update::UpdateTarget;
use boa_ast::expression::Expression;
use boa_ast::function::{
    ArrowFunction, AsyncArrowFunction, AsyncFunctionDeclaration, AsyncFunctionExpression,
    AsyncGeneratorDeclaration, AsyncGeneratorExpression, ClassDeclaration, ClassElement,
    ClassElementName, ClassExpression, FormalParameterList, FunctionDeclaration,
    FunctionExpression, GeneratorDeclaration, GeneratorExpression,
};
use boa_ast::pattern::{ArrayPatternElement, ObjectPatternElement, Pattern};
use boa_ast::property::{MethodDefinitionKind, PropertyName};
use boa_ast::statement::iteration::{ForInLoop, ForLoop, ForOfLoop, IterableLoopInitializer};
use boa_ast::statement::{Block, Catch, Switch, With};
use boa_ast::visitor::{VisitWith, Visitor};
use boa_ast::StatementListItem;
use boa_interner::{Interner, Sym};

const EVAL_IDENT_NAME: &str = "eval";
const GLOBAL_THIS_IDENT_NAME: &str = "globalThis";

/// Conservative script-wide safety facts governing compile-time folding of
/// `class static` members and top-level `const` bindings.
#[derive(Debug, Default, Clone)]
pub(super) struct ScriptConstSafety {
    unsafe_static_classes: HashSet<Sym>,
    unsafe_global_consts: HashSet<Sym>,
    has_dynamic_scope: bool,
}

impl ScriptConstSafety {
    /// Scans `root_items` once before IR lowering to identify every class whose
    /// static members may be mutated, aliased, shadowed, or dynamically affected,
    /// and every identifier that is mutated, redeclared, or shadowed.
    pub(super) fn analyze(root_items: &[StatementListItem], interner: &Interner) -> Self {
        let mut scanner = ConstSafetyScanner::new(interner);
        for item in root_items {
            let _ = scanner.visit_statement_list_item(item);
        }
        scanner.finish()
    }

    /// Returns `true` iff `class_sym`'s static fields and static methods are
    /// provably immutable, unaliased, and unshadowed across the entire script.
    pub(super) fn can_fold_static_class(&self, class_sym: Sym) -> bool {
        !self.has_dynamic_scope && !self.unsafe_static_classes.contains(&class_sym)
    }

    /// Returns `true` iff top-level `const sym` is provably never mutated,
    /// shadowed by a local declaration, or redeclared anywhere in the script.
    pub(super) fn can_fold_global_const(&self, sym: Sym) -> bool {
        !self.has_dynamic_scope && !self.unsafe_global_consts.contains(&sym)
    }
}

struct ConstSafetyScanner<'a> {
    interner: &'a Interner,
    depth: usize,
    active_static_method_class: Option<Sym>,
    class_decl_counts: HashMap<Sym, usize>,
    top_const_counts: HashMap<Sym, usize>,
    local_decl_bindings: HashSet<Sym>,
    param_bindings: HashSet<Sym>,
    mutated_syms: HashSet<Sym>,
    escaped_or_mutated_syms: HashSet<Sym>,
    unsafe_static_classes: HashSet<Sym>,
    has_dynamic_scope: bool,
}

impl<'a> ConstSafetyScanner<'a> {
    fn new(interner: &'a Interner) -> Self {
        Self {
            interner,
            depth: 0,
            active_static_method_class: None,
            class_decl_counts: HashMap::new(),
            top_const_counts: HashMap::new(),
            local_decl_bindings: HashSet::new(),
            param_bindings: HashSet::new(),
            mutated_syms: HashSet::new(),
            escaped_or_mutated_syms: HashSet::new(),
            unsafe_static_classes: HashSet::new(),
            has_dynamic_scope: false,
        }
    }

    fn finish(mut self) -> ScriptConstSafety {
        for (&sym, &count) in &self.class_decl_counts {
            if count > 1 {
                self.unsafe_static_classes.insert(sym);
            }
        }
        self.unsafe_static_classes.extend(self.escaped_or_mutated_syms.iter().copied());
        self.unsafe_static_classes.extend(self.local_decl_bindings.iter().copied());
        self.unsafe_static_classes.extend(self.param_bindings.iter().copied());
        self.unsafe_static_classes.extend(self.top_const_counts.keys().copied());

        let mut unsafe_global_consts = HashSet::new();
        for (&sym, &count) in &self.top_const_counts {
            if count > 1 {
                unsafe_global_consts.insert(sym);
            }
        }
        unsafe_global_consts.extend(self.mutated_syms.iter().copied());
        unsafe_global_consts.extend(self.local_decl_bindings.iter().copied());
        unsafe_global_consts.extend(self.class_decl_counts.keys().copied());

        ScriptConstSafety {
            unsafe_static_classes: self.unsafe_static_classes,
            unsafe_global_consts,
            has_dynamic_scope: self.has_dynamic_scope,
        }
    }

    fn sym_is_name(&self, sym: Sym, expected: &str) -> bool {
        self.interner.resolve(sym).and_then(|r| r.utf8()).is_some_and(|s| s == expected)
    }

    fn mark_access_target_mutated(&mut self, expr: &Expression) {
        let mut root = expr;
        while let Expression::Parenthesized(p) = root {
            root = p.expression();
        }
        match root {
            Expression::Identifier(id) => {
                self.escaped_or_mutated_syms.insert(id.sym());
                if self.sym_is_name(id.sym(), GLOBAL_THIS_IDENT_NAME) {
                    self.has_dynamic_scope = true;
                }
            }
            Expression::PropertyAccess(PropertyAccess::Simple(inner)) => {
                self.mark_access_target_mutated(inner.target());
            }
            Expression::This(_) => {
                if let Some(csym) = self.active_static_method_class {
                    self.unsafe_static_classes.insert(csym);
                }
                if self.depth == 0 {
                    self.has_dynamic_scope = true;
                }
            }
            _ => {}
        }
    }

    fn record_binding_syms(&mut self, binding: &Binding, into_params: bool) {
        let mut syms = Vec::new();
        collect_binding_syms(binding, &mut syms);
        if into_params {
            self.param_bindings.extend(syms);
        } else {
            self.local_decl_bindings.extend(syms);
        }
    }

    fn record_pattern_assign_targets(&mut self, pat: &Pattern) {
        match pat {
            Pattern::Array(arr) => {
                for elem in arr.bindings() {
                    match elem {
                        ArrayPatternElement::SingleName { ident, .. }
                        | ArrayPatternElement::SingleNameRest { ident } => {
                            self.mutated_syms.insert(ident.sym());
                            self.escaped_or_mutated_syms.insert(ident.sym());
                        }
                        ArrayPatternElement::PropertyAccess {
                            access: PropertyAccess::Simple(s),
                            ..
                        }
                        | ArrayPatternElement::PropertyAccessRest {
                            access: PropertyAccess::Simple(s),
                        } => self.mark_access_target_mutated(s.target()),
                        ArrayPatternElement::Pattern { pattern, .. }
                        | ArrayPatternElement::PatternRest { pattern } => {
                            self.record_pattern_assign_targets(pattern);
                        }
                        _ => {}
                    }
                }
            }
            Pattern::Object(obj) => {
                for elem in obj.bindings() {
                    match elem {
                        ObjectPatternElement::SingleName { ident, .. }
                        | ObjectPatternElement::RestProperty { ident, .. } => {
                            self.mutated_syms.insert(ident.sym());
                            self.escaped_or_mutated_syms.insert(ident.sym());
                        }
                        ObjectPatternElement::AssignmentPropertyAccess {
                            access: PropertyAccess::Simple(s),
                            ..
                        }
                        | ObjectPatternElement::AssignmentRestPropertyAccess {
                            access: PropertyAccess::Simple(s),
                            ..
                        } => self.mark_access_target_mutated(s.target()),
                        ObjectPatternElement::Pattern { pattern, .. } => {
                            self.record_pattern_assign_targets(pattern);
                        }
                        _ => {}
                    }
                }
            }
        }
    }

    fn scan_class_elements(
        &mut self,
        csym: Option<Sym>,
        elements: &[ClassElement],
    ) -> ControlFlow<()> {
        let mut seen_static_names: HashSet<Sym> = HashSet::new();
        for elem in elements {
            match elem {
                ClassElement::StaticFieldDefinition(def) => {
                    if let Some(c) = csym {
                        match def.name() {
                            PropertyName::Literal(id) => {
                                if !seen_static_names.insert(id.sym()) {
                                    self.unsafe_static_classes.insert(c);
                                }
                            }
                            PropertyName::Computed(_) => {
                                self.unsafe_static_classes.insert(c);
                            }
                        }
                    }
                    self.depth += 1;
                    let res = elem.visit_with(self);
                    self.depth -= 1;
                    res?;
                }
                ClassElement::MethodDefinition(def) => {
                    if def.is_static() {
                        if let Some(c) = csym {
                            let valid_name = match def.name() {
                                ClassElementName::PropertyName(PropertyName::Literal(id)) => {
                                    seen_static_names.insert(id.sym())
                                }
                                _ => false,
                            };
                            if !valid_name || def.kind() != MethodDefinitionKind::Ordinary {
                                self.unsafe_static_classes.insert(c);
                            }
                        }
                        let prev = self.active_static_method_class;
                        self.active_static_method_class = csym;
                        self.depth += 1;
                        let res = elem.visit_with(self);
                        self.depth -= 1;
                        self.active_static_method_class = prev;
                        res?;
                    } else {
                        self.depth += 1;
                        let res = elem.visit_with(self);
                        self.depth -= 1;
                        res?;
                    }
                }
                ClassElement::StaticBlock(_) => {
                    if let Some(c) = csym {
                        self.unsafe_static_classes.insert(c);
                    }
                    self.depth += 1;
                    let res = elem.visit_with(self);
                    self.depth -= 1;
                    res?;
                }
                ClassElement::FieldDefinition(_) => {
                    self.depth += 1;
                    let res = elem.visit_with(self);
                    self.depth -= 1;
                    res?;
                }
                _ => {
                    if let Some(c) = csym {
                        self.unsafe_static_classes.insert(c);
                    }
                    self.depth += 1;
                    let res = elem.visit_with(self);
                    self.depth -= 1;
                    res?;
                }
            }
        }
        ControlFlow::Continue(())
    }
}

fn collect_binding_syms(binding: &Binding, out: &mut Vec<Sym>) {
    match binding {
        Binding::Identifier(id) => out.push(id.sym()),
        Binding::Pattern(pat) => collect_pattern_binding_syms(pat, out),
    }
}

fn collect_pattern_binding_syms(pat: &Pattern, out: &mut Vec<Sym>) {
    match pat {
        Pattern::Array(arr) => {
            for elem in arr.bindings() {
                match elem {
                    ArrayPatternElement::SingleName { ident, .. }
                    | ArrayPatternElement::SingleNameRest { ident } => out.push(ident.sym()),
                    ArrayPatternElement::Pattern { pattern, .. }
                    | ArrayPatternElement::PatternRest { pattern } => {
                        collect_pattern_binding_syms(pattern, out);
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
                        collect_pattern_binding_syms(pattern, out);
                    }
                    _ => {}
                }
            }
        }
    }
}

fn is_simple_ident_const_access(expr: &Expression) -> bool {
    matches!(
        expr,
        Expression::PropertyAccess(PropertyAccess::Simple(s))
            if matches!(s.target(), Expression::Identifier(_))
                && matches!(s.field(), PropertyAccessField::Const(_))
    )
}

impl<'ast> Visitor<'ast> for ConstSafetyScanner<'_> {
    type BreakTy = ();

    fn visit_block(&mut self, node: &'ast Block) -> ControlFlow<Self::BreakTy> {
        self.depth += 1;
        let res = node.visit_with(self);
        self.depth -= 1;
        res
    }

    fn visit_switch(&mut self, node: &'ast Switch) -> ControlFlow<Self::BreakTy> {
        self.depth += 1;
        let res = node.visit_with(self);
        self.depth -= 1;
        res
    }

    fn visit_with(&mut self, node: &'ast With) -> ControlFlow<Self::BreakTy> {
        self.has_dynamic_scope = true;
        self.depth += 1;
        let res = node.visit_with(self);
        self.depth -= 1;
        res
    }

    fn visit_catch(&mut self, node: &'ast Catch) -> ControlFlow<Self::BreakTy> {
        if let Some(binding) = node.parameter() {
            self.record_binding_syms(binding, false);
        }
        self.depth += 1;
        let res = node.visit_with(self);
        self.depth -= 1;
        res
    }

    fn visit_for_loop(&mut self, node: &'ast ForLoop) -> ControlFlow<Self::BreakTy> {
        self.depth += 1;
        let res = node.visit_with(self);
        self.depth -= 1;
        res
    }

    fn visit_for_in_loop(&mut self, node: &'ast ForInLoop) -> ControlFlow<Self::BreakTy> {
        self.record_iterable_init(node.initializer());
        self.depth += 1;
        let res = node.visit_with(self);
        self.depth -= 1;
        res
    }

    fn visit_for_of_loop(&mut self, node: &'ast ForOfLoop) -> ControlFlow<Self::BreakTy> {
        self.record_iterable_init(node.initializer());
        self.depth += 1;
        let res = node.visit_with(self);
        self.depth -= 1;
        res
    }

    fn visit_var_declaration(&mut self, node: &'ast VarDeclaration) -> ControlFlow<Self::BreakTy> {
        for var in node.0.as_ref() {
            self.record_binding_syms(var.binding(), false);
            if let Some(init) = var.init() {
                self.visit_expression(init)?;
            }
        }
        ControlFlow::Continue(())
    }

    fn visit_lexical_declaration(
        &mut self,
        node: &'ast LexicalDeclaration,
    ) -> ControlFlow<Self::BreakTy> {
        let is_top_const = self.depth == 0 && matches!(node, LexicalDeclaration::Const(_));
        for var in node.variable_list().as_ref() {
            if is_top_const {
                match var.binding() {
                    Binding::Identifier(id) => {
                        *self.top_const_counts.entry(id.sym()).or_insert(0) += 1;
                    }
                    Binding::Pattern(pat) => {
                        let mut syms = Vec::new();
                        collect_pattern_binding_syms(pat, &mut syms);
                        self.local_decl_bindings.extend(syms);
                    }
                }
            } else {
                self.record_binding_syms(var.binding(), false);
            }
            if let Some(init) = var.init() {
                self.visit_expression(init)?;
            }
        }
        ControlFlow::Continue(())
    }

    fn visit_formal_parameter_list(
        &mut self,
        node: &'ast FormalParameterList,
    ) -> ControlFlow<Self::BreakTy> {
        for param in node.as_ref() {
            self.record_binding_syms(param.variable().binding(), true);
            if let Some(init) = param.variable().init() {
                self.visit_expression(init)?;
            }
        }
        ControlFlow::Continue(())
    }

    fn visit_function_declaration(
        &mut self,
        node: &'ast FunctionDeclaration,
    ) -> ControlFlow<Self::BreakTy> {
        self.local_decl_bindings.insert(node.name().sym());
        self.depth += 1;
        let res = node.visit_with(self);
        self.depth -= 1;
        res
    }

    fn visit_generator_declaration(
        &mut self,
        node: &'ast GeneratorDeclaration,
    ) -> ControlFlow<Self::BreakTy> {
        self.local_decl_bindings.insert(node.name().sym());
        self.depth += 1;
        let res = node.visit_with(self);
        self.depth -= 1;
        res
    }

    fn visit_async_function_declaration(
        &mut self,
        node: &'ast AsyncFunctionDeclaration,
    ) -> ControlFlow<Self::BreakTy> {
        self.local_decl_bindings.insert(node.name().sym());
        self.depth += 1;
        let res = node.visit_with(self);
        self.depth -= 1;
        res
    }

    fn visit_async_generator_declaration(
        &mut self,
        node: &'ast AsyncGeneratorDeclaration,
    ) -> ControlFlow<Self::BreakTy> {
        self.local_decl_bindings.insert(node.name().sym());
        self.depth += 1;
        let res = node.visit_with(self);
        self.depth -= 1;
        res
    }

    fn visit_function_expression(
        &mut self,
        node: &'ast FunctionExpression,
    ) -> ControlFlow<Self::BreakTy> {
        if let Some(name) = node.name() {
            self.local_decl_bindings.insert(name.sym());
        }
        self.depth += 1;
        let res = node.visit_with(self);
        self.depth -= 1;
        res
    }

    fn visit_arrow_function(&mut self, node: &'ast ArrowFunction) -> ControlFlow<Self::BreakTy> {
        self.depth += 1;
        let res = node.visit_with(self);
        self.depth -= 1;
        res
    }

    fn visit_async_arrow_function(
        &mut self,
        node: &'ast AsyncArrowFunction,
    ) -> ControlFlow<Self::BreakTy> {
        self.depth += 1;
        let res = node.visit_with(self);
        self.depth -= 1;
        res
    }

    fn visit_generator_expression(
        &mut self,
        node: &'ast GeneratorExpression,
    ) -> ControlFlow<Self::BreakTy> {
        if let Some(name) = node.name() {
            self.local_decl_bindings.insert(name.sym());
        }
        self.depth += 1;
        let res = node.visit_with(self);
        self.depth -= 1;
        res
    }

    fn visit_async_function_expression(
        &mut self,
        node: &'ast AsyncFunctionExpression,
    ) -> ControlFlow<Self::BreakTy> {
        if let Some(name) = node.name() {
            self.local_decl_bindings.insert(name.sym());
        }
        self.depth += 1;
        let res = node.visit_with(self);
        self.depth -= 1;
        res
    }

    fn visit_async_generator_expression(
        &mut self,
        node: &'ast AsyncGeneratorExpression,
    ) -> ControlFlow<Self::BreakTy> {
        if let Some(name) = node.name() {
            self.local_decl_bindings.insert(name.sym());
        }
        self.depth += 1;
        let res = node.visit_with(self);
        self.depth -= 1;
        res
    }

    fn visit_class_declaration(
        &mut self,
        node: &'ast ClassDeclaration,
    ) -> ControlFlow<Self::BreakTy> {
        let csym = node.name().sym();
        if self.depth == 0 {
            *self.class_decl_counts.entry(csym).or_insert(0) += 1;
        } else {
            self.local_decl_bindings.insert(csym);
            self.unsafe_static_classes.insert(csym);
        }
        if let Some(super_ref) = node.super_ref() {
            self.unsafe_static_classes.insert(csym);
            self.visit_expression(super_ref)?;
        }
        if let Some(ctor) = node.constructor() {
            self.visit_function_expression(ctor)?;
        }
        self.scan_class_elements(Some(csym), node.elements())
    }

    fn visit_class_expression(
        &mut self,
        node: &'ast ClassExpression,
    ) -> ControlFlow<Self::BreakTy> {
        if let Some(name) = node.name() {
            self.local_decl_bindings.insert(name.sym());
            self.unsafe_static_classes.insert(name.sym());
        }
        if let Some(super_ref) = node.super_ref() {
            self.visit_expression(super_ref)?;
        }
        if let Some(ctor) = node.constructor() {
            self.visit_function_expression(ctor)?;
        }
        self.scan_class_elements(node.name().map(|n| n.sym()), node.elements())
    }

    fn visit_property_definition(
        &mut self,
        node: &'ast PropertyDefinition,
    ) -> ControlFlow<Self::BreakTy> {
        if let PropertyDefinition::IdentifierReference(id) = node {
            self.escaped_or_mutated_syms.insert(id.sym());
            if self.sym_is_name(id.sym(), GLOBAL_THIS_IDENT_NAME) {
                self.has_dynamic_scope = true;
            }
        }
        node.visit_with(self)
    }

    fn visit_expression(&mut self, node: &'ast Expression) -> ControlFlow<Self::BreakTy> {
        match node {
            Expression::Identifier(id) => {
                self.escaped_or_mutated_syms.insert(id.sym());
                if self.sym_is_name(id.sym(), GLOBAL_THIS_IDENT_NAME) {
                    self.has_dynamic_scope = true;
                }
                ControlFlow::Continue(())
            }
            Expression::This(_) => {
                if let Some(csym) = self.active_static_method_class {
                    self.unsafe_static_classes.insert(csym);
                }
                if self.depth == 0 {
                    self.has_dynamic_scope = true;
                }
                ControlFlow::Continue(())
            }
            Expression::PropertyAccess(_) if is_simple_ident_const_access(node) => {
                ControlFlow::Continue(())
            }
            Expression::Call(call) => {
                if let Expression::Identifier(id) = call.function() {
                    if self.sym_is_name(id.sym(), EVAL_IDENT_NAME) {
                        self.has_dynamic_scope = true;
                    }
                }
                if is_simple_ident_const_access(call.function()) {
                    for arg in call.args() {
                        self.visit_expression(arg)?;
                    }
                    return ControlFlow::Continue(());
                }
                call.visit_with(self)
            }
            Expression::Assign(assign) => {
                match assign.lhs() {
                    AssignTarget::Identifier(id) => {
                        self.mutated_syms.insert(id.sym());
                        self.escaped_or_mutated_syms.insert(id.sym());
                    }
                    AssignTarget::Access(PropertyAccess::Simple(s)) => {
                        self.mark_access_target_mutated(s.target());
                    }
                    AssignTarget::Pattern(pat) => self.record_pattern_assign_targets(pat),
                    AssignTarget::Access(_) => {}
                }
                assign.visit_with(self)
            }
            Expression::Update(upd) => {
                match upd.target() {
                    UpdateTarget::Identifier(id) => {
                        self.mutated_syms.insert(id.sym());
                        self.escaped_or_mutated_syms.insert(id.sym());
                    }
                    UpdateTarget::PropertyAccess(PropertyAccess::Simple(s)) => {
                        self.mark_access_target_mutated(s.target());
                    }
                    UpdateTarget::PropertyAccess(_) => {}
                }
                upd.visit_with(self)
            }
            Expression::Unary(u) if u.op() == UnaryOp::Delete => {
                match u.target() {
                    Expression::Identifier(id) => {
                        self.mutated_syms.insert(id.sym());
                        self.escaped_or_mutated_syms.insert(id.sym());
                    }
                    Expression::PropertyAccess(PropertyAccess::Simple(s)) => {
                        self.mark_access_target_mutated(s.target());
                    }
                    _ => {}
                }
                u.visit_with(self)
            }
            _ => node.visit_with(self),
        }
    }
}

impl ConstSafetyScanner<'_> {
    fn record_iterable_init(&mut self, init: &IterableLoopInitializer) {
        match init {
            IterableLoopInitializer::Identifier(id) => {
                self.mutated_syms.insert(id.sym());
                self.escaped_or_mutated_syms.insert(id.sym());
            }
            IterableLoopInitializer::Var(v) => self.record_binding_syms(v.binding(), false),
            IterableLoopInitializer::Let(b) | IterableLoopInitializer::Const(b) => {
                self.record_binding_syms(b, false);
            }
            IterableLoopInitializer::Pattern(pat) => self.record_pattern_assign_targets(pat),
            IterableLoopInitializer::Access(PropertyAccess::Simple(s)) => {
                self.mark_access_target_mutated(s.target());
            }
            IterableLoopInitializer::Access(_) => {}
        }
    }
}
