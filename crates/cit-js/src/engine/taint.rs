//! Top-level mutation taint scanner and runtime intrinsic global guards for [`super::BoaJitEngine`].

use std::collections::HashSet;
use std::ops::ControlFlow;

use boa_ast::declaration::{Binding, Declaration, LexicalDeclaration};
use boa_ast::expression::access::{PropertyAccess, PropertyAccessField};
use boa_ast::expression::literal::LiteralKind;
use boa_ast::expression::operator::assign::AssignTarget;
use boa_ast::expression::operator::unary::UnaryOp;
use boa_ast::expression::operator::update::UpdateTarget;
use boa_ast::expression::Expression;
use boa_ast::function::{
    ArrowFunction, AsyncArrowFunction, AsyncFunctionDeclaration, AsyncFunctionExpression,
    AsyncGeneratorDeclaration, AsyncGeneratorExpression, ClassDeclaration, ClassExpression,
    FunctionDeclaration, FunctionExpression, GeneratorDeclaration, GeneratorExpression,
};
use boa_ast::pattern::{ArrayPatternElement, ObjectPatternElement, Pattern};
use boa_ast::statement::iteration::{ForLoop, ForLoopInitializer};
use boa_ast::statement::Block;
use boa_ast::visitor::{VisitWith, Visitor};
use boa_ast::Script;
use boa_engine::property::PropertyKey;
use boa_engine::{js_string, Context, JsObject, JsString, JsValue};
use boa_interner::{Interner, Sym};

const GLOBAL_THIS_NAME: &str = "globalThis";
const GLOBAL_MATH: &str = "Math";
const GLOBAL_ARRAY: &str = "Array";
const GLOBAL_NUMBER: &str = "Number";
const GLOBAL_INT8_ARRAY: &str = "Int8Array";
const GLOBAL_UINT8_ARRAY: &str = "Uint8Array";
const GLOBAL_UINT8_CLAMPED_ARRAY: &str = "Uint8ClampedArray";
const GLOBAL_INT16_ARRAY: &str = "Int16Array";
const GLOBAL_UINT16_ARRAY: &str = "Uint16Array";
const GLOBAL_INT32_ARRAY: &str = "Int32Array";
const GLOBAL_UINT32_ARRAY: &str = "Uint32Array";
const GLOBAL_FLOAT32_ARRAY: &str = "Float32Array";
const GLOBAL_FLOAT64_ARRAY: &str = "Float64Array";
const GLOBAL_IS_NAN: &str = "isNaN";
const GLOBAL_IS_FINITE: &str = "isFinite";

const GUARDED_MATH_METHODS: &[&str] = &[
    "abs", "sqrt", "floor", "ceil", "round", "trunc", "min", "max", "sin", "cos", "tan", "asin",
    "acos", "atan", "atan2", "sinh", "cosh", "tanh", "asinh", "acosh", "atanh", "log", "log2",
    "log10", "log1p", "exp", "expm1", "cbrt", "pow", "imul", "clz32", "fround", "sign", "hypot",
];

const GUARDED_NUMBER_METHODS: &[&str] = &["isInteger", "isSafeInteger", "isFinite", "isNaN"];
const GUARDED_ARRAY_PROTO_METHODS: &[&str] = &["map", "filter", "reduce", "forEach"];

/// GC-traceable snapshot of intrinsic global bindings, owner-grouped writable `Math`/`Number`/
/// `Array.prototype` methods, `%TypedArray%.prototype.length` getter identity, whether the getter
/// check must run even when no object arguments are passed, and clean
/// `Object.prototype`/`Array.prototype` shape, string-key, and total-key-count snapshots.
///
/// Tuple elements implement `boa_engine::gc::{Trace, Finalize}` automatically with zero `unsafe`,
/// and pre-interned [`JsString`] keys avoid per-call string heap allocations.
pub(super) type PureGlobalsSnapshot = (
    Vec<(JsString, JsObject)>,
    Vec<(JsObject, Vec<(JsString, JsObject)>)>,
    Option<JsObject>,
    bool,
    Vec<(JsObject, boa_engine::object::shape::Shape, Vec<JsString>, usize)>,
);

fn is_typed_array_global_name(name: &str) -> bool {
    matches!(
        name,
        GLOBAL_INT8_ARRAY
            | GLOBAL_UINT8_ARRAY
            | GLOBAL_UINT8_CLAMPED_ARRAY
            | GLOBAL_INT16_ARRAY
            | GLOBAL_UINT16_ARRAY
            | GLOBAL_INT32_ARRAY
            | GLOBAL_UINT32_ARRAY
            | GLOBAL_FLOAT32_ARRAY
            | GLOBAL_FLOAT64_ARRAY
    )
}

/// Captures intrinsic references for `ALLOWED_PURE_GLOBALS` (`Math`, `Array`, `Number`,
/// all 9 numeric `TypedArray` constructors, `isNaN`, `isFinite`), writable intrinsic methods on
/// `Math` and `Number`, and the intrinsic `%TypedArray%.prototype.length` getter.
pub(super) fn snapshot_pure_globals(context: &Context) -> PureGlobalsSnapshot {
    let intr = context.intrinsics();
    let ctors = intr.constructors();
    let objs = intr.objects();
    let math_obj = objs.math();
    let number_obj = ctors.number().constructor();

    let globals = vec![
        (JsString::from(GLOBAL_MATH), math_obj.clone()),
        (JsString::from(GLOBAL_ARRAY), ctors.array().constructor()),
        (JsString::from(GLOBAL_NUMBER), number_obj.clone()),
        (JsString::from(GLOBAL_INT8_ARRAY), ctors.typed_int8_array().constructor()),
        (JsString::from(GLOBAL_UINT8_ARRAY), ctors.typed_uint8_array().constructor()),
        (
            JsString::from(GLOBAL_UINT8_CLAMPED_ARRAY),
            ctors.typed_uint8clamped_array().constructor(),
        ),
        (JsString::from(GLOBAL_INT16_ARRAY), ctors.typed_int16_array().constructor()),
        (JsString::from(GLOBAL_UINT16_ARRAY), ctors.typed_uint16_array().constructor()),
        (JsString::from(GLOBAL_INT32_ARRAY), ctors.typed_int32_array().constructor()),
        (JsString::from(GLOBAL_UINT32_ARRAY), ctors.typed_uint32_array().constructor()),
        (JsString::from(GLOBAL_FLOAT32_ARRAY), ctors.typed_float32_array().constructor()),
        (JsString::from(GLOBAL_FLOAT64_ARRAY), ctors.typed_float64_array().constructor()),
        (JsString::from(GLOBAL_IS_NAN), objs.is_nan().into()),
        (JsString::from(GLOBAL_IS_FINITE), objs.is_finite().into()),
    ];

    let mut members = Vec::with_capacity(3);
    snapshot_owner_methods(&math_obj, GUARDED_MATH_METHODS, &mut members);
    snapshot_owner_methods(&number_obj, GUARDED_NUMBER_METHODS, &mut members);
    let ta_len_getter = ctors
        .typed_array()
        .prototype()
        .borrow()
        .properties()
        .get(&PropertyKey::from(js_string!("length")))
        .and_then(|d| d.get().and_then(JsValue::as_object));
    let obj_proto = ctors.object().prototype();
    let arr_proto = ctors.array().prototype();
    snapshot_owner_methods(&arr_proto, GUARDED_ARRAY_PROTO_METHODS, &mut members);
    let proto_guards = vec![snapshot_proto_guard(&obj_proto), snapshot_proto_guard(&arr_proto)];
    (globals, members, ta_len_getter, true, proto_guards)
}

fn snapshot_proto_guard(
    proto: &JsObject,
) -> (JsObject, boa_engine::object::shape::Shape, Vec<JsString>, usize) {
    let borrowed = proto.borrow();
    let shape = borrowed.shape().clone();
    let all_keys = shape.keys();
    let total_keys = all_keys.len();
    let keys = all_keys
        .into_iter()
        .filter_map(|k| match k {
            PropertyKey::String(s) => Some(s),
            _ => None,
        })
        .collect();
    (proto.clone(), shape, keys, total_keys)
}

fn proto_has_no_indexed_props(proto: &JsObject) -> bool {
    use boa_engine::object::IndexProperties;
    match proto.borrow().properties().index_properties() {
        IndexProperties::DenseI32(it) => it.len() == 0,
        IndexProperties::DenseF64(it) => it.len() == 0,
        IndexProperties::DenseElement(it) => it.len() == 0,
        IndexProperties::SparseElement(it) => it.len() == 0,
        IndexProperties::SparseProperty(it) => it.len() == 0,
    }
}

fn proto_guard_intact(
    proto: &JsObject,
    expected_shape: &boa_engine::object::shape::Shape,
    expected_keys: &[JsString],
    expected_total_keys: usize,
) -> bool {
    if !proto_has_no_indexed_props(proto) {
        return false;
    }
    let borrowed = proto.borrow();
    let cur_shape = borrowed.shape();
    if cur_shape.to_addr_usize() != expected_shape.to_addr_usize() {
        return false;
    }
    if expected_shape.is_shared() {
        return cur_shape.is_shared();
    }
    if cur_shape.prototype() != expected_shape.prototype() {
        return false;
    }
    let cur_keys = cur_shape.keys();
    if cur_keys.len() != expected_total_keys {
        return false;
    }
    let mut str_idx = 0usize;
    for key in cur_keys {
        let PropertyKey::String(s) = key else {
            continue;
        };
        if expected_keys.get(str_idx) != Some(&s) {
            return false;
        }
        str_idx += 1;
    }
    str_idx == expected_keys.len()
}

fn snapshot_owner_methods(
    owner: &JsObject,
    names: &[&str],
    out: &mut Vec<(JsObject, Vec<(JsString, JsObject)>)>,
) {
    let borrowed = owner.borrow();
    let props = borrowed.properties();
    let mut methods = Vec::with_capacity(names.len());
    for &name in names {
        let js_name = JsString::from(name);
        let key = PropertyKey::from(js_name.clone());
        if let Some(desc) = props.get(&key) {
            if desc.is_data_descriptor() {
                if let Some(fn_obj) = desc.value().and_then(JsValue::as_object) {
                    methods.push((js_name, fn_obj));
                }
            }
        }
    }
    if !methods.is_empty() {
        out.push((owner.clone(), methods));
    }
}

/// Builds a compact per-function guard snapshot containing only the top-level pure globals and
/// `Math.*` / `Number.*` method groups actually referenced by the plan (including transitive
/// sibling dependencies).
pub(super) fn filter_snapshot_for_globals(
    full: &PureGlobalsSnapshot,
    used_pure_globals: &[String],
    bundle_src: &str,
) -> PureGlobalsSnapshot {
    let used_keys: Vec<JsString> =
        used_pure_globals.iter().map(|g| JsString::from(g.as_str())).collect();
    let globals: Vec<(JsString, JsObject)> =
        full.0.iter().filter(|(k, _)| used_keys.contains(k)).cloned().collect();
    let math_key = JsString::from(GLOBAL_MATH);
    let number_key = JsString::from(GLOBAL_NUMBER);
    let uses_math = used_pure_globals.iter().any(|g| g == GLOBAL_MATH);
    let uses_number = used_pure_globals.iter().any(|g| g == GLOBAL_NUMBER);
    let math_obj = full.0.iter().find(|(k, _)| k == &math_key).map(|(_, o)| o);
    let number_obj = full.0.iter().find(|(k, _)| k == &number_key).map(|(_, o)| o);
    let has_escapes = bundle_src.contains('\\');
    let arr_proto_obj = full.4.get(1).map(|(p, _, _, _)| p);
    let mut members = Vec::new();
    for (owner, methods) in &full.1 {
        let keep_owner = (uses_math && math_obj.is_some_and(|m| JsObject::equals(owner, m)))
            || (uses_number && number_obj.is_some_and(|n| JsObject::equals(owner, n)))
            || arr_proto_obj.is_some_and(|ap| JsObject::equals(owner, ap));
        if keep_owner {
            let filtered: Vec<(JsString, JsObject)> = methods
                .iter()
                .filter(|(k, _)| {
                    has_escapes
                        || k.to_std_string_lossy().is_empty()
                        || bundle_src.contains(k.to_std_string_lossy().as_str())
                })
                .cloned()
                .collect();
            if !filtered.is_empty() {
                members.push((owner.clone(), filtered));
            }
        }
    }
    let always_check_ta_len = used_pure_globals.iter().any(|g| is_typed_array_global_name(g));
    (globals, members, full.2.clone(), always_check_ta_len, full.4.clone())
}

/// Verifies without executing JS getters that every guarded global, intrinsic method, and (when
/// `check_ta_len` or the snapshot flag requires it) the `%TypedArray%.prototype.length` getter
/// still point to their original intrinsic identities.
pub(super) fn pure_globals_intact(
    snapshot: &PureGlobalsSnapshot,
    check_ta_len: bool,
    context: &Context,
) -> bool {
    if !snapshot.0.is_empty() {
        let global = context.global_object();
        let borrowed = global.borrow();
        let props = borrowed.properties();
        for (name, expected_obj) in &snapshot.0 {
            let key = PropertyKey::from(name.clone());
            let Some(desc) = props.get(&key) else {
                return false;
            };
            if !desc.is_data_descriptor() {
                return false;
            }
            let Some(cur_obj) = desc.value().and_then(JsValue::as_object) else {
                return false;
            };
            if !JsObject::equals(&cur_obj, expected_obj) {
                return false;
            }
        }
    }
    for (owner, methods) in &snapshot.1 {
        let borrowed = owner.borrow();
        let props = borrowed.properties();
        for (name, expected_fn) in methods {
            let key = PropertyKey::from(name.clone());
            let Some(desc) = props.get(&key) else {
                return false;
            };
            if !desc.is_data_descriptor() {
                return false;
            }
            let Some(cur_obj) = desc.value().and_then(JsValue::as_object) else {
                return false;
            };
            if !JsObject::equals(&cur_obj, expected_fn) {
                return false;
            }
        }
    }
    if snapshot.3 || check_ta_len {
        if let Some(ref expected_getter) = snapshot.2 {
            let ta_proto = context.intrinsics().constructors().typed_array().prototype();
            let borrowed = ta_proto.borrow();
            let Some(desc) = borrowed.properties().get(&PropertyKey::from(js_string!("length")))
            else {
                return false;
            };
            let Some(cur_getter) = desc.get().and_then(JsValue::as_object) else {
                return false;
            };
            if !JsObject::equals(&cur_getter, expected_getter) {
                return false;
            }
        }
    }
    for (proto, expected_shape, expected_keys, expected_total_keys) in &snapshot.4 {
        if !proto_guard_intact(proto, expected_shape, expected_keys, *expected_total_keys) {
            return false;
        }
    }
    true
}

fn collect_binding_syms_local(binding: &Binding, out: &mut Vec<Sym>) {
    match binding {
        Binding::Identifier(id) => out.push(id.sym()),
        Binding::Pattern(pat) => collect_pattern_syms_local(pat, out),
    }
}

fn collect_pattern_syms_local(pat: &Pattern, out: &mut Vec<Sym>) {
    match pat {
        Pattern::Array(arr) => {
            for elem in arr.bindings() {
                match elem {
                    ArrayPatternElement::SingleName { ident, .. }
                    | ArrayPatternElement::SingleNameRest { ident } => out.push(ident.sym()),
                    ArrayPatternElement::Pattern { pattern, .. }
                    | ArrayPatternElement::PatternRest { pattern } => {
                        collect_pattern_syms_local(pattern, out);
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
                        collect_pattern_syms_local(pattern, out);
                    }
                    _ => {}
                }
            }
        }
    }
}

/// Scans top-level script statements (outside nested callables, while respecting block-scoped
/// `let`/`const` bindings) for mutations targeting globals or existing functions (`f = ...`,
/// `Math = ...`, `Math.abs = ...`, `globalThis.Int32Array = ...`, `[f] = ...`, `f++`, `delete ...`).
pub(super) fn collect_top_level_mutations(
    script: &Script,
    interner: &Interner,
    out: &mut HashSet<String>,
) {
    let mut scanner = TopLevelTaintScanner { interner, block_scopes: Vec::new(), tainted: out };
    for item in script.statements().statements() {
        let _ = scanner.visit_statement_list_item(item);
    }
}

struct TopLevelTaintScanner<'a> {
    interner: &'a Interner,
    block_scopes: Vec<HashSet<Sym>>,
    tainted: &'a mut HashSet<String>,
}

impl TopLevelTaintScanner<'_> {
    fn is_block_bound(&self, sym: Sym) -> bool {
        self.block_scopes.iter().rev().any(|s| s.contains(&sym))
    }

    fn taint_sym_if_global(&mut self, sym: Sym) {
        if self.is_block_bound(sym) {
            return;
        }
        if let Some(name) = self.interner.resolve(sym).and_then(|r| r.utf8()) {
            self.tainted.insert(name.to_string());
        }
    }

    fn taint_access_chain(&mut self, expr: &Expression, field: Option<&PropertyAccessField>) {
        let mut root = expr;
        while let Expression::Parenthesized(p) = root {
            root = p.expression();
        }
        match root {
            Expression::Identifier(id) => {
                if self.is_block_bound(id.sym()) {
                    return;
                }
                if let Some(name) = self.interner.resolve(id.sym()).and_then(|r| r.utf8()) {
                    self.tainted.insert(name.to_string());
                    if name == GLOBAL_THIS_NAME {
                        if let Some(prop) = field.and_then(|f| self.extract_static_field_name(f)) {
                            self.tainted.insert(prop);
                        }
                    }
                }
            }
            Expression::PropertyAccess(PropertyAccess::Simple(inner)) => {
                self.taint_access_chain(inner.target(), Some(inner.field()));
            }
            _ => {}
        }
    }

    fn extract_static_field_name(&self, field: &PropertyAccessField) -> Option<String> {
        match field {
            PropertyAccessField::Const(ident) => {
                self.interner.resolve(ident.sym()).and_then(|r| r.utf8()).map(str::to_string)
            }
            PropertyAccessField::Expr(expr) => {
                if let Expression::Literal(lit) = &**expr {
                    if let LiteralKind::String(sym) = lit.kind() {
                        return self
                            .interner
                            .resolve(*sym)
                            .and_then(|r| r.utf8())
                            .map(str::to_string);
                    }
                }
                None
            }
        }
    }

    fn taint_pattern_targets(&mut self, pat: &Pattern) {
        match pat {
            Pattern::Array(arr) => {
                for elem in arr.bindings() {
                    match elem {
                        ArrayPatternElement::SingleName { ident, .. }
                        | ArrayPatternElement::SingleNameRest { ident } => {
                            self.taint_sym_if_global(ident.sym());
                        }
                        ArrayPatternElement::PropertyAccess {
                            access: PropertyAccess::Simple(s),
                            ..
                        }
                        | ArrayPatternElement::PropertyAccessRest {
                            access: PropertyAccess::Simple(s),
                        } => self.taint_access_chain(s.target(), Some(s.field())),
                        ArrayPatternElement::Pattern { pattern, .. }
                        | ArrayPatternElement::PatternRest { pattern } => {
                            self.taint_pattern_targets(pattern);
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
                            self.taint_sym_if_global(ident.sym());
                        }
                        ObjectPatternElement::AssignmentPropertyAccess {
                            access: PropertyAccess::Simple(s),
                            ..
                        }
                        | ObjectPatternElement::AssignmentRestPropertyAccess {
                            access: PropertyAccess::Simple(s),
                            ..
                        } => self.taint_access_chain(s.target(), Some(s.field())),
                        ObjectPatternElement::Pattern { pattern, .. } => {
                            self.taint_pattern_targets(pattern);
                        }
                        _ => {}
                    }
                }
            }
        }
    }
}

impl<'ast> Visitor<'ast> for TopLevelTaintScanner<'_> {
    type BreakTy = ();

    fn visit_block(&mut self, node: &'ast Block) -> ControlFlow<Self::BreakTy> {
        let mut frame = HashSet::new();
        for item in node.statement_list().statements() {
            if let boa_ast::StatementListItem::Declaration(d) = item {
                match &**d {
                    Declaration::Lexical(lex) => {
                        let mut syms = Vec::new();
                        for v in lex.variable_list().as_ref() {
                            collect_binding_syms_local(v.binding(), &mut syms);
                        }
                        frame.extend(syms);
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
        self.block_scopes.push(frame);
        let res = node.visit_with(self);
        self.block_scopes.pop();
        res
    }

    fn visit_for_loop(&mut self, node: &'ast ForLoop) -> ControlFlow<Self::BreakTy> {
        let mut frame = HashSet::new();
        if let Some(ForLoopInitializer::Lexical(lex)) = node.init() {
            let mut syms = Vec::new();
            for v in lex.declaration().variable_list().as_ref() {
                collect_binding_syms_local(v.binding(), &mut syms);
            }
            frame.extend(syms);
        }
        self.block_scopes.push(frame);
        let res = node.visit_with(self);
        self.block_scopes.pop();
        res
    }

    fn visit_lexical_declaration(
        &mut self,
        node: &'ast LexicalDeclaration,
    ) -> ControlFlow<Self::BreakTy> {
        for v in node.variable_list().as_ref() {
            if let Some(init) = v.init() {
                let _ = self.visit_expression(init);
            }
        }
        ControlFlow::Continue(())
    }

    fn visit_expression(&mut self, node: &'ast Expression) -> ControlFlow<Self::BreakTy> {
        match node {
            Expression::Assign(assign) => {
                match assign.lhs() {
                    AssignTarget::Identifier(id) => self.taint_sym_if_global(id.sym()),
                    AssignTarget::Access(PropertyAccess::Simple(s)) => {
                        self.taint_access_chain(s.target(), Some(s.field()));
                    }
                    AssignTarget::Pattern(pat) => self.taint_pattern_targets(pat),
                    AssignTarget::Access(_) => {}
                }
                assign.visit_with(self)
            }
            Expression::Update(upd) => {
                match upd.target() {
                    UpdateTarget::Identifier(id) => self.taint_sym_if_global(id.sym()),
                    UpdateTarget::PropertyAccess(PropertyAccess::Simple(s)) => {
                        self.taint_access_chain(s.target(), Some(s.field()));
                    }
                    UpdateTarget::PropertyAccess(_) => {}
                }
                upd.visit_with(self)
            }
            Expression::Unary(u) if u.op() == UnaryOp::Delete => {
                if let Expression::PropertyAccess(PropertyAccess::Simple(s)) = u.target() {
                    self.taint_access_chain(s.target(), Some(s.field()));
                }
                u.visit_with(self)
            }
            _ => node.visit_with(self),
        }
    }

    // Do not descend into callable/class bodies: their local bindings do not represent
    // top-level declarations, and any runtime global mutation inside them is caught by
    // `pure_globals_intact` and `siblings_intact`.
    fn visit_function_declaration(
        &mut self,
        _node: &'ast FunctionDeclaration,
    ) -> ControlFlow<Self::BreakTy> {
        ControlFlow::Continue(())
    }
    fn visit_function_expression(
        &mut self,
        _node: &'ast FunctionExpression,
    ) -> ControlFlow<Self::BreakTy> {
        ControlFlow::Continue(())
    }
    fn visit_arrow_function(&mut self, _node: &'ast ArrowFunction) -> ControlFlow<Self::BreakTy> {
        ControlFlow::Continue(())
    }
    fn visit_async_arrow_function(
        &mut self,
        _node: &'ast AsyncArrowFunction,
    ) -> ControlFlow<Self::BreakTy> {
        ControlFlow::Continue(())
    }
    fn visit_generator_declaration(
        &mut self,
        _node: &'ast GeneratorDeclaration,
    ) -> ControlFlow<Self::BreakTy> {
        ControlFlow::Continue(())
    }
    fn visit_generator_expression(
        &mut self,
        _node: &'ast GeneratorExpression,
    ) -> ControlFlow<Self::BreakTy> {
        ControlFlow::Continue(())
    }
    fn visit_async_function_declaration(
        &mut self,
        _node: &'ast AsyncFunctionDeclaration,
    ) -> ControlFlow<Self::BreakTy> {
        ControlFlow::Continue(())
    }
    fn visit_async_function_expression(
        &mut self,
        _node: &'ast AsyncFunctionExpression,
    ) -> ControlFlow<Self::BreakTy> {
        ControlFlow::Continue(())
    }
    fn visit_async_generator_declaration(
        &mut self,
        _node: &'ast AsyncGeneratorDeclaration,
    ) -> ControlFlow<Self::BreakTy> {
        ControlFlow::Continue(())
    }
    fn visit_async_generator_expression(
        &mut self,
        _node: &'ast AsyncGeneratorExpression,
    ) -> ControlFlow<Self::BreakTy> {
        ControlFlow::Continue(())
    }
    fn visit_class_declaration(
        &mut self,
        _node: &'ast ClassDeclaration,
    ) -> ControlFlow<Self::BreakTy> {
        ControlFlow::Continue(())
    }
    fn visit_class_expression(
        &mut self,
        _node: &'ast ClassExpression,
    ) -> ControlFlow<Self::BreakTy> {
        ControlFlow::Continue(())
    }
}
