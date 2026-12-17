use super::*;

impl JsExpr {
    /// Render expression to JavaScript string.
    pub fn to_js_script(&self) -> String {
        if let Some(s) = self.render_core_expr() {
            return s;
        }
        if let Some(s) = self.render_callable_or_regex_expr() {
            return s;
        }
        self.render_meta_or_buffer_expr()
    }

    fn render_core_expr(&self) -> Option<String> {
        let s = match self {
            Self::Literal(lit) => lit.to_js_script(),
            Self::Identifier(id) => id.clone(),
            Self::Binary { op, left, right } => {
                format!("({} {} {})", left.to_js_script(), op.symbol(), right.to_js_script())
            }
            Self::Unary { op, expr } => format!("({}{})", op.symbol(), expr.to_js_script()),
            Self::Update { op, target } => match op {
                UpdateOp::IncrementPre => format!("(++{target})"),
                UpdateOp::IncrementPost => format!("({target}++)"),
                UpdateOp::DecrementPre => format!("(--{target})"),
                UpdateOp::DecrementPost => format!("({target}--)"),
            },
            Self::Assignment { target, value } => format!("({target} = {})", value.to_js_script()),
            Self::PropertyAccess { object, property } => {
                format!("{}.{property}", object.to_js_script())
            }
            Self::ComputedAccess { object, key } => {
                format!("{}[{}]", object.to_js_script(), key.to_js_script())
            }
            Self::ArrayLiteral { elements } => {
                let mut s = String::from("[");
                for (i, elem) in elements.iter().enumerate() {
                    if i > 0 {
                        if matches!(elem, ArrayElement::Hole) {
                            s.push(',');
                        } else {
                            s.push_str(", ");
                        }
                    }
                    s.push_str(&elem.to_js_script());
                }
                s.push(']');
                s
            }
            Self::ObjectLiteral { properties } => {
                if properties.is_empty() {
                    "{}".to_string()
                } else {
                    let props =
                        properties.iter().map(|p| p.to_js_script(0)).collect::<Vec<_>>().join(", ");
                    format!("{{ {props} }}")
                }
            }
            Self::ObjectCreate { proto, properties } => {
                if properties.is_empty() {
                    format!("Object.create({})", proto.to_js_script())
                } else {
                    let props =
                        properties.iter().map(|p| p.to_js_script(0)).collect::<Vec<_>>().join(", ");
                    format!("Object.create({}, {{ {props} }})", proto.to_js_script())
                }
            }
            Self::TypedArrayCreation { kind, size_or_buf } => {
                format!("new {}({})", kind.name(), size_or_buf.to_js_script())
            }
            Self::TypedArrayAccess { array_var, index, value, .. } => {
                if let Some(val) = value {
                    format!("({array_var}[{}] = {})", index.to_js_script(), val.to_js_script())
                } else {
                    format!("{array_var}[{}]", index.to_js_script())
                }
            }
            _ => return None,
        };
        Some(s)
    }

    fn render_callable_or_regex_expr(&self) -> Option<String> {
        let s = match self {
            Self::ArrayCallbackCall {
                array_expr,
                callback_kind,
                callback_params,
                callback_body,
            } => {
                let params = callback_params.join(", ");
                let mut body_str = String::new();
                for stmt in callback_body {
                    body_str.push_str(&stmt.to_js_script(0));
                    body_str.push(' ');
                }
                format!(
                    "{}.{}(({params}) => {{ {body_str}}})",
                    array_expr.to_js_script(),
                    callback_kind.name()
                )
            }
            Self::StringOperation { op, target, args } => {
                let arg_str = args.iter().map(|a| a.to_js_script()).collect::<Vec<_>>().join(", ");
                let method_name = match op {
                    StringOp::CharAt => "charAt",
                    StringOp::Slice => "slice",
                    StringOp::IndexOf => "indexOf",
                    StringOp::CharCodeAt => "charCodeAt",
                    StringOp::Substring => "substring",
                    StringOp::Concat => "concat",
                };
                format!("{}.{method_name}({arg_str})", target.to_js_script())
            }
            Self::RopeStringConcat { parts } => {
                if parts.is_empty() {
                    "\"\"".to_string()
                } else {
                    let joined =
                        parts.iter().map(|p| p.to_js_script()).collect::<Vec<_>>().join(" + ");
                    format!("({joined})")
                }
            }
            Self::FunctionCall { callee, args } => {
                let arg_str = args.iter().map(|a| a.to_js_script()).collect::<Vec<_>>().join(", ");
                format!("{}({arg_str})", callee.to_js_script())
            }
            Self::NewCall { callee, args } => {
                let arg_str = args.iter().map(|a| a.to_js_script()).collect::<Vec<_>>().join(", ");
                format!("new {}({arg_str})", callee.to_js_script())
            }
            Self::ArrowFunction { params, body } => {
                let plist = params.join(", ");
                match body {
                    JsArrowBody::Expr(e) => format!("(({plist}) => {})", e.to_js_script()),
                    JsArrowBody::Block(stmts) => {
                        let mut body_str = String::new();
                        for stmt in stmts {
                            body_str.push_str(&stmt.to_js_script(0));
                            body_str.push(' ');
                        }
                        format!("(({plist}) => {{ {body_str}}})")
                    }
                }
            }
            Self::Ternary { condition, then_expr, else_expr } => format!(
                "({} ? {} : {})",
                condition.to_js_script(),
                then_expr.to_js_script(),
                else_expr.to_js_script()
            ),
            Self::BigIntOp(op) => Self::render_bigint_op(op),
            Self::RegExpOp(op) => Self::render_regexp_op(op),
            _ => return None,
        };
        Some(s)
    }

    fn render_bigint_op(op: &BigIntOpKind) -> String {
        match op {
            BigIntOpKind::AsIntN { bits, expr } => {
                format!("BigInt.asIntN({bits}, {})", expr.to_js_script())
            }
            BigIntOpKind::AsUintN { bits, expr } => {
                format!("BigInt.asUintN({bits}, {})", expr.to_js_script())
            }
            BigIntOpKind::Coercion(expr) => format!("BigInt({})", expr.to_js_script()),
            BigIntOpKind::MixedArithmetic { op, left, right } => {
                format!("({} {} {})", left.to_js_script(), op.symbol(), right.to_js_script())
            }
        }
    }

    fn render_regexp_op(op: &RegExpOp) -> String {
        match op {
            RegExpOp::Match { target, regex } => {
                format!("{}.match({})", target.to_js_script(), regex.to_js_script())
            }
            RegExpOp::Split { target, regex_or_sep } => {
                format!("{}.split({})", target.to_js_script(), regex_or_sep.to_js_script())
            }
            RegExpOp::Replace { target, regex_or_sub, replacement } => format!(
                "{}.replace({}, {})",
                target.to_js_script(),
                regex_or_sub.to_js_script(),
                replacement.to_js_script()
            ),
            RegExpOp::ReplaceWithCallback { target, regex, params, body } => {
                let plist = params.join(", ");
                let mut b_str = String::new();
                for stmt in body {
                    b_str.push_str(&stmt.to_js_script(0));
                    b_str.push(' ');
                }
                format!(
                    "{}.replace({}, ({plist}) => {{ {b_str}}})",
                    target.to_js_script(),
                    regex.to_js_script()
                )
            }
            RegExpOp::Constructor { pattern, flags } => {
                if let Some(fl) = flags {
                    format!("new RegExp({}, {})", pattern.to_js_script(), fl.to_js_script())
                } else {
                    format!("new RegExp({})", pattern.to_js_script())
                }
            }
        }
    }

    fn render_reflect_op(op: &ReflectOpKind) -> String {
        match op {
            ReflectOpKind::Get { target, key } => {
                format!("Reflect.get({}, {})", target.to_js_script(), key.to_js_script())
            }
            ReflectOpKind::Set { target, key, value } => format!(
                "Reflect.set({}, {}, {})",
                target.to_js_script(),
                key.to_js_script(),
                value.to_js_script()
            ),
            ReflectOpKind::Has { target, key } => {
                format!("Reflect.has({}, {})", target.to_js_script(), key.to_js_script())
            }
            ReflectOpKind::DeleteProperty { target, key } => {
                format!("Reflect.deleteProperty({}, {})", target.to_js_script(), key.to_js_script())
            }
            ReflectOpKind::Apply { target, this_arg, args } => format!(
                "Reflect.apply({}, {}, {})",
                target.to_js_script(),
                this_arg.to_js_script(),
                args.to_js_script()
            ),
            ReflectOpKind::Construct { target, args } => {
                format!("Reflect.construct({}, {})", target.to_js_script(), args.to_js_script())
            }
            ReflectOpKind::OwnKeys { target } => {
                format!("Reflect.ownKeys({})", target.to_js_script())
            }
        }
    }

    fn render_meta_or_buffer_expr(&self) -> String {
        if let Some(s) = self.render_meta_symbol_expr() {
            return s;
        }
        self.render_generator_or_buffer_expr()
    }

    fn render_meta_symbol_expr(&self) -> Option<String> {
        let s = match self {
            Self::ProxyCreation { target, handler_properties } => {
                let props = handler_properties
                    .iter()
                    .map(|p| p.to_js_script(0))
                    .collect::<Vec<_>>()
                    .join(", ");
                format!("new Proxy({}, {{ {props} }})", target.to_js_script())
            }
            Self::ReflectCall(op) => Self::render_reflect_op(op),
            Self::CollectionCreation { kind, initial_entries } => {
                if initial_entries.is_empty() {
                    format!("new {}()", kind.name())
                } else {
                    let entries = initial_entries
                        .iter()
                        .map(|e| e.to_js_script())
                        .collect::<Vec<_>>()
                        .join(", ");
                    format!("new {}([{}])", kind.name(), entries)
                }
            }
            Self::CollectionCall { collection_var, method, args } => {
                let arg_str = args.iter().map(|a| a.to_js_script()).collect::<Vec<_>>().join(", ");
                format!("{collection_var}.{method}({arg_str})")
            }
            Self::SymbolCreation { description } => {
                if let Some(desc) = description {
                    format!("Symbol(\"{desc}\")")
                } else {
                    "Symbol()".to_string()
                }
            }
            Self::SymbolFor { key } => format!("Symbol.for(\"{key}\")"),
            Self::SymbolKeyFor { symbol_expr } => {
                format!("Symbol.keyFor({})", symbol_expr.to_js_script())
            }
            Self::WellKnownSymbol(ws) => ws.js_name().to_string(),
            Self::ObjectDefineProperty { object, property, descriptor } => format!(
                "Object.defineProperty({}, {}, {})",
                object.to_js_script(),
                property.to_js_script(),
                descriptor.to_js_script()
            ),
            Self::ObjectDefineProperties { object, descriptors_obj } => format!(
                "Object.defineProperties({}, {})",
                object.to_js_script(),
                descriptors_obj.to_js_script()
            ),
            Self::ObjectMetaCall { op, target, property } => {
                let m_name = match op {
                    ObjectMetaOp::Freeze => "freeze",
                    ObjectMetaOp::Seal => "seal",
                    ObjectMetaOp::PreventExtensions => "preventExtensions",
                    ObjectMetaOp::GetOwnPropertyDescriptor => "getOwnPropertyDescriptor",
                };
                if let Some(p) = property {
                    format!("Object.{m_name}({}, {})", target.to_js_script(), p.to_js_script())
                } else {
                    format!("Object.{m_name}({})", target.to_js_script())
                }
            }
            _ => return None,
        };
        Some(s)
    }

    fn render_generator_or_buffer_expr(&self) -> String {
        match self {
            Self::Yield { expr, delegate } => {
                let star = if *delegate { "*" } else { "" };
                if let Some(e) = expr {
                    format!("(yield{star} {})", e.to_js_script())
                } else {
                    format!("(yield{star})")
                }
            }
            Self::Await(expr) => format!("(await {})", expr.to_js_script()),
            Self::GeneratorMethodCall { generator_var, method, arg } => {
                if let Some(a) = arg {
                    format!("{generator_var}.{method}({})", a.to_js_script())
                } else {
                    format!("{generator_var}.{method}()")
                }
            }
            Self::ArrayBufferSlice { buffer, start, end } => {
                if let Some(e) = end {
                    format!(
                        "{}.slice({}, {})",
                        buffer.to_js_script(),
                        start.to_js_script(),
                        e.to_js_script()
                    )
                } else {
                    format!("{}.slice({})", buffer.to_js_script(), start.to_js_script())
                }
            }
            Self::DataViewCreation { buffer, byte_offset, byte_length } => {
                match (byte_offset, byte_length) {
                    (Some(off), Some(len)) => format!(
                        "new DataView({}, {}, {})",
                        buffer.to_js_script(),
                        off.to_js_script(),
                        len.to_js_script()
                    ),
                    (Some(off), None) => {
                        format!("new DataView({}, {})", buffer.to_js_script(), off.to_js_script())
                    }
                    _ => format!("new DataView({})", buffer.to_js_script()),
                }
            }
            Self::DataViewCall { view_var, method, offset, value, little_endian } => {
                let m_name = method.name();
                let le_str = little_endian.map(|le| format!(", {le}")).unwrap_or_default();
                if let Some(val) = value {
                    format!(
                        "{view_var}.{m_name}({}, {}{le_str})",
                        offset.to_js_script(),
                        val.to_js_script()
                    )
                } else {
                    format!("{view_var}.{m_name}({}{le_str})", offset.to_js_script())
                }
            }
            Self::TypedArrayWithOffsetCreation { kind, buffer, byte_offset, length } => {
                if let Some(len) = length {
                    format!(
                        "new {}({}, {}, {})",
                        kind.name(),
                        buffer.to_js_script(),
                        byte_offset.to_js_script(),
                        len.to_js_script()
                    )
                } else {
                    format!(
                        "new {}({}, {})",
                        kind.name(),
                        buffer.to_js_script(),
                        byte_offset.to_js_script()
                    )
                }
            }
            _ => unreachable!(),
        }
    }
}

/// JavaScript Statement AST Nodes.
#[derive(Debug, Clone, PartialEq)]
pub enum JsStmt {
    VarDeclaration {
        name: String,
        init: Option<JsExpr>,
        is_const: bool,
        is_let: bool,
    },
    Expression(JsExpr),
    Block(Vec<JsStmt>),
    If {
        condition: JsExpr,
        then_branch: Vec<JsStmt>,
        else_branch: Option<Vec<JsStmt>>,
    },
    ForLoop {
        init: Option<Box<JsStmt>>,
        condition: Option<JsExpr>,
        update: Option<JsExpr>,
        body: Vec<JsStmt>,
    },
    ForInLoop {
        var_name: String,
        target: JsExpr,
        body: Vec<JsStmt>,
    },
    ForOfLoop {
        var_name: String,
        target: JsExpr,
        body: Vec<JsStmt>,
    },
    WhileLoop {
        condition: JsExpr,
        body: Vec<JsStmt>,
    },
    DoWhileLoop {
        body: Vec<JsStmt>,
        condition: JsExpr,
    },
    Switch {
        discriminant: JsExpr,
        cases: Vec<JsSwitchCase>,
        default_case: Option<Vec<JsStmt>>,
    },
    TryCatchFinally {
        try_block: Vec<JsStmt>,
        catch_param: Option<String>,
        catch_block: Option<Vec<JsStmt>>,
        finally_block: Option<Vec<JsStmt>>,
    },
    Throw(JsExpr),
    Return(Option<JsExpr>),
    Break(Option<String>),
    Continue(Option<String>),
    FunctionDecl {
        name: String,
        params: Vec<String>,
        body: Vec<JsStmt>,
    },
    AsyncGeneratorDecl {
        name: String,
        params: Vec<String>,
        body: Vec<JsStmt>,
    },
    GeneratorDecl {
        name: String,
        params: Vec<String>,
        body: Vec<JsStmt>,
    },
    RawSource(String),
}

#[derive(Debug, Clone, PartialEq)]
pub struct JsSwitchCase {
    pub test: JsExpr,
    pub body: Vec<JsStmt>,
}

impl JsStmt {
    /// Render statement to JavaScript string.
    pub fn to_js_script(&self, indent: usize) -> String {
        let pad = " ".repeat(indent);
        if let Some(s) = self.render_simple_or_branch_stmt(&pad, indent) {
            return s;
        }
        if let Some(s) = self.render_loop_or_switch_stmt(&pad, indent) {
            return s;
        }
        self.render_exception_or_decl_stmt(&pad, indent)
    }

    fn render_simple_or_branch_stmt(&self, pad: &str, indent: usize) -> Option<String> {
        let s = match self {
            JsStmt::RawSource(src) => format!("{pad}{src}\n"),
            Self::VarDeclaration { name, init, is_const, is_let } => {
                let kw = if *is_const {
                    "const"
                } else if *is_let {
                    "let"
                } else {
                    "var"
                };
                if let Some(i) = init {
                    format!("{pad}{kw} {name} = {};", i.to_js_script())
                } else {
                    format!("{pad}{kw} {name};")
                }
            }
            Self::Expression(e) => {
                let s = e.to_js_script();
                let trimmed = s.trim_start();
                if trimmed.starts_with('{')
                    || trimmed.starts_with("function")
                    || trimmed.starts_with("class")
                {
                    format!("{pad}({s});")
                } else {
                    format!("{pad}{s};")
                }
            }
            Self::Block(stmts) => {
                let mut s = format!("{pad}{{\n");
                for stmt in stmts {
                    s.push_str(&stmt.to_js_script(indent + 2));
                    s.push('\n');
                }
                s.push_str(&format!("{pad}}}"));
                s
            }
            Self::If { condition, then_branch, else_branch } => {
                let mut s = format!("{pad}if ({}) {{\n", condition.to_js_script());
                for stmt in then_branch {
                    s.push_str(&stmt.to_js_script(indent + 2));
                    s.push('\n');
                }
                if let Some(else_stmts) = else_branch {
                    s.push_str(&format!("{pad}}} else {{\n"));
                    for stmt in else_stmts {
                        s.push_str(&stmt.to_js_script(indent + 2));
                        s.push('\n');
                    }
                }
                s.push_str(&format!("{pad}}}"));
                s
            }
            _ => return None,
        };
        Some(s)
    }

    fn render_switch_stmt(
        pad: &str,
        indent: usize,
        discriminant: &JsExpr,
        cases: &[JsSwitchCase],
        default_case: Option<&Vec<JsStmt>>,
    ) -> String {
        let mut s = format!("{pad}switch ({}) {{\n", discriminant.to_js_script());
        for case in cases {
            s.push_str(&format!("{pad}  case {}:\n", case.test.to_js_script()));
            for stmt in &case.body {
                s.push_str(&stmt.to_js_script(indent + 4));
                s.push('\n');
            }
            s.push_str(&format!("{pad}    break;\n"));
        }
        if let Some(def_body) = default_case {
            s.push_str(&format!("{pad}  default:\n"));
            for stmt in def_body {
                s.push_str(&stmt.to_js_script(indent + 4));
                s.push('\n');
            }
        }
        s.push_str(&format!("{pad}}}"));
        s
    }

    fn render_loop_or_switch_stmt(&self, pad: &str, indent: usize) -> Option<String> {
        let s = match self {
            Self::ForLoop { init, condition, update, body } => {
                let init_str = if let Some(i) = init {
                    let mut s = i.to_js_script(0);
                    if s.ends_with(';') {
                        s.pop();
                    }
                    s
                } else {
                    String::new()
                };
                let cond_str = condition.as_ref().map(|c| c.to_js_script()).unwrap_or_default();
                let up_str = update.as_ref().map(|u| u.to_js_script()).unwrap_or_default();
                let mut s = format!("{pad}for ({init_str}; {cond_str}; {up_str}) {{\n");
                for stmt in body {
                    s.push_str(&stmt.to_js_script(indent + 2));
                    s.push('\n');
                }
                s.push_str(&format!("{pad}}}"));
                s
            }
            Self::ForInLoop { var_name, target, body } => {
                let mut s = format!("{pad}for (let {var_name} in {}) {{\n", target.to_js_script());
                for stmt in body {
                    s.push_str(&stmt.to_js_script(indent + 2));
                    s.push('\n');
                }
                s.push_str(&format!("{pad}}}"));
                s
            }
            Self::ForOfLoop { var_name, target, body } => {
                let mut s = format!("{pad}for (let {var_name} of {}) {{\n", target.to_js_script());
                for stmt in body {
                    s.push_str(&stmt.to_js_script(indent + 2));
                    s.push('\n');
                }
                s.push_str(&format!("{pad}}}"));
                s
            }
            Self::WhileLoop { condition, body } => {
                let mut s = format!("{pad}while ({}) {{\n", condition.to_js_script());
                for stmt in body {
                    s.push_str(&stmt.to_js_script(indent + 2));
                    s.push('\n');
                }
                s.push_str(&format!("{pad}}}"));
                s
            }
            Self::DoWhileLoop { body, condition } => {
                let mut s = format!("{pad}do {{\n");
                for stmt in body {
                    s.push_str(&stmt.to_js_script(indent + 2));
                    s.push('\n');
                }
                s.push_str(&format!("{pad}}} while ({});", condition.to_js_script()));
                s
            }
            Self::Switch { discriminant, cases, default_case } => {
                Self::render_switch_stmt(pad, indent, discriminant, cases, default_case.as_ref())
            }
            _ => return None,
        };
        Some(s)
    }

    fn render_exception_or_decl_stmt(&self, pad: &str, indent: usize) -> String {
        match self {
            Self::TryCatchFinally { try_block, catch_param, catch_block, finally_block } => {
                let mut s = format!("{pad}try {{\n");
                for stmt in try_block {
                    s.push_str(&stmt.to_js_script(indent + 2));
                    s.push('\n');
                }
                s.push_str(&format!("{pad}}}"));
                if let Some(param) = catch_param {
                    s.push_str(&format!(" catch ({param}) {{\n"));
                    if let Some(c_stmts) = catch_block {
                        for stmt in c_stmts {
                            s.push_str(&stmt.to_js_script(indent + 2));
                            s.push('\n');
                        }
                    }
                    s.push_str(&format!("{pad}}}"));
                }
                if let Some(f_stmts) = finally_block {
                    s.push_str(" finally {\n");
                    for stmt in f_stmts {
                        s.push_str(&stmt.to_js_script(indent + 2));
                        s.push('\n');
                    }
                    s.push_str(&format!("{pad}}}"));
                }
                s
            }
            Self::Throw(e) => format!("{pad}throw {};", e.to_js_script()),
            Self::Return(e) => {
                if let Some(expr) = e {
                    format!("{pad}return {};", expr.to_js_script())
                } else {
                    format!("{pad}return;")
                }
            }
            Self::Break(lbl) => {
                if let Some(l) = lbl {
                    format!("{pad}break {l};")
                } else {
                    format!("{pad}break;")
                }
            }
            Self::Continue(lbl) => {
                if let Some(l) = lbl {
                    format!("{pad}continue {l};")
                } else {
                    format!("{pad}continue;")
                }
            }
            Self::FunctionDecl { name, params, body } => {
                let plist = params.join(", ");
                let mut s = format!("{pad}function {name}({plist}) {{\n");
                for stmt in body {
                    s.push_str(&stmt.to_js_script(indent + 2));
                    s.push('\n');
                }
                s.push_str(&format!("{pad}}}"));
                s
            }
            Self::AsyncGeneratorDecl { name, params, body } => {
                let plist = params.join(", ");
                let mut s = format!("{pad}async function* {name}({plist}) {{\n");
                for stmt in body {
                    s.push_str(&stmt.to_js_script(indent + 2));
                    s.push('\n');
                }
                s.push_str(&format!("{pad}}}"));
                s
            }
            Self::GeneratorDecl { name, params, body } => {
                let plist = params.join(", ");
                let mut s = format!("{pad}function* {name}({plist}) {{\n");
                for stmt in body {
                    s.push_str(&stmt.to_js_script(indent + 2));
                    s.push('\n');
                }
                s.push_str(&format!("{pad}}}"));
                s
            }
            _ => unreachable!(),
        }
    }
}

/// Top-level JavaScript AST / Script representation.
#[derive(Debug, Clone, PartialEq)]
pub struct JsAst {
    pub statements: Vec<JsStmt>,
}

impl JsAst {
    /// Create new empty AST.
    pub fn new() -> Self {
        Self { statements: Vec::new() }
    }

    /// Render full AST into JavaScript source code.
    pub fn to_js_script(&self) -> String {
        let mut out = String::new();
        for stmt in &self.statements {
            let _ = writeln!(out, "{}", stmt.to_js_script(0));
        }
        out
    }
}

impl Default for JsAst {
    fn default() -> Self {
        Self::new()
    }
}

/// Rich LibAFL-style AST Mutator and Generator.
#[derive(Debug, Clone)]
pub struct AstMutator {
    pub rng: FuzzRng,
    var_counter: usize,
}

impl AstMutator {
    /// Initialize mutator with deterministic seed.
    pub fn new(seed: u64) -> Self {
        Self { rng: FuzzRng::new(seed), var_counter: 0 }
    }

    /// Generate fresh identifier name.
    pub fn next_var_name(&mut self) -> String {
        self.var_counter += 1;
        format!("v_{}", self.var_counter)
    }
}
