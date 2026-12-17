//! Static AST pre-analysis: float-source detection, numeric-literal & return-type inference,
//! and coroutine suspension pre-scans (`boajit::jit::ir_lower::ast_type_analysis`).

use super::*;

impl Lowerer {
    /// Perf-gate ONLY: a conservative recursive scan for an f64 SOURCE in the loop
    /// body / update expression — a fractional/large `Literal::Num`, or a `/` (Div)
    /// or `%` (Mod) operator (the only nodes that introduce an f64 in this subset;
    /// Boa folds integer-valued floats like `0.0` to `Literal::Int`). Returns true
    /// if one MIGHT be present; it NEVER returns false when an f64 source exists —
    /// any expression kind it does not specifically recognize conservatively
    /// returns true. Widening soundness does NOT depend on this; it only decides
    /// whether to run the (more expensive) clone-probe at all.
    pub(super) fn has_any_f64_heap_slot(&self) -> bool {
        self.array_meta.values().any(|m| m.elem_ty == IrType::F64)
            || self.typed_array_meta.values().any(|m| m.elem_ty == IrType::F64)
            || self.dynamic_array_meta.values().any(|m| m.elem_ty == IrType::F64)
            || self.dynamic_typed_array_meta.values().any(|&k| k.ir_elem_ty() == IrType::F64)
            || self.object_meta.values().any(|m| {
                m.elem_ty == IrType::F64
                    || m.slot_types.contains(&IrType::F64)
                    || m.possible_shapes
                        .iter()
                        .any(|ps| ps.elem_ty == IrType::F64 || ps.slot_types.contains(&IrType::F64))
            })
    }

    pub(super) fn body_has_f64_source_with_heap(
        &self,
        body: &Statement,
        final_expr: Option<&Expression>,
    ) -> bool {
        let heap_f64 = self.has_any_f64_heap_slot();
        Self::stmt_has_f64_source_ext(body, heap_f64)
            || final_expr.is_some_and(|e| Self::expr_has_f64_source_ext(e, heap_f64))
    }

    fn stmt_has_f64_source_ext(stmt: &Statement, heap_f64: bool) -> bool {
        match stmt {
            Statement::Expression(expr) => Self::expr_has_f64_source_ext(expr, heap_f64),
            Statement::Var(var_decl) => var_decl
                .0
                .as_ref()
                .iter()
                .any(|v| v.init().is_some_and(|e| Self::expr_has_f64_source_ext(e, heap_f64))),
            Statement::Block(block) => block
                .statement_list()
                .statements()
                .iter()
                .any(|it| Self::item_has_f64_source_ext(it, heap_f64)),
            Statement::ForLoop(for_loop) => {
                for_loop.init().is_some_and(|i| Self::for_init_has_f64_source_ext(i, heap_f64))
                    || for_loop
                        .condition()
                        .is_some_and(|c| Self::expr_has_f64_source_ext(c, heap_f64))
                    || Self::stmt_has_f64_source_ext(for_loop.body(), heap_f64)
                    || for_loop
                        .final_expr()
                        .is_some_and(|f| Self::expr_has_f64_source_ext(f, heap_f64))
            }
            Statement::WhileLoop(while_loop) => {
                Self::expr_has_f64_source_ext(while_loop.condition(), heap_f64)
                    || Self::stmt_has_f64_source_ext(while_loop.body(), heap_f64)
            }
            Statement::If(if_stmt) => {
                Self::expr_has_f64_source_ext(if_stmt.cond(), heap_f64)
                    || Self::stmt_has_f64_source_ext(if_stmt.body(), heap_f64)
                    || if_stmt
                        .else_node()
                        .is_some_and(|e| Self::stmt_has_f64_source_ext(e, heap_f64))
            }
            Statement::DoWhileLoop(dw) => {
                Self::stmt_has_f64_source_ext(dw.body(), heap_f64)
                    || Self::expr_has_f64_source_ext(dw.cond(), heap_f64)
            }
            Statement::Return(ret) => {
                ret.target().is_some_and(|t| Self::expr_has_f64_source_ext(t, heap_f64))
            }
            Statement::Break(_) | Statement::Continue(_) | Statement::Empty => false,
            _ => true,
        }
    }

    pub(super) fn item_has_f64_source(item: &StatementListItem) -> bool {
        Self::item_has_f64_source_ext(item, true)
    }

    fn item_has_f64_source_ext(item: &StatementListItem, heap_f64: bool) -> bool {
        match item {
            StatementListItem::Statement(stmt) => Self::stmt_has_f64_source_ext(stmt, heap_f64),
            StatementListItem::Declaration(decl) if matches!(&**decl, Declaration::Lexical(_)) => {
                let Declaration::Lexical(lex) = &**decl else { unreachable!() };
                Self::lexical_has_f64_source_ext(lex, heap_f64)
            }
            StatementListItem::Declaration(_) => true,
        }
    }

    fn for_init_has_f64_source_ext(init: &ForLoopInitializer, heap_f64: bool) -> bool {
        match init {
            ForLoopInitializer::Var(var_decl) => var_decl
                .0
                .as_ref()
                .iter()
                .any(|v| v.init().is_some_and(|e| Self::expr_has_f64_source_ext(e, heap_f64))),
            ForLoopInitializer::Lexical(lex) => {
                Self::lexical_has_f64_source_ext(lex.declaration(), heap_f64)
            }
            ForLoopInitializer::Expression(expr) => Self::expr_has_f64_source_ext(expr, heap_f64),
        }
    }

    fn lexical_has_f64_source_ext(
        lex: &boa_ast::declaration::LexicalDeclaration,
        heap_f64: bool,
    ) -> bool {
        lex.variable_list()
            .as_ref()
            .iter()
            .any(|v| v.init().is_some_and(|e| Self::expr_has_f64_source_ext(e, heap_f64)))
    }

    fn expr_has_assign(expr: &Expression) -> bool {
        match expr {
            Expression::Assign(_) | Expression::Update(_) => true,
            Expression::Literal(_) | Expression::Identifier(_) => false,
            Expression::Parenthesized(p) => Self::expr_has_assign(p.expression()),
            Expression::Unary(u) => Self::expr_has_assign(u.target()),
            Expression::Binary(b) => {
                Self::expr_has_assign(b.lhs()) || Self::expr_has_assign(b.rhs())
            }
            Expression::PropertyAccess(PropertyAccess::Simple(s)) => {
                Self::expr_has_assign(s.target())
                    || match s.field() {
                        PropertyAccessField::Expr(e) => Self::expr_has_assign(e),
                        PropertyAccessField::Const(_) => false,
                    }
            }
            _ => true,
        }
    }

    /// Recursive [`body_has_f64_source`](Self::body_has_f64_source) helper over an
    /// [`Expression`]. Recognized value-carrying nodes are walked exactly; any
    /// other kind returns true (never early-false). Note an f64 buried only in an
    /// array INDEX cannot promote a carried scalar, so scanning assignment r-values
    /// (not l-value member indices) is complete for this gate's purpose.
    fn expr_has_f64_source_ext(expr: &Expression, heap_f64: bool) -> bool {
        match expr {
            Expression::Literal(lit)
                if matches!(lit.kind(), boa_ast::expression::literal::LiteralKind::Num(_)) =>
            {
                true
            }
            Expression::Literal(_) | Expression::Identifier(_) | Expression::Update(_) => false,
            Expression::Parenthesized(p) => Self::expr_has_f64_source_ext(p.expression(), heap_f64),
            Expression::Unary(u)
                if matches!(u.op(), UnaryOp::Tilde | UnaryOp::Not)
                    && !Self::expr_has_assign(u.target()) =>
            {
                false
            }
            Expression::Binary(binary) => {
                if matches!(
                    binary.op(),
                    BinaryOp::Bitwise(
                        BitwiseOp::And
                            | BitwiseOp::Or
                            | BitwiseOp::Xor
                            | BitwiseOp::Shl
                            | BitwiseOp::Shr
                    ) | BinaryOp::Relational(_)
                ) && !Self::expr_has_assign(binary.lhs())
                    && !Self::expr_has_assign(binary.rhs())
                {
                    return false;
                }
                matches!(
                    binary.op(),
                    BinaryOp::Arithmetic(
                        ArithmeticOp::Div
                            | ArithmeticOp::Mod
                            | ArithmeticOp::Mul
                            | ArithmeticOp::Exp
                    ) | BinaryOp::Bitwise(BitwiseOp::UShr)
                ) || Self::expr_has_f64_source_ext(binary.lhs(), heap_f64)
                    || Self::expr_has_f64_source_ext(binary.rhs(), heap_f64)
            }
            Expression::Assign(assign) => {
                matches!(
                    assign.op(),
                    AssignOp::Div | AssignOp::Mod | AssignOp::Mul | AssignOp::Ushr | AssignOp::Exp
                ) || Self::expr_has_f64_source_ext(assign.rhs(), heap_f64)
            }
            Expression::Conditional(cond) => {
                Self::expr_has_f64_source_ext(cond.condition(), heap_f64)
                    || Self::expr_has_f64_source_ext(cond.if_true(), heap_f64)
                    || Self::expr_has_f64_source_ext(cond.if_false(), heap_f64)
            }
            Expression::PropertyAccess(PropertyAccess::Simple(s)) if !heap_f64 => {
                Self::expr_has_f64_source_ext(s.target(), false)
                    || match s.field() {
                        PropertyAccessField::Expr(e) => Self::expr_has_f64_source_ext(e, false),
                        PropertyAccessField::Const(_) => false,
                    }
            }
            Expression::ArrayLiteral(arr) => {
                arr.as_ref().iter().flatten().any(|e| Self::expr_has_f64_source_ext(e, heap_f64))
            }
            _ => true,
        }
    }

    pub(super) fn item_has_num_literal(item: &StatementListItem) -> bool {
        match item {
            StatementListItem::Statement(stmt) => Self::stmt_has_num_literal(stmt),
            StatementListItem::Declaration(decl) if matches!(&**decl, Declaration::Lexical(_)) => {
                let Declaration::Lexical(lex) = &**decl else { unreachable!() };
                lex.variable_list()
                    .as_ref()
                    .iter()
                    .any(|v| v.init().is_some_and(Self::expr_has_num_literal))
            }
            _ => false,
        }
    }

    fn stmt_has_num_literal(stmt: &Statement) -> bool {
        match stmt {
            Statement::Expression(expr) => Self::expr_has_num_literal(expr),
            Statement::Var(var_decl) => {
                var_decl.0.as_ref().iter().any(|v| v.init().is_some_and(Self::expr_has_num_literal))
            }
            Statement::Block(block) => {
                block.statement_list().statements().iter().any(Self::item_has_num_literal)
            }
            Statement::ForLoop(for_loop) => {
                for_loop.init().is_some_and(|init| match init {
                    ForLoopInitializer::Var(v) => {
                        v.0.as_ref()
                            .iter()
                            .any(|var| var.init().is_some_and(Self::expr_has_num_literal))
                    }
                    ForLoopInitializer::Lexical(l) => l
                        .declaration()
                        .variable_list()
                        .as_ref()
                        .iter()
                        .any(|var| var.init().is_some_and(Self::expr_has_num_literal)),
                    ForLoopInitializer::Expression(e) => Self::expr_has_num_literal(e),
                }) || for_loop.condition().is_some_and(Self::expr_has_num_literal)
                    || Self::stmt_has_num_literal(for_loop.body())
                    || for_loop.final_expr().is_some_and(Self::expr_has_num_literal)
            }
            Statement::WhileLoop(while_loop) => {
                Self::expr_has_num_literal(while_loop.condition())
                    || Self::stmt_has_num_literal(while_loop.body())
            }
            Statement::If(if_stmt) => {
                Self::expr_has_num_literal(if_stmt.cond())
                    || Self::stmt_has_num_literal(if_stmt.body())
                    || if_stmt.else_node().is_some_and(Self::stmt_has_num_literal)
            }
            Statement::Return(ret) => ret.target().is_some_and(Self::expr_has_num_literal),
            Statement::DoWhileLoop(dw) => {
                Self::stmt_has_num_literal(dw.body()) || Self::expr_has_num_literal(dw.cond())
            }
            Statement::Switch(sw) => {
                Self::expr_has_num_literal(sw.val())
                    || sw.cases().iter().any(|c| {
                        c.condition().is_some_and(Self::expr_has_num_literal)
                            || c.body().statements().iter().any(Self::item_has_num_literal)
                    })
            }
            Statement::Labelled(l) => match l.item() {
                boa_ast::statement::LabelledItem::Statement(s) => Self::stmt_has_num_literal(s),
                _ => false,
            },
            _ => false,
        }
    }

    fn expr_has_num_literal(expr: &Expression) -> bool {
        match expr {
            Expression::Literal(lit) => match lit.kind() {
                boa_ast::expression::literal::LiteralKind::Num(n) => {
                    n.fract() != 0.0 || !(f64::from(i32::MIN)..=f64::from(i32::MAX)).contains(n)
                }
                _ => false,
            },
            Expression::ArrayLiteral(arr) => {
                arr.as_ref().iter().any(|e| e.as_ref().is_some_and(Self::expr_has_num_literal))
            }
            Expression::ObjectLiteral(obj) => obj.properties().iter().any(|p| match p {
                PropertyDefinition::Property(_, e) => Self::expr_has_num_literal(e),
                PropertyDefinition::SpreadObject(e) => Self::expr_has_num_literal(e),
                _ => false,
            }),
            Expression::Parenthesized(p) => Self::expr_has_num_literal(p.expression()),
            Expression::Binary(binary) => {
                Self::expr_has_num_literal(binary.lhs()) || Self::expr_has_num_literal(binary.rhs())
            }
            Expression::Unary(un) => Self::expr_has_num_literal(un.target()),
            Expression::Assign(assign) => Self::expr_has_num_literal(assign.rhs()),
            Expression::Conditional(c) => {
                Self::expr_has_num_literal(c.condition())
                    || Self::expr_has_num_literal(c.if_true())
                    || Self::expr_has_num_literal(c.if_false())
            }
            Expression::Call(c) => {
                Self::expr_has_num_literal(c.function())
                    || c.args().iter().any(Self::expr_has_num_literal)
            }
            Expression::New(n) => n.arguments().iter().any(Self::expr_has_num_literal),
            _ => false,
        }
    }

    fn expr_is_val_producer(expr: &Expression, val_bindings: &HashSet<Sym>) -> bool {
        match expr {
            Expression::ArrayLiteral(_) | Expression::ObjectLiteral(_) | Expression::New(_) => true,
            Expression::Literal(lit) => matches!(
                lit.kind(),
                boa_ast::expression::literal::LiteralKind::String(_)
                    | boa_ast::expression::literal::LiteralKind::Null
                    | boa_ast::expression::literal::LiteralKind::Undefined
            ),
            Expression::Identifier(ident) => val_bindings.contains(&ident.sym()),
            Expression::Parenthesized(p) => {
                Self::expr_is_val_producer(p.expression(), val_bindings)
            }
            Expression::Conditional(c) => {
                Self::expr_is_val_producer(c.if_true(), val_bindings)
                    || Self::expr_is_val_producer(c.if_false(), val_bindings)
            }
            _ => false,
        }
    }

    fn scan_val_bindings_in_item(item: &StatementListItem, val_bindings: &mut HashSet<Sym>) {
        match item {
            StatementListItem::Statement(s) => Self::scan_val_bindings_in_stmt(s, val_bindings),
            StatementListItem::Declaration(decl) => {
                if let Declaration::Lexical(lex) = &**decl {
                    for v in lex.variable_list().as_ref() {
                        if let Binding::Identifier(ident) = v.binding() {
                            if let Some(init) = v.init() {
                                if Self::expr_is_val_producer(init, val_bindings) {
                                    val_bindings.insert(ident.sym());
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    fn scan_val_bindings_in_stmt(stmt: &Statement, val_bindings: &mut HashSet<Sym>) {
        match stmt {
            Statement::Var(var_decl) => {
                for v in var_decl.0.as_ref() {
                    if let Binding::Identifier(ident) = v.binding() {
                        if let Some(init) = v.init() {
                            if Self::expr_is_val_producer(init, val_bindings) {
                                val_bindings.insert(ident.sym());
                            }
                        }
                    }
                }
            }
            Statement::Block(block) => {
                for it in block.statement_list().statements() {
                    Self::scan_val_bindings_in_item(it, val_bindings);
                }
            }
            Statement::If(i) => {
                Self::scan_val_bindings_in_stmt(i.body(), val_bindings);
                if let Some(e) = i.else_node() {
                    Self::scan_val_bindings_in_stmt(e, val_bindings);
                }
            }
            Statement::WhileLoop(w) => Self::scan_val_bindings_in_stmt(w.body(), val_bindings),
            Statement::DoWhileLoop(dw) => Self::scan_val_bindings_in_stmt(dw.body(), val_bindings),
            Statement::ForLoop(fl) => Self::scan_val_bindings_in_stmt(fl.body(), val_bindings),
            Statement::Switch(sw) => {
                for c in sw.cases() {
                    for it in c.body().statements() {
                        Self::scan_val_bindings_in_item(it, val_bindings);
                    }
                }
            }
            _ => {}
        }
    }

    fn scan_stmt_for_val_ret(stmt: &Statement, val_bindings: &HashSet<Sym>) -> Option<IrType> {
        match stmt {
            Statement::Return(ret) => {
                if let Some(target) = ret.target() {
                    if let Expression::Literal(lit) = target {
                        if matches!(lit.kind(), boa_ast::expression::literal::LiteralKind::Bool(_))
                        {
                            return Some(IrType::Bool);
                        }
                    }
                    if Self::expr_is_val_producer(target, val_bindings) {
                        return Some(IrType::Val);
                    }
                }
                None
            }
            Statement::Block(block) => {
                for it in block.statement_list().statements() {
                    if let StatementListItem::Statement(s) = it {
                        if let Some(ty) = Self::scan_stmt_for_val_ret(s, val_bindings) {
                            return Some(ty);
                        }
                    }
                }
                None
            }
            Statement::If(if_stmt) => {
                if let Some(ty) = Self::scan_stmt_for_val_ret(if_stmt.body(), val_bindings) {
                    return Some(ty);
                }
                if let Some(else_b) = if_stmt.else_node() {
                    if let Some(ty) = Self::scan_stmt_for_val_ret(else_b, val_bindings) {
                        return Some(ty);
                    }
                }
                None
            }
            Statement::WhileLoop(w) => Self::scan_stmt_for_val_ret(w.body(), val_bindings),
            Statement::DoWhileLoop(dw) => Self::scan_stmt_for_val_ret(dw.body(), val_bindings),
            Statement::ForLoop(fl) => Self::scan_stmt_for_val_ret(fl.body(), val_bindings),
            Statement::Switch(sw) => {
                for c in sw.cases() {
                    for it in c.body().statements() {
                        if let StatementListItem::Statement(s) = it {
                            if let Some(ty) = Self::scan_stmt_for_val_ret(s, val_bindings) {
                                return Some(ty);
                            }
                        }
                    }
                }
                None
            }
            _ => None,
        }
    }

    pub(super) fn predict_callee_ret_type(fn_decl: &FnDecl, arg_types: &[IrType]) -> IrType {
        let mut val_bindings: HashSet<Sym> = HashSet::new();
        for (i, param) in fn_decl.parameters().as_ref().iter().enumerate() {
            let ty = arg_types.get(i).copied().unwrap_or(IrType::Val);
            if let Binding::Identifier(ident) = param.variable().binding() {
                if ty == IrType::Val || matches!(ty, IrType::Ptr(_)) {
                    val_bindings.insert(ident.sym());
                }
            }
        }

        for item in fn_decl.body().statements() {
            Self::scan_val_bindings_in_item(item, &mut val_bindings);
        }

        for item in fn_decl.body().statements() {
            if let StatementListItem::Statement(s) = item {
                if let Some(ty) = Self::scan_stmt_for_val_ret(s, &val_bindings) {
                    return ty;
                }
            }
        }

        if arg_types.contains(&IrType::F64)
            || fn_decl.body().statements().iter().any(Self::item_has_float_arithmetic)
        {
            IrType::F64
        } else {
            IrType::I32
        }
    }

    fn expr_has_float_arithmetic(expr: &Expression) -> bool {
        match expr {
            Expression::Literal(lit) => match lit.kind() {
                boa_ast::expression::literal::LiteralKind::Num(n) => n.fract() != 0.0,
                _ => false,
            },
            Expression::Binary(bin) => {
                matches!(bin.op(), BinaryOp::Arithmetic(ArithmeticOp::Div | ArithmeticOp::Mod))
                    || Self::expr_has_float_arithmetic(bin.lhs())
                    || Self::expr_has_float_arithmetic(bin.rhs())
            }
            Expression::Parenthesized(p) => Self::expr_has_float_arithmetic(p.expression()),
            Expression::Unary(u) => Self::expr_has_float_arithmetic(u.target()),
            Expression::Assign(a) => {
                matches!(a.op(), AssignOp::Div | AssignOp::Mod)
                    || Self::expr_has_float_arithmetic(a.rhs())
            }
            _ => false,
        }
    }

    fn stmt_has_float_arithmetic(stmt: &Statement) -> bool {
        match stmt {
            Statement::Expression(expr) => Self::expr_has_float_arithmetic(expr),
            Statement::Return(ret) => ret.target().is_some_and(Self::expr_has_float_arithmetic),
            Statement::Var(var_decl) => var_decl
                .0
                .as_ref()
                .iter()
                .any(|v| v.init().is_some_and(Self::expr_has_float_arithmetic)),
            Statement::Block(block) => {
                block.statement_list().statements().iter().any(Self::item_has_float_arithmetic)
            }
            Statement::If(if_stmt) => {
                Self::expr_has_float_arithmetic(if_stmt.cond())
                    || Self::stmt_has_float_arithmetic(if_stmt.body())
                    || if_stmt.else_node().is_some_and(Self::stmt_has_float_arithmetic)
            }
            Statement::ForLoop(for_loop) => {
                for_loop.init().is_some_and(|init| match init {
                    ForLoopInitializer::Var(v) => {
                        v.0.as_ref()
                            .iter()
                            .any(|var| var.init().is_some_and(Self::expr_has_float_arithmetic))
                    }
                    ForLoopInitializer::Lexical(l) => l
                        .declaration()
                        .variable_list()
                        .as_ref()
                        .iter()
                        .any(|var| var.init().is_some_and(Self::expr_has_float_arithmetic)),
                    ForLoopInitializer::Expression(e) => Self::expr_has_float_arithmetic(e),
                }) || for_loop.condition().is_some_and(Self::expr_has_float_arithmetic)
                    || Self::stmt_has_float_arithmetic(for_loop.body())
                    || for_loop.final_expr().is_some_and(Self::expr_has_float_arithmetic)
            }
            Statement::WhileLoop(while_loop) => {
                Self::expr_has_float_arithmetic(while_loop.condition())
                    || Self::stmt_has_float_arithmetic(while_loop.body())
            }
            _ => false,
        }
    }

    pub(super) fn item_has_float_arithmetic(item: &StatementListItem) -> bool {
        match item {
            StatementListItem::Statement(s) => Self::stmt_has_float_arithmetic(s),
            StatementListItem::Declaration(decl) if matches!(&**decl, Declaration::Lexical(_)) => {
                let Declaration::Lexical(lex) = &**decl else { unreachable!() };
                lex.variable_list()
                    .as_ref()
                    .iter()
                    .any(|v| v.init().is_some_and(Self::expr_has_float_arithmetic))
            }
            _ => false,
        }
    }

    fn property_access_has_suspension(pa: &PropertyAccess) -> bool {
        match pa {
            PropertyAccess::Simple(s) => {
                Self::expr_has_suspension(s.target())
                    || match s.field() {
                        PropertyAccessField::Expr(e) => Self::expr_has_suspension(e),
                        PropertyAccessField::Const(_) => false,
                    }
            }
            PropertyAccess::Private(p) => Self::expr_has_suspension(p.target()),
            PropertyAccess::Super(s) => match s.field() {
                PropertyAccessField::Expr(e) => Self::expr_has_suspension(e),
                PropertyAccessField::Const(_) => false,
            },
        }
    }

    fn expr_has_suspension(expr: &Expression) -> bool {
        match expr {
            Expression::Await(_) | Expression::Yield(_) => true,
            Expression::Parenthesized(p) => Self::expr_has_suspension(p.expression()),
            Expression::Binary(b) => {
                Self::expr_has_suspension(b.lhs()) || Self::expr_has_suspension(b.rhs())
            }
            Expression::Unary(u) => Self::expr_has_suspension(u.target()),
            Expression::Update(u) => match u.target() {
                UpdateTarget::Identifier(_) => false,
                UpdateTarget::PropertyAccess(pa) => Self::property_access_has_suspension(pa),
            },
            Expression::Assign(a) => {
                let lhs_susp = match a.lhs() {
                    AssignTarget::Identifier(_) | AssignTarget::Pattern(_) => false,
                    AssignTarget::Access(pa) => Self::property_access_has_suspension(pa),
                };
                lhs_susp || Self::expr_has_suspension(a.rhs())
            }
            Expression::Call(c) => {
                Self::expr_has_suspension(c.function())
                    || c.args().iter().any(Self::expr_has_suspension)
            }
            Expression::New(n) => {
                Self::expr_has_suspension(n.constructor())
                    || n.arguments().iter().any(Self::expr_has_suspension)
            }
            Expression::ArrayLiteral(arr) => {
                arr.as_ref().iter().any(|e| e.as_ref().is_some_and(Self::expr_has_suspension))
            }
            Expression::Conditional(c) => {
                Self::expr_has_suspension(c.condition())
                    || Self::expr_has_suspension(c.if_true())
                    || Self::expr_has_suspension(c.if_false())
            }
            Expression::PropertyAccess(pa) => Self::property_access_has_suspension(pa),
            Expression::ObjectLiteral(obj) => obj.properties().iter().any(|p| match p {
                PropertyDefinition::Property(name, e) => {
                    matches!(
                        name,
                        boa_ast::property::PropertyName::Computed(ce)
                            if Self::expr_has_suspension(ce)
                    ) || Self::expr_has_suspension(e)
                }
                PropertyDefinition::SpreadObject(e) => Self::expr_has_suspension(e),
                _ => false,
            }),
            Expression::Optional(opt) => {
                Self::expr_has_suspension(opt.target())
                    || opt.chain().iter().any(|op| match op.kind() {
                        boa_ast::expression::OptionalOperationKind::SimplePropertyAccess {
                            field,
                        } => matches!(
                            field,
                            PropertyAccessField::Expr(e) if Self::expr_has_suspension(e)
                        ),
                        boa_ast::expression::OptionalOperationKind::Call { args } => {
                            args.iter().any(Self::expr_has_suspension)
                        }
                        boa_ast::expression::OptionalOperationKind::PrivatePropertyAccess {
                            ..
                        } => false,
                    })
            }
            Expression::Spread(s) => Self::expr_has_suspension(s.target()),
            Expression::TemplateLiteral(tl) => tl.elements().iter().any(|el| {
                matches!(
                    el,
                    boa_ast::expression::literal::TemplateElement::Expr(e)
                        if Self::expr_has_suspension(e)
                )
            }),
            _ => false,
        }
    }

    fn stmt_has_suspension(stmt: &Statement) -> bool {
        match stmt {
            Statement::Expression(expr) => Self::expr_has_suspension(expr),
            Statement::Return(ret) => ret.target().is_some_and(Self::expr_has_suspension),
            Statement::Throw(th) => Self::expr_has_suspension(th.target()),
            Statement::Var(var_decl) => {
                var_decl.0.as_ref().iter().any(|v| v.init().is_some_and(Self::expr_has_suspension))
            }
            Statement::Block(block) => {
                block.statement_list().statements().iter().any(Self::item_has_suspension)
            }
            Statement::ForLoop(for_loop) => {
                for_loop.init().is_some_and(|init| match init {
                    ForLoopInitializer::Var(v) => {
                        v.0.as_ref()
                            .iter()
                            .any(|var| var.init().is_some_and(Self::expr_has_suspension))
                    }
                    ForLoopInitializer::Lexical(l) => {
                        let lex = l.declaration();
                        matches!(lex, boa_ast::declaration::LexicalDeclaration::AwaitUsing(_))
                            || lex
                                .variable_list()
                                .as_ref()
                                .iter()
                                .any(|v| v.init().is_some_and(Self::expr_has_suspension))
                    }
                    ForLoopInitializer::Expression(e) => Self::expr_has_suspension(e),
                }) || for_loop.condition().is_some_and(Self::expr_has_suspension)
                    || Self::stmt_has_suspension(for_loop.body())
                    || for_loop.final_expr().is_some_and(Self::expr_has_suspension)
            }
            Statement::ForInLoop(fi) => {
                Self::expr_has_suspension(fi.target()) || Self::stmt_has_suspension(fi.body())
            }
            Statement::ForOfLoop(fo) => {
                fo.r#await()
                    || Self::expr_has_suspension(fo.iterable())
                    || Self::stmt_has_suspension(fo.body())
            }
            Statement::WhileLoop(while_loop) => {
                Self::expr_has_suspension(while_loop.condition())
                    || Self::stmt_has_suspension(while_loop.body())
            }
            Statement::DoWhileLoop(do_while) => {
                Self::stmt_has_suspension(do_while.body())
                    || Self::expr_has_suspension(do_while.cond())
            }
            Statement::If(if_stmt) => {
                Self::expr_has_suspension(if_stmt.cond())
                    || Self::stmt_has_suspension(if_stmt.body())
                    || if_stmt.else_node().is_some_and(Self::stmt_has_suspension)
            }
            Statement::Switch(sw) => {
                Self::expr_has_suspension(sw.val())
                    || sw.cases().iter().any(|c| {
                        c.condition().is_some_and(Self::expr_has_suspension)
                            || c.body().statements().iter().any(Self::item_has_suspension)
                    })
            }
            Statement::Labelled(l) => match l.item() {
                boa_ast::statement::LabelledItem::Statement(s) => Self::stmt_has_suspension(s),
                _ => false,
            },
            Statement::Try(t) => {
                t.block().statement_list().statements().iter().any(Self::item_has_suspension)
                    || t.catch().is_some_and(|c| {
                        c.block()
                            .statement_list()
                            .statements()
                            .iter()
                            .any(Self::item_has_suspension)
                    })
                    || t.finally().is_some_and(|f| {
                        f.block()
                            .statement_list()
                            .statements()
                            .iter()
                            .any(Self::item_has_suspension)
                    })
            }
            _ => false,
        }
    }

    fn item_has_suspension(item: &StatementListItem) -> bool {
        match item {
            StatementListItem::Statement(s) => Self::stmt_has_suspension(s),
            StatementListItem::Declaration(decl) if matches!(&**decl, Declaration::Lexical(_)) => {
                let Declaration::Lexical(lex) = &**decl else { unreachable!() };
                matches!(lex, boa_ast::declaration::LexicalDeclaration::AwaitUsing(_))
                    || lex
                        .variable_list()
                        .as_ref()
                        .iter()
                        .any(|v| v.init().is_some_and(Self::expr_has_suspension))
            }
            _ => false,
        }
    }

    pub(super) fn fn_decl_has_suspensions(fn_decl: &FnDecl) -> bool {
        fn_decl
            .parameters()
            .as_ref()
            .iter()
            .any(|p| p.init().is_some_and(Self::expr_has_suspension))
            || fn_decl.body().statements().iter().any(Self::item_has_suspension)
    }
}

mod infer;
