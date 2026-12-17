//! Static AST identifier, property, and callee return-type inference.

use super::*;

impl Lowerer {
    pub(in crate::jit::ir_lower) fn ast_multiplies_prop(
        item: &StatementListItem,
        prop_name: &str,
        interner: &std::cell::RefCell<boa_interner::Interner>,
    ) -> bool {
        match item {
            StatementListItem::Statement(s) => Self::stmt_multiplies_prop(s, prop_name, interner),
            StatementListItem::Declaration(decl) => match &**decl {
                Declaration::FunctionDeclaration(f) => f
                    .body()
                    .statements()
                    .iter()
                    .any(|stmt| Self::ast_multiplies_prop(stmt, prop_name, interner)),
                _ => false,
            },
        }
    }

    fn stmt_multiplies_prop(
        stmt: &Statement,
        prop_name: &str,
        interner: &std::cell::RefCell<boa_interner::Interner>,
    ) -> bool {
        match stmt {
            Statement::Expression(expr) => Self::expr_multiplies_prop(expr, prop_name, interner),
            Statement::Block(block) => block
                .statement_list()
                .statements()
                .iter()
                .any(|item| Self::ast_multiplies_prop(item, prop_name, interner)),
            Statement::If(if_stmt) => {
                Self::stmt_multiplies_prop(if_stmt.body(), prop_name, interner)
                    || if_stmt
                        .else_node()
                        .is_some_and(|e| Self::stmt_multiplies_prop(e, prop_name, interner))
            }
            Statement::ForLoop(for_loop) => {
                Self::stmt_multiplies_prop(for_loop.body(), prop_name, interner)
            }
            Statement::WhileLoop(while_loop) => {
                Self::stmt_multiplies_prop(while_loop.body(), prop_name, interner)
            }
            _ => false,
        }
    }

    fn expr_multiplies_prop(
        expr: &Expression,
        prop_name: &str,
        interner: &std::cell::RefCell<boa_interner::Interner>,
    ) -> bool {
        match expr {
            Expression::Assign(assign) => {
                let matches_target = match assign.lhs() {
                    AssignTarget::Access(PropertyAccess::Simple(simple)) => match simple.field() {
                        PropertyAccessField::Const(sym) => interner
                            .borrow()
                            .resolve(sym.sym())
                            .is_some_and(|s| s.to_string() == prop_name),
                        _ => false,
                    },
                    _ => false,
                };
                if matches_target {
                    if matches!(assign.op(), AssignOp::Mul) {
                        return true;
                    }
                    if let Expression::Binary(bin) = assign.rhs() {
                        if matches!(
                            bin.op(),
                            BinaryOp::Arithmetic(ArithmeticOp::Mul | ArithmeticOp::Exp)
                        ) {
                            return true;
                        }
                    }
                }
                Self::expr_multiplies_prop(assign.rhs(), prop_name, interner)
            }
            Expression::Binary(bin) => {
                Self::expr_multiplies_prop(bin.lhs(), prop_name, interner)
                    || Self::expr_multiplies_prop(bin.rhs(), prop_name, interner)
            }
            Expression::Unary(un) => Self::expr_multiplies_prop(un.target(), prop_name, interner),
            Expression::Call(call) => {
                Self::expr_multiplies_prop(call.function(), prop_name, interner)
                    || call
                        .args()
                        .iter()
                        .any(|arg| Self::expr_multiplies_prop(arg, prop_name, interner))
            }
            _ => false,
        }
    }

    fn is_simple_int_update_rhs(expr: &Expression, sym: Sym) -> bool {
        match expr {
            Expression::Literal(lit) => {
                matches!(lit.kind(), boa_ast::expression::literal::LiteralKind::Int(_))
            }
            Expression::Identifier(id) => id.sym() == sym,
            Expression::Parenthesized(p) => Self::is_simple_int_update_rhs(p.expression(), sym),
            Expression::Binary(b) => match b.op() {
                BinaryOp::Arithmetic(ArithmeticOp::Add | ArithmeticOp::Sub | ArithmeticOp::Mul) => {
                    Self::is_simple_int_update_rhs(b.lhs(), sym)
                        && Self::is_simple_int_update_rhs(b.rhs(), sym)
                }
                BinaryOp::Bitwise(op) if op != BitwiseOp::UShr => true,
                _ => false,
            },
            _ => false,
        }
    }

    fn ast_expr_mutates_sym(expr: &Expression, sym: Sym) -> bool {
        match expr {
            Expression::Assign(a) => {
                let mutates_non_int = matches!(a.lhs(), AssignTarget::Identifier(id) if id.sym() == sym)
                    && !Self::is_simple_int_update_rhs(a.rhs(), sym);
                mutates_non_int || Self::ast_expr_mutates_sym(a.rhs(), sym)
            }
            Expression::Parenthesized(p) => Self::ast_expr_mutates_sym(p.expression(), sym),
            Expression::Binary(b) => {
                Self::ast_expr_mutates_sym(b.lhs(), sym) || Self::ast_expr_mutates_sym(b.rhs(), sym)
            }
            Expression::Unary(u) => Self::ast_expr_mutates_sym(u.target(), sym),
            Expression::Conditional(c) => {
                Self::ast_expr_mutates_sym(c.condition(), sym)
                    || Self::ast_expr_mutates_sym(c.if_true(), sym)
                    || Self::ast_expr_mutates_sym(c.if_false(), sym)
            }
            Expression::Call(c) => {
                Self::ast_expr_mutates_sym(c.function(), sym)
                    || c.args().iter().any(|a| Self::ast_expr_mutates_sym(a, sym))
            }
            _ => false,
        }
    }

    fn ast_stmt_mutates_sym(stmt: &Statement, sym: Sym) -> bool {
        match stmt {
            Statement::Expression(e) => Self::ast_expr_mutates_sym(e, sym),
            Statement::Return(r) => r.target().is_some_and(|e| Self::ast_expr_mutates_sym(e, sym)),
            Statement::Var(vd) => {
                vd.0.as_ref()
                    .iter()
                    .any(|v| v.init().is_some_and(|i| Self::ast_expr_mutates_sym(i, sym)))
            }
            Statement::Block(b) => {
                b.statement_list().statements().iter().any(|it| Self::ast_item_mutates_sym(it, sym))
            }
            Statement::If(i) => {
                Self::ast_expr_mutates_sym(i.cond(), sym)
                    || Self::ast_stmt_mutates_sym(i.body(), sym)
                    || i.else_node().is_some_and(|e| Self::ast_stmt_mutates_sym(e, sym))
            }
            Statement::WhileLoop(w) => {
                Self::ast_expr_mutates_sym(w.condition(), sym)
                    || Self::ast_stmt_mutates_sym(w.body(), sym)
            }
            Statement::DoWhileLoop(dw) => {
                Self::ast_stmt_mutates_sym(dw.body(), sym)
                    || Self::ast_expr_mutates_sym(dw.cond(), sym)
            }
            Statement::ForLoop(f) => {
                f.condition().is_some_and(|c| Self::ast_expr_mutates_sym(c, sym))
                    || f.final_expr().is_some_and(|e| Self::ast_expr_mutates_sym(e, sym))
                    || Self::ast_stmt_mutates_sym(f.body(), sym)
            }
            Statement::Switch(sw) => {
                Self::ast_expr_mutates_sym(sw.val(), sym)
                    || sw.cases().iter().any(|c| {
                        c.body().statements().iter().any(|it| Self::ast_item_mutates_sym(it, sym))
                    })
            }
            _ => false,
        }
    }

    fn ast_item_mutates_sym(item: &StatementListItem, sym: Sym) -> bool {
        match item {
            StatementListItem::Statement(s) => Self::ast_stmt_mutates_sym(s, sym),
            StatementListItem::Declaration(decl) => match &**decl {
                Declaration::FunctionDeclaration(f) => {
                    f.body().statements().iter().any(|it| Self::ast_item_mutates_sym(it, sym))
                }
                Declaration::Lexical(lex) => lex
                    .variable_list()
                    .as_ref()
                    .iter()
                    .any(|v| v.init().is_some_and(|i| Self::ast_expr_mutates_sym(i, sym))),
                _ => false,
            },
        }
    }

    pub(in crate::jit::ir_lower) fn infer_ident_type_in_ast(
        root_items: &[StatementListItem],
        sym: Sym,
    ) -> IrType {
        let sym_reassigned = root_items.iter().any(|it| Self::ast_item_mutates_sym(it, sym));
        if !sym_reassigned {
            if root_items.iter().any(|item| Self::ast_item_declares_var_as_int(item, sym)) {
                return IrType::I32;
            }
            if root_items.iter().any(|item| Self::ast_item_declares_var_as_num(item, sym)) {
                return IrType::F64;
            }
        }
        for item in root_items {
            if let StatementListItem::Declaration(decl) = item {
                if let Declaration::FunctionDeclaration(f) = &**decl {
                    if let Some(pos) = f.parameters().as_ref().iter().position(|p| {
                        if let boa_ast::declaration::Binding::Identifier(id) =
                            p.variable().binding()
                        {
                            id.sym() == sym
                        } else {
                            false
                        }
                    }) {
                        let fn_sym = f.name().sym();
                        let mut call_found = false;
                        let mut all_int = true;
                        let mut all_num = true;
                        for root_it in root_items {
                            Self::ast_check_call_param_type(
                                root_it,
                                fn_sym,
                                pos,
                                &mut call_found,
                                &mut all_int,
                                &mut all_num,
                                root_items,
                            );
                        }
                        if call_found && all_int {
                            return IrType::I32;
                        } else if call_found && all_num {
                            return IrType::F64;
                        }
                    }
                }
            }
        }
        IrType::Val
    }

    fn ast_expr_is_int(expr: &Expression, root_items: &[StatementListItem]) -> bool {
        match expr {
            Expression::Literal(lit) => {
                matches!(lit.kind(), boa_ast::expression::literal::LiteralKind::Int(_))
            }
            Expression::Binary(bin) => match bin.op() {
                BinaryOp::Bitwise(op) if op != BitwiseOp::UShr => true,
                BinaryOp::Arithmetic(ArithmeticOp::Add | ArithmeticOp::Sub | ArithmeticOp::Mul) => {
                    Self::ast_expr_is_int(bin.lhs(), root_items)
                        && Self::ast_expr_is_int(bin.rhs(), root_items)
                }
                _ => false,
            },
            Expression::Identifier(id) => {
                !root_items.iter().any(|it| Self::ast_item_mutates_sym(it, id.sym()))
                    && root_items.iter().any(|it| Self::ast_item_declares_var_as_int(it, id.sym()))
            }
            Expression::Parenthesized(p) => Self::ast_expr_is_int(p.expression(), root_items),
            _ => false,
        }
    }

    fn ast_expr_is_num(expr: &Expression, root_items: &[StatementListItem]) -> bool {
        match expr {
            Expression::Literal(lit) => matches!(
                lit.kind(),
                boa_ast::expression::literal::LiteralKind::Int(_)
                    | boa_ast::expression::literal::LiteralKind::Num(_)
            ),
            Expression::Binary(bin) => match bin.op() {
                BinaryOp::Bitwise(_) => true,
                BinaryOp::Arithmetic(_) => {
                    Self::ast_expr_is_num(bin.lhs(), root_items)
                        && Self::ast_expr_is_num(bin.rhs(), root_items)
                }
                _ => false,
            },
            Expression::Identifier(id) => {
                !root_items.iter().any(|it| Self::ast_item_mutates_sym(it, id.sym()))
                    && root_items.iter().any(|it| Self::ast_item_declares_var_as_num(it, id.sym()))
            }
            Expression::Parenthesized(p) => Self::ast_expr_is_num(p.expression(), root_items),
            _ => false,
        }
    }

    fn ast_item_declares_var_as_int(item: &StatementListItem, sym: Sym) -> bool {
        match item {
            StatementListItem::Statement(s) => Self::ast_stmt_declares_var_as_int(s, sym),
            StatementListItem::Declaration(decl) => match &**decl {
                Declaration::FunctionDeclaration(f) => {
                    f.body().statements().iter().any(|s| Self::ast_item_declares_var_as_int(s, sym))
                }
                Declaration::Lexical(lex) => {
                    lex.variable_list().as_ref().iter().any(|v| {
                        if let boa_ast::declaration::Binding::Identifier(id) = v.binding() {
                            if id.sym() == sym {
                                if let Some(init) = v.init() {
                                    return matches!(
                                        init,
                                        Expression::Literal(lit) if matches!(lit.kind(), boa_ast::expression::literal::LiteralKind::Int(_))
                                    );
                                }
                            }
                        }
                        false
                    })
                }
                _ => false,
            },
        }
    }

    fn ast_item_declares_var_as_num(item: &StatementListItem, sym: Sym) -> bool {
        match item {
            StatementListItem::Statement(s) => Self::ast_stmt_declares_var_as_num(s, sym),
            StatementListItem::Declaration(decl) => match &**decl {
                Declaration::FunctionDeclaration(f) => {
                    f.body().statements().iter().any(|s| Self::ast_item_declares_var_as_num(s, sym))
                }
                Declaration::Lexical(lex) => lex.variable_list().as_ref().iter().any(|v| {
                    if let boa_ast::declaration::Binding::Identifier(id) = v.binding() {
                        if id.sym() == sym {
                            if let Some(init) = v.init() {
                                return matches!(
                                    init,
                                    Expression::Literal(lit) if matches!(
                                        lit.kind(),
                                        boa_ast::expression::literal::LiteralKind::Int(_)
                                            | boa_ast::expression::literal::LiteralKind::Num(_)
                                    )
                                );
                            }
                        }
                    }
                    false
                }),
                _ => false,
            },
        }
    }

    fn ast_stmt_declares_var_as_int(stmt: &Statement, sym: Sym) -> bool {
        match stmt {
            Statement::Var(var_decl) => {
                var_decl.0.as_ref().iter().any(|v| {
                    if let boa_ast::declaration::Binding::Identifier(id) = v.binding() {
                        if id.sym() == sym {
                            if let Some(init) = v.init() {
                                return matches!(
                                    init,
                                    Expression::Literal(lit) if matches!(lit.kind(), boa_ast::expression::literal::LiteralKind::Int(_))
                                );
                            }
                        }
                    }
                    false
                })
            }
            Statement::ForLoop(for_loop) => {
                let var_init_is_int = |var: &boa_ast::declaration::Variable| {
                    matches!(var.binding(), boa_ast::declaration::Binding::Identifier(id) if id.sym() == sym)
                        && var.init().is_some_and(|init| {
                            matches!(
                                init,
                                Expression::Literal(lit)
                                    if matches!(lit.kind(), boa_ast::expression::literal::LiteralKind::Int(_))
                            )
                        })
                };
                let init_has_var = match for_loop.init() {
                    Some(ForLoopInitializer::Var(v)) => v.0.as_ref().iter().any(var_init_is_int),
                    Some(ForLoopInitializer::Lexical(l)) => {
                        l.declaration().variable_list().as_ref().iter().any(var_init_is_int)
                    }
                    _ => false,
                };
                if init_has_var {
                    return true;
                }
                Self::ast_stmt_declares_var_as_int(for_loop.body(), sym)
            }
            Statement::Block(block) => {
                block.statement_list().statements().iter().any(|it| Self::ast_item_declares_var_as_int(it, sym))
            }
            Statement::If(if_stmt) => {
                Self::ast_stmt_declares_var_as_int(if_stmt.body(), sym)
                    || if_stmt.else_node().is_some_and(|e| Self::ast_stmt_declares_var_as_int(e, sym))
            }
            Statement::WhileLoop(w) => Self::ast_stmt_declares_var_as_int(w.body(), sym),
            _ => false,
        }
    }

    fn ast_stmt_declares_var_as_num(stmt: &Statement, sym: Sym) -> bool {
        match stmt {
            Statement::Var(var_decl) => var_decl.0.as_ref().iter().any(|v| {
                if let boa_ast::declaration::Binding::Identifier(id) = v.binding() {
                    if id.sym() == sym {
                        if let Some(init) = v.init() {
                            return matches!(
                                init,
                                Expression::Literal(lit) if matches!(
                                    lit.kind(),
                                    boa_ast::expression::literal::LiteralKind::Int(_)
                                        | boa_ast::expression::literal::LiteralKind::Num(_)
                                )
                            );
                        }
                    }
                }
                false
            }),
            Statement::ForLoop(for_loop) => {
                let var_init_is_num = |var: &boa_ast::declaration::Variable| {
                    matches!(var.binding(), boa_ast::declaration::Binding::Identifier(id) if id.sym() == sym)
                        && var.init().is_some_and(|init| {
                            matches!(
                                init,
                                Expression::Literal(lit)
                                    if matches!(
                                        lit.kind(),
                                        boa_ast::expression::literal::LiteralKind::Int(_)
                                            | boa_ast::expression::literal::LiteralKind::Num(_)
                                    )
                            )
                        })
                };
                let init_has_var = match for_loop.init() {
                    Some(ForLoopInitializer::Var(v)) => v.0.as_ref().iter().any(var_init_is_num),
                    Some(ForLoopInitializer::Lexical(l)) => {
                        l.declaration().variable_list().as_ref().iter().any(var_init_is_num)
                    }
                    _ => false,
                };
                if init_has_var {
                    return true;
                }
                Self::ast_stmt_declares_var_as_num(for_loop.body(), sym)
            }
            Statement::Block(block) => block
                .statement_list()
                .statements()
                .iter()
                .any(|it| Self::ast_item_declares_var_as_num(it, sym)),
            Statement::If(if_stmt) => {
                Self::ast_stmt_declares_var_as_num(if_stmt.body(), sym)
                    || if_stmt
                        .else_node()
                        .is_some_and(|e| Self::ast_stmt_declares_var_as_num(e, sym))
            }
            Statement::WhileLoop(w) => Self::ast_stmt_declares_var_as_num(w.body(), sym),
            _ => false,
        }
    }

    fn ast_check_call_param_type(
        item: &StatementListItem,
        fn_sym: Sym,
        param_pos: usize,
        call_found: &mut bool,
        all_int: &mut bool,
        all_num: &mut bool,
        root_items: &[StatementListItem],
    ) {
        match item {
            StatementListItem::Statement(s) => Self::ast_check_call_param_type_stmt(
                s, fn_sym, param_pos, call_found, all_int, all_num, root_items,
            ),
            StatementListItem::Declaration(decl) => match &**decl {
                Declaration::FunctionDeclaration(f) => {
                    for stmt in f.body().statements() {
                        Self::ast_check_call_param_type(
                            stmt, fn_sym, param_pos, call_found, all_int, all_num, root_items,
                        );
                    }
                }
                Declaration::Lexical(lex) => {
                    for v in lex.variable_list().as_ref() {
                        if let Some(init) = v.init() {
                            Self::ast_check_call_param_type_expr(
                                init, fn_sym, param_pos, call_found, all_int, all_num, root_items,
                            );
                        }
                    }
                }
                _ => {}
            },
        }
    }

    fn ast_check_call_param_type_stmt(
        stmt: &Statement,
        fn_sym: Sym,
        param_pos: usize,
        call_found: &mut bool,
        all_int: &mut bool,
        all_num: &mut bool,
        root_items: &[StatementListItem],
    ) {
        match stmt {
            Statement::Expression(expr) => Self::ast_check_call_param_type_expr(
                expr, fn_sym, param_pos, call_found, all_int, all_num, root_items,
            ),
            Statement::Return(ret) => {
                if let Some(target) = ret.target() {
                    Self::ast_check_call_param_type_expr(
                        target, fn_sym, param_pos, call_found, all_int, all_num, root_items,
                    );
                }
            }
            Statement::Var(var_decl) => {
                for v in var_decl.0.as_ref() {
                    if let Some(init) = v.init() {
                        Self::ast_check_call_param_type_expr(
                            init, fn_sym, param_pos, call_found, all_int, all_num, root_items,
                        );
                    }
                }
            }
            Statement::Block(b) => {
                for it in b.statement_list().statements() {
                    Self::ast_check_call_param_type(
                        it, fn_sym, param_pos, call_found, all_int, all_num, root_items,
                    );
                }
            }
            Statement::ForLoop(f) => {
                Self::ast_check_call_param_type_stmt(
                    f.body(),
                    fn_sym,
                    param_pos,
                    call_found,
                    all_int,
                    all_num,
                    root_items,
                );
            }
            Statement::WhileLoop(w) => {
                Self::ast_check_call_param_type_stmt(
                    w.body(),
                    fn_sym,
                    param_pos,
                    call_found,
                    all_int,
                    all_num,
                    root_items,
                );
            }
            Statement::If(i) => {
                Self::ast_check_call_param_type_stmt(
                    i.body(),
                    fn_sym,
                    param_pos,
                    call_found,
                    all_int,
                    all_num,
                    root_items,
                );
                if let Some(e) = i.else_node() {
                    Self::ast_check_call_param_type_stmt(
                        e, fn_sym, param_pos, call_found, all_int, all_num, root_items,
                    );
                }
            }
            _ => {}
        }
    }

    fn ast_check_call_param_type_expr(
        expr: &Expression,
        fn_sym: Sym,
        param_pos: usize,
        call_found: &mut bool,
        all_int: &mut bool,
        all_num: &mut bool,
        root_items: &[StatementListItem],
    ) {
        match expr {
            Expression::Call(call) => {
                if let Expression::Identifier(callee_ident) = call.function() {
                    if callee_ident.sym() == fn_sym {
                        *call_found = true;
                        if let Some(arg) = call.args().get(param_pos) {
                            if !Self::ast_expr_is_int(arg, root_items) {
                                *all_int = false;
                            }
                            if !Self::ast_expr_is_num(arg, root_items) {
                                *all_num = false;
                            }
                        } else {
                            *all_int = false;
                            *all_num = false;
                        }
                    }
                }
                Self::ast_check_call_param_type_expr(
                    call.function(),
                    fn_sym,
                    param_pos,
                    call_found,
                    all_int,
                    all_num,
                    root_items,
                );
                for arg in call.args() {
                    Self::ast_check_call_param_type_expr(
                        arg, fn_sym, param_pos, call_found, all_int, all_num, root_items,
                    );
                }
            }
            Expression::Binary(bin) => {
                Self::ast_check_call_param_type_expr(
                    bin.lhs(),
                    fn_sym,
                    param_pos,
                    call_found,
                    all_int,
                    all_num,
                    root_items,
                );
                Self::ast_check_call_param_type_expr(
                    bin.rhs(),
                    fn_sym,
                    param_pos,
                    call_found,
                    all_int,
                    all_num,
                    root_items,
                );
            }
            Expression::Assign(assign) => {
                Self::ast_check_call_param_type_expr(
                    assign.rhs(),
                    fn_sym,
                    param_pos,
                    call_found,
                    all_int,
                    all_num,
                    root_items,
                );
            }
            Expression::Parenthesized(p) => {
                Self::ast_check_call_param_type_expr(
                    p.expression(),
                    fn_sym,
                    param_pos,
                    call_found,
                    all_int,
                    all_num,
                    root_items,
                );
            }
            _ => {}
        }
    }

    pub(in crate::jit::ir_lower) fn stmt_assigns_mul_to_sym(
        stmt: &Statement,
        target_sym: Sym,
    ) -> bool {
        match stmt {
            Statement::Expression(expr) => Self::expr_assigns_mul_to_sym(expr, target_sym),
            Statement::Block(block) => {
                block.statement_list().statements().iter().any(|item| match item {
                    StatementListItem::Statement(s) => Self::stmt_assigns_mul_to_sym(s, target_sym),
                    _ => false,
                })
            }
            Statement::If(if_stmt) => {
                Self::stmt_assigns_mul_to_sym(if_stmt.body(), target_sym)
                    || if_stmt
                        .else_node()
                        .is_some_and(|e| Self::stmt_assigns_mul_to_sym(e, target_sym))
            }
            Statement::ForLoop(for_loop) => {
                Self::stmt_assigns_mul_to_sym(for_loop.body(), target_sym)
            }
            Statement::WhileLoop(while_loop) => {
                Self::stmt_assigns_mul_to_sym(while_loop.body(), target_sym)
            }
            Statement::DoWhileLoop(dw) => Self::stmt_assigns_mul_to_sym(dw.body(), target_sym),
            Statement::Switch(sw) => sw.cases().iter().any(|c| {
                c.body().statements().iter().any(|item| match item {
                    StatementListItem::Statement(s) => Self::stmt_assigns_mul_to_sym(s, target_sym),
                    _ => false,
                })
            }),
            Statement::Labelled(l) => match l.item() {
                boa_ast::statement::LabelledItem::Statement(s) => {
                    Self::stmt_assigns_mul_to_sym(s, target_sym)
                }
                _ => false,
            },
            _ => false,
        }
    }

    fn expr_assigns_mul_to_sym(expr: &Expression, target_sym: Sym) -> bool {
        use boa_ast::expression::operator::assign::AssignTarget;
        match expr {
            Expression::Assign(assign) => {
                if let AssignTarget::Identifier(ident) = assign.lhs() {
                    if ident.sym() == target_sym {
                        return match assign.rhs() {
                            Expression::Binary(binary) => matches!(
                                binary.op(),
                                BinaryOp::Arithmetic(ArithmeticOp::Mul | ArithmeticOp::Exp)
                            ),
                            _ => matches!(assign.op(), AssignOp::Mul),
                        };
                    }
                }
                false
            }
            _ => false,
        }
    }

    /// Checks if an expression proves that an identifier is non-null(ish) when evaluating
    /// to truthy (`true`) or falsy (`false`), preserving whether the check is full nullish
    /// (`!= null` / `== null`) or strict null-only (`!== null` / `=== null`).
    pub(in crate::jit::ir_lower) fn extract_null_check(
        expr: &Expression,
    ) -> Option<(Sym, bool, crate::jit::ir::witness::NullCheckKind)> {
        use crate::jit::ir::witness::NullCheckKind;
        use boa_ast::expression::literal::LiteralKind;
        use boa_ast::expression::operator::binary::RelationalOp;
        use boa_ast::expression::operator::unary::UnaryOp;
        match expr {
            Expression::Binary(b) => {
                let (on_true, kind) = match b.op() {
                    BinaryOp::Relational(RelationalOp::NotEqual) => (true, NullCheckKind::Nullish),
                    BinaryOp::Relational(RelationalOp::StrictNotEqual) => {
                        (true, NullCheckKind::NullOnly)
                    }
                    BinaryOp::Relational(RelationalOp::Equal) => (false, NullCheckKind::Nullish),
                    BinaryOp::Relational(RelationalOp::StrictEqual) => {
                        (false, NullCheckKind::NullOnly)
                    }
                    _ => return None,
                };
                if matches!(b.rhs(), Expression::Literal(lit) if matches!(lit.kind(), LiteralKind::Null))
                {
                    if let Expression::Identifier(ident) = b.lhs() {
                        return Some((ident.sym(), on_true, kind));
                    }
                } else if matches!(b.lhs(), Expression::Literal(lit) if matches!(lit.kind(), LiteralKind::Null))
                {
                    if let Expression::Identifier(ident) = b.rhs() {
                        return Some((ident.sym(), on_true, kind));
                    }
                }
                None
            }
            Expression::Unary(u) if u.op() == UnaryOp::Not => Self::extract_null_check(u.target())
                .map(|(sym, is_true, kind)| (sym, !is_true, kind)),
            _ => None,
        }
    }
}
