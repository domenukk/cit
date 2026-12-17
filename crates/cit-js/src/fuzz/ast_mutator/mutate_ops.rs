use super::*;

impl AstMutator {
    pub fn generate_random_ast(&mut self, depth: usize) -> JsAst {
        let num_stmts = self.rng.gen_range(3, 10);
        let mut statements = Vec::with_capacity(num_stmts);

        // Pre-insert typed array and boundary initializations to make the program rich
        let ta_init = self.generate_typed_array_init_stmt();
        statements.push(ta_init);

        for _ in 0..num_stmts {
            statements.push(self.generate_random_stmt(depth));
        }

        JsAst { statements }
    }

    pub(super) fn generate_typed_array_init_stmt(&mut self) -> JsStmt {
        let name = self.next_var_name();
        let kind = match self.rng.below(4) {
            0 => TypedArrayKind::Float64Array,
            1 => TypedArrayKind::Int32Array,
            2 => TypedArrayKind::Uint8Array,
            _ => TypedArrayKind::ArrayBuffer,
        };
        JsStmt::VarDeclaration {
            name,
            init: Some(JsExpr::TypedArrayCreation {
                kind,
                size_or_buf: Box::new(JsExpr::Literal(LiteralValue::Number(
                    BoundaryNumber::Custom(16.0),
                ))),
            }),
            is_const: false,
            is_let: true,
        }
    }

    /// Generate random boundary number.
    pub fn generate_boundary_number(&mut self) -> BoundaryNumber {
        match self.rng.below(12) {
            0 => BoundaryNumber::NegativeZero,
            1 => BoundaryNumber::NaN,
            2 => BoundaryNumber::PositiveInfinity,
            3 => BoundaryNumber::NegativeInfinity,
            4 => BoundaryNumber::MaxInt32,
            5 => BoundaryNumber::MinInt32,
            6 => BoundaryNumber::MaxSafeInteger,
            7 => BoundaryNumber::MinSafeInteger,
            8 => BoundaryNumber::MinValue,
            9 => BoundaryNumber::MaxSubnormal,
            10 => BoundaryNumber::Float64Epsilon,
            _ => BoundaryNumber::Custom((self.rng.next_u64() % 1000) as f64),
        }
    }

    /// Generate complex object with getters, setters, method definitions, __proto__.
    pub fn generate_complex_object(&mut self, depth: usize) -> JsExpr {
        let mut properties = Vec::new();

        // 1. __proto__ property
        if self.rng.gen_bool(0.4) {
            properties.push(ObjectProperty::ProtoProperty {
                value: JsExpr::ObjectLiteral { properties: vec![] },
            });
        }

        // 2. Key-Value property with boundary number or string
        let key_a = self.next_var_name();
        let val_a = self.generate_random_expr(depth.saturating_sub(1));
        properties.push(ObjectProperty::KeyValue { key: key_a, value: val_a });

        // 3. Getter property
        if self.rng.gen_bool(0.6) {
            let g_key = format!("get_{}", self.next_var_name());
            let b_num = self.generate_boundary_number();
            properties.push(ObjectProperty::Getter {
                key: g_key,
                body: vec![JsStmt::Return(Some(JsExpr::Literal(LiteralValue::Number(b_num))))],
            });
        }

        // 4. Setter property
        if self.rng.gen_bool(0.6) {
            let s_key = format!("set_{}", self.next_var_name());
            let param = "val".to_string();
            let var_name = self.next_var_name();
            properties.push(ObjectProperty::Setter {
                key: s_key,
                param,
                body: vec![JsStmt::VarDeclaration {
                    name: var_name,
                    init: Some(JsExpr::Identifier("val".to_string())),
                    is_const: false,
                    is_let: true,
                }],
            });
        }

        // 5. Method definition
        if self.rng.gen_bool(0.5) {
            let m_key = format!("method_{}", self.next_var_name());
            let p1 = self.next_var_name();
            let p2 = self.next_var_name();
            properties.push(ObjectProperty::Method {
                key: m_key,
                params: vec![p1.clone(), p2.clone()],
                body: vec![JsStmt::Return(Some(JsExpr::Binary {
                    op: BinaryOp::Add,
                    left: Box::new(JsExpr::Identifier(p1)),
                    right: Box::new(JsExpr::Identifier(p2)),
                }))],
            });
        }

        if self.rng.gen_bool(0.3) {
            JsExpr::ObjectCreate {
                proto: Box::new(JsExpr::Literal(LiteralValue::Null)),
                properties,
            }
        } else {
            JsExpr::ObjectLiteral { properties }
        }
    }

    /// Generate dense or sparse array expression.
    pub fn generate_array_expr(&mut self, depth: usize) -> JsExpr {
        let size = self.rng.gen_range(2, 6);
        let mut elements = Vec::with_capacity(size);
        for i in 0..size {
            if i == 1 && self.rng.gen_bool(0.4) {
                // Sparse array hole: [1, , 3]
                elements.push(ArrayElement::Hole);
            } else {
                elements
                    .push(ArrayElement::Dense(self.generate_random_expr(depth.saturating_sub(1))));
            }
        }
        JsExpr::ArrayLiteral { elements }
    }

    /// Generate TypedArray creation expression.
    pub fn generate_typed_array_expr(&mut self, _depth: usize) -> JsExpr {
        let kind = match self.rng.below(4) {
            0 => TypedArrayKind::Float64Array,
            1 => TypedArrayKind::Int32Array,
            2 => TypedArrayKind::Uint8Array,
            _ => TypedArrayKind::ArrayBuffer,
        };
        let size = (self.rng.gen_range(8, 64)) as f64;
        JsExpr::TypedArrayCreation {
            kind,
            size_or_buf: Box::new(JsExpr::Literal(LiteralValue::Number(BoundaryNumber::Custom(
                size,
            )))),
        }
    }

    /// Generate higher-order array callback call expression (forEach, map, filter, etc.).
    pub fn generate_callback_call(&mut self, depth: usize) -> JsExpr {
        let callback_kind = match self.rng.below(8) {
            0 => ArrayCallbackKind::ForEach,
            1 => ArrayCallbackKind::Map,
            2 => ArrayCallbackKind::Filter,
            3 => ArrayCallbackKind::Reduce,
            4 => ArrayCallbackKind::Every,
            5 => ArrayCallbackKind::Some,
            6 => ArrayCallbackKind::Find,
            _ => ArrayCallbackKind::FindIndex,
        };
        let arr_expr = self.generate_array_expr(depth.saturating_sub(1));
        let elem_var = "elem".to_string();
        let idx_var = "idx".to_string();
        let body = vec![JsStmt::Return(Some(JsExpr::Binary {
            op: BinaryOp::Add,
            left: Box::new(JsExpr::Identifier(elem_var.clone())),
            right: Box::new(JsExpr::Identifier(idx_var.clone())),
        }))];

        JsExpr::ArrayCallbackCall {
            array_expr: Box::new(arr_expr),
            callback_kind,
            callback_params: vec![elem_var, idx_var],
            callback_body: body,
        }
    }

    /// Generate string operations (charAt, slice, indexOf, rope string concat).
    pub fn generate_string_op(&mut self, _depth: usize) -> JsExpr {
        let target = Box::new(JsExpr::Literal(LiteralValue::String(
            "BoajitASTMutatorFuzzString".to_string(),
        )));
        match self.rng.below(4) {
            0 => JsExpr::StringOperation {
                op: StringOp::CharAt,
                target,
                args: vec![JsExpr::Literal(LiteralValue::Number(BoundaryNumber::Zero))],
            },
            1 => JsExpr::StringOperation {
                op: StringOp::Slice,
                target,
                args: vec![
                    JsExpr::Literal(LiteralValue::Number(BoundaryNumber::Zero)),
                    JsExpr::Literal(LiteralValue::Number(BoundaryNumber::Custom(5.0))),
                ],
            },
            2 => JsExpr::StringOperation {
                op: StringOp::IndexOf,
                target,
                args: vec![JsExpr::Literal(LiteralValue::String("AST".to_string()))],
            },
            _ => self.generate_rope_string_concat(),
        }
    }

    /// Generate RopeString concatenation (`+`).
    pub fn generate_rope_string_concat(&mut self) -> JsExpr {
        let parts = vec![
            JsExpr::Literal(LiteralValue::String("rope_head_".to_string())),
            JsExpr::Literal(LiteralValue::String("rope_body_".to_string())),
            JsExpr::Literal(LiteralValue::Number(self.generate_boundary_number())),
            JsExpr::Literal(LiteralValue::String("_rope_tail".to_string())),
        ];
        JsExpr::RopeStringConcat { parts }
    }

    /// Generate random expression.
    pub fn generate_random_expr(&mut self, depth: usize) -> JsExpr {
        if depth == 0 || self.rng.gen_bool(0.3) {
            if self.rng.gen_bool(0.6) {
                JsExpr::Literal(LiteralValue::Number(self.generate_boundary_number()))
            } else if self.rng.gen_bool(0.5) {
                JsExpr::Literal(LiteralValue::String(format!("str_{}", self.next_var_name())))
            } else {
                JsExpr::Literal(LiteralValue::Boolean(self.rng.gen_bool(0.5)))
            }
        } else {
            match self.rng.below(9) {
                0 => self.generate_complex_object(depth),
                1 => self.generate_array_expr(depth),
                2 => self.generate_typed_array_expr(depth),
                3 => self.generate_callback_call(depth),
                4 => self.generate_string_op(depth),
                5 => JsExpr::Binary {
                    op: match self.rng.below(6) {
                        0 => BinaryOp::Add,
                        1 => BinaryOp::Sub,
                        2 => BinaryOp::Mul,
                        3 => BinaryOp::Div,
                        4 => BinaryOp::BitAnd,
                        _ => BinaryOp::StrictEq,
                    },
                    left: Box::new(self.generate_random_expr(depth - 1)),
                    right: Box::new(self.generate_random_expr(depth - 1)),
                },
                6 => JsExpr::ArrowFunction {
                    params: vec!["a".to_string(), "b".to_string()],
                    body: JsArrowBody::Expr(Box::new(JsExpr::Binary {
                        op: BinaryOp::Mul,
                        left: Box::new(JsExpr::Identifier("a".to_string())),
                        right: Box::new(JsExpr::Identifier("b".to_string())),
                    })),
                },
                7 => JsExpr::Ternary {
                    condition: Box::new(JsExpr::Literal(LiteralValue::Boolean(true))),
                    then_expr: Box::new(self.generate_random_expr(depth - 1)),
                    else_expr: Box::new(self.generate_random_expr(depth - 1)),
                },
                _ => JsExpr::Unary {
                    op: UnaryOp::Minus,
                    expr: Box::new(self.generate_random_expr(depth - 1)),
                },
            }
        }
    }

    /// Generate random statement.
    pub fn generate_random_stmt(&mut self, depth: usize) -> JsStmt {
        match self.rng.below(8) {
            0 => JsStmt::VarDeclaration {
                name: self.next_var_name(),
                init: Some(self.generate_random_expr(depth.saturating_sub(1))),
                is_const: false,
                is_let: true,
            },
            1 => JsStmt::If {
                condition: JsExpr::Binary {
                    op: BinaryOp::Lt,
                    left: Box::new(JsExpr::Literal(LiteralValue::Number(BoundaryNumber::Zero))),
                    right: Box::new(JsExpr::Literal(LiteralValue::Number(BoundaryNumber::One))),
                },
                then_branch: vec![JsStmt::Expression(
                    self.generate_random_expr(depth.saturating_sub(1)),
                )],
                else_branch: None,
            },
            2 => JsStmt::TryCatchFinally {
                try_block: vec![JsStmt::Expression(
                    self.generate_random_expr(depth.saturating_sub(1)),
                )],
                catch_param: Some("e".to_string()),
                catch_block: Some(vec![JsStmt::VarDeclaration {
                    name: self.next_var_name(),
                    init: Some(JsExpr::Identifier("e".to_string())),
                    is_const: false,
                    is_let: true,
                }]),
                finally_block: None,
            },
            3 => self.generate_random_for_loop_stmt(depth),
            4 => self.generate_random_switch_stmt(),
            5 => JsStmt::ForOfLoop {
                var_name: self.next_var_name(),
                target: self.generate_array_expr(depth.saturating_sub(1)),
                body: vec![JsStmt::Expression(self.generate_random_expr(depth.saturating_sub(1)))],
            },
            6 => {
                let fn_name = format!("fn_{}", self.next_var_name());
                let p1 = self.next_var_name();
                JsStmt::FunctionDecl {
                    name: fn_name,
                    params: vec![p1.clone()],
                    body: vec![JsStmt::Return(Some(JsExpr::Binary {
                        op: BinaryOp::Mul,
                        left: Box::new(JsExpr::Identifier(p1)),
                        right: Box::new(JsExpr::Literal(LiteralValue::Number(
                            BoundaryNumber::Custom(2.0),
                        ))),
                    }))],
                }
            }
            _ => JsStmt::Expression(self.generate_random_expr(depth.saturating_sub(1))),
        }
    }

    pub(super) fn generate_random_for_loop_stmt(&mut self, depth: usize) -> JsStmt {
        let v_name = self.next_var_name();
        let init_stmt = JsStmt::VarDeclaration {
            name: v_name.clone(),
            init: Some(JsExpr::Literal(LiteralValue::Number(BoundaryNumber::Zero))),
            is_const: false,
            is_let: true,
        };
        let cond = JsExpr::Binary {
            op: BinaryOp::Lt,
            left: Box::new(JsExpr::Identifier(v_name.clone())),
            right: Box::new(JsExpr::Literal(LiteralValue::Number(BoundaryNumber::Custom(3.0)))),
        };
        let update = JsExpr::Update { op: UpdateOp::IncrementPost, target: v_name };
        JsStmt::ForLoop {
            init: Some(Box::new(init_stmt)),
            condition: Some(cond),
            update: Some(update),
            body: vec![JsStmt::Expression(self.generate_random_expr(depth.saturating_sub(1)))],
        }
    }

    pub(super) fn generate_random_switch_stmt(&self) -> JsStmt {
        let case1 = JsSwitchCase {
            test: JsExpr::Literal(LiteralValue::Number(BoundaryNumber::Zero)),
            body: vec![JsStmt::Expression(JsExpr::Literal(LiteralValue::String(
                "case0".to_string(),
            )))],
        };
        let case2 = JsSwitchCase {
            test: JsExpr::Literal(LiteralValue::Number(BoundaryNumber::One)),
            body: vec![JsStmt::Expression(JsExpr::Literal(LiteralValue::String(
                "case1".to_string(),
            )))],
        };
        JsStmt::Switch {
            discriminant: JsExpr::Literal(LiteralValue::Number(BoundaryNumber::One)),
            cases: vec![case1, case2],
            default_case: Some(vec![JsStmt::Expression(JsExpr::Literal(LiteralValue::String(
                "def".to_string(),
            )))]),
        }
    }

    // =========================================================================
    // MUTATION OPERATORS
    // =========================================================================

    /// Mutation Operator 1: Insert Statement.
    /// Inserts a new randomly generated statement into the AST.
    pub fn insert_statement(&mut self, ast: &mut JsAst) {
        let new_stmt = self.generate_random_stmt(2);
        let pos = if ast.statements.is_empty() {
            0
        } else {
            self.rng.gen_range(0, ast.statements.len() + 1)
        };
        if pos >= ast.statements.len() {
            ast.statements.push(new_stmt);
        } else {
            ast.statements.insert(pos, new_stmt);
        }
    }

    /// Mutation Operator 2: Mutate Expression.
    /// Mutates an expression node in the AST (changing binary op, wrapping in unary, etc.).
    pub fn mutate_expression(&mut self, ast: &mut JsAst) {
        if ast.statements.is_empty() {
            self.insert_statement(ast);
            return;
        }

        let mut mutated = false;
        for stmt in &mut ast.statements {
            if self.rng.gen_bool(0.4) {
                self.mutate_stmt_expression(stmt);
                mutated = true;
                break;
            }
        }

        if !mutated {
            if let Some(stmt) = self.rng.choose_mut(&mut ast.statements) {
                self.mutate_stmt_expression(stmt);
            }
        }
    }

    pub(super) fn mutate_stmt_expression(&mut self, stmt: &mut JsStmt) {
        match stmt {
            JsStmt::Expression(e) => self.mutate_expr_node(e),
            JsStmt::VarDeclaration { init: Some(i), .. } => self.mutate_expr_node(i),
            JsStmt::If { condition, .. } => self.mutate_expr_node(condition),
            JsStmt::WhileLoop { body, .. } | JsStmt::DoWhileLoop { body, .. } => {
                if let Some(s) = self.rng.choose_mut(body) {
                    self.mutate_stmt_expression(s);
                }
            }
            JsStmt::Return(Some(e)) => self.mutate_expr_node(e),
            JsStmt::Throw(e) => self.mutate_expr_node(e),
            JsStmt::Block(stmts) => {
                if let Some(s) = self.rng.choose_mut(stmts) {
                    self.mutate_stmt_expression(s);
                }
            }
            _ => {
                let new_expr = self.generate_random_expr(2);
                *stmt = JsStmt::Expression(new_expr);
            }
        }
    }

    pub(super) fn mutate_expr_node(&mut self, expr: &mut JsExpr) {
        match expr {
            JsExpr::Binary { op, left, right } => {
                if self.rng.gen_bool(0.5) {
                    *op = match self.rng.below(7) {
                        0 => BinaryOp::Add,
                        1 => BinaryOp::Sub,
                        2 => BinaryOp::Mul,
                        3 => BinaryOp::Div,
                        4 => BinaryOp::BitAnd,
                        5 => BinaryOp::StrictEq,
                        _ => BinaryOp::NullishCoalescing,
                    };
                } else {
                    std::mem::swap(left, right);
                }
            }
            JsExpr::Literal(lit) => {
                self.mutate_literal_node(lit);
            }
            JsExpr::Unary { op, expr: inner } => {
                *op = match self.rng.below(4) {
                    0 => UnaryOp::Not,
                    1 => UnaryOp::Minus,
                    2 => UnaryOp::Typeof,
                    _ => UnaryOp::BitNot,
                };
                self.mutate_expr_node(inner);
            }
            _ => {
                let new_inner = std::mem::replace(expr, JsExpr::Literal(LiteralValue::Undefined));
                *expr = JsExpr::Unary {
                    op: UnaryOp::Not,
                    expr: Box::new(JsExpr::Unary { op: UnaryOp::Not, expr: Box::new(new_inner) }),
                };
            }
        }
    }

    /// Mutation Operator 3: Mutate Literal.
    /// Replaces literals in the AST with boundary numbers or special constants.
    pub fn mutate_literal(&mut self, ast: &mut JsAst) {
        if ast.statements.is_empty() {
            self.insert_statement(ast);
            return;
        }

        let mut mutated = false;
        for stmt in &mut ast.statements {
            if let JsStmt::VarDeclaration { init: Some(JsExpr::Literal(lit)), .. } = stmt {
                self.mutate_literal_node(lit);
                mutated = true;
                break;
            } else if let JsStmt::Expression(JsExpr::Literal(lit)) = stmt {
                self.mutate_literal_node(lit);
                mutated = true;
                break;
            }
        }

        if !mutated {
            // Add a new boundary literal declaration
            let vname = self.next_var_name();
            let b_num = self.generate_boundary_number();
            ast.statements.push(JsStmt::VarDeclaration {
                name: vname,
                init: Some(JsExpr::Literal(LiteralValue::Number(b_num))),
                is_const: false,
                is_let: true,
            });
        }
    }

    pub(super) fn mutate_literal_node(&mut self, lit: &mut LiteralValue) {
        let b = self.generate_boundary_number();
        *lit = match self.rng.below(4) {
            0 => LiteralValue::Number(b),
            1 => LiteralValue::String(b.to_js_script()),
            2 => LiteralValue::BigInt(0x7FFF_FFFF_FFFF_FFFF_i128),
            _ => LiteralValue::Null,
        };
    }

    /// Mutation Operator 4: Wrap in Try-Catch.
    /// Wraps statements into a try-catch-finally block.
    pub fn wrap_in_try_catch(&mut self, ast: &mut JsAst) {
        if ast.statements.is_empty() {
            self.insert_statement(ast);
        }

        let target_stmts = std::mem::take(&mut ast.statements);
        let catch_param = "err_fuzz".to_string();
        let catch_body = vec![JsStmt::VarDeclaration {
            name: self.next_var_name(),
            init: Some(JsExpr::Identifier(catch_param.clone())),
            is_const: false,
            is_let: true,
        }];

        let try_stmt = JsStmt::TryCatchFinally {
            try_block: target_stmts,
            catch_param: Some(catch_param),
            catch_block: Some(catch_body),
            finally_block: if self.rng.gen_bool(0.3) {
                Some(vec![JsStmt::Expression(JsExpr::Literal(LiteralValue::String(
                    "finally_done".to_string(),
                )))])
            } else {
                None
            },
        };

        ast.statements = vec![try_stmt];
    }

    /// Mutation Operator 5: Wrap in Loop.
    /// Wraps statements in a loop (for, while, do-while, for-in, for-of).
    pub fn wrap_in_loop(&mut self, ast: &mut JsAst) {
        if ast.statements.is_empty() {
            self.insert_statement(ast);
        }

        let inner_stmts = std::mem::take(&mut ast.statements);
        let loop_type = self.rng.below(4);

        let loop_stmt = match loop_type {
            0 => {
                let vname = self.next_var_name();
                let init = JsStmt::VarDeclaration {
                    name: vname.clone(),
                    init: Some(JsExpr::Literal(LiteralValue::Number(BoundaryNumber::Zero))),
                    is_const: false,
                    is_let: true,
                };
                let cond = JsExpr::Binary {
                    op: BinaryOp::Lt,
                    left: Box::new(JsExpr::Identifier(vname.clone())),
                    right: Box::new(JsExpr::Literal(LiteralValue::Number(BoundaryNumber::Custom(
                        4.0,
                    )))),
                };
                let up = JsExpr::Update { op: UpdateOp::IncrementPost, target: vname };
                JsStmt::ForLoop {
                    init: Some(Box::new(init)),
                    condition: Some(cond),
                    update: Some(up),
                    body: inner_stmts,
                }
            }
            1 => {
                let cond = JsExpr::Literal(LiteralValue::Boolean(false));
                JsStmt::WhileLoop { condition: cond, body: inner_stmts }
            }
            2 => {
                let var_name = self.next_var_name();
                let target = JsExpr::ArrayLiteral {
                    elements: vec![
                        ArrayElement::Dense(JsExpr::Literal(LiteralValue::Number(
                            BoundaryNumber::One,
                        ))),
                        ArrayElement::Dense(JsExpr::Literal(LiteralValue::Number(
                            BoundaryNumber::MaxSafeInteger,
                        ))),
                    ],
                };
                JsStmt::ForOfLoop { var_name, target, body: inner_stmts }
            }
            _ => {
                let var_name = self.next_var_name();
                let target = JsExpr::ObjectLiteral {
                    properties: vec![ObjectProperty::KeyValue {
                        key: "key_fuzz".to_string(),
                        value: JsExpr::Literal(LiteralValue::Number(BoundaryNumber::MaxInt32)),
                    }],
                };
                JsStmt::ForInLoop { var_name, target, body: inner_stmts }
            }
        };

        ast.statements = vec![loop_stmt];
    }

    /// Mutation Operator 6: Add Accessor Property.
    /// Adds a getter, setter, or prototype property to an object in the AST.
    pub fn add_accessor_property(&mut self, ast: &mut JsAst) {
        let obj_name = self.next_var_name();
        let g_key = format!("get_{}", self.next_var_name());
        let s_key = format!("set_{}", self.next_var_name());
        let b_num = self.generate_boundary_number();

        let getter = ObjectProperty::Getter {
            key: g_key,
            body: vec![JsStmt::Return(Some(JsExpr::Literal(LiteralValue::Number(b_num))))],
        };
        let setter = ObjectProperty::Setter {
            key: s_key,
            param: "v".to_string(),
            body: vec![JsStmt::Expression(JsExpr::Assignment {
                target: format!("{obj_name}_val"),
                value: Box::new(JsExpr::Identifier("v".to_string())),
            })],
        };

        let obj_decl = JsStmt::VarDeclaration {
            name: obj_name,
            init: Some(JsExpr::ObjectLiteral { properties: vec![getter, setter] }),
            is_const: false,
            is_let: true,
        };

        ast.statements.push(obj_decl);
    }

    /// Mutation Operator 7: Add TypedArray Access.
    /// Inserts TypedArray creation and element read/write operations into the AST.
    pub fn add_typed_array_access(&mut self, ast: &mut JsAst) {
        let buf_var = self.next_var_name();
        let arr_var = self.next_var_name();
        let kind = match self.rng.below(3) {
            0 => TypedArrayKind::Float64Array,
            1 => TypedArrayKind::Int32Array,
            _ => TypedArrayKind::Uint8Array,
        };

        let buf_stmt = JsStmt::VarDeclaration {
            name: buf_var.clone(),
            init: Some(JsExpr::TypedArrayCreation {
                kind: TypedArrayKind::ArrayBuffer,
                size_or_buf: Box::new(JsExpr::Literal(LiteralValue::Number(
                    BoundaryNumber::Custom(32.0),
                ))),
            }),
            is_const: false,
            is_let: true,
        };

        let arr_stmt = JsStmt::VarDeclaration {
            name: arr_var.clone(),
            init: Some(JsExpr::TypedArrayCreation {
                kind,
                size_or_buf: Box::new(JsExpr::Identifier(buf_var)),
            }),
            is_const: false,
            is_let: true,
        };

        let write_access = JsStmt::Expression(JsExpr::TypedArrayAccess {
            kind,
            array_var: arr_var.clone(),
            index: Box::new(JsExpr::Literal(LiteralValue::Number(BoundaryNumber::Zero))),
            value: Some(Box::new(JsExpr::Literal(LiteralValue::Number(
                BoundaryNumber::MaxSafeInteger,
            )))),
        });

        let read_var = self.next_var_name();
        let read_access = JsStmt::VarDeclaration {
            name: read_var,
            init: Some(JsExpr::TypedArrayAccess {
                kind,
                array_var: arr_var,
                index: Box::new(JsExpr::Literal(LiteralValue::Number(BoundaryNumber::Zero))),
                value: None,
            }),
            is_const: false,
            is_let: true,
        };

        ast.statements.push(buf_stmt);
        ast.statements.push(arr_stmt);
        ast.statements.push(write_access);
        ast.statements.push(read_access);
    }

    /// Mutation Operator 8: Add BigInt operations (literals, asIntN, asUintN, mixed arithmetic, coercion).
    pub fn add_bigint_operations(&mut self, ast: &mut JsAst) {
        let b1_var = self.next_var_name();
        let b2_var = self.next_var_name();
        let val1 = (self.rng.next_u64() % 1_000_000_000) as i128;
        let val2 = (self.rng.next_u64() % 1_000_000_000) as i128;

        let decl1 = JsStmt::VarDeclaration {
            name: b1_var.clone(),
            init: Some(JsExpr::Literal(LiteralValue::BigInt(val1))),
            is_const: false,
            is_let: true,
        };

        let decl2 = JsStmt::VarDeclaration {
            name: b2_var.clone(),
            init: Some(JsExpr::Literal(LiteralValue::BigInt(val2))),
            is_const: false,
            is_let: true,
        };

        // BigInt.asIntN(64, b1 * b2)
        let as_int = JsStmt::VarDeclaration {
            name: self.next_var_name(),
            init: Some(JsExpr::BigIntOp(BigIntOpKind::AsIntN {
                bits: 64,
                expr: Box::new(JsExpr::BigIntOp(BigIntOpKind::MixedArithmetic {
                    op: BinaryOp::Mul,
                    left: Box::new(JsExpr::Identifier(b1_var.clone())),
                    right: Box::new(JsExpr::Identifier(b2_var.clone())),
                })),
            })),
            is_const: false,
            is_let: true,
        };

        // BigInt.asUintN(32, b1 + 50n)
        let as_uint = JsStmt::VarDeclaration {
            name: self.next_var_name(),
            init: Some(JsExpr::BigIntOp(BigIntOpKind::AsUintN {
                bits: 32,
                expr: Box::new(JsExpr::BigIntOp(BigIntOpKind::MixedArithmetic {
                    op: BinaryOp::Add,
                    left: Box::new(JsExpr::Identifier(b1_var.clone())),
                    right: Box::new(JsExpr::Literal(LiteralValue::BigInt(50))),
                })),
            })),
            is_const: false,
            is_let: true,
        };

        // Coercion: BigInt(12345) + b1
        let coercion_expr = JsStmt::VarDeclaration {
            name: self.next_var_name(),
            init: Some(JsExpr::Binary {
                op: BinaryOp::Add,
                left: Box::new(JsExpr::BigIntOp(BigIntOpKind::Coercion(Box::new(
                    JsExpr::Literal(LiteralValue::Number(BoundaryNumber::Custom(12345.0))),
                )))),
                right: Box::new(JsExpr::Identifier(b1_var)),
            }),
            is_const: false,
            is_let: true,
        };

        ast.statements.push(decl1);
        ast.statements.push(decl2);
        ast.statements.push(as_int);
        ast.statements.push(as_uint);
        ast.statements.push(coercion_expr);
    }

    /// Mutation Operator 9: Add RegExp operations (literals, constructor, match, split, replace with callback).
    pub fn add_regexp_operations(&mut self, ast: &mut JsAst) {
        let re_var = self.next_var_name();
        let re_ctor_var = self.next_var_name();
        let str_var = self.next_var_name();

        let str_decl = JsStmt::VarDeclaration {
            name: str_var.clone(),
            init: Some(JsExpr::Literal(LiteralValue::String(
                "fuzz_test_123_regexp_match_456".to_string(),
            ))),
            is_const: false,
            is_let: true,
        };

        let re_literal = JsStmt::VarDeclaration {
            name: re_var.clone(),
            init: Some(JsExpr::Literal(LiteralValue::RegExp {
                pattern: "([a-z]+)_(\\d+)".to_string(),
                flags: "gim".to_string(),
            })),
            is_const: false,
            is_let: true,
        };

        let re_ctor = JsStmt::VarDeclaration {
            name: re_ctor_var.clone(),
            init: Some(JsExpr::RegExpOp(RegExpOp::Constructor {
                pattern: Box::new(JsExpr::Literal(LiteralValue::String("\\d+".to_string()))),
                flags: Some(Box::new(JsExpr::Literal(LiteralValue::String("g".to_string())))),
            })),
            is_const: false,
            is_let: true,
        };

        let match_op = JsStmt::VarDeclaration {
            name: self.next_var_name(),
            init: Some(JsExpr::RegExpOp(RegExpOp::Match {
                target: Box::new(JsExpr::Identifier(str_var.clone())),
                regex: Box::new(JsExpr::Identifier(re_var.clone())),
            })),
            is_const: false,
            is_let: true,
        };

        let split_op = JsStmt::VarDeclaration {
            name: self.next_var_name(),
            init: Some(JsExpr::RegExpOp(RegExpOp::Split {
                target: Box::new(JsExpr::Identifier(str_var.clone())),
                regex_or_sep: Box::new(JsExpr::Identifier(re_ctor_var)),
            })),
            is_const: false,
            is_let: true,
        };

        let replace_cb_op = JsStmt::VarDeclaration {
            name: self.next_var_name(),
            init: Some(JsExpr::RegExpOp(RegExpOp::ReplaceWithCallback {
                target: Box::new(JsExpr::Identifier(str_var)),
                regex: Box::new(JsExpr::Identifier(re_var)),
                params: vec!["match".to_string(), "p1".to_string(), "p2".to_string()],
                body: vec![JsStmt::Return(Some(JsExpr::Binary {
                    op: BinaryOp::Add,
                    left: Box::new(JsExpr::Identifier("p1".to_string())),
                    right: Box::new(JsExpr::Identifier("p2".to_string())),
                }))],
            })),
            is_const: false,
            is_let: true,
        };

        ast.statements.push(str_decl);
        ast.statements.push(re_literal);
        ast.statements.push(re_ctor);
        ast.statements.push(match_op);
        ast.statements.push(split_op);
        ast.statements.push(replace_cb_op);
    }
}
