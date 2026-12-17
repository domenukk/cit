use super::*;

impl AstMutator {
    pub(super) fn build_proxy_handler_traps() -> Vec<ObjectProperty> {
        let mut traps = Self::build_property_proxy_traps();
        traps.extend(Self::build_callable_and_meta_proxy_traps());
        traps
    }

    pub(super) fn build_property_proxy_traps() -> Vec<ObjectProperty> {
        vec![
            ObjectProperty::Method {
                key: "get".to_string(),
                params: vec!["target".to_string(), "prop".to_string(), "receiver".to_string()],
                body: vec![JsStmt::Return(Some(JsExpr::ReflectCall(ReflectOpKind::Get {
                    target: Box::new(JsExpr::Identifier("target".to_string())),
                    key: Box::new(JsExpr::Identifier("prop".to_string())),
                })))],
            },
            ObjectProperty::Method {
                key: "set".to_string(),
                params: vec![
                    "target".to_string(),
                    "prop".to_string(),
                    "value".to_string(),
                    "receiver".to_string(),
                ],
                body: vec![JsStmt::Return(Some(JsExpr::ReflectCall(ReflectOpKind::Set {
                    target: Box::new(JsExpr::Identifier("target".to_string())),
                    key: Box::new(JsExpr::Identifier("prop".to_string())),
                    value: Box::new(JsExpr::Identifier("value".to_string())),
                })))],
            },
            ObjectProperty::Method {
                key: "has".to_string(),
                params: vec!["target".to_string(), "prop".to_string()],
                body: vec![JsStmt::Return(Some(JsExpr::ReflectCall(ReflectOpKind::Has {
                    target: Box::new(JsExpr::Identifier("target".to_string())),
                    key: Box::new(JsExpr::Identifier("prop".to_string())),
                })))],
            },
            ObjectProperty::Method {
                key: "deleteProperty".to_string(),
                params: vec!["target".to_string(), "prop".to_string()],
                body: vec![JsStmt::Return(Some(JsExpr::ReflectCall(
                    ReflectOpKind::DeleteProperty {
                        target: Box::new(JsExpr::Identifier("target".to_string())),
                        key: Box::new(JsExpr::Identifier("prop".to_string())),
                    },
                )))],
            },
        ]
    }

    pub(super) fn build_callable_and_meta_proxy_traps() -> Vec<ObjectProperty> {
        vec![
            ObjectProperty::Method {
                key: "apply".to_string(),
                params: vec!["target".to_string(), "thisArg".to_string(), "argList".to_string()],
                body: vec![JsStmt::Return(Some(JsExpr::ReflectCall(ReflectOpKind::Apply {
                    target: Box::new(JsExpr::Identifier("target".to_string())),
                    this_arg: Box::new(JsExpr::Identifier("thisArg".to_string())),
                    args: Box::new(JsExpr::Identifier("argList".to_string())),
                })))],
            },
            ObjectProperty::Method {
                key: "construct".to_string(),
                params: vec!["target".to_string(), "argList".to_string(), "newTarget".to_string()],
                body: vec![JsStmt::Return(Some(JsExpr::ObjectLiteral { properties: vec![] }))],
            },
            ObjectProperty::Method {
                key: "ownKeys".to_string(),
                params: vec!["target".to_string()],
                body: vec![JsStmt::Return(Some(JsExpr::ReflectCall(ReflectOpKind::OwnKeys {
                    target: Box::new(JsExpr::Identifier("target".to_string())),
                })))],
            },
            ObjectProperty::Method {
                key: "getOwnPropertyDescriptor".to_string(),
                params: vec!["target".to_string(), "prop".to_string()],
                body: vec![JsStmt::Return(Some(JsExpr::ObjectLiteral {
                    properties: vec![
                        ObjectProperty::KeyValue {
                            key: "value".to_string(),
                            value: JsExpr::Literal(LiteralValue::Number(BoundaryNumber::Custom(
                                42.0,
                            ))),
                        },
                        ObjectProperty::KeyValue {
                            key: "configurable".to_string(),
                            value: JsExpr::Literal(LiteralValue::Boolean(true)),
                        },
                    ],
                }))],
            },
        ]
    }

    /// Mutation Operator 10: Add Proxy and Reflect traps (get, set, has, deleteProperty, apply, construct, ownKeys).
    pub fn add_proxy_reflect_traps(&mut self, ast: &mut JsAst) {
        let target_var = self.next_var_name();
        let proxy_var = self.next_var_name();

        let fn_target = JsStmt::VarDeclaration {
            name: target_var.clone(),
            init: Some(JsExpr::ArrowFunction {
                params: vec!["x".to_string()],
                body: JsArrowBody::Expr(Box::new(JsExpr::Identifier("x".to_string()))),
            }),
            is_const: false,
            is_let: true,
        };

        let proxy_decl = JsStmt::VarDeclaration {
            name: proxy_var.clone(),
            init: Some(JsExpr::ProxyCreation {
                target: Box::new(JsExpr::Identifier(target_var)),
                handler_properties: Self::build_proxy_handler_traps(),
            }),
            is_const: false,
            is_let: true,
        };

        ast.statements.push(fn_target);
        ast.statements.push(proxy_decl);
        ast.statements.push(JsStmt::Expression(JsExpr::PropertyAccess {
            object: Box::new(JsExpr::Identifier(proxy_var.clone())),
            property: "fuzz_prop".to_string(),
        }));
        ast.statements.push(JsStmt::Expression(JsExpr::Assignment {
            target: format!("{proxy_var}.fuzz_prop"),
            value: Box::new(JsExpr::Literal(LiteralValue::Number(BoundaryNumber::One))),
        }));
        ast.statements.push(JsStmt::Expression(JsExpr::ReflectCall(ReflectOpKind::Has {
            target: Box::new(JsExpr::Identifier(proxy_var.clone())),
            key: Box::new(JsExpr::Literal(LiteralValue::String("fuzz_prop".to_string()))),
        })));
        ast.statements.push(JsStmt::Expression(JsExpr::ReflectCall(
            ReflectOpKind::DeleteProperty {
                target: Box::new(JsExpr::Identifier(proxy_var.clone())),
                key: Box::new(JsExpr::Literal(LiteralValue::String("fuzz_prop".to_string()))),
            },
        )));
        ast.statements.push(JsStmt::Expression(JsExpr::FunctionCall {
            callee: Box::new(JsExpr::Identifier(proxy_var.clone())),
            args: vec![JsExpr::Literal(LiteralValue::Number(BoundaryNumber::Custom(42.0)))],
        }));
        ast.statements.push(JsStmt::Expression(JsExpr::ReflectCall(ReflectOpKind::OwnKeys {
            target: Box::new(JsExpr::Identifier(proxy_var.clone())),
        })));
        ast.statements.push(JsStmt::Expression(JsExpr::FunctionCall {
            callee: Box::new(JsExpr::PropertyAccess {
                object: Box::new(JsExpr::Identifier("Object".to_string())),
                property: "getOwnPropertyDescriptor".to_string(),
            }),
            args: vec![
                JsExpr::Identifier(proxy_var),
                JsExpr::Literal(LiteralValue::String("fuzz_prop".to_string())),
            ],
        }));
    }

    pub(super) fn append_weak_collection_stmts(
        &mut self,
        ast: &mut JsAst,
        key_obj_var: &str,
        wm_var: String,
        ws_var: String,
    ) {
        ast.statements.push(JsStmt::VarDeclaration {
            name: wm_var.clone(),
            init: Some(JsExpr::CollectionCreation {
                kind: CollectionKind::WeakMap,
                initial_entries: vec![],
            }),
            is_const: false,
            is_let: true,
        });
        ast.statements.push(JsStmt::Expression(JsExpr::CollectionCall {
            collection_var: wm_var,
            method: "set".to_string(),
            args: vec![
                JsExpr::Identifier(key_obj_var.to_string()),
                JsExpr::Literal(LiteralValue::String("wm_val".to_string())),
            ],
        }));
        ast.statements.push(JsStmt::VarDeclaration {
            name: ws_var.clone(),
            init: Some(JsExpr::CollectionCreation {
                kind: CollectionKind::WeakSet,
                initial_entries: vec![],
            }),
            is_const: false,
            is_let: true,
        });
        ast.statements.push(JsStmt::Expression(JsExpr::CollectionCall {
            collection_var: ws_var,
            method: "add".to_string(),
            args: vec![JsExpr::Identifier(key_obj_var.to_string())],
        }));
    }

    pub(super) fn append_collection_iteration_stmts(
        &mut self,
        ast: &mut JsAst,
        map_var: String,
        set_var: String,
    ) {
        let loop_item_var = self.next_var_name();
        let map_for_of = JsStmt::ForOfLoop {
            var_name: loop_item_var.clone(),
            target: JsExpr::Identifier(map_var.clone()),
            body: vec![
                JsStmt::Expression(JsExpr::CollectionCall {
                    collection_var: map_var.clone(),
                    method: "has".to_string(),
                    args: vec![JsExpr::ComputedAccess {
                        object: Box::new(JsExpr::Identifier(loop_item_var.clone())),
                        key: Box::new(JsExpr::Literal(LiteralValue::Number(BoundaryNumber::Zero))),
                    }],
                }),
                JsStmt::Expression(JsExpr::CollectionCall {
                    collection_var: map_var,
                    method: "get".to_string(),
                    args: vec![JsExpr::ComputedAccess {
                        object: Box::new(JsExpr::Identifier(loop_item_var)),
                        key: Box::new(JsExpr::Literal(LiteralValue::Number(BoundaryNumber::Zero))),
                    }],
                }),
            ],
        };
        let set_foreach = JsStmt::Expression(JsExpr::CollectionCall {
            collection_var: set_var.clone(),
            method: "forEach".to_string(),
            args: vec![JsExpr::ArrowFunction {
                params: vec!["item".to_string()],
                body: JsArrowBody::Block(vec![JsStmt::Expression(JsExpr::CollectionCall {
                    collection_var: set_var,
                    method: "has".to_string(),
                    args: vec![JsExpr::Identifier("item".to_string())],
                })]),
            }],
        });
        ast.statements.push(map_for_of);
        ast.statements.push(set_foreach);
    }

    /// Mutation Operator 11: Add Map, Set, WeakMap, WeakSet with dynamic element insertion and deletion during iteration.
    pub fn add_collection_operations(&mut self, ast: &mut JsAst) {
        let map_var = self.next_var_name();
        let set_var = self.next_var_name();
        let wm_var = self.next_var_name();
        let ws_var = self.next_var_name();
        let key_obj_var = self.next_var_name();

        ast.statements.push(JsStmt::VarDeclaration {
            name: key_obj_var.clone(),
            init: Some(JsExpr::ObjectLiteral { properties: vec![] }),
            is_const: false,
            is_let: true,
        });
        ast.statements.push(JsStmt::VarDeclaration {
            name: map_var.clone(),
            init: Some(JsExpr::CollectionCreation {
                kind: CollectionKind::Map,
                initial_entries: vec![],
            }),
            is_const: false,
            is_let: true,
        });
        for (k, v) in [("key1", 100.0), ("key2", 200.0)] {
            ast.statements.push(JsStmt::Expression(JsExpr::CollectionCall {
                collection_var: map_var.clone(),
                method: "set".to_string(),
                args: vec![
                    JsExpr::Literal(LiteralValue::String(k.to_string())),
                    JsExpr::Literal(LiteralValue::Number(BoundaryNumber::Custom(v))),
                ],
            }));
        }
        ast.statements.push(JsStmt::VarDeclaration {
            name: set_var.clone(),
            init: Some(JsExpr::CollectionCreation {
                kind: CollectionKind::Set,
                initial_entries: vec![],
            }),
            is_const: false,
            is_let: true,
        });
        for num in [BoundaryNumber::One, BoundaryNumber::Custom(2.0)] {
            ast.statements.push(JsStmt::Expression(JsExpr::CollectionCall {
                collection_var: set_var.clone(),
                method: "add".to_string(),
                args: vec![JsExpr::Literal(LiteralValue::Number(num))],
            }));
        }

        let set_keys_var = self.next_var_name();
        ast.statements.push(JsStmt::VarDeclaration {
            name: set_keys_var.clone(),
            init: Some(JsExpr::CollectionCall {
                collection_var: set_var.clone(),
                method: "keys".to_string(),
                args: vec![],
            }),
            is_const: false,
            is_let: true,
        });
        ast.statements.push(JsStmt::Expression(JsExpr::CollectionCall {
            collection_var: set_keys_var,
            method: "next".to_string(),
            args: vec![],
        }));

        self.append_weak_collection_stmts(ast, &key_obj_var, wm_var, ws_var);
        self.append_collection_iteration_stmts(ast, map_var, set_var);
    }

    pub(super) fn build_symbol_iterator_property() -> ObjectProperty {
        ObjectProperty::ComputedSymbolMethod {
            symbol_expr: JsExpr::WellKnownSymbol(WellKnownSymbol::Iterator),
            params: vec![],
            body: vec![
                JsStmt::VarDeclaration {
                    name: "idx".to_string(),
                    init: Some(JsExpr::Literal(LiteralValue::Number(BoundaryNumber::Zero))),
                    is_const: false,
                    is_let: true,
                },
                JsStmt::Return(Some(JsExpr::ObjectLiteral {
                    properties: vec![ObjectProperty::Method {
                        key: "next".to_string(),
                        params: vec![],
                        body: vec![
                            JsStmt::VarDeclaration {
                                name: "done_val".to_string(),
                                init: Some(JsExpr::Binary {
                                    op: BinaryOp::Gt,
                                    left: Box::new(JsExpr::Identifier("idx".to_string())),
                                    right: Box::new(JsExpr::Literal(LiteralValue::Number(
                                        BoundaryNumber::Custom(2.0),
                                    ))),
                                }),
                                is_const: false,
                                is_let: true,
                            },
                            JsStmt::Expression(JsExpr::Update {
                                op: UpdateOp::IncrementPost,
                                target: "idx".to_string(),
                            }),
                            JsStmt::Return(Some(JsExpr::ObjectLiteral {
                                properties: vec![
                                    ObjectProperty::KeyValue {
                                        key: "value".to_string(),
                                        value: JsExpr::Identifier("idx".to_string()),
                                    },
                                    ObjectProperty::KeyValue {
                                        key: "done".to_string(),
                                        value: JsExpr::Identifier("done_val".to_string()),
                                    },
                                ],
                            })),
                        ],
                    }],
                })),
            ],
        }
    }

    /// Mutation Operator 12: Add Symbol and well-known symbols (Symbol.toPrimitive, Symbol.iterator, Symbol.toStringTag, etc.).
    pub fn add_symbol_operations(&mut self, ast: &mut JsAst) {
        let sym1_var = self.next_var_name();
        let sym2_var = self.next_var_name();
        let key_var = self.next_var_name();
        let obj_var = self.next_var_name();

        let sym1_decl = JsStmt::VarDeclaration {
            name: sym1_var.clone(),
            init: Some(JsExpr::SymbolCreation { description: Some("custom_symbol".to_string()) }),
            is_const: false,
            is_let: true,
        };
        let sym2_decl = JsStmt::VarDeclaration {
            name: sym2_var.clone(),
            init: Some(JsExpr::SymbolFor { key: "global_fuzz_key".to_string() }),
            is_const: false,
            is_let: true,
        };
        let key_decl = JsStmt::VarDeclaration {
            name: key_var,
            init: Some(JsExpr::SymbolKeyFor {
                symbol_expr: Box::new(JsExpr::Identifier(sym2_var)),
            }),
            is_const: false,
            is_let: true,
        };
        let obj_decl = JsStmt::VarDeclaration {
            name: obj_var.clone(),
            init: Some(JsExpr::ObjectLiteral {
                properties: vec![
                    ObjectProperty::ComputedSymbolMethod {
                        symbol_expr: JsExpr::WellKnownSymbol(WellKnownSymbol::ToPrimitive),
                        params: vec!["hint".to_string()],
                        body: vec![
                            JsStmt::If {
                                condition: JsExpr::Binary {
                                    op: BinaryOp::StrictEq,
                                    left: Box::new(JsExpr::Identifier("hint".to_string())),
                                    right: Box::new(JsExpr::Literal(LiteralValue::String(
                                        "number".to_string(),
                                    ))),
                                },
                                then_branch: vec![JsStmt::Return(Some(JsExpr::Literal(
                                    LiteralValue::Number(BoundaryNumber::Custom(42.0)),
                                )))],
                                else_branch: None,
                            },
                            JsStmt::Return(Some(JsExpr::Literal(LiteralValue::String(
                                "prim_val".to_string(),
                            )))),
                        ],
                    },
                    ObjectProperty::ComputedSymbolKey {
                        symbol_expr: JsExpr::WellKnownSymbol(WellKnownSymbol::ToStringTag),
                        value: JsExpr::Literal(LiteralValue::String("FuzzCustomTag".to_string())),
                    },
                    ObjectProperty::ComputedSymbolKey {
                        symbol_expr: JsExpr::WellKnownSymbol(WellKnownSymbol::IsConcatSpreadable),
                        value: JsExpr::Literal(LiteralValue::Boolean(true)),
                    },
                    Self::build_symbol_iterator_property(),
                ],
            }),
            is_const: false,
            is_let: true,
        };
        let custom_access = JsStmt::Expression(JsExpr::Assignment {
            target: format!("{obj_var}[{sym1_var}]"),
            value: Box::new(JsExpr::Literal(LiteralValue::Number(BoundaryNumber::MaxSafeInteger))),
        });

        ast.statements.push(sym1_decl);
        ast.statements.push(sym2_decl);
        ast.statements.push(key_decl);
        ast.statements.push(obj_decl);
        ast.statements.push(custom_access);
    }

    /// Mutation Operator 13: Add Object.defineProperty, defineProperties, freeze, seal, preventExtensions, getOwnPropertyDescriptor.
    pub fn add_object_meta_operations(&mut self, ast: &mut JsAst) {
        let obj_var = self.next_var_name();

        let obj_decl = JsStmt::VarDeclaration {
            name: obj_var.clone(),
            init: Some(JsExpr::ObjectLiteral { properties: vec![] }),
            is_const: false,
            is_let: true,
        };

        let def_prop_data = JsStmt::Expression(JsExpr::ObjectDefineProperty {
            object: Box::new(JsExpr::Identifier(obj_var.clone())),
            property: Box::new(JsExpr::Literal(LiteralValue::String("prop_data".to_string()))),
            descriptor: PropertyDescriptor {
                value: Some(Box::new(JsExpr::Literal(LiteralValue::Number(
                    BoundaryNumber::Custom(123.0),
                )))),
                writable: Some(true),
                enumerable: Some(true),
                configurable: Some(true),
                get: None,
                set: None,
            },
        });

        let def_prop_accessor = JsStmt::Expression(JsExpr::ObjectDefineProperty {
            object: Box::new(JsExpr::Identifier(obj_var.clone())),
            property: Box::new(JsExpr::Literal(LiteralValue::String("prop_acc".to_string()))),
            descriptor: PropertyDescriptor {
                value: None,
                writable: None,
                enumerable: Some(true),
                configurable: Some(true),
                get: Some(vec![JsStmt::Return(Some(JsExpr::Literal(LiteralValue::Number(
                    BoundaryNumber::Custom(456.0),
                ))))]),
                set: Some((
                    "v".to_string(),
                    vec![JsStmt::Expression(JsExpr::Literal(LiteralValue::String(
                        "set_noop".to_string(),
                    )))],
                )),
            },
        });

        let def_props = JsStmt::Expression(JsExpr::ObjectDefineProperties {
            object: Box::new(JsExpr::Identifier(obj_var.clone())),
            descriptors_obj: Box::new(JsExpr::ObjectLiteral {
                properties: vec![ObjectProperty::KeyValue {
                    key: "prop_multi".to_string(),
                    value: JsExpr::ObjectLiteral {
                        properties: vec![
                            ObjectProperty::KeyValue {
                                key: "value".to_string(),
                                value: JsExpr::Literal(LiteralValue::Number(
                                    BoundaryNumber::Custom(789.0),
                                )),
                            },
                            ObjectProperty::KeyValue {
                                key: "writable".to_string(),
                                value: JsExpr::Literal(LiteralValue::Boolean(true)),
                            },
                        ],
                    },
                }],
            }),
        });

        let get_descriptor = JsStmt::VarDeclaration {
            name: self.next_var_name(),
            init: Some(JsExpr::ObjectMetaCall {
                op: ObjectMetaOp::GetOwnPropertyDescriptor,
                target: Box::new(JsExpr::Identifier(obj_var.clone())),
                property: Some(Box::new(JsExpr::Literal(LiteralValue::String(
                    "prop_data".to_string(),
                )))),
            }),
            is_const: false,
            is_let: true,
        };

        let meta_op = match self.rng.below(3) {
            0 => ObjectMetaOp::Freeze,
            1 => ObjectMetaOp::Seal,
            _ => ObjectMetaOp::PreventExtensions,
        };

        let apply_meta = JsStmt::Expression(JsExpr::ObjectMetaCall {
            op: meta_op,
            target: Box::new(JsExpr::Identifier(obj_var)),
            property: None,
        });

        ast.statements.push(obj_decl);
        ast.statements.push(def_prop_data);
        ast.statements.push(def_prop_accessor);
        ast.statements.push(def_props);
        ast.statements.push(get_descriptor);
        ast.statements.push(apply_meta);
    }

    pub(super) fn build_sync_gen_decl(sync_gen_name: &str) -> JsStmt {
        JsStmt::GeneratorDecl {
            name: sync_gen_name.to_string(),
            params: vec![],
            body: vec![
                JsStmt::Expression(JsExpr::Yield {
                    expr: Some(Box::new(JsExpr::Literal(LiteralValue::Number(
                        BoundaryNumber::One,
                    )))),
                    delegate: false,
                }),
                JsStmt::Expression(JsExpr::Yield {
                    expr: Some(Box::new(JsExpr::Literal(LiteralValue::Number(
                        BoundaryNumber::Custom(2.0),
                    )))),
                    delegate: false,
                }),
                JsStmt::Return(Some(JsExpr::Literal(LiteralValue::Number(
                    BoundaryNumber::Custom(3.0),
                )))),
            ],
        }
    }

    /// Mutation Operator 14: Add AsyncGenerator (async function*), yield*, await inside loops, generator.return(), generator.throw().
    pub fn add_async_generator_operations(&mut self, ast: &mut JsAst) {
        let async_gen_name = format!("async_gen_{}", self.next_var_name());
        let sync_gen_name = format!("sync_gen_{}", self.next_var_name());
        let gen_inst_var = self.next_var_name();
        let sync_gen = Self::build_sync_gen_decl(&sync_gen_name);

        let loop_var = self.next_var_name();
        let async_gen = JsStmt::AsyncGeneratorDecl {
            name: async_gen_name,
            params: vec![],
            body: vec![
                JsStmt::ForLoop {
                    init: Some(Box::new(JsStmt::VarDeclaration {
                        name: loop_var.clone(),
                        init: Some(JsExpr::Literal(LiteralValue::Number(BoundaryNumber::Zero))),
                        is_const: false,
                        is_let: true,
                    })),
                    condition: Some(JsExpr::Binary {
                        op: BinaryOp::Lt,
                        left: Box::new(JsExpr::Identifier(loop_var.clone())),
                        right: Box::new(JsExpr::Literal(LiteralValue::Number(
                            BoundaryNumber::Custom(2.0),
                        ))),
                    }),
                    update: Some(JsExpr::Update {
                        op: UpdateOp::IncrementPost,
                        target: loop_var.clone(),
                    }),
                    body: vec![JsStmt::Expression(JsExpr::Yield {
                        expr: Some(Box::new(JsExpr::Await(Box::new(JsExpr::Identifier(loop_var))))),
                        delegate: false,
                    })],
                },
                JsStmt::Expression(JsExpr::Yield {
                    expr: Some(Box::new(JsExpr::FunctionCall {
                        callee: Box::new(JsExpr::Identifier(sync_gen_name.clone())),
                        args: vec![],
                    })),
                    delegate: true,
                }),
            ],
        };

        let gen_inst_decl = JsStmt::VarDeclaration {
            name: gen_inst_var.clone(),
            init: Some(JsExpr::FunctionCall {
                callee: Box::new(JsExpr::Identifier(sync_gen_name)),
                args: vec![],
            }),
            is_const: false,
            is_let: true,
        };
        let next_call = JsStmt::Expression(JsExpr::GeneratorMethodCall {
            generator_var: gen_inst_var.clone(),
            method: "next".to_string(),
            arg: None,
        });
        let throw_call = JsStmt::TryCatchFinally {
            try_block: vec![JsStmt::Expression(JsExpr::GeneratorMethodCall {
                generator_var: gen_inst_var.clone(),
                method: "throw".to_string(),
                arg: Some(Box::new(JsExpr::NewCall {
                    callee: Box::new(JsExpr::Identifier("Error".to_string())),
                    args: vec![JsExpr::Literal(LiteralValue::String("gen_err".to_string()))],
                })),
            })],
            catch_param: Some("e".to_string()),
            catch_block: Some(vec![]),
            finally_block: None,
        };
        let return_call = JsStmt::Expression(JsExpr::GeneratorMethodCall {
            generator_var: gen_inst_var,
            method: "return".to_string(),
            arg: Some(Box::new(JsExpr::Literal(LiteralValue::Number(BoundaryNumber::Custom(
                999.0,
            ))))),
        });

        ast.statements.push(sync_gen);
        ast.statements.push(async_gen);
        ast.statements.push(gen_inst_decl);
        ast.statements.push(next_call);
        ast.statements.push(throw_call);
        ast.statements.push(return_call);
    }

    /// Mutation Operator 16: Add Class Declarations with Private Fields (#priv), Private Methods, Static Private Fields, Super Constructor, and Invalid Private Access.
    pub fn add_class_and_private_fields_operations(&mut self, ast: &mut JsAst) {
        let base_class = format!("BaseClass_{}", self.next_var_name());
        let sub_class = format!("SubClass_{}", self.next_var_name());
        let inst_var = self.next_var_name();
        let other_inst_var = self.next_var_name();

        let base_class_code = format!(
            r#"class {} {{
  #privField = 42;
  static #staticPrivField = 100;
  #privMethod(x) {{ return x + this.#privField; }}
  get #privGetter() {{ return this.#privField; }}
  set #privSetter(val) {{ this.#privField = val; }}
  constructor(val) {{ if (val) this.#privField = val; }}
  callPrivMethod(x) {{ return this.#privMethod(x); }}
  static getStaticPriv() {{ return {}.#staticPrivField; }}
}}"#,
            base_class, base_class
        );

        let sub_class_code = format!(
            r#"class {} extends {} {{
  #subPriv = 99;
  constructor(val) {{ super(val); }}
  getSubPriv() {{ return this.#subPriv + super.callPrivMethod(10); }}
  testInvalidAccess(otherObj) {{
    try {{ return otherObj.#subPriv; }} catch (e) {{ return -1; }}
  }}
}}"#,
            sub_class, base_class
        );

        let inst_code = format!("let {} = new {}(777);", inst_var, sub_class);
        let other_inst_code = format!("let {} = new {}();", other_inst_var, base_class);
        let call1_code = format!("{}.getSubPriv();", inst_var);
        let call2_code = format!("{}.callPrivMethod(5);", inst_var);
        let call3_code = format!("{}.getStaticPriv();", base_class);
        let call4_code = format!("{}.testInvalidAccess({});", inst_var, other_inst_var);

        ast.statements.push(JsStmt::RawSource(base_class_code));
        ast.statements.push(JsStmt::RawSource(sub_class_code));
        ast.statements.push(JsStmt::RawSource(inst_code));
        ast.statements.push(JsStmt::RawSource(other_inst_code));
        ast.statements.push(JsStmt::RawSource(call1_code));
        ast.statements.push(JsStmt::RawSource(call2_code));
        ast.statements.push(JsStmt::RawSource(call3_code));
        ast.statements.push(JsStmt::RawSource(call4_code));
    }

    pub(super) fn append_dataview_read_write_stmts(&mut self, ast: &mut JsAst, view_var: String) {
        ast.statements.push(JsStmt::Expression(JsExpr::DataViewCall {
            view_var: view_var.clone(),
            method: DataViewMethod::SetFloat64,
            offset: Box::new(JsExpr::Literal(LiteralValue::Number(BoundaryNumber::Zero))),
            value: Some(Box::new(JsExpr::Literal(LiteralValue::Number(BoundaryNumber::Custom(
                std::f64::consts::PI,
            ))))),
            little_endian: Some(true),
        }));
        ast.statements.push(JsStmt::VarDeclaration {
            name: self.next_var_name(),
            init: Some(JsExpr::DataViewCall {
                view_var: view_var.clone(),
                method: DataViewMethod::GetFloat64,
                offset: Box::new(JsExpr::Literal(LiteralValue::Number(BoundaryNumber::Zero))),
                value: None,
                little_endian: Some(true),
            }),
            is_const: false,
            is_let: true,
        });
        ast.statements.push(JsStmt::Expression(JsExpr::DataViewCall {
            view_var: view_var.clone(),
            method: DataViewMethod::SetInt32,
            offset: Box::new(JsExpr::Literal(LiteralValue::Number(BoundaryNumber::Custom(8.0)))),
            value: Some(Box::new(JsExpr::Literal(LiteralValue::Number(BoundaryNumber::MaxInt32)))),
            little_endian: Some(false),
        }));
        ast.statements.push(JsStmt::VarDeclaration {
            name: self.next_var_name(),
            init: Some(JsExpr::DataViewCall {
                view_var,
                method: DataViewMethod::GetInt32,
                offset: Box::new(JsExpr::Literal(LiteralValue::Number(BoundaryNumber::Custom(
                    8.0,
                )))),
                value: None,
                little_endian: Some(false),
            }),
            is_const: false,
            is_let: true,
        });
    }

    /// Mutation Operator 15: Add ArrayBuffer detachment, slice, DataView, and TypedArray with offset.
    pub fn add_array_buffer_dataview_operations(&mut self, ast: &mut JsAst) {
        let buf_var = self.next_var_name();
        let sliced_buf_var = self.next_var_name();
        let view_var = self.next_var_name();
        let f64_arr_var = self.next_var_name();

        ast.statements.push(JsStmt::VarDeclaration {
            name: buf_var.clone(),
            init: Some(JsExpr::TypedArrayCreation {
                kind: TypedArrayKind::ArrayBuffer,
                size_or_buf: Box::new(JsExpr::Literal(LiteralValue::Number(
                    BoundaryNumber::Custom(1024.0),
                ))),
            }),
            is_const: false,
            is_let: true,
        });
        ast.statements.push(JsStmt::VarDeclaration {
            name: sliced_buf_var,
            init: Some(JsExpr::ArrayBufferSlice {
                buffer: Box::new(JsExpr::Identifier(buf_var.clone())),
                start: Box::new(JsExpr::Literal(LiteralValue::Number(BoundaryNumber::Zero))),
                end: Some(Box::new(JsExpr::Literal(LiteralValue::Number(BoundaryNumber::Custom(
                    512.0,
                ))))),
            }),
            is_const: false,
            is_let: true,
        });
        ast.statements.push(JsStmt::VarDeclaration {
            name: view_var.clone(),
            init: Some(JsExpr::DataViewCreation {
                buffer: Box::new(JsExpr::Identifier(buf_var.clone())),
                byte_offset: Some(Box::new(JsExpr::Literal(LiteralValue::Number(
                    BoundaryNumber::Zero,
                )))),
                byte_length: Some(Box::new(JsExpr::Literal(LiteralValue::Number(
                    BoundaryNumber::Custom(256.0),
                )))),
            }),
            is_const: false,
            is_let: true,
        });
        self.append_dataview_read_write_stmts(ast, view_var);
        ast.statements.push(JsStmt::VarDeclaration {
            name: f64_arr_var.clone(),
            init: Some(JsExpr::TypedArrayWithOffsetCreation {
                kind: TypedArrayKind::Float64Array,
                buffer: Box::new(JsExpr::Identifier(buf_var)),
                byte_offset: Box::new(JsExpr::Literal(LiteralValue::Number(
                    BoundaryNumber::Custom(16.0),
                ))),
                length: Some(Box::new(JsExpr::Literal(LiteralValue::Number(
                    BoundaryNumber::Custom(8.0),
                )))),
            }),
            is_const: false,
            is_let: true,
        });
        ast.statements.push(JsStmt::Expression(JsExpr::TypedArrayAccess {
            kind: TypedArrayKind::Float64Array,
            array_var: f64_arr_var,
            index: Box::new(JsExpr::Literal(LiteralValue::Number(BoundaryNumber::Zero))),
            value: Some(Box::new(JsExpr::Literal(LiteralValue::Number(BoundaryNumber::Custom(
                std::f64::consts::E,
            ))))),
        }));
    }

    pub(super) fn build_mutual_recursion_fn(
        fn_name: &str,
        callee_name: &str,
        base_ret: BoundaryNumber,
    ) -> JsStmt {
        JsStmt::FunctionDecl {
            name: fn_name.to_string(),
            params: vec!["n".to_string()],
            body: vec![
                JsStmt::If {
                    condition: JsExpr::Unary {
                        op: UnaryOp::Not,
                        expr: Box::new(JsExpr::Binary {
                            op: BinaryOp::Gt,
                            left: Box::new(JsExpr::Identifier("n".to_string())),
                            right: Box::new(JsExpr::Literal(LiteralValue::Number(
                                BoundaryNumber::Zero,
                            ))),
                        }),
                    },
                    then_branch: vec![JsStmt::Return(Some(JsExpr::Literal(LiteralValue::Number(
                        base_ret,
                    ))))],
                    else_branch: None,
                },
                JsStmt::Return(Some(JsExpr::FunctionCall {
                    callee: Box::new(JsExpr::Identifier(callee_name.to_string())),
                    args: vec![JsExpr::Binary {
                        op: BinaryOp::Sub,
                        left: Box::new(JsExpr::Identifier("n".to_string())),
                        right: Box::new(JsExpr::Literal(LiteralValue::Number(BoundaryNumber::One))),
                    }],
                })),
            ],
        }
    }

    /// Mutation Operator 16: Add deeply nested recursive function calls to test stack depth.
    pub fn add_recursive_function_calls(&mut self, ast: &mut JsAst) {
        let rec_name = format!("recurse_{}", self.next_var_name());
        let ping_name = format!("ping_{}", self.next_var_name());
        let pong_name = format!("pong_{}", self.next_var_name());
        let depth_val = (self.rng.gen_range(15, 30)) as f64;

        let rec_fn = JsStmt::FunctionDecl {
            name: rec_name.clone(),
            params: vec!["n".to_string()],
            body: vec![
                JsStmt::If {
                    condition: JsExpr::Unary {
                        op: UnaryOp::Not,
                        expr: Box::new(JsExpr::Binary {
                            op: BinaryOp::Gt,
                            left: Box::new(JsExpr::Identifier("n".to_string())),
                            right: Box::new(JsExpr::Literal(LiteralValue::Number(
                                BoundaryNumber::Zero,
                            ))),
                        }),
                    },
                    then_branch: vec![JsStmt::Return(Some(JsExpr::Literal(LiteralValue::Number(
                        BoundaryNumber::Zero,
                    ))))],
                    else_branch: None,
                },
                JsStmt::Return(Some(JsExpr::Binary {
                    op: BinaryOp::Add,
                    left: Box::new(JsExpr::FunctionCall {
                        callee: Box::new(JsExpr::Identifier(rec_name.clone())),
                        args: vec![JsExpr::Binary {
                            op: BinaryOp::Sub,
                            left: Box::new(JsExpr::Identifier("n".to_string())),
                            right: Box::new(JsExpr::Literal(LiteralValue::Number(
                                BoundaryNumber::One,
                            ))),
                        }],
                    }),
                    right: Box::new(JsExpr::Literal(LiteralValue::Number(BoundaryNumber::One))),
                })),
            ],
        };

        let ping_fn = Self::build_mutual_recursion_fn(&ping_name, &pong_name, BoundaryNumber::One);
        let pong_fn = Self::build_mutual_recursion_fn(&pong_name, &ping_name, BoundaryNumber::Zero);

        for callee in [rec_name, ping_name] {
            if callee.starts_with("recurse_") {
                ast.statements.push(rec_fn.clone());
                ast.statements.push(ping_fn.clone());
                ast.statements.push(pong_fn.clone());
            }
            ast.statements.push(JsStmt::VarDeclaration {
                name: self.next_var_name(),
                init: Some(JsExpr::FunctionCall {
                    callee: Box::new(JsExpr::Identifier(callee)),
                    args: vec![JsExpr::Literal(LiteralValue::Number(BoundaryNumber::Custom(
                        depth_val,
                    )))],
                }),
                is_const: false,
                is_let: true,
            });
        }
    }

    /// Mutation Operator: Add Exponentiation Expressions (b ** e).
    pub fn add_exponentiation_operations(&mut self, ast: &mut JsAst) {
        let base_expr = match self.rng.below(4) {
            0 => JsExpr::Literal(LiteralValue::Number(BoundaryNumber::Custom(2.0))),
            1 => JsExpr::Literal(LiteralValue::Number(BoundaryNumber::Custom(10.0))),
            2 => JsExpr::Literal(LiteralValue::Number(BoundaryNumber::NegativeZero)),
            _ => JsExpr::Literal(LiteralValue::Number(BoundaryNumber::NaN)),
        };
        let exp_expr = match self.rng.below(5) {
            0 => JsExpr::Literal(LiteralValue::Number(BoundaryNumber::Zero)),
            1 => JsExpr::Literal(LiteralValue::Number(BoundaryNumber::One)),
            2 => JsExpr::Literal(LiteralValue::Number(BoundaryNumber::Custom(10.0))),
            3 => JsExpr::Literal(LiteralValue::Number(BoundaryNumber::Custom(-1.0))),
            _ => JsExpr::Literal(LiteralValue::Number(BoundaryNumber::Custom(31.0))),
        };
        let pow_expr = JsExpr::Binary {
            op: BinaryOp::Exp,
            left: Box::new(base_expr),
            right: Box::new(exp_expr),
        };
        let var_name = self.next_var_name();
        let stmt = JsStmt::VarDeclaration {
            name: var_name,
            init: Some(pow_expr),
            is_const: false,
            is_let: true,
        };
        ast.statements.push(stmt);
    }

    /// Mutation Operator: Add Try-Catch-Throw Control Flow Cascades.
    pub fn add_try_catch_throw_cascades(&mut self, ast: &mut JsAst) {
        let err_val = (self.rng.next_u64() % 100) as f64;
        let throw_stmt =
            JsStmt::Throw(JsExpr::Literal(LiteralValue::Number(BoundaryNumber::Custom(err_val))));
        let catch_var = self.next_var_name();
        let res_var = self.next_var_name();
        let try_stmt = JsStmt::TryCatchFinally {
            try_block: vec![
                JsStmt::VarDeclaration {
                    name: res_var,
                    init: Some(JsExpr::Literal(LiteralValue::Number(BoundaryNumber::Zero))),
                    is_const: false,
                    is_let: true,
                },
                throw_stmt,
            ],
            catch_param: Some(catch_var.clone()),
            catch_block: Some(vec![JsStmt::VarDeclaration {
                name: format!("{}_err", catch_var),
                init: Some(JsExpr::Identifier(catch_var)),
                is_const: false,
                is_let: true,
            }]),
            finally_block: None,
        };
        ast.statements.push(try_stmt);
    }

    /// Master mutation entrypoint: randomly selects and applies a mutation operator.
    pub fn mutate(&mut self, ast: &mut JsAst) {
        match self.rng.below(21) {
            0 => self.insert_statement(ast),
            1 => self.mutate_expression(ast),
            2 => self.mutate_literal(ast),
            3 => self.wrap_in_try_catch(ast),
            4 => self.wrap_in_loop(ast),
            5 => self.add_accessor_property(ast),
            6 => self.add_typed_array_access(ast),
            7 => self.add_bigint_operations(ast),
            8 => self.add_regexp_operations(ast),
            9 => self.add_proxy_reflect_traps(ast),
            10 => self.add_collection_operations(ast),
            11 => self.add_symbol_operations(ast),
            12 => self.add_object_meta_operations(ast),
            13 => self.add_async_generator_operations(ast),
            14 => self.add_array_buffer_dataview_operations(ast),
            15 => self.add_class_and_private_fields_operations(ast),
            16 => self.add_exponentiation_operations(ast),
            17 => self.add_try_catch_throw_cascades(ast),
            18 => self.add_arguments_object_mutations(ast),
            19 => self.add_eval_and_dynamic_function_mutations(ast),
            _ => self.add_recursive_function_calls(ast),
        }
    }
    pub fn add_arguments_object_mutations(&mut self, ast: &mut JsAst) {
        let fn_name = self.next_var_name();
        let ret_var = self.next_var_name();
        let fn_stmt = JsStmt::FunctionDecl {
            name: fn_name.clone(),
            params: vec!["a".to_string(), "b".to_string(), "c".to_string()],
            body: vec![
                JsStmt::RawSource("delete arguments[0]; arguments.length = 100; var sum = 0; for (var i = 0; i < arguments.length; i++) { sum += (arguments[i] || 0); } return sum;".to_string()),
            ],
        };
        let call_stmt = JsStmt::VarDeclaration {
            name: ret_var,
            init: Some(JsExpr::FunctionCall {
                callee: Box::new(JsExpr::Identifier(fn_name)),
                args: vec![
                    JsExpr::Literal(LiteralValue::Number(BoundaryNumber::Custom(1.0))),
                    JsExpr::Literal(LiteralValue::Number(BoundaryNumber::Custom(2.0))),
                    JsExpr::Literal(LiteralValue::Number(BoundaryNumber::Custom(3.0))),
                ],
            }),
            is_const: false,
            is_let: true,
        };
        ast.statements.push(fn_stmt);
        ast.statements.push(call_stmt);
    }

    pub fn add_eval_and_dynamic_function_mutations(&mut self, ast: &mut JsAst) {
        let v1 = self.next_var_name();
        let code = format!("try {{ var {} = eval('eval(\"1 + 2\")'); }} catch(e) {{}}", v1);
        ast.statements.push(JsStmt::RawSource(code));
    }
}
