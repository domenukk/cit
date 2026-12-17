use super::*;
use boa_engine::Source;
use boa_parser::Parser;

#[test]
fn test_boa_parser_elision() {
    let source = Source::from_bytes("for (let v of [1,,2]) {}");
    let mut interner = boa_interner::Interner::default();
    let res = Parser::new(source).parse_script(&boa_ast::scope::Scope::default(), &mut interner);
    assert!(res.is_ok(), "for-of elision parse error: {:?}", res.err());
}

#[test]
fn test_boundary_numbers_formatting() {
    let b1 = BoundaryNumber::NegativeZero;
    assert_eq!(b1.to_js_script(), "(-0.0)");

    let b2 = BoundaryNumber::NaN;
    assert_eq!(b2.to_js_script(), "NaN");

    let b3 = BoundaryNumber::PositiveInfinity;
    assert_eq!(b3.to_js_script(), "Infinity");

    let b4 = BoundaryNumber::MaxInt32;
    assert_eq!(b4.to_js_script(), "0x7fffffff");

    let b5 = BoundaryNumber::MinInt32;
    assert_eq!(b5.to_js_script(), "0x80000000");

    let b6 = BoundaryNumber::MaxSafeInteger;
    assert_eq!(b6.to_js_script(), "Number.MAX_SAFE_INTEGER");

    let b7 = BoundaryNumber::MinValue;
    assert_eq!(b7.to_js_script(), "Number.MIN_VALUE");
}

#[test]
fn test_random_ast_generation_and_parse() {
    let mut mutator = AstMutator::new(42);
    let ast = mutator.generate_random_ast(3);
    let script_src = ast.to_js_script();
    assert!(!script_src.is_empty());

    let source = Source::from_bytes(&script_src);
    let mut interner = boa_interner::Interner::default();
    let parse_res =
        Parser::new(source).parse_script(&boa_ast::scope::Scope::default(), &mut interner);
    assert!(
        parse_res.is_ok(),
        "Generated AST should parse without error:\n{script_src}\nError: {:?}",
        parse_res.err()
    );
}

#[test]
fn test_mutation_operators_produce_valid_javascript() {
    let mut mutator = AstMutator::new(12345);
    let mut ast = mutator.generate_random_ast(2);

    // Test every mutation operator explicitly
    mutator.insert_statement(&mut ast);
    mutator.mutate_expression(&mut ast);
    mutator.mutate_literal(&mut ast);
    mutator.add_accessor_property(&mut ast);
    mutator.add_typed_array_access(&mut ast);
    mutator.add_bigint_operations(&mut ast);
    mutator.add_regexp_operations(&mut ast);
    mutator.add_proxy_reflect_traps(&mut ast);
    mutator.add_collection_operations(&mut ast);
    mutator.add_symbol_operations(&mut ast);
    mutator.add_object_meta_operations(&mut ast);
    mutator.add_async_generator_operations(&mut ast);
    mutator.add_array_buffer_dataview_operations(&mut ast);
    mutator.add_recursive_function_calls(&mut ast);
    mutator.wrap_in_try_catch(&mut ast);
    mutator.wrap_in_loop(&mut ast);

    let script_src = ast.to_js_script();
    assert!(!script_src.is_empty());

    let source = Source::from_bytes(&script_src);
    let mut interner = boa_interner::Interner::default();
    let parse_res =
        Parser::new(source).parse_script(&boa_ast::scope::Scope::default(), &mut interner);
    assert!(
        parse_res.is_ok(),
        "Mutated AST should parse cleanly:\n{script_src}\nError: {:?}",
        parse_res.err()
    );
}

#[test]
fn test_bigint_operations() {
    let mut mutator = AstMutator::new(101);
    let mut ast = JsAst::new();
    mutator.add_bigint_operations(&mut ast);

    let script = ast.to_js_script();
    assert!(script.contains("1000000000n") || script.contains('n'));
    assert!(script.contains("BigInt.asIntN"));
    assert!(script.contains("BigInt.asUintN"));
    assert!(script.contains("BigInt("));

    let source = Source::from_bytes(&script);
    let mut interner = boa_interner::Interner::default();
    let parse_res =
        Parser::new(source).parse_script(&boa_ast::scope::Scope::default(), &mut interner);
    assert!(
        parse_res.is_ok(),
        "BigInt operations should parse cleanly:\n{script}\nError: {:?}",
        parse_res.err()
    );
}

#[test]
fn test_regexp_operations() {
    let mut mutator = AstMutator::new(202);
    let mut ast = JsAst::new();
    mutator.add_regexp_operations(&mut ast);

    let script = ast.to_js_script();
    assert!(script.contains("/([a-z]+)_(\\d+)/gim"));
    assert!(script.contains("new RegExp"));
    assert!(script.contains(".match("));
    assert!(script.contains(".split("));
    assert!(script.contains(".replace("));

    let source = Source::from_bytes(&script);
    let mut interner = boa_interner::Interner::default();
    let parse_res =
        Parser::new(source).parse_script(&boa_ast::scope::Scope::default(), &mut interner);
    assert!(
        parse_res.is_ok(),
        "RegExp operations should parse cleanly:\n{script}\nError: {:?}",
        parse_res.err()
    );
}

#[test]
fn test_proxy_reflect_traps() {
    let mut mutator = AstMutator::new(303);
    let mut ast = JsAst::new();
    mutator.add_proxy_reflect_traps(&mut ast);

    let script = ast.to_js_script();
    assert!(script.contains("new Proxy("));
    assert!(script.contains("Reflect.get("));
    assert!(script.contains("Reflect.set("));
    assert!(script.contains("Reflect.has("));
    assert!(script.contains("Reflect.deleteProperty("));
    assert!(script.contains("Reflect.apply("));
    assert!(script.contains("Reflect.ownKeys("));

    let source = Source::from_bytes(&script);
    let mut interner = boa_interner::Interner::default();
    let parse_res =
        Parser::new(source).parse_script(&boa_ast::scope::Scope::default(), &mut interner);
    assert!(
        parse_res.is_ok(),
        "Proxy/Reflect traps should parse cleanly:\n{script}\nError: {:?}",
        parse_res.err()
    );
}

#[test]
fn test_collection_operations() {
    let mut mutator = AstMutator::new(404);
    let mut ast = JsAst::new();
    mutator.add_collection_operations(&mut ast);

    let script = ast.to_js_script();
    assert!(script.contains("new Map()"));
    assert!(script.contains("new Set()"));
    assert!(script.contains("new WeakMap()"));
    assert!(script.contains("new WeakSet()"));
    assert!(script.contains("for (let "));
    assert!(script.contains("forEach("));

    let source = Source::from_bytes(&script);
    let mut interner = boa_interner::Interner::default();
    let parse_res =
        Parser::new(source).parse_script(&boa_ast::scope::Scope::default(), &mut interner);
    assert!(
        parse_res.is_ok(),
        "Collection operations should parse cleanly:\n{script}\nError: {:?}",
        parse_res.err()
    );
}

#[test]
fn test_symbol_operations() {
    let mut mutator = AstMutator::new(505);
    let mut ast = JsAst::new();
    mutator.add_symbol_operations(&mut ast);

    let script = ast.to_js_script();
    assert!(script.contains("Symbol(\"custom_symbol\")"));
    assert!(script.contains("Symbol.for(\"global_fuzz_key\")"));
    assert!(script.contains("Symbol.keyFor("));
    assert!(script.contains("[Symbol.toPrimitive]"));
    assert!(script.contains("[Symbol.toStringTag]"));
    assert!(script.contains("[Symbol.isConcatSpreadable]"));
    assert!(script.contains("[Symbol.iterator]"));

    let source = Source::from_bytes(&script);
    let mut interner = boa_interner::Interner::default();
    let parse_res =
        Parser::new(source).parse_script(&boa_ast::scope::Scope::default(), &mut interner);
    assert!(
        parse_res.is_ok(),
        "Symbol operations should parse cleanly:\n{script}\nError: {:?}",
        parse_res.err()
    );
}

#[test]
fn test_object_meta_operations() {
    let mut mutator = AstMutator::new(606);
    let mut ast = JsAst::new();
    mutator.add_object_meta_operations(&mut ast);

    let script = ast.to_js_script();
    assert!(script.contains("Object.defineProperty("));
    assert!(script.contains("Object.defineProperties("));
    assert!(script.contains("Object.getOwnPropertyDescriptor("));

    let source = Source::from_bytes(&script);
    let mut interner = boa_interner::Interner::default();
    let parse_res =
        Parser::new(source).parse_script(&boa_ast::scope::Scope::default(), &mut interner);
    assert!(
        parse_res.is_ok(),
        "Object meta operations should parse cleanly:\n{script}\nError: {:?}",
        parse_res.err()
    );
}

#[test]
fn test_async_generator_operations() {
    let mut mutator = AstMutator::new(707);
    let mut ast = JsAst::new();
    mutator.add_async_generator_operations(&mut ast);

    let script = ast.to_js_script();
    assert!(script.contains("async function*"));
    assert!(script.contains("function*"));
    assert!(script.contains("yield*"));
    assert!(script.contains("await"));
    assert!(script.contains(".throw("));
    assert!(script.contains(".return("));

    let source = Source::from_bytes(&script);
    let mut interner = boa_interner::Interner::default();
    let parse_res =
        Parser::new(source).parse_script(&boa_ast::scope::Scope::default(), &mut interner);
    assert!(
        parse_res.is_ok(),
        "AsyncGenerator operations should parse cleanly:\n{script}\nError: {:?}",
        parse_res.err()
    );
}

#[test]
fn test_array_buffer_dataview_operations() {
    let mut mutator = AstMutator::new(808);
    let mut ast = JsAst::new();
    mutator.add_array_buffer_dataview_operations(&mut ast);

    let script = ast.to_js_script();
    assert!(script.contains("new ArrayBuffer(1024)"));
    assert!(script.contains(".slice("));
    assert!(script.contains("new DataView("));
    assert!(script.contains(".setFloat64("));
    assert!(script.contains(".getFloat64("));
    assert!(script.contains(".setInt32("));
    assert!(script.contains(".getInt32("));
    assert!(script.contains("new Float64Array("));

    let source = Source::from_bytes(&script);
    let mut interner = boa_interner::Interner::default();
    let parse_res =
        Parser::new(source).parse_script(&boa_ast::scope::Scope::default(), &mut interner);
    assert!(
        parse_res.is_ok(),
        "ArrayBuffer and DataView operations should parse cleanly:\n{script}\nError: {:?}",
        parse_res.err()
    );
}

#[test]
fn test_recursive_function_calls() {
    let mut mutator = AstMutator::new(909);
    let mut ast = JsAst::new();
    mutator.add_recursive_function_calls(&mut ast);

    let script = ast.to_js_script();
    assert!(script.contains("recurse_"));
    assert!(script.contains("ping_"));
    assert!(script.contains("pong_"));

    let source = Source::from_bytes(&script);
    let mut interner = boa_interner::Interner::default();
    let parse_res =
        Parser::new(source).parse_script(&boa_ast::scope::Scope::default(), &mut interner);
    assert!(
        parse_res.is_ok(),
        "Recursive function calls should parse cleanly:\n{script}\nError: {:?}",
        parse_res.err()
    );
}

#[test]
fn test_complex_object_with_getters_setters_methods() {
    let mut mutator = AstMutator::new(999);
    let obj_expr = mutator.generate_complex_object(3);
    let script = format!("let obj = {};", obj_expr.to_js_script());

    let source = Source::from_bytes(&script);
    let mut interner = boa_interner::Interner::default();
    let parse_res =
        Parser::new(source).parse_script(&boa_ast::scope::Scope::default(), &mut interner);
    assert!(
        parse_res.is_ok(),
        "Complex object should parse cleanly:\n{script}\nError: {:?}",
        parse_res.err()
    );
}

#[test]
fn test_typed_arrays_and_callbacks() {
    let mut mutator = AstMutator::new(777);
    let ta_expr = mutator.generate_typed_array_expr(2);
    let cb_expr = mutator.generate_callback_call(2);
    let str_expr = mutator.generate_string_op(2);

    let script = format!(
        "let ta = {}; let cb = {}; let str_res = {};",
        ta_expr.to_js_script(),
        cb_expr.to_js_script(),
        str_expr.to_js_script()
    );

    let source = Source::from_bytes(&script);
    let mut interner = boa_interner::Interner::default();
    let parse_res =
        Parser::new(source).parse_script(&boa_ast::scope::Scope::default(), &mut interner);
    assert!(
        parse_res.is_ok(),
        "TypedArrays and Callbacks should parse cleanly:\n{script}\nError: {:?}",
        parse_res.err()
    );
}

#[test]
fn test_master_mutate_fuzz_loop() {
    let mut mutator = AstMutator::new(54321);
    let mut ast = mutator.generate_random_ast(2);

    for _ in 0..30 {
        mutator.mutate(&mut ast);
        let script = ast.to_js_script();
        let source = Source::from_bytes(&script);
        let mut interner = boa_interner::Interner::default();
        let parse_res =
            Parser::new(source).parse_script(&boa_ast::scope::Scope::default(), &mut interner);
        assert!(
            parse_res.is_ok(),
            "Iterative mutator should produce valid JS:\n{script}\nError: {:?}",
            parse_res.err()
        );
    }
}
