//! Automatic AST reduction ("shrinking") of diverging Lua 5.4 programs (`cit_lua::lua::shrink`).
//!
//! Ported from the Voxel JIT differential shrinker (`difftest_support/shrink.rs`):
//! When differential fuzzing discovers a script where two execution tiers or an oracle
//! disagree, the raw generated script is often dozens of lines of statements, loops, and
//! expressions that are incidental to the bug.
//!
//! [`shrink_lua_with_classifier`] and [`shrink_lua_tier_diff`] parse the failing script into
//! a Lua 5.4 AST (`(params, pre_stmts, body)`), generate structurally smaller candidate ASTs
//! via statement dropping, compound-block hoisting, and sub-expression simplification, sort
//! candidates smallest-first by [`ast_program_node_count`], and greedily accept any reduction
//! that reproduces the **exact same divergence class**.

use crate::jit::compile_stack::with_compile_stack;
use crate::jit::mutator_jit::lua_parser::{
    parse_lua_mutator_chunk_parts, LuaAstExpr, LuaAstStmt, LuaTok,
};

use super::diff_lua_tiers;

/// Maximum AST recursion depth traversed during shrinking, node counting, or formatting.
const MAX_SHRINK_AST_DEPTH: usize = 256;
/// Maximum initial AST node count accepted by [`shrink_lua_with_classifier`].
const MAX_SHRINK_INITIAL_NODES: usize = 16_384;
/// Maximum candidate ASTs generated in a single shrinking round.
const MAX_SHRINK_CANDIDATES_PER_ROUND: usize = 2_048;
/// Maximum greedy reduction rounds executed by [`shrink_lua_with_classifier`].
const MAX_SHRINK_ROUNDS: usize = 512;

/// Count the total number of AST statement and expression nodes in `(pre_stmts, body)`.
#[must_use]
pub fn ast_program_node_count(pre_stmts: &[LuaAstStmt], body: &[LuaAstStmt]) -> usize {
    stmts_node_count(pre_stmts, 0).saturating_add(stmts_node_count(body, 0))
}

fn stmts_node_count(stmts: &[LuaAstStmt], depth: usize) -> usize {
    if depth >= MAX_SHRINK_AST_DEPTH {
        return 0;
    }
    stmts.iter().fold(0usize, |acc, s| acc.saturating_add(stmt_node_count(s, depth + 1)))
}

fn stmt_node_count(stmt: &LuaAstStmt, depth: usize) -> usize {
    if depth >= MAX_SHRINK_AST_DEPTH {
        return 1;
    }
    let next = depth + 1;
    match stmt {
        LuaAstStmt::Local { names, inits } => {
            1 + names.len() + inits.iter().map(|e| expr_node_count(e, next)).sum::<usize>()
        }
        LuaAstStmt::Assign { targets, values } => {
            1 + targets.iter().map(|e| expr_node_count(e, next)).sum::<usize>()
                + values.iter().map(|e| expr_node_count(e, next)).sum::<usize>()
        }
        LuaAstStmt::If { cond, then_body, else_body } => {
            1 + expr_node_count(cond, next)
                + stmts_node_count(then_body, next)
                + stmts_node_count(else_body, next)
        }
        LuaAstStmt::While { cond, body } | LuaAstStmt::RepeatUntil { body, cond } => {
            1 + expr_node_count(cond, next) + stmts_node_count(body, next)
        }
        LuaAstStmt::ForRange { start, end, step, body, .. } => {
            1 + expr_node_count(start, next)
                + expr_node_count(end, next)
                + step.as_ref().map_or(0, |e| expr_node_count(e, next))
                + stmts_node_count(body, next)
        }
        LuaAstStmt::ForIn { iter, body, .. } => {
            1 + expr_node_count(iter, next) + stmts_node_count(body, next)
        }
        LuaAstStmt::DoBlock(body) | LuaAstStmt::FuncDecl { body, .. } => {
            1 + stmts_node_count(body, next)
        }
        LuaAstStmt::Break | LuaAstStmt::Goto(_) | LuaAstStmt::Label(_) => 1,
        LuaAstStmt::Line(_) => 0,
        LuaAstStmt::Return(expr) => 1 + expr.as_ref().map_or(0, |e| expr_node_count(e, next)),
        LuaAstStmt::ReturnMulti(exprs) => {
            1 + exprs.iter().map(|e| expr_node_count(e, next)).sum::<usize>()
        }
        LuaAstStmt::CallStmt(expr) => 1 + expr_node_count(expr, next),
    }
}

fn expr_node_count(expr: &LuaAstExpr, depth: usize) -> usize {
    if depth >= MAX_SHRINK_AST_DEPTH {
        return 1;
    }
    let next = depth + 1;
    match expr {
        LuaAstExpr::Nil
        | LuaAstExpr::Bool(_)
        | LuaAstExpr::Int(_)
        | LuaAstExpr::Float(_)
        | LuaAstExpr::Str(_)
        | LuaAstExpr::Ident(_)
        | LuaAstExpr::Vararg => 1,
        LuaAstExpr::FuncLit { body, .. } => 1 + stmts_node_count(body, next),
        LuaAstExpr::TableLit(items) => {
            1 + items.iter().map(|e| expr_node_count(e, next)).sum::<usize>()
        }
        LuaAstExpr::TableMap(pairs) => {
            1 + pairs
                .iter()
                .map(|(k_opt, v)| {
                    k_opt.as_ref().map_or(0, |k| expr_node_count(k, next))
                        + expr_node_count(v, next)
                })
                .sum::<usize>()
        }
        LuaAstExpr::Index(base, idx) => {
            1 + expr_node_count(base, next) + expr_node_count(idx, next)
        }
        LuaAstExpr::Field(base, _)
        | LuaAstExpr::Unary { expr: base, .. }
        | LuaAstExpr::Lined(_, base) => 1 + expr_node_count(base, next),
        LuaAstExpr::Call { callee, args, .. } => {
            1 + expr_node_count(callee, next)
                + args.iter().map(|e| expr_node_count(e, next)).sum::<usize>()
        }
        LuaAstExpr::Binary { lhs, rhs, .. } => {
            1 + expr_node_count(lhs, next) + expr_node_count(rhs, next)
        }
    }
}

/// Format a parsed `(params, pre_stmts, body)` Lua 5.4 AST back into canonical Lua 5.4 source.
#[must_use]
pub fn format_lua_program(
    params: &[String],
    pre_stmts: &[LuaAstStmt],
    body: &[LuaAstStmt],
) -> String {
    let mut out = String::new();
    for s in pre_stmts {
        format_stmt(s, 0, 0, &mut out);
    }
    out.push_str("return function(");
    out.push_str(&params.join(", "));
    out.push_str(")\n");
    for s in body {
        format_stmt(s, 1, 0, &mut out);
    }
    out.push_str("end\n");
    out
}

fn push_indent(indent: usize, out: &mut String) {
    for _ in 0..indent {
        out.push_str("  ");
    }
}

fn format_stmt(stmt: &LuaAstStmt, indent: usize, depth: usize, out: &mut String) {
    if depth >= MAX_SHRINK_AST_DEPTH {
        return;
    }
    let next = depth + 1;
    push_indent(indent, out);
    match stmt {
        LuaAstStmt::Local { names, inits } => {
            out.push_str("local ");
            for (i, name) in names.iter().enumerate() {
                if i > 0 {
                    out.push_str(", ");
                }
                if let Some((base, attr)) = name.split_once('\0') {
                    out.push_str(base);
                    out.push_str(" <");
                    out.push_str(attr);
                    out.push('>');
                } else {
                    out.push_str(name);
                }
            }
            if !inits.is_empty() {
                out.push_str(" = ");
                format_expr_list(inits, next, out);
            }
            out.push('\n');
        }
        LuaAstStmt::Assign { targets, values } => {
            format_expr_list(targets, next, out);
            out.push_str(" = ");
            format_expr_list(values, next, out);
            out.push('\n');
        }
        LuaAstStmt::If { cond, then_body, else_body } => {
            out.push_str("if ");
            format_expr(cond, next, out);
            out.push_str(" then\n");
            for s in then_body {
                format_stmt(s, indent + 1, next, out);
            }
            if !else_body.is_empty() {
                push_indent(indent, out);
                out.push_str("else\n");
                for s in else_body {
                    format_stmt(s, indent + 1, next, out);
                }
            }
            push_indent(indent, out);
            out.push_str("end\n");
        }
        other => format_stmt_loops_and_jumps(other, indent, next, out),
    }
}

fn format_stmt_loops_and_jumps(stmt: &LuaAstStmt, indent: usize, depth: usize, out: &mut String) {
    match stmt {
        LuaAstStmt::While { cond, body } => {
            out.push_str("while ");
            format_expr(cond, depth, out);
            out.push_str(" do\n");
            for s in body {
                format_stmt(s, indent + 1, depth, out);
            }
            push_indent(indent, out);
            out.push_str("end\n");
        }
        LuaAstStmt::RepeatUntil { body, cond } => {
            out.push_str("repeat\n");
            for s in body {
                format_stmt(s, indent + 1, depth, out);
            }
            push_indent(indent, out);
            out.push_str("until ");
            format_expr(cond, depth, out);
            out.push('\n');
        }
        LuaAstStmt::ForRange { var, start, end, step, body } => {
            out.push_str("for ");
            out.push_str(var);
            out.push_str(" = ");
            format_expr(start, depth, out);
            out.push_str(", ");
            format_expr(end, depth, out);
            if let Some(st) = step {
                out.push_str(", ");
                format_expr(st, depth, out);
            }
            out.push_str(" do\n");
            for s in body {
                format_stmt(s, indent + 1, depth, out);
            }
            push_indent(indent, out);
            out.push_str("end\n");
        }
        LuaAstStmt::ForIn { vars, iter, body } => {
            out.push_str("for ");
            out.push_str(&vars.join(", "));
            out.push_str(" in ");
            format_expr(iter, depth, out);
            out.push_str(" do\n");
            for s in body {
                format_stmt(s, indent + 1, depth, out);
            }
            push_indent(indent, out);
            out.push_str("end\n");
        }
        LuaAstStmt::FuncDecl { name, params, body } => {
            let kw = if name.contains('.') || name.contains(':') {
                "function "
            } else {
                "local function "
            };
            out.push_str(kw);
            out.push_str(name);
            out.push('(');
            out.push_str(&params.join(", "));
            out.push_str(")\n");
            body.iter().for_each(|s| format_stmt(s, indent + 1, depth, out));
            push_indent(indent, out);
            out.push_str("end\n");
        }
        other => format_stmt_jumps_and_blocks(other, indent, depth, out),
    }
}

fn format_stmt_jumps_and_blocks(stmt: &LuaAstStmt, indent: usize, depth: usize, out: &mut String) {
    match stmt {
        LuaAstStmt::DoBlock(body) => {
            out.push_str("do\n");
            body.iter().for_each(|s| format_stmt(s, indent + 1, depth, out));
            push_indent(indent, out);
            out.push_str("end\n");
        }
        LuaAstStmt::Break => out.push_str("break\n"),
        LuaAstStmt::Goto(lbl) => {
            use std::fmt::Write;
            let _ = writeln!(out, "goto {lbl}");
        }
        LuaAstStmt::Label(lbl) => {
            use std::fmt::Write;
            let _ = writeln!(out, "::{lbl}::");
        }
        LuaAstStmt::Return(expr) => {
            out.push_str("return");
            if let Some(e) = expr {
                out.push(' ');
                format_expr(e, depth, out);
            }
            out.push('\n');
        }
        LuaAstStmt::ReturnMulti(exprs) => {
            out.push_str("return ");
            format_expr_list(exprs, depth, out);
            out.push('\n');
        }
        LuaAstStmt::CallStmt(expr) => {
            format_expr(expr, depth, out);
            out.push('\n');
        }
        _ => {}
    }
}

fn format_expr_list(exprs: &[LuaAstExpr], depth: usize, out: &mut String) {
    for (idx, e) in exprs.iter().enumerate() {
        if idx > 0 {
            out.push_str(", ");
        }
        format_expr(e, depth, out);
    }
}

fn format_lua_string_literal(bytes: &[u8], out: &mut String) {
    out.push('"');
    for &b in bytes {
        match b {
            b'\\' => out.push_str("\\\\"),
            b'"' => out.push_str("\\\""),
            b'\n' => out.push_str("\\n"),
            b'\r' => out.push_str("\\r"),
            b'\t' => out.push_str("\\t"),
            0x20..=0x7E => out.push(b as char),
            _ => {
                use std::fmt::Write;
                let _ = write!(out, "\\{b:03}");
            }
        }
    }
    out.push('"');
}

fn format_expr(expr: &LuaAstExpr, depth: usize, out: &mut String) {
    use std::fmt::Write;
    if depth >= MAX_SHRINK_AST_DEPTH {
        out.push_str("nil");
        return;
    }
    match expr {
        LuaAstExpr::Lined(_, inner) => format_expr(inner, depth, out),
        LuaAstExpr::Nil => out.push_str("nil"),
        LuaAstExpr::Bool(b) => out.push_str(if *b { "true" } else { "false" }),
        LuaAstExpr::Int(i) => {
            if *i == i64::MIN {
                out.push_str("(-9223372036854775807 - 1)");
            } else {
                let _ = write!(out, "{i}");
            }
        }
        LuaAstExpr::Float(bits) => {
            let f = f64::from_bits(*bits);
            if f.is_nan() {
                out.push_str("(0/0)");
            } else if f.is_infinite() {
                out.push_str(if f.is_sign_positive() { "(1/0)" } else { "(-1/0)" });
            } else {
                let s = format!("{f:?}");
                out.push_str(&s);
            }
        }
        LuaAstExpr::Str(bytes) => format_lua_string_literal(bytes, out),
        LuaAstExpr::Ident(name) => out.push_str(name),
        LuaAstExpr::Vararg => out.push_str("..."),
        other => format_compound_expr(other, depth + 1, out),
    }
}

fn format_prefix_expr(expr: &LuaAstExpr, depth: usize, out: &mut String) {
    let is_prefix = matches!(
        expr,
        LuaAstExpr::Ident(_)
            | LuaAstExpr::Index(..)
            | LuaAstExpr::Field(..)
            | LuaAstExpr::Call { .. }
            | LuaAstExpr::Unary { op: LuaTok::LParen, .. }
    );
    if is_prefix {
        format_expr(expr, depth, out);
    } else {
        out.push('(');
        format_expr(expr, depth, out);
        out.push(')');
    }
}

fn format_compound_expr(expr: &LuaAstExpr, depth: usize, out: &mut String) {
    match expr {
        LuaAstExpr::FuncLit { params, is_vararg, body } => {
            out.push_str("function(");
            let mut all_p = params.clone();
            if *is_vararg {
                all_p.push(String::from("..."));
            }
            out.push_str(&all_p.join(", "));
            out.push_str(")\n");
            for s in body {
                format_stmt(s, 2, depth, out);
            }
            out.push_str("end");
        }
        LuaAstExpr::TableLit(items) => {
            out.push('{');
            format_expr_list(items, depth, out);
            out.push('}');
        }
        LuaAstExpr::TableMap(pairs) => {
            out.push('{');
            for (idx, (k_opt, v)) in pairs.iter().enumerate() {
                if idx > 0 {
                    out.push_str(", ");
                }
                if let Some(k) = k_opt {
                    out.push('[');
                    format_expr(k, depth, out);
                    out.push_str("] = ");
                }
                format_expr(v, depth, out);
            }
            out.push('}');
        }
        LuaAstExpr::Index(base, idx) => {
            format_prefix_expr(base, depth, out);
            out.push('[');
            format_expr(idx, depth, out);
            out.push(']');
        }
        LuaAstExpr::Field(base, field) => {
            format_prefix_expr(base, depth, out);
            out.push('.');
            out.push_str(field);
        }
        LuaAstExpr::Call { callee, method, args } => {
            format_prefix_expr(callee, depth, out);
            if let Some(m) = method {
                out.push(':');
                out.push_str(m);
            }
            out.push('(');
            format_expr_list(args, depth, out);
            out.push(')');
        }
        LuaAstExpr::Unary { op, expr: inner } => {
            if *op == LuaTok::LParen {
                out.push('(');
                format_expr(inner, depth, out);
                out.push(')');
            } else {
                out.push('(');
                if *op == LuaTok::Minus {
                    out.push_str("- ");
                } else {
                    out.push_str(tok_op_str(op));
                }
                format_expr(inner, depth, out);
                out.push(')');
            }
        }
        LuaAstExpr::Binary { op, lhs, rhs } => {
            out.push('(');
            format_expr(lhs, depth, out);
            out.push(' ');
            out.push_str(tok_op_str(op));
            out.push(' ');
            format_expr(rhs, depth, out);
            out.push(')');
        }
        _ => {}
    }
}

fn tok_op_str(tok: &LuaTok) -> &'static str {
    match tok {
        LuaTok::Plus => "+",
        LuaTok::Minus => "-",
        LuaTok::Star => "*",
        LuaTok::Slash => "/",
        LuaTok::FloorDiv => "//",
        LuaTok::Percent => "%",
        LuaTok::Caret => "^",
        LuaTok::Hash => "#",
        LuaTok::Amp => "&",
        LuaTok::Tilde => "~",
        LuaTok::Pipe => "|",
        LuaTok::Shl => "<<",
        LuaTok::Shr => ">>",
        LuaTok::EqEq => "==",
        LuaTok::TildeEq => "~=",
        LuaTok::LtEq => "<=",
        LuaTok::GtEq => ">=",
        LuaTok::Lt => "<",
        LuaTok::Gt => ">",
        LuaTok::Concat => "..",
        LuaTok::KwAnd => "and",
        LuaTok::KwOr => "or",
        LuaTok::KwNot => "not ",
        _ => "",
    }
}

fn push_with_budget<T>(out: &mut Vec<T>, item: T, budget: &mut usize) -> bool {
    if *budget == 0 {
        return false;
    }
    *budget -= 1;
    out.push(item);
    true
}

fn reduce_stmt_list(
    stmts: &[LuaAstStmt],
    depth: usize,
    budget: &mut usize,
) -> Vec<Vec<LuaAstStmt>> {
    let mut out = Vec::new();
    if depth >= MAX_SHRINK_AST_DEPTH || *budget == 0 {
        return out;
    }
    if stmts.len() > 1 {
        for idx in 0..stmts.len() {
            if *budget == 0 {
                return out;
            }
            let mut dropped = stmts.to_vec();
            dropped.remove(idx);
            let _ = push_with_budget(&mut out, dropped, budget);
        }
    }
    for (idx, stmt) in stmts.iter().enumerate() {
        if *budget == 0 {
            break;
        }
        for replacement in reduce_single_stmt(stmt, depth + 1, budget) {
            let mut next = stmts[..idx].to_vec();
            next.extend(replacement);
            next.extend_from_slice(&stmts[idx + 1..]);
            out.push(next);
        }
    }
    out
}

fn reduce_single_stmt(stmt: &LuaAstStmt, depth: usize, budget: &mut usize) -> Vec<Vec<LuaAstStmt>> {
    let mut out = Vec::new();
    if depth >= MAX_SHRINK_AST_DEPTH || *budget == 0 {
        return out;
    }
    let next = depth + 1;
    match stmt {
        LuaAstStmt::If { cond, then_body, else_body } => {
            if !then_body.is_empty() && !push_with_budget(&mut out, then_body.clone(), budget) {
                return out;
            }
            if !else_body.is_empty() && !push_with_budget(&mut out, else_body.clone(), budget) {
                return out;
            }
            for reduced_then in reduce_stmt_list(then_body, next, budget) {
                out.push(vec![LuaAstStmt::If {
                    cond: cond.clone(),
                    then_body: reduced_then,
                    else_body: else_body.clone(),
                }]);
            }
            for reduced_else in reduce_stmt_list(else_body, next, budget) {
                out.push(vec![LuaAstStmt::If {
                    cond: cond.clone(),
                    then_body: then_body.clone(),
                    else_body: reduced_else,
                }]);
            }
        }
        LuaAstStmt::While { cond, body } => {
            if !body.is_empty() && !push_with_budget(&mut out, body.clone(), budget) {
                return out;
            }
            for rb in reduce_stmt_list(body, next, budget) {
                out.push(vec![LuaAstStmt::While { cond: cond.clone(), body: rb }]);
            }
        }
        LuaAstStmt::ForRange { var, start, end, step, body } => {
            for rb in reduce_stmt_list(body, next, budget) {
                out.push(vec![LuaAstStmt::ForRange {
                    var: var.clone(),
                    start: start.clone(),
                    end: end.clone(),
                    step: step.clone(),
                    body: rb,
                }]);
            }
        }
        LuaAstStmt::DoBlock(body) => {
            if !push_with_budget(&mut out, body.clone(), budget) {
                return out;
            }
            for rb in reduce_stmt_list(body, next, budget) {
                out.push(vec![LuaAstStmt::DoBlock(rb)]);
            }
        }
        LuaAstStmt::Local { names, inits } => {
            for (idx, expr) in inits.iter().enumerate() {
                if *budget == 0 {
                    break;
                }
                for se in simplify_expr(expr, next, budget) {
                    let mut next_inits = inits.clone();
                    next_inits[idx] = se;
                    out.push(vec![LuaAstStmt::Local { names: names.clone(), inits: next_inits }]);
                }
            }
        }
        LuaAstStmt::Assign { targets, values } => {
            for (idx, expr) in values.iter().enumerate() {
                if *budget == 0 {
                    break;
                }
                for se in simplify_expr(expr, next, budget) {
                    let mut next_vals = values.clone();
                    next_vals[idx] = se;
                    out.push(vec![LuaAstStmt::Assign {
                        targets: targets.clone(),
                        values: next_vals,
                    }]);
                }
            }
        }
        LuaAstStmt::Return(Some(expr)) => {
            for se in simplify_expr(expr, next, budget) {
                out.push(vec![LuaAstStmt::Return(Some(se))]);
            }
        }
        _ => {}
    }
    out
}

fn simplify_expr(expr: &LuaAstExpr, depth: usize, budget: &mut usize) -> Vec<LuaAstExpr> {
    let mut out = Vec::new();
    if depth >= MAX_SHRINK_AST_DEPTH || *budget == 0 {
        return out;
    }
    let next = depth + 1;
    match expr {
        LuaAstExpr::Binary { op, lhs, rhs } => {
            if !push_with_budget(&mut out, (**lhs).clone(), budget)
                || !push_with_budget(&mut out, (**rhs).clone(), budget)
            {
                return out;
            }
            for sl in simplify_expr(lhs, next, budget) {
                out.push(LuaAstExpr::Binary {
                    op: op.clone(),
                    lhs: Box::new(sl),
                    rhs: rhs.clone(),
                });
            }
            for sr in simplify_expr(rhs, next, budget) {
                out.push(LuaAstExpr::Binary {
                    op: op.clone(),
                    lhs: lhs.clone(),
                    rhs: Box::new(sr),
                });
            }
        }
        LuaAstExpr::Unary { expr: inner, .. } => {
            let _ = push_with_budget(&mut out, (**inner).clone(), budget);
        }
        LuaAstExpr::Call { args, .. } => {
            for arg in args {
                if !push_with_budget(&mut out, arg.clone(), budget) {
                    return out;
                }
            }
        }
        _ => {}
    }
    if !matches!(expr, LuaAstExpr::Int(0 | 1) | LuaAstExpr::Nil | LuaAstExpr::Ident(_)) {
        let _ = push_with_budget(&mut out, LuaAstExpr::Int(0), budget);
        let _ = push_with_budget(&mut out, LuaAstExpr::Int(1), budget);
    }
    out
}

/// Extract the canonical divergence class from a diagnostic message (stripping values/expressions).
#[must_use]
pub fn divergence_class(message: &str) -> String {
    let end = message.find([':', '(', ';']).unwrap_or(message.len());
    message[..end].trim().to_string()
}

/// Greedily shrink a Lua 5.4 script `src` to the smallest AST that still produces the exact
/// same `Some(divergence_class)` under `classify_fn`.
pub fn shrink_lua_with_classifier<F>(src: &str, mut classify_fn: F) -> String
where
    F: FnMut(&str) -> Option<String>,
{
    let Some(target_class) = classify_fn(src) else {
        return src.to_string();
    };
    with_compile_stack(|| {
        let Ok((params, mut cur_pre, mut cur_body)) = parse_lua_mutator_chunk_parts(src) else {
            return src.to_string();
        };
        if ast_program_node_count(&cur_pre, &cur_body) > MAX_SHRINK_INITIAL_NODES {
            return src.to_string();
        }

        for _ in 0..MAX_SHRINK_ROUNDS {
            let cur_budget = ast_program_node_count(&cur_pre, &cur_body);
            let mut cand_budget = MAX_SHRINK_CANDIDATES_PER_ROUND;
            let mut candidates: Vec<(Vec<LuaAstStmt>, Vec<LuaAstStmt>)> = Vec::new();
            if !cur_pre.is_empty() && cand_budget > 0 {
                cand_budget -= 1;
                candidates.push((Vec::new(), cur_body.clone()));
                for rp in reduce_stmt_list(&cur_pre, 0, &mut cand_budget) {
                    candidates.push((rp, cur_body.clone()));
                }
            }
            for rb in reduce_stmt_list(&cur_body, 0, &mut cand_budget) {
                candidates.push((cur_pre.clone(), rb));
            }
            candidates.sort_by_key(|(p, b)| ast_program_node_count(p, b));

            let mut accepted = None;
            for (cand_pre, cand_body) in candidates {
                if ast_program_node_count(&cand_pre, &cand_body) >= cur_budget {
                    continue;
                }
                let cand_src = format_lua_program(&params, &cand_pre, &cand_body);
                if classify_fn(&cand_src).as_deref() == Some(target_class.as_str()) {
                    accepted = Some((cand_pre, cand_body));
                    break;
                }
            }
            match accepted {
                Some((next_pre, next_body)) => {
                    cur_pre = next_pre;
                    cur_body = next_body;
                }
                None => return format_lua_program(&params, &cur_pre, &cur_body),
            }
        }
        format_lua_program(&params, &cur_pre, &cur_body)
    })
}

/// Automatically shrink a Lua 5.4 script that exhibits a Tier-A vs Tier-B mismatch under
/// [`diff_lua_tiers`], preserving the exact divergence category.
#[must_use]
pub fn shrink_lua_tier_diff(
    src: &str,
    input: &[u8],
    max_size: usize,
    seed: u64,
    max_fuel: u32,
) -> String {
    shrink_lua_with_classifier(src, |candidate| {
        diff_lua_tiers(candidate, input, max_size, seed, max_fuel)
            .err()
            .map(|msg| divergence_class(&msg))
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shrinker_reduces_bloated_lua_script_while_preserving_divergence_class() {
        let bloated = r#"
            local unused_preamble = 100 + 200
            return function(buf, max_size)
                local noise1 = 10 + 20 + 30
                local noise2 = noise1 * 2
                if true then
                    local trigger = (999 + 1)
                    if trigger == 1000 then
                        buf = "DIVERGENCE_SENTINEL"
                    end
                else
                    local dead_branch = 42
                end
                local tail_noise = 777
                return buf
            end
        "#;

        let initial_parts = parse_lua_mutator_chunk_parts(bloated).expect("valid Lua");
        let initial_nodes = ast_program_node_count(&initial_parts.1, &initial_parts.2);

        // Classifier simulates an oracle mismatch specifically when output is "DIVERGENCE_SENTINEL".
        let shrunk = shrink_lua_with_classifier(bloated, |cand| {
            let Ok(out) = super::super::eval_lua_with_input(cand, b"init", 256, 1, 10_000) else {
                return None;
            };
            if out == b"DIVERGENCE_SENTINEL" {
                Some(String::from("buffer mismatch"))
            } else {
                None
            }
        });

        let shrunk_parts = parse_lua_mutator_chunk_parts(&shrunk).expect("shrunk is valid Lua");
        let shrunk_nodes = ast_program_node_count(&shrunk_parts.1, &shrunk_parts.2);
        assert!(
            shrunk_nodes < initial_nodes / 2,
            "expected >2x node reduction: initial={initial_nodes}, shrunk={shrunk_nodes}\n{shrunk}"
        );
        assert!(
            !shrunk.contains("unused_preamble")
                && !shrunk.contains("noise1")
                && !shrunk.contains("tail_noise")
                && !shrunk.contains("dead_branch"),
            "shrunk program retained dead noise:\n{shrunk}"
        );
        let final_out =
            super::super::eval_lua_with_input(&shrunk, b"init", 256, 1, 10_000).expect("executes");
        assert_eq!(final_out, b"DIVERGENCE_SENTINEL");
    }
}
