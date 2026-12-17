//! PUC-Rio Lua 5.4 syntax error formatting, raw token lexeme rendering, closing-delimiter
//! diagnostics, and compiler resource limits (`MAXVARS`, `MAXREGS`, C nesting levels) for
//! [`super::lua_parser::LuaParser`].

use super::general::vm_meta::lua_short_src;
use super::lua_parser::{LuaAstExpr, LuaAstStmt, LuaParser, LuaTok};
use super::JitMutatorError;

/// Maximum simultaneous active local variables per Lua function (Lua 5.4 `MAXVARS`).
pub(super) const MAX_LOCAL_VARS: usize = 200;

/// Maximum syntactic arguments in a single call before exceeding `MAXREGS = 255`.
pub(super) const MAX_CALL_REGS: usize = 254;

/// Maximum raw lexeme bytes displayed inside `near '...'` error messages.
const MAX_NEAR_LEXEME_BYTES: usize = 80;

/// Canonical Lua 5.4 syntax recursion limit error message.
pub(super) const ERR_TOO_MANY_C_LEVELS: &str = "too many C levels (limit is 200)";

/// Strip any outer [`LuaAstExpr::Lined`] wrappers to inspect the underlying AST expression.
#[inline]
pub(crate) fn strip_lined_expr(mut expr: &LuaAstExpr) -> &LuaAstExpr {
    while let LuaAstExpr::Lined(_, inner) = expr {
        expr = inner;
    }
    expr
}

/// Map a [`LuaTok`] to its canonical Lua 5.4 lexical representation.
#[must_use]
pub(super) const fn tok_display(tok: &LuaTok) -> &'static str {
    match tok {
        LuaTok::Ident(_) => "<name>",
        LuaTok::Int(_) => "<integer>",
        LuaTok::Float(_) => "<number>",
        LuaTok::Str(_) => "<string>",
        LuaTok::KwAnd => "and",
        LuaTok::KwBreak => "break",
        LuaTok::KwDo => "do",
        LuaTok::KwElse => "else",
        LuaTok::KwElseif => "elseif",
        LuaTok::KwEnd => "end",
        LuaTok::KwFalse => "false",
        LuaTok::KwFor => "for",
        LuaTok::KwFunction => "function",
        LuaTok::KwGoto => "goto",
        LuaTok::KwIf => "if",
        LuaTok::KwIn => "in",
        LuaTok::KwLocal => "local",
        LuaTok::KwNil => "nil",
        LuaTok::KwNot => "not",
        LuaTok::KwOr => "or",
        LuaTok::KwRepeat => "repeat",
        LuaTok::KwReturn => "return",
        LuaTok::KwThen => "then",
        LuaTok::KwTrue => "true",
        LuaTok::KwUntil => "until",
        LuaTok::KwWhile => "while",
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
        LuaTok::Assign => "=",
        LuaTok::LParen => "(",
        LuaTok::RParen => ")",
        LuaTok::LBrace => "{",
        LuaTok::RBrace => "}",
        LuaTok::LBracket => "[",
        LuaTok::RBracket => "]",
        LuaTok::Semi => ";",
        LuaTok::Colon => ":",
        LuaTok::DoubleColon => "::",
        LuaTok::Comma => ",",
        LuaTok::Dot => ".",
        LuaTok::Concat => "..",
        LuaTok::Ellipsis => "...",
        LuaTok::Eof => "<eof>",
    }
}

/// Format raw source bytes for a `near '...'` suffix, escaping control and high bytes as `<\NNN>`.
fn format_raw_lexeme(raw: &[u8]) -> String {
    let slice = &raw[..raw.len().min(MAX_NEAR_LEXEME_BYTES)];
    let mut out = String::with_capacity(slice.len());
    for &b in slice {
        if (0x20..0x7f).contains(&b) {
            out.push(b as char);
        } else {
            use core::fmt::Write;
            let _ = write!(out, "<\\{b}>");
        }
    }
    out
}

/// Format a token for Lua 5.4 `near <tok>` syntax error diagnostics (`<eof>` unquoted, all other
/// tokens single-quoted preserving original numeric/string lexemes like `'1.000'`, `'[[a]]'`, `''aa''`).
#[must_use]
pub(super) fn format_near_token(src: &[u8], tok: &LuaTok, span: Option<(usize, usize)>) -> String {
    if *tok == LuaTok::Eof {
        return String::from("<eof>");
    }
    if let Some((start, end)) = span {
        if start < end && end <= src.len() {
            return format!("'{}'", format_raw_lexeme(&src[start..end]));
        }
    }
    match tok {
        LuaTok::Ident(s) => format!("'{s}'"),
        LuaTok::Int(i) => format!("'{i}'"),
        LuaTok::Float(bits) => format!("'{}'", f64::from_bits(*bits)),
        LuaTok::Str(bytes) => format!("'{}'", format_raw_lexeme(bytes)),
        other => format!("'{}'", tok_display(other)),
    }
}

/// Format an invalid single-byte lexer token (`unexpected symbol near '<\1>'`).
#[must_use]
pub(super) fn format_unexpected_byte(b: u8, line: u32) -> JitMutatorError {
    let msg = if (0x20..0x7f).contains(&b) {
        format!("unexpected symbol near '{}'", b as char)
    } else {
        format!("unexpected symbol near '<\\{b}>'")
    };
    format_lined_syntax_err(line, msg)
}

/// Attach a `:<line>: ` prefix to a [`JitMutatorError::SyntaxError`] when `line > 0`.
#[must_use]
pub(super) fn format_lined_syntax_err(line: u32, msg: impl core::fmt::Display) -> JitMutatorError {
    if line > 0 {
        JitMutatorError::SyntaxError(format!(":{line}: {msg}"))
    } else {
        JitMutatorError::SyntaxError(msg.to_string())
    }
}

/// Return `true` when `msg` already begins with `:<digits>: `.
fn has_leading_line_prefix(msg: &str) -> bool {
    let Some(rest) = msg.strip_prefix(':') else {
        return false;
    };
    let digits = rest.bytes().take_while(u8::is_ascii_digit).count();
    digits > 0 && rest.as_bytes().get(digits) == Some(&b':')
}

/// Format a parse or lowering error returned by Lua `load()` using PUC-Rio `luaO_chunkid`
/// (`<short_src>:<line>: <msg>` with `short_src.len() <= 59`).
#[must_use]
pub(crate) fn format_load_compile_error(chunk_name: &str, err: &JitMutatorError) -> String {
    let short = lua_short_src(chunk_name);
    let inner = match err {
        JitMutatorError::SyntaxError(m) | JitMutatorError::UnsupportedConstruct(m) => m.as_str(),
        other => return format!("{short}:1: {other}"),
    };
    if has_leading_line_prefix(inner) {
        format!("{short}{inner}")
    } else {
        format!("{short}:1: {inner}")
    }
}

impl LuaParser<'_> {
    /// Return the 1-based line number of token index `idx`, falling back to `cur_line()`.
    #[inline]
    pub(super) fn line_at(&self, idx: usize) -> u32 {
        self.tok_lines.get(idx).copied().unwrap_or_else(|| self.cur_line())
    }

    /// Format a `near <tok>` string for token index `idx`.
    pub(super) fn near_at(&self, idx: usize) -> String {
        let tok = self.tokens.get(idx).unwrap_or(&LuaTok::Eof);
        let span = self.tok_spans.get(idx).copied();
        format_near_token(self.src, tok, span)
    }

    /// Build a lined syntax error pointing at token index `idx`.
    pub(super) fn syntax_err_at(
        &self,
        idx: usize,
        msg: impl core::fmt::Display,
    ) -> JitMutatorError {
        let near = self.near_at(idx);
        format_lined_syntax_err(self.line_at(idx), format!("{msg} near {near}"))
    }

    /// Build a lined syntax error pointing at the current peek token (`self.pos`).
    pub(super) fn syntax_err_cur(&self, msg: impl core::fmt::Display) -> JitMutatorError {
        self.syntax_err_at(self.pos, msg)
    }

    /// Build a lined syntax error at the current line without an extra `near <tok>` suffix.
    pub(super) fn syntax_err_line(&self, msg: impl core::fmt::Display) -> JitMutatorError {
        format_lined_syntax_err(self.cur_line(), msg)
    }

    /// Consume `expected` or raise `'<expected>' expected near <got>`.
    pub(super) fn expect(&mut self, expected: &LuaTok) -> Result<(), JitMutatorError> {
        let idx = self.pos;
        let got = self.next();
        if &got == expected {
            Ok(())
        } else {
            Err(self.syntax_err_at(idx, format!("'{}' expected", tok_display(expected))))
        }
    }

    /// Consume closing delimiter `close` matching `open` opened at `open_line`.
    pub(super) fn expect_closing(
        &mut self,
        close: &LuaTok,
        open: &LuaTok,
        open_line: u32,
    ) -> Result<(), JitMutatorError> {
        let idx = self.pos;
        let got = self.next();
        if &got == close {
            return Ok(());
        }
        let close_s = tok_display(close);
        let err_line = self.line_at(idx);
        if open_line > 0 && err_line != open_line {
            let open_s = tok_display(open);
            Err(self.syntax_err_at(
                idx,
                format!("'{close_s}' expected (to close '{open_s}' at line {open_line})"),
            ))
        } else {
            Err(self.syntax_err_at(idx, format!("'{close_s}' expected")))
        }
    }

    /// Consume an identifier token or raise `<name> expected near <got>`.
    pub(super) fn expect_ident(&mut self) -> Result<String, JitMutatorError> {
        let idx = self.pos;
        match self.next() {
            LuaTok::Ident(s) => Ok(s),
            _ => Err(self.syntax_err_at(idx, "<name> expected")),
        }
    }

    /// Record `count` newly active local variables in the current function and enforce `MAXVARS`.
    pub(super) fn add_active_locals(&mut self, count: usize) -> Result<(), JitMutatorError> {
        if !self.emit_lines {
            return Ok(());
        }
        if let Some((fn_line, active)) = self.fn_locals.last_mut() {
            *active = active.saturating_add(count);
            if *active > MAX_LOCAL_VARS {
                let where_fn = if *fn_line == 0 {
                    String::from("in main function")
                } else {
                    format!("in function at line {fn_line}")
                };
                return Err(format_lined_syntax_err(
                    self.cur_line(),
                    format!("too many local variables (limit is {MAX_LOCAL_VARS}) {where_fn}"),
                ));
            }
        }
        Ok(())
    }

    /// Wrap `expr` in [`LuaAstExpr::Lined`] only when line tracking is active and `line` differs
    /// from the enclosing statement start line.
    #[inline]
    pub(super) fn wrap_lined(&self, line: u32, expr: LuaAstExpr) -> LuaAstExpr {
        if self.emit_lines && line != 0 && line != self.stmt_start_line {
            LuaAstExpr::Lined(line, Box::new(expr))
        } else {
            expr
        }
    }

    /// Adjust trailing line annotations emitted around a parsed statement to match PUC-Rio Lua 5.4
    /// line-hook and stack-trace line numbering for closures, multi-line `return`, and binary assignments.
    pub(super) fn adjust_stmt_line_annotations(
        &self,
        stmt: &mut LuaAstStmt,
        stmts: &mut Vec<LuaAstStmt>,
        lead_ln: u32,
        pushed_lead_line: bool,
        last_line: &mut u32,
    ) {
        let end_ln =
            self.pos.checked_sub(1).and_then(|p| self.tok_lines.get(p).copied()).unwrap_or(0);
        if matches!(stmt, LuaAstStmt::FuncDecl { .. }) {
            if end_ln != 0 && end_ln != *last_line {
                stmts.push(LuaAstStmt::Line(end_ln));
                *last_line = end_ln;
            }
        } else if let LuaAstStmt::Local { inits, .. } = stmt {
            let single_fn_lit = inits.len() == 1
                && matches!(strip_lined_expr(&inits[0]), LuaAstExpr::FuncLit { .. });
            if single_fn_lit && end_ln > lead_ln {
                if pushed_lead_line {
                    stmts.pop();
                }
                stmts.push(LuaAstStmt::Line(end_ln));
                *last_line = end_ln;
            }
        } else if matches!(stmt, LuaAstStmt::Return(Some(_)) | LuaAstStmt::ReturnMulti(_)) {
            let only_last_effect = match stmt {
                LuaAstStmt::Return(Some(_)) => true,
                LuaAstStmt::ReturnMulti(es) => {
                    es.len() >= 2
                        && es[..es.len() - 1]
                            .iter()
                            .all(super::lua_parser_ext::is_pure_literal_expr)
                }
                _ => false,
            };
            if only_last_effect && end_ln > *last_line {
                stmts.push(LuaAstStmt::Line(end_ln));
                *last_line = end_ln;
            }
        } else if let LuaAstStmt::Assign { targets, values } = stmt {
            if targets.len() == 1 && values.len() == 1 {
                if let (LuaAstExpr::Ident(_), LuaAstExpr::Lined(op_ln, inner_val)) =
                    (&targets[0], &values[0])
                {
                    if matches!(inner_val.as_ref(), LuaAstExpr::Binary { .. }) && *op_ln > lead_ln {
                        if pushed_lead_line {
                            stmts.pop();
                        }
                        if end_ln > *op_ln {
                            let t = core::mem::replace(&mut targets[0], LuaAstExpr::Nil);
                            targets[0] = LuaAstExpr::Lined(end_ln, Box::new(t));
                            *last_line = end_ln;
                        }
                    }
                }
            }
        }
    }
}
