//! Lua 5.4 Lexer and Recursive-Descent AST Parser (`boajit::jit::mutator_jit::lua_parser`).

use super::JitMutatorError;

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum LuaTok {
    Ident(String),
    Int(i64),
    Float(u64),
    Str(Vec<u8>),
    KwAnd,
    KwBreak,
    KwDo,
    KwElse,
    KwElseif,
    KwEnd,
    KwFalse,
    KwFor,
    KwFunction,
    KwGoto,
    KwIf,
    KwIn,
    KwLocal,
    KwNil,
    KwNot,
    KwOr,
    KwRepeat,
    KwReturn,
    KwThen,
    KwTrue,
    KwUntil,
    KwWhile,
    Plus,
    Minus,
    Star,
    Slash,
    FloorDiv,
    Percent,
    Caret,
    Hash,
    Amp,
    Tilde,
    Pipe,
    Shl,
    Shr,
    EqEq,
    TildeEq,
    LtEq,
    GtEq,
    Lt,
    Gt,
    Assign,
    LParen,
    RParen,
    LBrace,
    RBrace,
    LBracket,
    RBracket,
    Semi,
    Colon,
    DoubleColon,
    Comma,
    Dot,
    Concat,
    Ellipsis,
    Eof,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum LuaAstExpr {
    Nil,
    Bool(bool),
    Int(i64),
    Float(u64),
    Str(Vec<u8>),
    Ident(String),
    Vararg,
    FuncLit {
        params: Vec<String>,
        is_vararg: bool,
        body: Vec<LuaAstStmt>,
    },
    TableLit(Vec<LuaAstExpr>),
    TableMap(Vec<(Option<LuaAstExpr>, LuaAstExpr)>),
    Index(Box<LuaAstExpr>, Box<LuaAstExpr>),
    Field(Box<LuaAstExpr>, String),
    Call {
        callee: Box<LuaAstExpr>,
        method: Option<String>,
        args: Vec<LuaAstExpr>,
    },
    Unary {
        op: LuaTok,
        expr: Box<LuaAstExpr>,
    },
    Binary {
        op: LuaTok,
        lhs: Box<LuaAstExpr>,
        rhs: Box<LuaAstExpr>,
    },
    /// Optional 1-based source line override emitted only when line tracking is active and an
    /// operator, call, index, field, or iterator expression sits on a different line than its
    /// enclosing statement start.
    Lined(u32, Box<LuaAstExpr>),
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum LuaAstStmt {
    Local {
        names: Vec<String>,
        inits: Vec<LuaAstExpr>,
    },
    Assign {
        targets: Vec<LuaAstExpr>,
        values: Vec<LuaAstExpr>,
    },
    If {
        cond: LuaAstExpr,
        then_body: Vec<LuaAstStmt>,
        else_body: Vec<LuaAstStmt>,
    },
    While {
        cond: LuaAstExpr,
        body: Vec<LuaAstStmt>,
    },
    RepeatUntil {
        body: Vec<LuaAstStmt>,
        cond: LuaAstExpr,
    },
    ForRange {
        var: String,
        start: LuaAstExpr,
        end: LuaAstExpr,
        step: Option<LuaAstExpr>,
        body: Vec<LuaAstStmt>,
    },
    ForIn {
        vars: Vec<String>,
        iter: LuaAstExpr,
        body: Vec<LuaAstStmt>,
    },
    DoBlock(Vec<LuaAstStmt>),
    Break,
    Goto(String),
    Label(String),
    Return(Option<LuaAstExpr>),
    ReturnMulti(Vec<LuaAstExpr>),
    CallStmt(LuaAstExpr),
    FuncDecl {
        name: String,
        params: Vec<String>,
        body: Vec<LuaAstStmt>,
    },
    /// 1-based source line annotation emitted only by [`parse_lua_chunk_stmts_lined`].
    Line(u32),
}

pub fn parse_lua_mutator_chunk(
    src: &str,
) -> Result<(Vec<String>, Vec<LuaAstStmt>), JitMutatorError> {
    let (params, mut pre_stmts, mut body) = parse_lua_mutator_chunk_parts(src)?;
    pre_stmts.append(&mut body);
    Ok((params, pre_stmts))
}

/// Parsed components of a Lua mutator chunk: `(params, preamble_stmts, mutator_body_stmts)`.
pub type LuaChunkParts = (Vec<String>, Vec<LuaAstStmt>, Vec<LuaAstStmt>);

/// Parse a Lua mutator chunk into `(params, preamble_stmts, mutator_body_stmts)`.
pub fn parse_lua_mutator_chunk_parts(src: &str) -> Result<LuaChunkParts, JitMutatorError> {
    let tokens = lex_lua(src)?;
    let mut parser = LuaParser::new(tokens);
    parser.parse_chunk_parts()
}

/// Parse an arbitrary Lua 5.4 chunk directly into its top-level AST statement list.
pub fn parse_lua_chunk_stmts(src: &str) -> Result<Vec<LuaAstStmt>, JitMutatorError> {
    parse_lua_chunk_stmts_bytes(src.as_bytes())
}

/// Parse raw Lua 5.4 chunk bytes (may contain non-UTF-8 literals/comments) into AST statements.
pub fn parse_lua_chunk_stmts_bytes(bytes: &[u8]) -> Result<Vec<LuaAstStmt>, JitMutatorError> {
    let (tokens, tok_lines, tok_spans) = lex_lua_with_lines_spans(bytes, true, false)?;
    let mut parser = LuaParser::new_with_spans(bytes, tokens, tok_lines, tok_spans, false);
    let stmts = parser.parse_block_until(&[LuaTok::Eof])?;
    parser.expect(&LuaTok::Eof)?;
    Ok(stmts)
}

/// Parse an arbitrary Lua 5.4 chunk preserving 1-based [`LuaAstStmt::Line`] markers for
/// runtime `file:line` error reporting and `debug.traceback`/`debug.getinfo`.
pub fn parse_lua_chunk_stmts_lined(src: &str) -> Result<Vec<LuaAstStmt>, JitMutatorError> {
    parse_lua_chunk_stmts_lined_bytes(src.as_bytes())
}

/// Parse raw Lua 5.4 chunk bytes preserving 1-based [`LuaAstStmt::Line`] markers (skipping line-1 `#` comment).
pub fn parse_lua_chunk_stmts_lined_bytes(bytes: &[u8]) -> Result<Vec<LuaAstStmt>, JitMutatorError> {
    parse_lua_chunk_stmts_lined_bytes_opts(bytes, true)
}

/// Parse raw Lua 5.4 chunk bytes preserving 1-based [`LuaAstStmt::Line`] markers with explicit
/// `skip_shebang` control (`false` for string `load()`, `true` for `@file` chunks).
pub fn parse_lua_chunk_stmts_lined_bytes_opts(
    bytes: &[u8],
    skip_shebang: bool,
) -> Result<Vec<LuaAstStmt>, JitMutatorError> {
    let (tokens, tok_lines, tok_spans) = lex_lua_with_lines_spans(bytes, skip_shebang, false)?;
    let mut parser = LuaParser::new_with_spans(bytes, tokens, tok_lines, tok_spans, true);
    let stmts = parser.parse_block_until(&[LuaTok::Eof])?;
    parser.expect(&LuaTok::Eof)?;
    Ok(stmts)
}

/// UTF-8 Byte Order Mark skipped at byte 0 of a Lua chunk.
const UTF8_BOM: &[u8] = &[0xEF, 0xBB, 0xBF];
/// First-line Unix `#...` comment prefix skipped on line 1 of a Lua chunk (Lua 5.4 `luaL_loadfilex`).
const SHEBANG_PREFIX: &[u8] = b"#";

/// Return `true` for Lua 5.4 ASCII whitespace (including `0x0b` vertical tab `\v`).
#[inline]
const fn is_lua_whitespace(b: u8) -> bool {
    matches!(b, b' ' | b'\t' | b'\n' | b'\r' | 0x0b | 0x0c)
}

/// Skip an optional UTF-8 BOM at byte 0 and an optional line-1 `#!...` shebang.
#[inline]
fn skip_bom_and_shebang(bytes: &[u8]) -> usize {
    let mut i = if bytes.starts_with(UTF8_BOM) { UTF8_BOM.len() } else { 0 };
    if bytes[i..].starts_with(SHEBANG_PREFIX) {
        while i < bytes.len() && bytes[i] != b'\n' && bytes[i] != b'\r' {
            i += 1;
        }
    }
    i
}

use super::lua_parser_ext::{normalize_long_string_newlines, skip_one_lua_newline};

/// Return the byte offset in `src` of the top-level `return` keyword (at block nesting depth `0`).
#[must_use]
pub fn find_top_level_return_byte_offset(src: &str) -> Option<usize> {
    let bytes = src.as_bytes();
    let len = bytes.len();
    let mut i = skip_bom_and_shebang(bytes);
    let mut depth = 0usize;

    while i < len {
        let b = bytes[i];
        if is_lua_whitespace(b) {
            i += 1;
            continue;
        }
        if b == b'-' && i + 1 < len && bytes[i + 1] == b'-' {
            i += 2;
            if let Some((eq_count, content_start)) = match_long_bracket_open(bytes, i) {
                let Ok((_, next_i)) = scan_long_bracket_content(bytes, content_start, eq_count)
                else {
                    return None;
                };
                i = next_i;
            } else {
                while i < len && bytes[i] != b'\n' && bytes[i] != b'\r' {
                    i += 1;
                }
            }
            continue;
        }
        if b == b'"' || b == b'\'' {
            let Ok((_, next_i)) = lex_quoted_string(bytes, i) else {
                return None;
            };
            i = next_i;
            continue;
        }
        if b == b'\\' {
            if let Some(Ok((_, next_i))) =
                super::lua_parser_ext::lex_backslash_continuation_or_escaped_quote(bytes, i)
            {
                i = next_i;
                continue;
            }
        }
        if let Some((eq_count, content_start)) = match_long_bracket_open(bytes, i) {
            let Ok((_, next_i)) = scan_long_bracket_content(bytes, content_start, eq_count) else {
                return None;
            };
            i = next_i;
            continue;
        }
        if b.is_ascii_digit() || (b == b'.' && bytes.get(i + 1).is_some_and(u8::is_ascii_digit)) {
            let Ok((_, next_i)) = lex_number(bytes, i) else {
                return None;
            };
            i = next_i;
            continue;
        }
        if b.is_ascii_alphabetic() || b == b'_' {
            let start = i;
            i += 1;
            while i < len && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'_') {
                i += 1;
            }
            match &src[start..i] {
                "return" if depth == 0 => return Some(start),
                "function" | "if" | "do" | "repeat" => depth += 1,
                "end" | "until" => depth = depth.saturating_sub(1),
                _ => {}
            }
            continue;
        }
        let Ok((_, adv)) = lex_punct(bytes, i) else {
            return None;
        };
        i += adv;
    }
    None
}

fn match_long_bracket_open(bytes: &[u8], start: usize) -> Option<(usize, usize)> {
    if bytes.get(start).copied() != Some(b'[') {
        return None;
    }
    let mut i = start + 1;
    let mut eq_count = 0usize;
    while i < bytes.len() && bytes[i] == b'=' {
        eq_count += 1;
        i += 1;
    }
    if bytes.get(i).copied() == Some(b'[') {
        Some((eq_count, i + 1))
    } else {
        None
    }
}

fn scan_long_bracket_content(
    bytes: &[u8],
    content_start: usize,
    eq_count: usize,
) -> Result<(Vec<u8>, usize), JitMutatorError> {
    let start = skip_one_lua_newline(bytes, content_start);
    let mut i = start;
    while i < bytes.len() {
        if bytes[i] == b']' && i + 1 + eq_count < bytes.len() {
            let eqs_ok = bytes[i + 1..i + 1 + eq_count].iter().all(|&c| c == b'=');
            if eqs_ok && bytes[i + 1 + eq_count] == b']' {
                return Ok((normalize_long_string_newlines(&bytes[start..i]), i + 2 + eq_count));
            }
        }
        i += 1;
    }
    Err(JitMutatorError::SyntaxError(String::from("unfinished long string near <eof>")))
}

type LexedTokens = (Vec<LuaTok>, Vec<u32>, Vec<(usize, usize)>);

fn lex_lua(src: &str) -> Result<Vec<LuaTok>, JitMutatorError> {
    lex_lua_with_lines_spans(src.as_bytes(), true, true).map(|(toks, _, _)| toks)
}

fn attach_lex_line(err: JitMutatorError, line: u32) -> JitMutatorError {
    match err {
        JitMutatorError::SyntaxError(m) | JitMutatorError::UnsupportedConstruct(m) => {
            super::lua_parser_diag::format_lined_syntax_err(line, m)
        }
        other => other,
    }
}

fn lex_lua_with_lines_spans(
    bytes: &[u8],
    skip_shebang: bool,
    allow_llm_backslash_escapes: bool,
) -> Result<LexedTokens, JitMutatorError> {
    let len = bytes.len();
    let mut i = if skip_shebang {
        skip_bom_and_shebang(bytes)
    } else if bytes.starts_with(UTF8_BOM) {
        UTF8_BOM.len()
    } else {
        0
    };
    let mut line = 1u32 + super::lua_parser_ext::count_lua_newlines(&bytes[..i]);
    let mut prev_i = i;
    let mut out = Vec::new();
    let mut lines = Vec::new();
    let mut spans = Vec::new();
    let advance_line = |pos: usize, line: &mut u32, prev_i: &mut usize| -> u32 {
        if pos > *prev_i {
            *line = line
                .saturating_add(super::lua_parser_ext::count_lua_newlines(&bytes[*prev_i..pos]));
            *prev_i = pos;
        }
        *line
    };

    let mut push = |tok: LuaTok, start: usize, end: usize, ln: u32| {
        out.push(tok);
        lines.push(ln);
        spans.push((start, end));
    };

    while i < len {
        let b = bytes[i];
        if is_lua_whitespace(b) {
            i += 1;
            continue;
        }
        let cur_ln = advance_line(i, &mut line, &mut prev_i);
        if b == b'-' && i + 1 < len && bytes[i + 1] == b'-' {
            i += 2;
            if let Some((eq_count, content_start)) = match_long_bracket_open(bytes, i) {
                let (_, next_i) = scan_long_bracket_content(bytes, content_start, eq_count)
                    .map_err(|e| attach_lex_line(e, cur_ln))?;
                i = next_i;
            } else {
                while i < len && bytes[i] != b'\n' && bytes[i] != b'\r' {
                    i += 1;
                }
            }
            continue;
        }
        if b == b'"' || b == b'\'' {
            let (s, next_i) =
                lex_quoted_string(bytes, i).map_err(|e| attach_lex_line(e, cur_ln))?;
            push(LuaTok::Str(s), i, next_i, cur_ln);
            i = next_i;
            continue;
        }
        if allow_llm_backslash_escapes && b == b'\\' {
            if let Some(res) =
                super::lua_parser_ext::lex_backslash_continuation_or_escaped_quote(bytes, i)
            {
                let (opt_s, next_i) = res.map_err(|e| attach_lex_line(e, cur_ln))?;
                if let Some(s) = opt_s {
                    push(LuaTok::Str(s), i, next_i, cur_ln);
                }
                i = next_i;
                continue;
            }
        }
        if let Some((eq_count, content_start)) = match_long_bracket_open(bytes, i) {
            let (s, next_i) = scan_long_bracket_content(bytes, content_start, eq_count)
                .map_err(|e| attach_lex_line(e, cur_ln))?;
            push(LuaTok::Str(s), i, next_i, cur_ln);
            i = next_i;
            continue;
        }
        if b.is_ascii_digit() || (b == b'.' && bytes.get(i + 1).is_some_and(u8::is_ascii_digit)) {
            let (tok, next_i) = lex_number(bytes, i).map_err(|e| attach_lex_line(e, cur_ln))?;
            push(tok, i, next_i, cur_ln);
            i = next_i;
            continue;
        }
        if b.is_ascii_alphabetic() || b == b'_' {
            let start = i;
            i += 1;
            while i < len && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'_') {
                i += 1;
            }
            let word = core::str::from_utf8(&bytes[start..i]).unwrap_or("");
            push(super::lua_parser_ext::lex_keyword_or_ident(word), start, i, cur_ln);
            continue;
        }
        let (tok, adv) = lex_punct(bytes, i)
            .map_err(|_| super::lua_parser_diag::format_unexpected_byte(b, cur_ln))?;
        push(tok, i, i + adv, cur_ln);
        i += adv;
    }
    let eof_ln = advance_line(len, &mut line, &mut prev_i);
    push(LuaTok::Eof, len, len, eof_ln);
    Ok((out, lines, spans))
}

fn lex_quoted_string(
    bytes: &[u8],
    start_quote: usize,
) -> Result<(Vec<u8>, usize), JitMutatorError> {
    let quote = bytes[start_quote];
    let mut i = start_quote + 1;
    let mut buf = Vec::new();
    while i < bytes.len() {
        let c = bytes[i];
        if c == quote {
            return Ok((buf, i + 1));
        }
        if c == b'\n' || c == b'\r' {
            return Err(JitMutatorError::SyntaxError(String::from("unfinished string near <eol>")));
        }
        if c == b'\\' {
            i = lex_string_escape(bytes, i + 1, &mut buf)?;
        } else {
            buf.push(c);
            i += 1;
        }
    }
    Err(JitMutatorError::SyntaxError(String::from("unfinished string near <eof>")))
}

fn lex_utf8_brace_escape(
    bytes: &[u8],
    i_esc: usize,
    buf: &mut Vec<u8>,
) -> Result<usize, JitMutatorError> {
    super::lua_parser_ext::lex_utf8_brace_escape_ext(bytes, i_esc, buf)
}

pub(super) fn lex_string_escape(
    bytes: &[u8],
    i_esc: usize,
    buf: &mut Vec<u8>,
) -> Result<usize, JitMutatorError> {
    if i_esc >= bytes.len() {
        return Err(JitMutatorError::SyntaxError(String::from("unfinished string near <eof>")));
    }
    let esc = bytes[i_esc];
    match esc {
        b'n' => {
            buf.push(b'\n');
            Ok(i_esc + 1)
        }
        b'r' => {
            buf.push(b'\r');
            Ok(i_esc + 1)
        }
        b't' => {
            buf.push(b'\t');
            Ok(i_esc + 1)
        }
        b'0' if i_esc + 1 >= bytes.len() || !bytes[i_esc + 1].is_ascii_digit() => {
            buf.push(0);
            Ok(i_esc + 1)
        }
        b'a' | b'b' | b'f' | b'v' => {
            let b = match esc {
                b'a' => 0x07,
                b'b' => 0x08,
                b'f' => 0x0c,
                _ => 0x0b,
            };
            buf.push(b);
            Ok(i_esc + 1)
        }
        b'z' => {
            let mut i = i_esc + 1;
            while i < bytes.len() && is_lua_whitespace(bytes[i]) {
                i += 1;
            }
            Ok(i)
        }
        b'u' => lex_utf8_brace_escape(bytes, i_esc, buf),
        b'\r' => {
            buf.push(b'\n');
            Ok(if bytes.get(i_esc + 1) == Some(&b'\n') { i_esc + 2 } else { i_esc + 1 })
        }
        b'\n' => {
            buf.push(b'\n');
            Ok(if bytes.get(i_esc + 1) == Some(&b'\r') { i_esc + 2 } else { i_esc + 1 })
        }
        b'\\' | b'\'' | b'"' => {
            buf.push(esc);
            Ok(i_esc + 1)
        }
        b'x' => super::lua_parser_ext::lex_hex_byte_escape(bytes, i_esc, buf),
        d if d.is_ascii_digit() => {
            let mut val = u32::from(d - b'0');
            let mut i = i_esc + 1;
            for _ in 0..2 {
                if i < bytes.len() && bytes[i].is_ascii_digit() {
                    val = val * 10 + u32::from(bytes[i] - b'0');
                    i += 1;
                } else {
                    break;
                }
            }
            if val > 255 {
                let end = (i + 1).min(bytes.len());
                let near =
                    super::lua_parser_ext::format_escape_near(bytes, i_esc.saturating_sub(1), end);
                return Err(JitMutatorError::SyntaxError(format!(
                    "decimal escape too large near '{near}'"
                )));
            }
            buf.push(val as u8);
            Ok(i)
        }
        other => {
            let near = super::lua_parser_ext::format_escape_near(
                bytes,
                i_esc.saturating_sub(1),
                i_esc + 1,
            );
            let _ = other;
            Err(JitMutatorError::SyntaxError(format!("invalid escape sequence near '{near}'")))
        }
    }
}

fn lex_number(bytes: &[u8], start: usize) -> Result<(LuaTok, usize), JitMutatorError> {
    let len = bytes.len();
    let mut i = start;
    if bytes[i] == b'0' && i + 1 < len && (bytes[i + 1] == b'x' || bytes[i + 1] == b'X') {
        i += 2;
        let hex_start = i;
        while i < len && bytes[i].is_ascii_hexdigit() {
            i += 1;
        }
        let mut is_hex_float = false;
        if i < len && bytes[i] == b'.' && (i + 1 >= len || bytes[i + 1] != b'.') {
            is_hex_float = true;
            i += 1;
            while i < len && bytes[i].is_ascii_hexdigit() {
                i += 1;
            }
        }
        if i < len && (bytes[i] == b'p' || bytes[i] == b'P') {
            is_hex_float = true;
            i += 1;
            if i < len && (bytes[i] == b'+' || bytes[i] == b'-') {
                i += 1;
            }
            while i < len && bytes[i].is_ascii_digit() {
                i += 1;
            }
        }
        if i < len && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'_') {
            return Err(JitMutatorError::SyntaxError(String::from("malformed number")));
        }
        if is_hex_float {
            let full = core::str::from_utf8(&bytes[start..i])
                .map_err(|_| JitMutatorError::SyntaxError(String::from("malformed number")))?;
            let f = super::general::parse_c99_hex_float(full).ok_or_else(|| {
                JitMutatorError::SyntaxError(format!("malformed number near '{full}'"))
            })?;
            return Ok((LuaTok::Float(f.to_bits()), i));
        }
        let v = super::lua_parser_ext::parse_wrapping_hex_u64(&bytes[hex_start..i])?;
        return Ok((LuaTok::Int(v as i64), i));
    }
    while i < len && bytes[i].is_ascii_digit() {
        i += 1;
    }
    let mut is_float = false;
    if i < len && bytes[i] == b'.' && (i + 1 >= len || bytes[i + 1] != b'.') {
        is_float = true;
        i += 1;
        while i < len && bytes[i].is_ascii_digit() {
            i += 1;
        }
    }
    if i < len && (bytes[i] == b'e' || bytes[i] == b'E') {
        is_float = true;
        i += 1;
        if i < len && (bytes[i] == b'+' || bytes[i] == b'-') {
            i += 1;
        }
        while i < len && bytes[i].is_ascii_digit() {
            i += 1;
        }
    }
    if i < len && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'_') {
        return Err(JitMutatorError::SyntaxError(String::from("malformed number")));
    }
    let s = core::str::from_utf8(&bytes[start..i]).map_err(|_| {
        JitMutatorError::UnsupportedConstruct(String::from("invalid number literal"))
    })?;
    if is_float {
        let f = s.parse::<f64>().map_err(|e| {
            JitMutatorError::UnsupportedConstruct(format!("invalid float literal {s}: {e}"))
        })?;
        return Ok((LuaTok::Float(f.to_bits()), i));
    }
    if let Ok(v) = s.parse::<i64>() {
        return Ok((LuaTok::Int(v), i));
    }
    let f = s.parse::<f64>().map_err(|e| {
        JitMutatorError::UnsupportedConstruct(format!("invalid integer literal {s}: {e}"))
    })?;
    Ok((LuaTok::Float(f.to_bits()), i))
}

use super::lua_parser_ext::lex_punct;

pub(super) const MAX_PARSE_DEPTH: usize = 256;

pub(super) struct LuaParser<'s> {
    pub(super) src: &'s [u8],
    pub(super) tokens: Vec<LuaTok>,
    pub(super) tok_lines: Vec<u32>,
    pub(super) tok_spans: Vec<(usize, usize)>,
    pub(super) emit_lines: bool,
    pub(super) stmt_start_line: u32,
    pub(super) fn_locals: Vec<(u32, usize)>,
    pub(super) pos: usize,
    pub(super) depth: usize,
}

use super::lua_parser_ext::extract_trailing_named_func;

impl<'s> LuaParser<'s> {
    fn new(tokens: Vec<LuaTok>) -> Self {
        Self::new_with_spans(&[], tokens, Vec::new(), Vec::new(), false)
    }

    fn new_with_spans(
        src: &'s [u8],
        tokens: Vec<LuaTok>,
        tok_lines: Vec<u32>,
        tok_spans: Vec<(usize, usize)>,
        emit_lines: bool,
    ) -> Self {
        Self {
            src,
            tokens,
            tok_lines,
            tok_spans,
            emit_lines,
            stmt_start_line: 0,
            fn_locals: vec![(0, 0)],
            pos: 0,
            depth: 0,
        }
    }

    #[inline]
    pub(super) fn cur_line(&self) -> u32 {
        self.tok_lines.get(self.pos).copied().unwrap_or(0)
    }

    pub(super) fn peek(&self) -> &LuaTok {
        self.tokens.get(self.pos).unwrap_or(&LuaTok::Eof)
    }

    pub(super) fn next(&mut self) -> LuaTok {
        let t = self.peek().clone();
        if self.pos < self.tokens.len() {
            self.pos += 1;
        }
        t
    }

    pub(super) fn eat(&mut self, expected: &LuaTok) -> bool {
        if self.peek() == expected {
            self.next();
            true
        } else {
            false
        }
    }

    fn parse_chunk_parts(&mut self) -> Result<LuaChunkParts, JitMutatorError> {
        let mut pre_stmts = Vec::new();
        while *self.peek() != LuaTok::Eof {
            while self.eat(&LuaTok::Semi) {}
            if *self.peek() == LuaTok::KwReturn {
                self.next();
                if *self.peek() == LuaTok::KwFunction {
                    self.next();
                    let (params, body) = self.parse_func_params_and_body()?;
                    self.eat(&LuaTok::Semi);
                    return Ok((params, pre_stmts, body));
                }
                let ret_expr = self.parse_expr()?;
                if self.eat(&LuaTok::Comma) {
                    let mut exprs = vec![ret_expr];
                    loop {
                        exprs.push(self.parse_expr()?);
                        if !self.eat(&LuaTok::Comma) {
                            break;
                        }
                    }
                    self.eat(&LuaTok::Semi);
                    pre_stmts.push(LuaAstStmt::ReturnMulti(exprs));
                    return Ok((
                        vec![String::from("buf"), String::from("max_size")],
                        Vec::new(),
                        pre_stmts,
                    ));
                }
                self.eat(&LuaTok::Semi);
                if let LuaAstExpr::Ident(ref fn_name) = ret_expr {
                    if let Some((params, body)) =
                        extract_trailing_named_func(&mut pre_stmts, fn_name)
                    {
                        return Ok((params, pre_stmts, body));
                    }
                }
                pre_stmts.push(LuaAstStmt::Return(Some(ret_expr)));
                return Ok((
                    vec![String::from("buf"), String::from("max_size")],
                    Vec::new(),
                    pre_stmts,
                ));
            }
            let stmt = self.parse_stmt()?;
            pre_stmts.push(stmt);
        }
        if !pre_stmts.is_empty() {
            return Ok((
                vec![String::from("buf"), String::from("max_size")],
                Vec::new(),
                pre_stmts,
            ));
        }
        Err(JitMutatorError::UnsupportedConstruct(String::from(
            "Lua mutator script missing top-level return function",
        )))
    }

    fn parse_func_params_and_body(
        &mut self,
    ) -> Result<(Vec<String>, Vec<LuaAstStmt>), JitMutatorError> {
        let (mut params, is_vararg, body) = self.parse_func_params_vararg_and_body()?;
        if is_vararg {
            params.push(String::from("..."));
        }
        Ok((params, body))
    }

    pub(super) fn parse_func_params_vararg_and_body(
        &mut self,
    ) -> Result<(Vec<String>, bool, Vec<LuaAstStmt>), JitMutatorError> {
        let fn_line = self.cur_line();
        self.expect(&LuaTok::LParen)?;
        let mut params = Vec::new();
        let mut is_vararg = false;
        if *self.peek() != LuaTok::RParen {
            loop {
                if self.eat(&LuaTok::Ellipsis) {
                    is_vararg = true;
                    break;
                }
                params.push(self.expect_ident()?);
                if !self.eat(&LuaTok::Comma) {
                    break;
                }
            }
        }
        self.expect_closing(&LuaTok::RParen, &LuaTok::LParen, fn_line)?;
        self.fn_locals.push((fn_line, 0));
        let body_res = self
            .add_active_locals(params.len())
            .and_then(|()| self.parse_block_until(&[LuaTok::KwEnd]));
        self.fn_locals.pop();
        let mut body = body_res?;
        let end_line = self.cur_line();
        self.expect_closing(&LuaTok::KwEnd, &LuaTok::KwFunction, fn_line)?;
        if self.emit_lines {
            if fn_line != 0 {
                body.insert(0, LuaAstStmt::Line(fn_line));
            }
            if end_line != 0 {
                body.push(LuaAstStmt::Line(end_line));
            }
        }
        Ok((params, is_vararg, body))
    }

    pub(super) fn parse_block_until(
        &mut self,
        terminators: &[LuaTok],
    ) -> Result<Vec<LuaAstStmt>, JitMutatorError> {
        let saved_locals = self.fn_locals.last().map(|&(_, n)| n);
        let mut stmts = Vec::new();
        let mut last_line = 0u32;
        while *self.peek() != LuaTok::Eof && !terminators.contains(self.peek()) {
            while self.eat(&LuaTok::Semi) {}
            if *self.peek() == LuaTok::Eof || terminators.contains(self.peek()) {
                break;
            }
            let is_local_fn = *self.peek() == LuaTok::KwLocal
                && self.tokens.get(self.pos + 1) == Some(&LuaTok::KwFunction);
            let skip_lead_line =
                matches!(self.peek(), LuaTok::KwRepeat | LuaTok::KwDo) || is_local_fn;
            let mut pushed_lead_line = false;
            let lead_ln = if *self.peek() == LuaTok::KwIf {
                self.tok_lines.get(self.pos + 1).copied().unwrap_or_else(|| self.cur_line())
            } else {
                self.cur_line()
            };
            if self.emit_lines {
                self.stmt_start_line = lead_ln;
                if !skip_lead_line && lead_ln != 0 && lead_ln != last_line {
                    stmts.push(LuaAstStmt::Line(lead_ln));
                    last_line = lead_ln;
                    pushed_lead_line = true;
                }
            }
            let mut stmt = self.parse_stmt()?;
            if self.emit_lines {
                self.adjust_stmt_line_annotations(
                    &mut stmt,
                    &mut stmts,
                    lead_ln,
                    pushed_lead_line,
                    &mut last_line,
                );
            }
            let is_return = matches!(&stmt, LuaAstStmt::Return(_) | LuaAstStmt::ReturnMulti(_));
            stmts.push(stmt);
            if is_return {
                let _ = self.eat(&LuaTok::Semi);
                if *self.peek() != LuaTok::Eof && !terminators.contains(self.peek()) {
                    return Err(self.syntax_err_cur("expected end of block after 'return'"));
                }
                break;
            }
        }
        if self.emit_lines
            && terminators == [LuaTok::Eof]
            && !matches!(stmts.last(), Some(LuaAstStmt::Return(_) | LuaAstStmt::ReturnMulti(_)))
        {
            let prev_end_ln =
                self.pos.checked_sub(1).and_then(|p| self.tok_lines.get(p).copied()).unwrap_or(0);
            if prev_end_ln > last_line
                && matches!(
                    self.pos.checked_sub(1).and_then(|p| self.tokens.get(p)),
                    Some(LuaTok::KwEnd)
                )
            {
                stmts.push(LuaAstStmt::Line(prev_end_ln));
            }
        }
        if let (Some(prev), Some((_, cur))) = (saved_locals, self.fn_locals.last_mut()) {
            *cur = prev;
        }
        Ok(stmts)
    }

    fn parse_stmt(&mut self) -> Result<LuaAstStmt, JitMutatorError> {
        if self.depth >= MAX_PARSE_DEPTH {
            return Err(self.syntax_err_line(super::lua_parser_diag::ERR_TOO_MANY_C_LEVELS));
        }
        self.depth += 1;
        let res = self.parse_stmt_inner();
        self.depth -= 1;
        res
    }

    fn parse_stmt_inner(&mut self) -> Result<LuaAstStmt, JitMutatorError> {
        match self.peek().clone() {
            LuaTok::KwLocal => {
                self.next();
                self.parse_local_stmt()
            }
            LuaTok::KwFunction => {
                self.next();
                self.parse_function_stmt()
            }
            LuaTok::KwGoto => {
                self.next();
                Ok(LuaAstStmt::Goto(self.expect_ident()?))
            }
            LuaTok::DoubleColon => {
                self.next();
                let label = self.expect_ident()?;
                self.expect(&LuaTok::DoubleColon)?;
                Ok(LuaAstStmt::Label(label))
            }
            LuaTok::KwIf => {
                self.next();
                self.parse_if_chain()
            }
            LuaTok::KwWhile => {
                self.next();
                let cond = self.parse_expr()?;
                self.expect(&LuaTok::KwDo)?;
                let body = self.parse_block_until(&[LuaTok::KwEnd])?;
                self.expect(&LuaTok::KwEnd)?;
                Ok(LuaAstStmt::While { cond, body })
            }
            LuaTok::KwRepeat => {
                self.next();
                let mut body = self.parse_block_until(&[LuaTok::KwUntil])?;
                let until_line = self.cur_line();
                self.expect(&LuaTok::KwUntil)?;
                if self.emit_lines && until_line != 0 {
                    body.push(LuaAstStmt::Line(until_line));
                }
                let cond = self.parse_expr()?;
                Ok(LuaAstStmt::RepeatUntil { body, cond })
            }
            LuaTok::KwFor => {
                self.next();
                self.parse_for_stmt()
            }
            LuaTok::KwDo => {
                self.next();
                let body = self.parse_block_until(&[LuaTok::KwEnd])?;
                self.expect(&LuaTok::KwEnd)?;
                Ok(LuaAstStmt::DoBlock(body))
            }
            LuaTok::KwBreak => {
                self.next();
                Ok(LuaAstStmt::Break)
            }
            LuaTok::KwReturn => {
                self.next();
                if matches!(
                    self.peek(),
                    LuaTok::KwEnd
                        | LuaTok::KwElse
                        | LuaTok::KwElseif
                        | LuaTok::KwUntil
                        | LuaTok::Semi
                        | LuaTok::Eof
                ) {
                    return Ok(LuaAstStmt::Return(None));
                }
                let expr = self.parse_expr()?;
                if self.eat(&LuaTok::Comma) {
                    let mut exprs = vec![expr];
                    loop {
                        exprs.push(self.parse_expr()?);
                        if !self.eat(&LuaTok::Comma) {
                            break;
                        }
                    }
                    return Ok(LuaAstStmt::ReturnMulti(exprs));
                }
                Ok(LuaAstStmt::Return(Some(expr)))
            }
            _ => self.parse_assign_or_call_stmt(),
        }
    }

    fn parse_assign_or_call_stmt(&mut self) -> Result<LuaAstStmt, JitMutatorError> {
        let start_pos = self.pos;
        let first = self.parse_suffixed_expr()?;
        if *self.peek() == LuaTok::Assign || *self.peek() == LuaTok::Comma {
            let mut targets = vec![first];
            while self.eat(&LuaTok::Comma) {
                if self.depth + targets.len() >= MAX_PARSE_DEPTH {
                    return Err(self.syntax_err_line(super::lua_parser_diag::ERR_TOO_MANY_C_LEVELS));
                }
                targets.push(self.parse_suffixed_expr()?);
            }
            self.expect(&LuaTok::Assign)?;
            let mut values = vec![self.parse_expr()?];
            while self.eat(&LuaTok::Comma) {
                values.push(self.parse_expr()?);
            }
            Ok(LuaAstStmt::Assign { targets, values })
        } else if matches!(
            super::lua_parser_diag::strip_lined_expr(&first),
            LuaAstExpr::Call { .. }
        ) {
            Ok(LuaAstStmt::CallStmt(first))
        } else if matches!(
            super::lua_parser_diag::strip_lined_expr(&first),
            LuaAstExpr::Ident(_) | LuaAstExpr::Field(..) | LuaAstExpr::Index(..)
        ) {
            Err(self.syntax_err_cur("syntax error"))
        } else {
            Err(self.syntax_err_at(start_pos, "unexpected symbol"))
        }
    }

    fn parse_local_name_with_attr(&mut self) -> Result<String, JitMutatorError> {
        let mut name = self.expect_ident()?;
        if self.eat(&LuaTok::Lt) {
            let attr = self.expect_ident()?;
            self.expect(&LuaTok::Gt)?;
            if attr != "const" && attr != "close" {
                return Err(self.syntax_err_line(format!("unknown attribute '{attr}'")));
            }
            name.push('\0');
            name.push_str(&attr);
        }
        Ok(name)
    }

    fn parse_local_stmt(&mut self) -> Result<LuaAstStmt, JitMutatorError> {
        if self.eat(&LuaTok::KwFunction) {
            let name = self.expect_ident()?;
            self.add_active_locals(1)?;
            let (params, body) = self.parse_func_params_and_body()?;
            return Ok(LuaAstStmt::FuncDecl { name, params, body });
        }
        let mut names = vec![self.parse_local_name_with_attr()?];
        self.add_active_locals(1)?;
        while self.eat(&LuaTok::Comma) {
            names.push(self.parse_local_name_with_attr()?);
            self.add_active_locals(1)?;
        }
        let mut inits = Vec::new();
        if self.eat(&LuaTok::Assign) {
            inits.push(self.parse_expr()?);
            while self.eat(&LuaTok::Comma) {
                inits.push(self.parse_expr()?);
            }
        }
        Ok(LuaAstStmt::Local { names, inits })
    }

    fn parse_function_stmt(&mut self) -> Result<LuaAstStmt, JitMutatorError> {
        let name = self.expect_ident()?;
        if self.eat(&LuaTok::Dot) {
            let mut target =
                LuaAstExpr::Field(Box::new(LuaAstExpr::Ident(name)), self.expect_ident()?);
            while self.eat(&LuaTok::Dot) {
                target = LuaAstExpr::Field(Box::new(target), self.expect_ident()?);
            }
            let mut has_self = false;
            if self.eat(&LuaTok::Colon) {
                target = LuaAstExpr::Field(Box::new(target), self.expect_ident()?);
                has_self = true;
            }
            let (mut params, is_vararg, body) = self.parse_func_params_vararg_and_body()?;
            if has_self {
                params.insert(0, String::from("self"));
            }
            return Ok(LuaAstStmt::Assign {
                targets: vec![target],
                values: vec![LuaAstExpr::FuncLit { params, is_vararg, body }],
            });
        }
        if self.eat(&LuaTok::Colon) {
            let target = LuaAstExpr::Field(Box::new(LuaAstExpr::Ident(name)), self.expect_ident()?);
            let (mut params, is_vararg, body) = self.parse_func_params_vararg_and_body()?;
            params.insert(0, String::from("self"));
            return Ok(LuaAstStmt::Assign {
                targets: vec![target],
                values: vec![LuaAstExpr::FuncLit { params, is_vararg, body }],
            });
        }
        let (params, is_vararg, body) = self.parse_func_params_vararg_and_body()?;
        Ok(LuaAstStmt::Assign {
            targets: vec![LuaAstExpr::Ident(name)],
            values: vec![LuaAstExpr::FuncLit { params, is_vararg, body }],
        })
    }
}
