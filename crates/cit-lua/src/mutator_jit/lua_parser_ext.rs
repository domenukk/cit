//! Table-constructor and expression-extension parsing for [`super::lua_parser::LuaParser`].

use super::lua_parser::{LuaAstExpr, LuaAstStmt, LuaParser, LuaTok, MAX_PARSE_DEPTH};
use super::lua_parser_diag::{strip_lined_expr, ERR_TOO_MANY_C_LEVELS, MAX_CALL_REGS};
use super::JitMutatorError;

pub(super) fn extract_trailing_named_func(
    pre_stmts: &mut Vec<LuaAstStmt>,
    fn_name: &str,
) -> Option<(Vec<String>, Vec<LuaAstStmt>)> {
    let mut matched_idx = None;
    for (idx, s) in pre_stmts.iter().enumerate().rev() {
        match s {
            LuaAstStmt::FuncDecl { name, .. } if name == fn_name => {
                matched_idx = Some(idx);
                break;
            }
            LuaAstStmt::Assign { targets, values }
                if targets.len() == 1
                    && values.len() == 1
                    && matches!(&targets[0], LuaAstExpr::Ident(n) if n == fn_name)
                    && matches!(values[0], LuaAstExpr::FuncLit { .. }) =>
            {
                matched_idx = Some(idx);
                break;
            }
            LuaAstStmt::Local { names, .. }
                if names
                    .iter()
                    .any(|raw| raw.split('\0').next().unwrap_or(raw.as_str()) == fn_name) =>
            {
                break;
            }
            LuaAstStmt::Assign { targets, .. }
                if targets.iter().any(|t| matches!(t, LuaAstExpr::Ident(n) if n == fn_name)) =>
            {
                break;
            }
            _ => {}
        }
    }
    let last_idx = matched_idx?;
    match pre_stmts.remove(last_idx) {
        LuaAstStmt::FuncDecl { params, body, .. } => Some((params, body)),
        LuaAstStmt::Assign { mut values, .. } => {
            if let Some(LuaAstExpr::FuncLit { mut params, is_vararg, body }) = values.pop() {
                if is_vararg {
                    params.push(String::from("..."));
                }
                return Some((params, body));
            }
            None
        }
        _ => None,
    }
}

enum RawTableField {
    Positional(i64, LuaAstExpr),
    Keyed(LuaAstExpr, LuaAstExpr),
}

impl LuaParser<'_> {
    pub(super) fn parse_table_constructor(
        &mut self,
        open_line: u32,
    ) -> Result<LuaAstExpr, JitMutatorError> {
        let mut fields = Vec::new();
        let mut seq_idx = 1i64;
        let mut has_keyed = false;
        let mut only_str_keys = true;
        while *self.peek() != LuaTok::RBrace && *self.peek() != LuaTok::Eof {
            if self.eat(&LuaTok::LBracket) {
                let k = self.parse_expr()?;
                self.expect(&LuaTok::RBracket)?;
                self.expect(&LuaTok::Assign)?;
                if !matches!(k, LuaAstExpr::Str(_)) {
                    only_str_keys = false;
                }
                has_keyed = true;
                fields.push(RawTableField::Keyed(k, self.parse_expr()?));
            } else if matches!(self.peek(), LuaTok::Ident(_))
                && self.tokens.get(self.pos + 1) == Some(&LuaTok::Assign)
            {
                let field_name = self.expect_ident()?;
                self.expect(&LuaTok::Assign)?;
                has_keyed = true;
                fields.push(RawTableField::Keyed(
                    LuaAstExpr::Str(field_name.into_bytes()),
                    self.parse_expr()?,
                ));
            } else {
                fields.push(RawTableField::Positional(seq_idx, self.parse_expr()?));
                seq_idx = seq_idx.saturating_add(1);
            }
            if !self.eat(&LuaTok::Comma) && !self.eat(&LuaTok::Semi) {
                break;
            }
        }
        self.expect_closing(&LuaTok::RBrace, &LuaTok::LBrace, open_line)?;
        if !has_keyed {
            let items = fields
                .into_iter()
                .filter_map(|f| match f {
                    RawTableField::Positional(_, v) => Some(v),
                    RawTableField::Keyed(..) => None,
                })
                .collect();
            return Ok(LuaAstExpr::TableLit(items));
        }
        let total = fields.len();
        let mut all_pairs = Vec::with_capacity(total);
        let mut saw_non_str_key = false;
        for (idx, field) in fields.into_iter().enumerate() {
            let is_last = idx + 1 == total;
            match field {
                RawTableField::Keyed(k, v) => {
                    if !matches!(k, LuaAstExpr::Str(_)) {
                        saw_non_str_key = true;
                    }
                    all_pairs.push((Some(k), v));
                }
                RawTableField::Positional(pos_idx, mut v) => {
                    let is_multiret = matches!(
                        strip_lined_expr(&v),
                        LuaAstExpr::Call { .. } | LuaAstExpr::Vararg
                    );
                    if !is_last && is_multiret {
                        v = LuaAstExpr::Unary { op: LuaTok::LParen, expr: Box::new(v) };
                    }
                    if !saw_non_str_key
                        || (is_last && is_multiret && (only_str_keys || pos_idx == 1))
                    {
                        all_pairs.push((None, v));
                    } else {
                        all_pairs.push((Some(LuaAstExpr::Int(pos_idx)), v));
                    }
                }
            }
        }
        Ok(LuaAstExpr::TableMap(all_pairs))
    }

    pub(super) fn parse_expr(&mut self) -> Result<LuaAstExpr, JitMutatorError> {
        self.parse_binop(1)
    }

    fn parse_binop(&mut self, min_prec: u8) -> Result<LuaAstExpr, JitMutatorError> {
        if self.depth >= MAX_PARSE_DEPTH {
            return Err(self.syntax_err_line(ERR_TOO_MANY_C_LEVELS));
        }
        self.depth += 1;
        let res = self.parse_binop_inner(min_prec);
        self.depth -= 1;
        res
    }

    fn parse_binop_inner(&mut self, min_prec: u8) -> Result<LuaAstExpr, JitMutatorError> {
        let mut lhs = self.parse_unary()?;
        let mut chain_len = 0usize;
        while let Some((prec, right_assoc)) = binop_precedence(self.peek()) {
            if prec < min_prec {
                break;
            }
            chain_len += 1;
            if self.depth + chain_len > MAX_PARSE_DEPTH * 2 {
                return Err(self.syntax_err_line(ERR_TOO_MANY_C_LEVELS));
            }
            let op_line = self.cur_line();
            let op = self.next();
            let next_min = if right_assoc { prec } else { prec + 1 };
            let rhs = self.parse_binop(next_min)?;
            lhs = self.wrap_lined(
                op_line,
                LuaAstExpr::Binary { op, lhs: Box::new(lhs), rhs: Box::new(rhs) },
            );
        }
        Ok(lhs)
    }

    fn parse_unary(&mut self) -> Result<LuaAstExpr, JitMutatorError> {
        if matches!(self.peek(), LuaTok::Minus | LuaTok::KwNot | LuaTok::Hash | LuaTok::Tilde) {
            let op_line = self.cur_line();
            let op = self.next();
            let expr = self.parse_binop(11)?;
            return Ok(self.wrap_lined(op_line, LuaAstExpr::Unary { op, expr: Box::new(expr) }));
        }
        self.parse_suffixed_expr()
    }

    pub(super) fn parse_suffixed_expr(&mut self) -> Result<LuaAstExpr, JitMutatorError> {
        let is_prefix = matches!(self.peek(), LuaTok::Ident(_) | LuaTok::LParen);
        let mut base = self.parse_primary()?;
        if !is_prefix {
            return Ok(base);
        }
        let mut chain_len = 0usize;
        loop {
            if self.depth + chain_len > MAX_PARSE_DEPTH * 2 {
                return Err(self.syntax_err_line(ERR_TOO_MANY_C_LEVELS));
            }
            match self.peek() {
                LuaTok::Dot => {
                    chain_len += 1;
                    let op_line = self.cur_line();
                    self.next();
                    let field = self.expect_ident()?;
                    base = self.wrap_lined(op_line, LuaAstExpr::Field(Box::new(base), field));
                }
                LuaTok::LBracket => {
                    chain_len += 1;
                    let open_line = self.cur_line();
                    self.next();
                    let idx = self.parse_expr()?;
                    self.expect_closing(&LuaTok::RBracket, &LuaTok::LBracket, open_line)?;
                    base = self
                        .wrap_lined(open_line, LuaAstExpr::Index(Box::new(base), Box::new(idx)));
                }
                LuaTok::Colon => {
                    chain_len += 1;
                    self.next();
                    let method = self.expect_ident()?;
                    let call_line = self.cur_line();
                    let args = self.parse_call_args()?;
                    base = self.wrap_lined(
                        call_line,
                        LuaAstExpr::Call { callee: Box::new(base), method: Some(method), args },
                    );
                }
                LuaTok::LParen | LuaTok::Str(_) | LuaTok::LBrace => {
                    chain_len += 1;
                    let call_line = self.cur_line();
                    let args = self.parse_call_args()?;
                    base = self.wrap_lined(
                        call_line,
                        LuaAstExpr::Call { callee: Box::new(base), method: None, args },
                    );
                }
                _ => break,
            }
        }
        Ok(base)
    }

    fn parse_call_args(&mut self) -> Result<Vec<LuaAstExpr>, JitMutatorError> {
        if let LuaTok::Str(s) = self.peek().clone() {
            self.next();
            return Ok(vec![LuaAstExpr::Str(s)]);
        }
        if *self.peek() == LuaTok::LBrace {
            return Ok(vec![self.parse_primary()?]);
        }
        let open_line = self.cur_line();
        self.expect(&LuaTok::LParen)?;
        let mut args = Vec::new();
        if *self.peek() != LuaTok::RParen {
            loop {
                args.push(self.parse_expr()?);
                if self.emit_lines && args.len() > MAX_CALL_REGS {
                    return Err(
                        self.syntax_err_line("function or expression needs too many registers")
                    );
                }
                if !self.eat(&LuaTok::Comma) {
                    break;
                }
            }
        }
        self.expect_closing(&LuaTok::RParen, &LuaTok::LParen, open_line)?;
        Ok(args)
    }

    fn parse_primary(&mut self) -> Result<LuaAstExpr, JitMutatorError> {
        if self.depth >= MAX_PARSE_DEPTH {
            return Err(self.syntax_err_line(ERR_TOO_MANY_C_LEVELS));
        }
        self.depth += 1;
        let res = self.parse_primary_inner();
        self.depth -= 1;
        res
    }

    fn parse_primary_inner(&mut self) -> Result<LuaAstExpr, JitMutatorError> {
        let tok_idx = self.pos;
        let open_line = self.cur_line();
        match self.next() {
            LuaTok::KwNil => Ok(LuaAstExpr::Nil),
            LuaTok::KwTrue => Ok(LuaAstExpr::Bool(true)),
            LuaTok::KwFalse => Ok(LuaAstExpr::Bool(false)),
            LuaTok::Int(v) => Ok(LuaAstExpr::Int(v)),
            LuaTok::Float(bits) => Ok(LuaAstExpr::Float(bits)),
            LuaTok::Str(s) => Ok(LuaAstExpr::Str(s)),
            LuaTok::Ident(id) => Ok(LuaAstExpr::Ident(id)),
            LuaTok::Ellipsis => Ok(LuaAstExpr::Vararg),
            LuaTok::KwFunction => {
                let (params, is_vararg, body) = self.parse_func_params_vararg_and_body()?;
                Ok(LuaAstExpr::FuncLit { params, is_vararg, body })
            }
            LuaTok::LParen => {
                let e = self.parse_expr()?;
                self.expect_closing(&LuaTok::RParen, &LuaTok::LParen, open_line)?;
                if matches!(strip_lined_expr(&e), LuaAstExpr::Call { .. } | LuaAstExpr::Vararg) {
                    Ok(LuaAstExpr::Unary { op: LuaTok::LParen, expr: Box::new(e) })
                } else {
                    Ok(e)
                }
            }
            LuaTok::LBrace => self.parse_table_constructor(open_line),
            _ => Err(self.syntax_err_at(tok_idx, "unexpected symbol")),
        }
    }

    pub(super) fn parse_for_stmt(&mut self) -> Result<LuaAstStmt, JitMutatorError> {
        let var = self.expect_ident()?;
        if self.eat(&LuaTok::Comma) || *self.peek() == LuaTok::KwIn {
            let mut vars = vec![var];
            if *self.peek() != LuaTok::KwIn {
                loop {
                    vars.push(self.expect_ident()?);
                    if !self.eat(&LuaTok::Comma) {
                        break;
                    }
                }
            }
            self.expect(&LuaTok::KwIn)?;
            let iter_line = self.cur_line();
            let first_iter = self.parse_expr()?;
            let raw_iter = if self.eat(&LuaTok::Comma) {
                let mut iters = vec![LuaAstExpr::Int(1), first_iter];
                loop {
                    iters.push(self.parse_expr()?);
                    if !self.eat(&LuaTok::Comma) {
                        break;
                    }
                }
                LuaAstExpr::Call {
                    callee: Box::new(LuaAstExpr::Ident(String::from("select"))),
                    method: None,
                    args: iters,
                }
            } else {
                first_iter
            };
            let iter = self.wrap_lined(iter_line, raw_iter);
            self.expect(&LuaTok::KwDo)?;
            let body = self.parse_block_until(&[LuaTok::KwEnd])?;
            self.expect(&LuaTok::KwEnd)?;
            return Ok(LuaAstStmt::ForIn { vars, iter, body });
        }
        self.expect(&LuaTok::Assign)?;
        let start = self.parse_expr()?;
        self.expect(&LuaTok::Comma)?;
        let end = self.parse_expr()?;
        let step = if self.eat(&LuaTok::Comma) { Some(self.parse_expr()?) } else { None };
        self.expect(&LuaTok::KwDo)?;
        let body = self.parse_block_until(&[LuaTok::KwEnd])?;
        self.expect(&LuaTok::KwEnd)?;
        Ok(LuaAstStmt::ForRange { var, start, end, step, body })
    }

    pub(super) fn parse_if_chain(&mut self) -> Result<LuaAstStmt, JitMutatorError> {
        let mut branches: Vec<(u32, LuaAstExpr, Vec<LuaAstStmt>)> = Vec::new();
        let else_body = loop {
            if self.depth + branches.len() >= MAX_PARSE_DEPTH {
                return Err(self.syntax_err_line(ERR_TOO_MANY_C_LEVELS));
            }
            let cond_start_ln = self.cur_line();
            let cond = self.parse_expr()?;
            let then_ln = self.cur_line();
            let cond = if self.emit_lines && then_ln > cond_start_ln {
                LuaAstExpr::Lined(then_ln, Box::new(cond))
            } else {
                cond
            };
            self.expect(&LuaTok::KwThen)?;
            let then_body =
                self.parse_block_until(&[LuaTok::KwElseif, LuaTok::KwElse, LuaTok::KwEnd])?;
            branches.push((cond_start_ln, cond, then_body));
            if self.eat(&LuaTok::KwElseif) {
                continue;
            }
            if self.eat(&LuaTok::KwElse) {
                let b = self.parse_block_until(&[LuaTok::KwEnd])?;
                self.expect(&LuaTok::KwEnd)?;
                break b;
            }
            self.expect(&LuaTok::KwEnd)?;
            break Vec::new();
        };
        let mut acc = else_body;
        while let Some((cond_ln, cond, then_body)) = branches.pop() {
            let stmt = LuaAstStmt::If { cond, then_body, else_body: acc };
            if branches.is_empty() {
                return Ok(stmt);
            }
            if self.emit_lines && cond_ln != 0 {
                acc = vec![LuaAstStmt::Line(cond_ln), stmt];
            } else {
                acc = vec![stmt];
            }
        }
        Err(JitMutatorError::SyntaxError(String::from("empty if statement")))
    }
}

/// Map an identifier lexeme to its Lua 5.4 keyword or `LuaTok::Ident`.
#[inline]
pub(super) fn lex_keyword_or_ident(word: &str) -> LuaTok {
    match word {
        "and" => LuaTok::KwAnd,
        "break" => LuaTok::KwBreak,
        "do" => LuaTok::KwDo,
        "else" => LuaTok::KwElse,
        "elseif" => LuaTok::KwElseif,
        "end" => LuaTok::KwEnd,
        "false" => LuaTok::KwFalse,
        "for" => LuaTok::KwFor,
        "function" => LuaTok::KwFunction,
        "goto" => LuaTok::KwGoto,
        "if" => LuaTok::KwIf,
        "in" => LuaTok::KwIn,
        "local" => LuaTok::KwLocal,
        "nil" => LuaTok::KwNil,
        "not" => LuaTok::KwNot,
        "or" => LuaTok::KwOr,
        "repeat" => LuaTok::KwRepeat,
        "return" => LuaTok::KwReturn,
        "then" => LuaTok::KwThen,
        "true" => LuaTok::KwTrue,
        "until" => LuaTok::KwUntil,
        "while" => LuaTok::KwWhile,
        _ => LuaTok::Ident(word.to_string()),
    }
}

/// Parse `\u{...}` inside a Lua 5.4 string literal with Lua 5.4 `near '<prefix>'` diagnostics.
pub(super) fn lex_utf8_brace_escape_ext(
    bytes: &[u8],
    i_esc: usize,
    buf: &mut Vec<u8>,
) -> Result<usize, JitMutatorError> {
    let mut tok_start = i_esc.saturating_sub(1);
    while tok_start > 0 && !matches!(bytes[tok_start - 1], b'"' | b'\'' | b'\n' | b'\r') {
        tok_start -= 1;
    }
    if bytes.get(i_esc + 1) != Some(&b'{') {
        let end = (i_esc + 2).min(bytes.len());
        let near = format_escape_near(bytes, tok_start, end);
        return Err(JitMutatorError::SyntaxError(format!("missing '{{' near '{near}'")));
    }
    let hex_start = i_esc + 2;
    let mut hex_end = hex_start;
    let mut cp = 0u32;
    let mut overflow = false;
    while hex_end < bytes.len() && bytes[hex_end].is_ascii_hexdigit() {
        let d = parse_wrapping_hex_u64(&[bytes[hex_end]])? as u32;
        match cp.checked_mul(16).and_then(|v| v.checked_add(d)).filter(|&v| v <= 0x7FFF_FFFF) {
            Some(next) => cp = next,
            None => {
                overflow = true;
                hex_end += 1;
                break;
            }
        }
        hex_end += 1;
    }
    if overflow {
        let near = format_escape_near(bytes, tok_start, hex_end);
        return Err(JitMutatorError::SyntaxError(format!("UTF-8 value too large near '{near}'")));
    }
    if hex_end == hex_start {
        let end = (hex_start + 1).min(bytes.len());
        let near = format_escape_near(bytes, tok_start, end);
        return Err(JitMutatorError::SyntaxError(format!(
            "hexadecimal digit expected near '{near}'"
        )));
    }
    if bytes.get(hex_end) != Some(&b'}') {
        let end = (hex_end + 1).min(bytes.len());
        let near = format_escape_near(bytes, tok_start, end);
        return Err(JitMutatorError::SyntaxError(format!("missing '}}' near '{near}'")));
    }
    encode_lua_utf8_escape(cp, buf);
    Ok(hex_end + 1)
}

/// Format an offending Lua escape sequence near `bytes[i_esc - 1 .. end]` for Lua 5.4 diagnostics.
pub(super) fn format_escape_near(bytes: &[u8], start_backslash: usize, end: usize) -> String {
    let slice = &bytes[start_backslash..end.min(bytes.len())];
    String::from_utf8_lossy(slice).into_owned()
}

/// Parse `\xHH` inside a Lua 5.4 string literal with Lua 5.4 `near '\x...'` error diagnostics.
pub(super) fn lex_hex_byte_escape(
    bytes: &[u8],
    i_esc: usize,
    buf: &mut Vec<u8>,
) -> Result<usize, JitMutatorError> {
    let b0 = bytes.get(i_esc + 1).copied();
    let Some(h0) = b0.filter(u8::is_ascii_hexdigit) else {
        let end = if b0.is_some() { i_esc + 2 } else { i_esc + 1 };
        let near = format_escape_near(bytes, i_esc.saturating_sub(1), end);
        return Err(JitMutatorError::SyntaxError(format!(
            "hexadecimal digit expected near '{near}'"
        )));
    };
    let b1 = bytes.get(i_esc + 2).copied();
    let Some(h1) = b1.filter(u8::is_ascii_hexdigit) else {
        let end = if b1.is_some() { i_esc + 3 } else { i_esc + 2 };
        let near = format_escape_near(bytes, i_esc.saturating_sub(1), end);
        return Err(JitMutatorError::SyntaxError(format!(
            "hexadecimal digit expected near '{near}'"
        )));
    };
    let d0 = parse_wrapping_hex_u64(&[h0])? as u8;
    let d1 = parse_wrapping_hex_u64(&[h1])? as u8;
    buf.push((d0 << 4) | d1);
    Ok(i_esc + 3)
}

/// Parse an unsigned hexadecimal integer literal wrapping modulo `2^64` per ISO Lua 5.4 §3.1.
pub(super) fn parse_wrapping_hex_u64(digits: &[u8]) -> Result<u64, JitMutatorError> {
    if digits.is_empty() {
        return Err(JitMutatorError::SyntaxError(String::from("malformed number")));
    }
    let mut acc = 0u64;
    for &b in digits {
        let nibble = match b {
            b'0'..=b'9' => u64::from(b - b'0'),
            b'a'..=b'f' => u64::from(b - b'a' + 10),
            b'A'..=b'F' => u64::from(b - b'A' + 10),
            _ => {
                return Err(JitMutatorError::SyntaxError(String::from("malformed number")));
            }
        };
        acc = acc.wrapping_shl(4) | nibble;
    }
    Ok(acc)
}

/// Return `true` when `expr` is a side-effect-free literal whose line position cannot affect calls.
pub(super) fn is_pure_literal_expr(expr: &LuaAstExpr) -> bool {
    matches!(
        strip_lined_expr(expr),
        LuaAstExpr::Nil
            | LuaAstExpr::Bool(_)
            | LuaAstExpr::Int(_)
            | LuaAstExpr::Float(_)
            | LuaAstExpr::Str(_)
    )
}

/// Advance past a single Lua 5.4 line break (`\r\n`, `\n\r`, `\r`, or `\n`) at `pos`.
#[inline]
pub(super) fn skip_one_lua_newline(bytes: &[u8], pos: usize) -> usize {
    match (bytes.get(pos), bytes.get(pos + 1)) {
        (Some(&b'\r'), Some(&b'\n')) | (Some(&b'\n'), Some(&b'\r')) => pos + 2,
        (Some(&b'\r' | &b'\n'), _) => pos + 1,
        _ => pos,
    }
}

/// Normalize all Lua 5.4 end-of-line sequences (`\r\n`, `\n\r`, `\r`) to `\n`.
pub(super) fn normalize_long_string_newlines(raw: &[u8]) -> Vec<u8> {
    if !raw.contains(&b'\r') {
        return raw.to_vec();
    }
    let mut out = Vec::with_capacity(raw.len());
    let mut j = 0usize;
    while j < raw.len() {
        let b = raw[j];
        if b == b'\r' || b == b'\n' {
            out.push(b'\n');
            let next = j + 1;
            if next < raw.len()
                && ((b == b'\r' && raw[next] == b'\n') || (b == b'\n' && raw[next] == b'\r'))
            {
                j += 2;
            } else {
                j += 1;
            }
        } else {
            out.push(b);
            j += 1;
        }
    }
    out
}

/// Count Lua 5.4 line breaks (`\r\n`, `\n\r`, `\n`, `\r`) inside `bytes`.
#[inline]
pub(super) fn count_lua_newlines(bytes: &[u8]) -> u32 {
    let mut count = 0u32;
    let mut i = 0usize;
    while i < bytes.len() {
        let b = bytes[i];
        if b == b'\n' || b == b'\r' {
            count = count.saturating_add(1);
            if i + 1 < bytes.len()
                && ((b == b'\r' && bytes[i + 1] == b'\n') || (b == b'\n' && bytes[i + 1] == b'\r'))
            {
                i += 2;
            } else {
                i += 1;
            }
        } else {
            i += 1;
        }
    }
    count
}

pub(super) fn binop_precedence(tok: &LuaTok) -> Option<(u8, bool)> {
    match tok {
        LuaTok::KwOr => Some((1, false)),
        LuaTok::KwAnd => Some((2, false)),
        LuaTok::Lt | LuaTok::Gt | LuaTok::LtEq | LuaTok::GtEq | LuaTok::TildeEq | LuaTok::EqEq => {
            Some((3, false))
        }
        LuaTok::Pipe => Some((4, false)),
        LuaTok::Tilde => Some((5, false)),
        LuaTok::Amp => Some((6, false)),
        LuaTok::Shl | LuaTok::Shr => Some((7, false)),
        LuaTok::Concat => Some((8, true)),
        LuaTok::Plus | LuaTok::Minus => Some((9, false)),
        LuaTok::Star | LuaTok::Slash | LuaTok::FloorDiv | LuaTok::Percent => Some((10, false)),
        LuaTok::Caret => Some((12, true)),
        _ => None,
    }
}

pub(super) fn encode_lua_utf8_escape(cp: u32, out: &mut Vec<u8>) {
    if cp < 0x80 {
        out.push(cp as u8);
    } else if cp < 0x800 {
        out.extend_from_slice(&[0xC0 | ((cp >> 6) as u8), 0x80 | ((cp & 0x3F) as u8)]);
    } else if cp < 0x1_0000 {
        out.extend_from_slice(&[
            0xE0 | ((cp >> 12) as u8),
            0x80 | (((cp >> 6) & 0x3F) as u8),
            0x80 | ((cp & 0x3F) as u8),
        ]);
    } else if cp < 0x20_0000 {
        out.extend_from_slice(&[
            0xF0 | ((cp >> 18) as u8),
            0x80 | (((cp >> 12) & 0x3F) as u8),
            0x80 | (((cp >> 6) & 0x3F) as u8),
            0x80 | ((cp & 0x3F) as u8),
        ]);
    } else if cp < 0x400_0000 {
        out.extend_from_slice(&[
            0xF8 | ((cp >> 24) as u8),
            0x80 | (((cp >> 18) & 0x3F) as u8),
            0x80 | (((cp >> 12) & 0x3F) as u8),
            0x80 | (((cp >> 6) & 0x3F) as u8),
            0x80 | ((cp & 0x3F) as u8),
        ]);
    } else {
        out.extend_from_slice(&[
            0xFC | ((cp >> 30) as u8),
            0x80 | (((cp >> 24) & 0x3F) as u8),
            0x80 | (((cp >> 18) & 0x3F) as u8),
            0x80 | (((cp >> 12) & 0x3F) as u8),
            0x80 | (((cp >> 6) & 0x3F) as u8),
            0x80 | ((cp & 0x3F) as u8),
        ]);
    }
}

pub(super) fn lex_punct(bytes: &[u8], i: usize) -> Result<(LuaTok, usize), JitMutatorError> {
    let b0 = bytes[i];
    let b1 = bytes.get(i + 1).copied().unwrap_or(0);
    let b2 = bytes.get(i + 2).copied().unwrap_or(0);
    match (b0, b1) {
        (b'/', b'/') => Ok((LuaTok::FloorDiv, 2)),
        (b'<', b'<') => Ok((LuaTok::Shl, 2)),
        (b'>', b'>') => Ok((LuaTok::Shr, 2)),
        (b'=', b'=') => Ok((LuaTok::EqEq, 2)),
        (b'~', b'=') => Ok((LuaTok::TildeEq, 2)),
        (b'<', b'=') => Ok((LuaTok::LtEq, 2)),
        (b'>', b'=') => Ok((LuaTok::GtEq, 2)),
        (b'.', b'.') if b2 == b'.' => Ok((LuaTok::Ellipsis, 3)),
        (b'.', b'.') => Ok((LuaTok::Concat, 2)),
        (b':', b':') => Ok((LuaTok::DoubleColon, 2)),
        (b'+', _) => Ok((LuaTok::Plus, 1)),
        (b'-', _) => Ok((LuaTok::Minus, 1)),
        (b'*', _) => Ok((LuaTok::Star, 1)),
        (b'/', _) => Ok((LuaTok::Slash, 1)),
        (b'%', _) => Ok((LuaTok::Percent, 1)),
        (b'^', _) => Ok((LuaTok::Caret, 1)),
        (b'#', _) => Ok((LuaTok::Hash, 1)),
        (b'&', _) => Ok((LuaTok::Amp, 1)),
        (b'~', _) => Ok((LuaTok::Tilde, 1)),
        (b'|', _) => Ok((LuaTok::Pipe, 1)),
        (b'<', _) => Ok((LuaTok::Lt, 1)),
        (b'>', _) => Ok((LuaTok::Gt, 1)),
        (b'=', _) => Ok((LuaTok::Assign, 1)),
        (b'(', _) => Ok((LuaTok::LParen, 1)),
        (b')', _) => Ok((LuaTok::RParen, 1)),
        (b'{', _) => Ok((LuaTok::LBrace, 1)),
        (b'}', _) => Ok((LuaTok::RBrace, 1)),
        (b'[', _) => Ok((LuaTok::LBracket, 1)),
        (b']', _) => Ok((LuaTok::RBracket, 1)),
        (b';', _) => Ok((LuaTok::Semi, 1)),
        (b':', _) => Ok((LuaTok::Colon, 1)),
        (b',', _) => Ok((LuaTok::Comma, 1)),
        (b'.', _) => Ok((LuaTok::Dot, 1)),
        _ => Err(JitMutatorError::UnsupportedConstruct(format!(
            "unexpected byte 0x{b0:02x} in Lua script"
        ))),
    }
}

/// Return type for `lex_backslash_continuation_or_escaped_quote`.
pub(super) type BackslashLexResult = Result<(Option<Vec<u8>>, usize), JitMutatorError>;

/// Handle `0x5c` (`\`) outside quoted strings:
/// 1. Backslash-newline line continuation (`\` + horizontal whitespace + `\r?\n`) -> `Some(Ok((None, next_i)))`.
/// 2. LLM JSON-escaped string literal (`\"...\"` or `\'...\'`) -> `Some(Ok((Some(str_bytes), next_i)))`.
pub(super) fn lex_backslash_continuation_or_escaped_quote(
    bytes: &[u8],
    i: usize,
) -> Option<BackslashLexResult> {
    if bytes.get(i).copied() != Some(b'\\') {
        return None;
    }
    let mut j = i + 1;
    while j < bytes.len() && (bytes[j] == b' ' || bytes[j] == b'\t') {
        j += 1;
    }
    if bytes.get(j) == Some(&b'\r') && bytes.get(j + 1) == Some(&b'\n') {
        return Some(Ok((None, j + 2)));
    }
    if matches!(bytes.get(j), Some(b'\n' | b'\r')) {
        return Some(Ok((None, j + 1)));
    }
    if bytes.get(i + 1) == Some(&b'r')
        && bytes.get(i + 2) == Some(&b'\\')
        && bytes.get(i + 3) == Some(&b'n')
    {
        return Some(Ok((None, i + 4)));
    }
    if matches!(bytes.get(i + 1), Some(b'n' | b'r' | b't')) {
        return Some(Ok((None, i + 2)));
    }
    let quote = bytes.get(i + 1).copied()?;
    if quote != b'"' && quote != b'\'' {
        return None;
    }
    let mut k = i + 2;
    let mut buf = Vec::new();
    while k < bytes.len() {
        let c = bytes[k];
        if c == b'\\' && bytes.get(k + 1) == Some(&quote) {
            return Some(Ok((Some(buf), k + 2)));
        }
        if c == b'\\' && bytes.get(k + 1) == Some(&b'\\') && bytes.get(k + 2) == Some(&quote) {
            buf.push(quote);
            k += 3;
            continue;
        }
        if c == quote {
            return Some(Ok((Some(buf), k + 1)));
        }
        if c == b'\\' {
            match super::lua_parser::lex_string_escape(bytes, k + 1, &mut buf) {
                Ok(next_k) => k = next_k,
                Err(err) => return Some(Err(err)),
            }
        } else {
            buf.push(c);
            k += 1;
        }
    }
    Some(Err(JitMutatorError::UnsupportedConstruct(String::from(
        "unterminated escaped Lua string literal",
    ))))
}

#[cfg(test)]
mod tests {
    use crate::mutator_jit::{compile_lua_mutator, JitMutationOutcome};

    #[test]
    fn test_backslash_line_continuation_and_escaped_quotes_compile_and_run() {
        let src = "local prefix = \\\"SELECT \\\" .. \\\n    '1;'\\nreturn function(buf, max_size)\\r\\n    return prefix .. buf\nend\n";
        let compiled = compile_lua_mutator(src)
            .expect("should compile backslash line continuation and escaped quote");
        let mut buf = b"FROM t;".to_vec();
        let mut seed = 0x1234_u64;
        let outcome = compiled
            .mutate_vec_in_place(&mut buf, 4096, &mut seed, 50_000, &[])
            .expect("should execute cleanly");
        assert_eq!(outcome, JitMutationOutcome::Mutated);
        assert_eq!(buf, b"SELECT 1;FROM t;");
    }
}
