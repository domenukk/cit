//! Pure-Rust, locale-independent (always ASCII `'.'`), untruncated Lua 5.4 `string.format`
//! formatter supporting `%d/%i/%u/%o/%x/%X`, `%f/%F/%e/%E/%g/%G/%a/%A`, `%s`, `%q`, `%c`, `%p`.

use std::io::Write;

use super::super::runtime::{
    coerce_to_int, dyn_val_type_name, format_dyn_val_bytes, format_i64_into,
};
use super::super::{
    decode_tag, GeneralHostArena, DYN_FALSE, DYN_NIL, DYN_TRUE, ERR_RESULTING_STRING_TOO_LARGE,
    KIND_CLOSURE, KIND_STR, KIND_TABLE, KIND_THREAD, KIND_USERDATA,
};
use crate::jit::mutator_jit::lua_pattern::lua_quote_bytes_checked;

const MAX_FORMAT_WIDTH: usize = 8_192;
const MAX_FLOAT_PREC: usize = 1_024;
const MAX_INT_PREC: usize = 1_024;

#[derive(Clone, Copy)]
struct FmtFlags {
    left: bool,
    plus: bool,
    space: bool,
    alt: bool,
    zero: bool,
}

impl FmtFlags {
    fn from_bytes(bytes: &[u8]) -> Self {
        Self {
            left: bytes.contains(&b'-'),
            plus: bytes.contains(&b'+'),
            space: bytes.contains(&b' '),
            alt: bytes.contains(&b'#'),
            zero: bytes.contains(&b'0'),
        }
    }

    fn has_any(self) -> bool {
        self.left || self.plus || self.space || self.alt || self.zero
    }

    fn sign_byte(self, neg: bool) -> Option<u8> {
        if neg {
            Some(b'-')
        } else if self.plus {
            Some(b'+')
        } else if self.space {
            Some(b' ')
        } else {
            None
        }
    }
}

fn parse_format_spec(fmt: &[u8], i: &mut usize, max_bytes: usize) -> Result<FmtSpec, String> {
    let flags_start = *i;
    while *i < fmt.len() && matches!(fmt[*i], b'-' | b'+' | b' ' | b'#' | b'0') {
        *i += 1;
    }
    if *i - flags_start > 32 {
        return Err(String::from("invalid format (too long)"));
    }
    let flags = FmtFlags::from_bytes(&fmt[flags_start..*i]);
    let w_start = *i;
    let mut width = 0usize;
    while *i < fmt.len() && fmt[*i].is_ascii_digit() {
        width = width
            .saturating_mul(10)
            .saturating_add(usize::from(fmt[*i] - b'0'))
            .min(MAX_FORMAT_WIDTH);
        *i += 1;
    }
    let w_digits = *i - w_start;
    if *i - flags_start > 32 {
        return Err(String::from("invalid format (too long)"));
    }
    let mut prec: Option<usize> = None;
    let mut p_digits = 0usize;
    if *i < fmt.len() && fmt[*i] == b'.' {
        *i += 1;
        let p_start = *i;
        let mut p = 0usize;
        while *i < fmt.len() && fmt[*i].is_ascii_digit() {
            p = p.saturating_mul(10).saturating_add(usize::from(fmt[*i] - b'0')).min(max_bytes);
            *i += 1;
        }
        p_digits = *i - p_start;
        prec = Some(p);
    }
    if *i - flags_start > 32 {
        return Err(String::from("invalid format (too long)"));
    }
    let Some(&spec) = fmt.get(*i) else {
        return Err(String::from("invalid conversion '%' to 'format'"));
    };
    let raw_spec = String::from_utf8_lossy(&fmt[flags_start - 1..=*i]);
    validate_format_spec(&raw_spec, spec, flags, w_digits, p_digits, prec.is_some())?;
    *i += 1;
    Ok(FmtSpec { spec, flags, width, prec })
}

fn validate_format_spec(
    raw_spec: &str,
    spec: u8,
    flags: FmtFlags,
    w_digits: usize,
    p_digits: usize,
    has_prec: bool,
) -> Result<(), String> {
    if w_digits > 2 || p_digits > 2 {
        return Err(format!("invalid conversion '{raw_spec}' to 'format'"));
    }
    let has_any_mod = flags.left
        || flags.plus
        || flags.space
        || flags.alt
        || flags.zero
        || w_digits > 0
        || has_prec;
    let has_non_left_flag = flags.plus || flags.space || flags.alt || flags.zero;
    match spec {
        b'q' if has_any_mod => Err(String::from("specifier '%q' cannot have modifiers")),
        b'c' | b'p' if has_non_left_flag || has_prec => {
            Err(format!("invalid conversion '{raw_spec}' to 'format'"))
        }
        b's' if has_non_left_flag => Err(format!("invalid conversion '{raw_spec}' to 'format'")),
        b'd' | b'i' if flags.alt => Err(format!("invalid conversion '{raw_spec}' to 'format'")),
        b'u' if flags.alt || flags.plus || flags.space => {
            Err(format!("invalid conversion '{raw_spec}' to 'format'"))
        }
        b'x' | b'X' | b'o' if flags.plus || flags.space => {
            Err(format!("invalid conversion '{raw_spec}' to 'format'"))
        }
        b'F' => Err(format!("invalid conversion '{raw_spec}' to 'format'")),
        _ => Ok(()),
    }
}

pub(super) fn eval_lua_string_format_into(
    arena: &GeneralHostArena,
    fmt: &[u8],
    args: &[u64],
    out: &mut Vec<u8>,
) -> Result<(), String> {
    let max_bytes = arena.max_str_bytes().min(arena.remaining_total_bytes());
    let mut i = 0usize;
    let mut arg_idx = 0usize;
    while i < fmt.len() {
        if fmt[i] != b'%' {
            if out.len() >= max_bytes {
                return Err(String::from(ERR_RESULTING_STRING_TOO_LARGE));
            }
            out.push(fmt[i]);
            i += 1;
            continue;
        }
        if i + 1 < fmt.len() && fmt[i + 1] == b'%' {
            if out.len() >= max_bytes {
                return Err(String::from(ERR_RESULTING_STRING_TOO_LARGE));
            }
            out.push(b'%');
            i += 2;
            continue;
        }
        i += 1;
        let fs = parse_format_spec(fmt, &mut i, max_bytes)?;
        let arg_no = arg_idx + 2;
        let arg_opt = args.get(arg_idx).copied();
        arg_idx += 1;
        format_specifier_into(arena, fs, arg_opt, arg_no, out)?;
        if out.len() > max_bytes {
            return Err(String::from(ERR_RESULTING_STRING_TOO_LARGE));
        }
    }
    Ok(())
}

/// Single-pass `string.format` honoring lazy left-to-right `%s` `__tostring` / `__name`
/// metamethods, stopping immediately on earlier specifier/argument errors or metamethod errors.
pub(super) fn eval_lua_string_format_with_meta(
    ctx_ptr: *mut crate::jit::mutator_jit::JitMutatorContext,
    fmt: &[u8],
    args: &[u64],
    out: &mut Vec<u8>,
) -> Result<(), Option<String>> {
    let max_bytes = {
        // SAFETY: `ctx_ptr` points to the live stack `JitMutatorContext` for this call.
        let Some((_, _, arena)) = (unsafe { super::super::runtime::ctx_and_arena(ctx_ptr) }) else {
            return Err(None);
        };
        arena.max_str_bytes()
    };
    let mut i = 0usize;
    let mut arg_idx = 0usize;
    while i < fmt.len() {
        if fmt[i] != b'%' {
            if out.len() >= max_bytes {
                return Err(Some(String::from(ERR_RESULTING_STRING_TOO_LARGE)));
            }
            out.push(fmt[i]);
            i += 1;
            continue;
        }
        if i + 1 < fmt.len() && fmt[i + 1] == b'%' {
            if out.len() >= max_bytes {
                return Err(Some(String::from(ERR_RESULTING_STRING_TOO_LARGE)));
            }
            out.push(b'%');
            i += 2;
            continue;
        }
        i += 1;
        let fs = parse_format_spec(fmt, &mut i, max_bytes).map_err(Some)?;
        let arg_no = arg_idx + 2;
        let mut arg_opt = args.get(arg_idx).copied();
        arg_idx += 1;
        if fs.spec == b's' {
            if let Some(arg) = arg_opt {
                // SAFETY: `ctx_ptr` points to the live stack `JitMutatorContext`.
                let has_ts = unsafe { super::super::runtime::ctx_and_arena(ctx_ptr) }.is_some_and(
                    |(_, _, a)| {
                        super::super::metatables::get_metamethod(a, arg, b"__tostring").is_some()
                            || super::super::metatables::get_metamethod(a, arg, b"__name").is_some()
                    },
                );
                if has_ts {
                    let coerced = super::super::metatables::eval_tostring_with_meta(ctx_ptr, arg);
                    // SAFETY: `ctx_ptr` remains valid after `eval_tostring_with_meta`.
                    if unsafe { super::super::runtime::ctx_and_arena(ctx_ptr) }
                        .is_none_or(|(ctx, _, _)| ctx.status != 0)
                    {
                        return Err(None);
                    }
                    arg_opt = Some(coerced);
                }
            }
        }
        // SAFETY: `ctx_ptr` points to the live stack `JitMutatorContext`.
        let Some((_, _, arena)) = (unsafe { super::super::runtime::ctx_and_arena(ctx_ptr) }) else {
            return Err(None);
        };
        format_specifier_into(arena, fs, arg_opt, arg_no, out).map_err(Some)?;
        if out.len() > max_bytes {
            return Err(Some(String::from(ERR_RESULTING_STRING_TOO_LARGE)));
        }
    }
    Ok(())
}

fn append_padded_bytes(bytes: &[u8], width: usize, left_align: bool, out: &mut Vec<u8>) {
    let target_w = width.min(MAX_FORMAT_WIDTH);
    if target_w <= bytes.len() {
        out.extend_from_slice(bytes);
        return;
    }
    let pad = target_w - bytes.len();
    if left_align {
        out.extend_from_slice(bytes);
        out.resize(out.len() + pad, b' ');
    } else {
        out.resize(out.len() + pad, b' ');
        out.extend_from_slice(bytes);
    }
}

fn emit_signed_prefixed(
    prefix: &[u8],
    body: &[u8],
    width: usize,
    left: bool,
    zero_pad: bool,
    out: &mut Vec<u8>,
) {
    let total = prefix.len() + body.len();
    let target_w = width.min(MAX_FORMAT_WIDTH);
    if target_w <= total {
        out.extend_from_slice(prefix);
        out.extend_from_slice(body);
        return;
    }
    let pad = target_w - total;
    if left {
        out.extend_from_slice(prefix);
        out.extend_from_slice(body);
        out.resize(out.len() + pad, b' ');
    } else if zero_pad {
        out.extend_from_slice(prefix);
        out.resize(out.len() + pad, b'0');
        out.extend_from_slice(body);
    } else {
        out.resize(out.len() + pad, b' ');
        out.extend_from_slice(prefix);
        out.extend_from_slice(body);
    }
}

fn check_fmt_int(
    arena: &GeneralHostArena,
    arg_opt: Option<u64>,
    arg_no: usize,
) -> Result<i64, String> {
    let Some(arg) = arg_opt else {
        return Err(format!("bad argument #{arg_no} to 'format' (number expected, got no value)"));
    };
    if let Some(i) = coerce_to_int(arena, arg) {
        return Ok(i);
    }
    if arena.get_number_as_f64(arg).is_some() {
        return Err(format!(
            "bad argument #{arg_no} to 'format' (number has no integer representation)"
        ));
    }
    let got = dyn_val_type_name(arena, arg);
    Err(format!("bad argument #{arg_no} to 'format' (number expected, got {got})"))
}

fn check_fmt_float(
    arena: &GeneralHostArena,
    arg_opt: Option<u64>,
    arg_no: usize,
) -> Result<f64, String> {
    let Some(arg) = arg_opt else {
        return Err(format!("bad argument #{arg_no} to 'format' (number expected, got no value)"));
    };
    if let Some(f) = arena.get_number_as_f64(arg) {
        return Ok(f);
    }
    let got = dyn_val_type_name(arena, arg);
    Err(format!("bad argument #{arg_no} to 'format' (number expected, got {got})"))
}

fn format_q_into(
    arena: &GeneralHostArena,
    flags: FmtFlags,
    width: usize,
    prec: Option<usize>,
    arg_opt: Option<u64>,
    arg_no: usize,
    out: &mut Vec<u8>,
) -> Result<(), String> {
    let Some(arg) = arg_opt else {
        return Err(format!("bad argument #{arg_no} to 'format' (no value)"));
    };
    if flags.has_any() || width > 0 || prec.is_some() {
        return Err(String::from("specifier '%q' cannot have modifiers"));
    }
    if arg == DYN_NIL {
        out.extend_from_slice(b"nil");
    } else if arg == DYN_TRUE {
        out.extend_from_slice(b"true");
    } else if arg == DYN_FALSE {
        out.extend_from_slice(b"false");
    } else if let Some(i) = arena.get_int(arg) {
        if i == i64::MIN {
            out.extend_from_slice(b"0x8000000000000000");
        } else {
            format_i64_into(i, out);
        }
    } else if let Some(f) = arena.get_float(arg) {
        if f.is_nan() {
            out.extend_from_slice(b"(0/0)");
        } else if f.is_infinite() {
            out.extend_from_slice(if f.is_sign_negative() { b"-1e9999" } else { b"1e9999" });
        } else {
            format_lua_float_into(b'a', FmtFlags::from_bytes(b""), 0, None, f, out);
        }
    } else if let Some(s) = arena.get_bytes(arg) {
        lua_quote_bytes_checked(s, out, arena.max_str_bytes()).map_err(String::from)?;
    } else {
        return Err(format!("bad argument #{arg_no} to 'format' (value has no literal form)"));
    }
    Ok(())
}

#[derive(Clone, Copy)]
struct FmtSpec {
    spec: u8,
    flags: FmtFlags,
    width: usize,
    prec: Option<usize>,
}

fn format_specifier_into(
    arena: &GeneralHostArena,
    fs: FmtSpec,
    arg_opt: Option<u64>,
    arg_no: usize,
    out: &mut Vec<u8>,
) -> Result<(), String> {
    let FmtSpec { spec, flags, width, prec } = fs;
    match spec {
        b's' => {
            let Some(arg) = arg_opt else {
                return Err(format!("bad argument #{arg_no} to 'format' (no value)"));
            };
            let has_mods = width > 0
                || prec.is_some()
                || flags.left
                || flags.plus
                || flags.space
                || flags.alt
                || flags.zero;
            if let (false, Some(s)) = (has_mods, arena.get_bytes(arg)) {
                out.extend_from_slice(s);
            } else {
                let s = format_dyn_val_bytes(arena, arg);
                if has_mods && memchr::memchr(0, &s).is_some() {
                    return Err(format!(
                        "bad argument #{arg_no} to 'format' (string contains zeros)"
                    ));
                }
                let slice = match prec {
                    Some(p) if p < s.len() => &s[..p],
                    _ => s.as_slice(),
                };
                append_padded_bytes(slice, width, flags.left, out);
            }
        }
        b'q' => format_q_into(arena, flags, width, prec, arg_opt, arg_no, out)?,
        b'c' => {
            let c = (check_fmt_int(arena, arg_opt, arg_no)? & 0xFF) as u8;
            append_padded_bytes(&[c], width, flags.left, out);
        }
        b'p' => {
            let Some(arg) = arg_opt else {
                return Err(format!("bad argument #{arg_no} to 'format' (no value)"));
            };
            if let Some((
                kind @ (KIND_STR | KIND_TABLE | KIND_CLOSURE | KIND_THREAD | KIND_USERDATA),
                id,
            )) = decode_tag(arg)
            {
                let mut ptr_buf = [0u8; 24];
                let mut cursor = std::io::Cursor::new(&mut ptr_buf[..]);
                let tag_addr = (u64::from(kind) << 36) | (u64::from(id) + 0x1000);
                let _ = write!(cursor, "0x{tag_addr:x}");
                let written = cursor.position() as usize;
                append_padded_bytes(&ptr_buf[..written], width, flags.left, out);
            } else {
                append_padded_bytes(b"(null)", width, flags.left, out);
            }
        }
        b'd' | b'i' | b'u' | b'x' | b'X' | b'o' => {
            let v = check_fmt_int(arena, arg_opt, arg_no)?;
            if (spec == b'd' || spec == b'i')
                && !flags.plus
                && !flags.space
                && width == 0
                && prec.is_none()
            {
                format_i64_into(v, out);
            } else {
                format_lua_int_into(spec, flags, width, prec, v, out);
            }
        }
        b'f' | b'F' | b'e' | b'E' | b'g' | b'G' | b'a' | b'A' => {
            let f = check_fmt_float(arena, arg_opt, arg_no)?;
            format_lua_float_into(spec, flags, width, prec, f, out);
        }
        other => {
            return Err(format!("invalid conversion '%{}' to 'format'", char::from(other)));
        }
    }
    Ok(())
}

fn format_lua_int_into(
    spec: u8,
    flags: FmtFlags,
    width: usize,
    prec: Option<usize>,
    v: i64,
    out: &mut Vec<u8>,
) {
    let is_signed = spec == b'd' || spec == b'i';
    let neg = is_signed && v < 0;
    let mag: u64 = if is_signed { v.unsigned_abs() } else { v as u64 };
    let mut prefix_buf = [0u8; 3];
    let mut prefix_len = 0usize;
    if is_signed {
        if let Some(sb) = flags.sign_byte(neg) {
            prefix_buf[0] = sb;
            prefix_len = 1;
        }
    } else if flags.alt && mag != 0 && (spec == b'x' || spec == b'X') {
        prefix_buf[0] = b'0';
        prefix_buf[1] = spec;
        prefix_len = 2;
    }

    let mut digits = [0u8; 32];
    let mut dpos = digits.len();
    if !(mag == 0 && prec == Some(0)) {
        let mut cur = mag;
        let radix: u64 = match spec {
            b'o' => 8,
            b'x' | b'X' => 16,
            _ => 10,
        };
        let hex_base = if spec == b'X' { b'A' } else { b'a' };
        loop {
            dpos -= 1;
            let d = (cur % radix) as u8;
            digits[dpos] = if d < 10 { b'0' + d } else { hex_base + (d - 10) };
            cur /= radix;
            if cur == 0 {
                break;
            }
        }
    }
    let raw_digits = &digits[dpos..];
    let min_digits = prec.map_or(0, |p| p.min(MAX_INT_PREC));
    let mut zero_lead = min_digits.saturating_sub(raw_digits.len());
    if spec == b'o' && flags.alt && zero_lead == 0 && raw_digits.first() != Some(&b'0') {
        zero_lead = 1;
    }
    let zero_pad = flags.zero && !flags.left && prec.is_none();
    if zero_lead == 0 {
        emit_signed_prefixed(
            &prefix_buf[..prefix_len],
            raw_digits,
            width,
            flags.left,
            zero_pad,
            out,
        );
        return;
    }
    let mut body = Vec::with_capacity(zero_lead + raw_digits.len());
    body.resize(zero_lead, b'0');
    body.extend_from_slice(raw_digits);
    emit_signed_prefixed(&prefix_buf[..prefix_len], &body, width, flags.left, false, out);
}

fn format_lua_float_into(
    spec: u8,
    flags: FmtFlags,
    width: usize,
    prec: Option<usize>,
    f: f64,
    out: &mut Vec<u8>,
) {
    let upper = spec.is_ascii_uppercase();
    let neg = f.is_sign_negative();
    let mut sign_buf = [0u8; 3];
    let mut sign_len = 0usize;
    if let Some(sb) = flags.sign_byte(neg) {
        sign_buf[0] = sb;
        sign_len = 1;
    }
    if f.is_nan() {
        let s: &[u8] = if upper { b"NAN" } else { b"nan" };
        emit_signed_prefixed(&sign_buf[..sign_len], s, width, flags.left, false, out);
        return;
    }
    if f.is_infinite() {
        let s: &[u8] = if upper { b"INF" } else { b"inf" };
        emit_signed_prefixed(&sign_buf[..sign_len], s, width, flags.left, false, out);
        return;
    }
    let abs_f = f.abs();
    if spec == b'a' || spec == b'A' {
        sign_buf[sign_len] = b'0';
        sign_buf[sign_len + 1] = if upper { b'X' } else { b'x' };
        sign_len += 2;
        let mut body = Vec::with_capacity(32);
        format_hex_float_body(abs_f, prec, flags.alt, upper, &mut body);
        let zpad = flags.zero && !flags.left;
        emit_signed_prefixed(&sign_buf[..sign_len], &body, width, flags.left, zpad, out);
        return;
    }

    let mut body = Vec::with_capacity(64);
    match spec {
        b'f' | b'F' => {
            let p = prec.unwrap_or(6).min(MAX_FLOAT_PREC);
            let _ = write!(body, "{abs_f:.p$}");
            if p == 0 && flags.alt {
                body.push(b'.');
            }
        }
        b'e' | b'E' => {
            let p = prec.unwrap_or(6).min(MAX_FLOAT_PREC);
            format_sci_c99(abs_f, p, flags.alt, upper, &mut body);
        }
        _ => {
            let p = prec.unwrap_or(6).clamp(1, MAX_FLOAT_PREC);
            format_general_c99(abs_f, p, flags.alt, upper, &mut body);
        }
    }
    let zpad = flags.zero && !flags.left;
    emit_signed_prefixed(&sign_buf[..sign_len], &body, width, flags.left, zpad, out);
}

fn format_sci_c99(abs_f: f64, prec: usize, alt: bool, upper: bool, out: &mut Vec<u8>) {
    let mut raw = Vec::with_capacity(prec + 16);
    let _ = write!(raw, "{abs_f:.prec$e}");
    let Some(e_pos) = raw.iter().position(|&b| b == b'e') else {
        out.extend_from_slice(&raw);
        return;
    };
    out.extend_from_slice(&raw[..e_pos]);
    if prec == 0 && alt && !raw[..e_pos].contains(&b'.') {
        out.push(b'.');
    }
    out.push(if upper { b'E' } else { b'e' });
    let exp_slice = &raw[e_pos + 1..];
    let (exp_sign, exp_digits) = if let Some(rest) = exp_slice.strip_prefix(b"-") {
        (b'-', rest)
    } else if let Some(rest) = exp_slice.strip_prefix(b"+") {
        (b'+', rest)
    } else {
        (b'+', exp_slice)
    };
    out.push(exp_sign);
    if exp_digits.len() < 2 {
        out.push(b'0');
    }
    out.extend_from_slice(exp_digits);
}

fn strip_trailing_frac_zeros(buf: &mut Vec<u8>) {
    if !buf.contains(&b'.') {
        return;
    }
    let exp_tail = buf.iter().position(|&b| b == b'e' || b == b'E').map(|idx| buf.split_off(idx));
    while buf.last() == Some(&b'0') {
        buf.pop();
    }
    if buf.last() == Some(&b'.') {
        buf.pop();
    }
    if let Some(tail) = exp_tail {
        buf.extend_from_slice(&tail);
    }
}

fn format_general_c99(abs_f: f64, sig_prec: usize, alt: bool, upper: bool, out: &mut Vec<u8>) {
    let sci_p = sig_prec - 1;
    let mut probe = Vec::with_capacity(sci_p + 16);
    let _ = write!(probe, "{abs_f:.sci_p$e}");
    let exp10: i32 = probe
        .iter()
        .position(|&b| b == b'e')
        .and_then(|idx| core::str::from_utf8(&probe[idx + 1..]).ok())
        .and_then(|s| s.parse::<i32>().ok())
        .unwrap_or(0);
    if exp10 >= -4 && exp10 < (sig_prec as i32) {
        let fix_p = ((sig_prec as i32) - 1 - exp10).max(0) as usize;
        let _ = write!(out, "{abs_f:.fix_p$}");
        if fix_p == 0 && alt {
            out.push(b'.');
        } else if !alt {
            strip_trailing_frac_zeros(out);
        }
    } else {
        format_sci_c99(abs_f, sci_p, alt, upper, out);
        if !alt {
            strip_trailing_frac_zeros(out);
        }
    }
}

fn format_hex_float_body(
    abs_f: f64,
    prec: Option<usize>,
    alt: bool,
    upper: bool,
    out: &mut Vec<u8>,
) {
    let bits = abs_f.to_bits();
    let biased_exp = ((bits >> 52) & 0x7FF) as i32;
    let mant52 = bits & ((1u64 << 52) - 1);
    let (mut lead, mut frac52, exp2): (u8, u64, i32) = if biased_exp == 0 && mant52 == 0 {
        (0, 0, 0)
    } else if biased_exp == 0 {
        (0, mant52, -1022)
    } else {
        (1, mant52, biased_exp - 1023)
    };
    let hex_base = if upper { b'A' } else { b'a' };
    let nib_char = |n: u8| if n < 10 { b'0' + n } else { hex_base + (n - 10) };

    if let Some(p) = prec {
        let p_clamp = p.min(MAX_FLOAT_PREC);
        if p_clamp < 13 {
            let shift = (13 - p_clamp) * 4;
            let half = 1u64 << (shift - 1);
            let rem = frac52 & ((1u64 << shift) - 1);
            let mut top = frac52 >> shift;
            if rem > half || (rem == half && ((top & 1) != 0 || (p_clamp == 0 && (lead & 1) != 0)))
            {
                top += 1;
                let carry_bit = if p_clamp == 0 { 1u64 } else { 1u64 << (p_clamp * 4) };
                if top >= carry_bit {
                    top = 0;
                    lead += 1;
                }
            }
            frac52 = if p_clamp == 0 { 0 } else { top << shift };
        }
        out.push(nib_char(lead));
        if p_clamp > 0 || alt {
            out.push(b'.');
        }
        for idx in 0..p_clamp.min(13) {
            let nib = ((frac52 >> (48 - idx * 4)) & 0xF) as u8;
            out.push(nib_char(nib));
        }
        if p_clamp > 13 {
            out.resize(out.len() + (p_clamp - 13), b'0');
        }
    } else {
        out.push(nib_char(lead));
        let mut nib_len = 13usize;
        while nib_len > 0 && ((frac52 >> (48 - (nib_len - 1) * 4)) & 0xF) == 0 {
            nib_len -= 1;
        }
        if nib_len > 0 || alt {
            out.push(b'.');
            for idx in 0..nib_len {
                let nib = ((frac52 >> (48 - idx * 4)) & 0xF) as u8;
                out.push(nib_char(nib));
            }
        }
    }
    out.push(if upper { b'P' } else { b'p' });
    out.push(if exp2 < 0 { b'-' } else { b'+' });
    format_i64_into(i64::from(exp2.abs()), out);
}
