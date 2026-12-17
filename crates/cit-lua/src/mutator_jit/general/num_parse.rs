//! ISO Lua 5.4 integer, decimal float, and C99 hexadecimal float string parsers.

#[inline]
fn trim_lua_ascii_ws(s: &str) -> &str {
    s.trim_matches(|c: char| matches!(c, ' ' | '\t' | '\n' | '\r' | '\x0b' | '\x0c'))
}

/// Single-rounded IEEE-754 binary64 construction for `mant * 2^exp2` (including subnormals).
#[inline]
fn ldexp_f64_exact(mant: u64, exp2: i32) -> f64 {
    if mant == 0 {
        return 0.0;
    }
    let bits = 64 - mant.leading_zeros() as i32;
    let mut e = i64::from(exp2) + i64::from(bits - 1);
    if e > 1023 {
        return f64::INFINITY;
    }
    if e < -1075 {
        return 0.0;
    }
    let is_subnormal = e < -1022;
    let target_prec: i32 = if is_subnormal { (e + 1075) as i32 } else { 53 };
    let shift = bits - target_prec;
    let mut sig = if shift <= 0 {
        mant << (-shift)
    } else if shift >= 64 {
        let half = 1u64 << 63;
        u64::from(mant > half)
    } else {
        let q = mant >> shift;
        let rem = mant & ((1u64 << shift) - 1);
        let half = 1u64 << (shift - 1);
        if rem > half || (rem == half && (q & 1) != 0) {
            q + 1
        } else {
            q
        }
    };
    if is_subnormal {
        return f64::from_bits(sig);
    }
    if sig == (1u64 << 53) {
        sig >>= 1;
        e += 1;
        if e > 1023 {
            return f64::INFINITY;
        }
    }
    let exp_bits = ((e + 1023) as u64) << 52;
    f64::from_bits(exp_bits | (sig & ((1u64 << 52) - 1)))
}

/// Parse a decimal or hexadecimal integer string into `i64` according to Lua 5.4 rules.
#[must_use]
pub fn parse_lua_int_str(s: &str) -> Option<i64> {
    let t = trim_lua_ascii_ws(s);
    if t.is_empty() {
        return None;
    }
    if let Ok(i) = t.parse::<i64>() {
        return Some(i);
    }
    let (neg, rest) = if let Some(r) = t.strip_prefix('-') {
        (true, r)
    } else if let Some(r) = t.strip_prefix('+') {
        (false, r)
    } else {
        (false, t)
    };
    let hex = rest.strip_prefix("0x").or_else(|| rest.strip_prefix("0X"))?;
    if hex.is_empty() || !hex.bytes().all(|b| b.is_ascii_hexdigit()) {
        return None;
    }
    let mut u = 0u64;
    for b in hex.bytes() {
        let d = match b {
            b'0'..=b'9' => u64::from(b - b'0'),
            b'a'..=b'f' => u64::from(b - b'a' + 10),
            b'A'..=b'F' => u64::from(b - b'A' + 10),
            _ => return None,
        };
        u = u.wrapping_shl(4) | d;
    }
    Some(if neg { (u as i64).wrapping_neg() } else { u as i64 })
}

/// Parse a decimal or C99/Lua 5.4 hexadecimal floating-point string into `f64`.
#[must_use]
pub fn parse_lua_float_str(s: &str) -> Option<f64> {
    let t = trim_lua_ascii_ws(s);
    if t.is_empty() {
        return None;
    }
    let body = t.strip_prefix(['+', '-']).unwrap_or(t);
    if body.starts_with("0x") || body.starts_with("0X") {
        return parse_c99_hex_float(t);
    }
    if body.bytes().any(|b| matches!(b, b'i' | b'I' | b'n' | b'N')) {
        return None;
    }
    t.parse::<f64>().ok()
}

/// Parse a C99/Lua 5.4 hexadecimal number string (`[+-]?0[xX][0-9a-fA-F]*(\.[0-9a-fA-F]*)?([pP][+-]?[0-9]+)?`).
#[must_use]
pub fn parse_c99_hex_float(s: &str) -> Option<f64> {
    let t = trim_lua_ascii_ws(s);
    let (neg, rest) = if let Some(r) = t.strip_prefix('-') {
        (true, r)
    } else if let Some(r) = t.strip_prefix('+') {
        (false, r)
    } else {
        (false, t)
    };
    let hex_body = rest.strip_prefix("0x").or_else(|| rest.strip_prefix("0X"))?;
    let (mant_part, exp_part) = match hex_body.find(['p', 'P']) {
        Some(idx) => (&hex_body[..idx], Some(&hex_body[idx + 1..])),
        None => (hex_body, None),
    };
    let (int_hex, frac_hex) = match mant_part.find('.') {
        Some(idx) => (&mant_part[..idx], &mant_part[idx + 1..]),
        None => (mant_part, ""),
    };
    if int_hex.is_empty() && frac_hex.is_empty() {
        return None;
    }
    let mut mant: u64 = 0;
    let mut sig_digits = 0usize;
    let mut exp2_adj: i32 = 0;
    let mut sticky = false;
    for b in int_hex.bytes() {
        let d = char::from(b).to_digit(16)?;
        if mant != 0 || d != 0 {
            if sig_digits < 15 {
                mant = (mant << 4) | u64::from(d);
                sig_digits += 1;
            } else {
                if d != 0 {
                    sticky = true;
                }
                exp2_adj = exp2_adj.saturating_add(4);
            }
        }
    }
    for b in frac_hex.bytes() {
        let d = char::from(b).to_digit(16)?;
        if mant != 0 || d != 0 {
            if sig_digits < 15 {
                mant = (mant << 4) | u64::from(d);
                sig_digits += 1;
                exp2_adj = exp2_adj.saturating_sub(4);
            } else if d != 0 {
                sticky = true;
            }
        } else {
            exp2_adj = exp2_adj.saturating_sub(4);
        }
    }
    let exp_val: i32 = match exp_part {
        Some(ep) => {
            let digits = ep.strip_prefix(['+', '-']).unwrap_or(ep);
            if digits.is_empty() || !digits.bytes().all(|b| b.is_ascii_digit()) {
                return None;
            }
            let ep_digits = ep.strip_prefix('+').unwrap_or(ep);
            ep_digits.parse::<i32>().unwrap_or(if ep_digits.starts_with('-') {
                -1_000_000
            } else {
                1_000_000
            })
        }
        None => 0,
    };
    if sticky {
        // Shift left by 1 bit and set bit 0 as IEEE-754 sticky bit (`15 * 4 + 1 = 61 <= 64` bits)
        // so `mant as f64` performs exact round-to-nearest-even without midpoint tie errors.
        mant = (mant << 1) | 1;
        exp2_adj = exp2_adj.saturating_sub(1);
    }
    let total_exp2 = exp_val.saturating_add(exp2_adj);
    let mag = ldexp_f64_exact(mant, total_exp2);
    Some(if neg { -mag } else { mag })
}
