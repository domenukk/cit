//! Lua 5.4 integer floor division (`//`) and floor modulo (`%`) lowering
//! (`boajit::jit::mutator_jit::codegen_divmod`).
//!
//! Constant positive divisors use signed multiply-high magic numbers (Hacker's Delight 10-1)
//! instead of `idiv`, which costs 25-40 cycles per operation on x86-64. All paths keep exact
//! Lua 5.4 semantics: the quotient rounds toward negative infinity and the remainder takes the
//! sign of the divisor. Division by zero is trapped by the lowering layer before reaching here.

use cranelift_codegen::ir::condcodes::IntCC;
use cranelift_codegen::ir::{types, Block, BlockArg, InstBuilder, Value};
use cranelift_frontend::FunctionBuilder;

use super::range_analysis::IntInterval;

/// Bit width of the Lua integer type lowered by the mutator JIT.
const LUA_INT_BITS: u32 = 64;
/// Mask keeping magic-number search intermediates inside 64 bits (mirrors unsigned wraparound).
const U64_MASK: u128 = u64::MAX as u128;

/// Signed division magic numbers `(multiplier, post_shift)` for a constant divisor `d >= 2`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct SignedMagic {
    /// Multiplier fed to `smulhi`.
    pub multiplier: i64,
    /// Arithmetic right shift applied after the multiply-high step.
    pub shift: u32,
}

/// Compute signed magic numbers for divisor `d` (`d >= 2`) following Hacker's Delight figure 10-1.
#[must_use]
pub(super) fn signed_magic(d: i64) -> SignedMagic {
    debug_assert!(d >= 2, "signed_magic requires a divisor >= 2");
    let two63: u128 = 1u128 << (LUA_INT_BITS - 1);
    let ad = u128::from(d.unsigned_abs());
    let anc = two63 - 1 - (two63 % ad);
    let mut p = LUA_INT_BITS - 1;
    let mut q1 = two63 / anc;
    let mut r1 = two63 - q1 * anc;
    let mut q2 = two63 / ad;
    let mut r2 = two63 - q2 * ad;
    loop {
        p += 1;
        q1 = (q1 << 1) & U64_MASK;
        r1 = (r1 << 1) & U64_MASK;
        if r1 >= anc {
            q1 = (q1 + 1) & U64_MASK;
            r1 -= anc;
        }
        q2 = (q2 << 1) & U64_MASK;
        r2 = (r2 << 1) & U64_MASK;
        if r2 >= ad {
            q2 = (q2 + 1) & U64_MASK;
            r2 -= ad;
        }
        let delta = ad - r2;
        if !(q1 < delta || (q1 == delta && r1 == 0)) {
            break;
        }
    }
    SignedMagic { multiplier: ((q2 + 1) & U64_MASK) as u64 as i64, shift: p - LUA_INT_BITS }
}

/// Emit the truncating quotient `x / d` for a non-negative `x >= 0` and constant divisor `d >= 2`.
fn emit_trunc_div_magic_nonneg(b: &mut FunctionBuilder<'_>, x: Value, d: i64) -> Value {
    let magic = signed_magic(d);
    let m = b.ins().iconst(types::I64, magic.multiplier);
    let mut q = b.ins().smulhi(x, m);
    if magic.multiplier < 0 {
        q = b.ins().iadd(q, x);
    }
    if magic.shift > 0 {
        q = b.ins().sshr_imm_u(q, i64::from(magic.shift));
    }
    q
}

/// Emit the truncating quotient `x / d` for a constant divisor `d >= 2` via `smulhi` magic.
fn emit_trunc_div_magic(b: &mut FunctionBuilder<'_>, x: Value, d: i64) -> Value {
    let q = emit_trunc_div_magic_nonneg(b, x, d);
    let sign_bit = b.ins().ushr_imm_u(x, i64::from(LUA_INT_BITS - 1));
    b.ins().iadd(q, sign_bit)
}

/// Emit `(floor(x / d), x - floor(x / d) * d)` for a constant positive divisor `d >= 2`.
fn emit_floor_divmod_pos_const(b: &mut FunctionBuilder<'_>, x: Value, d: i64) -> (Value, Value) {
    let q = emit_trunc_div_magic(b, x, d);
    let qd = b.ins().imul_imm_s(q, d);
    let r = b.ins().isub(x, qd);
    let neg = b.ins().icmp_imm_s(IntCC::SignedLessThan, r, 0);
    let r_fixed = b.ins().iadd_imm_s(r, d);
    let q_fixed = b.ins().iadd_imm_s(q, -1);
    let floor_r = b.ins().select(neg, r_fixed, r);
    let floor_q = b.ins().select(neg, q_fixed, q);
    (floor_q, floor_r)
}

/// Emit Lua 5.4 `x % d` for a constant positive non-power-of-two divisor `d >= 3`,
/// specialized by the proven [`IntInterval`] of `x`.
pub(super) fn emit_floor_mod_pos_const(
    b: &mut FunctionBuilder<'_>,
    x: Value,
    d: i64,
    lhs_range: IntInterval,
) -> Value {
    if lhs_range.is_non_negative() {
        if lhs_range.hi < d {
            return x;
        }
        if let Some(two_d) = d.checked_mul(2) {
            if lhs_range.hi < two_d {
                let sub = b.ins().iadd_imm_s(x, -d);
                let ge = b.ins().icmp_imm_s(IntCC::SignedGreaterThanOrEqual, x, d);
                return b.ins().select(ge, sub, x);
            }
        }
        let q = emit_trunc_div_magic_nonneg(b, x, d);
        let qd = b.ins().imul_imm_s(q, d);
        return b.ins().isub(x, qd);
    }
    emit_floor_divmod_pos_const(b, x, d).1
}

/// Emit Lua 5.4 `x // d` for a constant positive non-power-of-two divisor `d >= 3`,
/// specialized by the proven [`IntInterval`] of `x`.
pub(super) fn emit_floor_div_pos_const(
    b: &mut FunctionBuilder<'_>,
    x: Value,
    d: i64,
    lhs_range: IntInterval,
) -> Value {
    if lhs_range.is_non_negative() {
        if lhs_range.hi < d {
            return b.ins().iconst(types::I64, 0);
        }
        if let Some(two_d) = d.checked_mul(2) {
            if lhs_range.hi < two_d {
                let ge = b.ins().icmp_imm_s(IntCC::SignedGreaterThanOrEqual, x, d);
                return b.ins().uextend(types::I64, ge);
            }
        }
        return emit_trunc_div_magic_nonneg(b, x, d);
    }
    emit_floor_divmod_pos_const(b, x, d).0
}

/// Emit Lua 5.4 `x % y` for a runtime (or negative constant) divisor.
///
/// `y == 0` is trapped by the lowering layer; `y == -1` is remapped to `1` (both yield `0`) so
/// `srem(i64::MIN, -1)` can never fault.
pub(super) fn emit_floor_mod_dynamic(b: &mut FunctionBuilder<'_>, x: Value, y: Value) -> Value {
    let is_zero = b.ins().icmp_imm_s(IntCC::Equal, y, 0);
    let is_neg_one = b.ins().icmp_imm_s(IntCC::Equal, y, -1);
    let special = b.ins().bor(is_zero, is_neg_one);
    let one = b.ins().iconst(types::I64, 1);
    let safe_y = b.ins().select(special, one, y);
    let r = b.ins().srem(x, safe_y);
    let r_nz = b.ins().icmp_imm_s(IntCC::NotEqual, r, 0);
    let xor_signs = b.ins().bxor(r, safe_y);
    let opp_signs = b.ins().icmp_imm_s(IntCC::SignedLessThan, xor_signs, 0);
    let need_fix = b.ins().band(r_nz, opp_signs);
    let r_fixed = b.ins().iadd(r, safe_y);
    b.ins().select(need_fix, r_fixed, r)
}

/// Deduplicate constant table `(key, val)` pairs with Lua last-write-wins semantics and sort by key.
pub(super) fn canonicalize_lookup_pairs(pairs: &[(i64, i64)]) -> Vec<(i64, i64)> {
    let mut out: Vec<(i64, i64)> = Vec::with_capacity(pairs.len());
    for &(k, v) in pairs {
        if let Some(slot) = out.iter_mut().find(|(ek, _)| *ek == k) {
            slot.1 = v;
        } else {
            out.push((k, v));
        }
    }
    out.sort_unstable_by_key(|&(k, _)| k);
    out
}

/// Pack a dense unsigned (`u8`/`u16`/`u32`) integer LUT (`8..=32` `u8`, `8..=16` `u16`, `8` `u32`)
/// into inline `u64` words and extract `table[idx - base_k]` in 3–8 branchless instructions.
pub(super) fn try_emit_packed_dense_lut(
    b: &mut FunctionBuilder<'_>,
    idx_val: Value,
    idx_iv: IntInterval,
    sorted: &[(i64, i64)],
) -> Option<(Value, Option<Value>)> {
    let n = sorted.len();
    if n < 8 {
        return None;
    }
    let (base_k, last_k) = (sorted[0].0, sorted[n - 1].0);
    if last_k.checked_sub(base_k) != Some((n - 1) as i64) {
        return None;
    }
    let (elem_bits_log2, elem_mask): (i64, i64) =
        if n <= 32 && sorted.iter().all(|&(_, v)| (0..=0xFF).contains(&v)) {
            (3, 0xFF)
        } else if n <= 16 && sorted.iter().all(|&(_, v)| (0..=0xFFFF).contains(&v)) {
            (4, 0xFFFF)
        } else if n <= 8 && sorted.iter().all(|&(_, v)| (0..=i64::from(u32::MAX)).contains(&v)) {
            (5, i64::from(u32::MAX))
        } else {
            return None;
        };
    let elem_bits = 1usize << (elem_bits_log2 as usize);
    let per_word = 64 / elem_bits;
    let num_words = n.div_ceil(per_word);
    let mut words = [0u64; 4];
    for (i, &(_, v)) in sorted.iter().enumerate() {
        words[i / per_word] |= (v as u64) << ((i % per_word) * elem_bits);
    }
    let off = if base_k == 0 {
        idx_val
    } else {
        let base_v = b.ins().iconst(types::I64, base_k);
        b.ins().isub(idx_val, base_v)
    };
    let chosen_word = emit_word_mux(b, off, per_word as i64, &words[..num_words]);
    let lane = b.ins().band_imm_u(off, (per_word - 1) as i64);
    let bit_shift = b.ins().ishl_imm_u(lane, elem_bits_log2);
    let shifted = b.ins().ushr(chosen_word, bit_shift);
    let val = b.ins().band_imm_u(shifted, elem_mask);
    let in_range = if idx_iv.lo >= base_k && idx_iv.hi <= last_k {
        None
    } else {
        Some(b.ins().icmp_imm_s(IntCC::UnsignedLessThan, off, n as i64))
    };
    Some((val, in_range))
}

fn emit_word_mux(b: &mut FunctionBuilder<'_>, off: Value, per_word: i64, words: &[u64]) -> Value {
    let w0 = b.ins().iconst(types::I64, words[0] as i64);
    if words.len() == 1 {
        return w0;
    }
    let w1 = b.ins().iconst(types::I64, words[1] as i64);
    let c1 = b.ins().icmp_imm_s(IntCC::UnsignedGreaterThanOrEqual, off, per_word);
    let sel_lo = b.ins().select(c1, w1, w0);
    if words.len() == 2 {
        return sel_lo;
    }
    let w2 = b.ins().iconst(types::I64, words[2] as i64);
    let sel_hi = if words.len() == 3 {
        w2
    } else {
        let w3 = b.ins().iconst(types::I64, words[3] as i64);
        let c3 = b.ins().icmp_imm_s(IntCC::UnsignedGreaterThanOrEqual, off, 3 * per_word);
        b.ins().select(c3, w3, w2)
    };
    let c2 = b.ins().icmp_imm_s(IntCC::UnsignedGreaterThanOrEqual, off, 2 * per_word);
    b.ins().select(c2, sel_hi, sel_lo)
}

/// Emit a balanced $O(\log_2 N)$ binary-search decision tree for sorted `(key, value)` pairs.
pub(super) fn emit_bsearch_lookup_tree(
    b: &mut FunctionBuilder<'_>,
    idx_val: Value,
    slice: &[(i64, i64)],
    miss_b: Block,
    merge_b: Block,
) {
    if slice.len() <= 3 {
        for &(k, v) in slice {
            let (hit_b, next_b) = (b.create_block(), b.create_block());
            let eq = b.ins().icmp_imm_s(IntCC::Equal, idx_val, k);
            b.ins().brif(eq, hit_b, &[], next_b, &[]);
            b.switch_to_block(hit_b);
            let vv = b.ins().iconst(types::I64, v);
            b.ins().jump(merge_b, &[BlockArg::Value(vv)]);
            b.switch_to_block(next_b);
        }
        b.ins().jump(miss_b, &[]);
        return;
    }
    let mid = slice.len() / 2;
    let (left_b, right_b) = (b.create_block(), b.create_block());
    let lt = b.ins().icmp_imm_s(IntCC::SignedLessThan, idx_val, slice[mid].0);
    b.ins().brif(lt, left_b, &[], right_b, &[]);
    b.switch_to_block(left_b);
    emit_bsearch_lookup_tree(b, idx_val, &slice[..mid], miss_b, merge_b);
    b.switch_to_block(right_b);
    emit_bsearch_lookup_tree(b, idx_val, &slice[mid..], miss_b, merge_b);
}

#[cfg(test)]
mod tests {
    use super::signed_magic;

    /// Reference evaluation of the emitted magic sequence in plain Rust (truncating quotient).
    fn trunc_div_by_magic(x: i64, d: i64) -> i64 {
        let m = signed_magic(d);
        let mut q = ((i128::from(x) * i128::from(m.multiplier)) >> 64) as i64;
        if m.multiplier < 0 {
            q = q.wrapping_add(x);
        }
        q >>= m.shift;
        q.wrapping_add(((x as u64) >> 63) as i64)
    }

    #[test]
    fn signed_magic_matches_known_constants() {
        assert_eq!(signed_magic(3).multiplier, 0x5555_5555_5555_5556);
        assert_eq!(signed_magic(3).shift, 0);
        assert_eq!(signed_magic(7).multiplier, 0x4924_9249_2492_4925);
        assert_eq!(signed_magic(7).shift, 1);
    }

    #[test]
    fn magic_truncating_division_is_exact_across_edge_values() {
        const DIVISORS: [i64; 12] =
            [3, 5, 6, 7, 10, 12, 255, 641, 1000, 65_521, 1_000_000_007, i64::MAX];
        const DIVIDENDS: [i64; 14] = [
            0,
            1,
            -1,
            2,
            -2,
            254,
            255,
            -255,
            65_520,
            -65_521,
            i64::MAX,
            i64::MIN,
            i64::MIN + 1,
            123_456_789_012,
        ];
        for &d in &DIVISORS {
            for &x in &DIVIDENDS {
                assert_eq!(trunc_div_by_magic(x, d), x / d, "x={x} d={d}");
            }
            for step in 0..4096i64 {
                let x = step.wrapping_mul(0x9E37_79B9_7F4A_7C15_u64 as i64);
                assert_eq!(trunc_div_by_magic(x, d), x / d, "x={x} d={d}");
            }
        }
    }
}
