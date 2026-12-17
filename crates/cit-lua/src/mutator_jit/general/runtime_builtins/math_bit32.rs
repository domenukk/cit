//! `math.*` and `bit32.*` runtime dispatchers for [`super::GeneralBuiltin`].

use super::super::fast_types::{exact_f64_to_i64, TWO_POW_63_F64};
use super::super::runtime::{coerce_to_int, compare_dyn_vals, raise_dynamic_error};
use super::super::{GeneralHostArena, DYN_FALSE, DYN_NIL, DYN_TRUE};
use super::table_meta::{check_integer_arg, check_number_arg};
use super::{next_splitmix_u64, GeneralBuiltin};
use crate::jit::mutator_jit::{JitMutatorContext, SPLITMIX_MUL1};

/// Direct unboxed `f64` `math.sin` leaf helper for local `F64` SSA lowering.
#[cfg(all(feature = "jit", not(target_family = "wasm")))]
pub(crate) extern "C" fn jit_gen_f64_sin(x: f64) -> f64 {
    x.sin()
}

/// Direct unboxed `f64` `math.cos` leaf helper for local `F64` SSA lowering.
#[cfg(all(feature = "jit", not(target_family = "wasm")))]
pub(crate) extern "C" fn jit_gen_f64_cos(x: f64) -> f64 {
    x.cos()
}

/// Direct unboxed `f64` `math.tan` leaf helper for local `F64` SSA lowering.
#[cfg(all(feature = "jit", not(target_family = "wasm")))]
pub(crate) extern "C" fn jit_gen_f64_tan(x: f64) -> f64 {
    x.tan()
}

/// Direct unboxed `f64` `math.exp` leaf helper for local `F64` SSA lowering.
#[cfg(all(feature = "jit", not(target_family = "wasm")))]
pub(crate) extern "C" fn jit_gen_f64_exp(x: f64) -> f64 {
    x.exp()
}

/// Three-valued Lua 5.4 relational comparison outcome distinguishing IEEE-754 `NaN` from type errors.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum DynCmpResult {
    Ordered(core::cmp::Ordering),
    UnorderedNan,
    Incompatible,
}

/// Exact PUC-Rio Lua 5.4 (`lvm.c`: `LTintfloat` / `LEintfloat`) comparison between `i64` and `f64`.
#[inline]
pub(crate) fn cmp_int_float_lua54(ia: i64, fb: f64) -> Option<core::cmp::Ordering> {
    if fb.is_nan() {
        return None;
    }
    if fb >= TWO_POW_63_F64 {
        return Some(core::cmp::Ordering::Less);
    }
    if fb < -TWO_POW_63_F64 {
        return Some(core::cmp::Ordering::Greater);
    }
    let fl = fb.floor();
    let fi = fl as i64;
    if fb > fl {
        Some(if ia <= fi { core::cmp::Ordering::Less } else { core::cmp::Ordering::Greater })
    } else {
        Some(ia.cmp(&fi))
    }
}

pub(super) fn dispatch_math_builtin(
    ctx: &mut JitMutatorContext,
    arena: &mut GeneralHostArena,
    builtin_id: u64,
    args: &[u64],
) -> u64 {
    let a0 = args.first().copied().unwrap_or(DYN_NIL);
    match builtin_id {
        x if x == GeneralBuiltin::MathRandomseed as u64 => eval_math_randomseed(ctx, arena, args),
        x if x == GeneralBuiltin::MathRandom as u64 => eval_math_random(ctx, arena, args),
        x if x == GeneralBuiltin::MathAbs as u64 => {
            if let Some(i) = arena.get_int(a0) {
                return arena.alloc_int(i.wrapping_abs());
            }
            let Some(f) = check_number_arg(ctx, arena, args, 0, "abs") else {
                return DYN_NIL;
            };
            arena.alloc_float(f.abs())
        }
        x if x == GeneralBuiltin::MathFloor as u64 || x == GeneralBuiltin::MathCeil as u64 => {
            let fname = if x == GeneralBuiltin::MathFloor as u64 { "floor" } else { "ceil" };
            if arena.get_int(a0).is_some() {
                return a0;
            }
            let Some(f) = check_number_arg(ctx, arena, args, 0, fname) else {
                return DYN_NIL;
            };
            let r = if x == GeneralBuiltin::MathFloor as u64 { f.floor() } else { f.ceil() };
            if let Some(i) = exact_f64_to_i64(r) {
                arena.alloc_int(i)
            } else {
                arena.alloc_float(r)
            }
        }
        x if x == GeneralBuiltin::MathTointeger as u64 => {
            if args.is_empty() {
                return raise_dynamic_error(
                    ctx,
                    arena,
                    "bad argument #1 to 'tointeger' (value expected)",
                );
            }
            match coerce_to_int(arena, a0) {
                Some(i) => arena.alloc_int(i),
                None => DYN_NIL,
            }
        }
        x if x == GeneralBuiltin::MathType as u64 => {
            if args.is_empty() {
                return raise_dynamic_error(
                    ctx,
                    arena,
                    "bad argument #1 to 'type' (value expected)",
                );
            }
            if arena.get_int(a0).is_some() {
                arena.alloc_bytes(b"integer")
            } else if arena.get_float(a0).is_some() {
                arena.alloc_bytes(b"float")
            } else {
                DYN_NIL
            }
        }
        x if x == GeneralBuiltin::MathUlt as u64 => {
            let Some(ai) = check_integer_arg(ctx, arena, args, 0, "ult") else {
                return DYN_NIL;
            };
            let Some(bi) = check_integer_arg(ctx, arena, args, 1, "ult") else {
                return DYN_NIL;
            };
            if (ai as u64) < (bi as u64) {
                DYN_TRUE
            } else {
                DYN_FALSE
            }
        }
        x if x == GeneralBuiltin::MathModf as u64 => eval_math_modf(ctx, arena, a0, args),
        x => eval_math_float_op(ctx, arena, x, a0, args),
    }
}

pub(super) fn eval_math_minmax_ctx(
    ctx_ptr: *mut JitMutatorContext,
    is_min: bool,
    args: &[u64],
) -> u64 {
    use super::super::runtime::{ctx_and_arena, dyn_val_type_name};
    let Some(&a0) = args.first() else {
        // SAFETY: `ctx_ptr` points to the live stack `JitMutatorContext`.
        if let Some((ctx, _, arena)) = unsafe { ctx_and_arena(ctx_ptr) } {
            let fname = if is_min { "min" } else { "max" };
            return raise_dynamic_error(
                ctx,
                arena,
                format!("bad argument #1 to '{fname}' (value expected)"),
            );
        }
        return DYN_NIL;
    };
    let mut best = a0;
    for &next in args.iter().skip(1) {
        let fast_cmp = {
            // SAFETY: `ctx_ptr` points to the live stack `JitMutatorContext`.
            let Some((_, _, arena)) = (unsafe { ctx_and_arena(ctx_ptr) }) else {
                return DYN_NIL;
            };
            compare_dyn_vals(arena, next, best)
        };
        match fast_cmp {
            DynCmpResult::Ordered(ord) => {
                if (is_min && ord.is_lt()) || (!is_min && ord.is_gt()) {
                    best = next;
                }
            }
            DynCmpResult::UnorderedNan => {}
            DynCmpResult::Incompatible => {
                let (lhs, rhs) = if is_min { (next, best) } else { (best, next) };
                super::super::coroutines::adjust_running_coro_non_yieldable(ctx_ptr, 1);
                let lt_opt = super::super::metatables::try_order_metamethod(ctx_ptr, 2, lhs, rhs);
                super::super::coroutines::adjust_running_coro_non_yieldable(ctx_ptr, -1);
                if let Some(lt) = lt_opt {
                    // SAFETY: `ctx_ptr` remains valid after `__lt` metamethod call.
                    if unsafe { ctx_and_arena(ctx_ptr) }.is_some_and(|(ctx, _, _)| ctx.status != 0)
                    {
                        return DYN_NIL;
                    }
                    if lt {
                        best = next;
                    }
                } else {
                    // SAFETY: `ctx_ptr` points to the live stack `JitMutatorContext`.
                    if let Some((ctx, _, arena)) = unsafe { ctx_and_arena(ctx_ptr) } {
                        let t1 = dyn_val_type_name(arena, lhs);
                        let t2 = dyn_val_type_name(arena, rhs);
                        let msg = if t1 == t2 {
                            format!("attempt to compare two {t1} values")
                        } else {
                            format!("attempt to compare {t1} with {t2}")
                        };
                        return raise_dynamic_error(ctx, arena, msg);
                    }
                    return DYN_NIL;
                }
            }
        }
    }
    best
}

fn eval_math_modf(
    ctx: &mut JitMutatorContext,
    arena: &mut GeneralHostArena,
    a0: u64,
    args: &[u64],
) -> u64 {
    if arena.get_int(a0).is_some() {
        let zero_f = arena.alloc_float(0.0);
        arena.multi_rets.push(zero_f);
        return a0;
    }
    let Some(f) = check_number_arg(ctx, arena, args, 0, "modf") else {
        return DYN_NIL;
    };
    let int_part = f.trunc();
    let frac = if f.is_infinite() {
        if f.is_sign_negative() {
            -0.0
        } else {
            0.0
        }
    } else {
        f - int_part
    };
    let frac_val = arena.alloc_float(frac);
    arena.multi_rets.push(frac_val);
    if let Some(i) = exact_f64_to_i64(int_part) {
        arena.alloc_int(i)
    } else {
        arena.alloc_float(int_part)
    }
}

#[inline]
fn xoshiro256ss_next(state: &mut [u64; 4]) -> u64 {
    let s0 = state[0];
    let s1 = state[1];
    let s2 = state[2] ^ s0;
    let s3 = state[3] ^ s1;
    let res = s1.wrapping_mul(5).rotate_left(7).wrapping_mul(9);
    state[0] = s0 ^ s3;
    state[1] = s1 ^ s2;
    state[2] = s2 ^ (s1 << 17);
    state[3] = s3.rotate_left(45);
    res
}

fn xoshiro256ss_seed(state: &mut [u64; 4], n1: u64, n2: u64) {
    *state = [n1, 0xff, n2, 0];
    for _ in 0..16 {
        let _ = xoshiro256ss_next(state);
    }
}

#[inline]
fn ensure_rng_seeded(ctx: &JitMutatorContext, arena: &mut GeneralHostArena) {
    if !arena.gc_state.rng_seeded {
        xoshiro256ss_seed(&mut arena.gc_state.rng_state, ctx.seed, 0);
        arena.gc_state.rng_seeded = true;
    }
}

/// Unbiased Lua 5.4 `project(ran, n, state)` returning a uniform integer in `0..=n`.
fn xoshiro256ss_project(mut ran: u64, n: u64, state: &mut [u64; 4]) -> u64 {
    if (n & (n.wrapping_add(1))) == 0 {
        return ran & n;
    }
    let mut lim = n;
    lim |= lim >> 1;
    lim |= lim >> 2;
    lim |= lim >> 4;
    lim |= lim >> 8;
    lim |= lim >> 16;
    lim |= lim >> 32;
    loop {
        ran &= lim;
        if ran <= n {
            return ran;
        }
        ran = xoshiro256ss_next(state);
    }
}

fn eval_math_randomseed(
    ctx: &mut JitMutatorContext,
    arena: &mut GeneralHostArena,
    args: &[u64],
) -> u64 {
    if args.is_empty() {
        let s1 = next_splitmix_u64(&mut ctx.seed);
        let s2 = next_splitmix_u64(&mut ctx.seed);
        xoshiro256ss_seed(&mut arena.gc_state.rng_state, s1, s2);
        arena.gc_state.rng_seeded = true;
        let s2_val = arena.alloc_int(s2 as i64);
        arena.multi_rets.push(s2_val);
        return arena.alloc_int(s1 as i64);
    }
    let Some(s1) = check_integer_arg(ctx, arena, args, 0, "randomseed") else {
        return DYN_NIL;
    };
    let Some(s2) = super::table_meta::opt_integer_arg(ctx, arena, args, 1, 0, "randomseed") else {
        return DYN_NIL;
    };
    ctx.seed = if s2 == 0 {
        s1 as u64
    } else {
        (s1 as u64) ^ (s2 as u64).rotate_left(29).wrapping_mul(SPLITMIX_MUL1)
    };
    xoshiro256ss_seed(&mut arena.gc_state.rng_state, s1 as u64, s2 as u64);
    arena.gc_state.rng_seeded = true;
    let s2_val = arena.alloc_int(s2);
    arena.multi_rets.push(s2_val);
    arena.alloc_int(s1)
}

fn eval_math_random(
    ctx: &mut JitMutatorContext,
    arena: &mut GeneralHostArena,
    args: &[u64],
) -> u64 {
    if args.len() > 2 {
        return raise_dynamic_error(ctx, arena, "wrong number of arguments to 'random'");
    }
    // Standalone fuzzer mutators (`!is_vm_mode`) share `ctx.seed` SplitMix64 with Tier-A
    // `MutatorExpr::RandBelow` for bit-exact Tier-A vs Tier-B differential parity.
    if !arena.is_vm_mode && !arena.gc_state.rng_seeded {
        return eval_mutator_splitmix_random(ctx, arena, args);
    }
    ensure_rng_seeded(ctx, arena);
    let draw = xoshiro256ss_next(&mut arena.gc_state.rng_state);
    if args.is_empty() {
        let f = ((draw >> 11) as f64) * (1.0 / ((1u64 << 53) as f64));
        return arena.alloc_float(f);
    }
    if args.len() == 1 {
        let Some(hi) = super::table_meta::check_integer_arg(ctx, arena, args, 0, "random") else {
            return DYN_NIL;
        };
        if hi == 0 {
            return arena.alloc_int(draw as i64);
        }
        if hi < 0 {
            return raise_dynamic_error(
                ctx,
                arena,
                "bad argument #1 to 'random' (interval is empty)",
            );
        }
        let off = xoshiro256ss_project(draw, (hi as u64) - 1, &mut arena.gc_state.rng_state);
        return arena.alloc_int(off.wrapping_add(1) as i64);
    }
    let Some(lo) = super::table_meta::check_integer_arg(ctx, arena, args, 0, "random") else {
        return DYN_NIL;
    };
    let Some(hi) = super::table_meta::check_integer_arg(ctx, arena, args, 1, "random") else {
        return DYN_NIL;
    };
    if hi < lo {
        return raise_dynamic_error(ctx, arena, "bad argument #1 to 'random' (interval is empty)");
    }
    let diff = (hi as u64).wrapping_sub(lo as u64);
    let off = xoshiro256ss_project(draw, diff, &mut arena.gc_state.rng_state);
    arena.alloc_int((lo as u64).wrapping_add(off) as i64)
}

fn eval_mutator_splitmix_random(
    ctx: &mut JitMutatorContext,
    arena: &mut GeneralHostArena,
    args: &[u64],
) -> u64 {
    if args.is_empty() {
        let draw = super::next_splitmix_u64(&mut ctx.seed);
        return arena.alloc_float(((draw >> 11) as f64) * (1.0 / ((1u64 << 53) as f64)));
    }
    if args.len() == 1 {
        let Some(hi) = super::table_meta::check_integer_arg(ctx, arena, args, 0, "random") else {
            return DYN_NIL;
        };
        let draw = super::next_splitmix_u64(&mut ctx.seed);
        if hi == 0 {
            return arena.alloc_int(draw as i64);
        }
        if hi < 0 {
            return raise_dynamic_error(
                ctx,
                arena,
                "bad argument #1 to 'random' (interval is empty)",
            );
        }
        return arena.alloc_int(((draw % (hi as u64)) as i64).wrapping_add(1));
    }
    let Some(lo) = super::table_meta::check_integer_arg(ctx, arena, args, 0, "random") else {
        return DYN_NIL;
    };
    let Some(hi) = super::table_meta::check_integer_arg(ctx, arena, args, 1, "random") else {
        return DYN_NIL;
    };
    if hi < lo {
        return raise_dynamic_error(ctx, arena, "bad argument #1 to 'random' (interval is empty)");
    }
    let draw = super::next_splitmix_u64(&mut ctx.seed);
    let diff = (hi as u64).wrapping_sub(lo as u64);
    let off = if diff == u64::MAX { draw } else { draw % (diff + 1) };
    arena.alloc_int((lo as u64).wrapping_add(off) as i64)
}

fn eval_math_float_op(
    ctx: &mut JitMutatorContext,
    arena: &mut GeneralHostArena,
    builtin_id: u64,
    a0: u64,
    args: &[u64],
) -> u64 {
    if builtin_id == GeneralBuiltin::MathFmod as u64 {
        let a1 = args.get(1).copied().unwrap_or(DYN_NIL);
        if let (Some(ia), Some(ib)) = (arena.get_int(a0), arena.get_int(a1)) {
            if ib == 0 {
                return raise_dynamic_error(ctx, arena, "bad argument #2 to 'fmod' (zero)");
            }
            let rem = if ib == -1 { 0 } else { ia.wrapping_rem(ib) };
            return arena.alloc_int(rem);
        }
        let Some(a) = check_number_arg(ctx, arena, args, 0, "fmod") else {
            return DYN_NIL;
        };
        let Some(b) = check_number_arg(ctx, arena, args, 1, "fmod") else {
            return DYN_NIL;
        };
        return arena.alloc_float(a % b);
    }
    if builtin_id == GeneralBuiltin::MathAtan as u64 {
        let Some(y) = check_number_arg(ctx, arena, args, 0, "atan") else {
            return DYN_NIL;
        };
        if args.get(1).copied().is_some_and(|v| v != DYN_NIL) {
            let Some(x_arg) = check_number_arg(ctx, arena, args, 1, "atan") else {
                return DYN_NIL;
            };
            return arena.alloc_float(y.atan2(x_arg));
        }
        return arena.alloc_float(y.atan());
    }
    let fname = match builtin_id {
        v if v == GeneralBuiltin::MathSqrt as u64 => "sqrt",
        v if v == GeneralBuiltin::MathSin as u64 => "sin",
        v if v == GeneralBuiltin::MathCos as u64 => "cos",
        v if v == GeneralBuiltin::MathTan as u64 => "tan",
        v if v == GeneralBuiltin::MathAsin as u64 => "asin",
        v if v == GeneralBuiltin::MathAcos as u64 => "acos",
        v if v == GeneralBuiltin::MathExp as u64 => "exp",
        v if v == GeneralBuiltin::MathLog as u64 => "log",
        v if v == GeneralBuiltin::MathDeg as u64 => "deg",
        v if v == GeneralBuiltin::MathRad as u64 => "rad",
        _ => "math",
    };
    let Some(f) = check_number_arg(ctx, arena, args, 0, fname) else {
        return DYN_NIL;
    };
    let r = match builtin_id {
        v if v == GeneralBuiltin::MathSqrt as u64 => f.sqrt(),
        v if v == GeneralBuiltin::MathSin as u64 => f.sin(),
        v if v == GeneralBuiltin::MathCos as u64 => f.cos(),
        v if v == GeneralBuiltin::MathTan as u64 => f.tan(),
        v if v == GeneralBuiltin::MathAsin as u64 => f.asin(),
        v if v == GeneralBuiltin::MathAcos as u64 => f.acos(),
        v if v == GeneralBuiltin::MathExp as u64 => f.exp(),
        v if v == GeneralBuiltin::MathLog as u64 => {
            if args.get(1).copied().is_some_and(|v| v != DYN_NIL) {
                let Some(base) = check_number_arg(ctx, arena, args, 1, "log") else {
                    return DYN_NIL;
                };
                if base == 2.0 {
                    f.log2()
                } else if base == 10.0 {
                    f.log10()
                } else {
                    f.log(base)
                }
            } else {
                f.ln()
            }
        }
        v if v == GeneralBuiltin::MathDeg as u64 => f.to_degrees(),
        v if v == GeneralBuiltin::MathRad as u64 => f.to_radians(),
        _ => f,
    };
    arena.alloc_float(r)
}

pub(super) fn dispatch_bit32_builtin(
    arena: &mut GeneralHostArena,
    builtin_id: u64,
    args: &[u64],
) -> u64 {
    let a0 = args.first().and_then(|&v| coerce_to_int(arena, v)).unwrap_or(0) as u32;
    let res: u32 = match builtin_id {
        x if x == GeneralBuiltin::Bit32Band as u64 => args
            .iter()
            .fold(0xFFFF_FFFFu32, |acc, &v| acc & (coerce_to_int(arena, v).unwrap_or(0) as u32)),
        x if x == GeneralBuiltin::Bit32Bor as u64 => {
            args.iter().fold(0u32, |acc, &v| acc | (coerce_to_int(arena, v).unwrap_or(0) as u32))
        }
        x if x == GeneralBuiltin::Bit32Bxor as u64 => {
            args.iter().fold(0u32, |acc, &v| acc ^ (coerce_to_int(arena, v).unwrap_or(0) as u32))
        }
        x if x == GeneralBuiltin::Bit32Bnot as u64 => !a0,
        x if x == GeneralBuiltin::Bit32Lshift as u64 => {
            let s = args.get(1).and_then(|&v| coerce_to_int(arena, v)).unwrap_or(0);
            if s <= -32 || s >= 32 {
                0
            } else if s >= 0 {
                a0 << (s as u32)
            } else {
                a0 >> ((-s) as u32)
            }
        }
        x if x == GeneralBuiltin::Bit32Rshift as u64 => {
            let s = args.get(1).and_then(|&v| coerce_to_int(arena, v)).unwrap_or(0);
            if s <= -32 || s >= 32 {
                0
            } else if s >= 0 {
                a0 >> (s as u32)
            } else {
                a0 << ((-s) as u32)
            }
        }
        x if x == GeneralBuiltin::Bit32Arshift as u64 => {
            let s = args.get(1).and_then(|&v| coerce_to_int(arena, v)).unwrap_or(0);
            if s >= 32 {
                if (a0 as i32) < 0 {
                    0xFFFF_FFFF
                } else {
                    0
                }
            } else if s <= -32 {
                0
            } else if s >= 0 {
                ((a0 as i32) >> (s as u32)) as u32
            } else {
                a0 << ((-s) as u32)
            }
        }
        _ => 0,
    };
    arena.alloc_int(i64::from(res))
}
