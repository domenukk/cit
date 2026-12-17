/*
 * boajit — Tier-1 copy-and-patch PATCH-FREE stencils, AArch64 (AAPCS64 ABI).
 *
 * SSOT for the machine-code BODY of each patch-free op lowered by the CNP
 * backend (M1d-5). Each function is a leaf that reads its first argument from
 * w0/d0 (`a`) and second from w1/d1 (`b`) and returns the result in w0 (i32) or
 * d0 (f64) — exactly the AAPCS64 calling convention the emitter threads values
 * through. These ops have NO immediate holes (hence "patch-free"): the emitter
 * copies the compiled body verbatim into W^X memory and glues operands/results
 * with register moves.
 *
 * HERMETIC PROVENANCE: this file is the human-authored source. The COMPILED
 * bytes are checked into `patchfree.stencils` alongside a provenance record and
 * per-op CRC32. `build.rs` verifies the committed manifest every build
 * (offline, std-only): each op's CRC32 and the aarch64 RET invariant (the
 * 4-byte `0xD65F03C0` at `ret_off = len - 4`), plus the CRC32 of THIS source
 * against the manifest's `source_crc32`. Editing this file WITHOUT regenerating
 * `patchfree.stencils` (via gen_stencils.sh, which requires clang) makes the
 * build fail loud (source-CRC mismatch), so the committed bytes can never drift
 * out of sync with this source.
 *
 * Reproduce (see stencils/aarch64/gen_stencils.sh):
 *   clang --target=aarch64-linux-gnu -O2 -fno-pic -fno-plt -fno-stack-protector
 * \
 *         -fomit-frame-pointer -fno-asynchronous-unwind-tables \
 *         -ffunction-sections -c patchfree.c -o patchfree.o
 *
 * Wrapping (unsigned) arithmetic is used for the plain add/sub/mul so the
 * compiled body matches the op's modular-2^32 semantics AND so clang may not
 * assume signed overflow is UB. Comparisons return 0/1 in w0.
 */

typedef int i32;

/*
 * JS masks a shift COUNT to its low 5 bits (`count & 0x1f`) before shifting; we
 * mask with this named const both to reproduce that and to avoid C shift-count
 * UB (a shift by >= 32 is undefined). Named (not a bare 0x1f) so the intent is
 * explicit and the same constant is reused by every shift stencil below.
 */
#define BOAJIT_SHIFT_COUNT_MASK 31u

i32 boajit_add_i32(i32 a, i32 b) {
    return (i32)((unsigned)a + (unsigned)b);
}
i32 boajit_sub_i32(i32 a, i32 b) {
    return (i32)((unsigned)a - (unsigned)b);
}
i32 boajit_mul_i32(i32 a, i32 b) {
    return (i32)((unsigned)a * (unsigned)b);
}

/*
 * Overflow-guarded add/sub/mul (JS `+ - *` int fast path, M1d).
 *
 * These compute the same wrapping VALUE as the plain ops above, but their body
 * MUST leave the AArch64 condition flags reflecting the SIGNED overflow of the
 * operation so the CNP emitter can append a conditional branch to the bail
 * trampoline. Unlike x86 (a uniform `jo` on OF), aarch64 needs a PER-OP bail
 * condition:
 *   * add/sub: `ADDS`/`SUBS` set the `V` (signed-overflow) flag  => emitter
 * B.VS
 *   * mul:     no single "overflow flag"; `SMULL` forms the 64-bit signed
 *              product and `CMP xprod, wprod, SXTW` sets `Z=0` (NE) iff the
 *              product does not fit in 32 bits              => emitter B.NE
 * The result is the low 32 bits in w0 in every case. We pin the exact
 * flag-setting instructions via inline asm so clang cannot fold them into a
 * flag-free `add`/`madd`. `mov`/`ret` after the flag-setter preserve NZCV, so
 * the flags stay live at the end of the copyable body.
 */
i32 boajit_add_i32_ovf(i32 a, i32 b) {
    __asm__("adds %w0, %w0, %w1" : "+r"(a) : "r"(b) : "cc");
    return a;
}
i32 boajit_sub_i32_ovf(i32 a, i32 b) {
    __asm__("subs %w0, %w0, %w1" : "+r"(a) : "r"(b) : "cc");
    return a;
}
i32 boajit_mul_i32_ovf(i32 a, i32 b) {
    long long p;
    __asm__("smull %x[p], %w[a], %w[b]\n\t"
            "cmp %x[p], %w[p], sxtw"
            : [p] "=&r"(p)
            : [a] "r"(a), [b] "r"(b)
            : "cc");
    return (i32)p;
}

i32 boajit_cmp_lt_i32(i32 a, i32 b) {
    return a < b;
}
i32 boajit_cmp_le_i32(i32 a, i32 b) {
    return a <= b;
}
i32 boajit_cmp_gt_i32(i32 a, i32 b) {
    return a > b;
}
i32 boajit_cmp_ge_i32(i32 a, i32 b) {
    return a >= b;
}
i32 boajit_cmp_eq_i32(i32 a, i32 b) {
    return a == b;
}
i32 boajit_cmp_ne_i32(i32 a, i32 b) {
    return a != b;
}

/*
 * i32 bitwise operators (JS `& | ^ << >> >>>`, M1a-2). AAPCS64 passes `a` in w0
 * and `b` in w1; each returns its i32 result in w0 — except `ushr`, whose
 * result is an UNSIGNED 32-bit value that can exceed i32::MAX, so it returns a
 * double in d0 (Option A; every value in [0, 2^32) is exact in f64). Shifts
 * mask the count with BOAJIT_SHIFT_COUNT_MASK BEFORE shifting (JS `count &
 * 0x1f`; also avoids C UB). `>>` is an arithmetic (sign-extending) shift on the
 * signed `a`; `>>>` is a logical (zero-filling) shift on `a` reinterpreted as
 * unsigned.
 */
i32 boajit_and_i32(i32 a, i32 b) {
    return a & b;
}
i32 boajit_or_i32(i32 a, i32 b) {
    return a | b;
}
i32 boajit_xor_i32(i32 a, i32 b) {
    return a ^ b;
}
i32 boajit_shl_i32(i32 a, i32 b) {
    return (i32)((unsigned)a << ((unsigned)b & BOAJIT_SHIFT_COUNT_MASK));
}
i32 boajit_shr_i32(i32 a, i32 b) {
    return a >> ((unsigned)b & BOAJIT_SHIFT_COUNT_MASK);
}
double boajit_ushr_i32(i32 a, i32 b) {
    return (double)((unsigned)a >> ((unsigned)b & BOAJIT_SHIFT_COUNT_MASK));
}

/*
 * f64 (IEEE-754 double) arithmetic (JS Number numeric fast path, M1d-4).
 *
 * AAPCS64 passes the first two doubles in d0 (`a`) and d1 (`b`) and returns a
 * double in d0 — exactly the registers the CNP emitter threads f64 values
 * through. clang lowers each to a single scalar FP instruction that reads
 * d0/d1 and leaves the result in d0, then a RET. No immediate holes.
 *
 * There is deliberately NO `boajit_mod_f64`: JS `%` (fmod: sign-of-dividend,
 * 5%0=NaN) has no single aarch64 instruction, so the CNP backend reports it
 * unsupported and the lowerer emits a clean whole-unit deopt to the interpreter
 * (ratified Decision B). Committing a stencil for it would be dead code.
 */
typedef double f64;

f64 boajit_add_f64(f64 a, f64 b) {
    return a + b;
}
f64 boajit_sub_f64(f64 a, f64 b) {
    return a - b;
}
f64 boajit_mul_f64(f64 a, f64 b) {
    return a * b;
}
f64 boajit_div_f64(f64 a, f64 b) {
    return a / b;
}

/*
 * i32 -> f64 conversion (exact; every i32 is representable). AAPCS64 passes the
 * integer arg in w0 and returns the double in d0: clang emits a single
 * `scvtf d0, w0` then RET. This is the ONLY numeric-conversion stencil
 * committed for M1d-4 (Decision C); f64->i32 conversions remain unsupported
 * (clean deopt) until a later milestone.
 */
f64 boajit_i32_to_f64(i32 a) {
    return (f64)a;
}

/*
 * f64 comparisons (JS relational/equality numeric fast path). Operands arrive
 * in d0/d1; the boolean 0/1 result is returned in w0. IEEE semantics: every
 * ordered predicate is false when either operand is NaN, and `!=` is true for
 * NaN — clang emits the correct unordered-aware `fcmp` + `cset`.
 */
i32 boajit_cmp_lt_f64(f64 a, f64 b) {
    return a < b;
}
i32 boajit_cmp_le_f64(f64 a, f64 b) {
    return a <= b;
}
i32 boajit_cmp_gt_f64(f64 a, f64 b) {
    return a > b;
}
i32 boajit_cmp_ge_f64(f64 a, f64 b) {
    return a >= b;
}
i32 boajit_cmp_eq_f64(f64 a, f64 b) {
    return a == b;
}
i32 boajit_cmp_ne_f64(f64 a, f64 b) {
    return a != b;
}
