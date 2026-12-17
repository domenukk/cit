/*
 * boajit — Tier-1 copy-and-patch PATCH-FREE stencils, x86-64 (SysV ABI).
 *
 * SSOT for the machine-code BODY of each patch-free i32 op lowered by the CNP
 * backend (M1b). Each function is a leaf that reads its first argument from EDI
 * (`a`) and second from ESI (`b`) and returns the result in EAX — exactly the
 * SysV integer calling convention the emitter threads values through. These ops
 * have NO immediate holes (hence "patch-free"): the emitter copies the compiled
 * body verbatim into W^X memory and glues operands/results with register moves.
 *
 * HERMETIC PROVENANCE: this file is the human-authored source. The COMPILED
 * bytes are checked into `patchfree.stencils` alongside a provenance record and
 * per-op CRC32. `build.rs` verifies the committed manifest every build
 * (offline, std-only): each op's CRC32 and RET invariants, plus the CRC32 of
 * THIS source against the manifest's `source_crc32`. Editing this file WITHOUT
 * regenerating `patchfree.stencils` (via gen_stencils.sh, which requires clang)
 * makes the build fail loud (source-CRC mismatch), so the committed bytes can
 * never drift out of sync with this source.
 *
 * Reproduce (see stencils/x86_64/gen_stencils.sh):
 *   clang -O2 -fno-pic -fno-plt -fcf-protection=none -fno-stack-protector \
 *         -fomit-frame-pointer -fno-asynchronous-unwind-tables \
 *         -ffunction-sections -c patchfree.c -o patchfree.o
 *
 * Wrapping (unsigned) arithmetic is used for add/sub/mul so the compiled body
 * matches the op's modular-2^32 semantics AND so clang may not assume signed
 * overflow is UB. Comparisons return 0/1 in EAX.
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
 * MUST leave the x86 overflow flag (OF) reflecting the SIGNED overflow of the
 * operation so the CNP emitter can append a `jo` (jump-on-overflow) to the bail
 * trampoline. Plain C `add` is compiled by clang to `lea` (which sets NO
 * flags), so we pin a real flag-setting `addl`/`subl`/`imull` via inline asm.
 * `sub`/ `imul` already set OF, but we keep all three uniform (single
 * flag-setting op, result in the in/out operand) so the emitted body always
 * ends with OF valid.
 */
i32 boajit_add_i32_ovf(i32 a, i32 b) {
    __asm__("addl %1, %0" : "+r"(a) : "r"(b) : "cc");
    return a;
}
i32 boajit_sub_i32_ovf(i32 a, i32 b) {
    __asm__("subl %1, %0" : "+r"(a) : "r"(b) : "cc");
    return a;
}
i32 boajit_mul_i32_ovf(i32 a, i32 b) {
    __asm__("imull %1, %0" : "+r"(a) : "r"(b) : "cc");
    return a;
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
 * i32 bitwise operators (JS `& | ^ << >> >>>`, M1a-2). Each reads EDI (`a`) and
 * ESI (`b`) and returns EAX (i32) — except `ushr`, whose result is an UNSIGNED
 * 32-bit value that can exceed i32::MAX, so it returns a double in XMM0 (Option
 * A; every value in [0, 2^32) is exact in f64). Shifts mask the count with
 * BOAJIT_SHIFT_COUNT_MASK BEFORE shifting (JS `count & 0x1f`; also avoids C
 * UB).
 * `>>` is an arithmetic (sign-extending) shift on the signed `a`; `>>>` is a
 * logical (zero-filling) shift on `a` reinterpreted as unsigned.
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
 * SysV passes the first two doubles in XMM0 (`a`) and XMM1 (`b`) and returns a
 * double in XMM0 — exactly the registers the CNP emitter threads f64 values
 * through. clang lowers each to a single SSE arithmetic instruction that reads
 * XMM0/XMM1 and leaves the result in XMM0, then a RET. No immediate holes.
 *
 * There is deliberately NO `boajit_mod_f64`: JS `%` (fmod: sign-of-dividend,
 * 5%0=NaN) has no single x86 instruction, so the CNP backend reports it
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
 * i32 -> f64 conversion (exact; every i32 is representable). SysV passes the
 * integer arg in EDI and returns the double in XMM0: clang emits a single
 * `cvtsi2sd xmm0, edi` then RET. This is the ONLY numeric-conversion stencil
 * committed for M1d-4 (Decision C); f64->i32 conversions remain unsupported
 * (clean deopt) until a later milestone.
 */
f64 boajit_i32_to_f64(i32 a) {
    return (f64)a;
}

/*
 * f64 comparisons (JS relational/equality numeric fast path). Operands arrive
 * in XMM0/XMM1; the boolean 0/1 result is returned in EAX. IEEE semantics:
 * every ordered predicate is false when either operand is NaN, and `!=` is true
 * for NaN — clang emits the correct unordered-aware SSE compare + setcc.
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
