/*
 * boajit — Tier-1 copy-and-patch IMMEDIATE-HOLE stencils, AArch64 (AAPCS64
 * ABI).
 *
 * SSOT for the machine-code BODY of each op whose lowering embeds a patched
 * immediate (M1d-5, mirror of x86_64/patch.c). Unlike the patch-free stencils
 * in `patchfree.c`, each of these materializes a constant via a sequence of
 * `MOVZ/MOVK` wide-move instructions, one relocation HOLE per 16-bit group that
 * the CNP backend patches at publish time (see
 * `src/jit/backend/patch.rs::patch_aarch64_movw`).
 *
 * Unlike x86-64 (one contiguous immediate slot), aarch64 has no single
 * instruction that loads a wide immediate: a 32-bit constant is TWO `MOVZ/MOVK`
 * groups and a 64-bit constant is FOUR. We therefore pin the exact wide-move
 * sequence via inline asm referencing the external symbol `boajit_hole` with
 * the
 * `:abs_gN[_nc]:` relocation modifiers, so clang emits precisely
 * `R_AARCH64_MOVW_UABS_G0..G3` relocations (one hole per group):
 *
 *   const_i32:  MOVZ w0,#:abs_g0_nc:h ; MOVK w0,#:abs_g1:h            (2
 * groups) const_f64:  MOVZ x,#:abs_g0_nc:h ; MOVK x,#:abs_g1_nc:h ; MOVK
 * x,#:abs_g2_nc:h ; MOVK x,#:abs_g3:h ; FMOV d0,x  (4 groups)
 *
 * The immediate hole is the external symbol `boajit_hole`, whose address is
 * never dereferenced — only its bit pattern (the patched value) is used. The
 * result materializes into the op's result register (w0 for i32, d0 for f64 —
 * the AAPCS64 return registers), so the emitter threads it onward exactly like
 * a patch-free op's result.
 *
 * HERMETIC PROVENANCE: this file is the human-authored source. The COMPILED
 * bytes + per-group hole offsets are checked into `patch.stencils` with a
 * provenance record and per-op CRC32. `build.rs` verifies the committed
 * manifest every build (offline, std-only): each op's CRC32, the aarch64 RET
 * invariant, that every MOVW hole lands inside the body with a zero `imm16`
 * field and an encoded `hw` shift-group matching its declared group, and that
 * the group count matches the op's `.ops`-declared byte width (2 groups = 4
 * bytes, 4 = 8). Editing this file WITHOUT regenerating patch.stencils (via
 * gen_patch_stencils.sh, which requires clang) makes the build fail loud.
 *
 * Reproduce: see stencils/aarch64/gen_patch_stencils.sh.
 */

typedef int i32;
typedef unsigned long u64;

/* The immediate hole: an external symbol clang materializes as a MOVZ/MOVK
 * sequence via the :abs_gN: relocation modifiers. Its address is never
 * dereferenced — only its bit pattern (the patched value) is used. */
extern unsigned char boajit_hole[];

/* const_i32: w0 <- imm32 via two MOVW groups (G0_NC, G1). */
i32 boajit_const_i32(void) {
    i32 r;
    __asm__("movz %w0, #:abs_g0_nc:boajit_hole\n\t"
            "movk %w0, #:abs_g1:boajit_hole"
            : "=r"(r));
    return r;
}

/* const_f64: d0 <- bit-reinterpret(imm64) via four MOVW groups then FMOV. */
double boajit_const_f64(void) {
    u64 bits;
    __asm__("movz %0, #:abs_g0_nc:boajit_hole\n\t"
            "movk %0, #:abs_g1_nc:boajit_hole\n\t"
            "movk %0, #:abs_g2_nc:boajit_hole\n\t"
            "movk %0, #:abs_g3:boajit_hole"
            : "=r"(bits));
    double d;
    __builtin_memcpy(&d, &bits, sizeof d);
    return d;
}
