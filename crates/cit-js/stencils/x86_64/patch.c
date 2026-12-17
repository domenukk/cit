/*
 * boajit — Tier-1 copy-and-patch IMMEDIATE-HOLE stencils, x86-64 (SysV ABI).
 *
 * SSOT for the machine-code BODY of each op whose lowering embeds a patched
 * immediate (M1b-2). Unlike the patch-free stencils in `patchfree.c`, each of
 * these carries exactly one relocation HOLE that the CNP backend patches at
 * publish time (see `src/jit/backend/patch.rs::apply_fixups`).
 *
 * Register convention matches the emitter's composition model: a constant
 * materializes its value into the op's result register (EAX for i32, XMM0 for
 * f64 — the SysV return registers), so the emitter can thread it onward exactly
 * like a patch-free op's result. The immediate itself is modelled as a
 * reference to the external symbol `boajit_hole`, which clang lowers to a
 * single immediate-materialization instruction with one relocation; that
 * relocation's offset/width is the stencil's declared hole (extracted offline
 * by gen_patch_stencils.sh and committed to patch.stencils).
 *
 *   const_i32:  clang -mcmodel=small  =>  `mov eax, imm32`   (R_X86_64_32,
 * 4-byte hole) const_f64:  clang -mcmodel=large  =>  `movabs rax, imm64; movq
 * xmm0, rax` (R_X86_64_64, 8-byte hole)
 *
 * HERMETIC PROVENANCE: this file is the human-authored source. The COMPILED
 * bytes + hole offsets are checked into `patch.stencils` with a provenance
 * record and per-op CRC32. `build.rs` verifies the committed manifest every
 * build (offline, std-only): each op's CRC32, RET invariants, that every hole
 * lands inside the body and reads as an all-zero (unpatched) slot, and that the
 * hole width matches the op's `.ops`-declared width. Editing this file WITHOUT
 * regenerating patch.stencils (via gen_patch_stencils.sh, which requires clang)
 * makes the build fail loud (source-CRC mismatch).
 *
 * Reproduce: see stencils/x86_64/gen_patch_stencils.sh.
 */

typedef int i32;
typedef unsigned long long u64;

/* The immediate hole: an external symbol clang materializes as a single
 * relocated immediate. Its address is never dereferenced — only its bit pattern
 * (the patched value) is used. */
extern unsigned char boajit_hole[];

/* const_i32: EAX <- imm32 (the low 32 bits of the patched value). */
i32 boajit_const_i32(void) {
    return (i32)(u64)boajit_hole;
}

/* const_f64: XMM0 <- bit-reinterpret(imm64). */
double boajit_const_f64(void) {
    u64 bits = (u64)boajit_hole;
    double d;
    __builtin_memcpy(&d, &bits, sizeof d);
    return d;
}
