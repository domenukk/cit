//! Zero-overhead W^X `DualVa` patchable hook/breakpoint sites (`nop5+nop3 <-> call rel32+nop3`
//! atomically via aligned `AtomicU64` on `x86_64`, `nop <-> bl imm26` via `AtomicU32` on `aarch64`).

use rust_alloc::vec::Vec;

use crate::chaining::{
    ChainError, AARCH64_IMM26_MASK, AARCH64_IMM26_MAX_WORDS, AARCH64_IMM26_MIN_WORDS,
};
use crate::ffi::SyncCoreOutcome;
use crate::qsbr::QsbrDomain;
use crate::reloc::RelocError;
use crate::slab::ExecutableSlabSlot;

#[cfg(target_arch = "x86_64")]
const X86_NOP_1: [u8; 1] = [0x90];
#[cfg(target_arch = "x86_64")]
const X86_NOP_2: [u8; 2] = [0x66, 0x90];
const X86_NOP_3: [u8; 3] = [0x0F, 0x1F, 0x00];
#[cfg(target_arch = "x86_64")]
const X86_NOP_4: [u8; 4] = [0x0F, 0x1F, 0x40, 0x00];
#[cfg(target_arch = "x86_64")]
const X86_NOP_5: [u8; 5] = [0x0F, 0x1F, 0x44, 0x00, 0x00];
#[cfg(target_arch = "x86_64")]
const X86_NOP_6: [u8; 6] = [0x66, 0x0F, 0x1F, 0x44, 0x00, 0x00];
#[cfg(target_arch = "x86_64")]
const X86_NOP_7: [u8; 7] = [0x0F, 0x1F, 0x80, 0x00, 0x00, 0x00, 0x00];
const X86_CALL_REL32_OPCODE: u8 = 0xE8;
const X86_HOOK_INACTIVE_BYTES: [u8; 8] = [0x0F, 0x1F, 0x44, 0x00, 0x00, 0x0F, 0x1F, 0x00];
const AARCH64_NOP_WORD: u32 = 0xD503_201F;
const AARCH64_BL_OPCODE: u32 = 0x9400_0000;

/// Maximum emitted byte length of [`emit_patchable_hook_site`] on the active host architecture
/// (`15` on `x86_64`, `4` on `aarch64`, `0` on unsupported architectures).
pub const PATCHABLE_HOOK_SITE_MAX_BYTES: usize = if cfg!(target_arch = "x86_64") {
    15
} else if cfg!(target_arch = "aarch64") {
    4
} else {
    0
};

/// Architecture encoding of a zero-overhead [`PatchableHookSite`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum HookSiteKind {
    /// `x86_64` 8-byte aligned `[call rel32 (5 B), nop3 (3 B)]` <-> `[nop5 (5 B), nop3 (3 B)]`.
    X86CallRel32Qword,
    /// `aarch64` 4-byte aligned `BL imm26` <-> `NOP`.
    Aarch64BlImm26,
}

impl HookSiteKind {
    /// Exact atomic patch word width in bytes (`8` on `x86_64`, `4` on `aarch64`).
    #[inline]
    #[must_use]
    pub const fn word_bytes(self) -> usize {
        match self {
            Self::X86CallRel32Qword => 8,
            Self::Aarch64BlImm26 => 4,
        }
    }
}

/// Descriptor returned by [`emit_patchable_hook_site`] for subsequent atomic toggling.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct PatchableHookSite {
    /// Byte offset inside the published slot to the naturally aligned atomic patch word.
    pub patch_offset: usize,
    /// Total bytes emitted into `buf` (including any alignment NOP prefix).
    pub len: usize,
    /// Host architecture patch format.
    pub kind: HookSiteKind,
}

/// Emits an inactive zero-overhead patchable hook site into `buf` (8-byte aligned `nop5 + nop3`
/// on `x86_64`, 4-byte aligned `NOP` on `aarch64`).
pub fn emit_patchable_hook_site(buf: &mut Vec<u8>) -> PatchableHookSite {
    #[cfg(target_arch = "x86_64")]
    {
        let start = buf.len();
        let pad = (8 - (start & 7)) & 7;
        let prefix: &[u8] = match pad {
            0 => &[],
            1 => &X86_NOP_1,
            2 => &X86_NOP_2,
            3 => &X86_NOP_3,
            4 => &X86_NOP_4,
            5 => &X86_NOP_5,
            6 => &X86_NOP_6,
            _ => &X86_NOP_7,
        };
        buf.extend_from_slice(prefix);
        let patch_offset = buf.len();
        buf.extend_from_slice(&X86_HOOK_INACTIVE_BYTES);
        PatchableHookSite {
            patch_offset,
            len: buf.len() - start,
            kind: HookSiteKind::X86CallRel32Qword,
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        let patch_offset = buf.len();
        buf.extend_from_slice(&AARCH64_NOP_WORD.to_le_bytes());
        PatchableHookSite { patch_offset, len: 4, kind: HookSiteKind::Aarch64BlImm26 }
    }
    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    {
        PatchableHookSite { patch_offset: buf.len(), len: 0, kind: HookSiteKind::X86CallRel32Qword }
    }
}

/// Computes the atomic patch word activating `site` to call `target_rx_addr`.
///
/// # Errors
/// Returns [`ChainError::UnalignedSite`] or [`ChainError::Reloc`] if alignment or reach fails.
pub fn encode_hook_site_enable(
    kind: HookSiteKind,
    site_rx_addr: usize,
    target_rx_addr: usize,
) -> Result<u64, ChainError> {
    match kind {
        HookSiteKind::X86CallRel32Qword => {
            if (site_rx_addr & 7) != 0 {
                return Err(ChainError::UnalignedSite {
                    site_addr: site_rx_addr,
                    target_addr: target_rx_addr,
                });
            }
            let next_ip = site_rx_addr.wrapping_add(5) as i128;
            let delta = (target_rx_addr as i128) - next_ip;
            let disp = i32::try_from(delta)
                .map_err(|_| RelocError::RangeOverflow { kind: "x86_64 hook call rel32", delta })?;
            let d = disp.to_le_bytes();
            let bytes = [
                X86_CALL_REL32_OPCODE,
                d[0],
                d[1],
                d[2],
                d[3],
                X86_NOP_3[0],
                X86_NOP_3[1],
                X86_NOP_3[2],
            ];
            Ok(u64::from_ne_bytes(bytes))
        }
        HookSiteKind::Aarch64BlImm26 => {
            if (site_rx_addr & 3) != 0 || (target_rx_addr & 3) != 0 {
                return Err(ChainError::UnalignedSite {
                    site_addr: site_rx_addr,
                    target_addr: target_rx_addr,
                });
            }
            let delta_bytes = (target_rx_addr as i128) - (site_rx_addr as i128);
            let delta_words = i32::try_from(delta_bytes >> 2).map_err(|_| {
                RelocError::RangeOverflow { kind: "aarch64 hook bl imm26", delta: delta_bytes }
            })?;
            if !(AARCH64_IMM26_MIN_WORDS..=AARCH64_IMM26_MAX_WORDS).contains(&delta_words) {
                return Err(RelocError::RangeOverflow {
                    kind: "aarch64 hook bl imm26",
                    delta: delta_bytes,
                }
                .into());
            }
            let word = AARCH64_BL_OPCODE | ((delta_words as u32) & AARCH64_IMM26_MASK);
            Ok(u64::from(word.to_le()))
        }
    }
}

/// Returns the inactive NOP patch word restoring `site` to a zero-overhead no-op.
#[inline]
#[must_use]
pub const fn encode_hook_site_disable(kind: HookSiteKind) -> u64 {
    match kind {
        HookSiteKind::X86CallRel32Qword => u64::from_ne_bytes(X86_HOOK_INACTIVE_BYTES),
        HookSiteKind::Aarch64BlImm26 => AARCH64_NOP_WORD.to_le() as u64,
    }
}

/// Atomically enables `site` inside `slot` to invoke `target_rx_addr` (`DualVa` W^X safe).
///
/// # Errors
/// Returns [`ChainError`] if `site` is out of bounds, misaligned, out of range, or on single-VA slabs.
pub fn enable_hook_site(
    slot: &ExecutableSlabSlot,
    site: PatchableHookSite,
    target_rx_addr: usize,
    qsbr: Option<&QsbrDomain>,
) -> Result<SyncCoreOutcome, ChainError> {
    let site_rx = slot.as_ptr().addr().wrapping_add(site.patch_offset);
    let word_le = encode_hook_site_enable(site.kind, site_rx, target_rx_addr)?;
    slot.patch_hook_word_atomic(site.patch_offset, site.kind, word_le, qsbr)
}

/// Atomically disables `site` inside `slot`, restoring the inactive NOP sequence (`DualVa` W^X safe).
///
/// # Errors
/// Returns [`ChainError`] if `site` is out of bounds, misaligned, or on single-VA slabs.
pub fn disable_hook_site(
    slot: &ExecutableSlabSlot,
    site: PatchableHookSite,
    qsbr: Option<&QsbrDomain>,
) -> Result<SyncCoreOutcome, ChainError> {
    let word_le = encode_hook_site_disable(site.kind);
    slot.patch_hook_word_atomic(site.patch_offset, site.kind, word_le, qsbr)
}

#[cfg(all(test, feature = "std", not(miri), target_arch = "x86_64"))]
mod tests {
    use super::*;
    use crate::slab::JitPageArena;
    use std::sync::atomic::{AtomicUsize, Ordering};

    static HOOK_HITS: AtomicUsize = AtomicUsize::new(0);

    extern "C" fn test_probe_fn() {
        HOOK_HITS.fetch_add(1, Ordering::Relaxed);
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn x86_hook_site_toggles_inactive_active_inactive() {
        HOOK_HITS.store(0, Ordering::Relaxed);
        let arena = JitPageArena::new();
        // Trampoline inside the same arena guarantees `call rel32` reach regardless of ASLR.
        let mut stub = vec![0x48_u8, 0xB8]; // mov rax, imm64
        stub.extend_from_slice(&((test_probe_fn as *const ()).addr() as u64).to_le_bytes());
        stub.extend_from_slice(&[0xFF, 0xE0]); // jmp rax
        let stub_slot = arena.alloc_exec(&stub).expect("alloc hook stub");

        // Maintain 16-byte stack alignment before `call` inside the patched site.
        let mut code = vec![0x48_u8, 0x83, 0xEC, 0x08]; // sub rsp, 8
        let site = emit_patchable_hook_site(&mut code);
        assert_eq!(site.patch_offset & 7, 0);
        assert_eq!(code.len(), site.patch_offset + 8);
        code.extend_from_slice(&[0x48, 0x83, 0xC4, 0x08, 0xC3]); // add rsp, 8; ret
        let slot = arena.alloc_exec(&code).expect("alloc hook slot");
        // SAFETY: `slot` maintains SysV stack alignment, holds a valid patchable site, and returns.
        let f: extern "C" fn() = unsafe { std::mem::transmute(slot.as_ptr()) };

        f();
        assert_eq!(HOOK_HITS.load(Ordering::Relaxed), 0);

        enable_hook_site(&slot, site, stub_slot.as_ptr().addr(), None).expect("enable hook");
        f();
        assert_eq!(HOOK_HITS.load(Ordering::Relaxed), 1);

        disable_hook_site(&slot, site, None).expect("disable hook");
        f();
        assert_eq!(HOOK_HITS.load(Ordering::Relaxed), 1);
    }

    #[cfg(all(target_os = "linux", target_env = "gnu", target_arch = "x86_64"))]
    mod multi_thread_xmc_tests {
        use std::sync::atomic::{AtomicBool, AtomicU64, AtomicU8, Ordering};
        use std::sync::{Arc, Barrier};

        use super::*;
        use rust_alloc::vec::Vec;

        use crate::chaining::{xmc_int3, WxPatchMode};
        use crate::ffi;

        static STRESS_HITS_A: AtomicU64 = AtomicU64::new(0);
        static STRESS_HITS_B: AtomicU64 = AtomicU64::new(0);
        static TRAP_PROBE_A: AtomicU64 = AtomicU64::new(0);
        static TRAP_PROBE_B: AtomicU64 = AtomicU64::new(0);
        static LATE_TRAP_PROBE_A: AtomicU64 = AtomicU64::new(0);
        static PRE_LOOKUP_ENTERED: AtomicBool = AtomicBool::new(false);
        static PRE_LOOKUP_RELEASE: AtomicBool = AtomicBool::new(false);

        extern "C" fn late_trap_probe_a() {
            LATE_TRAP_PROBE_A.fetch_add(1, Ordering::Relaxed);
        }

        fn pre_lookup_pause_hook() {
            PRE_LOOKUP_ENTERED.store(true, Ordering::Release);
            while !PRE_LOOKUP_RELEASE.load(Ordering::Acquire) {
                core::hint::spin_loop();
            }
        }

        #[test]
        fn x86_int3_late_trap_after_slot_release_rewinds_and_executes_new_target() {
            xmc_int3::ensure_sigtrap_handler_available().expect("install sigtrap handler");
            LATE_TRAP_PROBE_A.store(0, Ordering::Relaxed);
            PRE_LOOKUP_ENTERED.store(false, Ordering::Release);
            PRE_LOOKUP_RELEASE.store(false, Ordering::Release);

            let page = DualVaTestPage::new();
            let site_off = 16_usize;
            let site_rx = page.rx.addr() + site_off;
            let stub_a_off = 64_usize;
            let rx_slot =
                xmc_int3::register_xmc_rx_range(page.rx.addr(), page.rx.addr() + page.len)
                    .expect("register live rx range");
            // Write stub calling `late_trap_probe_a`, inactive `nop5; nop3`, and wrapper frame.
            let mut stub = [0_u8; 12];
            stub[0] = 0x48;
            stub[1] = 0xB8;
            stub[2..10]
                .copy_from_slice(&((late_trap_probe_a as *const ()).addr() as u64).to_le_bytes());
            stub[10] = 0xFF;
            stub[11] = 0xE0;
            let inactive = encode_hook_site_disable(HookSiteKind::X86CallRel32Qword);
            let call_a = encode_hook_site_enable(
                HookSiteKind::X86CallRel32Qword,
                site_rx,
                page.rx.addr() + stub_a_off,
            )
            .expect("encode call_a");
            // SAFETY: writes valid x86_64 code wholly within `page.rw`.
            unsafe {
                let dst = page.rw.cast::<u8>();
                dst.add(0).write_bytes(0x90, site_off);
                core::ptr::copy_nonoverlapping([0x48_u8, 0x83, 0xEC, 0x08].as_ptr(), dst, 4);
                core::ptr::copy_nonoverlapping(
                    inactive.to_le_bytes().as_ptr(),
                    dst.add(site_off),
                    8,
                );
                core::ptr::copy_nonoverlapping(
                    [0x48_u8, 0x83, 0xC4, 0x08, 0xC3].as_ptr(),
                    dst.add(site_off + 8),
                    5,
                );
                core::ptr::copy_nonoverlapping(stub.as_ptr(), dst.add(stub_a_off), stub.len());
                ffi::flush_icache_dual_va(dst.cast_const(), page.rx.cast::<u8>().cast_const(), 128);
            }
            xmc_int3::set_pre_lookup_hook_for_test(site_rx, Some(pre_lookup_pause_hook));
            let rewound0 = xmc_int3::xmc_traps_rewound_count();
            let f_addr = page.rx.addr();
            // SAFETY: `page.rw + site_off` points to 8 writable bytes inside `page.rw`.
            let bytes: &[AtomicU8; 8] =
                unsafe { &*page.rw.cast::<u8>().add(site_off).cast::<[AtomicU8; 8]>() };

            let mut reader = None;
            let mut step = 0_usize;
            xmc_int3::run_x86_xmc_protocol(
                bytes,
                site_rx,
                inactive,
                call_a,
                |len| {
                    // SAFETY: `[site_off, site_off + len)` lies inside both views.
                    unsafe {
                        ffi::flush_icache_dual_va(
                            page.rw.cast::<u8>().add(site_off).cast_const(),
                            page.rx.cast::<u8>().add(site_off).cast_const(),
                            len,
                        );
                    }
                },
                || {
                    step += 1;
                    // SAFETY: `None` requests only cross-thread core serialization.
                    let out = unsafe { ffi::sync_core_all_threads(None) };
                    if step == 1 {
                        reader = Some(std::thread::spawn(move || {
                            // SAFETY: `f_addr` points to our live `DualVaTestPage` entry.
                            let f: extern "C" fn() = unsafe { std::mem::transmute(f_addr) };
                            f();
                        }));
                        // Wait until reader is inside `SIGTRAP` strictly BEFORE `IN_HANDLER_COUNT++`.
                        while !PRE_LOOKUP_ENTERED.load(Ordering::Acquire) {
                            core::hint::spin_loop();
                        }
                    }
                    out
                },
            )
            .expect("xmc transition finishes while reader is paused pre-lookup");

            // Slot is now cleared completely while reader still has not looked up `site_rx`.
            assert_eq!(xmc_int3::lookup_active_xmc_site(site_rx), None);
            PRE_LOOKUP_RELEASE.store(true, Ordering::Release);
            reader.expect("reader spawned").join().expect("reader completed without crash");
            xmc_int3::set_pre_lookup_hook_for_test(0, None);
            xmc_int3::unregister_xmc_rx_range(rx_slot);

            assert!(xmc_int3::xmc_traps_rewound_count() > rewound0);
            assert_eq!(LATE_TRAP_PROBE_A.load(Ordering::Relaxed), 1);
        }

        extern "C" fn stress_probe_a() {
            STRESS_HITS_A.fetch_add(1, Ordering::Relaxed);
        }

        extern "C" fn stress_probe_b() {
            STRESS_HITS_B.fetch_add(1, Ordering::Relaxed);
        }

        extern "C" fn trap_probe_a() {
            TRAP_PROBE_A.fetch_add(1, Ordering::Relaxed);
        }

        extern "C" fn trap_probe_b() {
            TRAP_PROBE_B.fetch_add(1, Ordering::Relaxed);
        }

        fn emit_abs_jmp_stub(arena: &JitPageArena, target: extern "C" fn()) -> ExecutableSlabSlot {
            let mut stub = vec![0x48_u8, 0xB8]; // mov rax, imm64
            stub.extend_from_slice(&((target as *const ()).addr() as u64).to_le_bytes());
            stub.extend_from_slice(&[0xFF, 0xE0]); // jmp rax
            arena.alloc_exec(&stub).expect("alloc abs jmp stub")
        }

        struct DualVaTestPage {
            rx: *mut std::os::raw::c_void,
            rw: *mut std::os::raw::c_void,
            len: usize,
        }

        impl DualVaTestPage {
            fn new() -> Self {
                let len = ffi::page_size();
                // SAFETY: allocates an anonymous dual-VA W^X test page (`RX` disjoint from `RW`).
                unsafe {
                    let fd = ffi::create_anon_fd(c"cit-xmc-test".as_ptr());
                    assert!(fd >= 0);
                    assert_eq!(ffi::ftruncate(fd, len as ffi::OffT), 0);
                    let rx = ffi::mmap(
                        core::ptr::null_mut(),
                        len,
                        ffi::PROT_READ | ffi::PROT_EXEC,
                        ffi::MAP_SHARED,
                        fd,
                        0,
                    );
                    let rw = ffi::mmap(
                        core::ptr::null_mut(),
                        len,
                        ffi::PROT_READ | ffi::PROT_WRITE,
                        ffi::MAP_SHARED,
                        fd,
                        0,
                    );
                    assert_eq!(ffi::close(fd), 0);
                    assert_ne!(rx, ffi::MAP_FAILED);
                    assert_ne!(rw, ffi::MAP_FAILED);
                    Self { rx, rw, len }
                }
            }
        }

        impl Drop for DualVaTestPage {
            fn drop(&mut self) {
                // SAFETY: `rx` and `rw` are owned mappings of length `self.len`.
                unsafe {
                    assert_eq!(ffi::munmap(self.rw, self.len), 0);
                    assert_eq!(ffi::munmap(self.rx, self.len), 0);
                }
            }
        }

        fn init_trap_test_page(page: &DualVaTestPage, site_off: usize) -> (u64, u64, u64) {
            let site_rx = page.rx.addr() + site_off;
            let stub_a_off = 64_usize;
            let stub_b_off = 96_usize;
            let write_stub = |off: usize, target: extern "C" fn()| {
                let mut stub = [0_u8; 12];
                stub[0] = 0x48;
                stub[1] = 0xB8;
                stub[2..10].copy_from_slice(&((target as *const ()).addr() as u64).to_le_bytes());
                stub[10] = 0xFF;
                stub[11] = 0xE0;
                // SAFETY: `off + 12 <= page.len` inside our writable mapping.
                unsafe {
                    core::ptr::copy_nonoverlapping(
                        stub.as_ptr(),
                        page.rw.cast::<u8>().add(off),
                        stub.len(),
                    );
                }
            };
            write_stub(stub_a_off, trap_probe_a);
            write_stub(stub_b_off, trap_probe_b);

            let inactive = encode_hook_site_disable(HookSiteKind::X86CallRel32Qword);
            let call_a = encode_hook_site_enable(
                HookSiteKind::X86CallRel32Qword,
                site_rx,
                page.rx.addr() + stub_a_off,
            )
            .expect("encode call_a");
            let call_b = encode_hook_site_enable(
                HookSiteKind::X86CallRel32Qword,
                site_rx,
                page.rx.addr() + stub_b_off,
            )
            .expect("encode call_b");

            // Emit: `sub rsp, 8` (4 B) + 12 B NOPs (align site to offset 16) + 8 B site + `add rsp, 8; ret`.
            // SAFETY: writes valid x86_64 code wholly within `page.rw`.
            unsafe {
                let dst = page.rw.cast::<u8>();
                dst.add(0).write_bytes(0x90, site_off);
                core::ptr::copy_nonoverlapping([0x48_u8, 0x83, 0xEC, 0x08].as_ptr(), dst, 4);
                core::ptr::copy_nonoverlapping(
                    inactive.to_le_bytes().as_ptr(),
                    dst.add(site_off),
                    8,
                );
                core::ptr::copy_nonoverlapping(
                    [0x48_u8, 0x83, 0xC4, 0x08, 0xC3].as_ptr(),
                    dst.add(site_off + 8),
                    5,
                );
                ffi::flush_icache_dual_va(dst.cast_const(), page.rx.cast::<u8>().cast_const(), 128);
            }
            (inactive, call_a, call_b)
        }

        #[test]
        fn x86_int3_sigtrap_handles_real_skip_and_emulate_call_deterministically() {
            xmc_int3::ensure_sigtrap_handler_available().expect("install sigtrap handler");
            TRAP_PROBE_A.store(0, Ordering::Relaxed);
            TRAP_PROBE_B.store(0, Ordering::Relaxed);
            let page = DualVaTestPage::new();
            let site_off = 16_usize;
            let site_rx = page.rx.addr() + site_off;
            let (inactive, call_a, call_b) = init_trap_test_page(&page, site_off);
            let f_addr = page.rx.addr();
            // SAFETY: `page.rw + site_off` points to 8 writable bytes inside `page.rw`.
            let bytes: &[AtomicU8; 8] =
                unsafe { &*page.rw.cast::<u8>().add(site_off).cast::<[AtomicU8; 8]>() };

            let run_with_int3_trap = |old_w: u64, new_w: u64| {
                let int3_live = Arc::new(Barrier::new(2));
                let trap_done = Arc::new(Barrier::new(2));
                let b1 = Arc::clone(&int3_live);
                let b2 = Arc::clone(&trap_done);
                let reader = std::thread::spawn(move || {
                    b1.wait();
                    // SAFETY: `f_addr` points to our live `DualVaTestPage` entry.
                    let f: extern "C" fn() = unsafe { std::mem::transmute(f_addr) };
                    f();
                    b2.wait();
                });
                let mut step = 0_usize;
                xmc_int3::run_x86_xmc_protocol(
                    bytes,
                    site_rx,
                    old_w,
                    new_w,
                    |len| {
                        // SAFETY: `[site_off, site_off + len)` lies inside both views.
                        unsafe {
                            ffi::flush_icache_dual_va(
                                page.rw.cast::<u8>().add(site_off).cast_const(),
                                page.rx.cast::<u8>().add(site_off).cast_const(),
                                len,
                            );
                        }
                    },
                    || {
                        step += 1;
                        // SAFETY: `None` requests only cross-thread core serialization.
                        let out = unsafe { ffi::sync_core_all_threads(None) };
                        if step == 1 {
                            int3_live.wait();
                            trap_done.wait();
                        }
                        out
                    },
                )
                .expect("xmc transition with live hardware INT3");
                reader.join().expect("reader thread");
            };

            let traps0 = xmc_int3::xmc_traps_handled_count();
            run_with_int3_trap(inactive, call_a);
            assert!(xmc_int3::xmc_traps_handled_count() > traps0);
            assert_eq!(TRAP_PROBE_A.load(Ordering::Relaxed), 0);
            assert_eq!(TRAP_PROBE_B.load(Ordering::Relaxed), 0);

            let traps1 = xmc_int3::xmc_traps_handled_count();
            run_with_int3_trap(call_a, call_b);
            assert!(xmc_int3::xmc_traps_handled_count() > traps1);
            assert_eq!(TRAP_PROBE_A.load(Ordering::Relaxed), 1);
            assert_eq!(TRAP_PROBE_B.load(Ordering::Relaxed), 0);

            // SAFETY: `f_addr` points to our live `DualVaTestPage` entry.
            let f: extern "C" fn() = unsafe { std::mem::transmute(f_addr) };
            f();
            assert_eq!(TRAP_PROBE_B.load(Ordering::Relaxed), 1);
            assert_eq!(xmc_int3::lookup_active_xmc_site(site_rx), None);
        }

        #[test]
        fn x86_hook_site_multi_thread_stress_uses_int3_xmc_and_membarrier() {
            const READER_THREADS: usize = 4;
            const WRITER_ITERS: usize = 60;
            const MIN_READER_CALLS: u64 = 500;

            STRESS_HITS_A.store(0, Ordering::Relaxed);
            STRESS_HITS_B.store(0, Ordering::Relaxed);

            let arena =
                JitPageArena::with_va_window_mode(4 * 1024 * 1024, WxPatchMode::PersistentRw)
                    .expect("alloc arena");
            let qsbr = QsbrDomain::new();
            arena.attach_qsbr(&qsbr);
            let stub_a = emit_abs_jmp_stub(&arena, stress_probe_a);
            let stub_b = emit_abs_jmp_stub(&arena, stress_probe_b);

            let mut code = vec![0x48_u8, 0x83, 0xEC, 0x08]; // sub rsp, 8
            let site = emit_patchable_hook_site(&mut code);
            code.extend_from_slice(&[0x48, 0x83, 0xC4, 0x08, 0xC3]); // add rsp, 8; ret
            let slot = arena.alloc_exec(&code).expect("alloc hook slot");

            let stop = Arc::new(AtomicBool::new(false));
            let start = Arc::new(Barrier::new(READER_THREADS + 1));
            let mut handles = Vec::with_capacity(READER_THREADS);
            for _ in 0..READER_THREADS {
                let s = slot.clone();
                let q = qsbr.clone();
                let st = Arc::clone(&stop);
                let b = Arc::clone(&start);
                handles.push(std::thread::spawn(move || {
                    let _worker = q.register_worker();
                    b.wait();
                    // SAFETY: `s` remains live RX and keeps stack alignment while toggling.
                    let f: extern "C" fn() = unsafe { std::mem::transmute(s.as_ptr()) };
                    let mut calls = 0_u64;
                    while !st.load(Ordering::Acquire) || calls < MIN_READER_CALLS {
                        f();
                        calls += 1;
                    }
                    calls
                }));
            }

            start.wait();
            let mb_before = ffi::membarrier_sync_core_count();
            for _ in 0..WRITER_ITERS {
                let out_a = enable_hook_site(&slot, site, stub_a.as_ptr().addr(), Some(&qsbr))
                    .expect("enable A");
                let out_b = enable_hook_site(&slot, site, stub_b.as_ptr().addr(), Some(&qsbr))
                    .expect("retarget B");
                let out_off = disable_hook_site(&slot, site, Some(&qsbr)).expect("disable");
                assert_eq!(out_a, SyncCoreOutcome::Membarrier);
                assert_eq!(out_b, SyncCoreOutcome::Membarrier);
                assert_eq!(out_off, SyncCoreOutcome::Membarrier);
            }
            let mb_delta = ffi::membarrier_sync_core_count() - mb_before;
            stop.store(true, Ordering::Release);

            let total_calls: u64 = handles.into_iter().map(|h| h.join().expect("reader")).sum();
            assert!(total_calls >= MIN_READER_CALLS * (READER_THREADS as u64));
            assert!(
                mb_delta >= (WRITER_ITERS as u64) * 3 * 3,
                "expected 3 membarrier barriers per INT3 XMC patch, got {mb_delta}"
            );
            let site_rx = slot.as_ptr().addr() + site.patch_offset;
            assert_eq!(xmc_int3::lookup_active_xmc_site(site_rx), None);
        }
    }
}
