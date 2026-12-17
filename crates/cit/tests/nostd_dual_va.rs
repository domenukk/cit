//! Behavioral end-to-end verification of `cit`'s `#![no_std]` + `alloc` [`cit::BareMetalDualVaOps`]
//! dual-VA W^X backend: 64-byte sub-page slot packing and live atomic direct branch chaining
//! (`cargo test -p cit --no-default-features --test nostd_dual_va`).

#[cfg(all(
    not(feature = "std"),
    any(target_os = "linux", target_os = "android"),
    any(target_arch = "x86_64", target_arch = "aarch64")
))]
mod dual_va_nostd {
    use std::ffi::c_void;
    use std::ptr;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::{Mutex as StdMutex, OnceLock as StdOnceLock};

    use cit::{
        emit_patchable_direct_jump, patch_branches_batched, patchable_direct_jump_len,
        register_bare_metal_exec_ops, BareMetalDualVaOps, BareMetalExecOps, BranchPatchKind,
        DirectChainEdge, FunctionKind, JitPageArena, PageProt, PendingBranchPatch,
        ReverseChainList, WxPatchMode,
    };

    const MAP_SHARED: i32 = 0x01;
    const MAP_FAILED: *mut c_void = usize::MAX as *mut c_void;
    const SC_PAGESIZE: i32 = 30;

    #[cfg(target_arch = "x86_64")]
    const SYS_MEMFD_CREATE: isize = 319;
    #[cfg(target_arch = "aarch64")]
    const SYS_MEMFD_CREATE: isize = 279;

    unsafe extern "C" {
        fn mmap(
            addr: *mut c_void,
            length: usize,
            prot: i32,
            flags: i32,
            fd: i32,
            offset: isize,
        ) -> *mut c_void;
        fn mprotect(addr: *mut c_void, len: usize, prot: i32) -> i32;
        fn munmap(addr: *mut c_void, len: usize) -> i32;
        fn sysconf(name: i32) -> isize;
        fn syscall(num: isize, ...) -> isize;
        fn ftruncate(fd: i32, length: i64) -> i32;
        fn close(fd: i32) -> i32;
    }

    struct Region {
        base: usize,
        len: usize,
        fd: i32,
    }

    static REGIONS: StdOnceLock<StdMutex<Vec<Region>>> = StdOnceLock::new();
    static ALIAS_ALLOCS: AtomicUsize = AtomicUsize::new(0);
    static ALIAS_FREES: AtomicUsize = AtomicUsize::new(0);

    fn page_size() -> usize {
        // SAFETY: `sysconf(_SC_PAGESIZE)` is a thread-safe POSIX query.
        let rc = unsafe { sysconf(SC_PAGESIZE) };
        if rc > 0 {
            rc as usize
        } else {
            4096
        }
    }

    unsafe fn dual_alloc_pages(len: usize, prot: PageProt) -> *mut c_void {
        // SAFETY: Creates an anonymous memfd of `len` bytes and maps it `MAP_SHARED`.
        unsafe {
            let fd = syscall(SYS_MEMFD_CREATE, c"cit-nostd-dual".as_ptr(), 0usize) as i32;
            if fd < 0 {
                return ptr::null_mut();
            }
            if ftruncate(fd, len as i64) != 0 {
                let _ = close(fd);
                return ptr::null_mut();
            }
            let base = mmap(ptr::null_mut(), len, prot.to_posix_bits(), MAP_SHARED, fd, 0);
            if base == MAP_FAILED {
                let _ = close(fd);
                return ptr::null_mut();
            }
            REGIONS
                .get_or_init(|| StdMutex::new(Vec::new()))
                .lock()
                .expect("regions")
                .push(Region { base: base.addr(), len, fd });
            base
        }
    }

    unsafe fn dual_protect_pages(ptr: *mut c_void, len: usize, prot: PageProt) -> i32 {
        // SAFETY: Caller passes page-aligned sub-range of a live mapping.
        unsafe { mprotect(ptr, len, prot.to_posix_bits()) }
    }

    unsafe fn dual_free_pages(ptr: *mut c_void, len: usize) -> i32 {
        if let Some(reg) = REGIONS.get() {
            let mut guard = reg.lock().expect("regions");
            if let Some(pos) = guard.iter().position(|r| r.base == ptr.addr() && r.len == len) {
                let r = guard.swap_remove(pos);
                drop(guard);
                // SAFETY: `r.fd` is exclusively owned by this primary allocation.
                unsafe {
                    let _ = close(r.fd);
                }
            }
        }
        // SAFETY: Caller passes owned mapping from `dual_alloc_pages`.
        unsafe { munmap(ptr, len) }
    }

    unsafe fn dual_alloc_rw_alias(rx_ptr: *mut c_void, len: usize, prot: PageProt) -> *mut c_void {
        if prot.is_executable() {
            return ptr::null_mut();
        }
        let rx_addr = rx_ptr.addr();
        let found = REGIONS.get().and_then(|reg| {
            let guard = reg.lock().expect("regions");
            guard
                .iter()
                .find(|r| {
                    rx_addr >= r.base && rx_addr.saturating_add(len) <= r.base.saturating_add(r.len)
                })
                .map(|r| (r.fd, (rx_addr - r.base) as isize))
        });
        let Some((fd, off)) = found else {
            return ptr::null_mut();
        };
        // SAFETY: Maps a disjoint `MAP_SHARED` non-executable alias over `fd` at `off`.
        let rw = unsafe { mmap(ptr::null_mut(), len, prot.to_posix_bits(), MAP_SHARED, fd, off) };
        if rw == MAP_FAILED {
            return ptr::null_mut();
        }
        ALIAS_ALLOCS.fetch_add(1, Ordering::Relaxed);
        rw
    }

    unsafe fn dual_free_rw_alias(rw_ptr: *mut c_void, len: usize) -> i32 {
        ALIAS_FREES.fetch_add(1, Ordering::Relaxed);
        // SAFETY: `rw_ptr` is an owned alias mapping from `dual_alloc_rw_alias`.
        unsafe { munmap(rw_ptr, len) }
    }

    const fn single_thread_sync_core() -> bool {
        false
    }

    const fn single_thread_tag() -> u64 {
        1
    }

    const fn is_single_threaded() -> bool {
        true
    }

    static DUAL_VA_OPS: BareMetalExecOps =
        BareMetalExecOps::minimal(page_size, dual_alloc_pages, dual_protect_pages, dual_free_pages)
            .with_dual_va(BareMetalDualVaOps {
                alloc_rw_alias: dual_alloc_rw_alias,
                free_rw_alias: dual_free_rw_alias,
            })
            .with_smp_hooks(single_thread_sync_core, single_thread_tag, is_single_threaded);

    #[cfg(target_arch = "x86_64")]
    const RET_11: &[u8] = &[0xb8, 11, 0, 0, 0, 0xc3];
    #[cfg(target_arch = "aarch64")]
    const RET_11: &[u8] = &[0x60, 0x01, 0x80, 0x52, 0xc0, 0x03, 0x5f, 0xd6];

    #[cfg(target_arch = "x86_64")]
    const RET_29: &[u8] = &[0xb8, 29, 0, 0, 0, 0xc3];
    #[cfg(target_arch = "aarch64")]
    const RET_29: &[u8] = &[0xa0, 0x03, 0x80, 0x52, 0xc0, 0x03, 0x5f, 0xd6];

    #[test]
    fn dual_va_nostd_packs_64b_subpage_slots_and_patches_live_branches() {
        // SAFETY: `DUAL_VA_OPS` provides page-aligned memfd-backed dual-VA W^X views.
        unsafe { register_bare_metal_exec_ops(&DUAL_VA_OPS) }.expect("register dual-va ops");

        {
            let arena = JitPageArena::with_va_window_mode(1024 * 1024, WxPatchMode::PersistentRw)
                .expect("va window");
            // 256 small stubs (256 * 64B = 16 KiB) must pack into a SINGLE 64 KiB slab!
            let mut packed = Vec::with_capacity(256);
            for _ in 0..256 {
                let s = arena.alloc_exec(RET_11).expect("sub-page 64B slot");
                assert_eq!(s.footprint_bytes(), 64);
                packed.push(s);
            }
            assert_eq!(arena.total_slab_allocations(), 1, "256 x 64B stubs must fit in 1 slab");

            // Live atomic direct branch chaining + ReverseChainList unchain!
            let target_a = arena.alloc_exec(RET_11).expect("target a");
            let target_b = arena.alloc_exec(RET_29).expect("target b");
            let mut patch_off = 0usize;
            let mut patch_kind = BranchPatchKind::X86Rel32;
            let caller = arena
                .alloc_exec_with(64, FunctionKind::JitEntry, |buf, rx| {
                    let jmp_len =
                        patchable_direct_jump_len(rx.addr()).expect("direct jump supported");
                    let site = emit_patchable_direct_jump(
                        &mut buf[..jmp_len],
                        rx.addr(),
                        target_a.as_ptr().addr(),
                    )
                    .expect("emit direct jump");
                    patch_off = site.patch_offset;
                    patch_kind = site.kind;
                })
                .expect("caller slot");

            // SAFETY: `caller` jumps directly to `target_a` returning 11.
            let f: extern "C" fn() -> i32 = unsafe { core::mem::transmute(caller.as_ptr()) };
            assert_eq!(f(), 11);

            let chains: ReverseChainList<u64> = ReverseChainList::new();
            chains.register_direct_edge(
                1,
                DirectChainEdge {
                    source_slot: caller.clone(),
                    patch_offset: patch_off,
                    kind: patch_kind,
                    fallback_rx_addr: target_a.as_ptr().addr(),
                },
            );
            patch_branches_batched(&[PendingBranchPatch {
                source_slot: caller.clone(),
                patch_offset: patch_off,
                kind: patch_kind,
                target_rx_addr: target_b.as_ptr().addr(),
            }])
            .expect("patch branch to target_b");
            assert_eq!(f(), 29);

            let report = chains.unchain_target(&1).expect("unchain back to target_a");
            assert_eq!(report.direct_unchained, 1);
            assert_eq!(f(), 11);
        }

        assert!(ALIAS_ALLOCS.load(Ordering::Relaxed) >= 1);
        assert_eq!(
            ALIAS_ALLOCS.load(Ordering::Relaxed),
            ALIAS_FREES.load(Ordering::Relaxed),
            "every dual-VA RW alias must be freed cleanly via free_rw_alias"
        );
    }
}
