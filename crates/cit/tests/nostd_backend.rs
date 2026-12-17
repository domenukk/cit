//! Behavioral end-to-end verification of `cit`'s `#![no_std]` + `alloc` [`cit::BareMetalExecOps`]
//! single-VA minimal backend (`cargo test -p cit --no-default-features --test nostd_backend`).

use cit::PageProt;

#[test]
fn page_prot_posix_bits_never_encode_rwx() {
    assert_eq!(PageProt::None.to_posix_bits(), 0x0);
    assert_eq!(PageProt::ReadOnly.to_posix_bits(), 0x1);
    assert_eq!(PageProt::ReadWrite.to_posix_bits(), 0x3);
    assert_eq!(PageProt::ReadExec.to_posix_bits(), 0x5);
    for prot in [PageProt::None, PageProt::ReadOnly, PageProt::ReadWrite, PageProt::ReadExec] {
        let bits = prot.to_posix_bits();
        assert_ne!(bits & (0x2 | 0x4), 0x2 | 0x4, "RWX must be unrepresentable");
        assert!(!(prot.is_writable() && prot.is_executable()));
    }
}

#[cfg(all(not(feature = "std"), unix, not(target_family = "wasm")))]
mod bare_metal_exec {
    use std::ffi::c_void;
    use std::fmt;
    use std::ptr;
    use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
    use std::sync::Arc;
    use std::time::{Duration, Instant};

    use cit::{
        default_arch_flush_icache, is_process_single_threaded, register_bare_metal_exec_ops,
        AllocError, AllocParams, BareMetalExecOps, CodePointerTable, CompileCache, ExecAllocator,
        FunctionKind, JitPageArena, MemfdExecAllocator, Mutex, OsError, PageProt, QsbrDomain,
        SyncCoreOutcome, TrapSiteRecord,
    };

    const MAP_PRIVATE: i32 = 0x02;
    #[cfg(any(target_os = "linux", target_os = "android"))]
    const MAP_ANONYMOUS: i32 = 0x20;
    #[cfg(not(any(target_os = "linux", target_os = "android")))]
    const MAP_ANONYMOUS: i32 = 0x1000;
    const MAP_FAILED: *mut c_void = usize::MAX as *mut c_void;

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
    }

    #[cfg(any(target_os = "linux", target_os = "android"))]
    const SC_PAGESIZE: i32 = 30;
    #[cfg(target_os = "macos")]
    const SC_PAGESIZE: i32 = 29;
    #[cfg(not(any(target_os = "linux", target_os = "android", target_os = "macos")))]
    const SC_PAGESIZE: i32 = 47;

    static ALLOC_COUNT: AtomicUsize = AtomicUsize::new(0);
    static FREE_COUNT: AtomicUsize = AtomicUsize::new(0);
    static PROTECT_COUNT: AtomicUsize = AtomicUsize::new(0);
    static DECOMMIT_COUNT: AtomicUsize = AtomicUsize::new(0);
    static FLUSH_COUNT: AtomicUsize = AtomicUsize::new(0);
    static INJECT_MISALIGNED: AtomicBool = AtomicBool::new(false);
    static MONO_TICK: AtomicU64 = AtomicU64::new(1_000);

    fn host_page_size() -> usize {
        // SAFETY: `sysconf(_SC_PAGESIZE)` is a standard read-only POSIX query.
        let rc = unsafe { sysconf(SC_PAGESIZE) };
        if rc > 0 {
            rc as usize
        } else {
            4096
        }
    }

    unsafe fn host_alloc_pages(len: usize, prot: PageProt) -> *mut c_void {
        if INJECT_MISALIGNED.load(Ordering::Acquire) {
            return ptr::without_provenance_mut(4097);
        }
        // SAFETY: Anonymous private mapping with strict W^X `prot.to_posix_bits()`.
        let ptr = unsafe {
            mmap(ptr::null_mut(), len, prot.to_posix_bits(), MAP_PRIVATE | MAP_ANONYMOUS, -1, 0)
        };
        if ptr == MAP_FAILED {
            return ptr::null_mut();
        }
        ALLOC_COUNT.fetch_add(1, Ordering::Relaxed);
        ptr
    }

    unsafe fn host_protect_pages(ptr: *mut c_void, len: usize, prot: PageProt) -> i32 {
        PROTECT_COUNT.fetch_add(1, Ordering::Relaxed);
        // SAFETY: Caller passes page-aligned owned range from `host_alloc_pages`.
        unsafe { mprotect(ptr, len, prot.to_posix_bits()) }
    }

    unsafe fn host_free_pages(ptr: *mut c_void, len: usize) -> i32 {
        if (ptr.addr() & (host_page_size() - 1)) != 0 {
            return 0;
        }
        FREE_COUNT.fetch_add(1, Ordering::Relaxed);
        // SAFETY: Caller passes owned range from `host_alloc_pages`.
        unsafe { munmap(ptr, len) }
    }

    unsafe fn host_decommit_pages(_ptr: *mut c_void, _len: usize) -> i32 {
        DECOMMIT_COUNT.fetch_add(1, Ordering::Relaxed);
        0
    }

    unsafe fn host_flush_icache(rw_ptr: *const u8, rx_ptr: *const u8, len: usize) {
        FLUSH_COUNT.fetch_add(1, Ordering::Relaxed);
        // SAFETY: Forwarded to `cit::default_arch_flush_icache` over live code views.
        unsafe { default_arch_flush_icache(rw_ptr, rx_ptr, len) };
    }

    fn host_sync_core() -> bool {
        true
    }

    fn host_monotonic_nanos() -> u64 {
        MONO_TICK.fetch_add(10_000, Ordering::Relaxed)
    }

    fn host_yield_now() {
        std::thread::yield_now();
    }

    fn host_thread_tag() -> u64 {
        1
    }

    fn host_is_single_threaded() -> bool {
        true
    }

    fn host_log_warn(_args: fmt::Arguments<'_>) {}

    fn bad_page_size() -> usize {
        3000
    }

    static BAD_OPS: BareMetalExecOps = BareMetalExecOps::minimal(
        bad_page_size,
        host_alloc_pages,
        host_protect_pages,
        host_free_pages,
    );

    static HOST_OPS: BareMetalExecOps = BareMetalExecOps::minimal(
        host_page_size,
        host_alloc_pages,
        host_protect_pages,
        host_free_pages,
    )
    .with_decommit_pages(host_decommit_pages)
    .with_flush_icache(host_flush_icache)
    .with_smp_hooks(host_sync_core, host_thread_tag, host_is_single_threaded)
    .with_timing(host_monotonic_nanos, host_yield_now)
    .with_log_warn(host_log_warn);

    #[cfg(target_arch = "x86_64")]
    const RET_42: &[u8] = &[0xb8, 0x2a, 0x00, 0x00, 0x00, 0xc3];
    #[cfg(target_arch = "aarch64")]
    const RET_42: &[u8] = &[0x40, 0x05, 0x80, 0x52, 0xc0, 0x03, 0x5f, 0xd6];

    #[cfg(target_arch = "x86_64")]
    const RET_1337: &[u8] = &[0xb8, 0x39, 0x05, 0x00, 0x00, 0xc3];
    #[cfg(target_arch = "aarch64")]
    const RET_1337: &[u8] = &[0x20, 0xa7, 0x80, 0x52, 0xc0, 0x03, 0x5f, 0xd6];

    fn verify_windowed_pc_map_and_qsbr() {
        let window_bytes = 512 * 1024;
        let arena = JitPageArena::with_va_window(window_bytes).expect("reserve VA window");
        let pc_map = arena.create_pc_map().expect("window has pc_map").expect("init pc_map");
        let slot = arena.alloc_exec(RET_1337).expect("alloc windowed slot");
        pc_map
            .insert_slot(
                slot.as_ptr().addr(),
                slot.len(),
                vec![TrapSiteRecord {
                    native_end_off: slot.len() as u32,
                    guest_pc: 0x1000,
                    pcode_sub_idx: 0,
                    insns_retired_in_passage: 1,
                    live_reg_flush_id: 0,
                }],
            )
            .expect("insert pc_map");
        let found = pc_map.lookup(slot.as_ptr().addr()).expect("lookup pc_map");
        assert_eq!(found.guest_pc, 0x1000);

        // SAFETY: `RET_1337` is valid machine code returning `1337` with C ABI.
        let func: extern "C" fn() -> i32 = unsafe { core::mem::transmute(slot.as_ptr()) };
        assert_eq!(func(), 1337);

        let decommits_before = DECOMMIT_COUNT.load(Ordering::Relaxed);
        let qsbr = QsbrDomain::new();
        let report = arena
            .code_cache_flush_timeout(vec![slot], &qsbr, Some(&pc_map), Duration::from_secs(1))
            .expect("qsbr flush");
        assert_eq!(report.slots_retired, 1);
        assert_eq!(report.live_slabs_after, 0);
        assert!(DECOMMIT_COUNT.load(Ordering::Relaxed) > decommits_before);
        assert!(pc_map.lookup(0).is_none());
    }

    #[test]
    fn bare_metal_nostd_end_to_end_wx_jit_execution() {
        let os_err = OsError::from_raw_os_error(-22);
        assert_eq!(os_err.raw_os_error(), Some(-22));
        let outcomes = [
            SyncCoreOutcome::Membarrier,
            SyncCoreOutcome::SingleWorkerSkip,
            SyncCoreOutcome::FallbackFence,
        ];
        assert_eq!(outcomes.len(), 3);

        assert!(
            !is_process_single_threaded(),
            "is_process_single_threaded must fail closed before ops registration"
        );
        let pre_arena = JitPageArena::new();
        assert!(matches!(pre_arena.alloc_exec(RET_42), Err(AllocError::Unsupported(_))));

        assert!(matches!(
            // SAFETY: Testing rejection of invalid `page_size` before any pages are allocated.
            unsafe { register_bare_metal_exec_ops(&BAD_OPS) },
            Err(AllocError::Unsupported(_))
        ));

        // SAFETY: `HOST_OPS` wraps POSIX page-aligned W^X mappings (`mmap`/`mprotect`/`munmap`).
        unsafe { register_bare_metal_exec_ops(&HOST_OPS) }.expect("register bare-metal ops");
        assert!(matches!(
            // SAFETY: Verifying second registration fails closed without overwriting `HOST_OPS`.
            unsafe { register_bare_metal_exec_ops(&HOST_OPS) },
            Err(AllocError::Unsupported(_))
        ));
        assert!(is_process_single_threaded());

        INJECT_MISALIGNED.store(true, Ordering::Release);
        let mis_arena = JitPageArena::new();
        assert!(matches!(mis_arena.alloc_exec(RET_42), Err(AllocError::Unsupported(_))));
        INJECT_MISALIGNED.store(false, Ordering::Release);

        let allocs_before = ALLOC_COUNT.load(Ordering::Relaxed);
        let frees_before = FREE_COUNT.load(Ordering::Relaxed);

        {
            let arena = JitPageArena::new();
            let slot = arena.alloc_exec(RET_42).expect("alloc W^X slab slot");
            assert_eq!(slot.kind(), FunctionKind::JitEntry);
            assert_eq!(slot.as_bytes(), RET_42);
            let verified = slot.resolve_verified().expect("CFI handle resolves");
            assert_eq!(verified, slot.as_ptr());
            assert!(slot.resolve_verified_typed(FunctionKind::IcHandler).is_none());

            // SAFETY: `RET_42` is valid machine code returning `42` with C ABI.
            let func: extern "C" fn() -> i32 = unsafe { core::mem::transmute(verified) };
            assert_eq!(func(), 42);
            assert!(FLUSH_COUNT.load(Ordering::Relaxed) >= 1);
            assert!(PROTECT_COUNT.load(Ordering::Relaxed) >= 2);
        }

        verify_windowed_pc_map_and_qsbr();

        {
            let cpt = Arc::new(Mutex::new(CodePointerTable::new(16)));
            let mut exec_alloc = MemfdExecAllocator::with_cpt(Arc::clone(&cpt));
            let mut buf =
                exec_alloc.alloc(RET_42.len(), &AllocParams::new()).expect("alloc CodeBuf");
            buf.as_mut_slice().copy_from_slice(RET_42);
            let handle = exec_alloc.finalize(buf).expect("finalize CodeBuf");
            let rx = cpt
                .lock()
                .get_code_ptr_typed(handle, FunctionKind::JitEntry)
                .expect("resolve CPT handle");
            // SAFETY: `RET_42` is valid machine code returning `42` with C ABI.
            let func: extern "C" fn() -> i32 = unsafe { core::mem::transmute(rx) };
            assert_eq!(func(), 42);

            let cache: CompileCache<u64, u32, 4> = CompileCache::new(8);
            let val = cache.get_or_try_compile::<(), _>(7, 7, || Ok(99)).expect("cache compile");
            assert_eq!(val, 99);
            assert_eq!(cache.stats().entries, 1);
        }

        let _elapsed = Instant::now();
        let allocs_delta = ALLOC_COUNT.load(Ordering::Relaxed) - allocs_before;
        let frees_delta = FREE_COUNT.load(Ordering::Relaxed) - frees_before;
        assert!(allocs_delta >= 4, "expected multiple page allocations, got {allocs_delta}");
        assert_eq!(
            allocs_delta, frees_delta,
            "every bare-metal page allocation must be freed cleanly"
        );
    }
}
