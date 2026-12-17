use super::{AllocParams, ExecAllocator, MemfdExecAllocator};
use crate::sandbox::CodePointerTable;
use crate::slab::{fill_trap_bytes, is_trap_scrubbed};
use parking_lot::Mutex;
use std::sync::Arc;

/// Mandated finalize_code-PRESENCE guard (M1b-1 scope): every publish MUST run
/// the architecture-specific cache-maintenance hook exactly once.
#[test]
fn finalize_invokes_cache_maintenance_hook_once_per_publish() {
    let cpt = Arc::new(Mutex::new(CodePointerTable::new(16)));
    let mut alloc = MemfdExecAllocator::with_cpt(cpt);
    assert_eq!(alloc.finalize_code_calls(), 0, "the hook must not run before any publish");

    const PUBLISHES: usize = 3;
    for i in 1..=PUBLISHES {
        let mut buf = alloc.alloc(8, &AllocParams::default()).expect("alloc RW");
        fill_trap_bytes(buf.as_mut_slice(), 0);
        let _handle = alloc.finalize(buf).expect("finalize");
        assert_eq!(
            alloc.finalize_code_calls(),
            i,
            "finalize_code must run exactly once per publish"
        );
    }
    assert_eq!(alloc.finalize_code_calls(), PUBLISHES);
}

#[test]
fn finalize_pads_unused_page_tail_with_arch_trap_bytes() {
    let cpt = Arc::new(Mutex::new(CodePointerTable::new(16)));
    let mut alloc = MemfdExecAllocator::with_cpt(Arc::clone(&cpt));
    let mut buf = alloc.alloc(6, &AllocParams::default()).expect("alloc RW");
    buf.as_mut_slice().copy_from_slice(&[0x90; 6]);
    let handle = alloc.finalize(buf).expect("finalize");
    let rx = cpt.lock().get_code_ptr(handle).expect("registered RX ptr");
    let map_len = alloc.live[0].map_len;
    assert!(map_len > 6);
    // SAFETY: `[rx, rx + map_len)` is mapped `PROT_READ | PROT_EXEC` while `alloc` is alive.
    let tail = unsafe { std::slice::from_raw_parts(rx.add(6), map_len - 6) };
    assert!(
        is_trap_scrubbed(tail, 6),
        "unused page tail after published code must contain architectural trap instructions"
    );
}

/// STRUCTURAL EMISSION PROOF (aarch64 i-cache barrier ORDER) — LOAD-BEARING.
///
/// Asserts the five architectural barriers appear inside `flush_icache_dual_va` in the
/// EXACT ARM-required order:
///     `dc cvau` → `dsb ish` → `ic ivau` → `dsb ish` → `isb`.
#[test]
fn aarch64_icache_maintenance_emits_barrier_sequence_in_order() {
    const SRC: &str = include_str!("../ffi/std_os.rs");
    let start =
        SRC.find("pub unsafe fn flush_icache_dual_va").expect("flush_icache_dual_va must exist");
    let tail = &SRC[start..];
    let end = tail
        .find("#[cfg(target_os = \"windows\")]\nunsafe fn flush_icache_windows")
        .expect("flush_icache_dual_va section must end before flush_icache_windows");
    let body = &tail[..end];

    const SEQ: [&str; 5] =
        ["\"dc cvau, {a}\"", "\"dsb ish\"", "\"ic ivau, {a}\"", "\"dsb ish\"", "\"isb\""];
    let mut cursor = 0usize;
    for (i, needle) in SEQ.iter().enumerate() {
        let rel = body[cursor..].find(needle).unwrap_or_else(|| {
            panic!(
                "aarch64 i-cache barrier #{i} `{needle}` missing or out of order \
                 (required: dc cvau; dsb ish; ic ivau; dsb ish; isb)"
            )
        });
        cursor += rel + needle.len();
    }
}

#[test]
fn allocator_drop_revokes_registered_cpt_handles() {
    use crate::sandbox::FunctionKind;
    let cpt = Arc::new(Mutex::new(CodePointerTable::new(16)));
    let handle = {
        let mut alloc = MemfdExecAllocator::with_cpt(Arc::clone(&cpt));
        let mut buf = alloc.alloc(8, &AllocParams::default()).expect("alloc RW");
        fill_trap_bytes(buf.as_mut_slice(), 0);
        let h = alloc.finalize(buf).expect("finalize");
        assert!(cpt.lock().get_code_ptr_typed(h, FunctionKind::JitEntry).is_some());
        h
    };
    assert_eq!(
        cpt.lock().get_code_ptr_typed(handle, FunctionKind::JitEntry),
        None,
        "dropping MemfdExecAllocator must revoke its CPT handles before munmap"
    );
    assert!(cpt.lock().is_empty());
}

#[test]
fn guard_pages_are_mapped_by_default() {
    let cpt = Arc::new(Mutex::new(CodePointerTable::new(16)));
    let mut alloc = MemfdExecAllocator::with_cpt(cpt);
    assert!(alloc.guard_pages_enabled(), "guard pages default to enabled (M5)");

    let mut buf = alloc.alloc(8, &AllocParams::default()).expect("alloc RW");
    fill_trap_bytes(buf.as_mut_slice(), 0);
    let _handle = alloc.finalize(buf).expect("finalize");

    assert_eq!(alloc.live.len(), 1);
    let mapping = &alloc.live[0];
    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    assert!(mapping.span.is_none(), "aarch64 macOS MAP_JIT must not reserve MAP_FIXED span");
    #[cfg(not(all(target_os = "macos", target_arch = "aarch64")))]
    {
        let (span_base, _span_total) = mapping.span.expect("guarded span must be reserved");
        let before_addr = span_base as usize;
        let after_addr = mapping.rx as usize + mapping.map_len;

        #[cfg(any(target_os = "linux", target_os = "android"))]
        {
            let maps = std::fs::read_to_string("/proc/self/maps").expect("read maps");
            let addr_in_range = |addr: usize, line: &str| -> bool {
                let range_part = line.split_whitespace().next().unwrap_or("");
                let mut parts = range_part.split('-');
                let Some(start_hex) = parts.next() else {
                    return false;
                };
                let Some(end_hex) = parts.next() else {
                    return false;
                };
                let Ok(start) = usize::from_str_radix(start_hex, 16) else {
                    return false;
                };
                let Ok(end) = usize::from_str_radix(end_hex, 16) else {
                    return false;
                };
                addr >= start && addr < end
            };
            let has_before_guard =
                maps.lines().any(|line| addr_in_range(before_addr, line) && line.contains("---p"));
            let has_after_guard =
                maps.lines().any(|line| addr_in_range(after_addr, line) && line.contains("---p"));
            assert!(
                has_before_guard,
                "guard page before not found as PROT_NONE in /proc/self/maps"
            );
            assert!(has_after_guard, "guard page after not found as PROT_NONE in /proc/self/maps");
        }
        #[cfg(not(any(target_os = "linux", target_os = "android")))]
        let _ = (before_addr, after_addr);
    }
}

#[test]
fn guard_pages_are_contiguous_with_rx_view() {
    let cpt = Arc::new(Mutex::new(CodePointerTable::new(16)));
    let mut alloc = MemfdExecAllocator::with_cpt(cpt);
    let page = alloc.page_size;

    let body_len = page + 1;
    let mut buf = alloc.alloc(body_len, &AllocParams::default()).expect("alloc RW");
    fill_trap_bytes(buf.as_mut_slice(), 0);
    let _handle = alloc.finalize(buf).expect("finalize");

    let mapping = &alloc.live[0];
    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    assert!(mapping.span.is_none());
    #[cfg(not(all(target_os = "macos", target_arch = "aarch64")))]
    {
        let (span_base, span_total) = mapping.span.expect("guarded span must be reserved");
        let base = span_base as usize;
        let rx = mapping.rx as usize;
        let map_len = mapping.map_len;

        assert_eq!(base + page, rx, "RX view must start immediately after the leading guard page");
        let guard_after = rx + map_len;
        assert_eq!(
            base + span_total,
            guard_after + page,
            "reservation must end exactly one guard page after the RX view"
        );
        assert_eq!(
            span_total,
            page + map_len + page,
            "span length must be guard + rounded-code + guard"
        );
    }
}

#[test]
fn alloc_params_guard_pages_request_is_honored() {
    let cpt = Arc::new(Mutex::new(CodePointerTable::new(16)));
    let mut alloc = MemfdExecAllocator::with_cpt(cpt);

    let params = AllocParams { guard_pages: true, ..AllocParams::default() };
    let mut buf = alloc.alloc(8, &params).expect("alloc with guard_pages=true");
    fill_trap_bytes(buf.as_mut_slice(), 0);
    let _handle = alloc.finalize(buf).expect("finalize");

    let cpt_unguarded = Arc::new(Mutex::new(CodePointerTable::new(16)));
    let mut unguarded_alloc = MemfdExecAllocator::with_cpt(cpt_unguarded).with_guard_pages(false);
    assert!(!unguarded_alloc.guard_pages_enabled());
    let mut buf2 = unguarded_alloc.alloc(8, &AllocParams::default()).expect("alloc unguarded");
    fill_trap_bytes(buf2.as_mut_slice(), 0);
    let _h2 = unguarded_alloc.finalize(buf2).expect("finalize unguarded");
    assert!(unguarded_alloc.live[0].span.is_none());
}

#[test]
fn overflowing_len_fails_closed_without_panic_or_truncation() {
    let cpt = Arc::new(Mutex::new(CodePointerTable::new(16)));
    let mut alloc = MemfdExecAllocator::with_cpt(cpt);
    assert!(alloc.alloc(usize::MAX, &AllocParams::default()).is_err());
    assert!(alloc.alloc((i64::MAX as usize) + 1, &AllocParams::default()).is_err());
}

/// Structural guard for macOS W^X and XNU `MAP_JIT` invariants across both Apple Silicon
/// (`aarch64-apple-darwin`) and Intel (`x86_64-apple-darwin`).
#[test]
fn macos_jit_never_combines_map_jit_with_map_fixed_and_gates_aprr_to_aarch64() {
    const ALLOC_SRC: &str = include_str!("mod.rs");
    const BACKING_SRC: &str = include_str!("../slab/backing.rs");
    const OS_MAP_SRC: &str = include_str!("../slab/os_map.rs");
    const FFI_SRC: &str = include_str!("../ffi/std_os.rs");

    let alloc_prod = ALLOC_SRC.split("#[cfg(test)]").next().unwrap_or(ALLOC_SRC);
    assert!(
        !alloc_prod.contains("MAP_JIT | ffi::MAP_FIXED")
            && !alloc_prod.contains("base_flags | ffi::MAP_FIXED"),
        "alloc/mod.rs must never combine MAP_JIT with MAP_FIXED (XNU EINVAL)"
    );
    assert!(
        !BACKING_SRC.contains("MAP_JIT | ffi::MAP_FIXED")
            && !OS_MAP_SRC.contains("MAP_JIT | ffi::MAP_FIXED"),
        "slab backing/os_map must never combine MAP_JIT with MAP_FIXED (XNU EINVAL)"
    );

    let ffi_prod = FFI_SRC.split("#[cfg(test)]").next().unwrap_or(FFI_SRC);
    for sym in ["pub fn pthread_jit_write_protect_np", "pub fn sys_icache_invalidate"] {
        let pos = ffi_prod.find(sym).unwrap_or_else(|| panic!("missing {sym} in ffi/std_os.rs"));
        let prefix = &ffi_prod[pos.saturating_sub(120)..pos];
        assert!(
            prefix.contains("all(target_os = \"macos\", target_arch = \"aarch64\")"),
            "{sym} must be strictly gated to aarch64 macOS so x86_64 macOS uses true W^X"
        );
    }
}

#[test]
fn finalize_returns_err_without_panicking_or_leaking_on_cpt_exhaustion() {
    use super::{AllocError, CodeRegistrar, CptRegistrar};
    use crate::sandbox::CodePointerHandle;
    use std::sync::atomic::{AtomicUsize, Ordering};

    struct CapturingRegistrar {
        inner: CptRegistrar,
        last_rx: Arc<AtomicUsize>,
    }

    impl CodeRegistrar for CapturingRegistrar {
        fn try_register(&self, rx: *const u8, len: usize) -> Result<CodePointerHandle, AllocError> {
            self.last_rx.store(rx.addr(), Ordering::Release);
            self.inner.try_register(rx, len)
        }

        fn revoke(&self, handle: CodePointerHandle) {
            self.inner.revoke(handle);
        }
    }

    let cpt = Arc::new(Mutex::new(CodePointerTable::new(1)));
    let last_rx = Arc::new(AtomicUsize::new(0));
    let mut alloc = MemfdExecAllocator::new(Box::new(CapturingRegistrar {
        inner: CptRegistrar::new(Arc::clone(&cpt)),
        last_rx: Arc::clone(&last_rx),
    }));

    let page = alloc.page_size;
    let first_buf = alloc.alloc(8, &AllocParams::default()).expect("alloc first RW");
    let first_handle = alloc.finalize(first_buf).expect("first finalize must succeed");
    assert_eq!(alloc.live_count(), 1);
    assert!(cpt.lock().get_code_ptr(first_handle).is_some());

    // Use a distinctive 3-page body so any leaked mapping is unambiguously identifiable.
    let second_len = page * 3;
    let mut second_buf = alloc.alloc(second_len, &AllocParams::default()).expect("alloc second RW");
    fill_trap_bytes(second_buf.as_mut_slice(), 0);
    let err = alloc.finalize(second_buf);
    assert!(
        matches!(err, Err(AllocError::Unsupported(_))),
        "CPT exhaustion must return Err(AllocError::Unsupported) instead of panicking, got: {err:?}"
    );
    assert_eq!(alloc.live_count(), 1, "failed finalize must not append to live mappings");
    assert_eq!(alloc.mapped_bytes(), page, "mapped_bytes must remain unchanged");
    assert!(cpt.lock().get_code_ptr(first_handle).is_some(), "existing live handle stays valid");

    #[cfg(any(target_os = "linux", target_os = "android"))]
    {
        let attempted_rx = last_rx.load(Ordering::Acquire);
        assert_ne!(attempted_rx, 0, "try_register must have observed the freshly mapped RX ptr");
        let maps = std::fs::read_to_string("/proc/self/maps").expect("read /proc/self/maps");
        let leaked = maps.lines().any(|line| {
            let mut cols = line.split_whitespace();
            let Some(range) = cols.next() else {
                return false;
            };
            let Some(perms) = cols.next() else {
                return false;
            };
            let Some((s, e)) = range.split_once('-') else {
                return false;
            };
            let (Ok(start), Ok(end)) = (usize::from_str_radix(s, 16), usize::from_str_radix(e, 16))
            else {
                return false;
            };
            start == attempted_rx && (end - start) == second_len && perms.contains('x')
        });
        assert!(!leaked, "failed finalize must unmap RX pages instead of leaking them");
    }

    // Also verify unwind safety when a custom CodeRegistrar panics inside `try_register`.
    struct PanickingRegistrar;
    impl CodeRegistrar for PanickingRegistrar {
        fn try_register(
            &self,
            _rx: *const u8,
            _len: usize,
        ) -> Result<CodePointerHandle, AllocError> {
            panic!("simulated custom registrar panic");
        }
    }
    let mut panic_alloc = MemfdExecAllocator::new(Box::new(PanickingRegistrar));
    let mut panic_buf = panic_alloc.alloc(8, &AllocParams::default()).expect("alloc panic RW");
    fill_trap_bytes(panic_buf.as_mut_slice(), 0);
    let unwound = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let _ = panic_alloc.finalize(panic_buf);
    }));
    assert!(unwound.is_err());
    assert_eq!(panic_alloc.live_count(), 0);
}
