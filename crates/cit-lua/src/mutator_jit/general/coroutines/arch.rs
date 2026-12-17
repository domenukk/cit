//! Platform-specific guard-page fiber stacks and register switching for Lua 5.4 coroutines.
//!
//! Supports:
//! - `x86_64` Unix (Linux, macOS, FreeBSD, Android) — System V AMD64 ABI + `mmap`/`mprotect`.
//! - `x86_64` Windows — Microsoft x64 ABI (`rbx`, `rbp`, `rdi`, `rsi`, `r12..=r15`,
//!   `xmm6..=xmm15`, 32-byte home space, and `NT_TIB` stack bounds) + `VirtualAlloc`.
//! - `aarch64` Unix (Linux, macOS, FreeBSD, Android) — AAPCS64 ABI + `mmap`/`mprotect`.
//! - `aarch64` Windows — AAPCS64 ABI + `x18` TEB stack bounds + `VirtualAlloc`.
//! - `riscv64` Unix (Linux, FreeBSD, Android, LP64D) — `sp`, `ra`, `s0..=s11`, `fs0..=fs11`,
//!   16-byte aligned stack + `mmap`/`mprotect`.
//! - Other 64-bit architectures (e.g. `s390x`) — compiles cleanly without fiber assembly and
//!   returns a runtime error when `coroutine.create` / `coroutine.resume` is invoked.

#[cfg(all(
    feature = "jit",
    not(target_family = "wasm"),
    any(
        all(target_arch = "x86_64", any(unix, target_os = "windows")),
        all(target_arch = "aarch64", any(unix, target_os = "windows")),
        all(target_arch = "riscv64", unix, target_feature = "d"),
    )
))]
use std::ffi::c_void;

#[cfg(all(
    feature = "jit",
    not(target_family = "wasm"),
    any(
        all(target_arch = "x86_64", any(unix, target_os = "windows")),
        all(target_arch = "aarch64", any(unix, target_os = "windows")),
        all(target_arch = "riscv64", unix, target_feature = "d"),
    )
))]
use cit::ffi;

use crate::jit::mutator_jit::JitMutatorContext;

/// Whether this target CPU architecture and OS provides native stackful coroutine fibers.
pub(super) const CORO_FIBERS_SUPPORTED: bool = cfg!(all(
    feature = "jit",
    any(
        all(target_arch = "x86_64", any(unix, target_os = "windows")),
        all(target_arch = "aarch64", any(unix, target_os = "windows")),
        all(target_arch = "riscv64", unix, target_feature = "d"),
    )
));

/// Runtime error message raised when stackful coroutines are invoked on an unsupported target.
pub(super) const CORO_UNSUPPORTED_ARCH_ERR: &str =
    "stackful coroutines not supported on this CPU architecture";

/// Stack size in bytes per pooled native coroutine fiber.
///
/// Unix uses demand-paged anonymous `mmap` (zero RSS for untouched pages), so 4 MiB cleanly
/// accommodates up to `MAX_LUA_CALL_DEPTH` interpreted frames in both debug and release builds
/// before hitting the `PROT_NONE` guard page. Windows commits stack pages eagerly via
/// `VirtualAlloc`, so 2 MiB balances deep interpreted recursion against commit charge.
#[cfg(all(feature = "jit", not(target_family = "wasm"), unix))]
const CORO_STACK_BYTES: usize = 4 * 1024 * 1024;
#[cfg(all(feature = "jit", not(target_family = "wasm"), not(unix)))]
const CORO_STACK_BYTES: usize = 2 * 1024 * 1024;
/// Guard canary written at the low-address base (`stack_base[0]`) of each downward-growing stack.
const CORO_STACK_CANARY: u64 = 0xDEAD_C0DE_CAFE_BEEF;

/// Callee-saved `x86_64` System V ABI register snapshot for fiber switching.
#[cfg(all(feature = "jit", target_arch = "x86_64", unix))]
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct FiberRegs {
    pub rsp: u64,
    pub rbx: u64,
    pub rbp: u64,
    pub r12: u64,
    pub r13: u64,
    pub r14: u64,
    pub r15: u64,
    pub rip: u64,
}

#[cfg(all(feature = "jit", target_arch = "x86_64", unix))]
const _: () = assert!(core::mem::offset_of!(FiberRegs, rip) == 0x38);

/// Callee-saved `x86_64` Microsoft `win64` register snapshot (`rbx`, `rbp`, `rdi`, `rsi`,
/// `r12..=r15`, `xmm6..=xmm15`) plus `NT_TIB` stack bounds (`gs:[0x08]`, `gs:[0x10]`, `gs:[0x1478]`).
#[cfg(all(feature = "jit", target_arch = "x86_64", target_os = "windows"))]
#[repr(C, align(16))]
#[derive(Debug, Clone, Copy, Default)]
pub struct FiberRegs {
    pub rsp: u64,
    pub rbx: u64,
    pub rbp: u64,
    pub rdi: u64,
    pub rsi: u64,
    pub r12: u64,
    pub r13: u64,
    pub r14: u64,
    pub r15: u64,
    pub rip: u64,
    pub tib_stack_base: u64,
    pub tib_stack_limit: u64,
    pub tib_dealloc: u64,
    pub pad: u64,
    pub xmm: [[u64; 2]; 10],
}

#[cfg(all(feature = "jit", target_arch = "x86_64", target_os = "windows"))]
const _: () = {
    assert!(core::mem::offset_of!(FiberRegs, rip) == 0x48);
    assert!(core::mem::offset_of!(FiberRegs, tib_stack_base) == 0x50);
    assert!(core::mem::offset_of!(FiberRegs, xmm) == 0x70);
    assert!(core::mem::size_of::<FiberRegs>() == 0x110);
};

/// Callee-saved `aarch64` Unix AAPCS64 register snapshot (`sp`, `pc`, `x19..=x30`, `d8..=d15`).
#[cfg(all(feature = "jit", target_arch = "aarch64", unix))]
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct FiberRegs {
    pub sp: u64,
    pub pc: u64,
    pub gprs: [u64; 12],
    pub fprs: [u64; 8],
}

#[cfg(all(feature = "jit", target_arch = "aarch64", unix))]
const _: () = assert!(core::mem::offset_of!(FiberRegs, fprs) == 0x70);

/// Callee-saved `aarch64` Windows AAPCS64 register snapshot plus `x18` TEB stack bounds.
#[cfg(all(feature = "jit", target_arch = "aarch64", target_os = "windows"))]
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct FiberRegs {
    pub sp: u64,
    pub pc: u64,
    pub gprs: [u64; 12],
    pub fprs: [u64; 8],
    pub tib_stack_base: u64,
    pub tib_stack_limit: u64,
    pub tib_dealloc: u64,
    pub pad: u64,
}

#[cfg(all(feature = "jit", target_arch = "aarch64", target_os = "windows"))]
const _: () = {
    assert!(core::mem::offset_of!(FiberRegs, fprs) == 0x70);
    assert!(core::mem::offset_of!(FiberRegs, tib_stack_base) == 0xB0);
};

/// Callee-saved `riscv64` Unix LP64D register snapshot (`sp`, `ra`, `s0..=s11`, `fs0..=fs11`).
#[cfg(all(feature = "jit", target_arch = "riscv64", unix, target_feature = "d"))]
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct FiberRegs {
    /// Saved 16-byte aligned stack pointer (`sp`).
    pub sp: u64,
    /// Saved resume address (`ra` / local resume label).
    pub ra: u64,
    /// Saved integer callee-saved registers `s0..=s11`.
    pub gprs: [u64; 12],
    /// Saved double-precision floating-point callee-saved registers `fs0..=fs11`.
    pub fprs: [u64; 12],
}

#[cfg(all(feature = "jit", target_arch = "riscv64", unix, target_feature = "d"))]
const _: () = {
    assert!(core::mem::offset_of!(FiberRegs, ra) == 0x08);
    assert!(core::mem::offset_of!(FiberRegs, gprs) == 0x10);
    assert!(core::mem::offset_of!(FiberRegs, fprs) == 0x70);
    assert!(core::mem::size_of::<FiberRegs>() == 0xD0);
};

/// Placeholder register snapshot on target architectures without native fiber assembly.
#[cfg(not(all(
    feature = "jit",
    any(
        all(target_arch = "x86_64", any(unix, target_os = "windows")),
        all(target_arch = "aarch64", any(unix, target_os = "windows")),
        all(target_arch = "riscv64", unix, target_feature = "d"),
    )
)))]
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct FiberRegs {
    /// Reserved placeholder word keeping the FFI struct non-zero-sized.
    pub reserved: u64,
}

/// Guard-page-protected native fiber stack (`[no-access guard page | RW fiber stack]`).
#[derive(Debug)]
pub struct CoroFiberStack {
    mapping_base: *mut u8,
    total_bytes: usize,
    stack_base: *mut u64,
    stack_words: usize,
}

// SAFETY: `CoroFiberStack` uniquely owns its private anonymous OS virtual-memory region.
unsafe impl Send for CoroFiberStack {}
// SAFETY: Shared references to `CoroFiberStack` never mutate its owned virtual-memory region.
unsafe impl Sync for CoroFiberStack {}

impl Default for CoroFiberStack {
    fn default() -> Self {
        Self {
            mapping_base: core::ptr::null_mut(),
            total_bytes: 0,
            stack_base: core::ptr::null_mut(),
            stack_words: 0,
        }
    }
}

impl CoroFiberStack {
    pub(super) fn ensure_allocated(&mut self) -> bool {
        if !CORO_FIBERS_SUPPORTED {
            return false;
        }
        if !self.mapping_base.is_null() {
            return true;
        }
        #[cfg(all(feature = "jit", not(target_family = "wasm")))]
        {
            let guard_bytes = ffi::page_size().max(4096);
            let stack_bytes = CORO_STACK_BYTES.next_multiple_of(guard_bytes);
            let total_bytes = guard_bytes.saturating_add(stack_bytes);
            #[cfg(unix)]
            // SAFETY: Reserves `[PROT_NONE guard | PROT_READ|PROT_WRITE stack]` via anonymous `mmap`.
            unsafe {
                let raw = ffi::mmap(
                    core::ptr::null_mut(),
                    total_bytes,
                    ffi::PROT_NONE,
                    ffi::MAP_PRIVATE | ffi::MAP_ANONYMOUS,
                    -1,
                    0,
                );
                if raw == ffi::MAP_FAILED || raw.is_null() {
                    return false;
                }
                let stack_ptr = raw.cast::<u8>().add(guard_bytes);
                if ffi::mprotect(
                    stack_ptr.cast::<c_void>(),
                    stack_bytes,
                    ffi::PROT_READ | ffi::PROT_WRITE,
                ) != 0
                {
                    let _ = ffi::munmap(raw, total_bytes);
                    return false;
                }
                self.mapping_base = raw.cast::<u8>();
                self.total_bytes = total_bytes;
                self.stack_base = stack_ptr.cast::<u64>();
                self.stack_words = stack_bytes / core::mem::size_of::<u64>();
            }
            #[cfg(target_os = "windows")]
            // SAFETY: Reserves `[PAGE_NOACCESS guard | PAGE_READWRITE stack]` via `VirtualAlloc`.
            unsafe {
                let raw = ffi::VirtualAlloc(
                    core::ptr::null_mut(),
                    total_bytes,
                    ffi::MEM_RESERVE,
                    ffi::PAGE_NOACCESS,
                );
                if raw.is_null() {
                    return false;
                }
                let stack_ptr = raw.cast::<u8>().add(guard_bytes);
                let committed = ffi::VirtualAlloc(
                    stack_ptr.cast::<c_void>(),
                    stack_bytes,
                    ffi::MEM_COMMIT,
                    ffi::PAGE_READWRITE,
                );
                if committed.is_null() {
                    let _ = ffi::VirtualFree(raw, 0, ffi::MEM_RELEASE);
                    return false;
                }
                self.mapping_base = raw.cast::<u8>();
                self.total_bytes = total_bytes;
                self.stack_base = stack_ptr.cast::<u64>();
                self.stack_words = stack_bytes / core::mem::size_of::<u64>();
            }
            true
        }
        #[cfg(any(not(feature = "jit"), target_family = "wasm"))]
        {
            false
        }
    }

    #[inline]
    pub(super) fn arm_canary_and_top(&mut self) -> u64 {
        debug_assert!(!self.stack_base.is_null() && self.stack_words > 0);
        // SAFETY: `stack_base` points to `stack_words` RW `u64` words above the guard page.
        unsafe {
            *self.stack_base = CORO_STACK_CANARY;
            (self.stack_base.add(self.stack_words) as usize & !15usize) as u64
        }
    }

    /// Return `(StackBase, StackLimit, DeallocationStack)` for Windows `NT_TIB` updates.
    #[cfg(target_os = "windows")]
    #[inline]
    pub(super) fn win_tib_bounds(&self) -> [u64; 3] {
        let stack_limit = self.stack_base as u64;
        let stack_base = stack_limit + (self.stack_words * core::mem::size_of::<u64>()) as u64;
        let dealloc = self.mapping_base as u64;
        [stack_base, stack_limit, dealloc]
    }

    #[inline]
    pub(super) fn canary_intact(&self) -> bool {
        if self.stack_base.is_null() {
            return false;
        }
        // SAFETY: Non-null `stack_base` points to the initialized `u64` canary word.
        unsafe { *self.stack_base == CORO_STACK_CANARY }
    }
}

impl Drop for CoroFiberStack {
    fn drop(&mut self) {
        #[cfg(all(feature = "jit", not(target_family = "wasm")))]
        if !self.mapping_base.is_null() && self.total_bytes > 0 {
            #[cfg(unix)]
            // SAFETY: `mapping_base` and `total_bytes` were mapped by `ffi::mmap`.
            unsafe {
                let _ = ffi::munmap(self.mapping_base.cast::<c_void>(), self.total_bytes);
            }
            #[cfg(target_os = "windows")]
            // SAFETY: `mapping_base` was reserved by `ffi::VirtualAlloc(..., MEM_RESERVE)`.
            unsafe {
                let _ = ffi::VirtualFree(self.mapping_base.cast::<c_void>(), 0, ffi::MEM_RELEASE);
            }
        }
        #[cfg(any(not(feature = "jit"), target_family = "wasm"))]
        let _ = (self.mapping_base, self.total_bytes);
    }
}

/// Platform-neutral state captured before first entry into a coroutine fiber.
#[derive(Clone, Copy)]
pub(super) struct FiberLaunchInfo {
    pub(super) stack_top: u64,
    #[cfg(target_os = "windows")]
    pub(super) tib_bounds: [u64; 3],
}

impl CoroFiberStack {
    #[inline]
    pub(super) fn prepare_launch(&mut self) -> FiberLaunchInfo {
        let stack_top = self.arm_canary_and_top();
        FiberLaunchInfo {
            stack_top,
            #[cfg(target_os = "windows")]
            tib_bounds: self.win_tib_bounds(),
        }
    }
}

/// Enter a fresh coroutine fiber on `launch`, saving caller registers into `save`.
///
/// # Safety
/// `save` must point to a valid `FiberRegs`, `launch` must come from a live allocated
/// `CoroFiberStack`, and `ctx_ptr` must be valid for `co_id`.
#[cfg(all(
    feature = "jit",
    any(
        all(target_arch = "x86_64", any(unix, target_os = "windows")),
        all(target_arch = "aarch64", any(unix, target_os = "windows")),
        all(target_arch = "riscv64", unix, target_feature = "d"),
    )
))]
#[inline]
pub(super) unsafe fn enter_new_fiber(
    save: *mut FiberRegs,
    launch: FiberLaunchInfo,
    ctx_ptr: *mut JitMutatorContext,
    co_id: u64,
) {
    #[cfg(unix)]
    // SAFETY: Caller upholds fiber stack and register-save validity invariants.
    unsafe {
        start_fiber_regs(save, launch.stack_top, ctx_ptr, co_id, coro_fiber_entry);
    }
    #[cfg(target_os = "windows")]
    // SAFETY: Caller upholds fiber stack, `NT_TIB`, and 16-byte aligned `save` invariants.
    unsafe {
        start_fiber_regs(
            save,
            launch.stack_top,
            launch.tib_bounds.as_ptr(),
            ctx_ptr,
            co_id,
            coro_fiber_entry,
        );
    }
}

/// Unsupported-architecture stub; callers check [`CORO_FIBERS_SUPPORTED`] first.
#[cfg(not(all(
    feature = "jit",
    any(
        all(target_arch = "x86_64", any(unix, target_os = "windows")),
        all(target_arch = "aarch64", any(unix, target_os = "windows")),
        all(target_arch = "riscv64", unix, target_feature = "d"),
    )
)))]
#[inline]
pub(super) unsafe fn enter_new_fiber(
    save: *mut FiberRegs,
    launch: FiberLaunchInfo,
    ctx_ptr: *mut JitMutatorContext,
    co_id: u64,
) {
    let entry: unsafe fn(*mut JitMutatorContext, u64) -> ! = super::coro_fiber_body;
    #[cfg(target_os = "windows")]
    let _ = launch.tib_bounds;
    let _ = (save, launch.stack_top, ctx_ptr, co_id, entry);
    unreachable!("{CORO_UNSUPPORTED_ARCH_ERR}");
}

/// Unsupported-architecture stub; callers check [`CORO_FIBERS_SUPPORTED`] first.
#[cfg(not(all(
    feature = "jit",
    any(
        all(target_arch = "x86_64", any(unix, target_os = "windows")),
        all(target_arch = "aarch64", any(unix, target_os = "windows")),
        all(target_arch = "riscv64", unix, target_feature = "d"),
    )
)))]
#[inline]
pub(super) unsafe fn swap_fiber_regs(save: *mut FiberRegs, load: *const FiberRegs) {
    let _ = (save, load);
    unreachable!("{CORO_UNSUPPORTED_ARCH_ERR}");
}

#[cfg(all(feature = "jit", target_arch = "x86_64", unix))]
unsafe extern "sysv64" fn coro_fiber_entry(ctx_ptr: *mut JitMutatorContext, co_id: u64) -> ! {
    // SAFETY: Entered exclusively from `start_fiber_regs` with valid `ctx_ptr` and active `co_id`.
    unsafe { super::coro_fiber_body(ctx_ptr, co_id) }
}

#[cfg(all(feature = "jit", target_arch = "x86_64", target_os = "windows"))]
unsafe extern "win64" fn coro_fiber_entry(ctx_ptr: *mut JitMutatorContext, co_id: u64) -> ! {
    // SAFETY: Entered exclusively from `start_fiber_regs` with valid `ctx_ptr` and active `co_id`.
    unsafe { super::coro_fiber_body(ctx_ptr, co_id) }
}

#[cfg(all(
    feature = "jit",
    any(
        all(target_arch = "aarch64", any(unix, target_os = "windows")),
        all(target_arch = "riscv64", unix, target_feature = "d"),
    )
))]
unsafe extern "C" fn coro_fiber_entry(ctx_ptr: *mut JitMutatorContext, co_id: u64) -> ! {
    // SAFETY: Entered exclusively from `start_fiber_regs` with valid `ctx_ptr` and active `co_id`.
    unsafe { super::coro_fiber_body(ctx_ptr, co_id) }
}

#[cfg(all(feature = "jit", target_arch = "x86_64", unix))]
#[inline(never)]
unsafe fn start_fiber_regs(
    save: *mut FiberRegs,
    new_rsp: u64,
    ctx_ptr: *mut JitMutatorContext,
    co_id: u64,
    entry_fn: unsafe extern "sysv64" fn(*mut JitMutatorContext, u64) -> !,
) {
    // SAFETY: Saves SysV64 callee-saved GPRs + resume RIP/RSP into `save`, switches to 16-byte
    // aligned `new_rsp`, and calls `entry_fn(ctx_ptr, co_id)`.
    unsafe {
        core::arch::asm!(
            "mov [rdi + 0x08], rbx",
            "mov [rdi + 0x10], rbp",
            "mov [rdi + 0x18], r12",
            "mov [rdi + 0x20], r13",
            "mov [rdi + 0x28], r14",
            "mov [rdi + 0x30], r15",
            "lea rax, [rip + 2f]",
            "mov [rdi + 0x38], rax",
            "mov [rdi + 0x00], rsp",
            "mov rsp, rsi",
            "xor ebp, ebp",
            "mov rdi, rdx",
            "mov rsi, rcx",
            "call r8",
            "ud2",
            "2:",
            "endbr64",
            inout("rdi") save => _,
            inout("rsi") new_rsp => _,
            inout("rdx") ctx_ptr => _,
            inout("rcx") co_id => _,
            inout("r8") entry_fn => _,
            clobber_abi("sysv64"),
        );
    }
}

#[cfg(all(feature = "jit", target_arch = "x86_64", unix))]
#[inline(never)]
pub(super) unsafe fn swap_fiber_regs(save: *mut FiberRegs, load: *const FiberRegs) {
    // SAFETY: `save` and `load` point to valid SysV64 `FiberRegs` snapshots and live stacks.
    unsafe {
        core::arch::asm!(
            "mov [rdi + 0x08], rbx",
            "mov [rdi + 0x10], rbp",
            "mov [rdi + 0x18], r12",
            "mov [rdi + 0x20], r13",
            "mov [rdi + 0x28], r14",
            "mov [rdi + 0x30], r15",
            "lea rax, [rip + 2f]",
            "mov [rdi + 0x38], rax",
            "mov [rdi + 0x00], rsp",
            "mov rbx, [rsi + 0x08]",
            "mov rbp, [rsi + 0x10]",
            "mov r12, [rsi + 0x18]",
            "mov r13, [rsi + 0x20]",
            "mov r14, [rsi + 0x28]",
            "mov r15, [rsi + 0x30]",
            "mov rsp, [rsi + 0x00]",
            "jmp qword ptr [rsi + 0x38]",
            "2:",
            "endbr64",
            inout("rdi") save => _,
            inout("rsi") load => _,
            clobber_abi("sysv64"),
        );
    }
}

#[cfg(all(feature = "jit", target_arch = "x86_64", target_os = "windows"))]
#[inline(never)]
unsafe fn start_fiber_regs(
    save: *mut FiberRegs,
    new_rsp: u64,
    new_tib: *const u64,
    ctx_ptr: *mut JitMutatorContext,
    co_id: u64,
    entry_fn: unsafe extern "win64" fn(*mut JitMutatorContext, u64) -> !,
) {
    // SAFETY: Saves Win64 non-volatile GPRs, `xmm6..=xmm15`, and `NT_TIB` stack bounds into
    // 16-byte aligned `save`, updates `NT_TIB`, reserves 32-byte Win64 shadow space on 16-byte
    // aligned `new_rsp`, and invokes `entry_fn(ctx_ptr, co_id)`.
    unsafe {
        core::arch::asm!(
            "mov [rcx + 0x08], rbx",
            "mov [rcx + 0x10], rbp",
            "mov [rcx + 0x18], rdi",
            "mov [rcx + 0x20], rsi",
            "mov [rcx + 0x28], r12",
            "mov [rcx + 0x30], r13",
            "mov [rcx + 0x38], r14",
            "mov [rcx + 0x40], r15",
            "lea rax, [rip + 2f]",
            "mov [rcx + 0x48], rax",
            "mov [rcx + 0x00], rsp",
            "mov rax, gs:[0x08]",
            "mov [rcx + 0x50], rax",
            "mov rax, gs:[0x10]",
            "mov [rcx + 0x58], rax",
            "mov rax, gs:[0x1478]",
            "mov [rcx + 0x60], rax",
            "movaps [rcx + 0x70], xmm6",
            "movaps [rcx + 0x80], xmm7",
            "movaps [rcx + 0x90], xmm8",
            "movaps [rcx + 0xA0], xmm9",
            "movaps [rcx + 0xB0], xmm10",
            "movaps [rcx + 0xC0], xmm11",
            "movaps [rcx + 0xD0], xmm12",
            "movaps [rcx + 0xE0], xmm13",
            "movaps [rcx + 0xF0], xmm14",
            "movaps [rcx + 0x100], xmm15",
            "mov rax, [r10 + 0x00]",
            "mov gs:[0x08], rax",
            "mov rax, [r10 + 0x08]",
            "mov gs:[0x10], rax",
            "mov rax, [r10 + 0x10]",
            "mov gs:[0x1478], rax",
            "mov rsp, rdx",
            "sub rsp, 0x20",
            "xor ebp, ebp",
            "mov rcx, r8",
            "mov rdx, r9",
            "call r11",
            "ud2",
            "2:",
            "endbr64",
            inout("rcx") save => _,
            inout("rdx") new_rsp => _,
            inout("r8") ctx_ptr => _,
            inout("r9") co_id => _,
            inout("r10") new_tib => _,
            inout("r11") entry_fn => _,
            clobber_abi("win64"),
        );
    }
}

#[cfg(all(feature = "jit", target_arch = "x86_64", target_os = "windows"))]
#[inline(never)]
pub(super) unsafe fn swap_fiber_regs(save: *mut FiberRegs, load: *const FiberRegs) {
    // SAFETY: `save` and `load` point to 16-byte aligned `FiberRegs` with valid Win64 stacks,
    // `xmm6..=xmm15` vectors, and `NT_TIB` stack bounds.
    unsafe {
        core::arch::asm!(
            "mov [rcx + 0x08], rbx",
            "mov [rcx + 0x10], rbp",
            "mov [rcx + 0x18], rdi",
            "mov [rcx + 0x20], rsi",
            "mov [rcx + 0x28], r12",
            "mov [rcx + 0x30], r13",
            "mov [rcx + 0x38], r14",
            "mov [rcx + 0x40], r15",
            "lea rax, [rip + 2f]",
            "mov [rcx + 0x48], rax",
            "mov [rcx + 0x00], rsp",
            "mov rax, gs:[0x08]",
            "mov [rcx + 0x50], rax",
            "mov rax, gs:[0x10]",
            "mov [rcx + 0x58], rax",
            "mov rax, gs:[0x1478]",
            "mov [rcx + 0x60], rax",
            "movaps [rcx + 0x70], xmm6",
            "movaps [rcx + 0x80], xmm7",
            "movaps [rcx + 0x90], xmm8",
            "movaps [rcx + 0xA0], xmm9",
            "movaps [rcx + 0xB0], xmm10",
            "movaps [rcx + 0xC0], xmm11",
            "movaps [rcx + 0xD0], xmm12",
            "movaps [rcx + 0xE0], xmm13",
            "movaps [rcx + 0xF0], xmm14",
            "movaps [rcx + 0x100], xmm15",
            "mov rbx, [rdx + 0x08]",
            "mov rbp, [rdx + 0x10]",
            "mov rdi, [rdx + 0x18]",
            "mov rsi, [rdx + 0x20]",
            "mov r12, [rdx + 0x28]",
            "mov r13, [rdx + 0x30]",
            "mov r14, [rdx + 0x38]",
            "mov r15, [rdx + 0x40]",
            "mov rax, [rdx + 0x50]",
            "mov gs:[0x08], rax",
            "mov rax, [rdx + 0x58]",
            "mov gs:[0x10], rax",
            "mov rax, [rdx + 0x60]",
            "mov gs:[0x1478], rax",
            "movaps xmm6, [rdx + 0x70]",
            "movaps xmm7, [rdx + 0x80]",
            "movaps xmm8, [rdx + 0x90]",
            "movaps xmm9, [rdx + 0xA0]",
            "movaps xmm10, [rdx + 0xB0]",
            "movaps xmm11, [rdx + 0xC0]",
            "movaps xmm12, [rdx + 0xD0]",
            "movaps xmm13, [rdx + 0xE0]",
            "movaps xmm14, [rdx + 0xF0]",
            "movaps xmm15, [rdx + 0x100]",
            "mov rsp, [rdx + 0x00]",
            "jmp qword ptr [rdx + 0x48]",
            "2:",
            "endbr64",
            inout("rcx") save => _,
            inout("rdx") load => _,
            clobber_abi("win64"),
        );
    }
}

#[cfg(all(feature = "jit", target_arch = "aarch64", unix))]
#[inline(never)]
unsafe fn start_fiber_regs(
    save: *mut FiberRegs,
    new_sp: u64,
    ctx_ptr: *mut JitMutatorContext,
    co_id: u64,
    entry_fn: unsafe extern "C" fn(*mut JitMutatorContext, u64) -> !,
) {
    // SAFETY: Saves AAPCS64 callee-saved GPRs/FPRs + resume SP/PC into `save`, switches to
    // 16-byte aligned `new_sp`, and invokes `entry_fn(ctx_ptr, co_id)`.
    unsafe {
        core::arch::asm!(
            "mov x9, sp",
            "adr x10, 2f",
            "stp x9, x10, [x0, #0x00]",
            "stp x19, x20, [x0, #0x10]",
            "stp x21, x22, [x0, #0x20]",
            "stp x23, x24, [x0, #0x30]",
            "stp x25, x26, [x0, #0x40]",
            "stp x27, x28, [x0, #0x50]",
            "stp x29, x30, [x0, #0x60]",
            "stp d8, d9, [x0, #0x70]",
            "stp d10, d11, [x0, #0x80]",
            "stp d12, d13, [x0, #0x90]",
            "stp d14, d15, [x0, #0xA0]",
            "mov sp, x1",
            "mov x29, xzr",
            "mov x30, xzr",
            "mov x0, x2",
            "mov x1, x3",
            "blr x4",
            "brk #1",
            "2:",
            "hint #36",
            inout("x0") save => _,
            inout("x1") new_sp => _,
            inout("x2") ctx_ptr => _,
            inout("x3") co_id => _,
            inout("x4") entry_fn => _,
            clobber_abi("C"),
        );
    }
}

#[cfg(all(feature = "jit", target_arch = "aarch64", unix))]
#[inline(never)]
pub(super) unsafe fn swap_fiber_regs(save: *mut FiberRegs, load: *const FiberRegs) {
    // SAFETY: `save` and `load` point to valid AAPCS64 `FiberRegs` snapshots and live stacks.
    unsafe {
        core::arch::asm!(
            "mov x9, sp",
            "adr x10, 2f",
            "stp x9, x10, [x0, #0x00]",
            "stp x19, x20, [x0, #0x10]",
            "stp x21, x22, [x0, #0x20]",
            "stp x23, x24, [x0, #0x30]",
            "stp x25, x26, [x0, #0x40]",
            "stp x27, x28, [x0, #0x50]",
            "stp x29, x30, [x0, #0x60]",
            "stp d8, d9, [x0, #0x70]",
            "stp d10, d11, [x0, #0x80]",
            "stp d12, d13, [x0, #0x90]",
            "stp d14, d15, [x0, #0xA0]",
            "ldp x9, x10, [x1, #0x00]",
            "ldp x19, x20, [x1, #0x10]",
            "ldp x21, x22, [x1, #0x20]",
            "ldp x23, x24, [x1, #0x30]",
            "ldp x25, x26, [x1, #0x40]",
            "ldp x27, x28, [x1, #0x50]",
            "ldp x29, x30, [x1, #0x60]",
            "ldp d8, d9, [x1, #0x70]",
            "ldp d10, d11, [x1, #0x80]",
            "ldp d12, d13, [x1, #0x90]",
            "ldp d14, d15, [x1, #0xA0]",
            "mov sp, x9",
            "br x10",
            "2:",
            "hint #36",
            inout("x0") save => _,
            inout("x1") load => _,
            clobber_abi("C"),
        );
    }
}

#[cfg(all(feature = "jit", target_arch = "aarch64", target_os = "windows"))]
#[inline(never)]
unsafe fn start_fiber_regs(
    save: *mut FiberRegs,
    new_sp: u64,
    new_tib: *const u64,
    ctx_ptr: *mut JitMutatorContext,
    co_id: u64,
    entry_fn: unsafe extern "C" fn(*mut JitMutatorContext, u64) -> !,
) {
    // SAFETY: Saves AAPCS64 callee-saved GPRs/FPRs plus Windows ARM64 `x18` TEB stack bounds
    // into `save`, installs the coroutine stack bounds, and calls `entry_fn(ctx_ptr, co_id)`.
    unsafe {
        core::arch::asm!(
            "mov x9, sp",
            "adr x10, 2f",
            "stp x9, x10, [x0, #0x00]",
            "stp x19, x20, [x0, #0x10]",
            "stp x21, x22, [x0, #0x20]",
            "stp x23, x24, [x0, #0x30]",
            "stp x25, x26, [x0, #0x40]",
            "stp x27, x28, [x0, #0x50]",
            "stp x29, x30, [x0, #0x60]",
            "stp d8, d9, [x0, #0x70]",
            "stp d10, d11, [x0, #0x80]",
            "stp d12, d13, [x0, #0x90]",
            "stp d14, d15, [x0, #0xA0]",
            "ldp x9, x10, [x18, #0x08]",
            "stp x9, x10, [x0, #0xB0]",
            "ldr x9, [x18, #0x1478]",
            "str x9, [x0, #0xC0]",
            "ldp x9, x10, [x2, #0x00]",
            "stp x9, x10, [x18, #0x08]",
            "ldr x9, [x2, #0x10]",
            "str x9, [x18, #0x1478]",
            "mov sp, x1",
            "mov x29, xzr",
            "mov x30, xzr",
            "mov x0, x3",
            "mov x1, x4",
            "blr x5",
            "brk #1",
            "2:",
            "hint #36",
            inout("x0") save => _,
            inout("x1") new_sp => _,
            inout("x2") new_tib => _,
            inout("x3") ctx_ptr => _,
            inout("x4") co_id => _,
            inout("x5") entry_fn => _,
            clobber_abi("C"),
        );
    }
}

#[cfg(all(feature = "jit", target_arch = "aarch64", target_os = "windows"))]
#[inline(never)]
pub(super) unsafe fn swap_fiber_regs(save: *mut FiberRegs, load: *const FiberRegs) {
    // SAFETY: `save` and `load` point to valid Windows ARM64 `FiberRegs` with live stacks and TEB bounds.
    unsafe {
        core::arch::asm!(
            "mov x9, sp",
            "adr x10, 2f",
            "stp x9, x10, [x0, #0x00]",
            "stp x19, x20, [x0, #0x10]",
            "stp x21, x22, [x0, #0x20]",
            "stp x23, x24, [x0, #0x30]",
            "stp x25, x26, [x0, #0x40]",
            "stp x27, x28, [x0, #0x50]",
            "stp x29, x30, [x0, #0x60]",
            "stp d8, d9, [x0, #0x70]",
            "stp d10, d11, [x0, #0x80]",
            "stp d12, d13, [x0, #0x90]",
            "stp d14, d15, [x0, #0xA0]",
            "ldp x9, x10, [x18, #0x08]",
            "stp x9, x10, [x0, #0xB0]",
            "ldr x9, [x18, #0x1478]",
            "str x9, [x0, #0xC0]",
            "ldp x9, x10, [x1, #0xB0]",
            "stp x9, x10, [x18, #0x08]",
            "ldr x9, [x1, #0xC0]",
            "str x9, [x18, #0x1478]",
            "ldp x9, x10, [x1, #0x00]",
            "ldp x19, x20, [x1, #0x10]",
            "ldp x21, x22, [x1, #0x20]",
            "ldp x23, x24, [x1, #0x30]",
            "ldp x25, x26, [x1, #0x40]",
            "ldp x27, x28, [x1, #0x50]",
            "ldp x29, x30, [x1, #0x60]",
            "ldp d8, d9, [x1, #0x70]",
            "ldp d10, d11, [x1, #0x80]",
            "ldp d12, d13, [x1, #0x90]",
            "ldp d14, d15, [x1, #0xA0]",
            "mov sp, x9",
            "br x10",
            "2:",
            "hint #36",
            inout("x0") save => _,
            inout("x1") load => _,
            clobber_abi("C"),
        );
    }
}

#[cfg(all(feature = "jit", target_arch = "riscv64", unix, target_feature = "d"))]
#[inline(never)]
unsafe fn start_fiber_regs(
    save: *mut FiberRegs,
    new_sp: u64,
    ctx_ptr: *mut JitMutatorContext,
    co_id: u64,
    entry_fn: unsafe extern "C" fn(*mut JitMutatorContext, u64) -> !,
) {
    // SAFETY: Saves LP64D callee-saved GPRs (`s0..=s11`), FPRs (`fs0..=fs11`), stack pointer,
    // and resume label into `save`, switches to 16-byte aligned `new_sp`, and invokes
    // `entry_fn(ctx_ptr, co_id)`.
    unsafe {
        core::arch::asm!(
            "sd sp, 0x00(a0)",
            "lla t0, 2f",
            "sd t0, 0x08(a0)",
            "sd s0, 0x10(a0)",
            "sd s1, 0x18(a0)",
            "sd s2, 0x20(a0)",
            "sd s3, 0x28(a0)",
            "sd s4, 0x30(a0)",
            "sd s5, 0x38(a0)",
            "sd s6, 0x40(a0)",
            "sd s7, 0x48(a0)",
            "sd s8, 0x50(a0)",
            "sd s9, 0x58(a0)",
            "sd s10, 0x60(a0)",
            "sd s11, 0x68(a0)",
            "fsd fs0, 0x70(a0)",
            "fsd fs1, 0x78(a0)",
            "fsd fs2, 0x80(a0)",
            "fsd fs3, 0x88(a0)",
            "fsd fs4, 0x90(a0)",
            "fsd fs5, 0x98(a0)",
            "fsd fs6, 0xA0(a0)",
            "fsd fs7, 0xA8(a0)",
            "fsd fs8, 0xB0(a0)",
            "fsd fs9, 0xB8(a0)",
            "fsd fs10, 0xC0(a0)",
            "fsd fs11, 0xC8(a0)",
            "mv sp, a1",
            "mv s0, zero",
            "mv ra, zero",
            "mv a0, a2",
            "mv a1, a3",
            "jalr ra, a4, 0",
            "unimp",
            "2:",
            inout("a0") save => _,
            inout("a1") new_sp => _,
            inout("a2") ctx_ptr => _,
            inout("a3") co_id => _,
            inout("a4") entry_fn => _,
            clobber_abi("C"),
        );
    }
}

#[cfg(all(feature = "jit", target_arch = "riscv64", unix, target_feature = "d"))]
#[inline(never)]
pub(super) unsafe fn swap_fiber_regs(save: *mut FiberRegs, load: *const FiberRegs) {
    // SAFETY: `save` and `load` point to valid LP64D `FiberRegs` snapshots and live 16-byte stacks.
    unsafe {
        core::arch::asm!(
            "sd sp, 0x00(a0)",
            "lla t0, 2f",
            "sd t0, 0x08(a0)",
            "sd s0, 0x10(a0)",
            "sd s1, 0x18(a0)",
            "sd s2, 0x20(a0)",
            "sd s3, 0x28(a0)",
            "sd s4, 0x30(a0)",
            "sd s5, 0x38(a0)",
            "sd s6, 0x40(a0)",
            "sd s7, 0x48(a0)",
            "sd s8, 0x50(a0)",
            "sd s9, 0x58(a0)",
            "sd s10, 0x60(a0)",
            "sd s11, 0x68(a0)",
            "fsd fs0, 0x70(a0)",
            "fsd fs1, 0x78(a0)",
            "fsd fs2, 0x80(a0)",
            "fsd fs3, 0x88(a0)",
            "fsd fs4, 0x90(a0)",
            "fsd fs5, 0x98(a0)",
            "fsd fs6, 0xA0(a0)",
            "fsd fs7, 0xA8(a0)",
            "fsd fs8, 0xB0(a0)",
            "fsd fs9, 0xB8(a0)",
            "fsd fs10, 0xC0(a0)",
            "fsd fs11, 0xC8(a0)",
            "ld sp, 0x00(a1)",
            "ld t0, 0x08(a1)",
            "ld s0, 0x10(a1)",
            "ld s1, 0x18(a1)",
            "ld s2, 0x20(a1)",
            "ld s3, 0x28(a1)",
            "ld s4, 0x30(a1)",
            "ld s5, 0x38(a1)",
            "ld s6, 0x40(a1)",
            "ld s7, 0x48(a1)",
            "ld s8, 0x50(a1)",
            "ld s9, 0x58(a1)",
            "ld s10, 0x60(a1)",
            "ld s11, 0x68(a1)",
            "fld fs0, 0x70(a1)",
            "fld fs1, 0x78(a1)",
            "fld fs2, 0x80(a1)",
            "fld fs3, 0x88(a1)",
            "fld fs4, 0x90(a1)",
            "fld fs5, 0x98(a1)",
            "fld fs6, 0xA0(a1)",
            "fld fs7, 0xA8(a1)",
            "fld fs8, 0xB0(a1)",
            "fld fs9, 0xB8(a1)",
            "fld fs10, 0xC0(a1)",
            "fld fs11, 0xC8(a1)",
            "jr t0",
            "2:",
            inout("a0") save => _,
            inout("a1") load => _,
            clobber_abi("C"),
        );
    }
}
