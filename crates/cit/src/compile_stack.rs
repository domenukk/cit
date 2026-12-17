//! Stack headroom guard for JIT compilation (`cit::compile_stack`).
//!
//! JIT compilation recurses over parsed ASTs, IR lowering, middle-end optimization passes, and
//! Cranelift's instruction-selection / e-graph passes (whose frames can consume tens of KiB).
//! When callers invoke a compiler on small-stack OS threads (such as 64 KiB worker pool threads),
//! an unguarded compile can overflow the stack.
//!
//! - [`with_compile_stack`] and [`with_compile_stack_sized`] check remaining OS-thread stack
//!   headroom via `stacker::maybe_grow` (which compares the current stack pointer against the OS
//!   thread's cached stack limit from `pthread_getattr_np` / `GetCurrentThreadStackLimits`) and
//!   transparently switch to a `16 MiB` heap-allocated stack segment on the same OS thread
//!   whenever fewer than `512 KiB` remain.
//! - **Custom user-space fibers / coroutines**: Because `stacker::maybe_grow` only knows the OS
//!   thread's primary stack limit, calling it from a custom `mmap`/`VirtualAlloc` user-space fiber
//!   whose address lies above the OS thread's limit can overestimate remaining headroom and fault
//!   against the fiber's guard page. Callers executing on custom fibers MUST use
//!   [`with_fresh_compile_stack`], which unconditionally calls `stacker::grow` to switch to a fresh
//!   heap stack segment on the same OS thread.
//!
//! Thread-locals (such as pooled Cranelift builder contexts) remain accessible on the same OS
//! thread across both entry points.

/// One kibibyte (`1,024` bytes).
const KIB: usize = 1024;
/// One mebibyte (`1,024 * 1,024` bytes).
const MIB: usize = 1024 * KIB;

/// Minimum remaining stack headroom (`512 KiB`) required to stay on the caller's stack.
///
/// Sized below Rust's default `std::thread::spawn` (`2 MiB`) and Windows (`1 MiB`) thread stacks
/// so standard worker threads stay on the fast path while shallow worker/fiber stacks still grow.
pub const COMPILE_STACK_RED_ZONE_BYTES: usize = 512 * KIB;

/// Size (`16 MiB`) of the temporary stack segment allocated when the caller's stack
/// has fewer than [`COMPILE_STACK_RED_ZONE_BYTES`] remaining.
pub const COMPILE_STACK_BYTES: usize = 16 * MIB;

/// Prevents LLVM from hoisting large stack `alloca`s from `compile` into the caller's prologue
/// ahead of `stacker::maybe_grow`'s headroom check.
#[inline(never)]
fn invoke_compile<R, F: FnOnce() -> R>(compile: F) -> R {
    compile()
}

/// Execute `compile` with at least `red_zone` bytes of remaining OS-thread stack headroom,
/// switching to a fresh `stack_size`-byte heap-allocated stack segment on the same OS thread
/// whenever fewer than `red_zone` bytes remain.
///
/// Relies on `stacker::maybe_grow`'s per-OS-thread stack limit; callers running on custom
/// user-space fibers (`mmap`/`VirtualAlloc` coroutine stacks) must call
/// [`with_fresh_compile_stack`] instead.
///
/// Prefer [`with_compile_stack`] for standard JIT compilation passes on OS threads unless a custom
/// red zone or grown stack size is required.
#[cfg(all(feature = "std", not(target_family = "wasm")))]
#[inline]
pub fn with_compile_stack_sized<R, F: FnOnce() -> R>(
    red_zone: usize,
    stack_size: usize,
    compile: F,
) -> R {
    stacker::maybe_grow(red_zone, stack_size, move || invoke_compile(compile))
}

/// Execute `compile` directly on `wasm32` or `#![no_std]` targets where `stacker` OS-thread stack
/// growth is unavailable.
#[cfg(not(all(feature = "std", not(target_family = "wasm"))))]
#[inline]
pub fn with_compile_stack_sized<R, F: FnOnce() -> R>(
    _red_zone: usize,
    _stack_size: usize,
    compile: F,
) -> R {
    invoke_compile(compile)
}

/// Execute `compile` with at least [`COMPILE_STACK_RED_ZONE_BYTES`] (`512 KiB`) of OS-thread stack
/// headroom, switching to a fresh [`COMPILE_STACK_BYTES`] (`16 MiB`) stack segment on the same OS
/// thread when the caller's OS stack is shallower.
///
/// Callers running on custom user-space fibers or coroutines must use [`with_fresh_compile_stack`]
/// because `stacker::maybe_grow` only tracks the host OS thread's primary stack limit.
#[inline]
pub fn with_compile_stack<R, F: FnOnce() -> R>(compile: F) -> R {
    with_compile_stack_sized(COMPILE_STACK_RED_ZONE_BYTES, COMPILE_STACK_BYTES, compile)
}

/// Unconditionally execute `compile` on a freshly allocated `stack_size`-byte heap stack segment
/// on the same OS thread via `stacker::grow`, bypassing `stacker::maybe_grow`'s OS-thread
/// stack-limit heuristic.
///
/// Required whenever JIT compilation may be triggered from custom user-space fibers or coroutine
/// stacks (e.g. `mmap`/`VirtualAlloc` fiber stacks) whose virtual addresses do not lie within the
/// OS thread's primary stack bounds. On `wasm32` or `#![no_std]` targets this invokes `compile`
/// directly.
#[cfg(all(feature = "std", not(target_family = "wasm")))]
#[inline]
pub fn with_fresh_compile_stack<R, F: FnOnce() -> R>(stack_size: usize, compile: F) -> R {
    stacker::grow(stack_size, move || invoke_compile(compile))
}

/// Execute `compile` directly on `wasm32` or `#![no_std]` targets where `stacker::grow` is
/// unavailable.
#[cfg(not(all(feature = "std", not(target_family = "wasm"))))]
#[inline]
pub fn with_fresh_compile_stack<R, F: FnOnce() -> R>(_stack_size: usize, compile: F) -> R {
    invoke_compile(compile)
}

#[cfg(all(test, feature = "std", not(target_family = "wasm")))]
mod tests {
    use super::{
        with_compile_stack, with_compile_stack_sized, with_fresh_compile_stack,
        COMPILE_STACK_BYTES, COMPILE_STACK_RED_ZONE_BYTES,
    };

    #[test]
    fn with_compile_stack_grows_on_64kib_thread() {
        let handle = std::thread::Builder::new()
            .name(String::from("cit-core-64k-stack"))
            .stack_size(64 * 1024)
            .spawn(|| {
                let outer = 0u64;
                let outer_sp = (&raw const outer).addr();
                with_compile_stack(|| {
                    let inner = 0u64;
                    let inner_sp = (&raw const inner).addr();
                    assert!(
                        outer_sp.abs_diff(inner_sp) > 64 * 1024,
                        "64 KiB thread must spill to a fresh stack segment"
                    );
                    // Exercise > 64 KiB of stack frame on the grown segment.
                    let buf = std::hint::black_box([0xA5u8; 128 * 1024]);
                    usize::from(buf[0]) - 0xA5 + 42
                })
            })
            .expect("spawn 64 KiB thread");
        assert_eq!(handle.join().expect("join 64 KiB thread"), 42);
    }

    #[test]
    fn with_compile_stack_stays_on_2mib_thread_without_spilling() {
        assert_eq!(COMPILE_STACK_RED_ZONE_BYTES, 512 * 1024);
        let handle = std::thread::Builder::new()
            .name(String::from("cit-core-2m-stack"))
            .stack_size(2 * 1024 * 1024)
            .spawn(|| {
                let outer = 0u64;
                let outer_sp = (&raw const outer).addr();
                with_compile_stack(|| {
                    let inner = 0u64;
                    let inner_sp = (&raw const inner).addr();
                    assert!(
                        outer_sp.abs_diff(inner_sp) < 64 * 1024,
                        "2 MiB thread must stay on fast path without spilling (delta={})",
                        outer_sp.abs_diff(inner_sp)
                    );
                    77usize
                })
            })
            .expect("spawn 2 MiB thread");
        assert_eq!(handle.join().expect("join 2 MiB thread"), 77);
    }

    #[test]
    fn with_compile_stack_sized_honors_custom_red_zone() {
        let handle = std::thread::Builder::new()
            .name(String::from("cit-core-custom-rz"))
            .stack_size(2 * 1024 * 1024)
            .spawn(|| {
                let outer = 0u64;
                let outer_sp = (&raw const outer).addr();
                with_compile_stack_sized(4 * 1024 * 1024, 8 * 1024 * 1024, || {
                    let inner = 0u64;
                    let inner_sp = (&raw const inner).addr();
                    assert!(
                        outer_sp.abs_diff(inner_sp) > 64 * 1024,
                        "4 MiB custom red zone on a 2 MiB thread must spill"
                    );
                    99usize
                })
            })
            .expect("spawn 2 MiB custom red zone thread");
        assert_eq!(handle.join().expect("join custom red zone thread"), 99);
    }

    #[test]
    fn with_fresh_compile_stack_always_switches_segment_even_on_2mib_thread() {
        let handle = std::thread::Builder::new()
            .name(String::from("cit-core-fresh-stack"))
            .stack_size(2 * 1024 * 1024)
            .spawn(|| {
                let outer = 0u64;
                let outer_sp = (&raw const outer).addr();
                with_fresh_compile_stack(COMPILE_STACK_BYTES, || {
                    let inner = 0u64;
                    let inner_sp = (&raw const inner).addr();
                    assert!(
                        outer_sp.abs_diff(inner_sp) > 64 * 1024,
                        "with_fresh_compile_stack must unconditionally allocate a fresh segment"
                    );
                    let buf = std::hint::black_box([0x5Au8; 128 * 1024]);
                    usize::from(buf[0]) - 0x5A + 123
                })
            })
            .expect("spawn fresh stack thread");
        assert_eq!(handle.join().expect("join fresh stack thread"), 123);
    }
}
