//! OS / bare-metal platform FFI layer for `cit`.
//!
//! - Under `feature = "std"`: host POSIX/Win32/Apple Silicon W^X syscalls (`std_os`).
//! - Under `not(feature = "std")`: pluggable [`crate::platform::BareMetalExecOps`] bridge (`nostd_os`).

use thiserror::Error;

/// Error returned when cross-core instruction-stream serialization cannot be guaranteed for a
/// multi-threaded process (never silently degraded to a local-only memory fence).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Error)]
pub enum SyncCoreError {
    /// Linux/Android `membarrier(REGISTER_PRIVATE_EXPEDITED_SYNC_CORE)` is unavailable or denied.
    #[error("membarrier(REGISTER_PRIVATE_EXPEDITED_SYNC_CORE) unavailable (errno={raw_errno:?})")]
    MembarrierUnavailable {
        /// Raw OS `errno` reported by the registration syscall, if known.
        raw_errno: Option<i32>,
    },
    /// Linux/Android `membarrier(PRIVATE_EXPEDITED_SYNC_CORE)` failed at runtime.
    #[error("membarrier(PRIVATE_EXPEDITED_SYNC_CORE) failed (errno={raw_errno:?})")]
    MembarrierFailed {
        /// Raw OS `errno` reported by the barrier syscall, if known.
        raw_errno: Option<i32>,
    },
    /// The host OS or bare-metal backend provides no implemented cross-core instruction-stream
    /// serialization primitive for multi-threaded processes.
    #[error("cross-core instruction-stream serialization is unsupported on this multi-threaded platform")]
    UnsupportedPlatform,
}

/// Result of requesting cross-thread instruction-stream serialization (`RT-03`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum SyncCoreOutcome {
    /// Serialized all running peer threads via Linux `membarrier(PRIVATE_EXPEDITED_SYNC_CORE)`,
    /// Windows `FlushProcessWriteBuffers`, or `BareMetalExecOps::sync_core`.
    Membarrier,
    /// Elided the cross-CPU `membarrier(SYNC_CORE)` IPI because at most one worker thread owns or
    /// executes the target arena/QSBR domain (or the process is strictly single-threaded), and a
    /// local I-cache flush + `SeqCst` fence + serializing instruction completed.
    SingleWorkerSkip,
    /// Legacy no-op sentinel returned when a batch/unchain call modified zero live code sites.
    /// Multi-threaded cross-core serialization failures now return `Err(SyncCoreError)`.
    FallbackFence,
}

/// Serializes the calling CPU's instruction fetch stream (Intel SDM Vol. 3A §9.1.3 `CPUID`,
/// ARMv8-A `ISB`, RISC-V `fence.i`, s390x `bcr 14, 0`).
#[inline]
pub(crate) fn serialize_local_instruction_stream() {
    #[cfg(not(miri))]
    {
        #[cfg(target_arch = "x86_64")]
        {
            // CPUID leaf 0 is an architectural serializing instruction on all x86_64 CPUs
            // (Intel SDM Vol. 3A §9.1.3); `core::arch::x86_64::__cpuid` preserves RBX.
            core::hint::black_box(core::arch::x86_64::__cpuid(0));
        }
        #[cfg(target_arch = "aarch64")]
        {
            // SAFETY: `isb` flushes the local pipeline after cross-thread code visibility.
            unsafe { core::arch::asm!("isb", options(nostack, preserves_flags)) };
        }
        #[cfg(target_arch = "riscv64")]
        {
            // SAFETY: `fence.i` synchronizes the calling hart's instruction stream.
            unsafe { core::arch::asm!("fence.i", options(nostack, preserves_flags)) };
        }
        #[cfg(target_arch = "s390x")]
        {
            // SAFETY: `bcr 14, 0` performs a full serialization on s390x.
            unsafe { core::arch::asm!("bcr 14, 0", options(nostack, preserves_flags)) };
        }
    }
}

#[cfg(feature = "std")]
mod std_os;
#[cfg(feature = "std")]
pub use self::std_os::*;

#[cfg(not(feature = "std"))]
mod nostd_os;
#[cfg(not(feature = "std"))]
pub use self::nostd_os::*;
