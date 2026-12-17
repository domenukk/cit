//! Intel SDM Vol. 3A §8.1.3 `INT3`-synchronized cross-modifying-code (`XMC`) protocol for
//! multi-threaded `x86_64` [`crate::HookSiteKind::X86CallRel32Qword`] live patching.
//!
//! Protocol invariants (per patch site `[site_rx, site_rx + 8)` aligned to 8 bytes):
//! 1. Publish the site descriptor in the lock-free, seqlock-protected [`ACTIVE_XMC_SITES`] table
//!    *before* exposing `0xCC` (`INT3`).
//! 2. Atomically replace byte `0` with `0xCC` (`INT3`) and flush before sealing/syncing.
//! 3. Execute cross-core serialization (`membarrier(PRIVATE_EXPEDITED_SYNC_CORE)`) so no peer core
//!    can still be decoding the previous multi-byte instruction. Any peer thread entering `site_rx`
//!    now raises `#BP` (`SIGTRAP`), which [`handle_xmc_trap_action`] resolves wait-free:
//!    - `nop5 <-> call rel32` (or identical opcode/bytes): skips to `site_rx + 5` (`nop3`).
//!    - `call old -> call new`: emulates `call old_target` (pushing `site_rx + 5` to `[RSP - 8]`).
//! 4. Write trailing bytes `1..8` while byte `0` remains `0xCC`, then synchronize all cores again.
//! 5. Atomically replace byte `0` with `new_bytes[0]`, then synchronize all cores a third time so
//!    no peer core can still fetch `0xCC`.
//! 6. Wait for any in-flight `SIGTRAP` handler invocation (`IN_HANDLER_COUNT == 0`) before
//!    clearing the [`ACTIVE_XMC_SITES`] slot so slot reuse can never race a preempted handler.
//!
//! On single-executor/single-threaded paths (`can_skip_cross_core == true`), callers use the
//! single aligned `AtomicU64::store` fast path with zero `SIGTRAP` handler installation.

use core::sync::atomic::{fence, AtomicBool, AtomicU64, AtomicU8, AtomicUsize, Ordering};

use super::ChainError;
use crate::alloc::AllocError;
use crate::ffi::{SyncCoreError, SyncCoreOutcome};

/// `x86_64` single-byte software breakpoint opcode (`INT3`).
pub(crate) const X86_INT3_OPCODE: u8 = 0xCC;
/// Leading opcode byte of `x86_64` 5-byte NOP (`0F 1F 44 00 00`).
pub(crate) const X86_NOP5_LEAD_OPCODE: u8 = 0x0F;
/// Leading opcode byte of `x86_64` near relative `CALL rel32`.
pub(crate) const X86_CALL_REL32_LEAD_OPCODE: u8 = 0xE8;
/// Byte width of the `nop5`/`call rel32` instruction prefix within the 8-byte hook site.
pub(crate) const X86_HOOK_INSN_BYTES: usize = 5;
/// Total naturally aligned byte width of `HookSiteKind::X86CallRel32Qword`.
pub(crate) const X86_HOOK_WORD_BYTES: usize = 8;

const MAX_ACTIVE_XMC_SITES: usize = 64;
/// Maximum number of distinct live slabs that have performed multi-threaded `X86CallRel32Qword`
/// patching simultaneously (slabs are unregistered on `SlabBacking::drop`; exceeding this fails
/// loudly with `ERR_RX_RANGE_TABLE_FULL`).
const MAX_LIVE_XMC_RX_RANGES: usize = 256;
#[cfg(all(
    feature = "std",
    not(miri),
    target_os = "linux",
    target_env = "gnu",
    target_arch = "x86_64"
))]
const MAX_LATE_TRAP_RETRIES: usize = 8;
const SLOT_EMPTY: u8 = 0;
const SLOT_WRITING: u8 = 1;
const SLOT_SKIP_TO_NEXT: u8 = 2;
const SLOT_EMULATE_CALL: u8 = 3;
const MAX_CLAIM_SPINS: usize = 100_000;
const ERR_UNEXPECTED_OPCODE: &str =
    "x86_64 hook site does not start with nop5 (0x0F) or call rel32 (0xE8)";
const ERR_SLOT_TABLE_FULL: &str = "concurrent x86_64 INT3 XMC patch table exhausted";
const ERR_RX_RANGE_TABLE_FULL: &str = "live x86_64 INT3 XMC RX-range registry exhausted";

#[cfg(not(all(
    feature = "std",
    not(miri),
    target_os = "linux",
    target_env = "gnu",
    target_arch = "x86_64"
)))]
const ERR_SIGTRAP_UNSUPPORTED: &str =
    "multi-threaded x86_64 INT3 XMC patching requires Linux glibc SIGTRAP handler support";

/// Action taken by the async-signal-safe `SIGTRAP` handler when a peer thread executes `0xCC`
/// at an in-flight `X86CallRel32Qword` patch site.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum XmcTrapAction {
    /// Skip the 5-byte hook prefix and resume at `next_ip` (`site_rx + 5`, the trailing `nop3`).
    SkipToNext { next_ip: usize },
    /// Emulate the displaced `call rel32` by pushing `ret_addr` onto `[RSP - 8]` and jumping to
    /// `target`.
    EmulateCall { target: usize, ret_addr: usize },
}

/// Resolution produced by the `SIGTRAP` handler for a breakpoint trap.
#[cfg(all(
    feature = "std",
    not(miri),
    target_os = "linux",
    target_env = "gnu",
    target_arch = "x86_64"
))]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ResolvedTrap {
    /// Active in-flight patch matched `ACTIVE_XMC_SITES`.
    Action(XmcTrapAction),
    /// Late trap after the patch already completed and restored a valid lead opcode (`0x0F`/`0xE8`)
    /// inside a live registered `cit` RX slab; rewind `RIP = ip` and re-execute.
    Reexecute { ip: usize },
}

struct ActiveXmcSlot {
    seq: AtomicU64,
    mode: AtomicU8,
    pinned: AtomicBool,
    site_addr: AtomicUsize,
    next_ip: AtomicUsize,
    call_target: AtomicUsize,
}

impl ActiveXmcSlot {
    const fn empty() -> Self {
        Self {
            seq: AtomicU64::new(0),
            mode: AtomicU8::new(SLOT_EMPTY),
            pinned: AtomicBool::new(false),
            site_addr: AtomicUsize::new(0),
            next_ip: AtomicUsize::new(0),
            call_target: AtomicUsize::new(0),
        }
    }
}

struct LiveRxRangeSlot {
    seq: AtomicU64,
    claimed: AtomicBool,
    start: AtomicUsize,
    end: AtomicUsize,
}

impl LiveRxRangeSlot {
    const fn empty() -> Self {
        Self {
            seq: AtomicU64::new(0),
            claimed: AtomicBool::new(false),
            start: AtomicUsize::new(0),
            end: AtomicUsize::new(0),
        }
    }
}

static ACTIVE_XMC_SITES: [ActiveXmcSlot; MAX_ACTIVE_XMC_SITES] =
    [const { ActiveXmcSlot::empty() }; MAX_ACTIVE_XMC_SITES];
static LIVE_XMC_RX_RANGES: [LiveRxRangeSlot; MAX_LIVE_XMC_RX_RANGES] =
    [const { LiveRxRangeSlot::empty() }; MAX_LIVE_XMC_RX_RANGES];
static IN_HANDLER_COUNT: AtomicUsize = AtomicUsize::new(0);
static XMC_TRAPS_HANDLED: AtomicU64 = AtomicU64::new(0);
#[cfg(all(
    feature = "std",
    not(miri),
    target_os = "linux",
    target_env = "gnu",
    target_arch = "x86_64"
))]
static XMC_TRAPS_REWOUND: AtomicU64 = AtomicU64::new(0);

/// Returns the cumulative number of real `0xCC` traps resolved by the `INT3` XMC handler.
#[inline]
#[must_use]
pub fn xmc_traps_handled_count() -> u64 {
    XMC_TRAPS_HANDLED.load(Ordering::Relaxed)
}

/// Returns the cumulative number of late `0xCC` traps rewound to re-execute a completed patch.
#[cfg(all(
    test,
    feature = "std",
    not(miri),
    target_os = "linux",
    target_env = "gnu",
    target_arch = "x86_64"
))]
#[inline]
pub(crate) fn xmc_traps_rewound_count() -> u64 {
    XMC_TRAPS_REWOUND.load(Ordering::Relaxed)
}

/// Returns the number of currently registered in-flight `INT3` XMC patch sites (`0` at rest).
#[inline]
#[must_use]
pub fn active_xmc_site_count() -> usize {
    ACTIVE_XMC_SITES.iter().filter(|slot| slot.mode.load(Ordering::Acquire) != SLOT_EMPTY).count()
}

/// Registers `[rx_start, rx_end)` in [`LIVE_XMC_RX_RANGES`] so late `#BP` traps arriving after
/// `sync #3` and slot release can safely inspect the current lead byte and rewind `RIP`.
pub(crate) fn register_xmc_rx_range(rx_start: usize, rx_end: usize) -> Result<usize, ChainError> {
    if rx_start >= rx_end {
        return Err(ChainError::Alloc(AllocError::Unsupported(ERR_RX_RANGE_TABLE_FULL)));
    }
    for (idx, slot) in LIVE_XMC_RX_RANGES.iter().enumerate() {
        if slot.claimed.compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire).is_ok() {
            let seq_even = slot.seq.load(Ordering::Relaxed);
            slot.seq.store(seq_even.wrapping_add(1), Ordering::Relaxed);
            // Boehm seqlock writer order: prevent data stores from moving before the odd `seq`.
            fence(Ordering::Release);
            slot.start.store(rx_start, Ordering::Relaxed);
            slot.end.store(rx_end, Ordering::Relaxed);
            slot.seq.store(seq_even.wrapping_add(2), Ordering::Release);
            fence(Ordering::SeqCst);
            return Ok(idx);
        }
    }
    Err(ChainError::Alloc(AllocError::Unsupported(ERR_RX_RANGE_TABLE_FULL)))
}

/// Unregisters a slot previously returned by [`register_xmc_rx_range`], waiting for any in-flight
/// `SIGTRAP` handler invocation to exit before returning (preventing UAF on slab unmap).
pub(crate) fn unregister_xmc_rx_range(slot_idx: usize) {
    if slot_idx == usize::MAX {
        return;
    }
    let Some(slot) = LIVE_XMC_RX_RANGES.get(slot_idx) else {
        return;
    };
    let seq_even = slot.seq.load(Ordering::Relaxed);
    slot.seq.store(seq_even.wrapping_add(1), Ordering::Relaxed);
    // Boehm seqlock writer order: prevent clearing stores from moving before the odd `seq`.
    fence(Ordering::Release);
    slot.start.store(0, Ordering::Relaxed);
    slot.end.store(0, Ordering::Relaxed);
    slot.seq.store(seq_even.wrapping_add(2), Ordering::Release);
    // Store-load barrier paired with handler's `IN_HANDLER_COUNT.fetch_add(1, SeqCst)` so no
    // handler can observe the stale `[start, end)` after `IN_HANDLER_COUNT == 0` is read below.
    fence(Ordering::SeqCst);
    while IN_HANDLER_COUNT.load(Ordering::Acquire) != 0 {
        core::hint::spin_loop();
    }
    slot.claimed.store(false, Ordering::Release);
}

#[cfg(all(
    feature = "std",
    not(miri),
    target_os = "linux",
    target_env = "gnu",
    target_arch = "x86_64"
))]
fn is_in_live_xmc_rx_range(addr: usize) -> bool {
    for slot in &LIVE_XMC_RX_RANGES {
        loop {
            let seq1 = slot.seq.load(Ordering::Acquire);
            if (seq1 & 1) != 0 {
                core::hint::spin_loop();
                continue;
            }
            let start = slot.start.load(Ordering::Relaxed);
            let end = slot.end.load(Ordering::Relaxed);
            fence(Ordering::Acquire);
            let seq2 = slot.seq.load(Ordering::Relaxed);
            if seq1 != seq2 {
                continue;
            }
            if start < end && addr >= start && addr < end {
                return true;
            }
            break;
        }
    }
    false
}

/// Computes the linearizable [`XmcTrapAction`] for transitioning `old_word_le -> new_word_le` at
/// `site_rx`, rejecting unexpected leading opcodes loudly.
pub(crate) fn plan_xmc_trap_action(
    site_rx: usize,
    old_word_le: u64,
    new_word_le: u64,
) -> Result<XmcTrapAction, ChainError> {
    let old_bytes = old_word_le.to_le_bytes();
    let new_bytes = new_word_le.to_le_bytes();
    let Some(&old_op) = old_bytes.first() else {
        return Err(ChainError::Alloc(AllocError::Unsupported(ERR_UNEXPECTED_OPCODE)));
    };
    let Some(&new_op) = new_bytes.first() else {
        return Err(ChainError::Alloc(AllocError::Unsupported(ERR_UNEXPECTED_OPCODE)));
    };
    if old_op != X86_NOP5_LEAD_OPCODE && old_op != X86_CALL_REL32_LEAD_OPCODE {
        return Err(ChainError::Alloc(AllocError::Unsupported(ERR_UNEXPECTED_OPCODE)));
    }
    let next_ip = site_rx.wrapping_add(X86_HOOK_INSN_BYTES);
    if old_op == X86_CALL_REL32_LEAD_OPCODE && new_op == X86_CALL_REL32_LEAD_OPCODE {
        let disp_bytes = old_bytes
            .get(1..X86_HOOK_INSN_BYTES)
            .ok_or(ChainError::Alloc(AllocError::Unsupported(ERR_UNEXPECTED_OPCODE)))?;
        let mut disp_arr = [0_u8; 4];
        disp_arr.copy_from_slice(disp_bytes);
        let disp = i32::from_le_bytes(disp_arr);
        let target = (next_ip as i128).wrapping_add(i128::from(disp)) as usize;
        return Ok(XmcTrapAction::EmulateCall { target, ret_addr: next_ip });
    }
    Ok(XmcTrapAction::SkipToNext { next_ip })
}

/// Guard holding a published slot in [`ACTIVE_XMC_SITES`].
///
/// Calling [`Self::release`] waits for `IN_HANDLER_COUNT == 0` before freeing the slot so a
/// preempted `SIGTRAP` handler can never lose its entry due to ABA reuse.
pub(crate) struct ActiveXmcGuard {
    index: usize,
    leaked: bool,
}

impl ActiveXmcGuard {
    fn write_slot_entry(slot: &ActiveXmcSlot, site_rx: usize, action: XmcTrapAction) {
        let (mode, next_ip, call_target) = match action {
            XmcTrapAction::SkipToNext { next_ip } => (SLOT_SKIP_TO_NEXT, next_ip, 0),
            XmcTrapAction::EmulateCall { target, ret_addr } => {
                (SLOT_EMULATE_CALL, ret_addr, target)
            }
        };
        let seq_even = slot.seq.load(Ordering::Relaxed);
        debug_assert_eq!(seq_even & 1, 0, "ActiveXmcSlot seqlock must be even on write entry");
        slot.seq.store(seq_even.wrapping_add(1), Ordering::Relaxed);
        // Boehm seqlock writer order: prevent data stores from moving before odd `seq`.
        fence(Ordering::Release);
        slot.pinned.store(false, Ordering::Relaxed);
        slot.site_addr.store(site_rx, Ordering::Relaxed);
        slot.next_ip.store(next_ip, Ordering::Relaxed);
        slot.call_target.store(call_target, Ordering::Relaxed);
        slot.mode.store(mode, Ordering::Relaxed);
        slot.seq.store(seq_even.wrapping_add(2), Ordering::Release);
        fence(Ordering::SeqCst);
    }

    /// Reclaims an existing `sync #2`-pinned slot for `site_rx` in place (preventing shadowing or
    /// permanent table shrinkage) or claims a fresh empty slot. When `action` is `None`
    /// (`old_op == 0xCC`), keeps the existing pinned trap action intact during recovery.
    fn acquire_or_reuse_pinned(
        site_rx: usize,
        action: Option<XmcTrapAction>,
    ) -> Result<Self, ChainError> {
        for (index, slot) in ACTIVE_XMC_SITES.iter().enumerate() {
            if slot.site_addr.load(Ordering::Acquire) == site_rx
                && slot
                    .pinned
                    .compare_exchange(true, false, Ordering::AcqRel, Ordering::Acquire)
                    .is_ok()
            {
                if slot.site_addr.load(Ordering::Acquire) != site_rx {
                    slot.pinned.store(true, Ordering::Release);
                    continue;
                }
                if let Some(new_action) = action {
                    Self::write_slot_entry(slot, site_rx, new_action);
                }
                return Ok(Self { index, leaked: false });
            }
        }
        let Some(new_action) = action else {
            return Err(ChainError::Alloc(AllocError::Unsupported(ERR_UNEXPECTED_OPCODE)));
        };
        Self::publish_new(site_rx, new_action)
    }

    fn publish_new(site_rx: usize, action: XmcTrapAction) -> Result<Self, ChainError> {
        for _ in 0..MAX_CLAIM_SPINS {
            for (index, slot) in ACTIVE_XMC_SITES.iter().enumerate() {
                if slot
                    .mode
                    .compare_exchange(SLOT_EMPTY, SLOT_WRITING, Ordering::AcqRel, Ordering::Acquire)
                    .is_ok()
                {
                    Self::write_slot_entry(slot, site_rx, action);
                    return Ok(Self { index, leaked: false });
                }
            }
            core::hint::spin_loop();
        }
        Err(ChainError::Alloc(AllocError::Unsupported(ERR_SLOT_TABLE_FULL)))
    }

    pub(crate) fn release(mut self) {
        self.clear_now();
    }

    pub(crate) fn leak_pinned(mut self) {
        if let Some(slot) = ACTIVE_XMC_SITES.get(self.index) {
            slot.pinned.store(true, Ordering::Release);
        }
        self.leaked = true;
    }

    fn clear_now(&mut self) {
        if self.leaked {
            return;
        }
        self.leaked = true;
        // Ensure no in-flight SIGTRAP handler is mid-lookup before reusing this slot.
        while IN_HANDLER_COUNT.load(Ordering::Acquire) != 0 {
            core::hint::spin_loop();
        }
        let Some(slot) = ACTIVE_XMC_SITES.get(self.index) else {
            return;
        };
        let seq_even = slot.seq.load(Ordering::Relaxed);
        debug_assert_eq!(seq_even & 1, 0, "ActiveXmcSlot seqlock must be even on clear entry");
        slot.seq.store(seq_even.wrapping_add(1), Ordering::Relaxed);
        // Boehm seqlock writer order: prevent clearing stores from moving before odd `seq`.
        fence(Ordering::Release);
        slot.pinned.store(false, Ordering::Relaxed);
        slot.site_addr.store(0, Ordering::Relaxed);
        slot.next_ip.store(0, Ordering::Relaxed);
        slot.call_target.store(0, Ordering::Relaxed);
        // Hold `SLOT_WRITING` until the closing even `seq` store is published; storing
        // `SLOT_EMPTY` earlier lets `publish_new` claim the slot while `seq` is odd and latch
        // the seqlock permanently odd (deadlocking `lookup_active_xmc_site` / SIGTRAP handlers).
        slot.mode.store(SLOT_WRITING, Ordering::Relaxed);
        slot.seq.store(seq_even.wrapping_add(2), Ordering::Release);
        slot.mode.store(SLOT_EMPTY, Ordering::Release);
    }
}

impl Drop for ActiveXmcGuard {
    fn drop(&mut self) {
        self.clear_now();
    }
}

/// Async-signal-safe lookup of `trap_addr` (`RIP - 1` on `x86_64` `0xCC`) inside
/// [`ACTIVE_XMC_SITES`].
#[cfg(any(
    test,
    all(
        feature = "std",
        not(miri),
        target_os = "linux",
        target_env = "gnu",
        target_arch = "x86_64"
    )
))]
pub(crate) fn lookup_active_xmc_site(trap_addr: usize) -> Option<XmcTrapAction> {
    for slot in &ACTIVE_XMC_SITES {
        loop {
            let seq1 = slot.seq.load(Ordering::Acquire);
            if (seq1 & 1) != 0 {
                core::hint::spin_loop();
                continue;
            }
            let mode = slot.mode.load(Ordering::Relaxed);
            let site_addr = slot.site_addr.load(Ordering::Relaxed);
            let next_ip = slot.next_ip.load(Ordering::Relaxed);
            let call_target = slot.call_target.load(Ordering::Relaxed);
            fence(Ordering::Acquire);
            let seq2 = slot.seq.load(Ordering::Relaxed);
            if seq1 != seq2 {
                continue;
            }
            if mode == SLOT_EMPTY || mode == SLOT_WRITING || site_addr != trap_addr {
                break;
            }
            return match mode {
                SLOT_SKIP_TO_NEXT => Some(XmcTrapAction::SkipToNext { next_ip }),
                SLOT_EMULATE_CALL => {
                    Some(XmcTrapAction::EmulateCall { target: call_target, ret_addr: next_ip })
                }
                _ => None,
            };
        }
    }
    None
}

/// Async-signal-safe resolution for `trap_addr` (`RIP - 1` on `x86_64` `0xCC`).
///
/// Handles both in-flight traps (matching [`ACTIVE_XMC_SITES`]) and late traps arriving after
/// `sync #3` and slot release (e.g., when a peer thread was preempted inside Linux `do_int3_user`
/// before incrementing `IN_HANDLER_COUNT`) by checking [`LIVE_XMC_RX_RANGES`] and rewinding `RIP`
/// whenever the current lead opcode is already a complete `nop5` (`0x0F`) or `call rel32` (`0xE8`).
#[cfg(all(
    feature = "std",
    not(miri),
    target_os = "linux",
    target_env = "gnu",
    target_arch = "x86_64"
))]
fn resolve_xmc_trap(trap_addr: usize) -> Option<ResolvedTrap> {
    for _ in 0..MAX_LATE_TRAP_RETRIES {
        if let Some(act) = lookup_active_xmc_site(trap_addr) {
            return Some(ResolvedTrap::Action(act));
        }
        if !is_in_live_xmc_rx_range(trap_addr) {
            return None;
        }
        fence(Ordering::SeqCst);
        // SAFETY: `trap_addr` lies inside a live registered `cit` RX slab kept mapped until
        // `IN_HANDLER_COUNT == 0` in `unregister_xmc_rx_range`.
        let cur_byte = unsafe { core::ptr::read_volatile(trap_addr as *const u8) };
        if cur_byte == X86_NOP5_LEAD_OPCODE || cur_byte == X86_CALL_REL32_LEAD_OPCODE {
            return Some(ResolvedTrap::Reexecute { ip: trap_addr });
        }
        if cur_byte != X86_INT3_OPCODE {
            return None;
        }
        fence(Ordering::SeqCst);
        if let Some(act) = lookup_active_xmc_site(trap_addr) {
            return Some(ResolvedTrap::Action(act));
        }
        // SAFETY: same live-range invariant as above; distinguishes a back-to-back patch finishing
        // from a genuine non-XMC `0xCC` instruction.
        let cur_byte_after = unsafe { core::ptr::read_volatile(trap_addr as *const u8) };
        if cur_byte_after == X86_INT3_OPCODE {
            return None;
        }
    }
    None
}

/// Executes the 3-barrier Intel SDM Vol. 3A §8.1.3 `INT3` XMC byte-patching sequence on `bytes`.
///
/// `flush_fn(len)` flushes `[0..len)` after each write; `sync_fn()` issues cross-core
/// serialization (`membarrier(PRIVATE_EXPEDITED_SYNC_CORE)` in production).
///
/// Error safety:
/// - If `sync #1` fails before bytes `1..8` are modified, byte `0` is atomically restored to
///   `old_bytes[0]` and the [`ActiveXmcGuard`] is released (late traps rewind via
///   [`LIVE_XMC_RX_RANGES`]).
/// - If `sync #2` fails while byte `0` is still `0xCC` and bytes `1..8` already changed, the
///   [`ActiveXmcGuard`] stays pinned (`leak_pinned`) and future patches to that site fail loudly.
/// - If `sync #3` fails after byte `0` already holds `new_bytes[0]`, the error is returned loudly
///   while the slot is safely released (no stale `EmulateCall` shadowing; any late trap observing
///   `new_bytes[0]` rewinds cleanly via [`LIVE_XMC_RX_RANGES`]).
pub(crate) fn run_x86_xmc_protocol(
    bytes: &[AtomicU8; X86_HOOK_WORD_BYTES],
    site_rx: usize,
    old_word_le: u64,
    new_word_le: u64,
    mut flush_fn: impl FnMut(usize),
    mut sync_fn: impl FnMut() -> Result<SyncCoreOutcome, SyncCoreError>,
) -> Result<SyncCoreOutcome, ChainError> {
    let old_bytes = old_word_le.to_le_bytes();
    let new_bytes = new_word_le.to_le_bytes();
    let Some(&old_op) = old_bytes.first() else {
        return Err(ChainError::Alloc(AllocError::Unsupported(ERR_UNEXPECTED_OPCODE)));
    };
    let Some(&new_op) = new_bytes.first() else {
        return Err(ChainError::Alloc(AllocError::Unsupported(ERR_UNEXPECTED_OPCODE)));
    };
    let Some(lead_byte) = bytes.first() else {
        return Err(ChainError::Alloc(AllocError::Unsupported(ERR_UNEXPECTED_OPCODE)));
    };

    let recovering_pinned_int3 = old_op == X86_INT3_OPCODE;
    let action = if recovering_pinned_int3 {
        None
    } else {
        Some(plan_xmc_trap_action(site_rx, old_word_le, new_word_le)?)
    };
    let guard = ActiveXmcGuard::acquire_or_reuse_pinned(site_rx, action)?;

    if !recovering_pinned_int3 {
        // Step 1: atomically expose `0xCC` (INT3) at byte 0.
        lead_byte.store(X86_INT3_OPCODE, Ordering::Release);
        flush_fn(1);

        // Step 2: synchronize all executing cores before modifying bytes 1..8.
        if let Err(err) = sync_fn() {
            lead_byte.store(old_op, Ordering::Release);
            flush_fn(1);
            guard.release();
            return Err(ChainError::CoreSync(err));
        }
    }

    // Step 3: update trailing bytes 1..8 while byte 0 stays `0xCC`.
    for (idx, &val) in new_bytes.iter().enumerate().skip(1) {
        if let Some(dst) = bytes.get(idx) {
            dst.store(val, Ordering::Release);
        }
    }
    flush_fn(X86_HOOK_WORD_BYTES);

    // Step 4: synchronize all executing cores so bytes 1..8 are visible before byte 0 changes.
    if let Err(err) = sync_fn() {
        guard.leak_pinned();
        crate::sync::cit_warn!(
            "cit: x86_64 INT3 XMC sync #2 failed at {site_rx:#x}; leaving 0xCC guard active: {err}"
        );
        return Err(ChainError::CoreSync(err));
    }

    // Step 5: atomically replace byte 0 with the new instruction opcode.
    lead_byte.store(new_op, Ordering::Release);
    flush_fn(X86_HOOK_WORD_BYTES);

    // Step 6: synchronize all executing cores so no core still fetches `0xCC`.
    let res = sync_fn();
    guard.release();
    res.map_err(ChainError::CoreSync)
}

#[cfg(all(
    feature = "std",
    not(miri),
    target_os = "linux",
    target_env = "gnu",
    target_arch = "x86_64"
))]
mod linux_sigtrap {
    use std::os::raw::{c_int, c_void};
    use std::sync::OnceLock;

    use super::{
        resolve_xmc_trap, ResolvedTrap, XmcTrapAction, IN_HANDLER_COUNT, XMC_TRAPS_HANDLED,
        XMC_TRAPS_REWOUND,
    };
    use crate::alloc::AllocError;
    use crate::chaining::ChainError;
    use crate::ffi::linux_x86_sigtrap::{
        sigaction, tgkill_self_sigtrap, write_stderr_signal_safe, SigAction, SigInfoHeader,
        UContextX86_64, REG_RIP, REG_RSP, SA_ONSTACK, SA_RESTART, SA_SIGINFO, SIGTRAP, SIG_DFL,
        SIG_IGN, SI_KERNEL, TRAP_BRKPT,
    };

    static OLD_SIGTRAP: OnceLock<SigAction> = OnceLock::new();
    static INSTALL_RESULT: OnceLock<Result<(), i32>> = OnceLock::new();
    #[cfg(test)]
    static PRE_LOOKUP_HOOK: std::sync::atomic::AtomicPtr<()> =
        std::sync::atomic::AtomicPtr::new(core::ptr::null_mut());
    #[cfg(test)]
    static PRE_LOOKUP_TARGET: std::sync::atomic::AtomicUsize =
        std::sync::atomic::AtomicUsize::new(0);

    #[cfg(test)]
    pub(crate) fn set_pre_lookup_hook_for_test(target: usize, hook: Option<fn()>) {
        PRE_LOOKUP_TARGET.store(target, std::sync::atomic::Ordering::Release);
        let ptr = hook.map_or(core::ptr::null_mut(), |f| (f as *const ()).cast_mut());
        PRE_LOOKUP_HOOK.store(ptr, std::sync::atomic::Ordering::Release);
    }

    /// Installs the process-wide `SIGTRAP` handler once, saving the previous disposition strictly
    /// before replacing it so unrelated traps chain cleanly.
    pub(super) fn ensure_sigtrap_handler() -> Result<(), ChainError> {
        let res = *INSTALL_RESULT.get_or_init(|| {
            let mut prev = SigAction::ZEROED;
            // SAFETY: querying the existing `SIGTRAP` handler into a properly aligned `SigAction`.
            if unsafe { sigaction(SIGTRAP, core::ptr::null(), &raw mut prev) } != 0 {
                return Err(std::io::Error::last_os_error().raw_os_error().unwrap_or(-1));
            }
            if OLD_SIGTRAP.set(prev).is_err() {
                return Err(-1);
            }
            let mut act = SigAction::ZEROED;
            act.sa_sigaction = (xmc_sigtrap_handler as *const ()).addr();
            act.sa_flags = SA_SIGINFO | SA_ONSTACK | SA_RESTART;
            // SAFETY: installing our async-signal-safe `SIGTRAP` handler after saving `OLD_SIGTRAP`.
            if unsafe { sigaction(SIGTRAP, &raw const act, core::ptr::null_mut()) } != 0 {
                return Err(std::io::Error::last_os_error().raw_os_error().unwrap_or(-1));
            }
            Ok(())
        });
        res.map_err(|_errno| {
            ChainError::Alloc(AllocError::Unsupported(
                "failed to install Linux x86_64 SIGTRAP handler for INT3 XMC",
            ))
        })
    }

    unsafe fn chain_previous_sigtrap(sig: c_int, info: *mut c_void, uctx: *mut c_void) {
        let Some(&old) = OLD_SIGTRAP.get() else {
            // SAFETY: restoring default `SIGTRAP` delivery when no previous handler was recorded.
            unsafe { tgkill_self_sigtrap() };
            return;
        };
        if old.sa_sigaction == SIG_IGN {
            return;
        }
        if old.sa_sigaction == SIG_DFL {
            const ERR_RESTORE_DFL: &[u8] =
                b"cit: sigaction(SIG_DFL) failed while chaining SIGTRAP\n";
            let dfl = SigAction::ZEROED;
            // SAFETY: restoring `SIG_DFL` and re-delivering `SIGTRAP` to the calling thread.
            unsafe {
                if sigaction(SIGTRAP, &raw const dfl, core::ptr::null_mut()) != 0 {
                    write_stderr_signal_safe(ERR_RESTORE_DFL);
                }
                tgkill_self_sigtrap();
            }
            return;
        }
        if (old.sa_flags & SA_SIGINFO) != 0 {
            // SAFETY: `old.sa_sigaction` is a valid saved 3-arg `SA_SIGINFO` handler.
            let f: extern "C" fn(c_int, *mut c_void, *mut c_void) =
                unsafe { core::mem::transmute(old.sa_sigaction) };
            f(sig, info, uctx);
        } else {
            // SAFETY: `old.sa_sigaction` is a valid saved 1-arg signal handler.
            let f: extern "C" fn(c_int) = unsafe { core::mem::transmute(old.sa_sigaction) };
            f(sig);
        }
    }

    extern "C" fn xmc_sigtrap_handler(sig: c_int, info: *mut c_void, uctx_raw: *mut c_void) {
        if !info.is_null() && !uctx_raw.is_null() {
            // SAFETY: Linux guarantees `info` points to `siginfo_t` whose leading fields match
            // `SigInfoHeader`, and `uctx_raw` points to a writable `UContextX86_64`.
            let si_code = unsafe { (*info.cast::<SigInfoHeader>()).si_code };
            if si_code == SI_KERNEL || si_code == TRAP_BRKPT {
                // SAFETY: `uctx_raw` points to the kernel-pushed `ucontext_t` frame.
                let gregs = unsafe { &mut (*uctx_raw.cast::<UContextX86_64>()).gregs };
                let trap_addr = (gregs[REG_RIP] as usize).wrapping_sub(1);
                #[cfg(test)]
                {
                    if PRE_LOOKUP_TARGET.load(std::sync::atomic::Ordering::Acquire) == trap_addr {
                        let ptr = PRE_LOOKUP_HOOK.load(std::sync::atomic::Ordering::Acquire);
                        if !ptr.is_null() {
                            // SAFETY: test hook is a valid `fn()` pointer set for this exact test.
                            let hook: fn() = unsafe { core::mem::transmute(ptr) };
                            hook();
                        }
                    }
                }
                IN_HANDLER_COUNT.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
                let resolved = resolve_xmc_trap(trap_addr);
                if let Some(res) = resolved {
                    match res {
                        ResolvedTrap::Action(XmcTrapAction::SkipToNext { next_ip }) => {
                            gregs[REG_RIP] = next_ip as u64;
                            XMC_TRAPS_HANDLED.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                        }
                        ResolvedTrap::Action(XmcTrapAction::EmulateCall { target, ret_addr }) => {
                            let new_sp = gregs[REG_RSP].wrapping_sub(8);
                            // SAFETY: `site_rx` held a `call rel32`, so `[rsp - 8, rsp)` is the
                            // exact return-address stack slot the hardware instruction writes.
                            unsafe {
                                core::ptr::write_unaligned(new_sp as *mut u64, ret_addr as u64);
                            }
                            gregs[REG_RSP] = new_sp;
                            gregs[REG_RIP] = target as u64;
                            XMC_TRAPS_HANDLED.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                        }
                        ResolvedTrap::Reexecute { ip } => {
                            gregs[REG_RIP] = ip as u64;
                            XMC_TRAPS_HANDLED.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                            XMC_TRAPS_REWOUND.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                        }
                    }
                    IN_HANDLER_COUNT.fetch_sub(1, std::sync::atomic::Ordering::Release);
                    return;
                }
                IN_HANDLER_COUNT.fetch_sub(1, std::sync::atomic::Ordering::Release);
            }
        }
        // SAFETY: unrecognized trap; chain transparently to the saved disposition.
        unsafe { chain_previous_sigtrap(sig, info, uctx_raw) };
    }
}

#[cfg(all(
    test,
    feature = "std",
    not(miri),
    target_os = "linux",
    target_env = "gnu",
    target_arch = "x86_64"
))]
pub(crate) fn set_pre_lookup_hook_for_test(target: usize, hook: Option<fn()>) {
    linux_sigtrap::set_pre_lookup_hook_for_test(target, hook);
}

/// Ensures the host OS `SIGTRAP` handler required for multi-threaded `x86_64` `INT3` XMC is
/// installed, failing loudly on unsupported platforms.
pub(crate) fn ensure_sigtrap_handler_available() -> Result<(), ChainError> {
    #[cfg(all(
        feature = "std",
        not(miri),
        target_os = "linux",
        target_env = "gnu",
        target_arch = "x86_64"
    ))]
    {
        linux_sigtrap::ensure_sigtrap_handler()
    }
    #[cfg(not(all(
        feature = "std",
        not(miri),
        target_os = "linux",
        target_env = "gnu",
        target_arch = "x86_64"
    )))]
    {
        Err(ChainError::Alloc(AllocError::Unsupported(ERR_SIGTRAP_UNSUPPORTED)))
    }
}

#[cfg(all(test, target_arch = "x86_64"))]
mod tests {
    use super::*;
    use core::cell::RefCell;

    use rust_alloc::vec::Vec;

    fn make_bytes(word_le: u64) -> [AtomicU8; X86_HOOK_WORD_BYTES] {
        word_le.to_le_bytes().map(AtomicU8::new)
    }

    fn snapshot_bytes(bytes: &[AtomicU8; X86_HOOK_WORD_BYTES]) -> [u8; X86_HOOK_WORD_BYTES] {
        bytes.each_ref().map(|b| b.load(Ordering::Acquire))
    }

    #[test]
    fn xmc_protocol_executes_all_three_sdm_barriers_without_torn_state() {
        let site_rx = 0x1000_0000_usize;
        let old_nop = u64::from_le_bytes([0x0F, 0x1F, 0x44, 0x00, 0x00, 0x0F, 0x1F, 0x00]);
        let new_call = u64::from_le_bytes([0xE8, 0x11, 0x22, 0x33, 0x44, 0x0F, 0x1F, 0x00]);
        let mem = make_bytes(old_nop);
        let snapshots = RefCell::new(Vec::new());

        let outcome = run_x86_xmc_protocol(
            &mem,
            site_rx,
            old_nop,
            new_call,
            |_| {},
            || {
                snapshots.borrow_mut().push(snapshot_bytes(&mem));
                Ok(SyncCoreOutcome::Membarrier)
            },
        )
        .expect("xmc protocol succeeds");

        assert_eq!(outcome, SyncCoreOutcome::Membarrier);
        let snaps = snapshots.into_inner();
        assert_eq!(snaps.len(), 3);
        // Barrier 1: INT3 at byte 0, old trailing bytes untouched.
        assert_eq!(snaps[0], [0xCC, 0x1F, 0x44, 0x00, 0x00, 0x0F, 0x1F, 0x00]);
        // Barrier 2: INT3 still at byte 0, new trailing bytes visible.
        assert_eq!(snaps[1], [0xCC, 0x11, 0x22, 0x33, 0x44, 0x0F, 0x1F, 0x00]);
        // Barrier 3: complete new call instruction visible.
        assert_eq!(snaps[2], [0xE8, 0x11, 0x22, 0x33, 0x44, 0x0F, 0x1F, 0x00]);
        assert_eq!(lookup_active_xmc_site(site_rx), None);
    }

    #[test]
    fn xmc_protocol_rolls_back_on_sync1_failure_and_pins_int3_on_sync2_failure() {
        let old_nop = u64::from_le_bytes([0x0F, 0x1F, 0x44, 0x00, 0x00, 0x0F, 0x1F, 0x00]);
        let new_call = u64::from_le_bytes([0xE8, 0xAA, 0xBB, 0xCC, 0xDD, 0x0F, 0x1F, 0x00]);

        // Failure at barrier 1 restores byte 0 and releases the active slot cleanly.
        let mem1 = make_bytes(old_nop);
        let site1 = 0x2000_0000;
        let err1 = run_x86_xmc_protocol(
            &mem1,
            site1,
            old_nop,
            new_call,
            |_| {},
            || Err(SyncCoreError::MembarrierFailed { raw_errno: Some(1) }),
        )
        .expect_err("sync #1 failure must propagate");
        assert!(matches!(err1, ChainError::CoreSync(SyncCoreError::MembarrierFailed { .. })));
        assert_eq!(snapshot_bytes(&mem1), old_nop.to_le_bytes());
        assert_eq!(lookup_active_xmc_site(site1), None);

        // Failure at barrier 2 leaves `0xCC` active and pins the slot (never exposes torn bytes).
        let mem2 = make_bytes(old_nop);
        let mut step = 0_usize;
        let site2 = 0x2000_1000;
        let err2 = run_x86_xmc_protocol(
            &mem2,
            site2,
            old_nop,
            new_call,
            |_| {},
            || {
                step += 1;
                if step == 2 {
                    Err(SyncCoreError::MembarrierFailed { raw_errno: Some(38) })
                } else {
                    Ok(SyncCoreOutcome::Membarrier)
                }
            },
        )
        .expect_err("sync #2 failure must propagate");
        assert!(matches!(err2, ChainError::CoreSync(SyncCoreError::MembarrierFailed { .. })));
        assert_eq!(snapshot_bytes(&mem2)[0], X86_INT3_OPCODE);
        assert_eq!(
            lookup_active_xmc_site(site2),
            Some(XmcTrapAction::SkipToNext { next_ip: site2 + 5 })
        );
        // A subsequent patch targeting the pinned site recovers and reclaims the SAME slot in place
        // (zero shadowing, zero permanent table shrinkage).
        let pinned_idx = ACTIVE_XMC_SITES
            .iter()
            .position(|slot| slot.site_addr.load(Ordering::Acquire) == site2)
            .expect("pinned slot exists");
        let recovered_word = u64::from_le_bytes(snapshot_bytes(&mem2));
        assert_eq!(recovered_word as u8, X86_INT3_OPCODE);
        let recovered = run_x86_xmc_protocol(
            &mem2,
            site2,
            recovered_word,
            new_call,
            |_| {},
            || Ok(SyncCoreOutcome::Membarrier),
        )
        .expect("subsequent patch recovers and reclaims sync #2-pinned slot");
        assert_eq!(recovered, SyncCoreOutcome::Membarrier);
        assert_eq!(snapshot_bytes(&mem2), new_call.to_le_bytes());
        assert_eq!(ACTIVE_XMC_SITES[pinned_idx].mode.load(Ordering::Acquire), SLOT_EMPTY);
        assert_eq!(lookup_active_xmc_site(site2), None);
    }

    #[test]
    fn xmc_protocol_sync3_failure_releases_slot_without_shadowing() {
        let old_nop = u64::from_le_bytes([0x0F, 0x1F, 0x44, 0x00, 0x00, 0x0F, 0x1F, 0x00]);
        let new_call = u64::from_le_bytes([0xE8, 0x12, 0x34, 0x56, 0x78, 0x0F, 0x1F, 0x00]);
        let mem = make_bytes(old_nop);
        let site = 0x2000_2000;
        let mut step = 0_usize;
        let err = run_x86_xmc_protocol(
            &mem,
            site,
            old_nop,
            new_call,
            |_| {},
            || {
                step += 1;
                if step == 3 {
                    Err(SyncCoreError::MembarrierFailed { raw_errno: Some(1) })
                } else {
                    Ok(SyncCoreOutcome::Membarrier)
                }
            },
        )
        .expect_err("sync #3 failure must propagate");
        assert!(matches!(err, ChainError::CoreSync(SyncCoreError::MembarrierFailed { .. })));
        assert_eq!(snapshot_bytes(&mem), new_call.to_le_bytes());
        assert_eq!(lookup_active_xmc_site(site), None);
    }

    #[test]
    fn plan_xmc_trap_action_emulates_call_retarget_and_rejects_bad_opcode() {
        let site = 0x3000_0000_usize;
        let old_nop = u64::from_le_bytes([0x0F, 0x1F, 0x44, 0x00, 0x00, 0x0F, 0x1F, 0x00]);
        let call_a = u64::from_le_bytes([0xE8, 0x10, 0x00, 0x00, 0x00, 0x0F, 0x1F, 0x00]);
        let call_b = u64::from_le_bytes([0xE8, 0x20, 0x00, 0x00, 0x00, 0x0F, 0x1F, 0x00]);
        assert_eq!(
            plan_xmc_trap_action(site, old_nop, call_a).expect("nop->call"),
            XmcTrapAction::SkipToNext { next_ip: site + 5 }
        );
        assert_eq!(
            plan_xmc_trap_action(site, call_a, old_nop).expect("call->nop"),
            XmcTrapAction::SkipToNext { next_ip: site + 5 }
        );
        assert_eq!(
            plan_xmc_trap_action(site, call_a, call_b).expect("call->call"),
            XmcTrapAction::EmulateCall { target: site + 5 + 0x10, ret_addr: site + 5 }
        );
        let bad = u64::from_le_bytes([0x90; 8]);
        assert!(plan_xmc_trap_action(site, bad, call_a).is_err());
    }
}
