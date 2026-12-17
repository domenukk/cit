//! Quiescent-State-Based Reclamation (`QsbrDomain`) for safe MTTCG code retirement (`RT-03`).
//!
//! Gates trap-scrubbing (`0xCC` / `udf #0` / `ebreak`) and slab slot reuse behind epoch safepoints
//! so no active vCPU thread can execute half-scrubbed or recycled machine code after an unchain.
//! Uses a single-word `AtomicU64` per worker (`OFFLINE = u64::MAX`, `PIN_UNKNOWN = 0`, or an
//! observed epoch `>= 1`) with `SeqCst` store-load fences, zero `unsafe`, and full Miri safety.

use core::fmt;
#[cfg(not(target_family = "wasm"))]
use core::mem;
use core::sync::atomic::{fence, AtomicBool, AtomicU64, AtomicUsize, Ordering};
use core::time::Duration;

use rust_alloc::boxed::Box;
use rust_alloc::collections::VecDeque;
use rust_alloc::sync::Arc;
use rust_alloc::vec::Vec;
use thiserror::Error;

use crate::sync::{yield_now, MonotonicInstant as Instant, Mutex};

const OFFLINE_EPOCH: u64 = u64::MAX;
const PIN_UNKNOWN_EPOCH: u64 = 0;
const INITIAL_EPOCH: u64 = 1;

#[cfg(feature = "std")]
static NEXT_THREAD_TAG: AtomicU64 = AtomicU64::new(1);
static PROCESS_REGISTERED_QSBR_WORKERS: AtomicUsize = AtomicUsize::new(0);
static PROCESS_EVER_MULTI_THREAD: AtomicBool = AtomicBool::new(false);
static PROCESS_FIRST_WORKER_TID: AtomicU64 = AtomicU64::new(0);

/// Returns a monotonic non-zero 64-bit tag uniquely identifying the calling OS thread (`O(1)` TLS).
#[inline]
#[must_use]
pub(crate) fn current_thread_tag() -> u64 {
    #[cfg(feature = "std")]
    {
        std::thread_local! {
            static TAG: u64 = NEXT_THREAD_TAG.fetch_add(1, Ordering::Relaxed);
        }
        TAG.with(|&t| t)
    }
    #[cfg(not(feature = "std"))]
    {
        crate::platform::current_thread_tag()
    }
}

#[cfg(all(
    not(target_family = "wasm"),
    any(test, not(feature = "std"), all(not(miri), target_os = "linux"))
))]
#[inline]
#[must_use]
pub(crate) fn process_ever_multi_thread() -> bool {
    PROCESS_EVER_MULTI_THREAD.load(Ordering::Acquire)
}

#[cfg(all(
    not(target_family = "wasm"),
    any(test, not(feature = "std"), all(not(miri), target_os = "linux"))
))]
#[inline]
pub(crate) fn latch_process_multi_thread() {
    PROCESS_EVER_MULTI_THREAD.store(true, Ordering::SeqCst);
}

/// Returns `true` when an unattached isolated arena owned exclusively by `arena_owner_tid` has
/// never coexisted with any multi-worker or foreign-thread `QsbrDomain` in this process.
#[cfg(not(target_family = "wasm"))]
#[inline]
#[must_use]
pub(crate) fn process_can_skip_unattached_sync(arena_owner_tid: u64) -> bool {
    if arena_owner_tid == 0 || arena_owner_tid != current_thread_tag() {
        return false;
    }
    if PROCESS_EVER_MULTI_THREAD.load(Ordering::Acquire) {
        return false;
    }
    let first = PROCESS_FIRST_WORKER_TID.load(Ordering::Acquire);
    first == 0 || first == arena_owner_tid
}

/// Returned when a bounded QSBR wait times out while at least one worker remains online at an
/// older epoch.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Error)]
#[error(
    "QSBR grace period timed out waiting for epoch {target_epoch} (min active epoch {min_active})"
)]
pub struct QsbrTimeout {
    /// Epoch that all online workers needed to reach.
    pub target_epoch: u64,
    /// Lowest epoch still pinned by an online worker.
    pub min_active: u64,
}

#[repr(align(64))]
#[derive(Debug)]
struct WorkerSlot {
    claimed: AtomicBool,
    state: AtomicU64,
}

impl WorkerSlot {
    fn new() -> Self {
        Self { claimed: AtomicBool::new(false), state: AtomicU64::new(OFFLINE_EPOCH) }
    }
}

enum DeferredPayload {
    Callback(Box<dyn FnOnce() + Send>),
    #[cfg(not(target_family = "wasm"))]
    Slot(crate::ExecutableSlabSlot),
}

struct DeferredTask {
    safe_epoch: u64,
    payload: DeferredPayload,
}

impl fmt::Debug for DeferredTask {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("DeferredTask").field("safe_epoch", &self.safe_epoch).finish_non_exhaustive()
    }
}

#[repr(align(64))]
#[derive(Debug)]
struct AlignedEpoch(AtomicU64);

#[repr(align(64))]
#[derive(Debug)]
struct AlignedWorkerCount(AtomicUsize);

#[derive(Debug)]
struct QsbrInner {
    global_epoch: AlignedEpoch,
    online_workers: AlignedWorkerCount,
    slots: Mutex<Vec<Arc<WorkerSlot>>>,
    pending: Mutex<VecDeque<DeferredTask>>,
    registered_workers: AtomicUsize,
    owner_thread_tag: AtomicU64,
    ever_multi_thread: AtomicBool,
}

impl QsbrInner {
    #[inline]
    fn latch_multi_thread(&self) {
        self.ever_multi_thread.store(true, Ordering::SeqCst);
        PROCESS_EVER_MULTI_THREAD.store(true, Ordering::SeqCst);
    }

    #[inline]
    fn observe_worker_thread(&self, tid: u64, next_domain_reg: usize, next_proc_reg: usize) {
        if next_domain_reg > 1 {
            self.latch_multi_thread();
        }
        if next_proc_reg > 1 {
            PROCESS_EVER_MULTI_THREAD.store(true, Ordering::SeqCst);
        }
        match self.owner_thread_tag.compare_exchange(0, tid, Ordering::AcqRel, Ordering::Acquire) {
            Ok(_) => {}
            Err(existing) if existing != tid => self.latch_multi_thread(),
            Err(_) => {}
        }
        match PROCESS_FIRST_WORKER_TID.compare_exchange(0, tid, Ordering::AcqRel, Ordering::Acquire)
        {
            Ok(_) => {}
            Err(existing) if existing != tid => {
                PROCESS_EVER_MULTI_THREAD.store(true, Ordering::SeqCst);
            }
            Err(_) => {}
        }
    }
}

/// Epoch-based reclamation domain coordinating MTTCG vCPU threads and deferred JIT slot drops.
#[derive(Debug, Clone)]
pub struct QsbrDomain {
    inner: Arc<QsbrInner>,
}

impl Default for QsbrDomain {
    fn default() -> Self {
        Self::new()
    }
}

impl QsbrDomain {
    /// Creates a new [`QsbrDomain`] starting at epoch `1`.
    #[must_use]
    pub fn new() -> Self {
        Self {
            inner: Arc::new(QsbrInner {
                global_epoch: AlignedEpoch(AtomicU64::new(INITIAL_EPOCH)),
                online_workers: AlignedWorkerCount(AtomicUsize::new(0)),
                slots: Mutex::new(Vec::new()),
                pending: Mutex::new(VecDeque::new()),
                registered_workers: AtomicUsize::new(0),
                owner_thread_tag: AtomicU64::new(0),
                ever_multi_thread: AtomicBool::new(false),
            }),
        }
    }

    /// Returns the number of live [`QsbrWorkerGuard`] handles currently registered on this domain.
    #[inline]
    #[must_use]
    pub fn registered_worker_count(&self) -> usize {
        self.inner.registered_workers.load(Ordering::Acquire)
    }

    #[inline]
    pub(crate) fn same_domain(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.inner, &other.inner)
    }

    /// Returns the number of registered workers currently inside an active [`QsbrWorkerGuard::enter`]
    /// read-side critical section.
    #[inline]
    #[must_use]
    pub fn online_worker_count(&self) -> usize {
        self.inner.online_workers.0.load(Ordering::Acquire)
    }

    /// Returns `true` when cross-CPU `membarrier(PRIVATE_EXPEDITED_SYNC_CORE)` can be safely elided
    /// for live branch patches governed by this domain (at most one reader thread has ever
    /// registered or entered, and if registered it is the calling thread itself).
    #[inline]
    #[must_use]
    pub fn can_skip_cross_core_sync(&self) -> bool {
        if self.inner.ever_multi_thread.load(Ordering::Acquire) {
            return false;
        }
        let reg = self.inner.registered_workers.load(Ordering::Acquire);
        if reg == 0 {
            let owner = self.inner.owner_thread_tag.load(Ordering::Acquire);
            return owner == 0 || owner == current_thread_tag();
        }
        if reg > 1 || self.inner.online_workers.0.load(Ordering::Acquire) > 1 {
            return false;
        }
        self.inner.owner_thread_tag.load(Ordering::Acquire) == current_thread_tag()
    }

    /// Returns the current global epoch counter.
    #[inline]
    #[must_use]
    pub fn current_epoch(&self) -> u64 {
        self.inner.global_epoch.0.load(Ordering::Acquire)
    }

    /// Returns the number of deferred reclamation callbacks currently queued.
    #[must_use]
    pub fn pending_count(&self) -> usize {
        self.inner.pending.lock().len()
    }

    /// Registers a vCPU/worker thread with this domain (starts offline until [`QsbrWorkerGuard::enter`]).
    ///
    /// Dropping the returned [`QsbrWorkerGuard`] automatically marks the worker offline and
    /// releases its slot so crashed or exiting threads never pin reclamation indefinitely.
    #[must_use]
    pub fn register_worker(&self) -> QsbrWorkerGuard {
        let mut slots = self.inner.slots.lock();
        let tid = current_thread_tag();
        let next_dom = self.inner.registered_workers.load(Ordering::Acquire).saturating_add(1);
        let next_proc = PROCESS_REGISTERED_QSBR_WORKERS.load(Ordering::Acquire).saturating_add(1);
        // Latch sticky multi-thread flags BEFORE incrementing `registered_workers` (`P1-3`).
        self.inner.observe_worker_thread(tid, next_dom, next_proc);
        let proc_now = PROCESS_REGISTERED_QSBR_WORKERS.fetch_add(1, Ordering::SeqCst) + 1;
        if proc_now > 1 {
            PROCESS_EVER_MULTI_THREAD.store(true, Ordering::SeqCst);
        }
        let dom_now = self.inner.registered_workers.fetch_add(1, Ordering::SeqCst) + 1;
        if dom_now > 1 {
            self.inner.latch_multi_thread();
        }
        for slot in slots.iter() {
            if !slot.claimed.swap(true, Ordering::AcqRel) {
                slot.state.store(OFFLINE_EPOCH, Ordering::Release);
                return QsbrWorkerGuard {
                    inner: Arc::clone(&self.inner),
                    slot: Arc::clone(slot),
                    cached_epoch: OFFLINE_EPOCH,
                };
            }
        }
        let slot = Arc::new(WorkerSlot::new());
        slot.claimed.store(true, Ordering::Release);
        slots.push(Arc::clone(&slot));
        QsbrWorkerGuard { inner: Arc::clone(&self.inner), slot, cached_epoch: OFFLINE_EPOCH }
    }

    fn enqueue_payload(&self, payload: DeferredPayload) -> u64 {
        let mut pending = self.inner.pending.lock();
        let prev = self.inner.global_epoch.0.fetch_add(1, Ordering::SeqCst);
        debug_assert!(prev < OFFLINE_EPOCH - 1, "QSBR 64-bit epoch counter exhausted");
        let safe_epoch = prev.saturating_add(1);
        pending.push_back(DeferredTask { safe_epoch, payload });
        safe_epoch
    }

    /// Enqueues a deferred reclamation closure to run strictly after every currently online worker
    /// exits or records a quiescent state past the newly bumped epoch.
    ///
    /// Callers must unchain incoming references and revoke CPT handles *before* calling `retire`.
    pub fn retire<F>(&self, reclaim: F) -> u64
    where
        F: FnOnce() + Send + 'static,
    {
        self.enqueue_payload(DeferredPayload::Callback(Box::new(reclaim)))
    }

    /// Enqueues an arbitrary owned `Send + 'static` value (such as an `ExecutableSlabSlot`) to
    /// be dropped strictly after a full QSBR grace period.
    pub fn retire_value<T: Send + 'static>(&self, value: T) -> u64 {
        self.retire(move || drop(value))
    }

    /// Retires an [`ExecutableSlabSlot`](crate::ExecutableSlabSlot) by revoking its forward-edge
    /// CPT handle immediately and deferring trap-scrubbing (`0xCC`/`udf #0`) and free-range reuse
    /// until the QSBR grace period completes (zero closure heap allocation; ready slots are
    /// scrubbed together via [`crate::ExecutableSlabSlot::drop_batch`]).
    #[cfg(not(target_family = "wasm"))]
    pub fn retire_slot(&self, slot: crate::ExecutableSlabSlot) -> u64 {
        slot.revoke_handle_only();
        self.enqueue_payload(DeferredPayload::Slot(slot))
    }

    /// Computes the minimum epoch currently pinned by any online worker (`u64::MAX` when idle).
    #[must_use]
    pub fn min_active_epoch(&self) -> u64 {
        fence(Ordering::SeqCst);
        let slots = self.inner.slots.lock();
        let mut min_ep = OFFLINE_EPOCH;
        for slot in slots.iter() {
            if !slot.claimed.load(Ordering::Acquire) {
                continue;
            }
            let st = slot.state.load(Ordering::Acquire);
            if st < min_ep {
                min_ep = st;
            }
        }
        min_ep
    }

    /// Computes the highest epoch safe to reclaim right now, clamping `OFFLINE_EPOCH` (`u64::MAX`)
    /// to `global_epoch` sampled **before** `min_active_epoch()`'s `SeqCst` fence + slot scan.
    ///
    /// Without this clamp, an idle `u64::MAX` snapshot raced against a concurrent `worker.enter()`
    /// and `retire(slot_y)` could treat `slot_y.safe_epoch <= u64::MAX` as reclaimable while the
    /// newly entered worker is still executing `slot_y`.
    #[must_use]
    fn safe_reclaim_watermark(&self) -> u64 {
        let epoch_snap = self.inner.global_epoch.0.load(Ordering::Acquire);
        self.min_active_epoch().min(epoch_snap)
    }

    /// Runs and removes all queued deferred callbacks whose `safe_epoch <= safe_watermark`
    /// without re-polling worker states (preventing transient `PIN_UNKNOWN_EPOCH` dips from
    /// dropping already-certified grace periods).
    ///
    /// Executes callbacks and batched slot drops **outside** all internal domain locks to prevent
    /// lock-order inversions.
    fn reclaim_up_to(&self, safe_watermark: u64) -> usize {
        let mut ready = Vec::new();
        {
            let mut pending = self.inner.pending.lock();
            while let Some(front) = pending.front() {
                if front.safe_epoch <= safe_watermark {
                    if let Some(task) = pending.pop_front() {
                        ready.push(task);
                    }
                } else {
                    break;
                }
            }
        }
        let count = ready.len();
        #[cfg(not(target_family = "wasm"))]
        let mut ready_slots: Vec<crate::ExecutableSlabSlot> = Vec::new();
        for task in ready {
            match task.payload {
                DeferredPayload::Callback(run) => {
                    #[cfg(not(target_family = "wasm"))]
                    if !ready_slots.is_empty() {
                        crate::ExecutableSlabSlot::drop_batch(mem::take(&mut ready_slots));
                    }
                    run();
                }
                #[cfg(not(target_family = "wasm"))]
                DeferredPayload::Slot(slot) => ready_slots.push(slot),
            }
        }
        #[cfg(not(target_family = "wasm"))]
        if !ready_slots.is_empty() {
            crate::ExecutableSlabSlot::drop_batch(ready_slots);
        }
        count
    }

    /// Runs and removes all queued deferred callbacks whose `safe_epoch <= safe_reclaim_watermark()`.
    ///
    /// Executes callbacks **outside** all internal domain locks to prevent lock-order inversions.
    pub fn try_reclaim(&self) -> usize {
        self.reclaim_up_to(self.safe_reclaim_watermark())
    }

    /// Advances the epoch and yields until every online worker has observed the new epoch, then
    /// reclaims all callbacks eligible at the observed clamped watermark (never re-polling
    /// downward across a concurrent worker's transient `PIN_UNKNOWN_EPOCH`, and never reclaiming
    /// tasks retired after `epoch_snap` when idle).
    ///
    /// # Errors
    /// Returns [`QsbrTimeout`] if `timeout` elapses while a worker remains pinned at an old epoch
    /// (for example if called on a thread whose own [`QsbrWorkerGuard`] is still entered).
    pub fn wait_for_grace_period_timeout(&self, timeout: Duration) -> Result<usize, QsbrTimeout> {
        let target_epoch =
            self.inner.global_epoch.0.fetch_add(1, Ordering::SeqCst).saturating_add(1);
        let deadline = Instant::now().checked_add(timeout);
        loop {
            let watermark = self.safe_reclaim_watermark();
            if watermark >= target_epoch {
                return Ok(self.reclaim_up_to(watermark));
            }
            if deadline.is_some_and(|end| Instant::now() >= end) {
                return Err(QsbrTimeout { target_epoch, min_active: watermark });
            }
            yield_now();
        }
    }

    /// Blocks (yielding) until every online worker has passed a quiescent state past a newly
    /// bumped epoch, then drains all callbacks eligible at the observed clamped watermark.
    pub fn wait_for_grace_period(&self) -> usize {
        let target_epoch =
            self.inner.global_epoch.0.fetch_add(1, Ordering::SeqCst).saturating_add(1);
        loop {
            let watermark = self.safe_reclaim_watermark();
            if watermark >= target_epoch {
                return self.reclaim_up_to(watermark);
            }
            yield_now();
        }
    }
}

/// Per-worker RAII registration inside a [`QsbrDomain`].
///
/// Not `Sync` — each vCPU thread owns its own guard directly.
#[derive(Debug)]
pub struct QsbrWorkerGuard {
    inner: Arc<QsbrInner>,
    slot: Arc<WorkerSlot>,
    cached_epoch: u64,
}

impl QsbrWorkerGuard {
    /// Returns `true` if this worker is currently inside an active JIT read-side critical section.
    #[inline]
    #[must_use]
    pub const fn is_online(&self) -> bool {
        self.cached_epoch != OFFLINE_EPOCH
    }

    /// Enters a QSBR read-side critical section before jumping into compiled JIT code.
    ///
    /// Pins `PIN_UNKNOWN_EPOCH` with a `SeqCst` fence before loading `global_epoch` (`Acquire`),
    /// establishing strict happens-before ordering with every prior unchain + `retire`.
    #[inline]
    pub fn enter(&mut self) {
        if !self.inner.ever_multi_thread.load(Ordering::Relaxed)
            && self.inner.owner_thread_tag.load(Ordering::Acquire) != current_thread_tag()
        {
            self.inner.latch_multi_thread();
        }
        let was_offline = !self.is_online();
        if was_offline {
            self.inner.online_workers.0.fetch_add(1, Ordering::AcqRel);
        }
        self.slot.state.store(PIN_UNKNOWN_EPOCH, Ordering::Relaxed);
        fence(Ordering::SeqCst);
        let epoch = self.inner.global_epoch.0.load(Ordering::Acquire);
        self.slot.state.store(epoch, Ordering::Release);
        self.cached_epoch = epoch;
    }

    /// Records a quiescent safepoint (typically at passage-entry `IcountDecr`) asserting this
    /// worker holds zero raw pointers into previously unchained blocks.
    #[inline]
    pub fn quiescent(&mut self) {
        if !self.is_online() {
            return;
        }
        if !self.inner.ever_multi_thread.load(Ordering::Relaxed)
            && self.inner.owner_thread_tag.load(Ordering::Acquire) != current_thread_tag()
        {
            self.inner.latch_multi_thread();
        }
        let epoch = self.inner.global_epoch.0.load(Ordering::Acquire);
        if epoch != self.cached_epoch {
            self.slot.state.store(epoch, Ordering::Release);
            self.cached_epoch = epoch;
        }
    }

    /// Exits the critical section (e.g. while parked in MMIO, host helper, or idle loop),
    /// immediately unblocking reclamation on this worker's behalf.
    #[inline]
    pub fn exit(&mut self) {
        let was_online = self.is_online();
        self.slot.state.store(OFFLINE_EPOCH, Ordering::Release);
        self.cached_epoch = OFFLINE_EPOCH;
        if was_online {
            self.inner.online_workers.0.fetch_sub(1, Ordering::AcqRel);
        }
    }
}

impl Drop for QsbrWorkerGuard {
    fn drop(&mut self) {
        let was_online = self.is_online();
        self.slot.state.store(OFFLINE_EPOCH, Ordering::Release);
        self.slot.claimed.store(false, Ordering::Release);
        if was_online {
            self.inner.online_workers.0.fetch_sub(1, Ordering::AcqRel);
        }
        self.inner.registered_workers.fetch_sub(1, Ordering::SeqCst);
        PROCESS_REGISTERED_QSBR_WORKERS.fetch_sub(1, Ordering::SeqCst);
    }
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::AtomicUsize;

    use super::*;

    #[test]
    fn qsbr_defers_reclamation_until_all_online_workers_hit_quiescent_or_exit() {
        let domain = QsbrDomain::new();
        let mut w1 = domain.register_worker();
        let mut w2 = domain.register_worker();
        w1.enter();
        w2.enter();

        let reclaimed = Arc::new(AtomicUsize::new(0));
        let flag = Arc::clone(&reclaimed);
        domain.retire(move || {
            flag.fetch_add(1, Ordering::SeqCst);
        });

        assert_eq!(domain.try_reclaim(), 0);
        assert_eq!(reclaimed.load(Ordering::SeqCst), 0);

        w1.quiescent();
        assert_eq!(domain.try_reclaim(), 0, "w2 still pins older epoch");

        assert!(domain.wait_for_grace_period_timeout(Duration::from_millis(5)).is_err());

        w2.exit();
        assert_eq!(domain.try_reclaim(), 1);
        assert_eq!(reclaimed.load(Ordering::SeqCst), 1);
        assert_eq!(domain.pending_count(), 0);
    }

    #[test]
    fn qsbr_multithreaded_miri_safe_epoch_handoff() {
        let domain = QsbrDomain::new();
        let shared = Arc::new(AtomicUsize::new(0));
        let shared_w = Arc::clone(&shared);
        let dom_w = domain.clone();
        let handle = std::thread::spawn(move || {
            let mut guard = dom_w.register_worker();
            for _ in 0..8 {
                guard.enter();
                let _seen = shared_w.load(Ordering::Acquire);
                guard.quiescent();
                guard.exit();
                std::thread::yield_now();
            }
        });

        let freed = Arc::new(AtomicUsize::new(0));
        for step in 1..=8 {
            shared.store(step, Ordering::Release);
            let f = Arc::clone(&freed);
            domain.retire(move || {
                f.fetch_add(1, Ordering::Release);
            });
            domain.try_reclaim();
        }
        handle.join().expect("worker join");
        domain.wait_for_grace_period();
        assert_eq!(freed.load(Ordering::Acquire), 8);
    }

    #[test]
    fn reclaim_up_to_ignores_subsequent_pin_unknown_dip_and_concurrent_wait() {
        let domain = QsbrDomain::new();
        let mut w = domain.register_worker();
        let freed = Arc::new(AtomicUsize::new(0));
        let f1 = Arc::clone(&freed);
        let safe_ep = domain.retire(move || {
            f1.fetch_add(1, Ordering::SeqCst);
        });
        w.enter();
        let observed = domain.min_active_epoch();
        assert!(observed >= safe_ep);
        // Simulate a worker transiently mid-enter (`PIN_UNKNOWN_EPOCH == 0`) right after
        // `wait_for_grace_period` already certified `observed >= safe_ep`.
        w.slot.state.store(PIN_UNKNOWN_EPOCH, Ordering::Release);
        assert_eq!(domain.try_reclaim(), 0, "fresh poll sees PIN_UNKNOWN_EPOCH");
        assert_eq!(domain.reclaim_up_to(observed), 1, "certified watermark must still reclaim");
        assert_eq!(freed.load(Ordering::SeqCst), 1);
        w.exit();

        // Also stress `wait_for_grace_period` concurrently against rapid enter/exit churn.
        let stop = Arc::new(AtomicBool::new(false));
        let stop_w = Arc::clone(&stop);
        let dom_w = domain.clone();
        let spinner = std::thread::spawn(move || {
            let mut guard = dom_w.register_worker();
            while !stop_w.load(Ordering::Relaxed) {
                guard.enter();
                guard.exit();
            }
        });
        let rounds = if cfg!(miri) { 4_usize } else { 40_usize };
        for _ in 0..rounds {
            let flag = Arc::clone(&freed);
            domain.retire(move || {
                flag.fetch_add(1, Ordering::SeqCst);
            });
            let n = domain.wait_for_grace_period();
            assert!(n >= 1, "wait_for_grace_period must reclaim its already-retired task");
            assert_eq!(domain.pending_count(), 0);
        }
        stop.store(true, Ordering::Release);
        spinner.join().expect("spinner join");
        assert_eq!(freed.load(Ordering::SeqCst), 1 + rounds);
    }

    #[test]
    fn idle_watermark_clamped_to_global_epoch_prevents_premature_reclamation() {
        let domain = QsbrDomain::new();
        let mut worker = domain.register_worker();
        // Advance once while idle so `global_epoch == 2`.
        let freed_old = Arc::new(AtomicUsize::new(0));
        let fo = Arc::clone(&freed_old);
        domain.retire(move || {
            fo.fetch_add(1, Ordering::SeqCst);
        });
        assert_eq!(domain.current_epoch(), 2);
        assert_eq!(domain.min_active_epoch(), OFFLINE_EPOCH);

        // Step 1: Reclaimer R1 takes watermark while no workers are online.
        let idle_watermark = domain.safe_reclaim_watermark();
        assert_eq!(idle_watermark, 2, "idle watermark must clamp u64::MAX to global_epoch");

        // Step 2: Worker enters at epoch 2, and R2 retires `slot_y` at safe_epoch 3.
        worker.enter();
        let freed_y = Arc::new(AtomicUsize::new(0));
        let fy = Arc::clone(&freed_y);
        let ep_y = domain.retire(move || {
            fy.fetch_add(1, Ordering::SeqCst);
        });
        assert_eq!(ep_y, 3);

        // Step 3: R1 runs `reclaim_up_to(idle_watermark)` — old task (ep 2) reclaims, but
        // `slot_y` (ep 3) MUST NOT be reclaimed while `worker` is active at epoch 2!
        assert_eq!(domain.reclaim_up_to(idle_watermark), 1);
        assert_eq!(freed_old.load(Ordering::SeqCst), 1);
        assert_eq!(
            freed_y.load(Ordering::SeqCst),
            0,
            "slot_y retired after idle watermark must NOT be reclaimed while worker is online"
        );
        assert_eq!(domain.pending_count(), 1);

        // Once worker crosses quiescent state, `slot_y` reclaims cleanly.
        worker.quiescent();
        assert_eq!(domain.try_reclaim(), 1);
        assert_eq!(freed_y.load(Ordering::SeqCst), 1);
    }

    #[test]
    fn hole_c_multi_worker_latch_is_sticky_across_drop_and_concurrent_register() {
        let d1 = QsbrDomain::new();
        let w1 = d1.register_worker();
        assert!(d1.can_skip_cross_core_sync());

        // Registering and immediately dropping a second worker on `d1` permanently latches
        // `d1.ever_multi_thread = true`.
        let w2 = d1.register_worker();
        assert!(!d1.can_skip_cross_core_sync());
        drop(w2);
        assert_eq!(d1.registered_worker_count(), 1);
        assert!(
            !d1.can_skip_cross_core_sync(),
            "dropping 2nd worker must NOT un-latch d1.ever_multi_thread"
        );
        drop(w1);

        // Registering and dropping a second `QsbrDomain` on another thread permanently latches
        // `PROCESS_EVER_MULTI_THREAD` (`HOLE_C`).
        let d_fresh = QsbrDomain::new();
        let _wf = d_fresh.register_worker();
        let owner_tid = current_thread_tag();
        std::thread::spawn(|| {
            let d_other = QsbrDomain::new();
            let w_other = d_other.register_worker();
            drop(w_other);
            drop(d_other);
        })
        .join()
        .expect("foreign thread join");

        #[cfg(not(target_family = "wasm"))]
        {
            assert!(process_ever_multi_thread());
            assert!(
                !process_can_skip_unattached_sync(owner_tid),
                "foreign-thread QsbrDomain drop must leave process multi-thread latch sticky"
            );
        }

        // Concurrent `register_worker` vs `can_skip_cross_core_sync` (Miri race & TOCTOU check):
        let d_race = QsbrDomain::new();
        let _wr0 = d_race.register_worker();
        let d_race_bg = d_race.clone();
        let bg = std::thread::spawn(move || {
            let mut g = d_race_bg.register_worker();
            g.enter();
            g.exit();
        });
        while !bg.is_finished() {
            let _ = d_race.can_skip_cross_core_sync();
            std::thread::yield_now();
        }
        bg.join().expect("race thread join");
        assert!(!d_race.can_skip_cross_core_sync());
    }
}
