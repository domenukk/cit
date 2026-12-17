//! Singleflight shared-error propagation for [`CompileCache`].
//!
//! Unlike [`CompileCache::get_or_try_compile`] (where a failing leader wakes waiters to retry),
//! [`CompileCache::get_or_try_compile_shared_err`] and
//! [`CompileCache::get_or_try_compile_weighted_shared_err`] publish the leader's error as a shared
//! `Arc<E>` so every concurrent waiter receives the same failure **once** without triggering an
//! `N`-way serial retry cascade. Requires no `E: Clone` bound (works directly with non-`Clone`
//! errors such as [`crate::AllocError`]).
#![forbid(unsafe_code)]

use core::any::Any;
use core::hash::Hash;
use core::sync::atomic::Ordering;

use rust_alloc::sync::Arc;

#[cfg(test)]
use super::support::LeaderFault;
use super::{CompileCache, InFlight, InFlightLeaderGuard, InFlightState};

enum SharedLookup<V> {
    Hit(V),
    Wait(Arc<InFlight<V>>),
    Lead(Arc<InFlight<V>>, u64),
}

impl<K: Eq + Hash + Clone, V: Clone, const SHARDS: usize> CompileCache<K, V, SHARDS> {
    /// Arms a one-shot [`LeaderFault`] consumed by the next shared-error compilation leader on
    /// this cache instance.
    #[cfg(test)]
    pub(super) fn arm_leader_fault(&self, fault: LeaderFault) {
        *self.leader_fault.lock() = Some(fault);
    }

    /// Returns a cached value for `key`, or compiles it once via `compile` (weight `0`), sharing
    /// the leader's error as `Arc<E>` across all concurrent waiters so a failing compilation is
    /// not retried `N` times during a stampede.
    ///
    /// # Errors
    /// Returns `Arc<E>` from this thread's compilation or from the concurrent leader it coalesced
    /// onto. Waiters on a panicking leader (or a concurrent caller with a different error type)
    /// wake and retry safely without poisoning the shard.
    pub fn get_or_try_compile_shared_err<E, F>(
        &self,
        hash: u64,
        key: K,
        compile: F,
    ) -> Result<V, Arc<E>>
    where
        E: Send + Sync + 'static,
        F: FnMut() -> Result<V, E>,
    {
        self.get_or_try_compile_weighted_shared_err(hash, key, |_| 0, compile)
    }

    /// Byte-weighted variant of [`Self::get_or_try_compile_shared_err`].
    ///
    /// On a leader failure, the in-flight entry is unlinked before waking waiters, so every
    /// already-attached waiter observes the shared `Arc<E>` once while later callers start a fresh
    /// compilation attempt.
    ///
    /// # Errors
    /// Returns `Arc<E>` from this thread's compilation or from the concurrent leader.
    pub fn get_or_try_compile_weighted_shared_err<E, F, W>(
        &self,
        hash: u64,
        key: K,
        mut weight_fn: W,
        mut compile: F,
    ) -> Result<V, Arc<E>>
    where
        E: Send + Sync + 'static,
        F: FnMut() -> Result<V, E>,
        W: FnMut(&V) -> usize,
    {
        let aligned = &self.shards[Self::shard_index(hash)];
        let shard_lock = &aligned.0;
        {
            let shard = shard_lock.read();
            if let Some(val_ref) = shard.lookup_shared_ref(hash, &key) {
                let out = val_ref.clone();
                drop(shard);
                self.record_hit();
                return Ok(out);
            }
        }
        let limits = self.limits();
        loop {
            let action = {
                let mut shard = shard_lock.write();
                if let Some(val_ref) = shard.lookup_shared_ref(hash, &key) {
                    SharedLookup::Hit(val_ref.clone())
                } else if let Some(existing) = shard.get_inflight(&key) {
                    SharedLookup::Wait(Arc::clone(existing))
                } else {
                    shard.misses = shard.misses.saturating_add(1);
                    let start_epoch = self.invalidation_epoch.load(Ordering::Acquire);
                    let slot = Arc::new(InFlight::new());
                    shard.insert_inflight(key.clone(), Arc::clone(&slot));
                    SharedLookup::Lead(slot, start_epoch)
                }
            };
            match action {
                SharedLookup::Hit(v) => {
                    self.record_hit();
                    return Ok(v);
                }
                SharedLookup::Wait(slot) => {
                    let mut st = slot.state.lock();
                    while matches!(*st, InFlightState::Running) {
                        slot.cvar.wait(&mut st);
                    }
                    match *st {
                        InFlightState::Ready(ref v) => {
                            let out = v.clone();
                            drop(st);
                            aligned.1.fetch_add(1, Ordering::Relaxed);
                            return Ok(out);
                        }
                        InFlightState::FailedShared(ref any_err) => {
                            if let Ok(typed) = Arc::clone(any_err).downcast::<E>() {
                                drop(st);
                                return Err(typed);
                            }
                        }
                        InFlightState::Failed | InFlightState::Running => {}
                    }
                }
                SharedLookup::Lead(slot, start_epoch) => {
                    let guard = InFlightLeaderGuard {
                        shard_lock,
                        invalidation_epoch: &self.invalidation_epoch,
                        l1_epoch: &self.l1_epoch,
                        start_epoch,
                        hash,
                        key: Some(key),
                        slot,
                    };
                    #[cfg(test)]
                    if let Some((erased, typed)) = self.apply_leader_fault::<E>() {
                        guard.complete_err(erased);
                        return Err(typed);
                    }
                    match compile() {
                        Ok(compiled) => {
                            let weight_bytes = weight_fn(&compiled);
                            let out = compiled.clone();
                            let evicted = guard.complete_ok(compiled, weight_bytes, &limits);
                            self.retire_or_drop(evicted);
                            return Ok(out);
                        }
                        Err(err) => {
                            let shared: Arc<E> = Arc::new(err);
                            let erased: Arc<dyn Any + Send + Sync> = Arc::<E>::clone(&shared);
                            guard.complete_err(erased);
                            return Err(shared);
                        }
                    }
                }
            }
        }
    }

    #[cfg(test)]
    fn apply_leader_fault<E: Send + Sync + 'static>(
        &self,
    ) -> Option<(Arc<dyn Any + Send + Sync>, Arc<E>)> {
        let fault = self.leader_fault.lock().take()?;
        if let Some(entered) = fault.entered {
            entered.wait();
        }
        if !fault.hold.is_zero() {
            std::thread::sleep(fault.hold);
        }
        if let Some(release) = fault.release {
            release.wait();
        }
        let erased = fault.error?;
        let Ok(typed) = Arc::clone(&erased).downcast::<E>() else {
            return None;
        };
        Some((erased, typed))
    }
}
