//! Internal hashing, saturating atomic counters, and type-erased eviction hook for `cit::cache`.
#![forbid(unsafe_code)]

use core::any::Any;
use core::hash::{BuildHasher, Hasher};
use core::sync::atomic::{AtomicUsize, Ordering};

use rust_alloc::sync::Arc;
use rust_alloc::vec::Vec;

use crate::sync::{cit_warn, OnceLock};

pub(super) const FMIX_C1: u64 = 0xBF58_476D_1CE4_E5B9;
const FMIX_C2: u64 = 0x94D0_49BB_1331_11EB;

/// Fast single-word SplitMix64 finalizer used to bucket integer/digest keys without re-hashing
/// via `SipHash-1-3`.
#[derive(Debug, Default, Clone, Copy)]
pub(crate) struct U64MixBuildHasher {
    pub(super) seed: u64,
}

pub(crate) struct U64MixHasher(u64);

impl Hasher for U64MixHasher {
    #[inline]
    fn finish(&self) -> u64 {
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(FMIX_C1);
        z = (z ^ (z >> 27)).wrapping_mul(FMIX_C2);
        z ^ (z >> 31)
    }

    #[inline]
    fn write_u32(&mut self, i: u32) {
        self.write_u64(u64::from(i));
    }

    #[inline]
    fn write_u64(&mut self, i: u64) {
        self.0 = (self.0 ^ i).wrapping_mul(FMIX_C1);
    }

    #[inline]
    fn write_usize(&mut self, i: usize) {
        self.write_u64(i as u64);
    }

    fn write(&mut self, bytes: &[u8]) {
        for &b in bytes {
            self.0 = (self.0.rotate_left(8) ^ u64::from(b)).wrapping_mul(FMIX_C1);
        }
    }
}

impl BuildHasher for U64MixBuildHasher {
    type Hasher = U64MixHasher;

    #[inline]
    fn build_hasher(&self) -> Self::Hasher {
        U64MixHasher(self.seed)
    }
}

pub(super) fn atomic_saturating_add(atom: &AtomicUsize, delta: usize) {
    let mut cur = atom.load(Ordering::Relaxed);
    while let Err(actual) = atom.compare_exchange_weak(
        cur,
        cur.saturating_add(delta),
        Ordering::Relaxed,
        Ordering::Relaxed,
    ) {
        cur = actual;
    }
}

pub(super) fn atomic_saturating_sub(atom: &AtomicUsize, delta: usize) {
    let mut cur = atom.load(Ordering::Relaxed);
    while let Err(actual) = atom.compare_exchange_weak(
        cur,
        cur.saturating_sub(delta),
        Ordering::Relaxed,
        Ordering::Relaxed,
    ) {
        cur = actual;
    }
}

/// Safe type-erased off-lock retirement callback avoiding any `'static` bound on `CompileCache<K, V>`.
pub(super) struct EvictionHookEntry<K, V> {
    ctx: Arc<dyn Any + Send + Sync>,
    call: fn(&(dyn Any + Send + Sync), Vec<(K, V)>),
}

impl<K: 'static, V: 'static> EvictionHookEntry<K, V> {
    pub(super) fn new<F: Fn(Vec<(K, V)>) + Send + Sync + 'static>(hook: F) -> Self {
        fn dispatch<K, V, F: Fn(Vec<(K, V)>) + Send + Sync + 'static>(
            ctx: &(dyn Any + Send + Sync),
            evicted: Vec<(K, V)>,
        ) {
            if let Some(f) = (ctx as &dyn Any).downcast_ref::<F>() {
                f(evicted);
            } else {
                cit_warn!("cit: CompileCache eviction hook type mismatch; dropping evicted batch");
            }
        }
        Self { ctx: Arc::new(hook), call: dispatch::<K, V, F> }
    }
}

pub(super) struct EvictionHook<K, V>(OnceLock<EvictionHookEntry<K, V>>);

impl<K, V> EvictionHook<K, V> {
    #[inline]
    pub(super) const fn new() -> Self {
        Self(OnceLock::new())
    }

    pub(super) fn set<F>(&self, hook: F) -> bool
    where
        K: 'static,
        V: 'static,
        F: Fn(Vec<(K, V)>) + Send + Sync + 'static,
    {
        self.0.set(EvictionHookEntry::new(hook)).is_ok()
    }

    #[inline]
    pub(super) fn retire_or_drop(&self, evicted: Vec<(K, V)>) {
        if evicted.is_empty() {
            return;
        }
        if let Some(entry) = self.0.get() {
            (entry.call)(entry.ctx.as_ref(), evicted);
        }
    }
}

impl<K, V> core::fmt::Debug for EvictionHook<K, V> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_tuple("EvictionHook").field(&self.0.get().is_some()).finish()
    }
}

/// Per-cache one-shot perturbation injected into the next singleflight compilation leader in
/// tests, avoiding global mutable state and sleep-based stampede races.
#[cfg(test)]
#[derive(Debug, Default)]
pub(super) struct LeaderFault {
    pub(super) entered: Option<Arc<std::sync::Barrier>>,
    pub(super) release: Option<Arc<std::sync::Barrier>>,
    pub(super) hold: std::time::Duration,
    pub(super) error: Option<Arc<dyn Any + Send + Sync>>,
}
