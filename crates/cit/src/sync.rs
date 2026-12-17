//! Synchronization, hashing collections, monotonic timing, and diagnostic macros shared across
//! `std` and `#![no_std]` + `alloc` builds of `cit`.

#[cfg(not(feature = "std"))]
use core::cell::UnsafeCell;
#[cfg(not(feature = "std"))]
use core::fmt;
#[cfg(not(feature = "std"))]
use core::mem::MaybeUninit;
#[cfg(not(feature = "std"))]
use core::ops::{Deref, DerefMut};
#[cfg(not(feature = "std"))]
use core::sync::atomic::{AtomicBool, AtomicU64, AtomicU8, AtomicUsize, Ordering};
use core::time::Duration;

pub(crate) use hashbrown::{HashMap as RawHashMap, HashSet as RawHashSet};
pub(crate) use rustc_hash::FxBuildHasher;

/// Default hash map using `hashbrown` + `FxBuildHasher` (identical on `std` and `no_std`).
pub(crate) type HashMap<K, V, S = FxBuildHasher> = RawHashMap<K, V, S>;
/// Default hash set using `hashbrown` + `FxBuildHasher` (identical on `std` and `no_std`).
pub(crate) type HashSet<K, S = FxBuildHasher> = RawHashSet<K, S>;

/// Emits a non-fatal diagnostic message (`eprintln!` on `std`, registered bare-metal log hook or
/// no-op on `no_std`).
#[cfg(feature = "std")]
macro_rules! cit_warn {
    ($($arg:tt)*) => {{
        ::std::eprintln!($($arg)*);
    }};
}

/// Emits a non-fatal diagnostic message (`eprintln!` on `std`, registered bare-metal log hook or
/// no-op on `no_std`).
#[cfg(not(feature = "std"))]
macro_rules! cit_warn {
    ($($arg:tt)*) => {{
        crate::platform::emit_warn(core::format_args!($($arg)*));
    }};
}

/// Aborts fail-closed after logging a fatal W^X invariant violation (`std::process::abort` on
/// `std`, `panic!` on `no_std` where kernels build with `panic = "abort"`).
#[cfg(all(feature = "std", not(target_family = "wasm")))]
macro_rules! cit_fatal {
    ($($arg:tt)*) => {{
        ::std::eprintln!($($arg)*);
        ::std::process::abort();
    }};
}

/// Aborts fail-closed after logging a fatal W^X invariant violation (`std::process::abort` on
/// `std`, `panic!` on `no_std` where kernels build with `panic = "abort"`).
#[cfg(all(not(feature = "std"), not(target_family = "wasm")))]
macro_rules! cit_fatal {
    ($($arg:tt)*) => {{
        panic!($($arg)*);
    }};
}

#[cfg(not(target_family = "wasm"))]
pub(crate) use cit_fatal;
pub(crate) use cit_warn;

#[cfg(feature = "std")]
pub(crate) use parking_lot::{Condvar, RwLock};
#[cfg(feature = "std")]
pub use parking_lot::{Mutex, MutexGuard};
#[cfg(feature = "std")]
pub(crate) use std::sync::OnceLock;
#[cfg(feature = "std")]
pub(crate) use std::thread::yield_now;

/// Monotonic timestamp abstraction unifying `std::time::Instant` (`std`) and
/// [`crate::platform::monotonic_nanos`] (`no_std`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) struct MonotonicInstant {
    #[cfg(feature = "std")]
    inner: std::time::Instant,
    #[cfg(not(feature = "std"))]
    nanos: u64,
}

impl MonotonicInstant {
    #[inline]
    #[must_use]
    pub(crate) fn now() -> Self {
        #[cfg(feature = "std")]
        {
            Self { inner: std::time::Instant::now() }
        }
        #[cfg(not(feature = "std"))]
        {
            Self { nanos: crate::platform::monotonic_nanos() }
        }
    }

    #[cfg(not(all(target_arch = "wasm32", target_os = "unknown")))]
    #[inline]
    #[must_use]
    pub(crate) fn elapsed(self) -> Duration {
        #[cfg(feature = "std")]
        {
            self.inner.elapsed()
        }
        #[cfg(not(feature = "std"))]
        {
            Duration::from_nanos(crate::platform::monotonic_nanos().saturating_sub(self.nanos))
        }
    }

    #[inline]
    #[must_use]
    pub(crate) fn checked_add(self, duration: Duration) -> Option<Self> {
        #[cfg(feature = "std")]
        {
            self.inner.checked_add(duration).map(|inner| Self { inner })
        }
        #[cfg(not(feature = "std"))]
        {
            let delta = u64::try_from(duration.as_nanos()).ok()?;
            self.nanos.checked_add(delta).map(|nanos| Self { nanos })
        }
    }
}

#[cfg(not(feature = "std"))]
#[inline]
pub(crate) fn yield_now() {
    crate::platform::yield_now();
}

// ─── `#![no_std]` Atomic Spin Primitives ─────────────────────────────────────

/// Lightweight `#![no_std]` spin mutex used when `feature = "std"` is disabled.
#[cfg(not(feature = "std"))]
pub struct Mutex<T: ?Sized> {
    locked: AtomicBool,
    data: UnsafeCell<T>,
}

#[cfg(not(feature = "std"))]
// SAFETY: Mutual exclusion via `locked: AtomicBool` guarantees exclusive access to `T`.
unsafe impl<T: ?Sized + Send> Send for Mutex<T> {}
#[cfg(not(feature = "std"))]
// SAFETY: Concurrent callers synchronize through `locked: AtomicBool`.
unsafe impl<T: ?Sized + Send> Sync for Mutex<T> {}

#[cfg(not(feature = "std"))]
impl<T> Mutex<T> {
    /// Creates a new unlocked mutex wrapping `val`.
    #[inline]
    #[must_use]
    pub const fn new(val: T) -> Self {
        Self { locked: AtomicBool::new(false), data: UnsafeCell::new(val) }
    }
}

#[cfg(not(feature = "std"))]
impl<T: ?Sized> Mutex<T> {
    /// Acquires the mutex, yielding cooperatively via [`crate::platform::BareMetalExecOps`] while contended.
    #[inline]
    pub fn lock(&self) -> MutexGuard<'_, T> {
        while self
            .locked
            .compare_exchange_weak(false, true, Ordering::Acquire, Ordering::Relaxed)
            .is_err()
        {
            while self.locked.load(Ordering::Relaxed) {
                yield_now();
            }
        }
        MutexGuard { lock: self }
    }

    /// Attempts to acquire the mutex without blocking.
    #[inline]
    pub fn try_lock(&self) -> Option<MutexGuard<'_, T>> {
        if self.locked.compare_exchange(false, true, Ordering::Acquire, Ordering::Relaxed).is_ok() {
            Some(MutexGuard { lock: self })
        } else {
            None
        }
    }
}

#[cfg(not(feature = "std"))]
impl<T: ?Sized + fmt::Debug> fmt::Debug for Mutex<T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self.try_lock() {
            Some(guard) => f.debug_tuple("Mutex").field(&&*guard).finish(),
            None => f.debug_tuple("Mutex").field(&"<locked>").finish(),
        }
    }
}

/// RAII lock guard returned by [`Mutex::lock`] in `#![no_std]` builds.
#[cfg(not(feature = "std"))]
pub struct MutexGuard<'a, T: ?Sized> {
    lock: &'a Mutex<T>,
}

#[cfg(not(feature = "std"))]
impl<T: ?Sized> Deref for MutexGuard<'_, T> {
    type Target = T;
    #[inline]
    fn deref(&self) -> &T {
        // SAFETY: `MutexGuard` holds the `locked` bit exclusively.
        unsafe { &*self.lock.data.get() }
    }
}

#[cfg(not(feature = "std"))]
impl<T: ?Sized> DerefMut for MutexGuard<'_, T> {
    #[inline]
    fn deref_mut(&mut self) -> &mut T {
        // SAFETY: `MutexGuard` holds the `locked` bit exclusively.
        unsafe { &mut *self.lock.data.get() }
    }
}

#[cfg(not(feature = "std"))]
impl<T: ?Sized> Drop for MutexGuard<'_, T> {
    #[inline]
    fn drop(&mut self) {
        self.lock.locked.store(false, Ordering::Release);
    }
}

#[cfg(not(feature = "std"))]
pub(crate) struct Condvar {
    epoch: AtomicU64,
}

#[cfg(not(feature = "std"))]
impl Condvar {
    #[inline]
    #[must_use]
    pub(crate) const fn new() -> Self {
        Self { epoch: AtomicU64::new(0) }
    }

    #[inline]
    pub(crate) fn notify_all(&self) {
        self.epoch.fetch_add(1, Ordering::Release);
    }

    #[inline]
    pub(crate) fn wait<T: ?Sized>(&self, guard: &mut MutexGuard<'_, T>) {
        struct RelockGuard<'a, T: ?Sized>(&'a Mutex<T>);
        impl<T: ?Sized> Drop for RelockGuard<'_, T> {
            fn drop(&mut self) {
                while self
                    .0
                    .locked
                    .compare_exchange_weak(false, true, Ordering::Acquire, Ordering::Relaxed)
                    .is_err()
                {
                    while self.0.locked.load(Ordering::Relaxed) {
                        core::hint::spin_loop();
                    }
                }
            }
        }

        let seen = self.epoch.load(Ordering::Acquire);
        let lock = guard.lock;
        lock.locked.store(false, Ordering::Release);
        let _relock = RelockGuard(lock);
        while self.epoch.load(Ordering::Acquire) == seen {
            yield_now();
        }
    }
}

#[cfg(not(feature = "std"))]
impl fmt::Debug for Condvar {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Condvar").field("epoch", &self.epoch.load(Ordering::Relaxed)).finish()
    }
}

#[cfg(not(feature = "std"))]
const RWLOCK_WRITER: usize = usize::MAX;

#[cfg(not(feature = "std"))]
pub(crate) struct RwLock<T: ?Sized> {
    state: AtomicUsize,
    data: UnsafeCell<T>,
}

#[cfg(not(feature = "std"))]
// SAFETY: `RwLock` permits shared `&T` (`T: Sync`) or exclusive `&mut T` (`T: Send`).
unsafe impl<T: ?Sized + Send> Send for RwLock<T> {}
#[cfg(not(feature = "std"))]
// SAFETY: Concurrent readers require `T: Sync`, writers require `T: Send`.
unsafe impl<T: ?Sized + Send + Sync> Sync for RwLock<T> {}

#[cfg(not(feature = "std"))]
impl<T> RwLock<T> {
    #[inline]
    #[must_use]
    pub(crate) const fn new(val: T) -> Self {
        Self { state: AtomicUsize::new(0), data: UnsafeCell::new(val) }
    }
}

#[cfg(not(feature = "std"))]
impl<T: ?Sized> RwLock<T> {
    #[inline]
    pub(crate) fn read(&self) -> RwLockReadGuard<'_, T> {
        loop {
            let cur = self.state.load(Ordering::Relaxed);
            if cur != RWLOCK_WRITER && cur < RWLOCK_WRITER - 1 {
                if self
                    .state
                    .compare_exchange_weak(cur, cur + 1, Ordering::Acquire, Ordering::Relaxed)
                    .is_ok()
                {
                    return RwLockReadGuard { lock: self };
                }
            } else {
                yield_now();
            }
        }
    }

    #[cfg(test)]
    #[inline]
    pub(crate) fn try_read(&self) -> Option<RwLockReadGuard<'_, T>> {
        let mut cur = self.state.load(Ordering::Relaxed);
        loop {
            if cur == RWLOCK_WRITER || cur >= RWLOCK_WRITER - 1 {
                return None;
            }
            match self.state.compare_exchange_weak(
                cur,
                cur + 1,
                Ordering::Acquire,
                Ordering::Relaxed,
            ) {
                Ok(_) => return Some(RwLockReadGuard { lock: self }),
                Err(next) => cur = next,
            }
        }
    }

    #[inline]
    pub(crate) fn write(&self) -> RwLockWriteGuard<'_, T> {
        while self
            .state
            .compare_exchange_weak(0, RWLOCK_WRITER, Ordering::Acquire, Ordering::Relaxed)
            .is_err()
        {
            while self.state.load(Ordering::Relaxed) != 0 {
                yield_now();
            }
        }
        RwLockWriteGuard { lock: self }
    }

    #[cfg(test)]
    #[inline]
    pub(crate) fn try_write(&self) -> Option<RwLockWriteGuard<'_, T>> {
        if self
            .state
            .compare_exchange(0, RWLOCK_WRITER, Ordering::Acquire, Ordering::Relaxed)
            .is_ok()
        {
            Some(RwLockWriteGuard { lock: self })
        } else {
            None
        }
    }
}

#[cfg(not(feature = "std"))]
impl<T: ?Sized + fmt::Debug> fmt::Debug for RwLock<T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_tuple("RwLock").field(&self.state.load(Ordering::Relaxed)).finish()
    }
}

#[cfg(not(feature = "std"))]
pub(crate) struct RwLockReadGuard<'a, T: ?Sized> {
    lock: &'a RwLock<T>,
}

#[cfg(not(feature = "std"))]
impl<T: ?Sized> Deref for RwLockReadGuard<'_, T> {
    type Target = T;
    #[inline]
    fn deref(&self) -> &T {
        // SAFETY: Reader count > 0 prevents any writer from holding `&mut T`.
        unsafe { &*self.lock.data.get() }
    }
}

#[cfg(not(feature = "std"))]
impl<T: ?Sized> Drop for RwLockReadGuard<'_, T> {
    #[inline]
    fn drop(&mut self) {
        self.lock.state.fetch_sub(1, Ordering::Release);
    }
}

#[cfg(not(feature = "std"))]
pub(crate) struct RwLockWriteGuard<'a, T: ?Sized> {
    lock: &'a RwLock<T>,
}

#[cfg(not(feature = "std"))]
impl<T: ?Sized> Deref for RwLockWriteGuard<'_, T> {
    type Target = T;
    #[inline]
    fn deref(&self) -> &T {
        // SAFETY: Writer holds exclusive `RWLOCK_WRITER` state.
        unsafe { &*self.lock.data.get() }
    }
}

#[cfg(not(feature = "std"))]
impl<T: ?Sized> DerefMut for RwLockWriteGuard<'_, T> {
    #[inline]
    fn deref_mut(&mut self) -> &mut T {
        // SAFETY: Writer holds exclusive `RWLOCK_WRITER` state.
        unsafe { &mut *self.lock.data.get() }
    }
}

#[cfg(not(feature = "std"))]
impl<T: ?Sized> Drop for RwLockWriteGuard<'_, T> {
    #[inline]
    fn drop(&mut self) {
        self.lock.state.store(0, Ordering::Release);
    }
}

#[cfg(not(feature = "std"))]
const ONCE_UNINIT: u8 = 0;
#[cfg(not(feature = "std"))]
const ONCE_RUNNING: u8 = 1;
#[cfg(not(feature = "std"))]
const ONCE_INIT: u8 = 2;

#[cfg(not(feature = "std"))]
pub(crate) struct OnceLock<T> {
    state: AtomicU8,
    value: UnsafeCell<MaybeUninit<T>>,
}

#[cfg(not(feature = "std"))]
// SAFETY: Initialized at most once under `ONCE_RUNNING` before `Release` publishing `ONCE_INIT`.
unsafe impl<T: Send> Send for OnceLock<T> {}
#[cfg(not(feature = "std"))]
// SAFETY: Shared `&T` is exposed only after `Acquire` observes `ONCE_INIT`.
unsafe impl<T: Send + Sync> Sync for OnceLock<T> {}

#[cfg(not(feature = "std"))]
impl<T> OnceLock<T> {
    #[inline]
    #[must_use]
    pub(crate) const fn new() -> Self {
        Self { state: AtomicU8::new(ONCE_UNINIT), value: UnsafeCell::new(MaybeUninit::uninit()) }
    }

    #[inline]
    pub(crate) fn get(&self) -> Option<&T> {
        if self.state.load(Ordering::Acquire) == ONCE_INIT {
            // SAFETY: `ONCE_INIT` guarantees `self.value` is initialized and immutable.
            Some(unsafe { (*self.value.get()).assume_init_ref() })
        } else {
            None
        }
    }

    pub(crate) fn set(&self, val: T) -> Result<(), T> {
        loop {
            match self.state.compare_exchange(
                ONCE_UNINIT,
                ONCE_RUNNING,
                Ordering::Acquire,
                Ordering::Acquire,
            ) {
                Ok(_) => {
                    // SAFETY: This caller exclusively won the `ONCE_UNINIT -> ONCE_RUNNING` transition.
                    unsafe { (*self.value.get()).write(val) };
                    self.state.store(ONCE_INIT, Ordering::Release);
                    return Ok(());
                }
                Err(ONCE_RUNNING) => yield_now(),
                Err(_) => return Err(val),
            }
        }
    }

    pub(crate) fn get_or_init<F: FnOnce() -> T>(&self, f: F) -> &T {
        if let Some(v) = self.get() {
            return v;
        }
        if self
            .state
            .compare_exchange(ONCE_UNINIT, ONCE_RUNNING, Ordering::Acquire, Ordering::Relaxed)
            .is_ok()
        {
            struct ResetGuard<'a>(&'a AtomicU8);
            impl Drop for ResetGuard<'_> {
                fn drop(&mut self) {
                    self.0.store(ONCE_UNINIT, Ordering::Release);
                }
            }
            let guard = ResetGuard(&self.state);
            let val = f();
            // SAFETY: This caller exclusively owns `ONCE_RUNNING`.
            unsafe { (*self.value.get()).write(val) };
            core::mem::forget(guard);
            self.state.store(ONCE_INIT, Ordering::Release);
            // SAFETY: Just initialized and published `ONCE_INIT`.
            return unsafe { (*self.value.get()).assume_init_ref() };
        }
        loop {
            match self.state.load(Ordering::Acquire) {
                ONCE_INIT => {
                    // SAFETY: `ONCE_INIT` guarantees initialization completed.
                    return unsafe { (*self.value.get()).assume_init_ref() };
                }
                ONCE_RUNNING => yield_now(),
                _ => return self.get_or_init(f),
            }
        }
    }
}

#[cfg(not(feature = "std"))]
impl<T: fmt::Debug> fmt::Debug for OnceLock<T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self.get() {
            Some(v) => f.debug_tuple("OnceLock").field(v).finish(),
            None => f.debug_tuple("OnceLock").field(&"<uninit>").finish(),
        }
    }
}

#[cfg(not(feature = "std"))]
impl<T> Drop for OnceLock<T> {
    fn drop(&mut self) {
        if *self.state.get_mut() == ONCE_INIT {
            // SAFETY: Exclusive `&mut self` and `ONCE_INIT` guarantee initialized `T`.
            unsafe { self.value.get_mut().assume_init_drop() };
        }
    }
}

#[cfg(all(test, not(feature = "std")))]
mod tests {
    use super::{OnceLock, RwLock};
    use std::sync::{Arc, Barrier};

    #[test]
    fn rwlock_try_read_and_try_write_enforce_mutual_exclusion() {
        let lock = RwLock::new(10_u32);
        {
            let r1 = lock.try_read().expect("first reader");
            let r2 = lock.try_read().expect("second concurrent reader");
            assert_eq!(*r1 + *r2, 20);
            assert!(lock.try_write().is_none(), "writer must fail while readers hold lock");
        }
        {
            let mut w = lock.try_write().expect("writer after readers drop");
            *w = 77;
            assert!(lock.try_read().is_none(), "reader must fail while writer holds lock");
            assert!(lock.try_write().is_none(), "second writer must fail");
        }
        assert_eq!(*lock.read(), 77);
    }

    #[test]
    fn oncelock_set_waits_for_concurrent_initializer_before_returning_err() {
        let cell = Arc::new(OnceLock::<u64>::new());
        let entered = Arc::new(Barrier::new(2));
        let release = Arc::new(Barrier::new(2));

        let cell_bg = Arc::clone(&cell);
        let entered_bg = Arc::clone(&entered);
        let release_bg = Arc::clone(&release);
        let init_thread = std::thread::spawn(move || {
            let v = cell_bg.get_or_init(|| {
                entered_bg.wait();
                release_bg.wait();
                42
            });
            assert_eq!(*v, 42);
        });

        entered.wait();
        let cell_setter = Arc::clone(&cell);
        let set_thread = std::thread::spawn(move || {
            let res = cell_setter.set(99);
            assert_eq!(res, Err(99));
            // Must observe initialized value immediately after `set` returns `Err`.
            assert_eq!(cell_setter.get(), Some(&42));
        });

        std::thread::yield_now();
        release.wait();
        init_thread.join().expect("init join");
        set_thread.join().expect("set join");
    }
}
