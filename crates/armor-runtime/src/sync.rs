//! A spin lock whose waiters run a callback while they spin. Every Armor
//! lock spin is an ack-only wait (spec §3.5, §5.5): the callback acks
//! flushes on the waiting thread's poll word and never suspends.
//!
//! Backoff: a waiter spins [`SPIN_BEFORE_YIELD`] times (`spin_loop`: a
//! `yield` hint), then calls the host's yield hook between attempts, so a
//! holder that was preempted or sits in a syscall gets the core back instead
//! of N waiters burning theirs. The hook is a plain function the host
//! installs once ([`set_yield_hook`]: `NtYieldExecution` in both DLLs, no new
//! import; `sched_yield` / `std::thread::yield_now` elsewhere). Without one
//! the waiter keeps spinning, as before.

use core::cell::UnsafeCell;
use core::ops::{Deref, DerefMut};
use core::sync::atomic::{AtomicBool, AtomicPtr, Ordering};

/// Spins before a waiter starts calling the yield hook (~1-2 µs on the
/// target cores: longer than a typical critical section).
pub const SPIN_BEFORE_YIELD: u32 = 128;

/// The host's yield call, as a `fn()` pointer (null: none).
static YIELD_HOOK: AtomicPtr<()> = AtomicPtr::new(core::ptr::null_mut());

/// Install the host's "give up the CPU" call for lock waiters. It must be
/// safe on every thread that takes an Armor lock, fault handlers included
/// (`NtYieldExecution`, `sched_yield`).
pub fn set_yield_hook(f: fn()) {
    YIELD_HOOK.store(f as *mut (), Ordering::Release);
}

/// Spin, or after [`SPIN_BEFORE_YIELD`] rounds call the yield hook.
#[inline]
pub fn backoff(spins: &mut u32) {
    if *spins < SPIN_BEFORE_YIELD {
        *spins += 1;
        core::hint::spin_loop();
        return;
    }
    let p = YIELD_HOOK.load(Ordering::Acquire);
    if p.is_null() {
        core::hint::spin_loop();
    } else {
        // SAFETY: only `set_yield_hook` stores here, always a `fn()`.
        let f: fn() = unsafe { core::mem::transmute::<*mut (), fn()>(p) };
        f();
    }
}

pub struct SpinLock<T> {
    held: AtomicBool,
    data: UnsafeCell<T>,
}

// SAFETY: the lock hands out one `&mut T` at a time.
unsafe impl<T: Send> Sync for SpinLock<T> {}
// SAFETY: as above.
unsafe impl<T: Send> Send for SpinLock<T> {}

impl<T> core::fmt::Debug for SpinLock<T> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("SpinLock")
            .field("held", &self.held.load(Ordering::Relaxed))
            .finish()
    }
}

impl<T> SpinLock<T> {
    pub const fn new(v: T) -> Self {
        SpinLock {
            held: AtomicBool::new(false),
            data: UnsafeCell::new(v),
        }
    }

    /// Lock, calling `wait` between attempts (then [`backoff`]).
    pub fn lock_with(&self, mut wait: impl FnMut()) -> Guard<'_, T> {
        let mut spins = 0u32;
        loop {
            if !self.held.swap(true, Ordering::Acquire) {
                return Guard { l: self };
            }
            while self.held.load(Ordering::Relaxed) {
                wait();
                backoff(&mut spins);
            }
        }
    }

    pub fn try_lock(&self) -> Option<Guard<'_, T>> {
        (!self.held.swap(true, Ordering::Acquire)).then_some(Guard { l: self })
    }

    pub fn is_locked(&self) -> bool {
        self.held.load(Ordering::Relaxed)
    }
}

#[derive(Debug)]
pub struct Guard<'a, T> {
    l: &'a SpinLock<T>,
}

impl<T> Deref for Guard<'_, T> {
    type Target = T;
    fn deref(&self) -> &T {
        // SAFETY: we hold the lock.
        unsafe { &*self.l.data.get() }
    }
}

impl<T> DerefMut for Guard<'_, T> {
    fn deref_mut(&mut self) -> &mut T {
        // SAFETY: we hold the lock.
        unsafe { &mut *self.l.data.get() }
    }
}

impl<T> Drop for Guard<'_, T> {
    fn drop(&mut self) {
        self.l.held.store(false, Ordering::Release);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use core::sync::atomic::AtomicU32;

    static YIELDS: AtomicU32 = AtomicU32::new(0);

    fn count_yield() {
        extern crate std;
        YIELDS.fetch_add(1, Ordering::Relaxed);
        std::thread::yield_now();
    }

    /// Waiters spin, then yield through the hook, and every one gets the
    /// lock exactly when it is free (no lost increments).
    #[test]
    fn contended_waiters_back_off_through_the_hook() {
        extern crate std;
        set_yield_hook(count_yield);
        let mut spins = 0;
        for _ in 0..SPIN_BEFORE_YIELD {
            backoff(&mut spins);
        }
        let before = YIELDS.load(Ordering::Relaxed);
        backoff(&mut spins);
        assert_eq!(YIELDS.load(Ordering::Relaxed), before + 1);

        let lock = SpinLock::new(0u64);
        let held = lock.lock_with(|| {});
        std::thread::scope(|s| {
            for _ in 0..4 {
                s.spawn(|| {
                    for _ in 0..1000 {
                        *lock.lock_with(|| {}) += 1;
                    }
                });
            }
            // Hold it long enough that waiters reach the hook.
            std::thread::sleep(std::time::Duration::from_millis(20));
            drop(held);
        });
        assert_eq!(*lock.lock_with(|| {}), 4000);
        assert!(YIELDS.load(Ordering::Relaxed) > before + 1);
    }
}
