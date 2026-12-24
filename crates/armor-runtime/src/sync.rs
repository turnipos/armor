//! A spin lock whose waiters run a callback while they spin. Every Armor
//! lock spin is an ack-only wait (spec §3.5, §5.5): the callback acks
//! flushes on the waiting thread's poll word and never suspends.
//!
//! Backoff: a waiter spins [`SPIN_BEFORE_YIELD`] times using an
//! architecture-calibrated short pause ([`spin_pause`]: `isb` on AArch64/ARM64EC
//! for ~1.5–2 µs total instead of ~0.1 µs of 1-cycle `yield` hints), then calls
//! the host's yield hook between attempts so a preempted holder gets the core
//! back without storming `NtYieldExecution` on brief `CodeLock` bursts. The hook
//! is a plain function the host installs once ([`set_yield_hook`]:
//! `NtYieldExecution` in both DLLs, no new import; `sched_yield` /
//! `std::thread::yield_now` elsewhere). Without one the waiter keeps spinning.

use core::cell::UnsafeCell;
use core::ops::{Deref, DerefMut};
use core::sync::atomic::{AtomicBool, AtomicPtr, Ordering};

/// Spins before a waiter starts calling the yield hook (~1.5–2.5 µs on
/// AArch64/ARM64EC target cores with `isb`: longer than a typical critical
/// section, short enough to yield promptly when a holder is preempted).
pub const SPIN_BEFORE_YIELD: u32 = 128;

/// The host's yield call, as a `fn()` pointer (null: none).
static YIELD_HOOK: AtomicPtr<()> = AtomicPtr::new(core::ptr::null_mut());

/// Install the host's "give up the CPU" call for lock waiters. It must be
/// safe on every thread that takes an Armor lock, fault handlers included
/// (`NtYieldExecution`, `sched_yield`).
pub fn set_yield_hook(f: fn()) {
    YIELD_HOOK.store(f as *mut (), Ordering::Release);
}

/// Architecture-calibrated short spin pause (~12–20 ns on ARM64 cores).
///
/// On AArch64/ARM64EC, `core::hint::spin_loop()` emits `yield`, which retires
/// as a ~1-cycle NOP on modern out-of-order ARM64 cores (~0.1 µs for 128
/// rounds), causing contended waiters to storm `NtYieldExecution` on brief
/// lock bursts. `isb` stalls instruction issue for ~12–20 ns without touching
/// memory, keeping `wait()` callbacks responsive while calibrating total spin
/// time to ~1.5–2.5 µs before yielding.
#[inline(always)]
pub fn spin_pause() {
    #[cfg(any(target_arch = "aarch64", target_arch = "arm64ec"))]
    // SAFETY: `isb` is an unprivileged EL0 pipeline barrier with no memory effects.
    unsafe {
        core::arch::asm!("isb", options(nomem, nostack, preserves_flags));
    }
    #[cfg(not(any(target_arch = "aarch64", target_arch = "arm64ec")))]
    core::hint::spin_loop();
}

/// Spin, or after [`SPIN_BEFORE_YIELD`] rounds call the yield hook.
#[inline]
pub fn backoff(spins: &mut u32) {
    if *spins < SPIN_BEFORE_YIELD {
        *spins += 1;
        spin_pause();
        return;
    }
    let p = YIELD_HOOK.load(Ordering::Acquire);
    if p.is_null() {
        spin_pause();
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
    extern crate std;
    std::thread_local! {
        static THREAD_YIELDS: core::cell::Cell<u32> = const { core::cell::Cell::new(0) };
    }

    fn count_yield() {
        YIELDS.fetch_add(1, Ordering::Relaxed);
        THREAD_YIELDS.with(|c| c.set(c.get() + 1));
        std::thread::yield_now();
    }

    /// Waiters spin, then yield through the hook, and every one gets the
    /// lock exactly when it is free (no lost increments).
    #[test]
    fn contended_waiters_back_off_through_the_hook() {
        set_yield_hook(count_yield);
        let mut spins = 0;
        for _ in 0..SPIN_BEFORE_YIELD {
            backoff(&mut spins);
        }
        let thread_before = THREAD_YIELDS.with(core::cell::Cell::get);
        let before = YIELDS.load(Ordering::Relaxed);
        backoff(&mut spins);
        assert_eq!(THREAD_YIELDS.with(core::cell::Cell::get), thread_before + 1);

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
