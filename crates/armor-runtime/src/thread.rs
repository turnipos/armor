//! Per-thread runtime state (spec §3.1, §5.7): the `CpuState` and the L1
//! table. Owned by the cache from `attach` until a flush after `detach`
//! (other threads read it lock-free until then).

use crate::l2::EMPTY;
use crate::rt::{W_L1, W_RAS_BASE, W_RAS_EPOCH, W_RAS_SP};
use alloc::boxed::Box;
use alloc::vec::Vec;
use armor_core::state::CpuState;
use core::sync::atomic::AtomicU64;

pub const L1_ENTRIES: usize = 4096;
/// Return address stack entries per thread (power of two; 16 KiB ring, §3.4).
pub const RAS_ENTRIES: usize = 1024;
/// Byte-offset mask of an entry in the ring.
pub const RAS_MASK: u64 = ((RAS_ENTRIES - 1) * 16) as u64;
/// log2 of the ring's bytes: `W_RAS_SP` wraps with `bfxil sp, new, #0, #RAS_BITS`.
pub const RAS_BITS: u8 = armor_core::state::RAS_BITS;
// Translated code wraps with the core's copies.
const _: () = assert!(RAS_MASK == armor_core::state::RAS_MASK && 16 << 10 == 1 << RAS_BITS);
const _: () = assert!(RAS_ENTRIES * 16 == 1 << RAS_BITS);
/// Sentinel tag that never matches a valid guest return address.
pub const RAS_EMPTY: u64 = u64::MAX;

/// `{guest, host}`: `host` is the target's poll entry.
#[derive(Debug)]
#[repr(C, align(16))]
pub struct L1Entry {
    pub guest: AtomicU64,
    pub host: AtomicU64,
}

/// One return-stack entry: `{guest_ret ^ (ras_epoch << 48), host_cont}` (§3.4).
#[derive(Clone, Copy, Debug)]
#[repr(C, align(16))]
pub struct RasEntry {
    pub tag: u64,
    pub host: u64,
}

/// The return stack: a ring aligned to its size, so `W_RAS_SP` (an address)
/// wraps by replacing its low [`RAS_BITS`] bits.
#[derive(Debug)]
#[repr(C, align(16384))]
pub struct RasRing(pub [RasEntry; RAS_ENTRIES]);
const _: () = assert!(core::mem::align_of::<RasRing>() == 1 << RAS_BITS);

impl RasRing {
    /// An empty ring, built on the heap (16 KiB never touches the stack).
    fn boxed() -> Box<RasRing> {
        let layout = core::alloc::Layout::new::<RasRing>();
        // SAFETY: a non-zero-sized layout.
        let p = unsafe { alloc::alloc::alloc(layout) } as *mut RasRing;
        if p.is_null() {
            alloc::alloc::handle_alloc_error(layout);
        }
        for k in 0..RAS_ENTRIES {
            // SAFETY: inside the fresh allocation; entries are plain data.
            unsafe {
                core::ptr::addr_of_mut!((*p).0[k]).write(RasEntry {
                    tag: RAS_EMPTY,
                    host: 0,
                })
            };
        }
        // SAFETY: allocated with `RasRing`'s layout and fully initialised.
        unsafe { Box::from_raw(p) }
    }
}

#[derive(Debug)]
pub struct Thread {
    pub state: Box<CpuState>,
    pub(crate) l1: Box<[L1Entry]>,
    pub(crate) ras: Box<RasRing>,
}

/// L1 index of a guest address (the glue computes the same).
pub fn l1_index(rip: u64) -> usize {
    ((rip ^ (rip >> 12)) as usize) & (L1_ENTRIES - 1)
}

impl Thread {
    pub(crate) fn new() -> Thread {
        let l1: Vec<L1Entry> = (0..L1_ENTRIES)
            .map(|_| L1Entry {
                guest: AtomicU64::new(EMPTY),
                host: AtomicU64::new(0),
            })
            .collect();
        let mut t = Thread {
            state: Box::default(),
            l1: l1.into_boxed_slice(),
            ras: RasRing::boxed(),
        };
        t.state.mxcsr = 0x1f80;
        t.state.rt[W_L1] = t.l1.as_ptr() as u64;
        t.state.rt[W_RAS_BASE] = t.ras.0.as_ptr() as u64;
        t.state.rt[W_RAS_SP] = t.state.rt[W_RAS_BASE];
        t.state.rt[W_RAS_EPOCH] = 1;
        t
    }

    /// Reset a detached, unreferenced `Thread` so `Cache::attach` can recycle it
    /// without reallocating the 84 KiB CpuState + L1 + RasRing.
    pub(crate) fn reset_for_reuse(&mut self) {
        *self.state = CpuState::default();
        self.state.mxcsr = 0x1f80;
        for e in self.l1.iter() {
            e.guest.store(EMPTY, core::sync::atomic::Ordering::Relaxed);
            e.host.store(0, core::sync::atomic::Ordering::Relaxed);
        }
        for e in self.ras.0.iter_mut() {
            e.tag = RAS_EMPTY;
            e.host = 0;
        }
        self.state.rt[W_L1] = self.l1.as_ptr() as u64;
        self.state.rt[W_RAS_BASE] = self.ras.0.as_ptr() as u64;
        self.state.rt[W_RAS_SP] = self.state.rt[W_RAS_BASE];
        self.state.rt[W_RAS_EPOCH] = 1;
    }
}

/// Clear the thread's return stack (flush ack, `RAS_RESET`, `BeginSimulation`, §3.4).
///
/// # Safety
/// `st` is the calling thread's registered state.
pub(crate) unsafe fn reset_ras(st: *mut CpuState) {
    // SAFETY: W_RAS_BASE holds the address of this thread's RAS buffer (set in `new`),
    // exclusively written by the owning thread.
    unsafe {
        let base = (*st).rt[W_RAS_BASE] as *mut RasEntry;
        if !base.is_null() {
            for e in core::slice::from_raw_parts_mut(base, RAS_ENTRIES) {
                e.tag = RAS_EMPTY;
                e.host = 0;
            }
        }
        (*st).rt[W_RAS_SP] = base as u64;
    }
}

/// Pop the top RAS frame when returning from an x64→EC call (`RetToEntryThunk`, §3.4)
/// if it matches `rip`.
///
/// # Safety
/// `st` is the calling thread's registered state.
pub(crate) unsafe fn pop_ras_if(st: *mut CpuState, rip: u64) {
    // SAFETY: W_RAS_BASE / W_RAS_SP belong exclusively to the calling thread.
    unsafe {
        let base = (*st).rt[W_RAS_BASE] as *const RasEntry;
        if base.is_null() {
            return;
        }
        let prev = (*st).rt[W_RAS_SP].wrapping_sub(base as u64 + 16) & RAS_MASK;
        let e = *base.add((prev / 16) as usize);
        if e.host != 0 && (e.tag & 0xffff_ffff_ffff) == rip {
            (*st).rt[W_RAS_SP] = base as u64 + prev;
        }
    }
}

/// The L1 of the thread whose state is `st`.
///
/// # Safety
/// `st` is a registered thread's live state.
pub(crate) unsafe fn l1_of<'a>(st: *mut CpuState) -> &'a [L1Entry] {
    // SAFETY: W_L1 holds the address of that thread's L1 (set in `new`),
    // which lives as long as the state.
    unsafe {
        let p = (*st).rt[W_L1] as *const L1Entry;
        core::slice::from_raw_parts(p, L1_ENTRIES)
    }
}
