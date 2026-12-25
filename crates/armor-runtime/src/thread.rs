//! Per-thread runtime state (spec §3.1, §5.7): `CpuState`, the 16 KiB 2-way
//! set-associative `crc32cx` L1 table (`x24`), and the guard-page protected
//! return address stack (`x23`). Owned by the cache from `attach` until a
//! flush after `detach` (other threads read L1 lock-free until then).

use crate::host::{Host, HostError, Prot};
use crate::l2::EMPTY;
use crate::rt::{W_L1, W_RAS_BASE, W_RAS_EPOCH, W_RAS_SP};
use alloc::boxed::Box;
use armor_core::state::CpuState;
use core::sync::atomic::AtomicU64;

/// 2-way set-associative L1: 512 sets × 2 ways × 16 B = 16 KiB.
pub const L1_SETS: usize = armor_core::state::L1_SETS as usize;
pub const L1_WAYS: usize = armor_core::state::L1_WAYS as usize;
pub const L1_ENTRIES: usize = armor_core::state::L1_ENTRIES as usize;
/// Byte-offset mask of a 32-byte 2-way set (`511 << 5 = 0x3fe0`).
pub const L1_SET_MASK_BYTES: u64 = armor_core::state::L1_SET_MASK_BYTES;
/// Return address stack entries per thread (16 KiB linear stack with
/// `PROT_NONE` guard pages at both ends; slot 0 is the `{RAS_EMPTY, ret_empty_stub}` sentinel).
pub const RAS_ENTRIES: usize = 1024;
pub const RAS_BYTES: usize = armor_core::state::RAS_BYTES as usize;
pub const RAS_INIT_OFF: u64 = armor_core::state::RAS_INIT_OFF;
pub const RAS_BITS: u8 = armor_core::state::RAS_BITS;
const _: () = assert!(L1_SETS * L1_WAYS == L1_ENTRIES && L1_ENTRIES == 1024);
const _: () = assert!(RAS_ENTRIES * 16 == RAS_BYTES && RAS_BYTES == 1 << RAS_BITS);
const _: () = assert!(RAS_INIT_OFF == 16);
/// Sentinel tag that never matches a valid guest return address.
pub const RAS_EMPTY: u64 = u64::MAX;

/// `{guest, host}`: `host` is the target's poll or fp entry.
#[derive(Debug)]
#[repr(C, align(16))]
pub struct L1Entry {
    pub guest: AtomicU64,
    pub host: AtomicU64,
}

/// 64-byte aligned 16 KiB 2-way L1 table so every 32-byte set fits within one
/// 64-byte cache line with zero splits.
#[derive(Debug)]
#[repr(C, align(64))]
pub struct L1Table(pub [L1Entry; L1_ENTRIES]);

impl L1Table {
    fn boxed() -> Box<L1Table> {
        let layout = core::alloc::Layout::new::<L1Table>();
        // SAFETY: non-zero-sized layout.
        let p = unsafe { alloc::alloc::alloc(layout) } as *mut L1Table;
        if p.is_null() {
            alloc::alloc::handle_alloc_error(layout);
        }
        for k in 0..L1_ENTRIES {
            // SAFETY: fresh allocation; every element initialized before `Box::from_raw`.
            unsafe {
                core::ptr::addr_of_mut!((*p).0[k]).write(L1Entry {
                    guest: AtomicU64::new(EMPTY),
                    host: AtomicU64::new(0),
                });
            }
        }
        // SAFETY: allocated with `L1Table`'s layout and fully initialized.
        unsafe { Box::from_raw(p) }
    }
}

/// One return-stack entry: `{guest_ret ^ (ras_epoch << 48), host_cont}` (§3.4).
#[derive(Clone, Copy, Debug)]
#[repr(C, align(16))]
pub struct RasEntry {
    pub tag: u64,
    pub host: u64,
}

#[derive(Debug)]
pub struct Thread {
    pub state: Box<CpuState>,
    pub(crate) l1: Box<L1Table>,
    /// Base address returned by `Host::alloc` (`[guard_lo | RAS_BYTES | guard_hi]`).
    ras_alloc: usize,
    ras_alloc_len: usize,
    /// Writable RAS base (`ras_alloc + pg`), stored in `W_RAS_BASE`.
    ras_base: u64,
    /// Sentinel host address (`glue.ret_empty_stub`) seeded into RAS slot 0.
    ras_empty_stub: u64,
    /// Thread-private counter rate-limiting periodic maintenance ticks from
    /// warm `serve_poll` dispatches (zero cross-thread cache-line sharing).
    pub(crate) maint_ticks: u32,
}

/// 2-way L1 set index (`0..L1_SETS`), bit-identical to translated code's
/// `crc32cx w9, wzr, rip; and x9, x9, #0x3fe0` (`set_idx * 32`).
#[inline]
pub fn l1_set_index(rip: u64) -> usize {
    ((crate::crc32c::crc32cx_zero(rip) >> 5) & (L1_SETS as u32 - 1)) as usize
}

impl Thread {
    /// Allocate a thread's `CpuState`, 64B-aligned 16 KiB 2-way L1, and
    /// guard-page protected 16 KiB RAS (`[guard_lo | RAS | guard_hi]`).
    pub(crate) fn new_with_host(host: &dyn Host, empty_stub: u64) -> Result<Thread, HostError> {
        let pg = host.page_size().max(4096);
        let alloc_len = RAS_BYTES + 2 * pg;
        let alloc_base = host.alloc(alloc_len, Prot::ReadWrite)?;
        let guard_lo = alloc_base as u64;
        let ras_base = guard_lo + pg as u64;
        let guard_hi = ras_base + RAS_BYTES as u64;
        if let Err(e) = host
            .protect(guard_lo, pg, Prot::None)
            .and_then(|_| host.protect(guard_hi, pg, Prot::None))
        {
            // SAFETY: `alloc_base..alloc_base+alloc_len` was just allocated by `host.alloc`.
            unsafe { host.dealloc(alloc_base, alloc_len) };
            return Err(e);
        }
        // Seed sentinel slot 0 `{RAS_EMPTY, empty_stub}` so an empty RAS
        // (`W_RAS_SP == ras_base + 16`) reads slot 0 on `ldp [x23, #-16]` with
        // zero underflow faults and traps cleanly if a non-canonical `u64::MAX`
        // return ever matches `RAS_EMPTY` at `epoch == 0`.
        // SAFETY: `[ras_base, ras_base + RAS_BYTES)` is writable memory we own.
        unsafe {
            (ras_base as *mut RasEntry).write(RasEntry {
                tag: RAS_EMPTY,
                host: empty_stub,
            });
        }
        let mut t = Thread {
            state: Box::default(),
            l1: L1Table::boxed(),
            ras_alloc: alloc_base as usize,
            ras_alloc_len: alloc_len,
            ras_base,
            ras_empty_stub: empty_stub,
            maint_ticks: 0,
        };
        t.state.mxcsr = 0x1f80;
        t.state.rt[W_L1] = t.l1.0.as_ptr() as u64;
        t.state.rt[W_RAS_BASE] = ras_base;
        t.state.rt[W_RAS_SP] = ras_base + RAS_INIT_OFF;
        t.state.rt[W_RAS_EPOCH] = 1;
        Ok(t)
    }

    /// Release the host-allocated guard-page RAS mapping (called on excess
    /// `detach` and `Cache::drop`).
    ///
    /// # Safety
    /// No thread references this `Thread` or its RAS mapping.
    pub(crate) unsafe fn free_ras(&mut self, host: &dyn Host) {
        if self.ras_alloc != 0 && self.ras_alloc_len != 0 {
            // SAFETY: allocated by `host.alloc` in `new_with_host`.
            unsafe { host.dealloc(self.ras_alloc as *mut u8, self.ras_alloc_len) };
            self.ras_alloc = 0;
            self.ras_alloc_len = 0;
            self.ras_base = 0;
        }
    }

    /// Reset a detached, unreferenced `Thread` so `Cache::attach` can recycle it
    /// without reallocating or making guard-page syscalls.
    pub(crate) fn reset_for_reuse(&mut self) {
        *self.state = CpuState::default();
        self.state.mxcsr = 0x1f80;
        for e in self.l1.0.iter() {
            e.guest.store(EMPTY, core::sync::atomic::Ordering::Relaxed);
            e.host.store(0, core::sync::atomic::Ordering::Relaxed);
        }
        if self.ras_base != 0 {
            // SAFETY: `[ras_base, ras_base + RAS_BYTES)` is owned by this detached thread.
            unsafe {
                (self.ras_base as *mut RasEntry).write(RasEntry {
                    tag: RAS_EMPTY,
                    host: self.ras_empty_stub,
                });
            }
        }
        self.state.rt[W_L1] = self.l1.0.as_ptr() as u64;
        self.state.rt[W_RAS_BASE] = self.ras_base;
        self.state.rt[W_RAS_SP] = self.ras_base + RAS_INIT_OFF;
        self.state.rt[W_RAS_EPOCH] = 1;
    }
}

/// O(1) clear of the thread's return stack (flush ack, `RAS_RESET`,
/// `BeginSimulation`, §3.4): re-seeds slot 0 sentinel and resets `W_RAS_SP`
/// to `W_RAS_BASE + 16`.
///
/// # Safety
/// `st` is the calling thread's registered state.
pub(crate) unsafe fn reset_ras(st: *mut CpuState, empty_stub: u64) {
    // SAFETY: W_RAS_BASE holds this thread's guarded RAS base, exclusively owned.
    unsafe {
        let base = (*st).rt[W_RAS_BASE];
        if base != 0 {
            (base as *mut RasEntry).write(RasEntry {
                tag: RAS_EMPTY,
                host: empty_stub,
            });
            (*st).rt[W_RAS_SP] = base + RAS_INIT_OFF;
        }
    }
}

/// Pop the top RAS frame when returning from an x64→EC / WoW64 / vDSO call
/// if it matches `rip`.
///
/// # Safety
/// `st` is the calling thread's registered state.
pub unsafe fn pop_ras_if(st: *mut CpuState, rip: u64) {
    // SAFETY: W_RAS_BASE / W_RAS_SP belong exclusively to the calling thread.
    unsafe {
        let base = (*st).rt[W_RAS_BASE];
        let sp = (*st).rt[W_RAS_SP];
        if base == 0 || sp <= base + RAS_INIT_OFF {
            return;
        }
        let top = sp - 16;
        let e = *(top as *const RasEntry);
        if e.host != 0 && (e.tag & 0xffff_ffff_ffff) == rip {
            (*st).rt[W_RAS_SP] = top;
        }
    }
}

/// Lock-free, allocation-free, signal-safe handler for a guard-page fault on
/// the pinned `x23 = RAS_SP` stack.
///
/// Verifies BOTH that `fault_addr` lies in `[ras_base - pg, ras_base)` or
/// `[ras_base + RAS_BYTES, ras_base + RAS_BYTES + pg)` AND that the faulting
/// instruction at `pc` is `StpXPost`/`LdpX` with base register `rn == 23`
/// (preventing a wild guest memory access to the guard page from spoofing RAS
/// recovery). On overflow (`guard_hi`), slides the top 512 entries down over
/// slots `1..513` (preserving slot 0 sentinel and keeping 512 caller frames
/// warm!) and returns `Some(new_x23)` for the caller to install in `ctx.x23`
/// and resume at the exact same `pc`.
///
/// # Safety
/// `pc` is an executable instruction address in this process and `st` is the
/// faulting thread's live `CpuState` pointer (from `ctx.x28`).
pub unsafe fn handle_ras_guard_fault(
    pc: u64,
    fault_addr: u64,
    st: *mut CpuState,
    page_size: usize,
) -> Option<u64> {
    let pg = page_size.max(4096) as u64;
    if st.is_null() || pc == 0 || (pc & 3) != 0 {
        return None;
    }
    // SAFETY: `st` is the faulting thread's live `CpuState` (owned by it).
    let ras_base = unsafe { (*st).rt[W_RAS_BASE] };
    if ras_base < pg {
        return None;
    }
    let guard_lo = ras_base - pg;
    let ras_end = ras_base + RAS_BYTES as u64;
    let guard_hi_end = ras_end + pg;
    let is_hi = fault_addr >= ras_end && fault_addr < guard_hi_end;
    let is_lo = fault_addr >= guard_lo && fault_addr < ras_base;
    if !is_hi && !is_lo {
        return None;
    }
    // Guest-spoof guard: `x23` is pinned to `RAS_SP` across all translated code
    // and glue, so no guest load/store can ever encode `rn == 23`.
    // SAFETY: `pc` is the faulting instruction address inside our executable code.
    let insn = unsafe { *(pc as *const u32) };
    let rn = (insn >> 5) & 31;
    let op = insn & 0xffc0_0000;
    // `StpXPost` (`0xA880_0000`) or `LdpX` (`0xA940_0000`).
    if rn != 23 || (op != 0xa880_0000 && op != 0xa940_0000) {
        return None;
    }
    let new_sp = if is_hi {
        let half = RAS_BYTES / 2; // 512 entries = 8192 bytes
        let src = (ras_base as usize + half) as *const u8;
        let dst = (ras_base as usize + RAS_INIT_OFF as usize) as *mut u8;
        // SAFETY: both ranges lie within writable `[ras_base + 16, ras_end)`
        // (`16 + 8192 = 8208 <= 16384`); `ptr::copy` handles overlap.
        unsafe { core::ptr::copy(src, dst, half) };
        ras_base + RAS_INIT_OFF + half as u64
    } else {
        // Defense-in-depth underflow recovery: re-seed slot 0 sentinel while
        // preserving its seeded `ret_empty_stub` host address.
        // SAFETY: `ras_base` is writable slot 0.
        unsafe {
            let slot0 = ras_base as *mut RasEntry;
            let host = (*slot0).host;
            slot0.write(RasEntry {
                tag: RAS_EMPTY,
                host,
            });
        }
        ras_base + RAS_INIT_OFF
    };
    // SAFETY: `st` is the faulting thread's live `CpuState`.
    unsafe { (*st).rt[W_RAS_SP] = new_sp };
    Some(new_sp)
}

/// The L1 of the thread whose state is `st`.
///
/// # Safety
/// `st` is a registered thread's live state.
pub(crate) unsafe fn l1_of<'a>(st: *mut CpuState) -> &'a [L1Entry] {
    // SAFETY: W_L1 holds the address of that thread's L1 (set in `new_with_host`),
    // which lives as long as the state.
    unsafe {
        let p = (*st).rt[W_L1] as *const L1Entry;
        core::slice::from_raw_parts(p, L1_ENTRIES)
    }
}
