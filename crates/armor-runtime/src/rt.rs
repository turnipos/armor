//! The runtime's words at the end of each [`CpuState`] (`state.rt`), read
//! by glue and region prologues through x28, and by other threads (the
//! flusher, invalidators) through [`word`].

use armor_core::state::{CpuState, RT};
use core::sync::atomic::{AtomicU32, AtomicU64};

/// Word indices in `CpuState::rt`.
pub const W_POLL: usize = 0;
pub const W_L1: usize = 1;
pub const W_GLUE_POLL: usize = 2;
pub const W_ACK_EPOCH: usize = 3;
pub const W_ISB_SEQ: usize = 4;
pub const W_IN_SIM: usize = 5;
pub const W_ENTERED_EPOCH: usize = 6;
pub const W_FAULT_ADDR: usize = 7;
pub const W_RAS_EPOCH: usize = 8;
/// Low 32 bits: set by a fault handler that could not rebuild exact state (an Armor bug).
/// High 32 bits (`OFF_FP_ARMED`): thread-private lazy-FPCR armed flag (§5b).
pub const W_INEXACT: usize = 9;
/// Bit in `rt[W_INEXACT]` set on an inexact fault.
pub const INEXACT_BIT: u64 = 1;
/// Bit in `rt[W_INEXACT]` set while FPCR/FPSR are armed for translated FP code
/// (`1 << 32` = SSE save/clear/restore FPSR; `2 << 32` = Wine live-FPSR SSE mode
/// where hardware FPSR holds cumulative guest+EC status flags continuously, §5b;
/// `1 << 40` = lazy x87 FP mode with `AH` and no `NEP`, hardware FPSR isolated
/// for x87 and folded into `x87_fsw.IE` on exit).
pub const FP_ARMED_BIT: u64 = 1 << 32;
pub const FP_ARMED_LIVE: u64 = 2 << 32;
pub const FP_ARMED_X87: u64 = 1 << 40;
/// Byte offset of the 32-bit `fp_armed` word from x28 (`ldr w, [x28, #OFF_FP_ARMED]`);
/// byte `+4` is non-zero when SSE is armed, byte `+5` (`OFF_X87_ARMED`) when x87 is armed.
pub const OFF_FP_ARMED: u32 = off(W_INEXACT) + 4;
pub const OFF_X87_ARMED: u32 = off(W_INEXACT) + 5;
/// Pointer to a readable `AtomicU32` that is non-zero when cross-process work
/// needs draining (`xpwl->work_list.first | flush<<31`, §4.4), or `&ZERO_XPWL`.
pub const W_XPWL: usize = 10;
/// Base pointer of the thread's return address stack (`[RasEntry; RAS_ENTRIES]`, §3.4).
pub const W_RAS_BASE: usize = 11;
/// Address of the next free RAS entry, inside the ring at `W_RAS_BASE`
/// (wraps by its low `RAS_BITS` bits).
pub const W_RAS_SP: usize = 12;
/// Glue entry points for the return address stack (offsets match `armor_core::state`).
pub const W_GLUE_RAS_PUSH: usize = 13;
pub const W_GLUE_CALL: usize = 14;
pub const W_GLUE_RET: usize = 15;

const _: () = {
    assert!(off(W_POLL) == armor_core::state::POLL);
    assert!(off(W_L1) == armor_core::state::L1_PTR);
    assert!(off(W_RAS_EPOCH) == armor_core::state::RAS_EPOCH);
    assert!(off(W_RAS_BASE) == armor_core::state::RAS_BASE);
    assert!(off(W_RAS_SP) == armor_core::state::RAS_SP);
    assert!(off(W_GLUE_RAS_PUSH) == armor_core::state::GLUE_RAS_PUSH);
    assert!(off(W_GLUE_CALL) == armor_core::state::GLUE_CALL);
    assert!(off(W_GLUE_RET) == armor_core::state::GLUE_RET);
};

/// Sentinel zero word for hosts without a cross-process work list.
pub static ZERO_XPWL: AtomicU32 = AtomicU32::new(0);

/// Byte offset of word `w` from x28.
pub const fn off(w: usize) -> u32 {
    RT + 8 * w as u32
}

/// Poll word bits (spec §5.5). The low 32 bits are Wine's doorbell.
pub const DOORBELL: u64 = 0xffff_ffff;
pub const FLUSH: u64 = 1 << 32;
pub const ISB_REQ: u64 = 1 << 33;
pub const RAS_RESET: u64 = 1 << 34;
pub const DEV_TIMEOUT: u64 = 1 << 35;
/// `ARMOR_SAMPLE_RIP=1`: record this thread's guest RIP at its next poll
/// (`crate::sampler`).
pub const SAMPLE: u64 = 1 << 36;
/// Non-flushing L2 table quiesce bit: threads clear this at their next guest
/// boundary or `leave_sim` so retired L2 tables in `limbo_l2` can be freed
/// without flushing JIT code, L1, or RAS.
pub const L2_QUIESCE: u64 = 1 << 37;

/// Word `w` of a registered thread's state, shared with other threads.
///
/// # Safety
/// `st` points at a live `CpuState`.
pub unsafe fn word<'a>(st: *mut CpuState, w: usize) -> &'a AtomicU64 {
    // SAFETY: `rt` words are 8-byte aligned u64s inside the live state;
    // every cross-thread access goes through atomics.
    unsafe { AtomicU64::from_ptr(core::ptr::addr_of_mut!((*st).rt[w])) }
}

/// `isb`: discard prefetched instructions on this core.
#[inline]
pub fn isb() {
    // `arm64ec` is AArch64 too (the 64-bit Wine DLL): a real `isb`, not a fence.
    #[cfg(any(target_arch = "aarch64", target_arch = "arm64ec"))]
    // SAFETY: a context synchronisation barrier; no memory or register effects.
    unsafe {
        core::arch::asm!("isb", options(nostack, preserves_flags));
    }
    #[cfg(not(any(target_arch = "aarch64", target_arch = "arm64ec")))]
    core::sync::atomic::fence(core::sync::atomic::Ordering::SeqCst);
}
