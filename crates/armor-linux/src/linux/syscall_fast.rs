//! Direct in-asm AArch64 `svc #0` trampoline for side-effect-free x86-64
//! `PASS` syscalls (`crate::syscall_fast::FAST_PASS_NRS`).
//!
//! Installed per 64-bit guest thread in `CpuState.glue_trap` (without modifying
//! `armor-core` or `armor-runtime`). Translated `syscall` (`0F 05`) already sets
//! `RCX = next_rip` (`x0`), `R11 = RFLAGS` (`x5`), `x16 = next_rip`, and
//! `x17 = Reason::Syscall (12)` and jumps through `[x28, #GLUE_TRAP]`.
//!
//! When all preconditions pass (`reason == Syscall`, `--strace`/`ARMOR_TRACE`/
//! seccomp/SUD inactive, `TF == 0`, `W_POLL == 0`, `nr < 512`,
//! `FAST_PASS_LUT[nr] >= 0`, and ptrace `FLUSH_GEN`/`slot::CTL` clean):
//! 1. Saves only `x1..x5, x8` in scratch registers (`x9..x14`; `x0 == x16`).
//! 2. Clears `W_IN_SIM = 0` (`stlr`) so blocking syscalls (`futex`, `write`,
//!    `ppoll`, `nanosleep`, `accept`) never deadlock `Cache::flush`.
//! 3. Maps `rdi=x26, rsi=x25, rdx=x1, r10=x4, r8=x2, r9=x3` → `x0..x5`,
//!    `x8 = host_nr`, executes `svc #0` (`v0..v15`, `FPCR`, `FPSR`, `NZCV`,
//!    `sp`, `x19..x29` are preserved by the Linux arm64 kernel across `svc #0`).
//! 4. Re-enters `W_IN_SIM = 1` (+ `dmb ish` in `Fence` mode + `has_reused` ISB
//!    check), handles rare `-EINTR` with exact `SA_RESTART` rewinding via
//!    `signals::should_restart_eintr`, stores `x0` into guest `RAX` (`x8`),
//!    restores `x0..x5`, checks `W_POLL` (Acquire), and resumes directly in
//!    translated code via `[x28, #GLUE_EXIT]` (`L1` → `L2` → compile).
//!
//! Any slow condition branches directly to `FAST_STATE.real_glue_trap` with zero
//! guest registers or `NZCV` modified.

use super::host::LinuxHost;
use super::ptrace;
use super::signals;
use super::syscall::PASS;
use crate::ptrace as pt;
use crate::syscall_fast::{LUT_LEN, build_lut};
use armor_core::state;
use armor_runtime::rt::{W_GLUE_POLL, W_IN_SIM, W_ISB_SEQ, W_POLL, off};
use armor_runtime::{BarrierMode, Cache};
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};

const SLOW_TRACE: u32 = 1 << 0;
const SLOW_SECCOMP: u32 = 1 << 1;
const SLOW_DISABLED: u32 = 1 << 2;
/// Bits `[31:8]` hold the active count of threads with Syscall User Dispatch on.
const SUD_UNIT: u32 = 1 << 8;

const FLAG_FENCE: u32 = 1 << 0;

const _: () = {
    assert!(pt::SLOTS == 248);
    assert!(pt::SLOT0 == 4096);
    assert!(pt::SLOT_SIZE == 512);
    assert!(pt::head::FLUSH_GEN == 8);
    assert!(pt::slot::CTL == 8);
};

/// Compile-time O(1) x86-64 → aarch64 lookup table for direct `svc #0`.
static FAST_PASS_LUT: [i16; LUT_LEN] = build_lut(PASS);

/// Hot process-wide state read by `armor_linux_trap_fast_common`, packed into
/// a single 64-byte cache line to avoid multi-page `adrp` churn.
#[repr(C, align(64))]
struct LinuxSyscallFast {
    /// Non-zero when `--strace`, `ARMOR_TRACE`, seccomp, SUD, or
    /// `ARMOR_LINUX_FAST_SYSCALL=0` requires Rust `dispatch()`.
    slow_mask: AtomicU32,
    /// Bit 0: `BarrierMode::Fence` (`1` => `dmb ish` after `W_IN_SIM = 1`).
    flags: AtomicU32,
    /// Real `cache.glue().trap` address for fallback.
    real_glue_trap: AtomicU64,
    /// `&cache.shared.has_reused` (`*const AtomicBool`).
    has_reused_ptr: AtomicU64,
    /// `&cache.shared.pub_seq` (`*const AtomicU64`).
    pub_seq_ptr: AtomicU64,
    /// `pt::PAGE_ADDR` on 48-bit hosts, or `0` when the ptrace page is absent.
    ptrace_page: AtomicU64,
    /// `&ptrace::FLUSH_SEEN` (`*const AtomicU32`).
    ptrace_flush_seen_ptr: AtomicU64,
}

const _: () = assert!(core::mem::size_of::<LinuxSyscallFast>() == 64);

static FAST_STATE: LinuxSyscallFast = LinuxSyscallFast {
    slow_mask: AtomicU32::new(SLOW_DISABLED),
    flags: AtomicU32::new(0),
    real_glue_trap: AtomicU64::new(0),
    has_reused_ptr: AtomicU64::new(0),
    pub_seq_ptr: AtomicU64::new(0),
    ptrace_page: AtomicU64::new(0),
    ptrace_flush_seen_ptr: AtomicU64::new(0),
};

/// Cold helper called ONLY when `svc #0` returned `-EINTR` AND `W_POLL != 0`.
/// Returns `1` iff a pending unblocked signal has `SA_RESTART` and `nr` is
/// restartable; allocates nothing and executes no floating-point instructions.
#[inline(never)]
extern "C" fn eintr_should_restart(nr: u64) -> u64 {
    u64::from(signals::should_restart_eintr(nr))
}

core::arch::global_asm!(
    ".text",
    ".balign 16",
    ".globl armor_linux_trap_fast_slots",
    ".hidden armor_linux_trap_fast_slots",
    ".type armor_linux_trap_fast_slots, %function",
    "armor_linux_trap_fast_slots:",
    ".set _armor_pt_slot, 0",
    ".rept 248",
    "  mov w15, #_armor_pt_slot",
    "  b armor_linux_trap_fast_common",
    ".set _armor_pt_slot, _armor_pt_slot + 1",
    ".endr",
    ".size armor_linux_trap_fast_slots, . - armor_linux_trap_fast_slots",

    ".balign 16",
    ".globl armor_linux_trap_fast_noslot",
    ".hidden armor_linux_trap_fast_noslot",
    ".type armor_linux_trap_fast_noslot, %function",
    "armor_linux_trap_fast_noslot:",
    "  mov w15, #0x8000",
    // Fall through directly into `armor_linux_trap_fast_common`.
    ".globl armor_linux_trap_fast_common",
    ".hidden armor_linux_trap_fast_common",
    "armor_linux_trap_fast_common:",
    // 1. Only `Reason::Syscall` (12) takes the fast path (flag-free!).
    "  adrp x6,  {fast_state}",
    "  add  x6,  x6,  :lo12:{fast_state}",
    "  sub  x14, x17, #{reason_syscall}",
    "  cbnz x14, 9f",

    // 2. Check global slow mask (strace | trace | seccomp | SUD | disabled), TF, and W_POLL.
    "  ldr  w14, [x6,  #{fs_slow_mask}]",
    "  ldr  w13, [x28, #{eflags_sys}]",
    "  ubfx w13, w13, #8, #1",
    "  orr  x14, x14, x13",
    "  ldr  x13, [x28, #{w_poll}]",
    "  orr  x14, x14, x13",
    "  cbnz x14, 9f",

    // 3. Check `x8 < 512` and `FAST_PASS_LUT[x8] >= 0` (flag-free!).
    "  lsr  x14, x8,  #9",
    "  cbnz x14, 9f",
    "  adrp x14, {fast_lut}",
    "  add  x14, x14, :lo12:{fast_lut}",
    "  ldrsh x7, [x14, x8, lsl #1]",
    "  tbnz x7,  #63, 9f",

    // 4. Check ptrace register page (`FLUSH_GEN == FLUSH_SEEN` and `slot::CTL == 0`).
    "  ldr  x14, [x6,  #{fs_ptrace_page}]",
    "  cbz  x14, 1f",
    "  ldr  w13, [x14, #{pt_flush_gen}]",
    "  ldr  x9,  [x6,  #{fs_ptrace_flush_seen}]",
    "  ldr  w9,  [x9]",
    "  eor  w13, w13, w9",
    "  tbnz w15, #15, 9f",
    "  add  x14, x14, #{pt_slot0}",
    "  add  x14, x14, x15, lsl #9",
    "  ldr  w9,  [x14, #{pt_slot_ctl}]",
    "  orr  w13, w13, w9",
    "  cbnz w13, 9f",
    "1:",

    // === Committed to direct `svc #0` (`x6 = &FAST_STATE` survives `svc #0`!) ===
    // 5. Save guest homes clobbered by AArch64 syscall ABI (`x0 == x16` already).
    "  mov  x9,  x1",                  // RDX (arg2)
    "  mov  x10, x2",                  // R8  (arg4)
    "  mov  x11, x3",                  // R9  (arg5)
    "  mov  x12, x4",                  // R10 (arg3)
    "  mov  x13, x5",                  // R11 (RFLAGS)
    "  mov  x14, x8",                  // RAX (original x86-64 nr)

    // 6. Leave simulation (`W_IN_SIM = 0`) so blocking syscalls never stall `Cache::flush`.
    "  add  x15, x28, #{w_in_sim}",
    "  stlr xzr, [x15]",

    // 7. Map x86-64 args (`rdi, rsi, rdx, r10, r8, r9`) -> AArch64 `x0..x5` and execute `svc #0`.
    "  mov  x0,  x26",
    "  mov  x1,  x25",
    "  mov  x2,  x9",
    "  mov  x3,  x12",
    "  mov  x4,  x10",
    "  mov  x5,  x11",
    "  mov  x8,  x7",
    "  svc  #0",

    // 8. Re-enter simulation (`W_IN_SIM = 1`) + Fence barrier (if needed) + reused-arena ISB check.
    "  mov  x15, #1",
    "  str  x15, [x28, #{w_in_sim}]",
    "  ldr  w7,  [x6,  #{fs_flags}]",
    "  tbz  w7,  #0,  2f",
    "  dmb  ish",
    "2:",
    "  ldr  x7,  [x6,  #{fs_has_reused}]",
    "  ldarb w7, [x7]",
    "  cbnz w7,  6f",
    "3:",

    // 9. Check `-EINTR` (`x0 == -4`, flag-free!).
    "  add  x15, x0,  #4",
    "  cbz  x15, 5f",

    "4:",
    // 10. Store result in guest RAX (`x8`) and restore guest homes `x0..x5`.
    "  mov  x8,  x0",
    "  mov  x0,  x16",
    "  mov  x1,  x9",
    "  mov  x2,  x10",
    "  mov  x3,  x11",
    "  mov  x4,  x12",
    "  mov  x5,  x13",

    // 11. Check `W_POLL` (Acquire) to catch signals/flushes that arrived during `svc #0`.
    "  add  x15, x28, #{w_poll}",
    "  ldar x15, [x15]",
    "  cbnz x15, 8f",

    // 12. Resume directly in translated code at `x16 = next_rip` via `glue_exit` (L1/L2).
    "  mov  x17, #0",
    "  ldr  x30, [x28, #{glue_exit}]",
    "  br   x30",

    // Cold: `-EINTR` returned from `svc #0`.
    "5:",
    "  add  x15, x28, #{w_poll}",
    "  ldar x15, [x15]",
    "  cbz  x15, 4b",
    // Save guest RSP, next_rip, x9..x14, NZCV, and q0..q15 on `host_sp` across Rust check.
    "  mov  x6,  sp",
    "  ldr  x7,  [x28, #{host_sp}]",
    "  sub  sp,  x7,  #352",
    "  stp  x6,  x16, [sp, #0]",
    "  stp  x9,  x10, [sp, #16]",
    "  stp  x11, x12, [sp, #32]",
    "  stp  x13, x14, [sp, #48]",
    "  mrs  x6,  nzcv",
    "  str  x6,  [sp, #64]",
    "  stp  q0,  q1,  [sp, #96]",
    "  stp  q2,  q3,  [sp, #128]",
    "  stp  q4,  q5,  [sp, #160]",
    "  stp  q6,  q7,  [sp, #192]",
    "  stp  q8,  q9,  [sp, #224]",
    "  stp  q10, q11, [sp, #256]",
    "  stp  q12, q13, [sp, #288]",
    "  stp  q14, q15, [sp, #320]",
    // Leave simulation (`W_IN_SIM = 0`) across the Rust helper (`sigactions.lock()` + TLS)
    // so concurrent cache flushes never treat this thread as running JIT code.
    "  add  x15, x28, #{w_in_sim}",
    "  stlr xzr, [x15]",
    "  mov  x0,  x14",
    "  bl   {eintr_helper}",
    "  mov  x7,  x0",
    "  mov  x15, #1",
    "  str  x15, [x28, #{w_in_sim}]",
    "  ldp  q0,  q1,  [sp, #96]",
    "  ldp  q2,  q3,  [sp, #128]",
    "  ldp  q4,  q5,  [sp, #160]",
    "  ldp  q6,  q7,  [sp, #192]",
    "  ldp  q8,  q9,  [sp, #224]",
    "  ldp  q10, q11, [sp, #256]",
    "  ldp  q12, q13, [sp, #288]",
    "  ldp  q14, q15, [sp, #320]",
    "  ldr  x6,  [sp, #64]",
    "  msr  nzcv, x6",
    "  ldp  x13, x14, [sp, #48]",
    "  ldp  x11, x12, [sp, #32]",
    "  ldp  x9,  x10, [sp, #16]",
    "  ldp  x6,  x16, [sp, #0]",
    "  mov  sp,  x6",
    "  mov  x0,  x16",
    "  mov  x1,  x9",
    "  mov  x2,  x10",
    "  mov  x3,  x11",
    "  mov  x4,  x12",
    "  mov  x5,  x13",
    "  cbnz x7,  7f",
    "  movn x8,  #3",
    "  b    8f",
    "7:",
    "  mov  x8,  x14",
    "  sub  x16, x16, #2",
    "  b    8f",

    // Cold: arena recycled while out of simulation -> sync W_ISB_SEQ.
    "6:",
    "  ldr  x7,  [x6,  #{fs_pub_seq}]",
    "  ldar x7,  [x7]",
    "  ldr  x15, [x28, #{w_isb_seq}]",
    "  eor  x7,  x7,  x15",
    "  cbz  x7,  3b",
    "  eor  x7,  x7,  x15",
    "  isb",
    "  add  x15, x28, #{w_isb_seq}",
    "  stlr x7,  [x15]",
    "  b    3b",

    // Cold: post-svc W_POLL != 0 -> exit via W_GLUE_POLL to serve signals/flush.
    "8:",
    "  ldr  x30, [x28, #{w_glue_poll}]",
    "  br   x30",

    // Cold fallback: hand untouched trap state to real `glue.trap`.
    "9:",
    "  ldr  x30, [x6,  #{fs_real_trap}]",
    "  br   x30",
    ".size armor_linux_trap_fast_noslot, . - armor_linux_trap_fast_noslot",

    fast_state = sym FAST_STATE,
    fast_lut = sym FAST_PASS_LUT,
    eintr_helper = sym eintr_should_restart,
    fs_slow_mask = const core::mem::offset_of!(LinuxSyscallFast, slow_mask),
    fs_flags = const core::mem::offset_of!(LinuxSyscallFast, flags),
    fs_real_trap = const core::mem::offset_of!(LinuxSyscallFast, real_glue_trap),
    fs_has_reused = const core::mem::offset_of!(LinuxSyscallFast, has_reused_ptr),
    fs_pub_seq = const core::mem::offset_of!(LinuxSyscallFast, pub_seq_ptr),
    fs_ptrace_page = const core::mem::offset_of!(LinuxSyscallFast, ptrace_page),
    fs_ptrace_flush_seen = const core::mem::offset_of!(LinuxSyscallFast, ptrace_flush_seen_ptr),
    reason_syscall = const state::Reason::Syscall as u64,
    eflags_sys = const state::EFLAGS_SYS,
    host_sp = const state::HOST_SP,
    glue_exit = const state::GLUE_EXIT,
    w_poll = const off(W_POLL),
    w_glue_poll = const off(W_GLUE_POLL),
    w_isb_seq = const off(W_ISB_SEQ),
    w_in_sim = const off(W_IN_SIM),
    pt_flush_gen = const pt::head::FLUSH_GEN,
    pt_slot0 = const pt::SLOT0,
    pt_slot_ctl = const pt::slot::CTL,
);

unsafe extern "C" {
    fn armor_linux_trap_fast_slots();
    fn armor_linux_trap_fast_noslot();
}

/// Initialize the direct in-asm `svc #0` trampoline once at startup before any
/// guest thread runs.
pub fn init(cache: &Cache<LinuxHost>, strace: bool, trace: bool) {
    let disabled = std::env::var_os("ARMOR_LINUX_FAST_SYSCALL").is_some_and(|v| v == "0");
    FAST_STATE
        .real_glue_trap
        .store(cache.glue().trap, Ordering::Relaxed);
    FAST_STATE
        .has_reused_ptr
        .store(cache.has_reused_ptr() as u64, Ordering::Relaxed);
    FAST_STATE
        .pub_seq_ptr
        .store(cache.pub_seq_ptr() as u64, Ordering::Relaxed);
    FAST_STATE
        .ptrace_page
        .store(ptrace::page_addr(), Ordering::Relaxed);
    FAST_STATE
        .ptrace_flush_seen_ptr
        .store(ptrace::flush_seen_ptr() as u64, Ordering::Relaxed);
    let flags = if armor_runtime::Host::barrier_mode(&cache.host) == BarrierMode::Fence {
        FLAG_FENCE
    } else {
        0
    };
    FAST_STATE.flags.store(flags, Ordering::Relaxed);
    let mut mask = 0u32;
    if strace || trace {
        mask |= SLOW_TRACE;
    }
    if disabled {
        mask |= SLOW_DISABLED;
    }
    FAST_STATE.slow_mask.store(mask, Ordering::Release);
}

/// Permanently disable the fast path once seccomp mode/filters are active.
pub fn disable_for_seccomp() {
    FAST_STATE
        .slow_mask
        .fetch_or(SLOW_SECCOMP, Ordering::Release);
}

/// Track threads with Syscall User Dispatch (`PR_SET_SYSCALL_USER_DISPATCH`) active.
pub fn sud_changed(was_on: bool, now_on: bool) {
    match (was_on, now_on) {
        (false, true) => {
            FAST_STATE.slow_mask.fetch_add(SUD_UNIT, Ordering::AcqRel);
        }
        (true, false) => {
            FAST_STATE.slow_mask.fetch_sub(SUD_UNIT, Ordering::AcqRel);
        }
        _ => {}
    }
}

/// Clear the inherited SUD thread count in a freshly forked child process
/// (only the calling thread survives and its SUD is reset by `fork`).
pub fn reset_sud_after_fork() {
    let cur = FAST_STATE.slow_mask.load(Ordering::Relaxed);
    FAST_STATE
        .slow_mask
        .store(cur & (SUD_UNIT - 1), Ordering::Release);
}

/// Per-thread `CpuState.glue_trap` entry point for 64-bit guest threads.
/// Returns `cache.glue().trap` unchanged when permanently disabled (`--strace`,
/// `ARMOR_TRACE`, or `ARMOR_LINUX_FAST_SYSCALL=0`).
pub fn trap_stub_for(pt_slot: Option<u16>) -> u64 {
    if FAST_STATE.slow_mask.load(Ordering::Acquire) & (SLOW_TRACE | SLOW_DISABLED) != 0 {
        return FAST_STATE.real_glue_trap.load(Ordering::Acquire);
    }
    match pt_slot {
        Some(i) if usize::from(i) < pt::SLOTS => {
            (armor_linux_trap_fast_slots as *const () as u64) + u64::from(i) * 8
        }
        _ => armor_linux_trap_fast_noslot as *const () as u64,
    }
}
