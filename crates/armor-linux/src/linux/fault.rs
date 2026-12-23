//! `SIGSEGV`/`SIGBUS` for translated code on aarch64 Linux
//! (`docs/linux-elf.md` §7). The steps, in the order
//! `crate::signal::host_fault_steps` gives:
//! 1. `SIGSEGV` on a write to a guest page the SMC tracker holds read-only
//!    → from translated code, a small patch store is finished in software
//!    (`Cache::on_patch_fault`, step over it); otherwise
//!    `Cache::on_write_fault`, retry (never for `SIGBUS`);
//! 2. `SIGBUS` on an acquire/release or LSE atomic that crosses 16 bytes
//!    (LSE2) → finish it in software (`armor_runtime::unaligned`), mark the
//!    guest instruction for split retranslation, resume after it;
//! 3. any other fault inside the code cache → the region's recovery stub,
//!    which writes exact guest state back and leaves with `Reason::Access`
//!    (the run loop turns it into the guest's `SIGSEGV`);
//! 4. outside the code cache → the default action (an Armor bug or a real
//!    crash).
//!
//! Before all of them: a fault in `mem`'s guest copy loop resumes at its
//! fixup, which returns `EFAULT` to the syscall that passed the pointer.
//!
//! Translated code runs with hardware SP = guest RSP, so every thread that
//! runs guest code gets its own alternate signal stack ([`alt_stack`]).

use super::host::LinuxHost;
use crate::layout::{GUEST_TOP_64, MMAP_MIN};
use crate::signal::HostFaultStep as Step;
use armor_core::state::{CpuState, Reason};
use armor_runtime::rt::{INEXACT_BIT, W_FAULT_ADDR, W_INEXACT};
use armor_runtime::{Cache, unaligned};
use std::sync::atomic::{AtomicPtr, AtomicU64, Ordering};

static CACHE: AtomicPtr<Cache<LinuxHost>> = AtomicPtr::new(core::ptr::null_mut());
/// Unaligned accesses finished in software (`--strace` summary).
pub static EMULATED: AtomicU64 = AtomicU64::new(0);
/// Bit 1 of `CpuState.rt[W_INEXACT]`: the `Reason::Access` stop from a recovery
/// stub is an inline-SMC single-step retry rather than a guest SIGSEGV.
pub const SMC_RETRY_BIT: u64 = 2;

/// SMC write faults resolved.
pub static SMC: AtomicU64 = AtomicU64::new(0);

/// Install the process-wide handlers for `cache`.
pub fn install(cache: &'static Cache<LinuxHost>) {
    CACHE.store(cache as *const _ as *mut _, Ordering::Release);
    install_handlers();
}

/// The `SIGSEGV`/`SIGBUS` handlers alone (no cache yet: only `mem`'s copy
/// fixup and the default action).
pub fn install_handlers() {
    for sig in [libc::SIGSEGV, libc::SIGBUS] {
        // SAFETY: zeroed sigaction is valid; the handler has the
        // SA_SIGINFO shape.
        unsafe {
            let mut sa: libc::sigaction = core::mem::zeroed();
            sa.sa_sigaction = handler as *const () as usize;
            sa.sa_flags = libc::SA_SIGINFO | libc::SA_ONSTACK;
            libc::sigemptyset(&mut sa.sa_mask);
            libc::sigaction(sig, &sa, core::ptr::null_mut());
        }
    }
    // Guest memory access may now fault: `mem` stops using process_vm_*.
    super::mem::DIRECT.store(true, Ordering::Release);
}

const ALT_STACK_SIZE: usize = 64 << 10;

thread_local! {
    /// Base address of this thread's owned 64 KiB alternate signal stack (0 if none).
    static CURRENT_ALT_STACK: core::cell::Cell<usize> = const { core::cell::Cell::new(0) };
}

/// Give the calling thread its own 64 KiB alternate signal stack (idempotent).
/// Must be called on a newly spawned thread before the parent can exit and
/// unmap its own altstack (Linux `clone` inherits the parent's `sigaltstack`).
/// Release on thread exit with [`free_alt_stack`].
pub fn alt_stack() {
    if CURRENT_ALT_STACK.with(|c| c.get()) != 0 {
        return;
    }
    // SAFETY: fresh anonymous memory for this thread's signal stack.
    let p = unsafe {
        libc::mmap(
            core::ptr::null_mut(),
            ALT_STACK_SIZE,
            libc::PROT_READ | libc::PROT_WRITE,
            libc::MAP_PRIVATE | libc::MAP_ANONYMOUS,
            -1,
            0,
        )
    };
    if p == libc::MAP_FAILED {
        return;
    }
    let ss = libc::stack_t {
        ss_sp: p,
        ss_flags: 0,
        ss_size: ALT_STACK_SIZE,
    };
    // SAFETY: `p` is a valid `ALT_STACK_SIZE`-byte RW mapping owned by this thread.
    unsafe { libc::sigaltstack(&ss, core::ptr::null_mut()) };
    CURRENT_ALT_STACK.with(|c| c.set(p as usize));
}

/// Disable the calling thread's alternate signal stack and `munmap` it
/// directly (lock-free and fork-safe; avoids leaking VMAs/RSS on thread churn).
/// Call on thread exit after leaving translated code.
pub fn free_alt_stack() {
    let ptr = CURRENT_ALT_STACK.with(|c| c.replace(0));
    if ptr == 0 {
        return;
    }
    let ss = libc::stack_t {
        ss_sp: core::ptr::null_mut(),
        ss_flags: libc::SS_DISABLE,
        ss_size: 0,
    };
    // SAFETY: disabling our own thread's altstack before unmapping it.
    unsafe { libc::sigaltstack(&ss, core::ptr::null_mut()) };
    // SAFETY: no longer registered as an altstack; mapped with `ALT_STACK_SIZE`.
    unsafe { libc::munmap(ptr as *mut libc::c_void, ALT_STACK_SIZE) };
}

fn default_action(sig: libc::c_int) {
    // SAFETY: resetting a disposition is async-signal-safe; returning
    // re-runs the access, which now takes the default action.
    unsafe { libc::signal(sig, libc::SIG_DFL) };
}

thread_local! {
    /// `(sig, pc, addr, count)` of the last fault on this thread: a fault
    /// that repeats tens of thousands of times without progress is logged
    /// once (a handler that "fixed" nothing would otherwise spin silently).
    static LAST: core::cell::Cell<(i32, u64, u64, u64)> = const { core::cell::Cell::new((0, 0, 0, 0)) };
}

fn note_repeat(sig: i32, pc: u64, addr: u64, what: &str) {
    let n = LAST.with(|l| {
        let (s, p, a, n) = l.get();
        let n = if (s, p, a) == (sig, pc, addr) {
            n + 1
        } else {
            1
        };
        l.set((sig, pc, addr, n));
        n
    });
    if n == 50_000 {
        let host = armor_runtime::Host::query(&super::host::LinuxHost::new(), addr);
        flog!(
            "armor-linux: fault storm: sig {sig} pc {pc:#x} addr {addr:#x} -> {what}; host map {host:?}"
        );
    }
}

extern "C" fn handler(sig: libc::c_int, info: *mut libc::siginfo_t, uc: *mut libc::c_void) {
    // SAFETY: the kernel passes valid siginfo/ucontext to SA_SIGINFO handlers.
    let (addr, mc) = unsafe {
        (
            (*info).si_addr() as u64,
            &mut (*(uc as *mut libc::ucontext_t)).uc_mcontext,
        )
    };
    let pc = mc.pc;
    // A bad guest pointer in `mem`'s copy loop: report it (`EFAULT`), as
    // `process_vm_readv` did. First, and without the SMC step: it takes
    // locks the faulting thread may hold (code fetch runs under them), and
    // the syscall path never wrote SMC-held pages either.
    if let Some(fix) = super::mem::uaccess_fixup(pc) {
        mc.pc = fix;
        return;
    }
    if let Some(fix) = super::vdso_fast::fixup(pc) {
        mc.pc = fix;
        return;
    }
    // SAFETY: set once in `install`, never freed.
    let Some(cache) = (unsafe { CACHE.load(Ordering::Acquire).as_ref() }) else {
        return default_action(sig);
    };
    let (jit_lo, jit_hi) = cache.code_range();
    let in_cache = pc >= jit_lo && pc < jit_hi;
    // Guard-page RAS overflow/underflow (`x23 = RAS_SP`): handle before SMC.
    if sig == libc::SIGSEGV && in_cache {
        let st = mc.regs[28] as *mut armor_core::state::CpuState;
        // SAFETY: `pc` is inside the code cache and `mc.regs[28]` is the thread's `CpuState`.
        if let Some(new_x23) = unsafe {
            armor_runtime::thread::handle_ras_guard_fault(
                pc,
                addr,
                st,
                armor_runtime::Host::page_size(&cache.host),
            )
        } {
            mc.regs[23] = new_x23;
            return;
        }
    }
    for step in crate::signal::host_fault_steps(sig == libc::SIGBUS, in_cache) {
        match step {
            Step::Smc => {
                if in_cache {
                    // A small patch store into protected code: finish it
                    // here, the page stays protected (§4.2a).
                    let mut regs = [0u64; 32];
                    regs[..31].copy_from_slice(&mc.regs);
                    regs[31] = mc.sp;
                    // SAFETY: `regs` is this thread's register file at `pc`.
                    if unsafe { cache.on_patch_fault(addr, pc, &mut regs) }.is_some() {
                        mc.regs.copy_from_slice(&regs[..31]);
                        mc.pc = pc + 4;
                        SMC.fetch_add(1, Ordering::Relaxed);
                        note_repeat(sig, pc, addr, "SMC patch store emulated");
                        return;
                    }
                }
                if cache.on_write_fault(addr) {
                    // Inline SMC: if the store rewrote its own multi-instruction
                    // region, mark the store single-step and exit via its recovery
                    // stub so the dispatcher re-runs it as a 1-inst region and
                    // re-fetches the updated bytes afterward.
                    if in_cache
                        && let Some(r) = cache.index().region_at(pc)
                        && r.inst_count() > 1
                        && r.overlaps_guest(addr, addr.saturating_add(16))
                        && let (Some(stub), Some(rip)) = (r.fault_stub(pc), r.guest_pc_at(pc))
                    {
                        cache.mark_single(rip);
                        let st = mc.regs[28] as *mut CpuState;
                        // SAFETY: runtime word of this thread's own `CpuState`.
                        unsafe { (*st).rt[W_INEXACT] |= SMC_RETRY_BIT };
                        mc.pc = stub;
                    }
                    SMC.fetch_add(1, Ordering::Relaxed);
                    note_repeat(sig, pc, addr, "SMC write fault resolved");
                    return;
                }
            }
            Step::Unaligned => {
                if emulate_unaligned(cache, mc) {
                    note_repeat(sig, pc, addr, "unaligned access emulated");
                    return;
                }
            }
            Step::RecoveryStub => {
                note_repeat(sig, pc, addr, "guest fault (recovery stub)");
                recovery_stub(cache, mc, addr);
                return;
            }
            Step::Default => {
                note_repeat(sig, pc, addr, "outside the code cache: default action");
                return default_action(sig);
            }
        }
    }
}

/// Finish an LSE2-faulting access at `mc.pc` in software and step over it.
fn emulate_unaligned(cache: &Cache<LinuxHost>, mc: &mut libc::mcontext_t) -> bool {
    let pc = mc.pc;
    // SAFETY: `pc` is inside the code cache, which is readable.
    let insn = unsafe { *(pc as *const u32) };
    let Some(a) = unaligned::decode(insn) else {
        return false;
    };
    let mut regs = [0u64; 32];
    regs[..31].copy_from_slice(&mc.regs);
    regs[31] = mc.sp;
    let ea = regs[a.rn].wrapping_add(a.offset as u64);
    let Some(end) = ea.checked_add(1 << a.size) else {
        return false;
    };
    if ea < MMAP_MIN || end > GUEST_TOP_64 {
        return false;
    }
    // A 16-byte-crossing store into SMC-held pages: release them before
    // running the software store so it never faults recursively.
    if !a.kind.is_load() {
        let p0 = ea & !0xfff;
        let p1 = (end - 1) & !0xfff;
        let smc0 = cache.on_write_fault(ea);
        let smc1 = p1 != p0 && cache.on_write_fault(end - 1);
        if (smc0 || smc1)
            && let Some(r) = cache.index().region_at(pc)
            && r.inst_count() > 1
            && r.overlaps_guest(ea, end)
            && let (Some(stub), Some(rip)) = (r.fault_stub(pc), r.guest_pc_at(pc))
        {
            cache.mark_single(rip);
            let st = mc.regs[28] as *mut CpuState;
            // SAFETY: runtime word of this thread's own `CpuState`.
            unsafe { (*st).rt[W_INEXACT] |= SMC_RETRY_BIT };
            mc.pc = stub;
            SMC.fetch_add(1, Ordering::Relaxed);
            return true;
        }
    }
    // SAFETY: the access lies in the guest window.
    unsafe { unaligned::emulate(a, &mut regs) };
    EMULATED.fetch_add(1, Ordering::Relaxed);
    if a.kind.is_plain()
        && let Some(rip) = cache.index().guest_pc_at(pc)
    {
        cache.mark_unaligned(rip);
    }
    mc.regs.copy_from_slice(&regs[..31]);
    mc.pc = pc + 4;
    true
}

/// Leave translated code with exact guest state and `Reason::Access`.
fn recovery_stub(cache: &Cache<LinuxHost>, mc: &mut libc::mcontext_t, addr: u64) {
    let pc = mc.pc;
    // x28 holds the thread's CpuState while translated code runs.
    let st = mc.regs[28] as *mut CpuState;
    // SAFETY: runtime words of the faulting thread's own state; the saved
    // registers are restored by the kernel on return.
    unsafe {
        (*st).rt[W_FAULT_ADDR] = addr;
        match cache.index().fault_stub(pc) {
            Some(s) => mc.pc = s,
            None => {
                (*st).rt[W_INEXACT] |= INEXACT_BIT;
                mc.regs[16] = pc;
                mc.regs[17] = Reason::Access as u64;
                mc.pc = cache.glue().trap;
            }
        }
    }
}
