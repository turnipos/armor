//! SIGSEGV/SIGBUS inside translated code: finish small patch stores into
//! SMC-held code pages (`Cache::on_patch_fault`), give other SMC writes
//! their page back (`Cache::on_write_fault`), finish unaligned
//! acquire/release accesses (LSE2 faults when they cross 16 bytes), or resume at the fault
//! point's recovery stub, which writes the exact guest state back and leaves
//! through the trap glue. A fault anywhere else in the cache is
//! an Armor bug: it is reported as inexact. Faults outside the cache go to
//! the previous handler.

use armor_core::state::Reason;
use armor_runtime::rt::{INEXACT_BIT, W_FAULT_ADDR, W_INEXACT};
use armor_runtime::{CodeIndex, unaligned};
use libc::{SA_ONSTACK, SA_SIGINFO, SIGBUS, SIGSEGV, c_int, c_void, siginfo_t};
use std::cell::Cell;
use std::sync::Once;

/// What the handler needs while translated code runs.
#[derive(Clone, Copy, Debug)]
pub struct Ctx {
    pub jit_lo: u64,
    pub jit_hi: u64,
    pub trap_glue: u64,
    /// The cache's lock-free region index.
    pub index: *const CodeIndex,
    /// Guest memory the unaligned emulation may touch.
    pub mem_lo: u64,
    pub mem_hi: u64,
    /// The cache, for writes to pages its SMC tracker holds read-only
    /// (null: none).
    pub smc: *const armor_runtime::Cache<crate::host::MacHost>,
}

/// Also mark each emulated access's guest instruction for split
/// retranslation (`Cache::mark_unaligned`), as the Wine hosts do. Off by
/// default so tests see every emulation; benchmarks turn it on.
pub static MARK_UNALIGNED: core::sync::atomic::AtomicBool =
    core::sync::atomic::AtomicBool::new(false);
/// Accesses the handler finished in software (tests read it).
pub static EMULATED: core::sync::atomic::AtomicU64 = core::sync::atomic::AtomicU64::new(0);
/// Hardware `SP` observed at the most recent fault inside translated code
/// (`SIGSEGV` or `SIGBUS`), used by tests verifying `runtime.md` §1 I2.
pub static LAST_FAULT_SP: core::sync::atomic::AtomicU64 = core::sync::atomic::AtomicU64::new(0);

/// [`LAST_FAULT_SP`] of the calling thread's own last fault (tests whose
/// binary runs other faulting tests in parallel).
pub fn last_fault_sp_here() -> u64 {
    THREAD_FAULT_SP.with(Cell::get)
}

thread_local! {
    /// Per thread: the handler runs on the thread whose translated code faulted.
    static CTX: Cell<*const Ctx> = const { Cell::new(core::ptr::null()) };
    /// [`Armed::rerun_split`]: this thread's run loop dispatches again after
    /// a split rerun (off by default: other loops would see a guest fault).
    static RERUN_ON: Cell<bool> = const { Cell::new(false) };
    /// The handler sent a plain access back through its recovery stub to
    /// rerun split (`armor-arm64ec`'s `retry_split`).
    static RETRY: Cell<bool> = const { Cell::new(false) };
    /// [`last_fault_sp_here`].
    static THREAD_FAULT_SP: Cell<u64> = const { Cell::new(0) };
}

/// Whether the last `Reason::Access` stop on this thread is a split rerun
/// (dispatch its instruction again) rather than a guest fault. Clears it.
pub fn take_retry() -> bool {
    RETRY.with(|r| r.replace(false))
}

/// Whether the 16 KiB host page holding `addr` is mapped (any protection).
fn mapped(addr: u64) -> bool {
    let mut v = 0 as libc::c_char;
    // SAFETY: one page, one output byte.
    unsafe { libc::mincore((addr & !0x3fff) as *const c_void, 1, &mut v) == 0 }
}
static mut OLD: [Option<libc::sigaction>; 2] = [None, None];

/// Arms the handler until dropped.
#[derive(Debug)]
pub struct Armed(*mut Ctx);

pub fn arm(c: Ctx) -> Armed {
    let p = Box::into_raw(Box::new(c));
    CTX.with(|x| x.set(p));
    Armed(p)
}

impl Armed {
    /// The caller's run loop handles [`take_retry`]: let the handler rerun a
    /// 16-byte-crossing plain access to mapped memory outside `mem_lo..mem_hi`
    /// split, as `armor-arm64ec` does for a native mapping Wine doesn't track.
    pub fn rerun_split(&self) {
        RERUN_ON.with(|r| r.set(true));
    }
}

impl Drop for Armed {
    fn drop(&mut self) {
        CTX.with(|x| x.set(core::ptr::null()));
        RERUN_ON.with(|r| r.set(false));
        RETRY.with(|r| r.set(false));
        // SAFETY: created by `Box::into_raw` in `arm`; the handler only reads
        // it while translated code runs, which has ended.
        drop(unsafe { Box::from_raw(self.0) });
    }
}

// macOS arm64 layout (checked against <sys/ucontext.h>): ucontext.uc_mcontext
// at 48; mcontext.__ss at 16; __x[0..29] then fp, lr, sp, pc.
const UC_MCONTEXT: usize = 48;
const SS: usize = 16;
const PC: usize = 32;

extern "C" fn handler(sig: c_int, info: *mut siginfo_t, uc: *mut c_void) {
    let c = CTX.with(Cell::get);
    // SAFETY: the kernel passes a valid ucontext; its mcontext pointer and
    // register block follow the layout above.
    let ss = unsafe { (*(uc.cast::<u8>().add(UC_MCONTEXT) as *const *mut u8)).add(SS) as *mut u64 };
    // SAFETY: `ss` points at the saved register block (see above).
    let pc = unsafe { *ss.add(PC) };
    // SAFETY: `c` is null or the live context from `arm`.
    let Some(c) = (unsafe { c.as_ref() }) else {
        return chain(sig);
    };
    if pc < c.jit_lo || pc >= c.jit_hi {
        return chain(sig);
    }
    // SAFETY: word 31 of the saved register block is hardware `SP`.
    let sp = unsafe { *ss.add(31) };
    LAST_FAULT_SP.store(sp, core::sync::atomic::Ordering::Relaxed);
    THREAD_FAULT_SP.with(|s| s.set(sp));
    // SAFETY: the kernel's siginfo for this fault.
    let fault_addr = unsafe { info.as_ref() }.map_or(0, |i| i.si_addr as u64);
    // Guard-page RAS overflow/underflow (`x23 = RAS_SP`): check BEFORE SMC and
    // unaligned handlers (on macOS `VM_PROT_NONE` raises `SIGBUS`, and this
    // must fire even when `c.smc` is null).
    // SAFETY: `ss` holds saved registers (`x28` = `CpuState`); `pc` is in JIT.
    let st_ptr = unsafe { *ss.add(28) } as *mut armor_core::state::CpuState;
    // SAFETY: `pc` is inside `jit_lo..jit_hi` and `st_ptr` is this thread's state.
    let ras_fix =
        unsafe { armor_runtime::thread::handle_ras_guard_fault(pc, fault_addr, st_ptr, 16 << 10) };
    if let Some(new_x23) = ras_fix {
        // SAFETY: word 23 of the saved register block is `x23`.
        unsafe { *ss.add(23) = new_x23 };
        return;
    }
    // SAFETY: `smc` is null or the live cache (see `arm`).
    let smc = unsafe { c.smc.as_ref() };
    let mut regs = [0u64; 32];
    for (i, r) in regs.iter_mut().enumerate() {
        // SAFETY: x0..x28, fp, lr, sp are the first 32 saved words.
        *r = unsafe { *ss.add(i) };
    }
    // SAFETY: `pc` is inside our JIT region, which is readable.
    let insn = unsafe { *(pc as *const u32) };
    let unal = unaligned::decode(insn);
    // An LSE2 alignment fault (an acquire/release or atomic access across 16
    // bytes), which ARM64 raises before a permission fault. macOS sends
    // `SIGBUS` for both, so the access itself tells them apart.
    let crosses =
        unal.is_some_and(|a| (regs[a.rn].wrapping_add(a.offset as u64) & 15) + (1 << a.size) > 16);
    if let Some(cache) = smc
        && !crosses
    {
        // A small patch store into protected code: finish it here and step
        // over it, the page stays protected (§4.2a).
        // SAFETY: `regs` is this thread's register file at `pc`.
        if unsafe { cache.on_patch_fault(fault_addr, pc, &mut regs) }.is_some() {
            for (i, r) in regs.iter().enumerate().take(31) {
                // SAFETY: writing back x0..x30 in the saved block.
                unsafe { *ss.add(i) = *r };
            }
            // SAFETY: resume after the emulated store.
            unsafe { *ss.add(PC) = pc + 4 };
            return;
        }
        // A write to a page the SMC tracker holds read-only.
        if cache.on_write_fault(fault_addr) {
            // Retry the write; the page is writable again.
            return;
        }
    }
    if sig == SIGBUS
        && let Some(a) = unal
    {
        {
            let addr = regs[a.rn].wrapping_add(a.offset as u64);
            // checked_add: a wild guest address near 2^64 would wrap past the check.
            let end = addr.checked_add(1 << a.size);
            if let Some(e) = end
                && addr >= c.mem_lo
                && e <= c.mem_hi
            {
                // A 16-byte-crossing store into SMC-held pages: give them
                // back first (the software store below must not fault).
                if !a.kind.is_load()
                    && let Some(cache) = smc
                {
                    cache.on_write_fault(addr);
                    cache.on_write_fault(e - 1);
                }
                // SAFETY: the access lies in guest memory we mapped.
                unsafe { unaligned::emulate(a, &mut regs) };
                EMULATED.fetch_add(1, core::sync::atomic::Ordering::Relaxed);
                if MARK_UNALIGNED.load(core::sync::atomic::Ordering::Relaxed)
                    // SAFETY: `smc` and `index` are null or live (see `arm`).
                    && let (Some(cache), Some(ix)) = unsafe { (c.smc.as_ref(), c.index.as_ref()) }
                    && let Some(rip) = ix.guest_pc_at(pc)
                {
                    cache.mark_unaligned(rip);
                }
                for (i, r) in regs.iter().enumerate().take(31) {
                    // SAFETY: writing back x0..x30 in the saved block.
                    unsafe { *ss.add(i) = *r };
                }
                // SAFETY: resume after the emulated instruction.
                unsafe { *ss.add(PC) = pc + 4 };
                return;
            }
            // Mapped but not guest memory we vouch for: as `armor-arm64ec`
            // does for a native mapping Wine doesn't track, a plain load or
            // store reruns split from its recovery stub.
            if crosses
                && RERUN_ON.with(Cell::get)
                && a.kind.is_plain()
                && mapped(addr)
                // SAFETY: `smc` and `index` are null or live (see `arm`).
                && let (Some(cache), Some(ix)) = (smc, unsafe { c.index.as_ref() })
                && let (Some(stub), Some(rip)) = (ix.fault_stub(pc), ix.guest_pc_at(pc))
            {
                cache.mark_unaligned(rip);
                RETRY.with(|r| r.set(true));
                // SAFETY: the stub writes the exact state before the access.
                unsafe { *ss.add(PC) = stub };
                return;
            }
        }
    }
    // SAFETY: x28 holds the thread's CpuState while translated code runs.
    let st = unsafe { *ss.add(28) } as *mut armor_core::state::CpuState;
    // SAFETY: the kernel's siginfo for this fault.
    let addr = unsafe { info.as_ref() }.map_or(0, |i| i.si_addr as u64);
    // SAFETY: `index` is the live cache's index (see `arm`).
    let stub = unsafe { c.index.as_ref() }.and_then(|ix| ix.fault_stub(pc));
    // SAFETY: rewriting saved registers the kernel restores on return, and
    // runtime words of the faulting thread's own state.
    unsafe {
        (*st).rt[W_FAULT_ADDR] = addr;
        match stub {
            Some(s) => *ss.add(PC) = s,
            None => {
                (*st).rt[W_INEXACT] |= INEXACT_BIT;
                *ss.add(16) = pc;
                *ss.add(17) = Reason::Access as u64;
                *ss.add(PC) = c.trap_glue;
            }
        }
    }
}

/// Not ours: put the previous handler back and let the access fault again.
fn chain(sig: c_int) {
    let k = (sig == SIGBUS) as usize;
    // SAFETY: OLD is written once in `install`, before the handler is live.
    let old = unsafe { (*core::ptr::addr_of!(OLD))[k] };
    if let Some(o) = old {
        // SAFETY: restoring a sigaction the kernel gave us.
        unsafe { libc::sigaction(sig, &o, core::ptr::null_mut()) };
    }
}

/// Install the handler (once per process) and an alternate signal stack for
/// this thread: translated code runs with SP inside guest memory.
pub fn install() -> Result<(), String> {
    static ONCE: Once = Once::new();
    let mut err = Ok(());
    ONCE.call_once(|| {
        for (k, sig) in [SIGSEGV, SIGBUS].into_iter().enumerate() {
            // SAFETY: plain sigaction setup with a handler of the SA_SIGINFO shape.
            unsafe {
                let mut sa: libc::sigaction = core::mem::zeroed();
                sa.sa_sigaction = handler as *const () as usize;
                sa.sa_flags = SA_SIGINFO | SA_ONSTACK;
                libc::sigemptyset(&mut sa.sa_mask);
                let mut old: libc::sigaction = core::mem::zeroed();
                if libc::sigaction(sig, &sa, &mut old) != 0 {
                    err = Err(format!("sigaction: {}", std::io::Error::last_os_error()));
                }
                (*core::ptr::addr_of_mut!(OLD))[k] = Some(old);
            }
        }
    });
    err?;
    alt_stack()
}

fn alt_stack() -> Result<(), String> {
    // SAFETY: querying and setting this thread's alternate stack; the
    // leaked buffer lives for the rest of the process.
    unsafe {
        let mut cur: libc::stack_t = core::mem::zeroed();
        libc::sigaltstack(core::ptr::null(), &mut cur);
        if cur.ss_flags & libc::SS_DISABLE == 0 && cur.ss_size >= 32 << 10 {
            return Ok(());
        }
        let size = 128 << 10;
        let buf = Box::leak(vec![0u8; size].into_boxed_slice());
        let st = libc::stack_t {
            ss_sp: buf.as_mut_ptr().cast(),
            ss_size: size,
            ss_flags: 0,
        };
        if libc::sigaltstack(&st, core::ptr::null_mut()) != 0 {
            return Err(format!("sigaltstack: {}", std::io::Error::last_os_error()));
        }
    }
    Ok(())
}
