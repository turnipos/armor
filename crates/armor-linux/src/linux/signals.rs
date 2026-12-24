//! Guest signals on aarch64 Linux (`docs/linux-elf.md` §8). Pure frame
//! work lives in `crate::signal`; this module owns the host side:
//!
//! - **Host handler.** A signal the guest handles gets Armor's host handler
//!   (`SA_SIGINFO`, no `SA_RESTART`, so blocking syscalls return `EINTR`).
//!   It records the signal and its `siginfo` in the thread's [`ThreadSig`]
//!   and rings the thread's doorbell (`W_POLL`), so the next region entry
//!   stops with exact guest state.
//! - **Delivery points.** (1) `LinuxHost::doorbell` at a region boundary,
//!   (2) after every syscall (with `SA_RESTART` handling for `-EINTR`),
//!   (3) synchronous guest faults (`Stop::Fault`) as `SIGSEGV`/`SIGFPE`/
//!   `SIGILL`/`SIGTRAP`.
//! - **Masks.** The guest mask lives in `ThreadCtx.sigmask`; the host mask
//!   mirrors it minus the signals Armor's runtime needs (`HOST_OWNED`).

use super::host::sys;
use super::mem;
use super::syscall::{Process, ThreadCtx};
use crate::abi::signal::{KernelSigaction, StackT, sig};
use crate::abi::x86_64::reg;
use crate::signal::{
    self as s, Default as DefAct, FPSTATE_SIZE, FrameSpec, SigInfo, Trap, UC_SIZE, bit,
};
use armor_core::state::CpuState;
use armor_runtime::rt::{DOORBELL, W_POLL, word};
use std::cell::{Cell, UnsafeCell};
use std::sync::atomic::{AtomicPtr, AtomicU64, Ordering};

/// Signals Armor's runtime needs (faults, SMC, unaligned atomics): the guest
/// may block or handle them only through Armor, never on the host.
pub const HOST_OWNED: u64 =
    bit(sig::SIGSEGV) | bit(sig::SIGBUS) | bit(sig::SIGILL) | bit(sig::SIGFPE) | bit(sig::SIGTRAP);

/// What the host handler leaves for the thread.
#[derive(Debug)]
pub struct ThreadSig {
    pending: AtomicU64,
    infos: UnsafeCell<[[u8; 128]; 64]>,
    state: AtomicPtr<CpuState>,
}

// SAFETY: `infos[i]` is written by the handler before `pending` bit i is set
// (release) and read by the same thread after seeing the bit (acquire).
unsafe impl Sync for ThreadSig {}

thread_local! {
    static CUR: Cell<*const ThreadSig> = const { Cell::new(core::ptr::null()) };
    static CTX: Cell<*mut ThreadCtx> = const { Cell::new(core::ptr::null_mut()) };
}

/// Register the calling thread: its pending set, its `CpuState` (for the
/// doorbell) and its `ThreadCtx` (for doorbell-time delivery).
pub fn attach(st: *mut CpuState, ctx: *mut ThreadCtx) -> Box<ThreadSig> {
    let ts = Box::new(ThreadSig {
        pending: AtomicU64::new(0),
        infos: UnsafeCell::new([[0; 128]; 64]),
        state: AtomicPtr::new(st),
    });
    CUR.with(|c| c.set(&*ts));
    CTX.with(|c| c.set(ctx));
    ts
}

/// Unregister before the thread's state goes away.
pub fn detach() {
    CUR.with(|c| c.set(core::ptr::null()));
    CTX.with(|c| c.set(core::ptr::null_mut()));
}

fn cur() -> Option<&'static ThreadSig> {
    // SAFETY: set by `attach` to a Box the run loop keeps until `detach`.
    CUR.with(|c| unsafe { c.get().as_ref() })
}

/// Fast-path flag: set by `host_handler` whenever any host signal has been
/// queued on any thread, allowing `after_syscall` to skip TLS + mask work on
/// the common signal-free path.
static ANY_SIGNAL_QUEUED: core::sync::atomic::AtomicBool =
    core::sync::atomic::AtomicBool::new(false);

extern "C" fn host_handler(signo: libc::c_int, info: *mut libc::siginfo_t, _uc: *mut libc::c_void) {
    let Some(ts) = cur() else { return };
    let i = ((signo - 1) & 63) as usize;
    // SAFETY: the kernel's siginfo is 128 bytes; `infos[i]` is only read
    // after the pending bit below is observed.
    unsafe {
        core::ptr::copy_nonoverlapping(info as *const u8, (*ts.infos.get())[i].as_mut_ptr(), 128);
    }
    ts.pending.fetch_or(1 << i, Ordering::Release);
    ANY_SIGNAL_QUEUED.store(true, Ordering::Release);
    let st = ts.state.load(Ordering::Acquire);
    if !st.is_null() {
        // SAFETY: the thread's registered CpuState; W_POLL is atomic.
        unsafe { word(st, W_POLL).fetch_or(DOORBELL, Ordering::AcqRel) };
    }
}

/// `CLONE_CLEAR_SIGHAND` (in a new process): every handled signal goes back
/// to `SIG_DFL`; ignored ones stay ignored (`flush_signal_handlers`).
pub fn clear_handlers(p: &Process) {
    let mut acts = p.sigactions.lock().unwrap_or_else(|e| e.into_inner());
    for (i, a) in acts.iter_mut().enumerate() {
        if a.handler != 1 {
            let was = a.handler;
            *a = KernelSigaction::default();
            if was > 1 {
                set_host_disposition(i as u32 + 1, 0);
            }
        }
    }
}

/// Point host signal `signo` at Armor's handler (the guest installed a
/// handler), or set it to `SIG_DFL`/`SIG_IGN`.
pub fn set_host_disposition(signo: u32, guest_handler: u64) {
    if HOST_OWNED & bit(signo) != 0 {
        return;
    }
    // SAFETY: plain sigaction setup; the handler has the SA_SIGINFO shape.
    unsafe {
        let mut sa: libc::sigaction = core::mem::zeroed();
        sa.sa_sigaction = match guest_handler {
            0 => libc::SIG_DFL,
            1 => libc::SIG_IGN,
            _ => host_handler as *const () as usize,
        };
        sa.sa_flags = if guest_handler > 1 {
            libc::SA_SIGINFO | libc::SA_ONSTACK
        } else {
            0
        };
        libc::sigfillset(&mut sa.sa_mask);
        libc::sigaction(signo as i32, &sa, core::ptr::null_mut());
    }
}

/// The guest's actions at start: `SIG_IGN` survives `execve`, handlers
/// don't (a re-executed Armor inherits the host dispositions).
pub fn inherited_actions() -> [KernelSigaction; 64] {
    let mut t = [KernelSigaction::default(); 64];
    for (i, a) in t.iter_mut().enumerate() {
        let signo = i as i32 + 1;
        // SAFETY: queries one disposition into a zeroed struct.
        let ign = unsafe {
            let mut old: libc::sigaction = core::mem::zeroed();
            libc::sigaction(signo, core::ptr::null(), &mut old) == 0
                && old.sa_sigaction == libc::SIG_IGN
        };
        if ign && HOST_OWNED & bit(signo as u32) == 0 {
            a.handler = 1;
        }
    }
    t
}

/// The blocked mask this process started with (kept across `execve`).
pub fn inherited_mask() -> u64 {
    let mut old = 0u64;
    // SAFETY: SIG_BLOCK with no new set only reads the mask into `old`.
    unsafe {
        sys(
            libc::SYS_rt_sigprocmask,
            [0, 0, &mut old as *mut u64 as u64, 8, 0, 0],
        )
    };
    old & !HOST_OWNED & !s::UNBLOCKABLE
}

/// Mirror the guest mask on the host thread.
pub fn set_host_mask(mask: u64) {
    let host = mask & !HOST_OWNED;
    // SAFETY: SIG_SETMASK with our 8-byte set.
    unsafe {
        sys(
            libc::SYS_rt_sigprocmask,
            [2, &host as *const u64 as u64, 0, 8, 0, 0],
        )
    };
}

/// Pending, recorded and not blocked by `mask`.
pub fn pending_unblocked(mask: u64) -> u64 {
    cur().map_or(0, |ts| ts.pending.load(Ordering::Acquire) & !mask)
}

/// All signals recorded for this thread (`rt_sigpending` adds the host's).
pub fn pending_all() -> u64 {
    cur().map_or(0, |ts| ts.pending.load(Ordering::Acquire))
}

/// Take the lowest-numbered pending signal not in `mask`.
fn take(mask: u64) -> Option<(u32, SigInfo)> {
    let ts = cur()?;
    let p = ts.pending.load(Ordering::Acquire) & !mask;
    if p == 0 {
        return None;
    }
    let i = p.trailing_zeros() as usize;
    ts.pending.fetch_and(!(1 << i), Ordering::AcqRel);
    // SAFETY: bit i was observed set (acquire), so `infos[i]` is complete.
    let info = unsafe { (*ts.infos.get())[i] };
    Some((i as u32 + 1, SigInfo(info)))
}

/// End the process the way an unhandled `signo` does (core/term status
/// for the parent's `wait`).
pub fn die(p: &Process, signo: u32) -> ! {
    p.save_caches();
    // SAFETY: restore the default action, unblock, re-raise on this thread.
    unsafe {
        libc::signal(signo as i32, libc::SIG_DFL);
        let all: u64 = 0;
        sys(
            libc::SYS_rt_sigprocmask,
            [2, &all as *const u64 as u64, 0, 8, 0, 0],
        );
        sys(
            libc::SYS_tgkill,
            [
                libc::getpid() as u64,
                libc::gettid() as u64,
                u64::from(signo),
                0,
                0,
                0,
            ],
        );
        libc::_exit(128 + signo as i32)
    }
}

/// Run `signo`'s guest handler from `st` (exact state): write the frame,
/// switch `st` to the handler. Returns `false` when nothing ran (ignored).
/// `sync`: a fault the guest can't ignore or block (Linux `force_sig`).
pub fn deliver(
    p: &Process,
    ctx: &mut ThreadCtx,
    st: &mut CpuState,
    signo: u32,
    info: SigInfo,
    trap: Trap,
    sync: bool,
) -> bool {
    let i = (signo - 1) as usize;
    let act: KernelSigaction = p.sigactions.lock().unwrap_or_else(|e| e.into_inner())[i];
    let blocked = ctx.sigmask & bit(signo) != 0;
    match act.handler {
        _ if sync && (blocked || act.handler <= 1) => die(p, signo),
        0 => match s::default_action(signo) {
            DefAct::Ignore | DefAct::Continue => return false,
            DefAct::Stop => {
                // SAFETY: stop this process like the kernel would.
                unsafe { libc::kill(libc::getpid(), libc::SIGSTOP) };
                return false;
            }
            DefAct::Terminate => die(p, signo),
        },
        1 => return false,
        _ => {}
    }
    let oldmask = ctx.suspend_mask.take().unwrap_or(ctx.sigmask);
    let sp = if p.i386 {
        u64::from(st.esp())
    } else {
        st.gpr[reg::RSP]
    };
    let plan = s::plan(&act, signo, ctx.sigmask, &ctx.altstack, sp);
    let saved = *st;
    let fr = if p.i386 {
        s::build32(
            st,
            &s::FrameSpec32 {
                signo,
                info,
                trap,
                oldmask,
                altstack: ctx.altstack,
                plan,
                gs: ctx.sel[1],
                vdso_rt_sigreturn: if p.vdso != 0 {
                    p.vdso + crate::vdso::KERNEL_RT_SIGRETURN
                } else {
                    0
                },
            },
        )
    } else {
        s::build(
            st,
            &FrameSpec {
                signo,
                info,
                trap,
                oldmask,
                altstack: ctx.altstack,
                plan,
            },
        )
    };
    if mem::write(fr.sp, &fr.bytes).is_err() {
        // Unwritable stack: Linux forces SIGSEGV.
        *st = saved;
        die(p, sig::SIGSEGV);
    }
    if p.strace {
        flog!(
            "[{}] --- signal {signo} (code {}) -> handler {:#x}, frame {:#x}",
            // SAFETY: no arguments.
            unsafe { libc::gettid() },
            info.code(),
            plan.handler,
            fr.sp
        );
    }
    ctx.sigmask = plan.mask;
    set_host_mask(ctx.sigmask);
    if plan.reset {
        p.sigactions.lock().unwrap_or_else(|e| e.into_inner())[i] = KernelSigaction::default();
        set_host_disposition(signo, 0);
    }
    // The interrupted exit must not be linked to the handler.
    st.exit_site = 0;
    true
}

/// Deliver every pending, unblocked signal (each frame stacks on the
/// previous handler's, as Linux does on one return to user mode).
pub fn deliver_pending(p: &Process, ctx: &mut ThreadCtx, st: &mut CpuState) {
    while let Some((signo, info)) = take(ctx.sigmask) {
        deliver(p, ctx, st, signo, info, Trap::default(), false);
    }
}

/// Pure integer/non-allocating check called from `syscall_fast`'s cold `-EINTR`
/// path: true iff an unblocked pending guest signal has `SA_RESTART` and `nr` is
/// restartable (matching [`after_syscall`]).
pub(super) fn should_restart_eintr(nr: u64) -> bool {
    if !ANY_SIGNAL_QUEUED.load(Ordering::Relaxed) || !crate::signal::restartable(nr) {
        return false;
    }
    let Some(p) = super::process() else {
        return false;
    };
    // SAFETY: `CTX` is set by `attach` for this thread's run loop; no `&mut ThreadCtx`
    // is live while translated code (including `syscall_fast`) runs.
    let Some(ctx) = CTX.with(|c| unsafe { c.get().as_ref() }) else {
        return false;
    };
    let pend = pending_unblocked(ctx.sigmask);
    if pend == 0 {
        return false;
    }
    let first = pend.trailing_zeros() as usize;
    let act = p.sigactions.lock().unwrap_or_else(|e| e.into_inner())[first];
    act.handler > 1 && act.flags & crate::abi::signal::sa::SA_RESTART != 0
}

/// After a syscall returned `ret` (already in `rax`): if it was interrupted
/// by a handled signal and that handler has `SA_RESTART`, rewind to the
/// `syscall` instruction (`rax` = the number) so it runs again after the
/// handler; then deliver.
pub fn after_syscall(
    p: &Process,
    ctx: &mut ThreadCtx,
    st: &mut CpuState,
    nr: u64,
    ret: u64,
    restartable: bool,
) {
    if !ANY_SIGNAL_QUEUED.load(Ordering::Relaxed) {
        return;
    }
    let pend = pending_unblocked(ctx.sigmask);
    if pend == 0 {
        return;
    }
    let eintr = crate::abi::neg(crate::abi::errno::EINTR);
    let interrupted = ret == eintr || (p.i386 && ret == eintr & 0xffff_ffff);
    if interrupted && restartable {
        let first = pend.trailing_zeros() as usize;
        let act = p.sigactions.lock().unwrap_or_else(|e| e.into_inner())[first];
        if act.handler > 1 && act.flags & crate::abi::signal::sa::SA_RESTART != 0 {
            st.rip -= 2;
            st.gpr[reg::RAX] = nr;
        }
    }
    deliver_pending(p, ctx, st);
}

/// `rt_sigreturn`: restore the interrupted state from the frame at `rsp`.
/// Returns the restored `rax` (the loop writes it back as the result).
pub fn sigreturn(p: &Process, ctx: &mut ThreadCtx, st: &mut CpuState) -> u64 {
    if p.i386 {
        // rt_sigreturn: `ret` popped pretcode, so the frame is at esp - 4.
        return sigreturn32(p, ctx, st, u64::from(st.esp()).wrapping_sub(4));
    }
    let mut uc = [0u8; UC_SIZE];
    if mem::read(st.gpr[reg::RSP], &mut uc).is_err() {
        die(p, sig::SIGSEGV);
    }
    let r = s::restore(st, &uc);
    if r.fpstate != 0 {
        let mut fp = [0u8; FPSTATE_SIZE];
        if mem::read(r.fpstate, &mut fp).is_ok() {
            s::decode_fpstate(st, &fp);
        } else if mem::read(r.fpstate, &mut fp[..512]).is_ok() {
            s::decode_fpstate(st, &fp[..512]);
        } else {
            die(p, sig::SIGSEGV);
        }
    }
    ctx.sigmask = r.mask;
    set_host_mask(ctx.sigmask);
    // restore_altstack: take the saved settings back unless we're on it.
    if !s::on_altstack(&ctx.altstack, st.gpr[reg::RSP]) {
        ctx.altstack = StackT {
            ss_flags: r.altstack.ss_flags & !s::SS_ONSTACK,
            ..r.altstack
        };
    }
    st.exit_site = 0;
    st.gpr[reg::RAX]
}

/// i386 `rt_sigreturn`/`sigreturn` from the frame at `frame` (Armor always
/// builds `rt_sigframe_ia32`; glibc's non-`SA_SIGINFO` restorer pops one
/// more word before `sigreturn`, so callers pass `esp - 8` for that one).
pub fn sigreturn32(p: &Process, ctx: &mut ThreadCtx, st: &mut CpuState, frame: u64) -> u64 {
    let mut uc = [0u8; s::frame32::UC_SIZE];
    if mem::read(frame + s::frame32::UC, &mut uc).is_err() {
        die(p, sig::SIGSEGV);
    }
    let (r, gs) = s::restore32(st, &uc);
    if r.fpstate != 0 {
        let mut fp = [0u8; s::FPSTATE32_SIZE];
        if mem::read(r.fpstate, &mut fp).is_ok() {
            s::decode_fpstate32(st, &fp);
        } else if mem::read(r.fpstate, &mut fp[..112]).is_ok() {
            s::decode_fpstate32(st, &fp[..112]);
        }
    }
    ctx.sel[1] = gs;
    st.seg_base[1] = ctx.tls.base_for_selector(gs).unwrap_or(0);
    ctx.sigmask = r.mask;
    set_host_mask(ctx.sigmask);
    if !s::on_altstack(&ctx.altstack, u64::from(st.esp())) {
        ctx.altstack = StackT {
            ss_flags: r.altstack.ss_flags & !s::SS_ONSTACK,
            ..r.altstack
        };
    }
    st.exit_site = 0;
    st.gpr[reg::RAX]
}

/// `rt_sigsuspend` / `pause`: wait with `mask` until a handled signal
/// arrives; the frame records the mask from before the call.
pub fn suspend(ctx: &mut ThreadCtx, mask: u64) -> u64 {
    let old = ctx.sigmask;
    ctx.suspend_mask = Some(old);
    ctx.sigmask = mask & !s::UNBLOCKABLE;
    let host = ctx.sigmask & !HOST_OWNED;
    // SAFETY: waits for a signal with our 8-byte mask.
    let r = unsafe {
        sys(
            libc::SYS_rt_sigsuspend,
            [&host as *const u64 as u64, 8, 0, 0, 0, 0],
        )
    };
    // The handler runs with the suspend mask; `rt_sigreturn` restores `old`
    // from the frame. With nothing to deliver, put it back now.
    if pending_unblocked(ctx.sigmask) == 0 {
        ctx.sigmask = old;
        ctx.suspend_mask = None;
        set_host_mask(old);
    }
    r
}

/// `ARMOR_SAMPLE`: the sampler thread sets this before ringing every
/// thread's doorbell; each thread then logs where it is.
pub static SAMPLE: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

fn log_sample(st: &CpuState) {
    let mut code = [0u8; 16];
    let n = mem::read_partial(st.rip, &mut code);
    flog!(
        "[{}] sample rip {:#x} rsp {:#x} rax {:#x} rcx {:#x} rdx {:#x} rsi {:#x} rdi {:#x} code {:02x?}",
        // SAFETY: no arguments.
        unsafe { libc::gettid() },
        st.rip,
        st.gpr[reg::RSP],
        st.gpr[reg::RAX],
        st.gpr[reg::RCX],
        st.gpr[reg::RDX],
        st.gpr[reg::RSI],
        st.gpr[reg::RDI],
        &code[..n]
    );
}

extern "C" fn host_sample(_: libc::c_int, _: *mut libc::siginfo_t, uc: *mut libc::c_void) {
    // SAFETY: the kernel's ucontext for this thread.
    let mc = unsafe { &(*(uc as *const libc::ucontext_t)).uc_mcontext };
    let (lo, hi) = super::cache().code_range();
    let base = host_image_base();
    flog!(
        "[{}] host-sample pc {:#x} lr {:#x} (image+{:#x} / image+{:#x}){}",
        // SAFETY: no arguments.
        unsafe { libc::gettid() },
        mc.pc,
        mc.regs[30],
        mc.pc.wrapping_sub(base),
        mc.regs[30].wrapping_sub(base),
        if mc.pc >= lo && mc.pc < hi {
            " in code cache"
        } else {
            ""
        }
    );
}

/// Load address of Armor's own static-PIE image (for offline symbolizing).
fn host_image_base() -> u64 {
    static BASE: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *BASE.get_or_init(|| {
        let me = host_image_base as *const () as u64;
        std::fs::read_to_string("/proc/self/maps")
            .ok()
            .and_then(|m| {
                let exe = std::fs::read_link("/proc/self/exe").ok()?;
                let exe = exe.to_str()?.to_string();
                m.lines()
                    .filter(|l| l.ends_with(&exe))
                    .filter_map(super::host::parse_maps_line)
                    .map(|(lo, _, _)| lo)
                    .min()
                    .filter(|&b| b <= me)
            })
            .unwrap_or(0)
    })
}

/// `ARMOR_SAMPLE` only: SIGPROF logs the interrupted host PC.
pub fn install_host_sampler() {
    let _ = host_image_base();
    // SAFETY: plain sigaction with an SA_SIGINFO handler.
    unsafe {
        let mut sa: libc::sigaction = core::mem::zeroed();
        sa.sa_sigaction = host_sample as *const () as usize;
        sa.sa_flags = libc::SA_SIGINFO | libc::SA_ONSTACK | libc::SA_RESTART;
        libc::sigemptyset(&mut sa.sa_mask);
        libc::sigaction(libc::SIGPROF, &sa, core::ptr::null_mut());
    }
}

/// Send SIGPROF to every thread of this process but the caller.
pub fn sample_host_threads() {
    // SAFETY: no arguments.
    let (pid, me) = unsafe { (libc::getpid(), libc::gettid()) };
    let Ok(dir) = std::fs::read_dir("/proc/self/task") else {
        return;
    };
    for e in dir.flatten() {
        if let Some(tid) = e.file_name().to_str().and_then(|s| s.parse::<i32>().ok())
            && tid != me
        {
            // SAFETY: signals a thread of our own process.
            unsafe { libc::syscall(libc::SYS_tgkill, pid, tid, libc::SIGPROF) };
        }
    }
}

/// The doorbell: exact state at a region boundary.
pub fn on_doorbell(st: &mut CpuState) {
    if SAMPLE.load(Ordering::Relaxed) {
        log_sample(st);
    }
    let Some(p) = super::process() else { return };
    // SAFETY: set by `attach` to the run loop's ThreadCtx, which holds no
    // live reference while translated code (and so this callback) runs.
    let Some(ctx) = CTX.with(|c| unsafe { c.get().as_mut() }) else {
        return;
    };
    deliver_pending(p, ctx, st);
}
