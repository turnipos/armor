//! The aarch64 Linux side: host, loader, syscalls, and the per-thread run
//! loop (`docs/linux-elf.md` §6–§7).
//!
//! **Syscall gate.** `armor-core` ends a region at x86-64 `syscall` (`0F 05`)
//! with `Reason::Syscall`: `rcx = next_rip`, `r11 = RFLAGS` already written,
//! `rip = next_rip`, every other register exact. The loop runs the call and
//! writes `rax`. `int 0x80` / `sysenter` (`Reason::LinuxInt80` /
//! `LinuxSysenter`, i386 numbering) are 5d.
//!
//! **Signals** (`signals.rs`): guest faults (`Stop::Fault`) become
//! `SIGSEGV`/`SIGFPE`/`SIGILL`/`SIGTRAP` frames; host signals for guest
//! handlers are delivered after each syscall and at region boundaries
//! through the runtime's doorbell (`LinuxHost::doorbell`).

/// Armor's own diagnostics (`--strace`, `ARMOR_STATS`, errors) go to a
/// private duplicate of the original stderr, so a guest that closes or
/// redirects fd 2 (GNU coreutils' `close_stdout`, daemons) doesn't swallow them.
macro_rules! flog {
    ($($t:tt)*) => {
        $crate::linux::log_line(&format!($($t)*))
    };
}

pub mod diskcache;
pub mod fault;
pub mod host;
pub mod loader;
pub mod mem;
pub mod ptrace;
pub mod signals;
pub mod syscall;
pub mod syscall32;
pub mod syscall_fast;
pub mod vdso_fast;

use crate::abi::x86_64 as x64;
use crate::cli::Options;
use crate::elf::Class;
use crate::rootfs::RootFs;
use crate::vma::Vma;
use armor_core::state::{CpuState, Reason};
use armor_runtime::{Cache, Config, Stop};
use host::LinuxHost;
use std::sync::{Mutex, OnceLock};
use syscall::{Out, Process, ThreadCtx};

static CACHE: OnceLock<&'static Cache<LinuxHost>> = OnceLock::new();
static LOG_FD: std::sync::atomic::AtomicI32 = std::sync::atomic::AtomicI32::new(2);

/// Move Armor's log to a high close-on-exec copy of stderr.
fn init_log() {
    // SAFETY: F_DUPFD_CLOEXEC takes an integer.
    let fd = unsafe { libc::fcntl(2, libc::F_DUPFD_CLOEXEC, 1000) };
    if fd >= 0 {
        LOG_FD.store(fd, std::sync::atomic::Ordering::Relaxed);
    }
}

/// One line of Armor diagnostics (see `flog!`).
pub(crate) fn log_line(s: &str) {
    let mut b = Vec::with_capacity(s.len() + 1);
    b.extend_from_slice(s.as_bytes());
    b.push(b'\n');
    let fd = LOG_FD.load(std::sync::atomic::Ordering::Relaxed);
    // SAFETY: writes our buffer.
    unsafe { libc::write(fd, b.as_ptr().cast(), b.len()) };
}
static PROCESS: OnceLock<&'static Process> = OnceLock::new();

pub(crate) fn process() -> Option<&'static Process> {
    PROCESS.get().copied()
}

pub(crate) fn cache() -> &'static Cache<LinuxHost> {
    CACHE
        .get()
        .copied()
        .expect("cache set before any guest thread runs")
}

thread_local! {
    /// `(pc, nx)` when this thread's last code fetch got no bytes: the
    /// `Reason::Access` stop at `pc` that follows is an instruction fetch
    /// fault (`nx`: the guest mapping lacks `PROT_EXEC`).
    static FETCH_FAULT: core::cell::Cell<Option<(u64, bool)>> =
        const { core::cell::Cell::new(None) };
}

/// Guest code bytes at `pc`, enforcing the guest's NX: only bytes in guest
/// mappings with `PROT_EXEC` (the host has none, `host_prot`). Addresses no
/// guest mapping covers fall back to what the host can read.
fn fetch(pc: u64, buf: &mut [u8]) -> usize {
    let exec = host::GUEST_MAPS
        .read()
        .unwrap_or_else(|e| e.into_inner())
        .exec_len(pc, buf.len() as u64);
    let n = match exec {
        Some(0) => 0,
        Some(n) => mem::read_partial(pc, &mut buf[..n as usize]),
        None => mem::read_partial(pc, buf),
    };
    FETCH_FAULT.with(|f| f.set((n == 0).then_some((pc, exec == Some(0)))));
    n
}

/// Register a private read-only range `[lo, hi)` for `PROOF_READONLY_PAGE`
/// under `Policy::Proven` (never persisted to `.armorcache` as code).
pub(crate) fn register_readonly_range(cache: &Cache<LinuxHost>, lo: u64, hi: u64) {
    if lo >= hi {
        return;
    }
    cache.add_pe_hints(armor_runtime::hints::ModuleHints {
        base: lo,
        end: hi,
        readonly_ranges: vec![armor_core::policy::AddrRange::new(lo, hi)],
        ..armor_runtime::hints::ModuleHints::default()
    });
}

/// Run one guest thread until it exits. Returns the `exit_group` code; a
/// plain `exit` ends only this host thread.
fn run_thread(p: &'static Process, init: CpuState, ctx: ThreadCtx) -> i32 {
    let cache = cache();
    fault::alt_stack();
    let Ok(mut t) = cache.attach() else {
        fault::free_alt_stack();
        flog!("armor-linux: no thread slot");
        return 128 + 6;
    };
    syscall::copy_guest_state(&mut t.state, &init);
    t.state.fuel = u64::MAX;
    // Mode::X86 keeps guest ESP in gpr[X86_ESP]; gpr[4] is the host stack
    // the runtime glue runs on (as in the WoW64 host).
    let host_stack = if p.i386 { alloc_host_stack() } else { 0 };
    if host_stack != 0 {
        t.state.gpr[4] = (host_stack + HOST_STACK_LEN - 64) & !15;
    }
    // The doorbell callback reaches `ctx` through a thread-local pointer,
    // so it lives in a box and is only borrowed between `cache.run` calls.
    let mut ctx = ctx;
    // The thread's slot in the guest-ptrace register page; a traced new
    // image stops here before its first instruction (`PTRACE_EVENT_EXEC`).
    ctx.pt_slot = ptrace::attach(p.i386, &mut *t.state);
    if !p.i386 {
        t.state.glue_trap = syscall_fast::trap_stub_for(ctx.pt_slot);
    }
    if ctx.main {
        ptrace::exec_stop(ctx.pt_slot, &mut t.state, p.i386, ctx.sel);
    }
    let ctx = Box::into_raw(Box::new(ctx));
    let _sig = signals::attach(&mut *t.state, ctx);
    // SAFETY: `ctx` is ours until the end of this function.
    signals::set_host_mask(unsafe { (*ctx).sigmask });
    let code = loop {
        // Every exit folded FPSR into `mxcsr`: clear what host code (this
        // loop, syscalls, signal frames) left there before the guest runs.
        host::clear_fpsr();
        let stop = cache.run(&mut t, &fetch, None);
        // SAFETY: no translated code (and so no doorbell) runs until the
        // next `cache.run`; this is the only live reference.
        let c = unsafe { &mut *ctx };
        let st = &mut *t.state;
        let (next, gate) = match stop {
            Stop::Fault {
                reason: Reason::Syscall,
                rip,
            } if !p.i386 => (rip, x64::Gate::Syscall),
            Stop::Fault {
                reason: Reason::LinuxInt80,
                rip,
            } if p.i386 => (rip, x64::Gate::Int80),
            Stop::Fault {
                reason: Reason::LinuxSysenter,
                rip,
            } if p.i386 => (rip, x64::Gate::Sysenter),
            Stop::Fault {
                reason: r @ (Reason::Syscall | Reason::LinuxInt80 | Reason::LinuxSysenter),
                rip,
            } => {
                flog!("armor-linux: {r:?} before {rip:#x} in the wrong mode");
                signals::die(p, crate::abi::signal::sig::SIGILL);
            }
            Stop::Fault {
                reason: Reason::Timeout,
                ..
            } => continue,
            Stop::Fault {
                reason: Reason::Access,
                ..
            } if st.rt[armor_runtime::rt::W_INEXACT] & fault::SMC_RETRY_BIT != 0 => {
                st.rt[armor_runtime::rt::W_INEXACT] &= !fault::SMC_RETRY_BIT;
                continue;
            }
            Stop::Fault { reason, rip } => {
                let fa = st.rt[armor_runtime::rt::W_FAULT_ADDR];
                let fetch = FETCH_FAULT
                    .with(|f| f.take())
                    .filter(|&(pc, _)| reason == Reason::Access && pc == rip);
                let sig = match fetch {
                    Some((_, nx)) => Some(crate::signal::fetch_fault_signal(rip, nx)),
                    None => crate::signal::fault_signal(reason, rip, fa, st.mxcsr),
                };
                match sig {
                    Some((info, trap)) => {
                        // A tracer sees it first and picks what is delivered.
                        match ptrace::signal_stop(c.pt_slot, st, p.i386, c.sel, &info) {
                            Some(0) => {}
                            Some(s) if s != info.signo() => {
                                let user = crate::signal::SigInfo::new(s, 0);
                                signals::deliver(p, c, st, s, user, Default::default(), false);
                            }
                            _ => {
                                signals::deliver(p, c, st, info.signo(), info, trap, true);
                            }
                        }
                        continue;
                    }
                    None => {
                        flog!("armor-linux: unexpected stop {reason:?} at {rip:#x}");
                        break 128 + 6;
                    }
                }
            }
            // Instruction straddling into a non-executable or unmapped page:
            // deliver an x86 execute #PF (SIGSEGV) at `next_page` while keeping
            // guest RIP at `pc`, matching `armor-arm64ec` so a signal handler
            // (e.g. page-unlocking loaders) can `mprotect` the page and resume.
            Stop::Translate {
                pc,
                error: armor_core::Error::Truncated { pc: at },
            } if at == pc => {
                st.rip = pc;
                st.exit_site = 0;
                let next_page = crate::signal::truncated_fetch_page(pc, p.i386);
                let nx = host::GUEST_MAPS
                    .read()
                    .unwrap_or_else(|e| e.into_inner())
                    .exec_len(next_page, 1)
                    == Some(0);
                let (info, trap) = crate::signal::fetch_fault_signal(next_page, nx);
                match ptrace::signal_stop(c.pt_slot, st, p.i386, c.sel, &info) {
                    Some(0) => {}
                    Some(s) if s != info.signo() => {
                        let user = crate::signal::SigInfo::new(s, 0);
                        signals::deliver(p, c, st, s, user, Default::default(), false);
                    }
                    _ => {
                        signals::deliver(p, c, st, info.signo(), info, trap, true);
                    }
                }
                continue;
            }
            Stop::Translate { pc, error } => {
                // A few rare instructions the translator lacks run on the host.
                let mut b = [0u8; 16];
                let n = mem::read_partial(pc, &mut b);
                st.rip = pc;
                let load = |addr, out: &mut [u8]| mem::read(addr, out).is_ok();
                let store = |addr, v: u16| mem::write(addr, &v.to_le_bytes()).is_ok();
                // x86-64 needs none since armor-core translates Wine's
                // segment moves and iretq (`Options::linux_syscall`).
                let done = p.i386 && {
                    let seg = crate::emulate::Seg32 {
                        sel: &mut c.sel,
                        tls: &c.tls,
                    };
                    crate::emulate::try_emulate32(st, &b[..n], seg, load, store)
                };
                if done {
                    st.exit_site = 0;
                    continue;
                }
                flog!(
                    "armor-linux: can't translate at {pc:#x} (bytes {:02x?}): {error:?}",
                    &b[..n.min(12)]
                );
                signals::die(p, crate::abi::signal::sig::SIGILL);
            }
            Stop::Native { rip } => {
                // SAFETY: `st` is this thread's registered `CpuState`.
                match unsafe { vdso_fast::handle(p, cache, st, rip) } {
                    Some(Ok(())) => continue,
                    Some(Err(fa)) => {
                        if let Some((info, trap)) =
                            crate::signal::fault_signal(Reason::Access, rip, fa, st.mxcsr)
                        {
                            signals::deliver(p, c, st, info.signo(), info, trap, true);
                            continue;
                        }
                        flog!("armor-linux: vDSO stack fault at {rip:#x} (addr {fa:#x})");
                        break 128 + 11;
                    }
                    None => {
                        flog!("armor-linux: unexpected native stop at {rip:#x}");
                        break 128 + 6;
                    }
                }
            }
            Stop::Done => {
                flog!("armor-linux: unexpected stop {stop:?}");
                break 128 + 6;
            }
        };
        // Code a tracer wrote outside our own stops (`process_vm_writev`,
        // a host `SIGSTOP` stop).
        ptrace::take_flush();
        let mut nr = st.gpr[x64::reg::RAX];
        // Syscall User Dispatch: Wine/Proton's Windows code raises SIGSYS
        // here instead of making the call. i386 too (`int 0x80`,
        // `sysenter`): the kernel checks every syscall entry.
        {
            match c.sud.decide(next, |a| {
                let mut b = [0u8; 1];
                mem::read(a, &mut b).ok().map(|_| b[0])
            }) {
                crate::signal::SudAction::Run => {}
                crate::signal::SudAction::Sigsys => {
                    let arch = if p.i386 {
                        crate::signal::AUDIT_ARCH_I386
                    } else {
                        crate::signal::AUDIT_ARCH_X86_64
                    };
                    let info = crate::signal::sud_siginfo(next, nr, arch);
                    if gate == x64::Gate::Sysenter {
                        sysenter_return(st);
                    }
                    signals::deliver(
                        p,
                        c,
                        st,
                        crate::abi::signal::sig::SIGSYS,
                        info,
                        Default::default(),
                        true,
                    );
                    continue;
                }
                crate::signal::SudAction::Die(s) => signals::die(p, s),
            }
        }
        // A guest tracer's syscall-entry stop, then seccomp, after SUD:
        // the order of `syscall_trace_enter`.
        let mut filtered = None;
        match ptrace::syscall_entry(c.pt_slot, st, p.i386, c.sel, nr) {
            ptrace::Entry::Run => nr = st.gpr[x64::reg::RAX],
            ptrace::Entry::Skip(v) => filtered = Some(Out::Ret(v)),
        }
        p.seccomp_adopt(c);
        if filtered.is_none() && c.seccomp_mode != 0 {
            match seccomp_check(p, c, st, gate, nr, next) {
                Filtered::Run => {}
                Filtered::Skip(o) => filtered = Some(o),
                Filtered::Signalled => continue,
            }
        }
        let out = match filtered {
            Some(o) => o,
            None if p.i386 => p.syscall32(c, st, next, gate, child_entry),
            None => p.syscall(c, st, next, child_entry),
        };
        let sigreturn = if p.i386 {
            nr == crate::abi::i386::nr::RT_SIGRETURN || nr == crate::abi::i386::nr::SIGRETURN
        } else {
            nr == x64::nr::RT_SIGRETURN
        };
        match out {
            Out::Ret(r) => {
                let mut r = ptrace::syscall_exit(c.pt_slot, st, p.i386, c.sel, nr, r);
                if p.i386 {
                    r &= 0xffff_ffff;
                }
                st.gpr[x64::reg::RAX] = r;
                // `sysenter` returns through the vDSO's landing pad, never to
                // the instruction after it: `pop ebp; pop edx; pop ecx; ret`
                // (the frame `__kernel_vsyscall` pushed before `sysenter`).
                let sysenter = gate == x64::Gate::Sysenter && !sigreturn;
                if sysenter {
                    sysenter_return(st);
                }
                if sigreturn {
                    signals::deliver_pending(p, c, st);
                } else {
                    let x = if p.i386 {
                        crate::abi::i386::same_as_x64(nr).unwrap_or(x64::nr::READ)
                    } else {
                        nr
                    };
                    // A restart would need the landing pad's `int $0x80`.
                    let restart = !sysenter && crate::signal::restartable(x);
                    signals::after_syscall(p, c, st, nr, r, restart);
                }
            }
            Out::Exit(code) => {
                if c.sud.on {
                    syscall_fast::sud_changed(true, false);
                }
                p.thread_exit(c);
                ptrace::detach(c.pt_slot);
                let main = c.main;
                signals::detach();
                cache.detach(t);
                free_host_stack(host_stack);
                fault::free_alt_stack();
                if main {
                    // The thread group lives on while other threads run.
                    // SAFETY: ends only this host thread.
                    unsafe { libc::syscall(libc::SYS_exit, code) };
                }
                // SAFETY: from `Box::into_raw` above; nothing refers to it now.
                drop(unsafe { Box::from_raw(ctx) });
                return code;
            }
            Out::ExitGroup(code) => {
                p.save_caches();
                break code;
            }
        }
    };
    signals::detach();
    code
}

enum Filtered {
    Run,
    Skip(Out),
    Signalled,
}

/// Run the thread's seccomp mode/filters on the call about to run.
fn seccomp_check(
    p: &Process,
    c: &mut ThreadCtx,
    st: &mut CpuState,
    gate: x64::Gate,
    nr: u64,
    next: u64,
) -> Filtered {
    use crate::abi::signal::sig;
    use crate::seccomp::{self as sc, Action};
    if c.seccomp_mode == sc::MODE_STRICT {
        if sc::strict_allows(p.i386, nr) {
            return Filtered::Run;
        }
        signals::die(p, sig::SIGKILL);
    }
    let mut call = x64::Call::read(
        st,
        if p.i386 {
            x64::Gate::Int80
        } else {
            x64::Gate::Syscall
        },
    );
    if gate == x64::Gate::Sysenter {
        call.args[5] = mem::read_u32(call.args[5]).map_or(0, u64::from);
    }
    let arch = if p.i386 {
        crate::signal::AUDIT_ARCH_I386
    } else {
        crate::signal::AUDIT_ARCH_X86_64
    };
    let d = sc::Data {
        nr: nr as i32,
        arch,
        ip: next,
        args: call.args,
    };
    let r = sc::evaluate(&c.seccomp, &d);
    let a = sc::action(r);
    if p.strace && a != Action::Allow {
        flog!("[seccomp] nr {nr} at {next:#x}: {r:#010x} {a:?}");
    }
    match a {
        Action::Allow => Filtered::Run,
        Action::Errno(e) => Filtered::Skip(Out::Ret(crate::abi::neg(i64::from(e)))),
        Action::Enosys => Filtered::Skip(Out::Ret(crate::abi::neg(crate::abi::errno::ENOSYS))),
        Action::Trap(data) => {
            // rax keeps the number (`syscall_rollback`); the handler's rax
            // becomes the result.
            if gate == x64::Gate::Sysenter {
                sysenter_return(st);
            }
            let info = crate::signal::seccomp_siginfo(next, nr, arch, data);
            signals::deliver(p, c, st, sig::SIGSYS, info, Default::default(), true);
            Filtered::Signalled
        }
        Action::KillThread if host_threads() > 1 => Filtered::Skip(Out::Exit(0)),
        Action::KillThread | Action::KillProcess => signals::die(p, sig::SIGSYS),
    }
}

/// Threads in this process (`/proc/self/stat` field 20).
fn host_threads() -> u64 {
    std::fs::read_to_string("/proc/self/stat")
        .ok()
        .and_then(|s| {
            let rest = s.rsplit_once(") ")?.1.to_string();
            rest.split(' ').nth(17)?.parse().ok()
        })
        .unwrap_or(1)
}

/// The vDSO landing pad after a `sysenter`: restore `ebp`, `edx`, `ecx`
/// and return (Linux `entry_SYSENTER_compat` → `__kernel_vsyscall`).
fn sysenter_return(st: &mut CpuState) {
    let esp = u64::from(st.esp());
    let mut w = [0u32; 4];
    for (i, v) in w.iter_mut().enumerate() {
        match mem::read_u32(esp + 4 * i as u64) {
            Ok(x) => *v = x,
            Err(_) => return,
        }
    }
    let [ebp, edx, ecx, eip] = w;
    st.gpr[x64::reg::RBP] = u64::from(ebp);
    st.gpr[x64::reg::RDX] = u64::from(edx);
    st.gpr[x64::reg::RCX] = u64::from(ecx);
    st.rip = u64::from(eip);
    st.set_esp((esp + 16) as u32);
}

/// Host stack for `Mode::X86` threads (the runtime glue's SP).
const HOST_STACK_LEN: u64 = 256 << 10;

fn alloc_host_stack() -> u64 {
    // SAFETY: fresh anonymous memory in Armor's half (kernel-chosen).
    let p = unsafe {
        libc::mmap(
            core::ptr::null_mut(),
            HOST_STACK_LEN as usize,
            libc::PROT_READ | libc::PROT_WRITE,
            libc::MAP_PRIVATE | libc::MAP_ANONYMOUS,
            -1,
            0,
        )
    };
    if p == libc::MAP_FAILED { 0 } else { p as u64 }
}

fn free_host_stack(p: u64) {
    if p != 0 {
        // SAFETY: our own stack; the thread is leaving translated code for good.
        unsafe { libc::munmap(p as *mut libc::c_void, HOST_STACK_LEN as usize) };
    }
}

fn child_entry(p: &'static Process, st: CpuState, ctx: ThreadCtx) {
    let _ = run_thread(p, st, ctx);
}

/// Translation options: the same switches as the ARM64EC and WoW64 DLLs
/// (`armor_runtime::knobs`: `ARMOR_*`, then FEX-compatible `FEX_*` settings),
/// no fuel polling, Linux syscalls on.
fn core_options(
    features: armor_core::Features,
    host_hw_tso: bool,
    mode: armor_core::Mode,
    wrap_guard: bool,
) -> armor_core::Options {
    let get = |k: &str| std::env::var(k).ok();
    let k = armor_runtime::knobs::Knobs::from_env(&get);
    if k.x87_full {
        flog!(
            "armor-linux: full x87 precision requested (ARMOR_X87=full or FEX_X87REDUCEDPRECISION=0): not implemented, x87 stays f64 with exact fild/fistp m64"
        );
    }
    let mut features = features;
    if k.no_afp {
        features.afp = false;
    }
    armor_core::Options {
        mode,
        policy: k.policy(),
        relax_vector_tso: k.relax_vector_tso,
        relax_memcpy_tso: k.relax_memcpy_tso,
        relax_stack_tso: k.relax_stack_tso,
        features,
        fuel_poll: false,
        in_region_loops: k.in_region_loops,
        indirect_ic: k.indirect_ic,
        inline_l1_indirect: k.inline_l1_indirect,
        inline_ras: k.inline_ras_for(mode),
        inline_ras_push: k.inline_ras_push_for(mode),
        avx: k.avx,
        tso_forward: k.tso_forward,
        hw_tso: !k.strict_tso && k.hw_tso && host_hw_tso,
        wrap_guard: wrap_guard && k.wrap_guard,
        linux_syscall: true,
        cpu_count: syscall::online_cpus().clamp(1, 255) as u8,
        ..armor_core::Options::default()
    }
}

/// Reserve a 64 KiB `PROT_NONE` guard at 4 GiB for `Mode::X86` `Options::wrap_guard`
/// (kept out of `GUEST_MAPS` and `Vma` so it is invisible in `/proc/self/maps`).
fn reserve_wrap_guard() -> bool {
    let at = (1u64 << 32) as *mut libc::c_void;
    let len = armor_core::WRAP_GUARD as usize;
    // SAFETY: fixed NOREPLACE PROT_NONE guard right above the 4 GiB i386 window.
    let p = unsafe {
        libc::mmap(
            at,
            len,
            libc::PROT_NONE,
            libc::MAP_PRIVATE | libc::MAP_ANONYMOUS | libc::MAP_FIXED_NOREPLACE,
            -1,
            0,
        )
    };
    if p == at {
        true
    } else {
        if p != libc::MAP_FAILED {
            // SAFETY: kernel ignored NOREPLACE; undo.
            unsafe { libc::munmap(p, len) };
        }
        false
    }
}

/// `armor-linux` main: load, set up the runtime, run the main thread.
pub fn run(opts: &Options) -> i32 {
    init_log();
    let page = {
        // SAFETY: sysconf reads process state.
        unsafe { libc::sysconf(libc::_SC_PAGESIZE) as u64 }
    };
    if page != crate::layout::PAGE {
        flog!("armor-linux: {page}-byte host pages are not supported (4 KiB only)");
        return 2;
    }
    let va_bits = host::probe_va_bits();
    ptrace::init();
    // pid 0: `/proc/<pid>` matches whatever pid we have now (forks).
    let mut fs = RootFs::new(opts.rootfs.as_ref().map(Into::into), 0);
    // `ARMOR_LINUX_PASSTHROUGH=/a:/b`: more host-live trees (a launcher's
    // config or state directories) next to `rootfs::PASSTHROUGH`.
    if let Some(v) = std::env::var_os("ARMOR_LINUX_PASSTHROUGH") {
        for p in v
            .to_string_lossy()
            .split(':')
            .filter(|p| p.starts_with('/'))
        {
            fs.add_passthrough(p);
        }
    }
    let mut vma = Vma::new();
    let env: Vec<Vec<u8>> = std::env::vars_os()
        .map(|(k, v)| {
            let mut e = k.into_encoded_bytes();
            e.push(b'=');
            e.extend_from_slice(v.as_encoded_bytes());
            e
        })
        .collect();
    let loaded = match loader::load(opts, &fs, &mut vma, va_bits, &env) {
        Ok(l) => l,
        Err(e) => {
            flog!("armor-linux: {e}");
            return 127;
        }
    };
    let i386 = loaded.layout.class == Class::Elf32;
    ptrace::publish_exe(&loaded.exe);
    // Before the cache exists: `LinuxHost::query` reads the guest's `x` here.
    *host::GUEST_MAPS.write().unwrap_or_else(|e| e.into_inner()) = loaded.maps.clone();

    let mut h = LinuxHost::new();
    h.trace = std::env::var_os("ARMOR_TRACE").is_some();
    h.cache_dir = std::env::var_os("ARMOR_LINUX_CACHE")
        .filter(|d| !d.is_empty())
        .map(std::path::PathBuf::from);
    if let Some(d) = &h.cache_dir {
        let _ = std::fs::create_dir_all(d);
    }
    let disk_cache = h.cache_dir.is_some();
    let mode = if i386 {
        armor_core::Mode::X86
    } else {
        armor_core::Mode::X64
    };
    let wrap_guard = i386 && va_bits >= 40 && reserve_wrap_guard();
    let host_features = armor_runtime::Host::features(&h);
    let core_opts = core_options(
        host_features.to_core(),
        host_features.hw_tso,
        mode,
        wrap_guard,
    );
    let knobs = armor_runtime::knobs::Knobs::from_env(&|k| std::env::var(k).ok());
    // The ARM64EC DLL's code cache: Wine/Proton working sets (Unturned's is
    // ~400 MiB of translated code) thrashed 4 × 32 MiB with flushes. Pages
    // are backed on first touch, so the reservation costs address space.
    let cfg = Config {
        arena_size: 512 << 20,
        arenas: 2,
        l2_log2: 15,
        // Guest MXCSR flags stay in hardware FPSR across region exits (no
        // FPSR save/restore per exit); `run_thread` and the doorbell clear
        // FPSR after host code, whose flags must not reach the guest.
        live_fpsr: true,
        opts: core_opts,
        smc: true,
        check_fuel: false,
        disk_cache,
        x87_pin: knobs.x87_pin,
        stats_log: knobs.stats,
        patch_smc: knobs.patch_smc,
        checked_inline: knobs.checked_inline,
        st_tso: knobs.st_tso,
        ..Config::default()
    };
    let host_trace = h.trace;
    let cache = match Cache::new(h, cfg) {
        Ok(c) => Box::leak(Box::new(c)),
        Err(e) => {
            flog!("armor-linux: code cache: {e:?}");
            return 2;
        }
    };
    let _ = CACHE.set(cache);
    fault::install(cache);
    vdso_fast::init(loaded.vdso, i386, opts.strace);
    syscall_fast::init(cache, opts.strace, host_trace);
    for &(lo, hi) in &loaded.readonly {
        register_readonly_range(cache, lo, hi);
    }
    if disk_cache {
        for &(id, off, base, len) in &loaded.exec {
            diskcache::register(cache, id, off, base, len);
        }
    }

    let brk = loaded.brk;
    let init = loaded.initial_state();
    let process: &'static Process = Box::leak(Box::new(Process {
        fs,
        layout: loaded.layout,
        exe_guest: loaded.exe.clone(),
        exe_host: loaded.main.host_path.clone(),
        vma: Mutex::new(vma),
        brk: Mutex::new((brk, brk)),
        sigactions: Mutex::new(signals::inherited_actions()),
        maps: &host::GUEST_MAPS,
        read_implies_exec: loaded.read_implies_exec,
        vdso: loaded.vdso,
        disk_cache,
        strace: opts.strace,
        i386,
        avx: core_opts.avx,
        aes: core_opts.features.aes,
        pmull: core_opts.features.pmull,
        sha: core_opts.features.sha,
        armor_flags: opts.armor_flags(),
        seccomp_sync: Mutex::new((None, 0)),
        seccomp_gen: std::sync::atomic::AtomicU64::new(0),
    }));
    if opts.strace {
        flog!(
            "armor-linux: {} at bias {:#x}, interp {:?}, entry {:#x}, sp {:#x}, va {va_bits} bits",
            loaded.exe,
            loaded.main.bias,
            loaded.interp.as_ref().map(|i| (&i.host_path, i.bias)),
            loaded.entry,
            loaded.sp,
        );
    }
    let _ = PROCESS.set(process);
    if let Some(secs) = std::env::var("ARMOR_SAMPLE")
        .ok()
        .and_then(|s| s.parse::<u64>().ok())
    {
        // Debug: every SECS, every guest thread logs its RIP (doorbell)
        // and every host thread its host PC/LR (SIGPROF), for threads stuck
        // in translated code or in Armor itself.
        signals::install_host_sampler();
        std::thread::spawn(move || {
            loop {
                std::thread::sleep(std::time::Duration::from_secs(secs));
                signals::SAMPLE.store(true, std::sync::atomic::Ordering::Relaxed);
                self::cache().signal_all(armor_runtime::rt::DOORBELL);
                signals::sample_host_threads();
            }
        });
    }
    let ctx = ThreadCtx {
        main: true,
        // execve keeps the blocked mask (Linux `man 2 execve`).
        sigmask: signals::inherited_mask(),
        altstack: crate::abi::signal::StackT {
            ss_flags: crate::signal::SS_DISABLE,
            ..Default::default()
        },
        ..ThreadCtx::default()
    };
    let mut ctx = ctx;
    if let Some(fd) = opts.seccomp_fd {
        // Filters from the guest that exec'd us (`Process::execve`).
        // SAFETY: the fd our parent Armor passed; read once, then closed.
        let mut f = unsafe { <std::fs::File as std::os::fd::FromRawFd>::from_raw_fd(fd) };
        let mut b = Vec::new();
        let chain = std::io::Read::read_to_end(&mut f, &mut b)
            .ok()
            .and_then(|_| crate::seccomp::deserialize(&b).ok());
        match chain {
            Some(c) => {
                ctx.seccomp = c;
                ctx.seccomp_mode = crate::seccomp::MODE_FILTER;
                ctx.seccomp_view();
                syscall_fast::disable_for_seccomp();
            }
            None => {
                // Never run the guest unfiltered.
                flog!("armor-linux: unreadable seccomp filters from execve");
                return 128 + crate::abi::signal::sig::SIGSYS as i32;
            }
        }
    }
    run_thread(process, init, ctx)
}
