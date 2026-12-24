//! Guest `ptrace` on the host's (`crate::ptrace` has the model): the
//! tracee's register page and self-raised stops, the tracer's request
//! emulation and the wait filter that hides Armor's own stops.

use super::host::sys;
use super::mem;
use crate::abi::errno::*;
use crate::abi::neg;
use crate::abi::signal::sig;
use crate::abi::x86_64::reg;
use crate::ptrace::{self as pt, ctl, marker, r, req};
use armor_core::state::CpuState;
use std::collections::BTreeMap;
use std::sync::Mutex;
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};

/// The register page (0 = none: not a 48-bit host).
static PAGE: AtomicU64 = AtomicU64::new(0);
/// Set by a tracer Armor in a freshly exec'd tracee (before it runs): the
/// new image raises the exec stop before its first guest instruction.
pub static ARMOR_PTRACE_EXEC_STOP: AtomicU32 = AtomicU32::new(0);

/// Map the register page.
pub fn init() {
    // SAFETY: a fixed, NOREPLACE anonymous mapping in Armor's half.
    let p = unsafe {
        libc::mmap(
            pt::PAGE_ADDR as *mut libc::c_void,
            pt::PAGE_LEN,
            libc::PROT_READ | libc::PROT_WRITE,
            libc::MAP_PRIVATE | libc::MAP_ANONYMOUS | libc::MAP_FIXED_NOREPLACE,
            -1,
            0,
        )
    };
    if p as u64 == pt::PAGE_ADDR {
        // SAFETY: our fresh page.
        unsafe { (p as *mut u64).write_volatile(pt::MAGIC) };
        PAGE.store(pt::PAGE_ADDR, Ordering::Release);
    } else if p != libc::MAP_FAILED {
        // SAFETY: the kernel ignored the hint (old kernel): undo.
        unsafe { libc::munmap(p, pt::PAGE_LEN) };
    }
}

fn slot_base(i: u16) -> Option<u64> {
    let p = PAGE.load(Ordering::Acquire);
    (p != 0 && usize::from(i) < pt::SLOTS)
        .then(|| p + (pt::SLOT0 + usize::from(i) * pt::SLOT_SIZE) as u64)
}

fn field(i: u16, off: usize) -> Option<&'static AtomicU32> {
    // SAFETY: an aligned u32 inside the page, which lives forever.
    slot_base(i).map(|b| unsafe { &*((b + off as u64) as *const AtomicU32) })
}

fn tid() -> u32 {
    // SAFETY: no arguments.
    unsafe { libc::gettid() as u32 }
}

/// A slot for the calling thread, whose `CpuState` is at `state`.
pub fn attach(i386: bool, state: *mut CpuState) -> Option<u16> {
    let me = tid();
    for i in 0..pt::SLOTS as u16 {
        let t = field(i, pt::slot::TID)?;
        if t.compare_exchange(0, me, Ordering::AcqRel, Ordering::Relaxed)
            .is_ok()
        {
            field(i, pt::slot::FLAGS)?.store(u32::from(i386) * pt::flags::I386, Ordering::Release);
            field(i, pt::slot::CTL)?.store(0, Ordering::Release);
            field(i, pt::slot::MARKER)?.store(0, Ordering::Release);
            let b = slot_base(i)?;
            // SAFETY: aligned words inside our slot.
            unsafe {
                ((b + pt::slot::STATE as u64) as *mut u64).write_volatile(state as u64);
                ((b + pt::slot::STATE_SIZE as u64) as *mut u32)
                    .write_volatile(core::mem::size_of::<CpuState>() as u32);
            }
            return Some(i);
        }
    }
    None
}

pub fn detach(i: Option<u16>) {
    if let Some(t) = i.and_then(|i| field(i, pt::slot::TID)) {
        t.store(0, Ordering::Release);
    }
}

/// A forked child keeps its parent's slot under its own tid.
pub fn retid(i: Option<u16>) {
    if let Some(t) = i.and_then(|i| field(i, pt::slot::TID)) {
        t.store(tid(), Ordering::Release);
    }
}

/// The thread's x86 registers as `user_regs_struct`.
pub fn image(st: &CpuState, i386: bool, sel: [u16; 2], orig: u64, rax: u64) -> pt::Regs64 {
    let g = |x: usize| st.gpr[x];
    let mut v = [0u64; pt::NREGS64];
    v[r::RAX] = rax;
    v[r::RBX] = g(reg::RBX);
    v[r::RCX] = g(reg::RCX);
    v[r::RDX] = g(reg::RDX);
    v[r::RSI] = g(reg::RSI);
    v[r::RDI] = g(reg::RDI);
    v[r::RBP] = g(reg::RBP);
    v[r::ORIG_RAX] = orig;
    v[r::RIP] = st.rip;
    v[r::EFLAGS] = crate::abi::x86_64::rflags_image(st);
    v[r::FS_BASE] = st.seg_base[0];
    v[r::GS_BASE] = st.seg_base[1];
    if i386 {
        for x in [r::RAX, r::RBX, r::RCX, r::RDX, r::RSI, r::RDI, r::RBP] {
            v[x] &= 0xffff_ffff;
        }
        v[r::RSP] = u64::from(st.esp());
        v[r::CS] = 0x23;
        v[r::SS] = 0x2b;
        v[r::DS] = 0x2b;
        v[r::ES] = 0x2b;
        v[r::FS] = u64::from(sel[0]);
        v[r::GS] = u64::from(sel[1]);
    } else {
        v[r::RSP] = g(reg::RSP);
        v[r::R8] = g(reg::R8);
        v[r::R9] = g(reg::R9);
        v[r::R10] = g(reg::R10);
        v[r::R11] = g(reg::R11);
        v[r::R12] = g(12);
        v[r::R13] = g(13);
        v[r::R14] = g(14);
        v[r::R15] = g(15);
        v[r::CS] = 0x33;
        v[r::SS] = 0x2b;
    }
    v
}

/// Load registers a tracer wrote (the user-writable RFLAGS bits).
pub fn apply(st: &mut CpuState, i386: bool, v: &pt::Regs64) {
    let m = if i386 { 0xffff_ffff } else { u64::MAX };
    st.gpr[reg::RAX] = v[r::RAX] & m;
    st.gpr[reg::RBX] = v[r::RBX] & m;
    st.gpr[reg::RCX] = v[r::RCX] & m;
    st.gpr[reg::RDX] = v[r::RDX] & m;
    st.gpr[reg::RSI] = v[r::RSI] & m;
    st.gpr[reg::RDI] = v[r::RDI] & m;
    st.gpr[reg::RBP] = v[r::RBP] & m;
    st.rip = v[r::RIP] & m;
    crate::abi::x86_64::set_rflags(st, v[r::EFLAGS], (1 << 8) | (1 << 18));
    if i386 {
        st.set_esp(v[r::RSP] as u32);
    } else {
        st.gpr[reg::RSP] = v[r::RSP];
        st.gpr[reg::R8] = v[r::R8];
        st.gpr[reg::R9] = v[r::R9];
        st.gpr[reg::R10] = v[r::R10];
        st.gpr[reg::R11] = v[r::R11];
        st.gpr[12] = v[r::R12];
        st.gpr[13] = v[r::R13];
        st.gpr[14] = v[r::R14];
        st.gpr[15] = v[r::R15];
        if v[r::FS_BASE] < 1 << 47 {
            st.seg_base[0] = v[r::FS_BASE];
        }
        if v[r::GS_BASE] < 1 << 47 {
            st.seg_base[1] = v[r::GS_BASE];
        }
    }
}

fn publish(i: u16, v: &pt::Regs64, m: u32) {
    let Some(b) = slot_base(i) else { return };
    let bytes = pt::regs64_bytes(v);
    // SAFETY: the slot's register area, inside our page.
    unsafe {
        core::ptr::copy_nonoverlapping(
            bytes.as_ptr(),
            (b + pt::slot::REGS as u64) as *mut u8,
            bytes.len(),
        );
    }
    if let Some(f) = field(i, pt::slot::MARKER) {
        f.store(m, Ordering::Release);
    }
}

fn take_dirty(i: u16) -> Option<pt::Regs64> {
    let c = field(i, pt::slot::CTL)?;
    if c.load(Ordering::Acquire) & ctl::DIRTY == 0 {
        return None;
    }
    c.fetch_and(!ctl::DIRTY, Ordering::AcqRel);
    let b = slot_base(i)?;
    // SAFETY: the slot's register area (the tracer wrote it while we were
    // stopped).
    let s = unsafe {
        core::slice::from_raw_parts((b + pt::slot::REGS as u64) as *const u8, pt::NREGS64 * 8)
    };
    Some(pt::regs64_from(s))
}

fn head(off: usize) -> Option<u64> {
    let p = PAGE.load(Ordering::Acquire);
    (p != 0).then_some(p + off as u64)
}

/// Name the guest exe in the page header: another process's
/// `readlink("/proc/<pid>/exe")` shows it (`remote_exe`).
pub fn publish_exe(path: &str) {
    let (Some(len), Some(at)) = (head(pt::head::EXE_LEN), head(pt::head::EXE)) else {
        return;
    };
    let b = path.as_bytes();
    if b.len() > pt::head::EXE_MAX {
        return;
    }
    // SAFETY: inside our page; nobody reads it before we run guest code.
    unsafe {
        core::ptr::copy_nonoverlapping(b.as_ptr(), at as *mut u8, b.len());
        (len as *mut u32).write_volatile(b.len() as u32);
    }
}

/// The flush generation this process has handled.
static FLUSH_SEEN: AtomicU32 = AtomicU32::new(0);

/// Address of the mapped ptrace register page (`pt::PAGE_ADDR` or 0 on 39-bit hosts).
pub(super) fn page_addr() -> u64 {
    PAGE.load(Ordering::Acquire)
}

/// Pointer to `FLUSH_SEEN` for lock-free checking in `syscall_fast`.
pub(super) fn flush_seen_ptr() -> *const AtomicU32 {
    &FLUSH_SEEN
}

/// Drop the translations of guest code a tracer wrote (`POKETEXT`,
/// `process_vm_writev`): the kernel wrote it without a fault Armor saw.
pub fn take_flush() {
    let Some(g) = head(pt::head::FLUSH_GEN) else {
        return;
    };
    // SAFETY: an aligned u32 inside our page.
    let gen_now = unsafe { &*(g as *const AtomicU32) }.load(Ordering::Acquire);
    let seen = FLUSH_SEEN.load(Ordering::Acquire);
    if gen_now == seen
        || FLUSH_SEEN
            .compare_exchange(seen, gen_now, Ordering::AcqRel, Ordering::Acquire)
            .is_err()
    {
        return;
    }
    let (Some(lo), Some(hi)) = (head(pt::head::FLUSH_LO), head(pt::head::FLUSH_HI)) else {
        return;
    };
    // SAFETY: aligned words inside our page; the tracer writes them only
    // while a thread of ours is stopped.
    let (l, h) = unsafe {
        let r = (
            (lo as *const u64).read_volatile(),
            (hi as *const u64).read_volatile(),
        );
        (lo as *mut u64).write_volatile(0);
        (hi as *mut u64).write_volatile(0);
        r
    };
    if l < h {
        super::cache().flush_icache_range(l, h);
    }
}

/// A guest signal from a guest instruction (`int3`, `ud2`, a fault) on an
/// attached thread: its signal-delivery stop. Returns the signal the
/// tracer resumed with (0: none), or `None` when nobody traces us.
pub fn signal_stop(
    i: Option<u16>,
    st: &mut CpuState,
    i386: bool,
    sel: [u16; 2],
    info: &crate::signal::SigInfo,
) -> Option<u32> {
    let i = i?;
    let attached = field(i, pt::slot::CTL)?.load(Ordering::Acquire) & ctl::ATTACHED != 0;
    if !attached || !traced() {
        return None;
    }
    let b = slot_base(i)?;
    let si = &info.0;
    let signo = u32::from_le_bytes([si[0], si[1], si[2], si[3]]);
    // SAFETY: aligned fields inside our slot.
    unsafe {
        ((b + pt::slot::SIGNO as u64) as *mut u32).write_volatile(signo);
        ((b + pt::slot::SICODE as u64) as *mut [u8; 4])
            .write_volatile([si[8], si[9], si[10], si[11]]);
        ((b + pt::slot::SIADDR as u64) as *mut [u8; 8])
            .write_volatile(si[16..24].try_into().unwrap_or([0; 8]));
    }
    field(i, pt::slot::RESUME)?.store(0, Ordering::Release);
    // Linux shows orig_rax -1 outside a syscall.
    let v = image(st, i386, sel, u64::MAX, st.gpr[reg::RAX]);
    stop(i, &v, marker::SIGNAL);
    if let Some(n) = take_dirty(i) {
        apply(st, i386, &n);
    }
    Some(field(i, pt::slot::RESUME)?.load(Ordering::Acquire))
}

/// Stop for the tracer: it sees `SIGTRAP` (`SI_TKILL` from us) and reads
/// the marker.
fn stop(i: u16, v: &pt::Regs64, m: u32) {
    publish(i, v, m);
    // SAFETY: a signal to this thread.
    unsafe {
        libc::syscall(
            libc::SYS_tgkill,
            libc::getpid(),
            libc::gettid(),
            sig::SIGTRAP as i32,
        );
    }
    if let Some(f) = field(i, pt::slot::MARKER) {
        f.store(marker::NONE, Ordering::Release);
    }
    take_flush();
}

fn wants_syscall_stop(i: u16) -> bool {
    field(i, pt::slot::CTL)
        .is_some_and(|c| c.fetch_and(!ctl::SYSCALL, Ordering::AcqRel) & ctl::SYSCALL != 0)
}

thread_local! {
    /// This syscall had an entry stop: only then may its exit stop (a
    /// `PTRACE_SYSCALL` given at a signal stop inside the call waits for
    /// the next entry, as on Linux).
    static ENTRY_STOPPED: core::cell::Cell<bool> = const { core::cell::Cell::new(false) };
}

#[derive(Debug)]
pub enum Entry {
    Run,
    /// The tracer set `orig_rax` to -1: skip the call, return this.
    Skip(u64),
}

/// Guest syscall entry: publish the registers (Linux shows `rax` =
/// `-ENOSYS`, `orig_rax` = the number) and stop if the tracer asked
/// (`PTRACE_SYSCALL`); a tracer may change the call or skip it.
///
/// Fast path: when neither `ATTACHED` nor `SYSCALL` is set in `slot::CTL`,
/// no tracer is observing stops on this thread — skip the 216-byte register
/// copy and atomic RMW completely (`read_slot` falls back to `CpuState` if a
/// tracer attaches asynchronously via `PTRACE_ATTACH`).
pub fn syscall_entry(
    i: Option<u16>,
    st: &mut CpuState,
    i386: bool,
    sel: [u16; 2],
    nr: u64,
) -> Entry {
    let Some(i) = i else { return Entry::Run };
    let Some(ctl_field) = field(i, pt::slot::CTL) else {
        return Entry::Run;
    };
    let c = ctl_field.load(Ordering::Acquire);
    if c & (ctl::SYSCALL | ctl::ATTACHED) == 0 {
        return Entry::Run;
    }
    let v = image(st, i386, sel, nr, neg(ENOSYS));
    if c & ctl::SYSCALL == 0 || !wants_syscall_stop(i) {
        publish(i, &v, marker::NONE);
        return Entry::Run;
    }
    ENTRY_STOPPED.with(|e| e.set(true));
    stop(i, &v, marker::SYSCALL_ENTRY);
    if let Some(n) = take_dirty(i) {
        apply(st, i386, &n);
        let orig = if i386 {
            n[r::ORIG_RAX] as u32 as i32 as i64 as u64
        } else {
            n[r::ORIG_RAX]
        };
        if orig == u64::MAX {
            return Entry::Skip(n[r::RAX]);
        }
        st.gpr[reg::RAX] = orig;
    }
    Entry::Run
}

/// Guest syscall exit with result `ret`: stop if asked; returns the result
/// the guest sees (a tracer may have changed it).
pub fn syscall_exit(
    i: Option<u16>,
    st: &mut CpuState,
    i386: bool,
    sel: [u16; 2],
    nr: u64,
    ret: u64,
) -> u64 {
    let Some(i) = i else { return ret };
    let Some(ctl_field) = field(i, pt::slot::CTL) else {
        return ret;
    };
    let entered = ENTRY_STOPPED.with(|e| e.replace(false));
    let c = ctl_field.load(Ordering::Acquire);
    if !entered && c & ctl::DIRTY == 0 {
        return ret;
    }
    if entered && c & ctl::SYSCALL != 0 && wants_syscall_stop(i) {
        let v = image(st, i386, sel, nr, ret);
        stop(i, &v, marker::SYSCALL_EXIT);
        if let Some(n) = take_dirty(i) {
            apply(st, i386, &n);
            return n[r::RAX];
        }
        return ret;
    }
    // Registers set at a signal stop inside the call (the guest's own
    // `raise(SIGSTOP)`): the published image still has `-ENOSYS` in rax,
    // which then means "keep the result".
    if let Some(n) = take_dirty(i) {
        apply(st, i386, &n);
        if n[r::RAX] != neg(ENOSYS) {
            return n[r::RAX];
        }
    }
    ret
}

/// Before a traced new image's first guest instruction: the exec stop
/// with what Linux shows there (entry, stack, `orig_rax` = `execve`).
pub fn exec_stop(i: Option<u16>, st: &mut CpuState, i386: bool, sel: [u16; 2]) {
    if ARMOR_PTRACE_EXEC_STOP.swap(0, Ordering::AcqRel) == 0 {
        return;
    }
    let Some(i) = i else { return };
    let nr = if i386 { 11 } else { 59 };
    stop(i, &image(st, i386, sel, nr, 0), marker::EXEC);
    if let Some(n) = take_dirty(i) {
        apply(st, i386, &n);
    }
    // Resumed with PTRACE_SYSCALL: execve's syscall-exit stop comes next.
    if wants_syscall_stop(i) {
        stop(i, &image(st, i386, sel, nr, 0), marker::SYSCALL_EXIT);
        if let Some(n) = take_dirty(i) {
            apply(st, i386, &n);
        }
    }
}

// ---- Dumpable -----------------------------------------------------------

/// The guest's `PR_SET_DUMPABLE` value when it differs from the host's
/// (-1: the host's is the guest's). Inherited by `fork`; an `execve` starts
/// a new image at -1, as Linux resets the flag there.
static GUEST_DUMPABLE: core::sync::atomic::AtomicI32 = core::sync::atomic::AtomicI32::new(-1);

fn host_get_dumpable() -> bool {
    // SAFETY: PR_GET_DUMPABLE takes no pointers.
    unsafe { libc::prctl(libc::PR_GET_DUMPABLE) == 1 }
}

fn host_set_dumpable(on: bool) {
    // SAFETY: PR_SET_DUMPABLE takes no pointers.
    unsafe { libc::prctl(libc::PR_SET_DUMPABLE, libc::c_ulong::from(on)) };
}

fn traced() -> bool {
    std::fs::read_to_string("/proc/self/status").is_ok_and(|s| pt::tracer_pid(&s) != 0)
}

/// Guest `prctl(PR_SET_DUMPABLE, arg)`.
pub fn set_dumpable(arg: u64) -> Result<u64, i64> {
    let guest = pt::dumpable_arg(arg)?;
    GUEST_DUMPABLE.store(i32::from(guest), Ordering::Release);
    host_set_dumpable(pt::host_dumpable(guest, traced()));
    Ok(0)
}

/// Guest `prctl(PR_GET_DUMPABLE)`.
pub fn get_dumpable() -> u64 {
    match GUEST_DUMPABLE.load(Ordering::Acquire) {
        -1 => u64::from(host_get_dumpable()),
        v => v as u64,
    }
}

/// After a successful `PTRACE_TRACEME`: a non-dumpable child (EAC's
/// launcher forks one) stays so until it execs; its tracer must
/// still reach the register page.
fn traceme_keeps_dumpable() {
    if !host_get_dumpable() {
        let _ = GUEST_DUMPABLE.compare_exchange(-1, 0, Ordering::AcqRel, Ordering::Acquire);
        host_set_dumpable(true);
    }
}

// ---- Tracer side -------------------------------------------------------

#[derive(Clone, Copy, Debug, Default)]
struct Tracee {
    options: u64,
    /// The stop being reported was one the tracee raised (its `SIGTRAP`
    /// must not be delivered).
    marker: u32,
    /// `GETEVENTMSG` of the exec stop (the former thread id), kept from the
    /// host's own exec stop that Armor held back.
    exec_msg: u64,
    /// Address of the tracee thread's slot, last seen.
    slot: u64,
}

static TRACEES: Mutex<BTreeMap<i32, Tracee>> = Mutex::new(BTreeMap::new());

fn tracee(pid: i32) -> Tracee {
    TRACEES
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .get(&pid)
        .copied()
        .unwrap_or_default()
}

fn update(pid: i32, f: impl FnOnce(&mut Tracee)) {
    f(TRACEES
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .entry(pid)
        .or_default());
}

fn host_ptrace(rq: u64, pid: i32, addr: u64, data: u64) -> Result<u64, i64> {
    // SAFETY: the host's ptrace with host pointers we own or the guest's.
    let v = unsafe { sys(libc::SYS_ptrace, [rq, pid as u64, addr, data, 0, 0]) };
    if crate::abi::is_err(v) {
        Err(-(v as i64))
    } else {
        Ok(v)
    }
}

fn remote(pid: i32, addr: u64, buf: &mut [u8], write: bool) -> bool {
    let local = libc::iovec {
        iov_base: buf.as_mut_ptr().cast(),
        iov_len: buf.len(),
    };
    let rem = libc::iovec {
        iov_base: addr as *mut libc::c_void,
        iov_len: buf.len(),
    };
    // SAFETY: one local buffer we own; the kernel checks the remote side.
    let n = unsafe {
        if write {
            libc::process_vm_writev(pid, &local, 1, &rem, 1, 0)
        } else {
            libc::process_vm_readv(pid, &local, 1, &rem, 1, 0)
        }
    };
    n == buf.len() as isize
}

fn is_armor(pid: i32) -> bool {
    let mut b = [0u8; 8];
    remote(pid, pt::PAGE_ADDR, &mut b, false) && u64::from_le_bytes(b) == pt::MAGIC
}

/// A tracee thread's slot as the tracer read it.
struct Slot {
    addr: u64,
    flags: u32,
    marker: u32,
    regs: pt::Regs64,
    /// [`marker::SIGNAL`]: the signal, `si_code` and `si_addr`.
    sig: (u32, i32, u64),
}

fn read_slot(pid: i32, addr: u64) -> Option<Slot> {
    let mut s = [0u8; pt::slot::USED];
    if !remote(pid, addr, &mut s, false) {
        return None;
    }
    let u = |o: usize| u32::from_le_bytes([s[o], s[o + 1], s[o + 2], s[o + 3]]);
    if u(pt::slot::TID) != pid as u32 {
        return None;
    }
    let flags = u(pt::slot::FLAGS);
    let marker = u(pt::slot::MARKER);
    let slot_ctl = u(pt::slot::CTL);
    let regs = if marker == marker::NONE
        && slot_ctl & (ctl::ATTACHED | ctl::DIRTY) == 0
        && let Ok((_, st)) = read_state(pid, addr)
    {
        // Untraced tracee stopped asynchronously (e.g. initial PTRACE_ATTACH):
        // synthesize regs directly from its live CpuState.
        let i386 = flags & pt::flags::I386 != 0;
        image(&st, i386, [0, 0], st.gpr[reg::RAX], st.gpr[reg::RAX])
    } else {
        pt::regs64_from(&s[pt::slot::REGS..])
    };
    Some(Slot {
        addr,
        flags,
        marker,
        regs,
        sig: (
            u(pt::slot::SIGNO),
            u(pt::slot::SICODE) as i32,
            u64::from_le_bytes(
                s[pt::slot::SIADDR..pt::slot::SIADDR + 8]
                    .try_into()
                    .unwrap_or([0; 8]),
            ),
        ),
    })
}

/// The tracee thread's slot: the one it had last time, else the slot whose
/// tid matches (one `process_vm_readv` of every slot's tid word).
fn find_slot_full(pid: i32) -> Option<Slot> {
    let last = tracee(pid).slot;
    if last != 0
        && let Some(s) = read_slot(pid, last)
    {
        return Some(s);
    }
    let mut tids = [0u32; pt::SLOTS];
    let local = libc::iovec {
        iov_base: tids.as_mut_ptr().cast(),
        iov_len: core::mem::size_of_val(&tids),
    };
    let rem: Vec<libc::iovec> = (0..pt::SLOTS)
        .map(|i| libc::iovec {
            iov_base: (pt::PAGE_ADDR + (pt::SLOT0 + i * pt::SLOT_SIZE) as u64) as *mut libc::c_void,
            iov_len: 4,
        })
        .collect();
    // SAFETY: our buffer; the kernel checks the remote side.
    let n = unsafe { libc::process_vm_readv(pid, &local, 1, rem.as_ptr(), rem.len() as u64, 0) };
    if n != local.iov_len as isize {
        return None;
    }
    let i = tids.iter().position(|&t| t == pid as u32)?;
    let addr = pt::PAGE_ADDR + (pt::SLOT0 + i * pt::SLOT_SIZE) as u64;
    update(pid, |t| t.slot = addr);
    read_slot(pid, addr)
}

/// The tracee thread's slot: (address, flags, marker, registers).
fn find_slot(pid: i32) -> Option<(u64, u32, u32, pt::Regs64)> {
    find_slot_full(pid).map(|s| (s.addr, s.flags, s.marker, s.regs))
}

/// `readlink("/proc/<pid>/exe")` of another Armor process: its guest exe.
pub fn remote_exe(pid: i32) -> Option<String> {
    let mut h = [0u8; 16];
    if !remote(pid, pt::PAGE_ADDR, &mut h, false)
        || u64::from_le_bytes(h[..8].try_into().ok()?) != pt::MAGIC
    {
        return None;
    }
    let len = u32::from_le_bytes(
        h[pt::head::EXE_LEN..pt::head::EXE_LEN + 4]
            .try_into()
            .ok()?,
    ) as usize;
    if len == 0 || len > pt::head::EXE_MAX {
        return None;
    }
    let mut b = vec![0u8; len];
    remote(pid, pt::PAGE_ADDR + pt::head::EXE as u64, &mut b, false).then_some(())?;
    String::from_utf8(b).ok()
}

/// A tracer wrote `[lo, hi)` of an Armor process's memory: widen its flush
/// range and bump the generation, so it drops translations of that code
/// before it runs on (`take_flush`).
pub fn note_write(pid: i32, lo: u64, hi: u64) {
    if lo >= hi || !is_armor(pid) {
        return;
    }
    let at = pt::PAGE_ADDR + pt::head::FLUSH_LO as u64;
    let mut r = [0u8; 16];
    if !remote(pid, at, &mut r, false) {
        return;
    }
    let cur = (
        u64::from_le_bytes(r[..8].try_into().unwrap_or([0; 8])),
        u64::from_le_bytes(r[8..].try_into().unwrap_or([0; 8])),
    );
    let (l, h) = pt::widen(cur, lo, hi);
    r[..8].copy_from_slice(&l.to_le_bytes());
    r[8..].copy_from_slice(&h.to_le_bytes());
    let g = pt::PAGE_ADDR + pt::head::FLUSH_GEN as u64;
    let mut gen_now = [0u8; 4];
    if remote(pid, at, &mut r, true) && remote(pid, g, &mut gen_now, false) {
        let next = u32::from_le_bytes(gen_now).wrapping_add(1);
        remote(pid, g, &mut next.to_le_bytes(), true);
    }
}

/// After the guest's `process_vm_writev(pid, …, riov, n)`: the remote
/// ranges it wrote (x86-64 iovecs).
pub fn note_remote_writes(pid: i32, riov: u64, n: u64) {
    for k in 0..n.min(1024) {
        let mut v = [0u8; 16];
        if mem::read(riov + 16 * k, &mut v).is_err() {
            return;
        }
        let base = u64::from_le_bytes(v[..8].try_into().unwrap_or([0; 8]));
        let len = u64::from_le_bytes(v[8..].try_into().unwrap_or([0; 8]));
        note_write(pid, base, base.saturating_add(len));
    }
}

fn set_ctl(pid: i32, slot: u64, set: u32, clear: u32) -> bool {
    let mut c = [0u8; 4];
    if !remote(pid, slot + pt::slot::CTL as u64, &mut c, false) {
        return false;
    }
    let v = (u32::from_le_bytes(c) & !clear) | set;
    remote(pid, slot + pt::slot::CTL as u64, &mut v.to_le_bytes(), true)
}

fn write_regs(pid: i32, slot: u64, v: &pt::Regs64) -> Result<(), i64> {
    let mut b = pt::regs64_bytes(v);
    if remote(pid, slot + pt::slot::REGS as u64, &mut b, true) && set_ctl(pid, slot, ctl::DIRTY, 0)
    {
        Ok(())
    } else {
        Err(ESRCH)
    }
}

/// The tracee thread's `CpuState` (it is stopped, so the copy in memory is
/// the state): only from an Armor with the same layout.
fn read_state(pid: i32, slot: u64) -> Result<(u64, CpuState), i64> {
    let mut w = [0u8; 12];
    if !remote(pid, slot + pt::slot::STATE as u64, &mut w, false) {
        return Err(EIO);
    }
    let addr = u64::from_le_bytes(w[..8].try_into().unwrap_or([0; 8]));
    let size = u32::from_le_bytes(w[8..].try_into().unwrap_or([0; 4])) as usize;
    if addr == 0 || size != core::mem::size_of::<CpuState>() {
        return Err(EIO);
    }
    let mut st = CpuState::default();
    // SAFETY: `CpuState` is `repr(C)` plain integers; we fill all of it.
    let bytes =
        unsafe { core::slice::from_raw_parts_mut((&mut st as *mut CpuState).cast::<u8>(), size) };
    if !remote(pid, addr, bytes, false) {
        return Err(EIO);
    }
    Ok((addr, st))
}

fn write_state(pid: i32, addr: u64, st: &CpuState) -> Result<(), i64> {
    let mut copy = *st;
    // SAFETY: as in `read_state`.
    let bytes = unsafe {
        core::slice::from_raw_parts_mut(
            (&mut copy as *mut CpuState).cast::<u8>(),
            core::mem::size_of::<CpuState>(),
        )
    };
    if remote(pid, addr, bytes, true) {
        Ok(())
    } else {
        Err(EIO)
    }
}

fn fp_read(pid: i32, v: pt::FpView) -> Result<Vec<u8>, i64> {
    let (slot, ..) = find_slot(pid).ok_or(EIO)?;
    let (_, st) = read_state(pid, slot)?;
    Ok(pt::fp_get(&st, v))
}

fn fp_write(pid: i32, v: pt::FpView, b: &[u8]) -> Result<(), i64> {
    let (slot, ..) = find_slot(pid).ok_or(EIO)?;
    let (addr, mut st) = read_state(pid, slot)?;
    pt::fp_set(&mut st, v, b);
    write_state(pid, addr, &st)
}

fn host_siginfo(pid: i32) -> Option<[u8; 128]> {
    let mut si = [0u8; 128];
    host_ptrace(req::GETSIGINFO, pid, 0, si.as_mut_ptr() as u64).ok()?;
    Some(si)
}

/// Is `pid` running the same Armor binary as us (an exec'd tracee that
/// hasn't started yet)? Then poke its exec-stop flag.
fn arm_exec_stop(pid: i32) -> bool {
    use std::os::unix::fs::MetadataExt;
    let same = match (
        std::fs::metadata(format!("/proc/{pid}/exe")),
        std::fs::metadata("/proc/self/exe"),
    ) {
        (Ok(a), Ok(b)) => a.dev() == b.dev() && a.ino() == b.ino(),
        _ => false,
    };
    if !same {
        return false;
    }
    // Same binary: the flag sits at the same offset from AT_ENTRY.
    let Ok(auxv) = std::fs::read(format!("/proc/{pid}/auxv")) else {
        return false;
    };
    let entry = auxv.as_chunks::<16>().0.iter().find_map(|p| {
        let k = u64::from_le_bytes(p[..8].try_into().ok()?);
        if k == libc::AT_ENTRY {
            Some(u64::from_le_bytes(p[8..].try_into().ok()?))
        } else {
            None
        }
    });
    let Some(entry) = entry else { return false };
    // SAFETY: reading our own auxv.
    let ours = unsafe { libc::getauxval(libc::AT_ENTRY) };
    let flag = (&ARMOR_PTRACE_EXEC_STOP as *const AtomicU32 as u64)
        .wrapping_sub(ours)
        .wrapping_add(entry);
    remote(pid, flag, &mut 1u32.to_le_bytes(), true)
}

/// A wait status for a traced child, seen by the guest tracer: `None` when
/// the stop was Armor's own (resumed here; wait again).
fn filter_stop(pid: i32, status: i32) -> Option<i32> {
    let stopped = status & 0xff == 0x7f;
    if !stopped {
        if status & 0x7f != 0x7f && pid > 0 {
            trace_stats::ended(pid, status);
            // Exited or killed.
            TRACEES
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .remove(&pid);
        }
        return Some(status);
    }
    let signo = ((status >> 8) & 0xff) as u32;
    let event = (status >> 16) & 0xff;
    let Some(si) = host_siginfo(pid) else {
        // Not our tracee (a job-control stop): as is.
        return Some(status);
    };
    let code = i32::from_le_bytes([si[8], si[9], si[10], si[11]]);
    let armor = is_armor(pid);
    if !armor {
        // An Armor that has just exec'd: its page isn't there yet. Hold
        // Linux's exec stop until the new image raises its own.
        let exec = event == pt::EVENT_EXEC as i32
            || (signo == sig::SIGTRAP
                && (code == 0 || code == (sig::SIGTRAP as i32 | (pt::EVENT_EXEC as i32) << 8)));
        if exec && arm_exec_stop(pid) {
            let mut msg = 0u64;
            let _ = host_ptrace(req::GETEVENTMSG, pid, 0, &mut msg as *mut u64 as u64);
            update(pid, |t| {
                t.exec_msg = if msg != 0 { msg } else { pid as u64 }
            });
            let _ = host_ptrace(req::CONT, pid, 0, 0);
            return None;
        }
        return Some(status);
    }
    // Armor's own faults (SMC write faults, unaligned atomics): give the
    // signal back to the tracee and keep waiting.
    if matches!(
        signo,
        sig::SIGSEGV | sig::SIGBUS | sig::SIGILL | sig::SIGFPE
    ) && code > 0
        && code < 0x80
    {
        let _ = host_ptrace(req::CONT, pid, 0, u64::from(signo));
        return None;
    }
    if signo == sig::SIGTRAP && code == -6 {
        // SI_TKILL: maybe a stop the tracee raised.
        if let Some(s) = find_slot_full(pid).filter(|s| s.marker != marker::NONE) {
            let t = tracee(pid);
            update(pid, |t| t.marker = s.marker);
            trace_stats::stop(pid, s.marker, s.flags & pt::flags::I386 != 0, &s.regs);
            if s.marker == marker::SIGNAL {
                return Some(pt::signal_status(s.sig.0));
            }
            return pt::marker_status(s.marker, t.options);
        }
    }
    update(pid, |t| t.marker = marker::NONE);
    Some(status)
}

/// `wait4` for a guest tracer: (pid, status) after hiding Armor's stops.
pub fn wait4(pid: u64, opts: u64, ru: u64) -> Result<(u64, i32), i64> {
    loop {
        let mut status = 0i32;
        // SAFETY: our status word; `ru` is the guest's (same layout) or ours.
        let r = unsafe {
            sys(
                libc::SYS_wait4,
                [pid, &mut status as *mut i32 as u64, opts, ru, 0, 0],
            )
        };
        if crate::abi::is_err(r) || r == 0 {
            return if crate::abi::is_err(r) {
                Err(-(r as i64))
            } else {
                Ok((0, 0))
            };
        }
        if let Some(s) = filter_stop(r as i32, status) {
            return Ok((r, s));
        }
    }
}

/// `waitid` for a guest tracer (`info` is a host `siginfo_t`).
pub fn waitid(idtype: u64, id: u64, info: &mut [u8; 128], opts: u64, ru: u64) -> Result<u64, i64> {
    const CLD_TRAPPED: i32 = 4;
    loop {
        *info = [0; 128];
        // SAFETY: our siginfo; `ru` as in `wait4`.
        let r = unsafe {
            sys(
                libc::SYS_waitid,
                [idtype, id, info.as_mut_ptr() as u64, opts, ru, 0],
            )
        };
        if crate::abi::is_err(r) {
            return Err(-(r as i64));
        }
        let code = i32::from_le_bytes([info[8], info[9], info[10], info[11]]);
        if code != CLD_TRAPPED {
            return Ok(r);
        }
        let pid = i32::from_le_bytes([info[16], info[17], info[18], info[19]]);
        let st = i32::from_le_bytes([info[24], info[25], info[26], info[27]]);
        match filter_stop(pid, (st << 8) | 0x7f) {
            Some(s) => {
                info[24..28].copy_from_slice(&((s >> 8) & 0xff).to_le_bytes());
                return Ok(r);
            }
            // Resumed: wait again (with WNOHANG, maybe for nothing).
            None => continue,
        }
    }
}

/// `ARMOR_STATS=1`: what a guest tracer saw of its tracees' syscalls: a
/// histogram of traced calls (entry stops by number, exit stops with an
/// error result) and the last stops and requests, logged when a tracee
/// exits or is killed. EAC's bootstrapper kills VRChat after a fixed
/// number of stops (§10.9); this shows what fills them.
mod trace_stats {
    use std::collections::{BTreeMap, VecDeque};
    use std::sync::Mutex;

    #[derive(Default)]
    struct Stats {
        entries: BTreeMap<u64, u64>,
        errors: BTreeMap<u64, u64>,
        last_nr: BTreeMap<i32, u64>,
        recent: VecDeque<String>,
        first: Vec<String>,
        stops: u64,
    }

    static STATS: Mutex<Option<Stats>> = Mutex::new(None);

    fn on() -> bool {
        std::env::var_os("ARMOR_STATS").is_some()
    }

    fn with(f: impl FnOnce(&mut Stats)) {
        if !on() {
            return;
        }
        let mut g = STATS.lock().unwrap_or_else(|e| e.into_inner());
        f(g.get_or_insert_with(Stats::default));
    }

    fn push(s: &mut Stats, line: String) {
        if s.first.len() < 60 {
            s.first.push(line.clone());
        }
        if s.recent.len() == 40 {
            s.recent.pop_front();
        }
        s.recent.push_back(line);
    }

    pub fn stop(pid: i32, m: u32, i386: bool, g: &crate::ptrace::Regs64) {
        use crate::ptrace::{marker, r};
        with(|s| {
            s.stops += 1;
            let nr = if i386 {
                g[r::ORIG_RAX] & 0xffff_ffff
            } else {
                g[r::ORIG_RAX]
            };
            match m {
                marker::SYSCALL_ENTRY => {
                    *s.entries.entry(nr).or_default() += 1;
                    s.last_nr.insert(pid, nr);
                    push(s, format!("{pid} entry nr {nr} rip {:#x}", g[r::RIP]));
                }
                marker::SYSCALL_EXIT => {
                    let ret = if i386 {
                        i64::from(g[r::RAX] as u32 as i32)
                    } else {
                        g[r::RAX] as i64
                    };
                    if (-4095..0).contains(&ret) {
                        *s.errors.entry(nr).or_default() += 1;
                    }
                    push(s, format!("{pid} exit  nr {nr} = {ret}"));
                }
                _ => push(s, format!("{pid} stop marker {m}")),
            }
        });
    }

    pub fn request(pid: i32, rq: u64, data: u64) {
        // Syscall resumes and register reads are the bulk; keep the rest.
        if rq == 0x18 || rq == 0x4204 {
            return;
        }
        with(|s| push(s, format!("{pid} ptrace req {rq:#x} data {data:#x}")));
    }

    /// The guest sent `SIGKILL` to a pid (EAC's verdict).
    pub fn killed(pid: i32) {
        let traced = STATS
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .as_ref()
            .is_some_and(|s| s.last_nr.contains_key(&pid));
        if traced {
            ended(pid, 0x9);
        }
    }

    pub fn ended(pid: i32, status: i32) {
        with(|s| {
            if s.stops == 0 {
                return;
            }
            let mut top: Vec<_> = s.entries.iter().map(|(&n, &c)| (c, n)).collect();
            top.sort_unstable_by(|a, b| b.cmp(a));
            let mut out = format!(
                "armor-stats: tracee {pid} ended (status {status:#x}) after {} stops; traced syscalls (nr: count/errors):",
                s.stops
            );
            for (c, n) in top.iter().take(25) {
                out.push_str(&format!(
                    " {n}:{c}/{}",
                    s.errors.get(n).copied().unwrap_or(0)
                ));
            }
            flog!("{out}");
            for l in &s.first {
                flog!("armor-stats: first: {l}");
            }
            for l in &s.recent {
                flog!("armor-stats:   {l}");
            }
        });
    }
}

pub use trace_stats::killed as stats_killed;

/// `ARMOR_STATS=1`: log the guest tracer's `PTRACE_SYSCALL` rate (every
/// 5000), to tell a slow traced startup from a refused one.
fn note_syscall_resume() {
    static N: AtomicU64 = AtomicU64::new(0);
    static START: AtomicU64 = AtomicU64::new(0);
    let n = N.fetch_add(1, Ordering::Relaxed) + 1;
    if !n.is_multiple_of(5000) || std::env::var_os("ARMOR_STATS").is_none() {
        return;
    }
    let now = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |d| d.as_millis() as u64);
    let t0 = match START.compare_exchange(0, now, Ordering::Relaxed, Ordering::Relaxed) {
        Ok(_) => now,
        Err(t) => t,
    };
    flog!(
        "armor-stats: guest tracer PTRACE_SYSCALL #{n} at +{} ms",
        now - t0
    );
}

/// The guest's `ptrace(2)`. `i386` is the tracer's ABI (word size, iovec,
/// `GETREGS` layout).
pub fn call(i386: bool, rq: u64, pid: u64, addr: u64, data: u64) -> Result<u64, i64> {
    let pid = pid as i32;
    trace_stats::request(pid, rq, data);
    let word = if i386 { 4 } else { 8 };
    match rq {
        req::TRACEME => {
            let r = host_ptrace(rq, pid, addr, data)?;
            traceme_keeps_dumpable();
            Ok(r)
        }
        req::KILL | req::INTERRUPT | req::LISTEN => host_ptrace(rq, pid, addr, data),
        req::ATTACH => {
            update(pid, |t| *t = Tracee::default());
            host_ptrace(rq, pid, addr, data)
        }
        req::SEIZE => {
            update(pid, |t| {
                *t = Tracee {
                    options: data,
                    ..Tracee::default()
                }
            });
            host_ptrace(rq, pid, addr, data)
        }
        req::SETOPTIONS => {
            host_ptrace(rq, pid, addr, data)?;
            update(pid, |t| t.options = data);
            Ok(0)
        }
        req::CONT | req::SYSCALL | req::DETACH => {
            if rq == req::SYSCALL {
                note_syscall_resume();
            }
            let t = tracee(pid);
            if let Some((slot, ..)) = find_slot(pid) {
                let (set, clear) = match rq {
                    req::SYSCALL => (ctl::SYSCALL | ctl::ATTACHED, 0),
                    req::CONT => (ctl::ATTACHED, ctl::SYSCALL),
                    _ => (0, ctl::SYSCALL | ctl::ATTACHED),
                };
                set_ctl(pid, slot, set, clear);
                // A guest signal's stop: the signal to deliver (or none).
                if t.marker == marker::SIGNAL {
                    let mut v = (data as u32).to_le_bytes();
                    remote(pid, slot + pt::slot::RESUME as u64, &mut v, true);
                }
            }
            // A stop the tracee raised carries no signal to deliver.
            let signo = if t.marker != marker::NONE { 0 } else { data };
            update(pid, |t| t.marker = marker::NONE);
            if rq == req::DETACH {
                TRACEES
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .remove(&pid);
                return host_ptrace(req::DETACH, pid, 0, signo);
            }
            host_ptrace(req::CONT, pid, 0, signo)
        }
        req::PEEKTEXT | req::PEEKDATA => {
            let mut v = 0u64;
            host_ptrace(req::PEEKDATA, pid, addr, &mut v as *mut u64 as u64)?;
            mem::write(data, &v.to_le_bytes()[..word])?;
            Ok(0)
        }
        req::POKETEXT | req::POKEDATA => {
            let v = if i386 {
                let mut old = 0u64;
                host_ptrace(req::PEEKDATA, pid, addr, &mut old as *mut u64 as u64)?;
                (old & !0xffff_ffff) | (data & 0xffff_ffff)
            } else {
                data
            };
            host_ptrace(req::POKEDATA, pid, addr, v)?;
            note_write(pid, addr, addr + word as u64);
            Ok(0)
        }
        req::PEEKUSER => {
            let size = if i386 {
                pt::USER_SIZE_32
            } else {
                pt::USER_SIZE_64
            };
            if !addr.is_multiple_of(word as u64) || addr >= size {
                return Err(EIO);
            }
            let (_, _, _, g) = find_slot(pid).ok_or(EIO)?;
            let v = pt::user_slot(i386, addr).map_or(0, |s| g[s]);
            mem::write(data, &v.to_le_bytes()[..word])?;
            Ok(0)
        }
        req::POKEUSER => {
            let (slot, _, _, mut g) = find_slot(pid).ok_or(EIO)?;
            match pt::user_slot(i386, addr) {
                Some(s) => {
                    g[s] = if i386 && s == r::ORIG_RAX {
                        data as u32 as i32 as i64 as u64
                    } else if i386 {
                        data & 0xffff_ffff
                    } else {
                        data
                    };
                    write_regs(pid, slot, &g)?;
                    Ok(0)
                }
                // Debug registers and the rest: accepted, ignored.
                None => Ok(0),
            }
        }
        req::GETREGS => {
            let (_, _, _, g) = find_slot(pid).ok_or(EIO)?;
            if i386 {
                mem::write(data, &pt::regs32_bytes(&pt::to_i386(&g)))?;
            } else {
                mem::write(data, &pt::regs64_bytes(&g))?;
            }
            Ok(0)
        }
        req::SETREGS => {
            let (slot, _, _, mut g) = find_slot(pid).ok_or(EIO)?;
            if i386 {
                let mut b = [0u8; pt::NREGS32 * 4];
                mem::read(data, &mut b)?;
                pt::from_i386(&mut g, &pt::regs32_from(&b));
            } else {
                let mut b = [0u8; pt::NREGS64 * 8];
                mem::read(data, &mut b)?;
                g = pt::regs64_from(&b);
            }
            write_regs(pid, slot, &g)?;
            Ok(0)
        }
        // FP state comes from the tracee's `CpuState` (tracer's view).
        req::GETFPREGS | pt::GETFPXREGS if rq == req::GETFPREGS || i386 => {
            let v = match (i386, rq) {
                (false, _) => pt::FpView::Fx64,
                (true, req::GETFPREGS) => pt::FpView::Fsave32,
                _ => pt::FpView::Fx32,
            };
            mem::write(data, &fp_read(pid, v)?)?;
            Ok(0)
        }
        req::SETFPREGS | pt::SETFPXREGS if rq == req::SETFPREGS || i386 => {
            let v = match (i386, rq) {
                (false, _) => pt::FpView::Fx64,
                (true, req::SETFPREGS) => pt::FpView::Fsave32,
                _ => pt::FpView::Fx32,
            };
            let mut b = vec![0u8; v.size()];
            mem::read(data, &mut b)?;
            fp_write(pid, v, &b)?;
            Ok(0)
        }
        pt::GET_SYSCALL_INFO => {
            let (_, fl, _, g) = find_slot(pid).ok_or(EIO)?;
            let t = tracee(pid);
            let (b, size) = pt::syscall_info(t.marker, fl & pt::flags::I386 != 0, &g);
            let n = (addr as usize).min(size);
            mem::write(data, &b[..n])?;
            Ok(size as u64)
        }
        req::GETREGSET | req::SETREGSET => regset(i386, rq == req::SETREGSET, pid, addr, data),
        req::GETEVENTMSG => {
            let t = tracee(pid);
            let mut v = 0u64;
            if t.marker == marker::EXEC {
                v = t.exec_msg;
            } else {
                host_ptrace(rq, pid, 0, &mut v as *mut u64 as u64)?;
            }
            mem::write(data, &v.to_le_bytes()[..word])?;
            Ok(0)
        }
        req::GETSIGINFO => {
            let t = tracee(pid);
            let si = if t.marker == marker::SIGNAL {
                let s = find_slot_full(pid).ok_or(ESRCH)?;
                pt::signal_siginfo(s.sig.0, s.sig.1, s.sig.2)
            } else if t.marker != marker::NONE {
                pt::marker_siginfo(t.marker, t.options, pid)
            } else {
                host_siginfo(pid).ok_or(ESRCH)?
            };
            if i386 {
                mem::write(
                    data,
                    &crate::signal::siginfo_to_compat(&crate::signal::SigInfo(si)),
                )?;
            } else {
                mem::write(data, &si)?;
            }
            Ok(0)
        }
        req::SETSIGINFO if !i386 => host_ptrace(rq, pid, addr, data),
        _ => Err(EIO),
    }
}

/// `PTRACE_GETREGSET`/`SETREGSET`: the iovec has the tracer's word size;
/// `NT_PRSTATUS` has the tracee's layout (`task_user_regset_view(child)`).
fn regset(i386: bool, set: bool, pid: i32, nt: u64, iov: u64) -> Result<u64, i64> {
    let (base, len) = if i386 {
        let mut b = [0u8; 8];
        mem::read(iov, &mut b)?;
        (
            u64::from(u32::from_le_bytes([b[0], b[1], b[2], b[3]])),
            u64::from(u32::from_le_bytes([b[4], b[5], b[6], b[7]])),
        )
    } else {
        let mut b = [0u8; 16];
        mem::read(iov, &mut b)?;
        let q = |o: usize| u64::from_le_bytes(b[o..o + 8].try_into().unwrap_or([0; 8]));
        (q(0), q(8))
    };
    let (slot, fl, _, mut g) = find_slot(pid).ok_or(EIO)?;
    let tracee32 = fl & pt::flags::I386 != 0;
    // FP regsets have the tracee's layout too.
    let fpv = match nt {
        pt::NT_PRFPREG if tracee32 => Some(pt::FpView::Fsave32),
        pt::NT_PRFPREG => Some(pt::FpView::Fx64),
        pt::NT_PRXFPREG if tracee32 => Some(pt::FpView::Fx32),
        pt::NT_X86_XSTATE if !tracee32 => Some(pt::FpView::Xstate),
        _ => None,
    };
    let full: Vec<u8> = match (nt, fpv) {
        (pt::NT_PRSTATUS, _) if tracee32 => pt::regs32_bytes(&pt::to_i386(&g)).to_vec(),
        (pt::NT_PRSTATUS, _) => pt::regs64_bytes(&g).to_vec(),
        (_, Some(v)) => fp_read(pid, v)?,
        _ => return Err(EINVAL),
    };
    let n = len.min(full.len() as u64);
    if set {
        if let Some(v) = fpv {
            let mut b = full.clone();
            mem::read(base, &mut b[..n as usize])?;
            fp_write(pid, v, &b)?;
        } else if nt == pt::NT_PRSTATUS {
            let mut b = full.clone();
            mem::read(base, &mut b[..n as usize])?;
            if tracee32 {
                pt::from_i386(&mut g, &pt::regs32_from(&b));
            } else {
                g = pt::regs64_from(&b);
            }
            write_regs(pid, slot, &g)?;
        }
    } else {
        mem::write(base, &full[..n as usize])?;
    }
    // iov_len = what was transferred.
    if i386 {
        mem::write(iov + 4, &(n as u32).to_le_bytes())?;
    } else {
        mem::write(iov + 8, &n.to_le_bytes())?;
    }
    Ok(0)
}
