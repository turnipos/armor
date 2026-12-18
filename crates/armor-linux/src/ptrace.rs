//! Guest `ptrace`: what a guest tracer sees of an Armor tracee.
//!
//! A tracer and its tracee are separate Armor processes and the host
//! kernel's ptrace stays the base (attach, stops, `PEEK`/`POKE`: guest
//! addresses are host addresses). Armor adds what the host can't know:
//!
//! - **Page header.** The process's guest exe (what another process's
//!   `readlink("/proc/<pid>/exe")` shows) and a code range a tracer wrote
//!   with `POKETEXT`/`process_vm_writev`, which the tracee drops from its
//!   translations before it runs on ([`head`]).
//! - **Registers.** Each tracee thread publishes its x86 register image
//!   (`user_regs_struct`, x86-64 layout) into a slot of a register page at
//!   [`PAGE_ADDR`] in its process at every guest syscall; the tracer reads
//!   and writes it with `process_vm_readv`/`writev`. `GETREGS` uses the
//!   tracer's ABI, `NT_PRSTATUS` the tracee's (`task_user_regset_view`).
//! - **Syscall and exec stops.** The tracee raises them itself (`tgkill`
//!   `SIGTRAP` with a marker in its slot) at guest syscall entry/exit and
//!   before the first guest instruction of a new image; the tracer turns
//!   them into Linux's stop statuses.
//! - **Armor's own signals** (SMC `SIGSEGV`, unaligned `SIGBUS`) stop a
//!   traced Armor too: the tracer resumes those itself and keeps waiting.
//! - **Guest signals** from guest instructions (`int3`, `ud2`, faults) never
//!   pass through the host kernel: an attached tracee raises their
//!   signal-delivery stop itself ([`marker::SIGNAL`]) and delivers what the
//!   tracer resumes it with.
//! - **Dumpable.** `process_vm_readv`/`writev` need the tracee's host
//!   process dumpable, where Linux's own `GETREGS` and `PTRACE_SYSCALL`
//!   don't. A traced Armor keeps its host process dumpable and shows the
//!   guest its own `PR_SET_DUMPABLE` value ([`host_dumpable`]). The child
//!   EAC's launcher forks is non-dumpable when it calls
//!   `PTRACE_TRACEME`: without this the tracer saw none of the child's
//!   syscalls before `execve` and Armor's own `SIGBUS` stops instead.

/// The register page: in Armor's half of a 48-bit host, below the code
/// cache hint. A host without it (39-bit) has no guest ptrace registers.
pub const PAGE_ADDR: u64 = crate::layout::HOST_LO_48 + (1 << 39);
pub const PAGE_LEN: usize = 128 << 10;
pub const MAGIC: u64 = u64::from_le_bytes(*b"ARMORPT2");
pub const SLOT0: usize = 4096;
pub const SLOT_SIZE: usize = 512;
pub const SLOTS: usize = (PAGE_LEN - SLOT0) / SLOT_SIZE;

/// Page header fields (byte offsets), after [`MAGIC`].
pub mod head {
    /// Bumped by a tracer after it widened the flush range (u32).
    pub const FLUSH_GEN: usize = 8;
    /// Length of [`EXE`] (u32).
    pub const EXE_LEN: usize = 12;
    /// Guest code a tracer wrote: `[FLUSH_LO, FLUSH_HI)` (u64 each).
    pub const FLUSH_LO: usize = 16;
    pub const FLUSH_HI: usize = 24;
    /// The guest exe path (`/proc/<pid>/exe`).
    pub const EXE: usize = 64;
    pub const EXE_MAX: usize = super::SLOT0 - EXE;
}

/// Slot fields (byte offsets).
pub mod slot {
    /// Host tid of the thread (0 = free).
    pub const TID: usize = 0;
    /// [`super::flags`] (tracee-written).
    pub const FLAGS: usize = 4;
    /// [`super::ctl`] (tracer-written).
    pub const CTL: usize = 8;
    /// [`super::marker`] of the stop the tracee raised.
    pub const MARKER: usize = 12;
    /// x86-64 `user_regs_struct` (27 × u64).
    pub const REGS: usize = 16;
    /// Address of the thread's `CpuState` in the tracee (u64): the tracer
    /// reads and writes FP state there while the tracee is stopped.
    pub const STATE: usize = 232;
    /// `size_of::<CpuState>()` of the tracee's Armor (u32): FP access only
    /// when it matches the tracer's.
    pub const STATE_SIZE: usize = 240;
    /// At a [`super::marker::SIGNAL`] stop: the signal, its `si_code` (i32)
    /// and `si_addr` (u64).
    pub const SIGNO: usize = 244;
    pub const SICODE: usize = 248;
    /// The signal the tracer resumed a `SIGNAL` stop with (0: none).
    pub const RESUME: usize = 252;
    pub const SIADDR: usize = 256;
    /// Bytes the tracer reads.
    pub const USED: usize = 264;
}

pub mod flags {
    pub const I386: u32 = 1;
}

pub mod ctl {
    /// Stop at the next syscall entry or exit (`PTRACE_SYSCALL`).
    pub const SYSCALL: u32 = 1;
    /// The tracer wrote registers: load them before going on.
    pub const DIRTY: u32 = 2;
    /// A tracer resumed this thread (`PTRACE_CONT`/`SYSCALL`; cleared by
    /// `DETACH`): guest signals stop for it.
    pub const ATTACHED: u32 = 4;
}

pub mod marker {
    pub const NONE: u32 = 0;
    pub const SYSCALL_ENTRY: u32 = 1;
    pub const SYSCALL_EXIT: u32 = 2;
    pub const EXEC: u32 = 3;
    /// A signal-delivery stop for a guest signal ([`super::slot::SIGNO`]).
    pub const SIGNAL: u32 = 4;
}

/// Requests (`include/uapi/linux/ptrace.h`, x86 values).
pub mod req {
    pub const TRACEME: u64 = 0;
    pub const PEEKTEXT: u64 = 1;
    pub const PEEKDATA: u64 = 2;
    pub const PEEKUSER: u64 = 3;
    pub const POKETEXT: u64 = 4;
    pub const POKEDATA: u64 = 5;
    pub const POKEUSER: u64 = 6;
    pub const CONT: u64 = 7;
    pub const KILL: u64 = 8;
    pub const SINGLESTEP: u64 = 9;
    pub const GETREGS: u64 = 12;
    pub const SETREGS: u64 = 13;
    pub const GETFPREGS: u64 = 14;
    pub const SETFPREGS: u64 = 15;
    pub const ATTACH: u64 = 16;
    pub const DETACH: u64 = 17;
    pub const SYSCALL: u64 = 24;
    pub const SETOPTIONS: u64 = 0x4200;
    pub const GETEVENTMSG: u64 = 0x4201;
    pub const GETSIGINFO: u64 = 0x4202;
    pub const SETSIGINFO: u64 = 0x4203;
    pub const GETREGSET: u64 = 0x4204;
    pub const SETREGSET: u64 = 0x4205;
    pub const SEIZE: u64 = 0x4206;
    pub const INTERRUPT: u64 = 0x4207;
    pub const LISTEN: u64 = 0x4208;
}

pub mod opt {
    pub const TRACESYSGOOD: u64 = 1;
    pub const TRACEEXEC: u64 = 0x10;
}

pub const EVENT_EXEC: u32 = 4;
pub const NT_PRSTATUS: u64 = 1;
pub const NT_PRFPREG: u64 = 2;
/// i386 `user_fxsr_struct` (`NT_PRXFPREG`).
pub const NT_PRXFPREG: u64 = 0x46e6_2b7f;
pub const NT_X86_XSTATE: u64 = 0x202;

/// i386-only requests.
pub const GETFPXREGS: u64 = 18;
pub const SETFPXREGS: u64 = 19;
pub const GET_SYSCALL_INFO: u64 = 0x420e;

/// An FP register view (`arch/x86/kernel/fpu/regset.c`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FpView {
    /// x86-64 `user_fpregs_struct` (FXSAVE, 512).
    Fx64,
    /// i386 `user_i387_struct` (FSAVE, 108).
    Fsave32,
    /// i386 `user_fxsr_struct` (FXSAVE with XMM0–7, 512).
    Fx32,
    /// `NT_X86_XSTATE`: FXSAVE + XSAVE header + YMM_Hi128.
    Xstate,
}

impl FpView {
    pub fn size(self) -> usize {
        match self {
            FpView::Fx64 | FpView::Fx32 => 512,
            FpView::Fsave32 => 108,
            FpView::Xstate => crate::signal::XSTATE_SIZE,
        }
    }
}

/// The FP state of `st` in a view.
pub fn fp_get(st: &armor_core::state::CpuState, v: FpView) -> Vec<u8> {
    use crate::signal::{encode_fpstate, encode_fpstate32};
    match v {
        FpView::Fx64 | FpView::Xstate => encode_fpstate(st)[..v.size()].to_vec(),
        FpView::Fsave32 => encode_fpstate32(st)[..108].to_vec(),
        FpView::Fx32 => encode_fpstate32(st)[112..].to_vec(),
    }
}

/// Load FP state written in a view (shorter input keeps the rest).
pub fn fp_set(st: &mut armor_core::state::CpuState, v: FpView, b: &[u8]) {
    use crate::signal::{decode_fpstate, decode_fpstate32, encode_fpstate, encode_fpstate32};
    match v {
        FpView::Fx64 | FpView::Xstate => {
            let mut cur = encode_fpstate(st);
            let n = b.len().min(v.size());
            cur[..n].copy_from_slice(&b[..n]);
            let ymm = st.ymm_hi;
            decode_fpstate(st, &cur);
            if v == FpView::Fx64 {
                st.ymm_hi = ymm;
                st.ymm_dirty();
            }
        }
        FpView::Fsave32 => {
            let mut cur = encode_fpstate32(st);
            let n = b.len().min(108);
            cur[..n].copy_from_slice(&b[..n]);
            decode_fpstate32(st, &cur);
        }
        FpView::Fx32 => {
            let mut cur = encode_fpstate32(st);
            let n = b.len().min(512);
            cur[112..112 + n].copy_from_slice(&b[..n]);
            // The FXSAVE image is the one being set: drop the FSAVE view's
            // copy (`decode_fpstate32` would let it win).
            let (xmm, ymm) = (st.xmm, st.ymm_hi);
            decode_fpstate(st, &cur[112..]);
            st.xmm[8..].copy_from_slice(&xmm[8..]);
            st.ymm_hi = ymm;
            st.ymm_dirty();
        }
    }
}

/// `PTRACE_SYSCALL_INFO_*` ops.
pub mod sysinfo {
    pub const NONE: u8 = 0;
    pub const ENTRY: u8 = 1;
    pub const EXIT: u8 = 2;
}

/// `PTRACE_GET_SYSCALL_INFO` for a stop: `struct ptrace_syscall_info`
/// (op, arch, instruction_pointer, stack_pointer, then `entry {nr,
/// args[6]}` or `exit {rval, is_error}`) and its size for the op, which
/// the call returns (`kernel/ptrace.c`).
pub fn syscall_info(m: u32, tracee32: bool, g: &Regs64) -> ([u8; 88], usize) {
    let mut b = [0u8; 88];
    let op = match m {
        marker::SYSCALL_ENTRY => sysinfo::ENTRY,
        marker::SYSCALL_EXIT => sysinfo::EXIT,
        _ => sysinfo::NONE,
    };
    let arch = if tracee32 {
        crate::signal::AUDIT_ARCH_I386
    } else {
        crate::signal::AUDIT_ARCH_X86_64
    };
    b[0] = op;
    b[4..8].copy_from_slice(&arch.to_le_bytes());
    b[8..16].copy_from_slice(&g[r::RIP].to_le_bytes());
    b[16..24].copy_from_slice(&g[r::RSP].to_le_bytes());
    let size = match op {
        sysinfo::ENTRY => {
            let args = if tracee32 {
                [r::RBX, r::RCX, r::RDX, r::RSI, r::RDI, r::RBP]
            } else {
                [r::RDI, r::RSI, r::RDX, r::R10, r::R8, r::R9]
            };
            let nr = if tracee32 {
                g[r::ORIG_RAX] & 0xffff_ffff
            } else {
                g[r::ORIG_RAX]
            };
            b[24..32].copy_from_slice(&nr.to_le_bytes());
            for (i, &a) in args.iter().enumerate() {
                let v = if tracee32 { g[a] & 0xffff_ffff } else { g[a] };
                b[32 + 8 * i..40 + 8 * i].copy_from_slice(&v.to_le_bytes());
            }
            80
        }
        sysinfo::EXIT => {
            let rval = if tracee32 {
                i64::from(g[r::RAX] as u32 as i32)
            } else {
                g[r::RAX] as i64
            };
            b[24..32].copy_from_slice(&rval.to_le_bytes());
            b[32] = u8::from((-4095..0).contains(&rval));
            33
        }
        _ => 24,
    };
    (b, size)
}

/// x86-64 `user_regs_struct` slots.
pub mod r {
    pub const R15: usize = 0;
    pub const R14: usize = 1;
    pub const R13: usize = 2;
    pub const R12: usize = 3;
    pub const RBP: usize = 4;
    pub const RBX: usize = 5;
    pub const R11: usize = 6;
    pub const R10: usize = 7;
    pub const R9: usize = 8;
    pub const R8: usize = 9;
    pub const RAX: usize = 10;
    pub const RCX: usize = 11;
    pub const RDX: usize = 12;
    pub const RSI: usize = 13;
    pub const RDI: usize = 14;
    pub const ORIG_RAX: usize = 15;
    pub const RIP: usize = 16;
    pub const CS: usize = 17;
    pub const EFLAGS: usize = 18;
    pub const RSP: usize = 19;
    pub const SS: usize = 20;
    pub const FS_BASE: usize = 21;
    pub const GS_BASE: usize = 22;
    pub const DS: usize = 23;
    pub const ES: usize = 24;
    pub const FS: usize = 25;
    pub const GS: usize = 26;
}

pub const NREGS64: usize = 27;
pub const NREGS32: usize = 17;
pub type Regs64 = [u64; NREGS64];
pub type Regs32 = [u32; NREGS32];

/// The i386 `user_regs_struct` slot order, as x86-64 slots: each i386
/// register is the low half of one (`getreg32`, `arch/x86/kernel/ptrace.c`).
pub const I386_FROM_64: [usize; NREGS32] = [
    r::RBX,
    r::RCX,
    r::RDX,
    r::RSI,
    r::RDI,
    r::RBP,
    r::RAX,
    r::DS,
    r::ES,
    r::FS,
    r::GS,
    r::ORIG_RAX,
    r::RIP,
    r::CS,
    r::EFLAGS,
    r::RSP,
    r::SS,
];

pub fn to_i386(g: &Regs64) -> Regs32 {
    I386_FROM_64.map(|s| g[s] as u32)
}

/// `putreg32`: `orig_eax` sign-extends (so -1 still skips a call), the
/// rest zero-extend.
pub fn from_i386(g: &mut Regs64, v: &Regs32) {
    for (i, &s) in I386_FROM_64.iter().enumerate() {
        g[s] = if s == r::ORIG_RAX {
            v[i] as i32 as i64 as u64
        } else {
            u64::from(v[i])
        };
    }
}

pub fn regs64_bytes(g: &Regs64) -> [u8; NREGS64 * 8] {
    let mut b = [0u8; NREGS64 * 8];
    for (i, v) in g.iter().enumerate() {
        b[i * 8..i * 8 + 8].copy_from_slice(&v.to_le_bytes());
    }
    b
}

pub fn regs64_from(b: &[u8]) -> Regs64 {
    let mut g = [0u64; NREGS64];
    for (i, v) in g.iter_mut().enumerate() {
        let mut w = [0u8; 8];
        if let Some(s) = b.get(i * 8..i * 8 + 8) {
            w.copy_from_slice(s);
        }
        *v = u64::from_le_bytes(w);
    }
    g
}

pub fn regs32_bytes(v: &Regs32) -> [u8; NREGS32 * 4] {
    let mut b = [0u8; NREGS32 * 4];
    for (i, x) in v.iter().enumerate() {
        b[i * 4..i * 4 + 4].copy_from_slice(&x.to_le_bytes());
    }
    b
}

pub fn regs32_from(b: &[u8]) -> Regs32 {
    let mut v = [0u32; NREGS32];
    for (i, x) in v.iter_mut().enumerate() {
        let mut w = [0u8; 4];
        if let Some(s) = b.get(i * 4..i * 4 + 4) {
            w.copy_from_slice(s);
        }
        *x = u32::from_le_bytes(w);
    }
    v
}

/// `PEEKUSER`/`POKEUSER`: the register an offset into `struct user` names.
/// x86-64: `regs` at 0 (8-byte slots); i386: 4-byte slots. Other parts
/// (FP state, debug registers at 848 / 252) read 0 and ignore writes.
pub fn user_slot(i386_tracer: bool, off: u64) -> Option<usize> {
    if i386_tracer {
        (off.is_multiple_of(4) && off < (NREGS32 * 4) as u64)
            .then(|| I386_FROM_64[(off / 4) as usize])
    } else {
        (off.is_multiple_of(8) && off < (NREGS64 * 8) as u64).then_some((off / 8) as usize)
    }
}

/// `struct user` sizes (the valid `PEEKUSER` range).
pub const USER_SIZE_64: u64 = 928;
pub const USER_SIZE_32: u64 = 284;

/// The wait status a guest tracer sees for a stop the tracee raised.
pub fn marker_status(m: u32, options: u64) -> Option<i32> {
    const SIGTRAP: i32 = 5;
    match m {
        marker::SYSCALL_ENTRY | marker::SYSCALL_EXIT => {
            let s = if options & opt::TRACESYSGOOD != 0 {
                SIGTRAP | 0x80
            } else {
                SIGTRAP
            };
            Some((s << 8) | 0x7f)
        }
        marker::EXEC => Some(if options & opt::TRACEEXEC != 0 {
            (((EVENT_EXEC as i32) << 8 | SIGTRAP) << 8) | 0x7f
        } else {
            (SIGTRAP << 8) | 0x7f
        }),
        _ => None,
    }
}

/// The wait status of a [`marker::SIGNAL`] stop.
pub fn signal_status(signo: u32) -> i32 {
    ((signo as i32) << 8) | 0x7f
}

/// `PTRACE_GETSIGINFO` at a [`marker::SIGNAL`] stop: the guest's siginfo
/// (the fault layout carries `si_addr` for signal-specific codes).
pub fn signal_siginfo(signo: u32, code: i32, addr: u64) -> [u8; 128] {
    let mut b = [0u8; 128];
    b[0..4].copy_from_slice(&signo.to_le_bytes());
    b[8..12].copy_from_slice(&code.to_le_bytes());
    if code > 0 && code < 0x80 {
        b[16..24].copy_from_slice(&addr.to_le_bytes());
    }
    b
}

/// The flush range after a tracer wrote `[lo, hi)` (empty: `lo >= hi`).
pub fn widen(cur: (u64, u64), lo: u64, hi: u64) -> (u64, u64) {
    if cur.0 >= cur.1 {
        (lo, hi)
    } else {
        (cur.0.min(lo), cur.1.max(hi))
    }
}

/// `PTRACE_GETSIGINFO` at a stop the tracee raised: `si_code` is the stop
/// code (`SIGTRAP | 0x80`, or `SIGTRAP | PTRACE_EVENT_EXEC << 8`), the rest
/// the kill layout with the tracee as sender.
pub fn marker_siginfo(m: u32, options: u64, pid: i32) -> [u8; 128] {
    let code = marker_status(m, options).map_or(5, |s| s >> 8);
    let mut b = [0u8; 128];
    b[0..4].copy_from_slice(&5i32.to_le_bytes());
    b[8..12].copy_from_slice(&code.to_le_bytes());
    b[16..20].copy_from_slice(&pid.to_le_bytes());
    b
}

/// `prctl(PR_SET_DUMPABLE, arg)`: Linux takes `SUID_DUMP_DISABLE` (0) and
/// `SUID_DUMP_USER` (1) only.
pub fn dumpable_arg(arg: u64) -> Result<bool, i64> {
    match arg {
        0 => Ok(false),
        1 => Ok(true),
        _ => Err(crate::abi::errno::EINVAL),
    }
}

/// The host's dumpable flag for a guest value: always on while traced, so
/// the tracer reaches the register page.
pub fn host_dumpable(guest: bool, traced: bool) -> bool {
    guest || traced
}

/// `TracerPid` from a `/proc/<pid>/status` text (0 when untraced).
pub fn tracer_pid(status: &str) -> i32 {
    status
        .lines()
        .find_map(|l| l.strip_prefix("TracerPid:"))
        .and_then(|v| v.trim().parse().ok())
        .unwrap_or(0)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn header_and_slot_layout() {
        const { assert!(head::FLUSH_HI + 8 <= head::EXE && head::EXE_MAX >= 4000) };
        const { assert!(slot::USED <= SLOT_SIZE && slot::SIADDR.is_multiple_of(8)) };
        // A traced game has many threads.
        const { assert!(SLOTS >= 240) };
    }

    #[test]
    fn signal_stops_and_flush_ranges() {
        assert_eq!(signal_status(5), 0x57f);
        assert_eq!(signal_status(11), 0xb7f);
        // SIGSEGV SEGV_MAPERR: the address is there.
        let si = signal_siginfo(11, 1, 0x1234);
        assert_eq!(&si[0..4], &11u32.to_le_bytes());
        assert_eq!(&si[8..12], &1i32.to_le_bytes());
        assert_eq!(&si[16..24], &0x1234u64.to_le_bytes());
        // int3: SI_KERNEL, no address.
        let si = signal_siginfo(5, 0x80, 0x1234);
        assert_eq!(&si[16..24], &[0; 8]);
        assert_eq!(widen((0, 0), 0x1000, 0x1008), (0x1000, 0x1008));
        assert_eq!(widen((0x1000, 0x1008), 0x800, 0x900), (0x800, 0x1008));
        assert_eq!(widen((u64::MAX, 0), 5, 6), (5, 6));
    }

    #[test]
    fn dumpable_follows_the_guest_unless_traced() {
        assert_eq!(dumpable_arg(0), Ok(false));
        assert_eq!(dumpable_arg(1), Ok(true));
        // SUID_DUMP_ROOT (2) is for the kernel only.
        assert_eq!(dumpable_arg(2), Err(crate::abi::errno::EINVAL));
        assert!(!host_dumpable(false, false));
        assert!(host_dumpable(true, false));
        assert!(
            host_dumpable(false, true),
            "a tracer needs process_vm_readv"
        );
        assert_eq!(tracer_pid("Name:\tx\nTracerPid:\t4242\nUid:\t1\n"), 4242);
        assert_eq!(tracer_pid("TracerPid:\t0\n"), 0);
        assert_eq!(tracer_pid(""), 0);
    }

    #[test]
    fn page_fits_and_slots_are_aligned() {
        const { assert!(SLOT0 + SLOTS * SLOT_SIZE <= PAGE_LEN) };
        const { assert!(slot::REGS + NREGS64 * 8 <= SLOT_SIZE) };
        assert!(
            PAGE_ADDR >= 1 << 47 && PAGE_ADDR + PAGE_LEN as u64 <= crate::layout::CODE_CACHE_HINT
        );
    }

    #[test]
    fn i386_view_is_the_low_halves() {
        let mut g = [0u64; NREGS64];
        for (i, v) in g.iter_mut().enumerate() {
            *v = 0x1111_0000_0000 + i as u64;
        }
        let v = to_i386(&g);
        // ebx ecx edx ... eip at 12, esp at 15.
        assert_eq!(v[0], r::RBX as u32);
        assert_eq!(v[6], r::RAX as u32);
        assert_eq!(v[11], r::ORIG_RAX as u32);
        assert_eq!(v[12], r::RIP as u32);
        assert_eq!(v[15], r::RSP as u32);
        let mut back = [0u64; NREGS64];
        let mut w = v;
        w[11] = u32::MAX;
        from_i386(&mut back, &w);
        assert_eq!(back[r::ORIG_RAX], u64::MAX, "orig_eax -1 sign-extends");
        assert_eq!(back[r::RIP], r::RIP as u64);
        assert_eq!(regs32_from(&regs32_bytes(&v)), v);
        assert_eq!(regs64_from(&regs64_bytes(&g)), g);
        assert_eq!(regs32_bytes(&v).len(), 68);
        assert_eq!(regs64_bytes(&g).len(), 216);
    }

    #[test]
    fn peekuser_offsets() {
        assert_eq!(user_slot(false, 15 * 8), Some(r::ORIG_RAX));
        assert_eq!(user_slot(false, 16 * 8), Some(r::RIP));
        assert_eq!(user_slot(false, 216), None);
        assert_eq!(user_slot(false, 3), None);
        assert_eq!(user_slot(true, 11 * 4), Some(r::ORIG_RAX));
        assert_eq!(user_slot(true, 12 * 4), Some(r::RIP));
        assert_eq!(user_slot(true, 252), None);
    }

    #[test]
    fn fp_views_round_trip() {
        use armor_core::state::CpuState;
        let mut st = CpuState::default();
        st.reset_x87();
        st.mxcsr = 0x7f80;
        st.x87_fsw = 7 << 11;
        st.x87_st[7] = 3.0f64.to_bits();
        st.x87_ftw = armor_core::state::X87_FTW_EMPTY & !(3 << 14);
        for (i, x) in st.xmm.iter_mut().enumerate() {
            *x = 0xabc0 + i as u128;
        }
        st.ymm_hi[0] = 7;
        st.ymm_dirty();
        let fx = fp_get(&st, FpView::Fx64);
        assert_eq!(fx.len(), 512);
        assert_eq!(u32::from_le_bytes(fx[24..28].try_into().unwrap()), 0x7f80);
        assert_eq!(
            u128::from_le_bytes(fx[160 + 16 * 15..176 + 16 * 15].try_into().unwrap()),
            0xabc0 + 15
        );
        let fs = fp_get(&st, FpView::Fsave32);
        assert_eq!(fs.len(), 108);
        assert_eq!(&fs[..4], &0xffff_037fu32.to_le_bytes());
        let fx32 = fp_get(&st, FpView::Fx32);
        assert!(
            fx32[160 + 128..].iter().all(|&x| x == 0),
            "i386: xmm0-7 only"
        );
        assert_eq!(
            fp_get(&st, FpView::Xstate).len(),
            crate::signal::XSTATE_SIZE
        );

        // Set: change mxcsr and xmm1 through each FXSAVE view.
        for v in [FpView::Fx64, FpView::Fx32] {
            let mut t = st;
            let mut b = fp_get(&t, v);
            b[24..28].copy_from_slice(&0x1f80u32.to_le_bytes());
            b[176..192].copy_from_slice(&0x55u128.to_le_bytes());
            fp_set(&mut t, v, &b);
            assert_eq!(
                (t.mxcsr, t.xmm[1], t.xmm[12], t.ymm_hi[0]),
                (0x1f80, 0x55, st.xmm[12], 7)
            );
            assert_eq!(t.x87_st[7], st.x87_st[7]);
        }
        // Set ST(0) through the FSAVE view.
        let mut t = st;
        let mut b = fp_get(&t, FpView::Fsave32);
        let (lo, hi) = armor_core::x87::f64_to_f80(4.0f64.to_bits());
        b[28..36].copy_from_slice(&lo.to_le_bytes());
        b[36..38].copy_from_slice(&hi.to_le_bytes());
        fp_set(&mut t, FpView::Fsave32, &b);
        assert_eq!(f64::from_bits(t.x87_st[7]), 4.0);
        assert_eq!(t.mxcsr, 0x7f80);
    }

    #[test]
    fn syscall_info_layouts() {
        let mut g = [0u64; NREGS64];
        g[r::RIP] = 0x40_1000;
        g[r::RSP] = 0x7fff_0000;
        g[r::ORIG_RAX] = 39;
        g[r::RDI] = 1;
        g[r::R9] = 6;
        g[r::RAX] = (-38i64) as u64;
        let (b, n) = syscall_info(marker::SYSCALL_ENTRY, false, &g);
        assert_eq!((b[0], n), (sysinfo::ENTRY, 80));
        assert_eq!(u32::from_le_bytes(b[4..8].try_into().unwrap()), 0xc000_003e);
        assert_eq!(u64::from_le_bytes(b[8..16].try_into().unwrap()), 0x40_1000);
        assert_eq!(u64::from_le_bytes(b[24..32].try_into().unwrap()), 39);
        assert_eq!(u64::from_le_bytes(b[32..40].try_into().unwrap()), 1);
        assert_eq!(u64::from_le_bytes(b[72..80].try_into().unwrap()), 6);
        let (b, n) = syscall_info(marker::SYSCALL_EXIT, false, &g);
        assert_eq!((b[0], n, b[32]), (sysinfo::EXIT, 33, 1));
        assert_eq!(i64::from_le_bytes(b[24..32].try_into().unwrap()), -38);
        // i386: eax -38 sign-extends; ebx is the first argument.
        g[r::RAX] = 0xffff_ffda;
        g[r::RBX] = 0xffff_ffff_0000_0009;
        let (b, _) = syscall_info(marker::SYSCALL_EXIT, true, &g);
        assert_eq!(i64::from_le_bytes(b[24..32].try_into().unwrap()), -38);
        let (b, _) = syscall_info(marker::SYSCALL_ENTRY, true, &g);
        assert_eq!(u32::from_le_bytes(b[4..8].try_into().unwrap()), 0x4000_0003);
        assert_eq!(u64::from_le_bytes(b[32..40].try_into().unwrap()), 9);
        assert_eq!(syscall_info(marker::EXEC, false, &g).1, 24);
    }

    #[test]
    fn stop_statuses() {
        assert_eq!(marker_status(marker::SYSCALL_ENTRY, 0), Some(0x57f));
        assert_eq!(
            marker_status(marker::SYSCALL_EXIT, opt::TRACESYSGOOD),
            Some(0x857f)
        );
        assert_eq!(marker_status(marker::EXEC, 0), Some(0x57f));
        assert_eq!(marker_status(marker::EXEC, opt::TRACEEXEC), Some(0x4057f));
        assert_eq!(marker_status(marker::NONE, 0), None);
        let si = marker_siginfo(marker::EXEC, opt::TRACEEXEC, 77);
        assert_eq!(i32::from_le_bytes(si[8..12].try_into().unwrap()), 0x405);
        assert_eq!(i32::from_le_bytes(si[16..20].try_into().unwrap()), 77);
    }
}
