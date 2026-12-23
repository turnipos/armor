//! Guest signal delivery, pure parts (`docs/linux-elf.md` §8): the x86-64
//! `rt_sigframe` Armor writes on the guest stack, `rt_sigreturn`'s restore,
//! the delivery plan (mask, alternate stack, `SA_RESETHAND`), the guest
//! faults → signal mapping, and which syscalls `SA_RESTART` restarts.
//! Follows `arch/x86/kernel/signal.c` / `signal_64.c` (`get_sigframe`,
//! `setup_rt_frame`, `restore_sigcontext`) and `arch/x86/kernel/fpu/signal.c`.

use crate::abi::signal::{
    FP_XSTATE_MAGIC1, FP_XSTATE_MAGIC2, GREGS_TO_GPR, KernelSigaction, SIGINFO_SIZE, StackT, frame,
    sa, sig,
};
use crate::abi::x86_64::{reg, rflags_image};
use armor_core::state::{CpuState, Reason};

/// `uc_flags` the kernel sets on x86-64.
pub const UC_FP_XSTATE: u64 = 0x1;
pub const UC_SIGCONTEXT_SS: u64 = 0x2;
pub const UC_STRICT_RESTORE_SS: u64 = 0x4;

/// `stack_t.ss_flags`.
pub const SS_ONSTACK: i32 = 1;
pub const SS_DISABLE: i32 = 2;
pub const SS_AUTODISARM: i32 = 1 << 31;
/// `MINSIGSTKSZ` on x86-64.
pub const MINSIGSTKSZ: u64 = 2048;

/// The FP area Armor writes: FXSAVE (512) + XSAVE header (64) + YMM_Hi128
/// (256) + `FP_XSTATE_MAGIC2` (4). `xfeatures` = x87 | SSE | AVX.
pub const XSTATE_YMM: usize = 576;
pub const XSTATE_SIZE: usize = 832;
pub const FPSTATE_SIZE: usize = XSTATE_SIZE + 4;
const XFEATURES: u64 = 0b111;

/// x86 exception vectors for `sigcontext.trapno`.
pub mod trap {
    pub const DE: u64 = 0;
    pub const DB: u64 = 1;
    pub const BP: u64 = 3;
    pub const UD: u64 = 6;
    pub const GP: u64 = 13;
    pub const PF: u64 = 14;
    pub const XM: u64 = 19;
}

/// `si_code` values Armor produces.
pub mod code {
    pub const SI_USER: i32 = 0;
    pub const SI_KERNEL: i32 = 0x80;
    pub const SEGV_MAPERR: i32 = 1;
    pub const SEGV_ACCERR: i32 = 2;
    pub const FPE_INTDIV: i32 = 1;
    pub const FPE_INTOVF: i32 = 2;
    pub const FPE_FLTDIV: i32 = 3;
    pub const FPE_FLTOVF: i32 = 4;
    pub const FPE_FLTUND: i32 = 5;
    pub const FPE_FLTRES: i32 = 6;
    pub const FPE_FLTINV: i32 = 7;
    pub const ILL_ILLOPN: i32 = 2;
    pub const TRAP_BRKPT: i32 = 1;
    pub const TRAP_TRACE: i32 = 2;
}

/// A 128-byte `siginfo_t` (same layout on x86-64 and aarch64).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SigInfo(pub [u8; SIGINFO_SIZE as usize]);

impl SigInfo {
    pub fn new(signo: u32, code: i32) -> SigInfo {
        let mut b = [0u8; SIGINFO_SIZE as usize];
        b[0..4].copy_from_slice(&signo.to_le_bytes());
        b[8..12].copy_from_slice(&code.to_le_bytes());
        SigInfo(b)
    }

    /// `si_addr` (fault signals) at offset 16.
    pub fn with_addr(mut self, addr: u64) -> SigInfo {
        self.0[16..24].copy_from_slice(&addr.to_le_bytes());
        self
    }

    pub fn signo(&self) -> u32 {
        u32::from_le_bytes([self.0[0], self.0[1], self.0[2], self.0[3]])
    }

    pub fn code(&self) -> i32 {
        i32::from_le_bytes([self.0[8], self.0[9], self.0[10], self.0[11]])
    }

    pub fn addr(&self) -> u64 {
        u64::from_le_bytes(self.0[16..24].try_into().unwrap_or([0; 8]))
    }
}

/// Trap details for `sigcontext` (`trapno`, `err`, `cr2`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Trap {
    pub trapno: u64,
    pub err: u64,
    pub cr2: u64,
}

/// Next guest 4 KiB page for an instruction fetch that truncated across a page
/// boundary (`Error::Truncated { pc }`), wrapping at 4 GiB in i386 mode.
pub const fn truncated_fetch_page(pc: u64, i386: bool) -> u64 {
    let next = pc.wrapping_add(4096) & !0xfff;
    if i386 { next & 0xffff_ffff } else { next }
}

/// A guest instruction fetch at `rip` that got no bytes, as x86 Linux
/// reports it: `nx` when a guest mapping covers `rip` without `PROT_EXEC`
/// (page present, error code P|U|I/D, `SEGV_ACCERR`), else not present
/// (U|I/D, `SEGV_MAPERR`). `si_addr` and `cr2` are `rip`. Wine reads the
/// I/D bit as `EXCEPTION_EXECUTE_FAULT`.
pub fn fetch_fault_signal(rip: u64, nx: bool) -> (SigInfo, Trap) {
    let (c, err) = if nx {
        (code::SEGV_ACCERR, 0x15)
    } else {
        (code::SEGV_MAPERR, 0x14)
    };
    (
        SigInfo::new(sig::SIGSEGV, c).with_addr(rip),
        Trap {
            trapno: trap::PF,
            err,
            cr2: rip,
        },
    )
}

/// A synchronous guest fault as a signal: `(siginfo, trap)`, or `None` for
/// stops that aren't guest faults.
pub fn fault_signal(
    reason: Reason,
    rip: u64,
    fault_addr: u64,
    mxcsr: u32,
) -> Option<(SigInfo, Trap)> {
    let t = |trapno, err, cr2| Trap { trapno, err, cr2 };
    Some(match reason {
        // The runtime can't tell unmapped from protected; user-mode page
        // faults report error code bit 2 (user).
        Reason::Access => (
            SigInfo::new(sig::SIGSEGV, code::SEGV_MAPERR).with_addr(fault_addr),
            t(trap::PF, 4, fault_addr),
        ),
        Reason::Divide => (
            SigInfo::new(sig::SIGFPE, code::FPE_INTDIV).with_addr(rip),
            t(trap::DE, 0, 0),
        ),
        Reason::Overflow => (
            SigInfo::new(sig::SIGFPE, code::FPE_INTOVF).with_addr(rip),
            t(trap::DE, 0, 0),
        ),
        Reason::InvalidOpcode => (
            SigInfo::new(sig::SIGILL, code::ILL_ILLOPN).with_addr(rip),
            t(trap::UD, 0, 0),
        ),
        // #GP: Linux sends SIGSEGV with SI_KERNEL and a zero address.
        Reason::Protection | Reason::Privileged => (
            SigInfo::new(sig::SIGSEGV, code::SI_KERNEL),
            t(trap::GP, 0, 0),
        ),
        // int3: rip already points after it, as on x86.
        Reason::Breakpoint => (
            SigInfo::new(sig::SIGTRAP, code::SI_KERNEL),
            t(trap::BP, 0, 0),
        ),
        Reason::SimdFp => (
            SigInfo::new(sig::SIGFPE, simd_fpe_code(mxcsr)).with_addr(rip),
            t(trap::XM, 0, 0),
        ),
        // #DB trap after a TF-stepped instruction or INT1: SIGTRAP TRAP_TRACE.
        Reason::SingleStep => (
            SigInfo::new(sig::SIGTRAP, code::TRAP_TRACE).with_addr(rip),
            t(trap::DB, 0, 0),
        ),
        _ => return None,
    })
}

/// `si_code` for an unmasked SSE exception (the first set, unmasked flag in
/// the order Linux's `fpu__exception_code` checks).
fn simd_fpe_code(mxcsr: u32) -> i32 {
    let hit = mxcsr & 0x3f & !((mxcsr >> 7) & 0x3f);
    match () {
        _ if hit & 0x01 != 0 => code::FPE_FLTINV,
        _ if hit & 0x02 != 0 => code::FPE_FLTINV, // denormal
        _ if hit & 0x04 != 0 => code::FPE_FLTDIV,
        _ if hit & 0x08 != 0 => code::FPE_FLTOVF,
        _ if hit & 0x10 != 0 => code::FPE_FLTUND,
        _ if hit & 0x20 != 0 => code::FPE_FLTRES,
        _ => 0,
    }
}

/// Bit for signal `s` in a 64-bit mask.
pub const fn bit(s: u32) -> u64 {
    1 << ((s - 1) & 63)
}

/// Signals no mask can block.
pub const UNBLOCKABLE: u64 = bit(sig::SIGKILL) | bit(sig::SIGSTOP);

/// Is `sp` on the alternate stack?
pub fn on_altstack(alt: &StackT, sp: u64) -> bool {
    alt.ss_flags & SS_DISABLE == 0 && sp > alt.ss_sp && sp - alt.ss_sp <= alt.ss_size
}

/// `stack_t.ss_flags` as `sigaltstack` and `uc_stack` report it.
pub fn altstack_flags(alt: &StackT, sp: u64) -> i32 {
    if alt.ss_flags & SS_DISABLE != 0 || alt.ss_size == 0 {
        SS_DISABLE
    } else if on_altstack(alt, sp) {
        SS_ONSTACK
    } else {
        0
    }
}

/// How to run one handler.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Plan {
    pub handler: u64,
    pub restorer: u64,
    /// Guest mask while the handler runs.
    pub mask: u64,
    /// Top of the alternate stack, when the frame goes there.
    pub alt_top: Option<u64>,
    /// `SA_RESETHAND`: the action reverts to `SIG_DFL` now.
    pub reset: bool,
}

/// What `setup_rt_frame` + `signal_setup_done` decide.
pub fn plan(act: &KernelSigaction, signo: u32, mask: u64, alt: &StackT, rsp: u64) -> Plan {
    let mut m = mask | act.mask;
    if act.flags & sa::SA_NODEFER == 0 {
        m |= bit(signo);
    }
    let alt_top = (act.flags & sa::SA_ONSTACK != 0
        && alt.ss_flags & SS_DISABLE == 0
        && alt.ss_size != 0
        && !on_altstack(alt, rsp))
    .then_some(alt.ss_sp + alt.ss_size);
    Plan {
        handler: act.handler,
        restorer: act.restorer,
        mask: m & !UNBLOCKABLE,
        alt_top,
        reset: act.flags & sa::SA_RESETHAND != 0,
    }
}

/// A frame ready to copy to guest memory at `sp` (the handler's `rsp`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Frame {
    pub sp: u64,
    pub fpstate: u64,
    pub bytes: Vec<u8>,
}

impl Frame {
    pub fn uc(&self) -> u64 {
        self.sp + frame::UC
    }

    pub fn info(&self) -> u64 {
        self.sp + frame::INFO
    }
}

/// Place a frame below `top` (`get_sigframe` after the red zone or the
/// alternate-stack switch): FP area 64-byte aligned, then the frame with
/// `sp + 8 ≡ 0 (mod 16)` at handler entry.
pub fn place(top: u64) -> (u64, u64) {
    let fp = (top - FPSTATE_SIZE as u64) & !63;
    let f = (((fp - frame::SIZE) + 8) & !15) - 8;
    (f, fp)
}

fn put(b: &mut [u8], off: usize, v: &[u8]) {
    b[off..off + v.len()].copy_from_slice(v);
}

fn get64(b: &[u8], off: usize) -> u64 {
    u64::from_le_bytes(b[off..off + 8].try_into().unwrap_or([0; 8]))
}

fn get32(b: &[u8], off: usize) -> u32 {
    u32::from_le_bytes(b[off..off + 4].try_into().unwrap_or([0; 4]))
}

fn get16(b: &[u8], off: usize) -> u16 {
    u16::from_le_bytes(b[off..off + 2].try_into().unwrap_or([0; 2]))
}

/// `sigcontext` offsets inside `uc` (40 + field).
const MC: usize = 40;
const MC_RIP: usize = MC + 128;
const MC_EFLAGS: usize = MC + 136;
const MC_CSGSFS: usize = MC + 144;
const MC_ERR: usize = MC + 152;
const MC_TRAPNO: usize = MC + 160;
const MC_OLDMASK: usize = MC + 168;
const MC_CR2: usize = MC + 176;
const MC_FPSTATE: usize = MC + 184;
const UC_SIGMASK: usize = 296;
/// The size `rt_sigreturn` reads back.
pub const UC_SIZE: usize = 304;

/// The FXSAVE + XSAVE image of the guest's FP state.
pub fn encode_fpstate(st: &CpuState) -> [u8; FPSTATE_SIZE] {
    let mut b = [0u8; FPSTATE_SIZE];
    put(&mut b, 0, &st.x87_fcw.to_le_bytes());
    put(&mut b, 2, &st.x87_fsw.to_le_bytes());
    // Abridged tag: one "valid" bit per physical register.
    let mut twd = 0u16;
    for i in 0..8 {
        if (st.x87_ftw >> (2 * i)) & 3 != 3 {
            twd |= 1 << i;
        }
    }
    put(&mut b, 4, &twd.to_le_bytes());
    put(&mut b, 24, &st.mxcsr.to_le_bytes());
    put(&mut b, 28, &0xffffu32.to_le_bytes()); // mxcsr_mask
    // st_space is in stack order: ST(i) = physical (TOP + i) & 7.
    let top = (st.x87_fsw >> 11) & 7;
    for i in 0..8u16 {
        let phys = ((top + i) & 7) as usize;
        let (lo, hi) = armor_core::x87::f64_to_f80(st.x87_st[phys]);
        let o = 32 + 16 * i as usize;
        put(&mut b, o, &lo.to_le_bytes());
        put(&mut b, o + 8, &hi.to_le_bytes());
    }
    for (i, x) in st.xmm.iter().enumerate() {
        put(&mut b, 160 + 16 * i, &x.to_le_bytes());
    }
    // _fpx_sw_bytes: an XSAVE area follows.
    put(&mut b, 464, &FP_XSTATE_MAGIC1.to_le_bytes());
    put(&mut b, 468, &(FPSTATE_SIZE as u32).to_le_bytes());
    put(&mut b, 472, &XFEATURES.to_le_bytes());
    put(&mut b, 480, &(XSTATE_SIZE as u32).to_le_bytes());
    // XSAVE header: xstate_bv.
    put(&mut b, 512, &XFEATURES.to_le_bytes());
    for (i, y) in st.ymm_hi.iter().enumerate() {
        put(&mut b, XSTATE_YMM + 16 * i, &y.to_le_bytes());
    }
    put(&mut b, XSTATE_SIZE, &FP_XSTATE_MAGIC2.to_le_bytes());
    b
}

/// Load FP state back. `b` holds at least the 512 legacy bytes; the YMM
/// upper halves are read only when the XSAVE magic and `xstate_bv` say so.
pub fn decode_fpstate(st: &mut CpuState, b: &[u8]) {
    if b.len() < 512 {
        return;
    }
    st.x87_fcw = get16(b, 0);
    st.x87_fsw = get16(b, 2);
    let twd = get16(b, 4);
    let mut ftw = 0u16;
    for i in 0..8 {
        if twd & (1 << i) == 0 {
            ftw |= 3 << (2 * i);
        }
    }
    st.x87_ftw = ftw;
    st.mxcsr = get32(b, 24) & 0xffff;
    let top = (st.x87_fsw >> 11) & 7;
    let rc = ((st.x87_fcw >> 10) & 3) as u8;
    for i in 0..8u16 {
        let phys = ((top + i) & 7) as usize;
        let o = 32 + 16 * i as usize;
        st.x87_st[phys] = armor_core::x87::f80_to_f64(get64(b, o), get16(b, o + 8), rc);
    }
    for i in 0..16 {
        st.xmm[i] =
            u128::from_le_bytes(b[160 + 16 * i..176 + 16 * i].try_into().unwrap_or([0; 16]));
    }
    let xsave = get32(b, 464) == FP_XSTATE_MAGIC1
        && b.len() >= FPSTATE_SIZE
        && get32(b, 480) as usize >= XSTATE_SIZE
        && get32(b, XSTATE_SIZE) == FP_XSTATE_MAGIC2;
    if xsave && get64(b, 512) & 0b100 != 0 {
        for i in 0..16 {
            let o = XSTATE_YMM + 16 * i;
            st.ymm_hi[i] = u128::from_le_bytes(b[o..o + 16].try_into().unwrap_or([0; 16]));
        }
        st.ymm_dirty();
    } else {
        st.ymm_hi = [0; 16];
    }
}

/// Inputs to [`build`] besides the CPU state.
#[derive(Clone, Copy, Debug)]
pub struct FrameSpec {
    pub signo: u32,
    pub info: SigInfo,
    pub trap: Trap,
    /// Guest mask before delivery (`uc_sigmask`, `oldmask`).
    pub oldmask: u64,
    pub altstack: StackT,
    pub plan: Plan,
}

/// Build the `rt_sigframe` for `st` (interrupted state) and return it with
/// the handler's entry state written into `st`: `rip` = handler, `rsp` =
/// frame, `rdi` = signo, `rsi` = &info, `rdx` = &uc, `rax` = 0, DF/TF
/// clear, FP state reset to its init values (as Linux does).
pub fn build(st: &mut CpuState, s: &FrameSpec) -> Frame {
    let rsp = st.gpr[reg::RSP];
    let top = s.plan.alt_top.unwrap_or(rsp - frame::RED_ZONE);
    let (f, fp) = place(top);
    let len = (fp + FPSTATE_SIZE as u64 - f) as usize;
    let mut b = vec![0u8; len];
    put(
        &mut b,
        frame::PRETCODE as usize,
        &s.plan.restorer.to_le_bytes(),
    );
    let uc = frame::UC as usize;
    put(
        &mut b,
        uc,
        &(UC_FP_XSTATE | UC_SIGCONTEXT_SS | UC_STRICT_RESTORE_SS).to_le_bytes(),
    );
    put(&mut b, uc + 16, &s.altstack.ss_sp.to_le_bytes());
    put(
        &mut b,
        uc + 24,
        &altstack_flags(&s.altstack, rsp).to_le_bytes(),
    );
    put(&mut b, uc + 32, &s.altstack.ss_size.to_le_bytes());
    for (i, &g) in GREGS_TO_GPR.iter().enumerate() {
        put(&mut b, uc + MC + 8 * i, &st.gpr[g].to_le_bytes());
    }
    put(&mut b, uc + MC_RIP, &st.rip.to_le_bytes());
    put(&mut b, uc + MC_EFLAGS, &rflags_image(st).to_le_bytes());
    // cs = 0x33, gs = fs = 0, ss = 0x2b (__USER_CS / __USER_DS).
    put(
        &mut b,
        uc + MC_CSGSFS,
        &(0x33u64 | 0x2b << 48).to_le_bytes(),
    );
    put(&mut b, uc + MC_ERR, &s.trap.err.to_le_bytes());
    put(&mut b, uc + MC_TRAPNO, &s.trap.trapno.to_le_bytes());
    put(&mut b, uc + MC_OLDMASK, &s.oldmask.to_le_bytes());
    put(&mut b, uc + MC_CR2, &s.trap.cr2.to_le_bytes());
    put(&mut b, uc + MC_FPSTATE, &fp.to_le_bytes());
    put(&mut b, uc + UC_SIGMASK, &s.oldmask.to_le_bytes());
    put(&mut b, frame::INFO as usize, &s.info.0);
    put(&mut b, (fp - f) as usize, &encode_fpstate(st));

    st.gpr[reg::RSP] = f;
    st.gpr[reg::RDI] = u64::from(s.signo);
    st.gpr[reg::RSI] = f + frame::INFO;
    st.gpr[reg::RDX] = f + frame::UC;
    st.gpr[reg::RAX] = 0;
    st.rip = s.plan.handler;
    st.df = 0;
    st.eflags_sys &= !(1 << 8); // TF
    st.reset_x87();
    st.mxcsr = 0x1f80;
    st.xmm = [0; 16];
    st.ymm_hi = [0; 16];
    Frame {
        sp: f,
        fpstate: fp,
        bytes: b,
    }
}

/// What `rt_sigreturn` found in the frame.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Restored {
    pub mask: u64,
    pub altstack: StackT,
    /// Guest address of the FP area to load (0: none).
    pub fpstate: u64,
}

/// Restore GPRs, RIP and the writable RFLAGS bits from a `ucontext` (the
/// frame's `uc`, at the guest `rsp` when `rt_sigreturn` runs).
pub fn restore(st: &mut CpuState, uc: &[u8; UC_SIZE]) -> Restored {
    for (i, &g) in GREGS_TO_GPR.iter().enumerate() {
        st.gpr[g] = get64(uc, MC + 8 * i);
    }
    st.rip = get64(uc, MC_RIP);
    // Linux restores AC and TF of the system bits (FIX_EFLAGS); NT/ID stay.
    crate::abi::x86_64::set_rflags(st, get64(uc, MC_EFLAGS), (1 << 8) | (1 << 18));
    Restored {
        mask: get64(uc, UC_SIGMASK) & !UNBLOCKABLE,
        altstack: StackT {
            ss_sp: get64(uc, 16),
            ss_flags: get32(uc, 24) as i32,
            __pad: 0,
            ss_size: get64(uc, 32),
        },
        fpstate: get64(uc, MC_FPSTATE),
    }
}

/// i386 `struct rt_sigframe_ia32` offsets (`arch/x86/include/asm/sigframe.h`):
/// `pretcode`, `sig`, `pinfo`, `puc`, compat `siginfo` (128), `ucontext_ia32`
/// (116: flags, link, `stack_t` 12, `sigcontext_32` 88, mask 8), `retcode`.
pub mod frame32 {
    pub const PRETCODE: u64 = 0;
    pub const SIG: u64 = 4;
    pub const PINFO: u64 = 8;
    pub const PUC: u64 = 12;
    pub const INFO: u64 = 16;
    pub const UC: u64 = 144;
    pub const UC_SIZE: usize = 116;
    pub const RETCODE: u64 = 260;
    pub const SIZE: u64 = 268;
    /// `mov $__NR_rt_sigreturn, %eax; int $0x80` (+ a pad byte).
    pub const RETCODE_BYTES: [u8; 8] = [0xb8, 0xad, 0, 0, 0, 0xcd, 0x80, 0];
}

/// `sigcontext_32` offsets inside `ucontext_ia32` (mcontext at +20).
mod sc32 {
    pub const MC: usize = 20;
    pub const GS: usize = MC;
    pub const FS: usize = MC + 4;
    pub const ES: usize = MC + 8;
    pub const DS: usize = MC + 12;
    pub const EDI: usize = MC + 16;
    pub const ESI: usize = MC + 20;
    pub const EBP: usize = MC + 24;
    pub const ESP: usize = MC + 28;
    pub const EBX: usize = MC + 32;
    pub const EDX: usize = MC + 36;
    pub const ECX: usize = MC + 40;
    pub const EAX: usize = MC + 44;
    pub const TRAPNO: usize = MC + 48;
    pub const ERR: usize = MC + 52;
    pub const EIP: usize = MC + 56;
    pub const CS: usize = MC + 60;
    pub const EFLAGS: usize = MC + 64;
    pub const ESP_AT_SIGNAL: usize = MC + 68;
    pub const SS: usize = MC + 72;
    pub const FPSTATE: usize = MC + 76;
    pub const OLDMASK: usize = MC + 80;
    pub const CR2: usize = MC + 84;
    pub const SIGMASK: usize = 108;
}

/// A 64-bit `siginfo_t` as an i386 guest reads it (`compat_siginfo`: the
/// union starts at 12, pointers and `clock_t` are 32-bit).
pub fn siginfo_to_compat(i: &SigInfo) -> [u8; 128] {
    let s = &i.0;
    let mut c = [0u8; 128];
    c[..12].copy_from_slice(&s[..12]);
    let signo = i.signo();
    let code = i.code();
    let w = |c: &mut [u8; 128], to: usize, from: usize| {
        c[to..to + 4].copy_from_slice(&s[from..from + 4])
    };
    match signo {
        // Kernel-generated faults: si_addr (+ si_addr_lsb etc. dropped).
        // (ptrace stop codes, `SIGTRAP | 0x80` or `| event << 8`, have
        // the kill layout.)
        sig::SIGSEGV | sig::SIGBUS | sig::SIGILL | sig::SIGFPE | sig::SIGTRAP
            if code > 0 && code < 0x80 =>
        {
            w(&mut c, 12, 16)
        }
        // Seccomp / Syscall User Dispatch: call_addr, syscall, arch.
        sig::SIGSYS if code == 1 || code == SYS_USER_DISPATCH => {
            w(&mut c, 12, 16);
            w(&mut c, 16, 24);
            w(&mut c, 20, 28);
        }
        // Child status: pid, uid, status, utime, stime.
        sig::SIGCHLD if code > 0 => {
            w(&mut c, 12, 16);
            w(&mut c, 16, 20);
            w(&mut c, 20, 24);
            w(&mut c, 24, 32);
            w(&mut c, 28, 40);
        }
        // kill/tkill/sigqueue/timers: pid|tid, uid|overrun, sigval.
        _ => {
            w(&mut c, 12, 16);
            w(&mut c, 16, 20);
            w(&mut c, 20, 24);
        }
    }
    c
}

/// Where the i386 frame goes below `top` (no red zone on i386): `esp + 4`
/// 16-byte aligned at handler entry, as after a `call`.
pub fn place32(top: u64) -> u64 {
    (((top - frame32::SIZE) + 4) & !15) - 4
}

/// i386 `struct _fpstate_32` with FXSR: the FSAVE image (`fregs_state`,
/// 112 bytes: cw, sw, full tag, ip/cs/data pointers, ST(0..7) as 10-byte
/// values, status, magic 0 = FXSR data follows) then the 512-byte FXSAVE
/// image (`arch/x86/include/uapi/asm/sigcontext.h`).
pub const FPSTATE32_SIZE: usize = 112 + 512;
const FSAVE_MAGIC: usize = 110;
const X86_FXSR_MAGIC: u16 = 0;

/// The full x87 tag of one register value (`twd_fxsr_to_i387`): 0 valid,
/// 1 zero, 2 special (NaN, infinity, denormal, unnormal).
fn x87_tag(lo: u64, hi: u16) -> u16 {
    let exp = hi & 0x7fff;
    if exp == 0x7fff {
        2
    } else if exp == 0 {
        if lo == 0 { 1 } else { 2 }
    } else if lo >> 63 == 0 {
        2
    } else {
        0
    }
}

/// The i386 signal-frame FP area of `st` (x87, MXCSR, XMM0–7).
pub fn encode_fpstate32(st: &CpuState) -> [u8; FPSTATE32_SIZE] {
    let mut b = [0u8; FPSTATE32_SIZE];
    let fx = encode_fpstate(st);
    b[112..].copy_from_slice(&fx[..512]);
    // XMM8–15 and the XSAVE software bytes don't exist for i386.
    b[112 + 160 + 128..112 + 512].fill(0);
    let top = (st.x87_fsw >> 11) & 7;
    let mut tag = 0u32;
    for i in 0..8u16 {
        // ST(i) is physical register (TOP + i) & 7.
        let phys = (top + i) & 7;
        let o = 112 + 32 + 16 * i as usize;
        let (lo, hi) = (get64(&b, o), get16(&b, o + 8));
        let t = if (st.x87_ftw >> (2 * phys)) & 3 == 3 {
            3
        } else {
            x87_tag(lo, hi)
        };
        tag |= u32::from(t) << (2 * phys);
        let s = 28 + 10 * i as usize;
        b.copy_within(o..o + 10, s);
    }
    put(
        &mut b,
        0,
        &(0xffff_0000 | u32::from(st.x87_fcw)).to_le_bytes(),
    );
    put(
        &mut b,
        4,
        &(0xffff_0000 | u32::from(st.x87_fsw)).to_le_bytes(),
    );
    put(&mut b, 8, &(0xffff_0000 | tag).to_le_bytes());
    put(&mut b, 108, &st.x87_fsw.to_le_bytes());
    put(&mut b, FSAVE_MAGIC, &X86_FXSR_MAGIC.to_le_bytes());
    b
}

/// Load an i386 signal-frame FP area: the FXSAVE part, then the FSAVE
/// header's control/status/tag words and registers on top (a handler that
/// edits the FSAVE view wins, as `convert_to_fxsr` does). XMM8–15 and the
/// YMM upper halves are not part of an i386 context and stay as they are.
pub fn decode_fpstate32(st: &mut CpuState, b: &[u8]) {
    if b.len() < 112 {
        return;
    }
    let (xmm_hi, ymm) = (st.xmm, st.ymm_hi);
    if b.len() >= FPSTATE32_SIZE && get16(b, FSAVE_MAGIC) == X86_FXSR_MAGIC {
        decode_fpstate(st, &b[112..FPSTATE32_SIZE]);
        st.xmm[8..].copy_from_slice(&xmm_hi[8..]);
        st.ymm_hi = ymm;
        st.ymm_dirty();
    }
    st.x87_fcw = get16(b, 0);
    st.x87_fsw = get16(b, 4);
    let tag = get16(b, 8);
    let mut ftw = 0u16;
    for i in 0..8 {
        if (tag >> (2 * i)) & 3 == 3 {
            ftw |= 3 << (2 * i);
        }
    }
    st.x87_ftw = ftw;
    let top = (st.x87_fsw >> 11) & 7;
    let rc = ((st.x87_fcw >> 10) & 3) as u8;
    for i in 0..8u16 {
        let phys = ((top + i) & 7) as usize;
        let s = 28 + 10 * i as usize;
        st.x87_st[phys] = armor_core::x87::f80_to_f64(get64(b, s), get16(b, s + 8), rc);
    }
}

/// Inputs to [`build32`].
#[derive(Clone, Copy, Debug)]
pub struct FrameSpec32 {
    pub signo: u32,
    pub info: SigInfo,
    pub trap: Trap,
    pub oldmask: u64,
    pub altstack: StackT,
    pub plan: Plan,
    /// The thread's `%gs` selector (glibc's TLS), saved and restored.
    pub gs: u16,
    /// The guest vDSO's `__kernel_rt_sigreturn` (0: no vDSO): the return
    /// address without `SA_RESTORER`, as Linux sets it.
    pub vdso_rt_sigreturn: u64,
}

/// Build an i386 `rt_sigframe` for `st` (a `Mode::X86` state: ESP in
/// `gpr[X86_ESP]`, `gpr[4]` is the host stack and stays untouched) and
/// switch `st` to the handler: EIP = handler, ESP = frame, `eax` = signo,
/// `edx` = &info, `ecx` = &uc. The FP area (`_fpstate_32`, FXSAVE part
/// 64-byte aligned) sits above the frame, as `get_sigframe` places it; the
/// handler starts with the FPU in its init state.
pub fn build32(st: &mut CpuState, s: &FrameSpec32) -> Frame {
    use armor_core::state::X86_ESP;
    let esp = u64::from(st.esp());
    let top = s.plan.alt_top.unwrap_or(esp);
    let fx = (top - 512) & !63;
    let fp = fx - 112;
    let f = place32(fp);
    let mut b = vec![0u8; (fp + FPSTATE32_SIZE as u64 - f) as usize];
    b[(fp - f) as usize..].copy_from_slice(&encode_fpstate32(st));
    let p32 =
        |b: &mut Vec<u8>, o: usize, v: u64| b[o..o + 4].copy_from_slice(&(v as u32).to_le_bytes());
    // The stack `retcode` (kept for debuggers, as Linux does) is the last
    // resort: the stack is not executable (guest NX).
    let pretcode = if s.plan.restorer != 0 {
        s.plan.restorer
    } else if s.vdso_rt_sigreturn != 0 {
        s.vdso_rt_sigreturn
    } else {
        f + frame32::RETCODE
    };
    p32(&mut b, frame32::PRETCODE as usize, pretcode);
    p32(&mut b, frame32::SIG as usize, u64::from(s.signo));
    p32(&mut b, frame32::PINFO as usize, f + frame32::INFO);
    p32(&mut b, frame32::PUC as usize, f + frame32::UC);
    b[frame32::INFO as usize..frame32::INFO as usize + 128]
        .copy_from_slice(&siginfo_to_compat(&s.info));
    let uc = frame32::UC as usize;
    p32(&mut b, uc + 8, s.altstack.ss_sp);
    b[uc + 12..uc + 16].copy_from_slice(&altstack_flags(&s.altstack, esp).to_le_bytes());
    p32(&mut b, uc + 16, s.altstack.ss_size);
    p32(&mut b, uc + sc32::GS, u64::from(s.gs));
    p32(&mut b, uc + sc32::ES, 0x2b);
    p32(&mut b, uc + sc32::DS, 0x2b);
    for (off, v) in [
        (sc32::EDI, st.gpr[reg::RDI]),
        (sc32::ESI, st.gpr[reg::RSI]),
        (sc32::EBP, st.gpr[reg::RBP]),
        (sc32::ESP, esp),
        (sc32::EBX, st.gpr[reg::RBX]),
        (sc32::EDX, st.gpr[reg::RDX]),
        (sc32::ECX, st.gpr[reg::RCX]),
        (sc32::EAX, st.gpr[reg::RAX]),
        (sc32::TRAPNO, s.trap.trapno),
        (sc32::ERR, s.trap.err),
        (sc32::EIP, st.rip),
        (sc32::CS, 0x23),
        (sc32::EFLAGS, rflags_image(st)),
        (sc32::ESP_AT_SIGNAL, esp),
        (sc32::SS, 0x2b),
        (sc32::FPSTATE, fp),
        (sc32::OLDMASK, s.oldmask),
        (sc32::CR2, s.trap.cr2),
    ] {
        p32(&mut b, uc + off, v);
    }
    let _ = sc32::FS;
    b[uc + sc32::SIGMASK..uc + sc32::SIGMASK + 8].copy_from_slice(&s.oldmask.to_le_bytes());
    b[frame32::RETCODE as usize..frame32::RETCODE as usize + 8]
        .copy_from_slice(&frame32::RETCODE_BYTES);

    st.gpr[X86_ESP] = f;
    st.gpr[reg::RAX] = u64::from(s.signo);
    st.gpr[reg::RDX] = f + frame32::INFO;
    st.gpr[reg::RCX] = f + frame32::UC;
    st.rip = s.plan.handler & 0xffff_ffff;
    st.df = 0;
    st.eflags_sys &= !(1 << 8);
    st.reset_x87();
    st.mxcsr = 0x1f80;
    st.xmm = [0; 16];
    st.ymm_hi = [0; 16];
    Frame {
        sp: f,
        fpstate: fp,
        bytes: b,
    }
}

/// `rt_sigreturn` (i386): restore from the `ucontext_ia32` at
/// `frame + 144`, where `frame = esp - 4` (the handler's `ret` popped
/// `pretcode`). Returns what [`restore`] does plus the saved `%gs`.
pub fn restore32(st: &mut CpuState, uc: &[u8; frame32::UC_SIZE]) -> (Restored, u16) {
    use armor_core::state::X86_ESP;
    let g = |o: usize| u64::from(get32(uc, o));
    st.gpr[reg::RDI] = g(sc32::EDI);
    st.gpr[reg::RSI] = g(sc32::ESI);
    st.gpr[reg::RBP] = g(sc32::EBP);
    st.gpr[X86_ESP] = g(sc32::ESP);
    st.gpr[reg::RBX] = g(sc32::EBX);
    st.gpr[reg::RDX] = g(sc32::EDX);
    st.gpr[reg::RCX] = g(sc32::ECX);
    st.gpr[reg::RAX] = g(sc32::EAX);
    st.rip = g(sc32::EIP);
    crate::abi::x86_64::set_rflags(st, g(sc32::EFLAGS), (1 << 8) | (1 << 18));
    let r = Restored {
        mask: get64(uc, sc32::SIGMASK) & !UNBLOCKABLE,
        altstack: StackT {
            ss_sp: g(8),
            ss_flags: get32(uc, 12) as i32,
            __pad: 0,
            ss_size: g(16),
        },
        fpstate: g(sc32::FPSTATE),
    };
    (r, get32(uc, sc32::GS) as u16)
}

/// `AUDIT_ARCH_X86_64` / `AUDIT_ARCH_I386` (`si_arch` of `SIGSYS`).
pub const AUDIT_ARCH_X86_64: u32 = 0xc000_003e;
pub const AUDIT_ARCH_I386: u32 = 0x4000_0003;
/// `si_code` of a Syscall User Dispatch `SIGSYS`.
pub const SYS_USER_DISPATCH: i32 = 2;
/// `PR_SET_SYSCALL_USER_DISPATCH` modes and selector values.
pub const PR_SYS_DISPATCH_OFF: u64 = 0;
pub const PR_SYS_DISPATCH_ON: u64 = 1;
pub const SYSCALL_DISPATCH_FILTER_ALLOW: u8 = 0;
pub const SYSCALL_DISPATCH_FILTER_BLOCK: u8 = 1;

/// One thread's Syscall User Dispatch (`prctl(PR_SET_SYSCALL_USER_DISPATCH)`,
/// `kernel/entry/syscall_user_dispatch.c`). Wine/Proton turn it on so a
/// Windows program's raw `syscall` instructions trap into Wine as `SIGSYS`
/// while Wine's own (unix-side) syscalls run normally: Wine flips the
/// selector byte when it crosses between the two.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Sud {
    pub on: bool,
    /// Syscalls whose return address lies in `[offset, offset + len)` always run.
    pub offset: u64,
    pub len: u64,
    /// Guest address of the selector byte (0: always block).
    pub selector: u64,
    /// The last syscall was dispatched: the next one (the handler's
    /// `rt_sigreturn`) runs regardless.
    pub on_dispatch: bool,
}

/// What a syscall does under SUD.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SudAction {
    Run,
    /// Don't run it: `rax` = the number again, deliver `SIGSYS`.
    Sigsys,
    /// The process dies of this signal (bad selector byte or address).
    Die(u32),
}

impl Sud {
    /// `prctl(PR_SET_SYSCALL_USER_DISPATCH, mode, offset, len, selector)`.
    pub fn set(&mut self, mode: u64, offset: u64, len: u64, selector: u64) -> Result<(), i64> {
        use crate::abi::errno::EINVAL;
        match mode {
            PR_SYS_DISPATCH_OFF => {
                if offset != 0 || len != 0 || selector != 0 {
                    return Err(EINVAL);
                }
                *self = Sud::default();
            }
            PR_SYS_DISPATCH_ON => {
                if offset != 0 && offset.checked_add(len).is_none_or(|e| e <= offset) {
                    return Err(EINVAL);
                }
                *self = Sud {
                    on: true,
                    offset,
                    len,
                    selector,
                    on_dispatch: false,
                };
            }
            _ => return Err(EINVAL),
        }
        Ok(())
    }

    /// Decide for a syscall whose return address is `next_rip`;
    /// `read_selector` reads the selector byte (`None` on a fault).
    pub fn decide(
        &mut self,
        next_rip: u64,
        read_selector: impl FnOnce(u64) -> Option<u8>,
    ) -> SudAction {
        if !self.on {
            return SudAction::Run;
        }
        if self.on_dispatch {
            self.on_dispatch = false;
            return SudAction::Run;
        }
        if next_rip.wrapping_sub(self.offset) < self.len {
            return SudAction::Run;
        }
        if self.selector != 0 {
            match read_selector(self.selector) {
                None => return SudAction::Die(sig::SIGSEGV),
                Some(SYSCALL_DISPATCH_FILTER_ALLOW) => return SudAction::Run,
                Some(SYSCALL_DISPATCH_FILTER_BLOCK) => {}
                Some(_) => return SudAction::Die(sig::SIGSYS),
            }
        }
        self.on_dispatch = true;
        SudAction::Sigsys
    }
}

/// The `SIGSYS` siginfo of a dispatched syscall: `si_call_addr` (offset 16)
/// = the return address, `si_syscall` (24) = the number, `si_arch` (28).
pub fn sud_siginfo(next_rip: u64, nr: u64, arch: u32) -> SigInfo {
    sigsys_info(SYS_USER_DISPATCH, 0, next_rip, nr, arch)
}

/// `SIGSYS` from a seccomp `RET_TRAP`: `si_code` `SYS_SECCOMP` (1),
/// `si_errno` = the action's data (`seccomp_send_sigsys`).
pub fn seccomp_siginfo(next_rip: u64, nr: u64, arch: u32, data: u32) -> SigInfo {
    sigsys_info(SYS_SECCOMP, data as i32, next_rip, nr, arch)
}

/// `si_code` of a seccomp `SIGSYS`.
pub const SYS_SECCOMP: i32 = 1;

fn sigsys_info(code: i32, errno: i32, next_rip: u64, nr: u64, arch: u32) -> SigInfo {
    let mut i = SigInfo::new(sig::SIGSYS, code).with_addr(next_rip);
    // si_errno sits at 4 (si_signo, si_errno, si_code).
    i.0[4..8].copy_from_slice(&errno.to_le_bytes());
    i.0[24..28].copy_from_slice(&(nr as i32).to_le_bytes());
    i.0[28..32].copy_from_slice(&arch.to_le_bytes());
    i
}

/// One thing Armor's host `SIGSEGV`/`SIGBUS` handler (`linux/fault.rs`) can
/// do with a fault.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HostFaultStep {
    /// A write to a page the SMC tracker holds read-only: give it back.
    Smc,
    /// An LSE2 alignment fault on an atomic or acquire/release access:
    /// finish it in software.
    Unaligned,
    /// A guest fault in translated code: exact state, `Reason::Access`.
    RecoveryStub,
    /// Not Armor's: the default action.
    Default,
}

/// The order the host handler tries, by signal and where the PC is.
/// `SIGBUS` is an alignment fault, never a protection one, so it must not
/// reach the SMC step: a page can be both SMC-held and the target of a
/// misaligned atomic, and "resolving" it there left the same atomic
/// faulting forever (5c live: `wineboot.exe` spun at 100 % CPU).
pub fn host_fault_steps(is_sigbus: bool, in_code_cache: bool) -> &'static [HostFaultStep] {
    use HostFaultStep::*;
    match (is_sigbus, in_code_cache) {
        (false, true) => &[Smc, RecoveryStub],
        (false, false) => &[Smc, Default],
        (true, true) => &[Unaligned, RecoveryStub],
        (true, false) => &[Default],
    }
}

/// Syscalls Linux never restarts after a handler, even with `SA_RESTART`
/// (`-EINTR` regardless: `man 7 signal`, "Interruption of system calls").
pub fn restartable(nr: u64) -> bool {
    use crate::abi::x86_64::nr::*;
    !matches!(
        nr,
        POLL | PPOLL
            | SELECT
            | PSELECT6
            | EPOLL_WAIT
            | EPOLL_PWAIT
            | EPOLL_PWAIT2
            | NANOSLEEP
            | CLOCK_NANOSLEEP
            | PAUSE
            | RT_SIGSUSPEND
            | RT_SIGTIMEDWAIT
            | IO_URING_ENTER
            | SEMOP
            | MSGSND
            | MSGRCV
    )
}

/// Default action of a signal with `SIG_DFL` (`man 7 signal`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Default {
    Terminate,
    Ignore,
    Stop,
    Continue,
}

pub fn default_action(signo: u32) -> Default {
    match signo {
        sig::SIGCHLD | 23 /* SIGURG */ | 28 /* SIGWINCH */ => Default::Ignore,
        sig::SIGSTOP | 20 | 21 | 22 => Default::Stop,
        sig::SIGCONT => Default::Continue,
        _ => Default::Terminate,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::abi::x86_64::rflags;
    use armor_core::state::X87_FTW_EMPTY;

    fn state() -> CpuState {
        let mut st = CpuState::default();
        for (i, g) in st.gpr.iter_mut().enumerate() {
            *g = 0x1111_0000 + i as u64;
        }
        st.gpr[reg::RSP] = 0x7fff_ffff_e008;
        st.rip = 0x40_1234;
        st.nzcv = (1 << 30) | (1 << 29); // ZF, CF
        st.pf = 0; // PF set
        st.af = 0x10;
        st.df = 1;
        st.mxcsr = 0x1f80 | 0x20;
        st.reset_x87();
        st.x87_fsw = 6 << 11; // TOP = 6
        st.x87_st[6] = 1.5f64.to_bits();
        st.x87_st[7] = (-2.25f64).to_bits();
        st.x87_ftw = X87_FTW_EMPTY & !(3 << 12) & !(3 << 14); // 6, 7 valid
        for i in 0..16 {
            st.xmm[i] = 0x0123_4567_89ab_cdef_0000_0000_0000_0000 | i as u128;
            st.ymm_hi[i] = 0xfeed_0000 + i as u128;
            st.ymm_dirty();
        }
        st
    }

    fn spec(plan: Plan) -> FrameSpec {
        FrameSpec {
            signo: sig::SIGUSR1,
            info: SigInfo::new(sig::SIGUSR1, code::SI_USER),
            trap: Trap::default(),
            oldmask: bit(sig::SIGUSR2),
            altstack: StackT {
                ss_flags: SS_DISABLE,
                ..StackT::default()
            },
            plan,
        }
    }

    fn basic_plan() -> Plan {
        plan(
            &KernelSigaction {
                handler: 0x40_2000,
                flags: sa::SA_SIGINFO | sa::SA_RESTORER,
                restorer: 0x40_3000,
                mask: bit(sig::SIGALRM),
            },
            sig::SIGUSR1,
            bit(sig::SIGUSR2),
            &StackT {
                ss_flags: SS_DISABLE,
                ..StackT::default()
            },
            0x7fff_ffff_e008,
        )
    }

    #[test]
    fn plan_masks_and_flags() {
        let p = basic_plan();
        assert_eq!(
            p.mask,
            bit(sig::SIGUSR2) | bit(sig::SIGALRM) | bit(sig::SIGUSR1)
        );
        assert_eq!(p.alt_top, None);
        assert!(!p.reset);
        let nodefer = plan(
            &KernelSigaction {
                handler: 1,
                flags: sa::SA_NODEFER | sa::SA_RESETHAND,
                restorer: 0,
                mask: bit(sig::SIGKILL),
            },
            sig::SIGINT,
            0,
            &StackT::default(),
            0,
        );
        assert_eq!(nodefer.mask, 0, "no self-block, SIGKILL never blockable");
        assert!(nodefer.reset);
    }

    #[test]
    fn altstack_switch_only_when_enabled_and_not_on_it() {
        let alt = StackT {
            ss_sp: 0x10_0000,
            ss_flags: 0,
            __pad: 0,
            ss_size: 0x4000,
        };
        let act = KernelSigaction {
            handler: 1,
            flags: sa::SA_ONSTACK,
            restorer: 0,
            mask: 0,
        };
        assert_eq!(
            plan(&act, 11, 0, &alt, 0x7fff_0000).alt_top,
            Some(0x10_4000)
        );
        // Already on it (nested): stay.
        assert_eq!(plan(&act, 11, 0, &alt, 0x10_2000).alt_top, None);
        assert_eq!(altstack_flags(&alt, 0x10_2000), SS_ONSTACK);
        assert_eq!(altstack_flags(&alt, 0x7fff_0000), 0);
        let off = StackT {
            ss_flags: SS_DISABLE,
            ..alt
        };
        assert_eq!(plan(&act, 11, 0, &off, 0x7fff_0000).alt_top, None);
        assert_eq!(altstack_flags(&off, 0), SS_DISABLE);
        // Frame on the alternate stack lands inside it.
        let mut st = state();
        st.gpr[reg::RSP] = 0x7fff_0000;
        let p = plan(&act, 11, 0, &alt, 0x7fff_0000);
        let fr = build(
            &mut st,
            &FrameSpec {
                plan: p,
                altstack: alt,
                ..spec(p)
            },
        );
        assert!(fr.sp > 0x10_0000 && fr.sp + fr.bytes.len() as u64 <= 0x10_4000);
    }

    #[test]
    fn frame_layout_and_handler_entry() {
        let mut st = state();
        let before = st;
        let fr = build(&mut st, &spec(basic_plan()));
        assert_eq!((fr.sp + 8) % 16, 0);
        assert_eq!(fr.fpstate % 64, 0);
        assert!(
            fr.fpstate + FPSTATE_SIZE as u64 <= 0x7fff_ffff_e008 - 128,
            "below the red zone"
        );
        assert_eq!(get64(&fr.bytes, 0), 0x40_3000, "pretcode = sa_restorer");
        assert_eq!(st.rip, 0x40_2000);
        assert_eq!(st.gpr[reg::RSP], fr.sp);
        assert_eq!(st.gpr[reg::RDI], u64::from(sig::SIGUSR1));
        assert_eq!(st.gpr[reg::RSI], fr.sp + 312);
        assert_eq!(st.gpr[reg::RDX], fr.sp + 8);
        assert_eq!((st.df, st.mxcsr, st.xmm[3]), (0, 0x1f80, 0));
        let uc = 8;
        assert_eq!(get64(&fr.bytes, uc + MC_RIP), before.rip);
        assert_eq!(
            get64(&fr.bytes, uc + MC + 15 * 8),
            before.gpr[reg::RSP],
            "REG_RSP"
        );
        assert_eq!(
            get64(&fr.bytes, uc + MC + 13 * 8),
            before.gpr[reg::RAX],
            "REG_RAX"
        );
        assert_eq!(get64(&fr.bytes, uc + MC), before.gpr[8], "REG_R8");
        let fl = get64(&fr.bytes, uc + MC_EFLAGS);
        assert_eq!(
            fl & (rflags::ZF | rflags::CF | rflags::PF | rflags::AF | rflags::DF),
            rflags::ZF | rflags::CF | rflags::PF | rflags::AF | rflags::DF
        );
        assert_eq!(get64(&fr.bytes, uc + MC_FPSTATE), fr.fpstate);
        assert_eq!(get64(&fr.bytes, uc + UC_SIGMASK), bit(sig::SIGUSR2));
        assert_eq!(get32(&fr.bytes, 312), sig::SIGUSR1);
        let fp = (fr.fpstate - fr.sp) as usize;
        assert_eq!(get32(&fr.bytes, fp + 464), FP_XSTATE_MAGIC1);
        assert_eq!(get32(&fr.bytes, fp + XSTATE_SIZE), FP_XSTATE_MAGIC2);
        assert_eq!(
            get32(&fr.bytes, fp + 24),
            0x1f80 | 0x20,
            "guest MXCSR saved"
        );
    }

    #[test]
    fn rt_sigreturn_round_trip_restores_everything() {
        let orig = state();
        let mut st = orig;
        let fr = build(&mut st, &spec(basic_plan()));
        // The handler scribbles on registers, then returns through the restorer.
        st.gpr = [0xdead; 16];
        st.nzcv = 0;
        st.pf = 1;
        st.af = 0;
        st.df = 0;
        st.xmm = [7; 16];
        let mut uc = [0u8; UC_SIZE];
        uc.copy_from_slice(&fr.bytes[8..8 + UC_SIZE]);
        let r = restore(&mut st, &uc);
        assert_eq!(r.fpstate, fr.fpstate);
        let fp = (fr.fpstate - fr.sp) as usize;
        decode_fpstate(&mut st, &fr.bytes[fp..fp + FPSTATE_SIZE]);
        assert_eq!(st.gpr, orig.gpr);
        assert_eq!(st.rip, orig.rip);
        assert_eq!(rflags_image(&st), rflags_image(&orig));
        assert_eq!(st.xmm, orig.xmm);
        assert_eq!(st.ymm_hi, orig.ymm_hi);
        assert_eq!(st.mxcsr, orig.mxcsr);
        assert_eq!(
            (st.x87_fcw, st.x87_fsw, st.x87_ftw),
            (orig.x87_fcw, orig.x87_fsw, orig.x87_ftw)
        );
        assert_eq!(st.x87_st[6], orig.x87_st[6]);
        assert_eq!(st.x87_st[7], orig.x87_st[7]);
        assert_eq!(r.mask, bit(sig::SIGUSR2));
        assert_eq!(r.altstack.ss_flags, SS_DISABLE);
    }

    #[test]
    fn handler_edits_to_the_ucontext_take_effect() {
        // A SIGSEGV handler skipping the faulting instruction edits REG_RIP.
        let mut st = state();
        let fr = build(&mut st, &spec(basic_plan()));
        let mut uc = [0u8; UC_SIZE];
        uc.copy_from_slice(&fr.bytes[8..8 + UC_SIZE]);
        uc[MC_RIP..MC_RIP + 8].copy_from_slice(&0x40_1240u64.to_le_bytes());
        uc[MC + 13 * 8..MC + 14 * 8].copy_from_slice(&42u64.to_le_bytes());
        let r = restore(&mut st, &uc);
        assert_eq!((st.rip, st.gpr[reg::RAX]), (0x40_1240, 42));
        // A legacy-only FP area (no XSAVE magic) clears the YMM halves.
        let mut fx = encode_fpstate(&state());
        fx[464..468].copy_from_slice(&0u32.to_le_bytes());
        decode_fpstate(&mut st, &fx[..512]);
        assert_eq!(st.ymm_hi, [0; 16]);
        assert_eq!(r.mask, bit(sig::SIGUSR2));
    }

    #[test]
    fn fetch_faults_report_nx_like_x86() {
        let (i, t) = fetch_fault_signal(0x7f00_1000, true);
        assert_eq!(
            (i.signo(), i.code(), i.addr()),
            (sig::SIGSEGV, code::SEGV_ACCERR, 0x7f00_1000)
        );
        assert_eq!((t.trapno, t.err, t.cr2), (trap::PF, 0x15, 0x7f00_1000));
        let (i, t) = fetch_fault_signal(0xdead_0000, false);
        assert_eq!((i.code(), i.addr()), (code::SEGV_MAPERR, 0xdead_0000));
        assert_eq!(t.err, 0x14);
    }

    #[test]
    fn faults_map_to_linux_signals() {
        let (i, t) = fault_signal(Reason::Access, 0x401000, 0xdead_0000, 0x1f80).unwrap();
        assert_eq!(
            (i.signo(), i.code(), i.addr()),
            (sig::SIGSEGV, code::SEGV_MAPERR, 0xdead_0000)
        );
        assert_eq!((t.trapno, t.cr2), (trap::PF, 0xdead_0000));
        let (i, _) = fault_signal(Reason::Divide, 0x401000, 0, 0x1f80).unwrap();
        assert_eq!(
            (i.signo(), i.code(), i.addr()),
            (sig::SIGFPE, code::FPE_INTDIV, 0x401000)
        );
        assert_eq!(
            fault_signal(Reason::InvalidOpcode, 1, 0, 0)
                .unwrap()
                .0
                .signo(),
            sig::SIGILL
        );
        let (i, t) = fault_signal(Reason::Protection, 1, 0, 0).unwrap();
        assert_eq!(
            (i.signo(), i.code(), t.trapno),
            (sig::SIGSEGV, code::SI_KERNEL, trap::GP)
        );
        assert_eq!(
            fault_signal(Reason::Breakpoint, 1, 0, 0).unwrap().0.signo(),
            sig::SIGTRAP
        );
        // Unmasked divide-by-zero (ZE flag set, ZM clear).
        let (i, _) = fault_signal(Reason::SimdFp, 1, 0, 0x1f80 & !(1 << 9) | 0x4).unwrap();
        assert_eq!(i.code(), code::FPE_FLTDIV);
        assert!(fault_signal(Reason::Timeout, 1, 0, 0).is_none());
        assert!(fault_signal(Reason::Syscall, 1, 0, 0).is_none());
    }

    #[test]
    fn sigbus_never_takes_the_smc_step() {
        use HostFaultStep::*;
        assert_eq!(host_fault_steps(true, true), &[Unaligned, RecoveryStub]);
        assert!(!host_fault_steps(true, false).contains(&Smc));
        assert_eq!(host_fault_steps(false, true)[0], Smc);
        assert_eq!(host_fault_steps(false, false), &[Smc, Default]);
    }

    #[test]
    fn i386_fpstate_round_trip() {
        use armor_core::state::X86_ESP;
        let mut st = CpuState::default();
        st.gpr[X86_ESP] = 0xffbf_e01c;
        st.reset_x87();
        st.x87_fsw = 6 << 11; // TOP = 6: ST(0) = phys 6, ST(1) = phys 7
        st.x87_st[6] = 1.5f64.to_bits();
        st.x87_st[7] = 0f64.to_bits();
        st.x87_ftw = X87_FTW_EMPTY & !(3 << 12) & !(3 << 14);
        st.mxcsr = 0x7f80;
        for (i, x) in st.xmm.iter_mut().enumerate() {
            *x = 0x1111_u128 * (i as u128 + 1);
        }
        let orig = st;
        let act = KernelSigaction {
            handler: 0x0804_a000,
            flags: sa::SA_SIGINFO,
            restorer: 0,
            mask: 0,
        };
        let no_alt = StackT {
            ss_flags: SS_DISABLE,
            ..StackT::default()
        };
        let p = plan(&act, sig::SIGUSR1, 0, &no_alt, 0xffbf_e01c);
        let fr = build32(
            &mut st,
            &FrameSpec32 {
                signo: sig::SIGUSR1,
                info: SigInfo::new(sig::SIGUSR1, -6),
                trap: Trap::default(),
                oldmask: 0,
                altstack: no_alt,
                plan: p,
                gs: 0x63,
                vdso_rt_sigreturn: 0,
            },
        );
        // FXSAVE part 64-byte aligned, all of it below the old esp.
        assert_eq!((fr.fpstate + 112) % 64, 0);
        assert!(fr.fpstate + FPSTATE32_SIZE as u64 <= 0xffbf_e01c);
        assert_eq!(
            fr.bytes.len() as u64,
            fr.fpstate + FPSTATE32_SIZE as u64 - fr.sp
        );
        let uc = frame32::UC as usize;
        assert_eq!(
            u64::from(get32(&fr.bytes, uc + 20 + 76)),
            fr.fpstate,
            "sc.fpstate"
        );
        let fp = &fr.bytes[(fr.fpstate - fr.sp) as usize..];
        assert_eq!(get16(fp, 110), 0, "X86_FXSR_MAGIC");
        assert_eq!(get32(fp, 0), 0xffff_037f);
        // Full tag: phys 6 valid (00), phys 7 zero (01), the rest empty.
        assert_eq!(get32(fp, 8), 0xffff_0000 | 0xffff & !(3 << 12) & !(2 << 14));
        assert_eq!(get32(fp, 112 + 24), 0x7f80, "fxsave mxcsr");
        assert!(
            fp[112 + 288..].iter().all(|&x| x == 0),
            "no xmm8-15 / xsave bytes"
        );
        // The handler starts with a clean FPU.
        assert_eq!(
            (st.mxcsr, st.xmm[0], st.x87_ftw),
            (0x1f80, 0, X87_FTW_EMPTY)
        );
        // Return: the FP state comes back; xmm8-15 stay what they are now.
        let mut back = st;
        back.xmm[9] = 0x99;
        decode_fpstate32(&mut back, fp);
        assert_eq!(back.mxcsr, orig.mxcsr);
        assert_eq!(&back.xmm[..8], &orig.xmm[..8]);
        assert_eq!(back.xmm[9], 0x99);
        assert_eq!(
            (back.x87_fcw, back.x87_fsw, back.x87_ftw),
            (orig.x87_fcw, orig.x87_fsw, orig.x87_ftw)
        );
        assert_eq!(
            (back.x87_st[6], back.x87_st[7]),
            (orig.x87_st[6], orig.x87_st[7])
        );
        // A handler that edits ST(0) in the FSAVE view wins.
        let mut edited = fp.to_vec();
        let (lo, hi) = armor_core::x87::f64_to_f80(2.5f64.to_bits());
        edited[28..36].copy_from_slice(&lo.to_le_bytes());
        edited[36..38].copy_from_slice(&hi.to_le_bytes());
        decode_fpstate32(&mut back, &edited);
        assert_eq!(f64::from_bits(back.x87_st[6]), 2.5);
    }

    #[test]
    fn i386_rt_sigframe_round_trip() {
        use armor_core::state::X86_ESP;
        let mut st = CpuState::default();
        for (i, g) in st.gpr.iter_mut().enumerate() {
            *g = 0x1000 + i as u64;
        }
        st.gpr[4] = 0xffff_0000_1000; // the host stack: never touched
        st.gpr[X86_ESP] = 0xffbf_e01c;
        st.rip = 0x0804_9123;
        st.nzcv = 1 << 30;
        let before = st;
        let act = KernelSigaction {
            handler: 0x0804_a000,
            flags: sa::SA_SIGINFO,
            restorer: 0, // no SA_RESTORER: pretcode = the frame's retcode
            mask: 0,
        };
        let p = plan(
            &act,
            sig::SIGUSR1,
            0,
            &StackT {
                ss_flags: SS_DISABLE,
                ..StackT::default()
            },
            0xffbf_e01c,
        );
        let fr = build32(
            &mut st,
            &FrameSpec32 {
                signo: sig::SIGUSR1,
                info: SigInfo::new(sig::SIGUSR1, -6),
                trap: Trap::default(),
                oldmask: bit(sig::SIGUSR2),
                altstack: StackT {
                    ss_flags: SS_DISABLE,
                    ..StackT::default()
                },
                plan: p,
                gs: 0x63,
                vdso_rt_sigreturn: 0,
            },
        );
        assert_eq!((fr.sp + 4) % 16, 0);
        assert!(fr.sp + frame32::SIZE <= 0xffbf_e01c);
        assert_eq!(st.gpr[4], 0xffff_0000_1000);
        assert_eq!((st.rip, st.gpr[X86_ESP]), (0x0804_a000, fr.sp));
        assert_eq!(
            (st.gpr[reg::RAX], st.gpr[reg::RDX], st.gpr[reg::RCX]),
            (10, fr.sp + 16, fr.sp + 144)
        );
        let w = |o: u64| get32(&fr.bytes, o as usize);
        assert_eq!(u64::from(w(frame32::PRETCODE)), fr.sp + frame32::RETCODE);
        // With a vDSO, the handler returns through `__kernel_rt_sigreturn`.
        let mut st2 = before;
        let fr2 = build32(
            &mut st2,
            &FrameSpec32 {
                signo: sig::SIGUSR1,
                info: SigInfo::new(sig::SIGUSR1, -6),
                trap: Trap::default(),
                oldmask: 0,
                altstack: StackT {
                    ss_flags: SS_DISABLE,
                    ..StackT::default()
                },
                plan: p,
                gs: 0x63,
                vdso_rt_sigreturn: 0xf7ff_e6e0,
            },
        );
        assert_eq!(get32(&fr2.bytes, frame32::PRETCODE as usize), 0xf7ff_e6e0);
        assert_eq!(&fr.bytes[260..267], &frame32::RETCODE_BYTES[..7]);
        assert_eq!(w(frame32::SIG), 10);
        assert_eq!(w(frame32::UC + 20 + 56), 0x0804_9123, "sc.ip");
        assert_eq!(w(frame32::UC + 20), 0x63, "sc.gs");
        // The handler returns: `ret` pops pretcode, the retcode does
        // rt_sigreturn with esp = frame + 4; the ucontext is at esp + 140.
        st.gpr = [0xdead; 16];
        let mut uc = [0u8; frame32::UC_SIZE];
        uc.copy_from_slice(&fr.bytes[144..144 + frame32::UC_SIZE]);
        let (r, gs) = restore32(&mut st, &uc);
        assert_eq!(gs, 0x63);
        assert_eq!(r.mask, bit(sig::SIGUSR2));
        for i in [0, 1, 2, 3, 5, 6, 7, X86_ESP] {
            assert_eq!(st.gpr[i], before.gpr[i], "gpr {i}");
        }
        assert_eq!(st.rip, before.rip);
        assert_eq!(rflags_image(&st), rflags_image(&before));
    }

    #[test]
    fn compat_siginfo_moves_the_union() {
        let i = SigInfo::new(sig::SIGSEGV, code::SEGV_MAPERR).with_addr(0x0804_8000);
        let c = siginfo_to_compat(&i);
        assert_eq!(get32(&c, 0), sig::SIGSEGV);
        assert_eq!(get32(&c, 12), 0x0804_8000, "si_addr at 12 on i386");
        let s = sud_siginfo(0x0804_9002, 4, AUDIT_ARCH_I386);
        let c = siginfo_to_compat(&s);
        assert_eq!(
            (get32(&c, 12), get32(&c, 16), get32(&c, 20)),
            (0x0804_9002, 4, AUDIT_ARCH_I386)
        );
        let mut k = SigInfo::new(sig::SIGUSR1, -6);
        k.0[16..20].copy_from_slice(&1234u32.to_le_bytes());
        k.0[20..24].copy_from_slice(&1000u32.to_le_bytes());
        let c = siginfo_to_compat(&k);
        assert_eq!((get32(&c, 12), get32(&c, 16)), (1234, 1000));
    }

    #[test]
    fn syscall_user_dispatch_like_the_kernel() {
        let mut s = Sud::default();
        assert_eq!(s.decide(0x1000, |_| unreachable!()), SudAction::Run, "off");
        // ON with an exempt range [0x7000, 0x8000) and a selector byte.
        s.set(PR_SYS_DISPATCH_ON, 0x7000, 0x1000, 0x9000).unwrap();
        assert_eq!(
            s.decide(0x7802, |_| unreachable!()),
            SudAction::Run,
            "inside the range"
        );
        assert_eq!(
            s.decide(0x1002, |_| Some(SYSCALL_DISPATCH_FILTER_ALLOW)),
            SudAction::Run
        );
        assert_eq!(
            s.decide(0x1002, |a| {
                assert_eq!(a, 0x9000);
                Some(SYSCALL_DISPATCH_FILTER_BLOCK)
            }),
            SudAction::Sigsys
        );
        // The handler's rt_sigreturn right after a dispatch always runs.
        assert_eq!(
            s.decide(0x1002, |_| Some(SYSCALL_DISPATCH_FILTER_BLOCK)),
            SudAction::Run
        );
        assert_eq!(
            s.decide(0x1002, |_| Some(SYSCALL_DISPATCH_FILTER_BLOCK)),
            SudAction::Sigsys
        );
        s.on_dispatch = false;
        assert_eq!(
            s.decide(0x1002, |_| Some(7)),
            SudAction::Die(sig::SIGSYS),
            "bad selector"
        );
        assert_eq!(
            s.decide(0x1002, |_| None),
            SudAction::Die(sig::SIGSEGV),
            "unreadable"
        );
        // A NULL selector always blocks (outside the range).
        let mut n = Sud::default();
        n.set(PR_SYS_DISPATCH_ON, 0, 0, 0).unwrap();
        assert_eq!(n.decide(0x1002, |_| unreachable!()), SudAction::Sigsys);
        // Argument checks.
        use crate::abi::errno::EINVAL;
        assert_eq!(n.set(PR_SYS_DISPATCH_OFF, 1, 0, 0), Err(EINVAL));
        assert_eq!(
            n.set(PR_SYS_DISPATCH_ON, u64::MAX, 2, 0),
            Err(EINVAL),
            "range wraps"
        );
        assert_eq!(n.set(5, 0, 0, 0), Err(EINVAL));
        n.set(PR_SYS_DISPATCH_OFF, 0, 0, 0).unwrap();
        assert!(!n.on);
        let i = sud_siginfo(0x40_1002, 39, AUDIT_ARCH_X86_64);
        assert_eq!(
            (i.signo(), i.code(), i.addr()),
            (sig::SIGSYS, SYS_USER_DISPATCH, 0x40_1002)
        );
        assert_eq!(i32::from_le_bytes(i.0[24..28].try_into().unwrap()), 39);
        assert_eq!(
            u32::from_le_bytes(i.0[28..32].try_into().unwrap()),
            AUDIT_ARCH_X86_64
        );
    }

    #[test]
    fn truncated_fetch_page_and_signal_match_hardware() {
        // 2-byte VEX instruction at +0x1e4ffe straddling into locked +0x1e5000.
        let pc64 = 0x7fff_001e_4ffe;
        let next64 = truncated_fetch_page(pc64, false);
        assert_eq!(next64, 0x7fff_001e_5000);
        let (info_nx, trap_nx) = fetch_fault_signal(next64, true);
        assert_eq!(info_nx.signo(), sig::SIGSEGV);
        assert_eq!(info_nx.code(), code::SEGV_ACCERR);
        assert_eq!(info_nx.addr(), next64);
        assert_eq!(trap_nx.trapno, trap::PF);
        assert_eq!(trap_nx.err, 0x15);
        assert_eq!(trap_nx.cr2, next64);

        let (info_unmap, trap_unmap) = fetch_fault_signal(next64, false);
        assert_eq!(info_unmap.signo(), sig::SIGSEGV);
        assert_eq!(info_unmap.code(), code::SEGV_MAPERR);
        assert_eq!(info_unmap.addr(), next64);
        assert_eq!(trap_unmap.err, 0x14);
        assert_eq!(trap_unmap.cr2, next64);

        // i386 wraps at 4 GiB.
        assert_eq!(truncated_fetch_page(0x0040_1ffe, true), 0x0040_2000);
        assert_eq!(truncated_fetch_page(0xffff_fffe, true), 0);
    }

    #[test]
    fn restart_rules() {
        use crate::abi::x86_64::nr;
        assert!(restartable(nr::READ));
        assert!(restartable(nr::WAIT4));
        assert!(restartable(nr::FUTEX));
        assert!(!restartable(nr::NANOSLEEP));
        assert!(!restartable(nr::EPOLL_WAIT));
        assert!(!restartable(nr::RT_SIGSUSPEND));
        assert_eq!(default_action(sig::SIGCHLD), Default::Ignore);
        assert_eq!(default_action(sig::SIGUSR1), Default::Terminate);
    }
}
