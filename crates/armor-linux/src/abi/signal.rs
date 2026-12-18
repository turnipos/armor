//! Guest signal ABI: x86-64 `sigaction`, `ucontext_t`, `sigcontext`,
//! `fpstate` and the `rt_sigframe` Armor writes on the guest stack
//! (`arch/x86/include/uapi/asm/sigcontext.h`, `asm/ucontext.h`,
//! `arch/x86/include/asm/sigframe.h`, `arch/x86/kernel/signal.c`).
//!
//! Signal numbers, `siginfo_t` (128 B), `stack_t` (24 B), the kernel
//! `sigset_t` (8 B) and the kernel `struct sigaction` (32 B with
//! `sa_restorer`) are the same on x86-64 and aarch64. What differs is the
//! frame: aarch64's `ucontext` holds `struct sigcontext` with x0–x30 and a
//! `__reserved[4096]` record area; the guest needs the x86-64 one.

/// Signal numbers (x86 and arm64 use the generic numbering).
pub mod sig {
    pub const SIGHUP: u32 = 1;
    pub const SIGINT: u32 = 2;
    pub const SIGQUIT: u32 = 3;
    pub const SIGILL: u32 = 4;
    pub const SIGTRAP: u32 = 5;
    pub const SIGABRT: u32 = 6;
    pub const SIGBUS: u32 = 7;
    pub const SIGFPE: u32 = 8;
    pub const SIGKILL: u32 = 9;
    pub const SIGUSR1: u32 = 10;
    pub const SIGSEGV: u32 = 11;
    pub const SIGUSR2: u32 = 12;
    pub const SIGPIPE: u32 = 13;
    pub const SIGALRM: u32 = 14;
    pub const SIGTERM: u32 = 15;
    pub const SIGCHLD: u32 = 17;
    pub const SIGCONT: u32 = 18;
    pub const SIGSTOP: u32 = 19;
    pub const SIGSYS: u32 = 31;
    pub const SIGRTMIN: u32 = 32;
    pub const NSIG: u32 = 64;
}

/// `sa_flags` (same values on both).
pub mod sa {
    pub const SA_NOCLDSTOP: u64 = 0x1;
    pub const SA_NOCLDWAIT: u64 = 0x2;
    pub const SA_SIGINFO: u64 = 0x4;
    pub const SA_RESTORER: u64 = 0x0400_0000;
    pub const SA_ONSTACK: u64 = 0x0800_0000;
    pub const SA_RESTART: u64 = 0x1000_0000;
    pub const SA_NODEFER: u64 = 0x4000_0000;
    pub const SA_RESETHAND: u64 = 0x8000_0000;
}

/// Kernel `struct sigaction` for `rt_sigaction` on x86-64 (32 bytes; the
/// aarch64 one has the same fields at the same offsets). Armor stores the
/// guest's copy and never hands guest handler addresses to the host.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct KernelSigaction {
    pub handler: u64,
    pub flags: u64,
    pub restorer: u64,
    pub mask: u64,
}

impl KernelSigaction {
    pub const SIZE: usize = 32;

    pub fn from_bytes(b: &[u8; 32]) -> KernelSigaction {
        let w = |i: usize| {
            let mut a = [0u8; 8];
            a.copy_from_slice(&b[i * 8..i * 8 + 8]);
            u64::from_le_bytes(a)
        };
        KernelSigaction {
            handler: w(0),
            flags: w(1),
            restorer: w(2),
            mask: w(3),
        }
    }

    pub fn to_bytes(&self) -> [u8; 32] {
        let mut b = [0u8; 32];
        for (i, v) in [self.handler, self.flags, self.restorer, self.mask]
            .into_iter()
            .enumerate()
        {
            b[i * 8..i * 8 + 8].copy_from_slice(&v.to_le_bytes());
        }
        b
    }
}

/// `stack_t` (24 bytes on both 64-bit ABIs).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct StackT {
    pub ss_sp: u64,
    pub ss_flags: i32,
    pub __pad: i32,
    pub ss_size: u64,
}

/// x86-64 `struct sigcontext` (256 bytes). glibc's `mcontext_t` is the
/// same bytes: `gregs[23]` (`REG_R8` = 0 … `REG_CR2` = 22), `fpregs`,
/// `__reserved1[8]`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SigcontextX86_64 {
    pub r8: u64,
    pub r9: u64,
    pub r10: u64,
    pub r11: u64,
    pub r12: u64,
    pub r13: u64,
    pub r14: u64,
    pub r15: u64,
    pub rdi: u64,
    pub rsi: u64,
    pub rbp: u64,
    pub rbx: u64,
    pub rdx: u64,
    pub rax: u64,
    pub rcx: u64,
    pub rsp: u64,
    pub rip: u64,
    pub eflags: u64,
    pub cs: u16,
    pub gs: u16,
    pub fs: u16,
    pub ss: u16,
    pub err: u64,
    pub trapno: u64,
    pub oldmask: u64,
    pub cr2: u64,
    /// Guest pointer to the [`FpstateX86_64`] (0 = none).
    pub fpstate: u64,
    pub reserved1: [u64; 8],
}

/// Map [`SigcontextX86_64`] field order to [`armor_core::state::CpuState::gpr`]
/// indices (x86 encoding order): `gregs[i]` holds `gpr[GREGS_TO_GPR[i]]`.
pub const GREGS_TO_GPR: [usize; 16] = [8, 9, 10, 11, 12, 13, 14, 15, 7, 6, 5, 3, 2, 0, 1, 4];

/// x86-64 kernel `struct ucontext` (304 bytes; glibc's `ucontext_t` puts a
/// 128-byte `uc_sigmask` and `__fpregs_mem` after the same prefix).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct UcontextX86_64 {
    pub uc_flags: u64,
    pub uc_link: u64,
    pub uc_stack: StackT,
    pub uc_mcontext: SigcontextX86_64,
    pub uc_sigmask: u64,
}

/// `struct _fpx_sw_bytes` (48 bytes at `fpstate + 464`): tells glibc an
/// XSAVE area follows the legacy 512 bytes.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct FpxSwBytes {
    pub magic1: u32,
    pub extended_size: u32,
    pub xfeatures: u64,
    pub xstate_size: u32,
    pub padding: [u32; 7],
}

pub const FP_XSTATE_MAGIC1: u32 = 0x4650_5853;
pub const FP_XSTATE_MAGIC2: u32 = 0x4650_5845;

/// x86-64 `struct _fpstate_64` (the FXSAVE image, 512 bytes, 16-aligned;
/// the frame aligns it to 64 for XSAVE).
#[repr(C, align(16))]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FpstateX86_64 {
    pub cwd: u16,
    pub swd: u16,
    /// Abridged tag word (1 bit per register).
    pub twd: u16,
    pub fop: u16,
    pub rip: u64,
    pub rdp: u64,
    pub mxcsr: u32,
    pub mxcsr_mask: u32,
    /// 8 x87 registers, 16 bytes each (80-bit value + 6 pad).
    pub st_space: [u32; 32],
    pub xmm_space: [u32; 64],
    pub reserved2: [u32; 12],
    pub sw_reserved: FpxSwBytes,
}

impl Default for FpstateX86_64 {
    fn default() -> Self {
        FpstateX86_64 {
            cwd: 0x37f,
            swd: 0,
            twd: 0,
            fop: 0,
            rip: 0,
            rdp: 0,
            mxcsr: 0x1f80,
            mxcsr_mask: 0xffff,
            st_space: [0; 32],
            xmm_space: [0; 64],
            reserved2: [0; 12],
            sw_reserved: FpxSwBytes::default(),
        }
    }
}

/// `siginfo_t` size on both ABIs.
pub const SIGINFO_SIZE: u64 = 128;

/// x86-64 `struct rt_sigframe` offsets: `pretcode` (the return address the
/// handler `ret`s to: `sa_restorer`, glibc's `__restore_rt` = `mov $15,
/// %eax; syscall`), then `uc`, then `info`.
pub mod frame {
    pub const PRETCODE: u64 = 0;
    pub const UC: u64 = 8;
    pub const INFO: u64 = UC + 304;
    pub const SIZE: u64 = INFO + super::SIGINFO_SIZE;
    /// x86-64 red zone the kernel skips below the interrupted `rsp`.
    pub const RED_ZONE: u64 = 128;
}

/// Where the frame goes (`get_sigframe` in `arch/x86/kernel/signal.c`):
/// skip the red zone, place the FP state 64-byte aligned, then the frame so
/// that `rsp + 8` is 16-byte aligned at handler entry (as after a `call`).
/// Returns `(frame_rsp, fpstate_addr)`.
pub fn sigframe_layout(rsp: u64, fpstate_size: u64) -> (u64, u64) {
    let sp = rsp - frame::RED_ZONE;
    let fp = (sp - fpstate_size) & !63;
    let f = (((fp - frame::SIZE) + 8) & !15) - 8;
    (f, fp)
}

#[cfg(test)]
mod tests {
    use super::*;
    use core::mem::{align_of, offset_of, size_of};

    #[test]
    fn sigaction_layout() {
        assert_eq!(size_of::<KernelSigaction>(), 32);
        assert_eq!(offset_of!(KernelSigaction, flags), 8);
        assert_eq!(offset_of!(KernelSigaction, restorer), 16);
        assert_eq!(offset_of!(KernelSigaction, mask), 24);
        let a = KernelSigaction {
            handler: 0x401000,
            flags: sa::SA_SIGINFO | sa::SA_RESTORER | sa::SA_ONSTACK,
            restorer: 0x401100,
            mask: 1 << (sig::SIGSEGV - 1),
        };
        assert_eq!(KernelSigaction::from_bytes(&a.to_bytes()), a);
        assert_eq!(&a.to_bytes()[8..16], &0x0c00_0004u64.to_le_bytes());
    }

    #[test]
    fn sigcontext_layout() {
        assert_eq!(size_of::<SigcontextX86_64>(), 256);
        assert_eq!(offset_of!(SigcontextX86_64, rdi), 64);
        assert_eq!(offset_of!(SigcontextX86_64, rax), 104);
        assert_eq!(offset_of!(SigcontextX86_64, rsp), 120);
        assert_eq!(offset_of!(SigcontextX86_64, rip), 128);
        assert_eq!(offset_of!(SigcontextX86_64, eflags), 136);
        assert_eq!(offset_of!(SigcontextX86_64, cs), 144);
        assert_eq!(offset_of!(SigcontextX86_64, ss), 150);
        assert_eq!(offset_of!(SigcontextX86_64, err), 152);
        assert_eq!(offset_of!(SigcontextX86_64, trapno), 160);
        assert_eq!(offset_of!(SigcontextX86_64, oldmask), 168);
        assert_eq!(offset_of!(SigcontextX86_64, cr2), 176);
        assert_eq!(offset_of!(SigcontextX86_64, fpstate), 184);
        // glibc REG_RIP = 16, REG_RSP = 15, REG_CR2 = 22.
        assert_eq!(offset_of!(SigcontextX86_64, rip) / 8, 16);
        assert_eq!(offset_of!(SigcontextX86_64, rsp) / 8, 15);
        assert_eq!(offset_of!(SigcontextX86_64, cr2) / 8, 22);
    }

    #[test]
    fn gregs_map_to_cpustate_gprs() {
        use crate::abi::x86_64::reg;
        assert_eq!(
            GREGS_TO_GPR[offset_of!(SigcontextX86_64, rax) / 8],
            reg::RAX
        );
        assert_eq!(
            GREGS_TO_GPR[offset_of!(SigcontextX86_64, rcx) / 8],
            reg::RCX
        );
        assert_eq!(
            GREGS_TO_GPR[offset_of!(SigcontextX86_64, rsp) / 8],
            reg::RSP
        );
        assert_eq!(
            GREGS_TO_GPR[offset_of!(SigcontextX86_64, rdi) / 8],
            reg::RDI
        );
        assert_eq!(
            GREGS_TO_GPR[offset_of!(SigcontextX86_64, rbx) / 8],
            reg::RBX
        );
        let mut seen = [false; 16];
        GREGS_TO_GPR.iter().for_each(|&g| seen[g] = true);
        assert!(seen.iter().all(|&s| s), "a permutation of the 16 GPRs");
    }

    #[test]
    fn ucontext_layout() {
        assert_eq!(size_of::<StackT>(), 24);
        assert_eq!(size_of::<UcontextX86_64>(), 304);
        assert_eq!(offset_of!(UcontextX86_64, uc_stack), 16);
        assert_eq!(offset_of!(UcontextX86_64, uc_mcontext), 40);
        assert_eq!(offset_of!(UcontextX86_64, uc_sigmask), 296);
    }

    #[test]
    fn fpstate_layout() {
        assert_eq!(size_of::<FpstateX86_64>(), 512);
        assert_eq!(align_of::<FpstateX86_64>(), 16);
        assert_eq!(offset_of!(FpstateX86_64, mxcsr), 24);
        assert_eq!(offset_of!(FpstateX86_64, st_space), 32);
        assert_eq!(offset_of!(FpstateX86_64, xmm_space), 160);
        assert_eq!(offset_of!(FpstateX86_64, sw_reserved), 464);
        assert_eq!(size_of::<FpxSwBytes>(), 48);
    }

    #[test]
    fn rt_sigframe_placement() {
        assert_eq!(frame::INFO, 312);
        assert_eq!(frame::SIZE, 440);
        let (f, fp) = sigframe_layout(0x7fff_ffff_e008, 512);
        assert_eq!(fp % 64, 0);
        assert!(fp + 512 <= 0x7fff_ffff_e008 - 128);
        assert!(f + frame::SIZE <= fp);
        assert_eq!((f + 8) % 16, 0, "rsp+8 16-aligned at handler entry");
    }
}
