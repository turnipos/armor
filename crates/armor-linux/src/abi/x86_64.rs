//! x86-64 Linux syscall numbers (`arch/x86/entry/syscalls/syscall_64.tbl`),
//! the syscall register contract and guest RFLAGS.

use armor_core::state::CpuState;

macro_rules! syscalls {
    ($($name:ident = $nr:literal,)*) => {
        /// `__NR_*` for x86-64 (the 64-bit ABI; `int 0x80` uses i386 numbers).
        pub mod nr {
            $(pub const $name: u64 = $nr;)*
        }
        /// `(number, NAME)` for every syscall in [`nr`], ascending.
        pub const NAMES: &[(u64, &str)] = &[$(($nr, stringify!($name)),)*];
    };
}

syscalls! {
    READ = 0, WRITE = 1, OPEN = 2, CLOSE = 3, STAT = 4, FSTAT = 5, LSTAT = 6, POLL = 7, LSEEK = 8,
    MMAP = 9, MPROTECT = 10, MUNMAP = 11, BRK = 12, RT_SIGACTION = 13, RT_SIGPROCMASK = 14,
    RT_SIGRETURN = 15, IOCTL = 16, PREAD64 = 17, PWRITE64 = 18, READV = 19, WRITEV = 20,
    ACCESS = 21, PIPE = 22, SELECT = 23, SCHED_YIELD = 24, MREMAP = 25, MSYNC = 26, MINCORE = 27,
    MADVISE = 28, SHMGET = 29, SHMAT = 30, SHMCTL = 31, DUP = 32, DUP2 = 33, PAUSE = 34,
    NANOSLEEP = 35, GETITIMER = 36, ALARM = 37, SETITIMER = 38, GETPID = 39, SENDFILE = 40,
    SOCKET = 41, CONNECT = 42, ACCEPT = 43, SENDTO = 44, RECVFROM = 45, SENDMSG = 46, RECVMSG = 47,
    SHUTDOWN = 48, BIND = 49, LISTEN = 50, GETSOCKNAME = 51, GETPEERNAME = 52, SOCKETPAIR = 53,
    SETSOCKOPT = 54, GETSOCKOPT = 55, CLONE = 56, FORK = 57, VFORK = 58, EXECVE = 59, EXIT = 60,
    WAIT4 = 61, KILL = 62, UNAME = 63, SEMGET = 64, SEMOP = 65, SEMCTL = 66, SHMDT = 67,
    MSGGET = 68, MSGSND = 69, MSGRCV = 70, MSGCTL = 71, FCNTL = 72, FLOCK = 73, FSYNC = 74,
    FDATASYNC = 75, TRUNCATE = 76, FTRUNCATE = 77, GETDENTS = 78, GETCWD = 79, CHDIR = 80,
    FCHDIR = 81, RENAME = 82, MKDIR = 83, RMDIR = 84, CREAT = 85, LINK = 86, UNLINK = 87,
    SYMLINK = 88, READLINK = 89, CHMOD = 90, FCHMOD = 91, CHOWN = 92, FCHOWN = 93, LCHOWN = 94,
    UMASK = 95, GETTIMEOFDAY = 96, GETRLIMIT = 97, GETRUSAGE = 98, SYSINFO = 99, TIMES = 100,
    PTRACE = 101, GETUID = 102, GETGID = 104, SETUID = 105, SETGID = 106, GETEUID = 107,
    GETEGID = 108, SETPGID = 109, GETPPID = 110, GETPGRP = 111, SETSID = 112, SETREUID = 113,
    SETREGID = 114, GETGROUPS = 115, SETGROUPS = 116, SETRESUID = 117, GETRESUID = 118,
    SETRESGID = 119, GETRESGID = 120, GETPGID = 121, SETFSUID = 122, SETFSGID = 123, GETSID = 124,
    CAPGET = 125, CAPSET = 126, RT_SIGPENDING = 127, RT_SIGTIMEDWAIT = 128, RT_SIGQUEUEINFO = 129,
    RT_SIGSUSPEND = 130, SIGALTSTACK = 131, MKNOD = 133, PERSONALITY = 135, STATFS = 137,
    FSTATFS = 138, GETPRIORITY = 140, SETPRIORITY = 141, SCHED_SETPARAM = 142, SCHED_GETPARAM = 143,
    SCHED_SETSCHEDULER = 144, SCHED_GETSCHEDULER = 145, SCHED_GET_PRIORITY_MAX = 146,
    SCHED_GET_PRIORITY_MIN = 147, SCHED_RR_GET_INTERVAL = 148, MLOCK = 149, MUNLOCK = 150,
    MLOCKALL = 151, MUNLOCKALL = 152, MODIFY_LDT = 154, PIVOT_ROOT = 155, PRCTL = 157,
    ARCH_PRCTL = 158, SETRLIMIT = 160, CHROOT = 161, SYNC = 162, MOUNT = 165, UMOUNT2 = 166,
    GETTID = 186, READAHEAD = 187, SETXATTR = 188, LSETXATTR = 189, FSETXATTR = 190, GETXATTR = 191,
    LGETXATTR = 192, FGETXATTR = 193, LISTXATTR = 194, LLISTXATTR = 195, FLISTXATTR = 196,
    REMOVEXATTR = 197, LREMOVEXATTR = 198, FREMOVEXATTR = 199, TKILL = 200, TIME = 201, FUTEX = 202,
    SCHED_SETAFFINITY = 203, SCHED_GETAFFINITY = 204, SET_THREAD_AREA = 205, GET_THREAD_AREA = 211,
    EPOLL_CREATE = 213, GETDENTS64 = 217, SET_TID_ADDRESS = 218, RESTART_SYSCALL = 219,
    FADVISE64 = 221, TIMER_CREATE = 222, TIMER_SETTIME = 223, TIMER_GETTIME = 224,
    TIMER_DELETE = 226, CLOCK_GETTIME = 228, CLOCK_GETRES = 229, CLOCK_NANOSLEEP = 230,
    EXIT_GROUP = 231, EPOLL_WAIT = 232, EPOLL_CTL = 233, TGKILL = 234, UTIMES = 235, WAITID = 247,
    IOPRIO_SET = 251, IOPRIO_GET = 252, INOTIFY_INIT = 253, INOTIFY_ADD_WATCH = 254,
    INOTIFY_RM_WATCH = 255, OPENAT = 257, MKDIRAT = 258, MKNODAT = 259, FCHOWNAT = 260,
    FUTIMESAT = 261, NEWFSTATAT = 262, UNLINKAT = 263, RENAMEAT = 264, LINKAT = 265,
    SYMLINKAT = 266, READLINKAT = 267, FCHMODAT = 268, FACCESSAT = 269, PSELECT6 = 270, PPOLL = 271,
    UNSHARE = 272, SET_ROBUST_LIST = 273, GET_ROBUST_LIST = 274, SPLICE = 275, TEE = 276,
    SYNC_FILE_RANGE = 277, VMSPLICE = 278, UTIMENSAT = 280, EPOLL_PWAIT = 281, SIGNALFD = 282,
    TIMERFD_CREATE = 283, EVENTFD = 284, FALLOCATE = 285, TIMERFD_SETTIME = 286,
    TIMERFD_GETTIME = 287, ACCEPT4 = 288, SIGNALFD4 = 289, EVENTFD2 = 290, EPOLL_CREATE1 = 291,
    DUP3 = 292, PIPE2 = 293, INOTIFY_INIT1 = 294, PREADV = 295, PWRITEV = 296,
    RT_TGSIGQUEUEINFO = 297, PERF_EVENT_OPEN = 298, RECVMMSG = 299, PRLIMIT64 = 302, SYNCFS = 306,
    SENDMMSG = 307, SETNS = 308, GETCPU = 309, PROCESS_VM_READV = 310, PROCESS_VM_WRITEV = 311,
    KCMP = 312, SCHED_SETATTR = 314, SCHED_GETATTR = 315, RENAMEAT2 = 316, SECCOMP = 317,
    GETRANDOM = 318, MEMFD_CREATE = 319, BPF = 321, EXECVEAT = 322, MEMBARRIER = 324, MLOCK2 = 325,
    COPY_FILE_RANGE = 326, PREADV2 = 327, PWRITEV2 = 328, PKEY_MPROTECT = 329, PKEY_ALLOC = 330,
    PKEY_FREE = 331, STATX = 332, RSEQ = 334, PIDFD_SEND_SIGNAL = 424, IO_URING_SETUP = 425,
    IO_URING_ENTER = 426, IO_URING_REGISTER = 427, PIDFD_OPEN = 434, CLONE3 = 435,
    CLOSE_RANGE = 436, OPENAT2 = 437, PIDFD_GETFD = 438, FACCESSAT2 = 439, EPOLL_PWAIT2 = 441,
    LANDLOCK_CREATE_RULESET = 444, FUTEX_WAITV = 449, FCHMODAT2 = 452,
}

/// Syscall name for `--strace` (`openat`).
pub fn name(nr: u64) -> Option<String> {
    NAMES
        .binary_search_by_key(&nr, |&(n, _)| n)
        .ok()
        .map(|i| NAMES[i].1.to_ascii_lowercase())
}

/// Guest GPR indices in [`CpuState::gpr`] (x86 encoding order).
pub mod reg {
    pub const RAX: usize = 0;
    pub const RCX: usize = 1;
    pub const RDX: usize = 2;
    pub const RBX: usize = 3;
    pub const RSP: usize = 4;
    pub const RBP: usize = 5;
    pub const RSI: usize = 6;
    pub const RDI: usize = 7;
    pub const R8: usize = 8;
    pub const R9: usize = 9;
    pub const R10: usize = 10;
    pub const R11: usize = 11;
}

/// `syscall` (64-bit ABI): number in `rax`, arguments in `rdi, rsi, rdx,
/// r10, r8, r9` (r10, not rcx: `syscall` overwrites rcx with the return RIP
/// and r11 with RFLAGS). Result in `rax`.
pub const ARGS_64: [usize; 6] = [reg::RDI, reg::RSI, reg::RDX, reg::R10, reg::R8, reg::R9];
/// `int 0x80` (i386 ABI, also from 64-bit code): `eax`, then `ebx, ecx, edx,
/// esi, edi, ebp`; result in `eax`; rcx/r11 kept (and r8–r11 preserved
/// since Linux 4.17).
pub const ARGS_INT80: [usize; 6] = [reg::RBX, reg::RCX, reg::RDX, reg::RSI, reg::RDI, reg::RBP];

/// The syscall instruction that stopped the guest.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Gate {
    /// `0F 05`: x86-64 numbering.
    Syscall,
    /// `CD 80`: i386 numbering, 32-bit argument truncation.
    Int80,
    /// `0F 34`: i386 numbering; args as `int 0x80` but `ebp` holds the user
    /// stack where the vDSO pushed ecx/edx/ebp (`__kernel_vsyscall`).
    Sysenter,
}

impl Gate {
    /// Decode the two bytes before the post-instruction RIP (all three gates
    /// are exactly two bytes long, prefixes never apply).
    pub fn from_bytes(b: [u8; 2]) -> Option<Gate> {
        match b {
            [0x0f, 0x05] => Some(Gate::Syscall),
            [0xcd, 0x80] => Some(Gate::Int80),
            [0x0f, 0x34] => Some(Gate::Sysenter),
            _ => None,
        }
    }
}

/// A decoded syscall request.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Call {
    pub gate: Gate,
    pub nr: u64,
    pub args: [u64; 6],
}

impl Call {
    pub fn read(st: &CpuState, gate: Gate) -> Call {
        match gate {
            Gate::Syscall => Call {
                gate,
                nr: st.gpr[reg::RAX],
                args: ARGS_64.map(|r| st.gpr[r]),
            },
            Gate::Int80 | Gate::Sysenter => Call {
                gate,
                nr: st.gpr[reg::RAX] & 0xffff_ffff,
                args: ARGS_INT80.map(|r| st.gpr[r] & 0xffff_ffff),
            },
        }
    }
}

/// Finish a gate the way the CPU and kernel do. `next_rip` is the address
/// after the instruction. `syscall` sets `rcx = next_rip`, `r11 = RFLAGS`
/// (RF cleared) before the kernel runs; `int 0x80` and `sysenter` return a
/// 32-bit `eax` sign-extended for errors like the kernel's compat path.
pub fn complete(st: &mut CpuState, gate: Gate, next_rip: u64, ret: u64) {
    match gate {
        Gate::Syscall => {
            st.gpr[reg::RCX] = next_rip;
            st.gpr[reg::R11] = rflags_image(st);
            st.gpr[reg::RAX] = ret;
        }
        Gate::Int80 | Gate::Sysenter => {
            // The kernel stores the compat result as a 64-bit long in
            // pt_regs->ax: errors sign-extend, successes zero-extend.
            st.gpr[reg::RAX] = if crate::abi::is_err(ret) {
                ret
            } else {
                ret & 0xffff_ffff
            };
        }
    }
    st.rip = next_rip;
}

/// RFLAGS bits.
pub mod rflags {
    pub const CF: u64 = 1 << 0;
    pub const FIXED1: u64 = 1 << 1;
    pub const PF: u64 = 1 << 2;
    pub const AF: u64 = 1 << 4;
    pub const ZF: u64 = 1 << 6;
    pub const SF: u64 = 1 << 7;
    pub const IF: u64 = 1 << 9;
    pub const DF: u64 = 1 << 10;
    pub const OF: u64 = 1 << 11;
}

/// The guest's architectural RFLAGS from Armor's split flag state (NZCV =
/// SF/ZF/CF/OF with x86 CF in C; PF = even parity of `pf`; AF = bit 4 of
/// `af`; `df`; `eflags_sys`). IF and bit 1 always read 1 in user mode.
pub fn rflags_image(st: &CpuState) -> u64 {
    use rflags::*;
    let n = st.nzcv;
    let mut f = FIXED1 | IF;
    f |= if n & (1 << 31) != 0 { SF } else { 0 };
    f |= if n & (1 << 30) != 0 { ZF } else { 0 };
    f |= if n & (1 << 29) != 0 { CF } else { 0 };
    f |= if n & (1 << 28) != 0 { OF } else { 0 };
    f |= if st.pf.count_ones().is_multiple_of(2) {
        PF
    } else {
        0
    };
    f |= if st.af & 0x10 != 0 { AF } else { 0 };
    f |= if st.df != 0 { DF } else { 0 };
    f | (u64::from(st.eflags_sys) & armor_core::state::EFLAGS_SYS_MASK)
}

/// Load RFLAGS into Armor's split flag state (inverse of [`rflags_image`]):
/// the arithmetic flags and DF always, and of the system bits
/// (TF 8, NT 14, AC 18, ID 21) only those in `sys_mask`.
pub fn set_rflags(st: &mut CpuState, f: u64, sys_mask: u64) {
    use rflags::*;
    let mut n = 0u64;
    n |= if f & SF != 0 { 1 << 31 } else { 0 };
    n |= if f & ZF != 0 { 1 << 30 } else { 0 };
    n |= if f & CF != 0 { 1 << 29 } else { 0 };
    n |= if f & OF != 0 { 1 << 28 } else { 0 };
    st.nzcv = n;
    // PF is the even parity of `pf`; AF is bit 4 of `af`.
    st.pf = if f & PF != 0 { 0 } else { 1 };
    st.af = if f & AF != 0 { 0x10 } else { 0 };
    st.df = u8::from(f & DF != 0);
    let m = sys_mask & armor_core::state::EFLAGS_SYS_MASK;
    st.eflags_sys = ((u64::from(st.eflags_sys) & !m) | (f & m)) as u32;
}

/// `clone` argument order. x86-64: `(flags, newsp, parent_tid, child_tid,
/// tls)`; aarch64 (`CONFIG_CLONE_BACKWARDS`): `(flags, newsp, parent_tid,
/// tls, child_tid)`. Forwarding x86 args unchanged swaps the TLS pointer
/// and the child TID pointer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CloneArgs {
    pub flags: u64,
    pub newsp: u64,
    pub parent_tid: u64,
    pub child_tid: u64,
    pub tls: u64,
}

/// `clone3`: reset the child's handled signals to `SIG_DFL`.
pub const CLONE_CLEAR_SIGHAND: u64 = 0x1_0000_0000;
const CLONE_SIGHAND: u64 = 0x800;

impl CloneArgs {
    pub fn from_x86_64(a: [u64; 6]) -> CloneArgs {
        CloneArgs {
            flags: a[0],
            newsp: a[1],
            parent_tid: a[2],
            child_tid: a[3],
            tls: a[4],
        }
    }

    /// i386 `clone`: `(flags, newsp, parent_tid, tls, child_tid)` (x86-32 is
    /// `CLONE_BACKWARDS` too; `tls` points at a `struct user_desc`).
    pub fn from_i386(a: [u64; 6]) -> CloneArgs {
        CloneArgs {
            flags: a[0],
            newsp: a[1],
            parent_tid: a[2],
            tls: a[3],
            child_tid: a[4],
        }
    }

    /// `clone3(struct clone_args *, size)` (`include/uapi/linux/sched.h`;
    /// the same 64-bit fields on every ABI): flags @0, pidfd @8, child_tid
    /// @16, parent_tid @24, exit_signal @32, stack @40, stack_size @48, tls
    /// @56, set_tid @64, set_tid_size @72, cgroup @80. `stack` is the
    /// lowest address, so the new SP is `stack + stack_size`.
    ///
    /// Features Armor's `clone` path doesn't have (a pidfd, chosen TIDs, a
    /// target cgroup) give `ENOSYS`, which glibc answers by falling back to
    /// `clone` (it never relies on them for threads or `posix_spawn`).
    pub fn from_clone3(b: &[u8]) -> Result<CloneArgs, i64> {
        use crate::abi::errno::{E2BIG, EINVAL, ENOSYS};
        const VER0: usize = 64;
        const CLONE_PIDFD: u64 = 0x1000;
        const CLONE_INTO_CGROUP: u64 = 0x2_0000_0000;
        if b.len() < VER0 {
            return Err(EINVAL);
        }
        // Fields past the ones this kernel ABI knows must be zero.
        if b.len() > 88 && b[88..].iter().any(|&x| x != 0) {
            return Err(E2BIG);
        }
        let q = |o: usize| {
            b.get(o..o + 8)
                .map_or(0, |s| u64::from_le_bytes(s.try_into().unwrap_or([0; 8])))
        };
        let (flags, exit_signal, stack, stack_size) = (q(0), q(32), q(40), q(48));
        if exit_signal > 64 || flags & 0xff != 0 {
            return Err(EINVAL);
        }
        if (stack == 0) != (stack_size == 0) {
            return Err(EINVAL);
        }
        if flags & (CLONE_PIDFD | CLONE_INTO_CGROUP) != 0 || q(72) != 0 {
            return Err(ENOSYS);
        }
        // Handlers can't be both shared and reset.
        if flags & CLONE_CLEAR_SIGHAND != 0 && flags & CLONE_SIGHAND != 0 {
            return Err(EINVAL);
        }
        Ok(CloneArgs {
            // CLONE_CLEAR_SIGHAND (bit 32) stays for the fork path.
            flags: (flags & (0xffff_ffff | CLONE_CLEAR_SIGHAND)) | exit_signal,
            newsp: if stack != 0 { stack + stack_size } else { 0 },
            parent_tid: q(24),
            child_tid: q(16),
            tls: q(56),
        })
    }

    /// Host aarch64 `clone` argument registers x0..x4.
    pub fn to_aarch64(self) -> [u64; 5] {
        [
            self.flags & 0xffff_ffff,
            self.newsp,
            self.parent_tid,
            self.tls,
            self.child_tid,
        ]
    }
}

/// `arch_prctl` codes (`asm/prctl.h`).
pub mod arch_prctl {
    pub const SET_GS: u64 = 0x1001;
    pub const SET_FS: u64 = 0x1002;
    pub const GET_FS: u64 = 0x1003;
    pub const GET_GS: u64 = 0x1004;
    pub const GET_CPUID: u64 = 0x1011;
    pub const SET_CPUID: u64 = 0x1012;
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn numbers_and_names() {
        assert_eq!(nr::READ, 0);
        assert_eq!(nr::OPENAT, 257);
        assert_eq!(nr::NEWFSTATAT, 262);
        assert_eq!(nr::EXIT_GROUP, 231);
        assert_eq!(nr::ARCH_PRCTL, 158);
        assert_eq!(nr::CLONE3, 435);
        assert_eq!(nr::RSEQ, 334);
        assert_eq!(name(257).as_deref(), Some("openat"));
        assert_eq!(name(nr::RT_SIGRETURN).as_deref(), Some("rt_sigreturn"));
        assert_eq!(name(nr::PREAD64).as_deref(), Some("pread64"));
        assert_eq!(name(335), None);
        assert!(NAMES.windows(2).all(|w| w[0].0 < w[1].0), "sorted, unique");
        assert!(NAMES.len() >= 120, "{} syscalls", NAMES.len());
    }

    #[test]
    fn syscall_gate_sets_rcx_r11_and_reads_r10() {
        let mut st = CpuState::default();
        st.gpr[reg::RAX] = nr::OPENAT;
        st.gpr[reg::RDI] = 1;
        st.gpr[reg::RSI] = 2;
        st.gpr[reg::RDX] = 3;
        st.gpr[reg::RCX] = 0xdead; // not an argument
        st.gpr[reg::R10] = 4;
        st.gpr[reg::R8] = 5;
        st.gpr[reg::R9] = 6;
        let c = Call::read(&st, Gate::Syscall);
        assert_eq!(c.nr, 257);
        assert_eq!(c.args, [1, 2, 3, 4, 5, 6]);
        st.nzcv = 1 << 30; // ZF
        st.df = 1;
        complete(&mut st, Gate::Syscall, 0x401002, 3);
        assert_eq!(st.gpr[reg::RAX], 3);
        assert_eq!(st.gpr[reg::RCX], 0x401002);
        assert_eq!(
            st.gpr[reg::R11],
            rflags::FIXED1 | rflags::IF | rflags::ZF | rflags::DF | rflags::PF
        );
        assert_eq!(st.rip, 0x401002);
    }

    #[test]
    fn int80_uses_i386_registers_and_keeps_rcx_r11() {
        let mut st = CpuState::default();
        st.gpr[reg::RAX] = 0xffff_ffff_0000_0004; // upper half ignored
        st.gpr[reg::RBX] = 1;
        st.gpr[reg::RCX] = 0x8000_1000;
        st.gpr[reg::RDX] = 5;
        st.gpr[reg::R11] = 0x77;
        let c = Call::read(&st, Gate::Int80);
        assert_eq!(c.nr, 4);
        assert_eq!(&c.args[..3], &[1, 0x8000_1000, 5]);
        complete(
            &mut st,
            Gate::Int80,
            0x1002,
            crate::abi::neg(crate::abi::errno::EBADF),
        );
        assert_eq!(st.gpr[reg::RAX] as i64, -9);
        assert_eq!(st.gpr[reg::RCX], 0x8000_1000);
        assert_eq!(st.gpr[reg::R11], 0x77);
        complete(&mut st, Gate::Int80, 0x1002, 0x8000_0000);
        assert_eq!(st.gpr[reg::RAX], 0x8000_0000);
    }

    #[test]
    fn gates_decode_from_their_two_bytes() {
        assert_eq!(Gate::from_bytes([0x0f, 0x05]), Some(Gate::Syscall));
        assert_eq!(Gate::from_bytes([0xcd, 0x80]), Some(Gate::Int80));
        assert_eq!(Gate::from_bytes([0x0f, 0x34]), Some(Gate::Sysenter));
        assert_eq!(Gate::from_bytes([0xcd, 0x2e]), None);
    }

    #[test]
    fn rflags_from_split_state() {
        let st = CpuState {
            nzcv: (1 << 31) | (1 << 29) | (1 << 28),
            pf: 0b1, // odd parity -> PF clear
            af: 0x10,
            eflags_sys: 1 << 21, // ID
            ..CpuState::default()
        };
        let f = rflags_image(&st);
        assert_eq!(
            f,
            rflags::FIXED1
                | rflags::IF
                | rflags::SF
                | rflags::CF
                | rflags::OF
                | rflags::AF
                | (1 << 21)
        );
    }

    #[test]
    fn clone3_args() {
        let mut b = [0u8; 88];
        let put =
            |b: &mut [u8; 88], o: usize, v: u64| b[o..o + 8].copy_from_slice(&v.to_le_bytes());
        // A glibc pthread_create: CLONE_VM|FS|FILES|SIGHAND|THREAD|SYSVSEM|
        // SETTLS|PARENT_SETTID|CHILD_CLEARTID, stack [0x7000_0000, +1 MiB).
        put(&mut b, 0, 0x3d0f00);
        put(&mut b, 16, 0x7000_1000);
        put(&mut b, 24, 0x7000_2000);
        put(&mut b, 40, 0x7000_0000);
        put(&mut b, 48, 0x10_0000);
        put(&mut b, 56, 0x7fff_0000);
        let a = CloneArgs::from_clone3(&b).unwrap();
        assert_eq!(a.flags, 0x3d0f00);
        assert_eq!(a.newsp, 0x7010_0000, "stack + stack_size");
        assert_eq!(
            (a.child_tid, a.parent_tid, a.tls),
            (0x7000_1000, 0x7000_2000, 0x7fff_0000)
        );
        // fork via clone3: exit_signal = SIGCHLD, no stack.
        let mut f = [0u8; 64];
        f[32..40].copy_from_slice(&17u64.to_le_bytes());
        let a = CloneArgs::from_clone3(&f).unwrap();
        assert_eq!((a.flags, a.newsp), (17, 0));
        use crate::abi::errno::{E2BIG, EINVAL, ENOSYS};
        assert_eq!(
            CloneArgs::from_clone3(&f[..56]),
            Err(EINVAL),
            "shorter than VER0"
        );
        let mut p = b;
        put(&mut p, 0, 0x1000); // CLONE_PIDFD: let glibc fall back
        assert_eq!(CloneArgs::from_clone3(&p), Err(ENOSYS));
        let mut s = b;
        put(&mut s, 48, 0); // stack without a size
        assert_eq!(CloneArgs::from_clone3(&s), Err(EINVAL));
        let mut big = vec![0u8; 96];
        big[90] = 1;
        assert_eq!(CloneArgs::from_clone3(&big), Err(E2BIG));
        // CLONE_CLEAR_SIGHAND survives for the fork path, never reaches the
        // host clone, and can't come with CLONE_SIGHAND.
        let mut c = [0u8; 88];
        c[..64].copy_from_slice(&f);
        put(&mut c, 0, CLONE_CLEAR_SIGHAND);
        let a = CloneArgs::from_clone3(&c).unwrap();
        assert_eq!(a.flags, CLONE_CLEAR_SIGHAND | 17);
        assert_eq!(a.to_aarch64()[0], 17);
        put(&mut c, 0, CLONE_CLEAR_SIGHAND | 0x800);
        assert_eq!(CloneArgs::from_clone3(&c), Err(EINVAL));
    }

    #[test]
    fn set_rflags_inverts_rflags_image() {
        for f in [0u64, 0x8d5, 0x4c6, 0xfd7, 0x24_0ad5] {
            let mut st = CpuState::default();
            set_rflags(&mut st, f | rflags::FIXED1 | rflags::IF, u64::MAX);
            let want = (f & (0xcd5 | 0x0400 | (1 << 8) | (1 << 14) | (1 << 18) | (1 << 21)))
                | rflags::FIXED1
                | rflags::IF;
            assert_eq!(rflags_image(&st), want, "{f:#x}");
        }
        // System bits outside the mask stay.
        let mut st = CpuState {
            eflags_sys: 1 << 21,
            ..CpuState::default()
        };
        set_rflags(&mut st, 0, 1 << 8);
        assert_eq!(st.eflags_sys, 1 << 21);
    }

    #[test]
    fn clone_tls_and_child_tid_swap_on_aarch64() {
        let a = CloneArgs::from_x86_64([0x3d0f00, 0x7000, 0x10, 0x20, 0x30, 0]);
        assert_eq!(a.child_tid, 0x20);
        assert_eq!(a.tls, 0x30);
        assert_eq!(a.to_aarch64(), [0x3d0f00, 0x7000, 0x10, 0x30, 0x20]);
        let b = CloneArgs::from_i386([1, 2, 3, 4, 5, 0]);
        assert_eq!((b.tls, b.child_tid), (4, 5));
    }
}
