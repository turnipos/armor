//! i386 Linux syscall ABI (`arch/x86/entry/syscalls/syscall_32.tbl`) for
//! 32-bit guests (`docs/linux-elf.md` §6.6): numbers, the calls whose
//! arguments mean the same as an x86-64 call once zero-extended (they run
//! through the x86-64 translator: RootFS paths, `O_*` flags, maps, ...),
//! and the 32-bit structs the other calls convert.
//!
//! Register contract (`int 0x80`, and `sysenter` through the vDSO's
//! `__kernel_vsyscall`): number in `eax`, arguments in `ebx, ecx, edx, esi,
//! edi, ebp` (`sysenter`: the sixth is at `[ebp]`, the vDSO pushed the
//! caller's `ebp` there), result in `eax`. 64-bit file offsets and lengths
//! arrive as `(low, high)` register pairs.

macro_rules! syscalls32 {
    ($($name:ident = $nr:literal,)*) => {
        /// `__NR_*` for i386.
        pub mod nr {
            $(pub const $name: u64 = $nr;)*
        }
        /// `(number, NAME)`.
        pub const NAMES: &[(u64, &str)] = &[$(($nr, stringify!($name)),)*];
    };
}

syscalls32! {
    EXIT = 1, FORK = 2, READ = 3, WRITE = 4, OPEN = 5, CLOSE = 6, WAITPID = 7, CREAT = 8,
    LINK = 9, UNLINK = 10, EXECVE = 11, CHDIR = 12, TIME = 13, MKNOD = 14, CHMOD = 15,
    LSEEK = 19, GETPID = 20, PTRACE = 26, ACCESS = 33, SYNC = 36, KILL = 37, RENAME = 38, MKDIR = 39,
    RMDIR = 40, DUP = 41, PIPE = 42, TIMES = 43, BRK = 45, IOCTL = 54, FCNTL = 55,
    SETPGID = 57, UMASK = 60, DUP2 = 63, GETPPID = 64, GETPGRP = 65, SETSID = 66,
    GETTIMEOFDAY = 78, SYMLINK = 83, READLINK = 85, MMAP = 90, MUNMAP = 91,
    TRUNCATE = 92, FTRUNCATE = 93, FCHMOD = 94, STATFS = 99, FSTATFS = 100,
    SOCKETCALL = 102, SETITIMER = 104, GETITIMER = 105, WAIT4 = 114, SYSINFO = 116,
    FSYNC = 118, SIGRETURN = 119, CLONE = 120, UNAME = 122, MODIFY_LDT = 123,
    MPROTECT = 125, GETPGID = 132, FCHDIR = 133, PERSONALITY = 136, LLSEEK = 140,
    GETDENTS = 141, NEWSELECT = 142, FLOCK = 143, MSYNC = 144, READV = 145, WRITEV = 146,
    GETSID = 147, FDATASYNC = 148, SCHED_YIELD = 158, NANOSLEEP = 162, MREMAP = 163,
    POLL = 168, PRCTL = 172, RT_SIGRETURN = 173, RT_SIGACTION = 174, RT_SIGPROCMASK = 175,
    RT_SIGPENDING = 176, RT_SIGTIMEDWAIT = 177, RT_SIGQUEUEINFO = 178, RT_SIGSUSPEND = 179,
    PREAD64 = 180, PWRITE64 = 181, GETCWD = 183, CAPGET = 184, SIGALTSTACK = 186,
    VFORK = 190, UGETRLIMIT = 191, MMAP2 = 192, TRUNCATE64 = 193, FTRUNCATE64 = 194,
    STAT64 = 195, LSTAT64 = 196, FSTAT64 = 197, LCHOWN32 = 198, GETUID32 = 199,
    GETGID32 = 200, GETEUID32 = 201, GETEGID32 = 202, GETGROUPS32 = 205, FCHOWN32 = 207,
    SETRESUID32 = 208, GETRESUID32 = 209, SETRESGID32 = 210, GETRESGID32 = 211,
    CHOWN32 = 212, SETUID32 = 213, SETGID32 = 214, MINCORE = 218, MADVISE = 219,
    GETDENTS64 = 220, FCNTL64 = 221, GETTID = 224, TKILL = 238, FUTEX = 240,
    SCHED_SETAFFINITY = 241, SCHED_GETAFFINITY = 242, SET_THREAD_AREA = 243,
    GET_THREAD_AREA = 244, EXIT_GROUP = 252, EPOLL_CREATE = 254, EPOLL_CTL = 255,
    EPOLL_WAIT = 256, SET_TID_ADDRESS = 258, CLOCK_GETTIME = 265, CLOCK_GETRES = 266,
    CLOCK_NANOSLEEP = 267, STATFS64 = 268, FSTATFS64 = 269, TGKILL = 270, WAITID = 284,
    INOTIFY_INIT = 291, INOTIFY_ADD_WATCH = 292, INOTIFY_RM_WATCH = 293, OPENAT = 295,
    MKDIRAT = 296, MKNODAT = 297, FCHOWNAT = 298, FSTATAT64 = 300, UNLINKAT = 301,
    RENAMEAT = 302, LINKAT = 303, SYMLINKAT = 304, READLINKAT = 305, FCHMODAT = 306,
    FACCESSAT = 307, PSELECT6 = 308, PPOLL = 309, SET_ROBUST_LIST = 311, GETCPU = 318,
    EPOLL_PWAIT = 319, UTIMENSAT = 320, TIMERFD_CREATE = 322, EVENTFD = 323,
    FALLOCATE = 324, SIGNALFD4 = 327, EVENTFD2 = 328, EPOLL_CREATE1 = 329, DUP3 = 330,
    PIPE2 = 331, INOTIFY_INIT1 = 332, PRLIMIT64 = 340, SECCOMP = 354, GETRANDOM = 355, MEMFD_CREATE = 356,
    SOCKET = 359, SOCKETPAIR = 360, BIND = 361, CONNECT = 362, LISTEN = 363, ACCEPT4 = 364,
    GETSOCKOPT = 365, SETSOCKOPT = 366, GETSOCKNAME = 367, GETPEERNAME = 368, SENDTO = 369,
    SENDMSG = 370, RECVFROM = 371, RECVMSG = 372, SHUTDOWN = 373, MEMBARRIER = 375,
    STATX = 383, ARCH_PRCTL = 384, CLOCK_GETTIME64 = 403, CLOCK_GETRES_TIME64 = 406,
    CLOCK_NANOSLEEP_TIME64 = 407, PSELECT6_TIME64 = 413, PPOLL_TIME64 = 414,
    RT_SIGTIMEDWAIT_TIME64 = 421, FUTEX_TIME64 = 422, CLONE3 = 435, CLOSE_RANGE = 436,
    OPENAT2 = 437, FACCESSAT2 = 439,
}

/// Syscall name for `--strace`.
pub fn name(n: u64) -> Option<String> {
    NAMES
        .iter()
        .find(|&&(k, _)| k == n)
        .map(|&(_, s)| s.to_ascii_lowercase())
}

/// i386 calls that mean exactly an x86-64 call once their 32-bit arguments
/// are zero-extended: same argument order and meaning, and every struct
/// behind a pointer has the same layout on both (or is a byte buffer, a
/// path, a scalar, an `fd_set`, a `pollfd`, a 12-byte `epoll_event`, a
/// `sockaddr`, `siginfo_t`, `statx`, `linux_dirent64`, `rlimit64`,
/// `utsname`, a 64-bit `timespec`, an 8-byte signal set). Never a call
/// that reads or writes a `siginfo_t` (its i386 union starts at 12).
pub const SAME_AS_X64: &[(u64, u64)] = {
    use super::x86_64::nr as x;
    &[
        (nr::EXIT, x::EXIT),
        (nr::READ, x::READ),
        (nr::WRITE, x::WRITE),
        (nr::OPEN, x::OPEN),
        (nr::CLOSE, x::CLOSE),
        (nr::CREAT, x::CREAT),
        (nr::LINK, x::LINK),
        (nr::UNLINK, x::UNLINK),
        (nr::CHDIR, x::CHDIR),
        (nr::MKNOD, x::MKNOD),
        (nr::CHMOD, x::CHMOD),
        (nr::GETPID, x::GETPID),
        (nr::ACCESS, x::ACCESS),
        (nr::SYNC, x::SYNC),
        (nr::KILL, x::KILL),
        (nr::RENAME, x::RENAME),
        (nr::MKDIR, x::MKDIR),
        (nr::RMDIR, x::RMDIR),
        (nr::DUP, x::DUP),
        (nr::PIPE, x::PIPE),
        (nr::BRK, x::BRK),
        (nr::SETPGID, x::SETPGID),
        (nr::UMASK, x::UMASK),
        (nr::DUP2, x::DUP2),
        (nr::GETPPID, x::GETPPID),
        (nr::GETPGRP, x::GETPGRP),
        (nr::SETSID, x::SETSID),
        (nr::SYMLINK, x::SYMLINK),
        (nr::READLINK, x::READLINK),
        (nr::MUNMAP, x::MUNMAP),
        (nr::FCHMOD, x::FCHMOD),
        (nr::FSYNC, x::FSYNC),
        (nr::UNAME, x::UNAME),
        (nr::MPROTECT, x::MPROTECT),
        (nr::GETPGID, x::GETPGID),
        (nr::FCHDIR, x::FCHDIR),
        (nr::PERSONALITY, x::PERSONALITY),
        (nr::FLOCK, x::FLOCK),
        (nr::MSYNC, x::MSYNC),
        (nr::GETSID, x::GETSID),
        (nr::FDATASYNC, x::FDATASYNC),
        (nr::SCHED_YIELD, x::SCHED_YIELD),
        (nr::MREMAP, x::MREMAP),
        (nr::POLL, x::POLL),
        (nr::PRCTL, x::PRCTL),
        (nr::RT_SIGPROCMASK, x::RT_SIGPROCMASK),
        (nr::RT_SIGPENDING, x::RT_SIGPENDING),
        (nr::RT_SIGSUSPEND, x::RT_SIGSUSPEND),
        (nr::GETCWD, x::GETCWD),
        (nr::CAPGET, x::CAPGET),
        (nr::LCHOWN32, x::LCHOWN),
        (nr::GETUID32, x::GETUID),
        (nr::GETGID32, x::GETGID),
        (nr::GETEUID32, x::GETEUID),
        (nr::GETEGID32, x::GETEGID),
        (nr::GETGROUPS32, x::GETGROUPS),
        (nr::FCHOWN32, x::FCHOWN),
        (nr::SETRESUID32, x::SETRESUID),
        (nr::GETRESUID32, x::GETRESUID),
        (nr::SETRESGID32, x::SETRESGID),
        (nr::GETRESGID32, x::GETRESGID),
        (nr::CHOWN32, x::CHOWN),
        (nr::SETUID32, x::SETUID),
        (nr::SETGID32, x::SETGID),
        (nr::MINCORE, x::MINCORE),
        (nr::MADVISE, x::MADVISE),
        (nr::GETDENTS64, x::GETDENTS64),
        (nr::GETTID, x::GETTID),
        (nr::TKILL, x::TKILL),
        (nr::SCHED_SETAFFINITY, x::SCHED_SETAFFINITY),
        (nr::SCHED_GETAFFINITY, x::SCHED_GETAFFINITY),
        (nr::EXIT_GROUP, x::EXIT_GROUP),
        (nr::EPOLL_CREATE, x::EPOLL_CREATE),
        (nr::EPOLL_CTL, x::EPOLL_CTL),
        (nr::EPOLL_WAIT, x::EPOLL_WAIT),
        (nr::EPOLL_PWAIT, x::EPOLL_PWAIT),
        (nr::SET_TID_ADDRESS, x::SET_TID_ADDRESS),
        (nr::TGKILL, x::TGKILL),
        (nr::INOTIFY_INIT, x::INOTIFY_INIT),
        (nr::INOTIFY_ADD_WATCH, x::INOTIFY_ADD_WATCH),
        (nr::INOTIFY_RM_WATCH, x::INOTIFY_RM_WATCH),
        (nr::OPENAT, x::OPENAT),
        (nr::MKDIRAT, x::MKDIRAT),
        (nr::MKNODAT, x::MKNODAT),
        (nr::FCHOWNAT, x::FCHOWNAT),
        (nr::UNLINKAT, x::UNLINKAT),
        (nr::RENAMEAT, x::RENAMEAT),
        (nr::LINKAT, x::LINKAT),
        (nr::SYMLINKAT, x::SYMLINKAT),
        (nr::READLINKAT, x::READLINKAT),
        (nr::FCHMODAT, x::FCHMODAT),
        (nr::FACCESSAT, x::FACCESSAT),
        (nr::FACCESSAT2, x::FACCESSAT2),
        (nr::EVENTFD, x::EVENTFD),
        (nr::SIGNALFD4, x::SIGNALFD4),
        (nr::EVENTFD2, x::EVENTFD2),
        (nr::EPOLL_CREATE1, x::EPOLL_CREATE1),
        (nr::DUP3, x::DUP3),
        (nr::PIPE2, x::PIPE2),
        (nr::INOTIFY_INIT1, x::INOTIFY_INIT1),
        (nr::PRLIMIT64, x::PRLIMIT64),
        (nr::GETCPU, x::GETCPU),
        (nr::TIMERFD_CREATE, x::TIMERFD_CREATE),
        (nr::MEMFD_CREATE, x::MEMFD_CREATE),
        // `sock_fprog` is 8 bytes on i386: `Process::seccomp_call` reads
        // it by the guest's bitness.
        (nr::SECCOMP, x::SECCOMP),
        // The tracer's word size and layouts follow `Process::i386`.
        (nr::PTRACE, x::PTRACE),
        (nr::GETRANDOM, x::GETRANDOM),
        (nr::SOCKET, x::SOCKET),
        (nr::SOCKETPAIR, x::SOCKETPAIR),
        (nr::BIND, x::BIND),
        (nr::CONNECT, x::CONNECT),
        (nr::LISTEN, x::LISTEN),
        (nr::ACCEPT4, x::ACCEPT4),
        (nr::GETSOCKOPT, x::GETSOCKOPT),
        (nr::SETSOCKOPT, x::SETSOCKOPT),
        (nr::GETSOCKNAME, x::GETSOCKNAME),
        (nr::GETPEERNAME, x::GETPEERNAME),
        (nr::SENDTO, x::SENDTO),
        (nr::RECVFROM, x::RECVFROM),
        (nr::SHUTDOWN, x::SHUTDOWN),
        (nr::MEMBARRIER, x::MEMBARRIER),
        (nr::STATX, x::STATX),
        (nr::CLOCK_GETTIME64, x::CLOCK_GETTIME),
        (nr::CLOCK_GETRES_TIME64, x::CLOCK_GETRES),
        (nr::CLOCK_NANOSLEEP_TIME64, x::CLOCK_NANOSLEEP),
        (nr::PPOLL_TIME64, x::PPOLL),
        (nr::FUTEX_TIME64, x::FUTEX),
        (nr::CLOSE_RANGE, x::CLOSE_RANGE),
        (nr::OPENAT2, x::OPENAT2),
    ]
};

/// The x86-64 call an i386 call maps to, if it maps directly.
pub fn same_as_x64(n: u64) -> Option<u64> {
    SAME_AS_X64.iter().find(|p| p.0 == n).map(|p| p.1)
}

/// A 64-bit value from an i386 `(low, high)` register pair.
pub const fn pair(lo: u64, hi: u64) -> u64 {
    (lo & 0xffff_ffff) | (hi << 32)
}

/// A little-endian `u32` at `o`.
pub fn u32_at(b: &[u8], o: usize) -> u32 {
    u32::from_le_bytes(b[o..o + 4].try_into().unwrap_or([0; 4]))
}

/// i386 kernel `struct sigaction` for `rt_sigaction` (20 bytes):
/// `handler`, `flags`, `restorer` (`u32` each), `mask` (`u64` at 12).
pub fn sigaction_from_i386(b: &[u8; 20]) -> super::signal::KernelSigaction {
    super::signal::KernelSigaction {
        handler: u64::from(u32_at(b, 0)),
        flags: u64::from(u32_at(b, 4)),
        restorer: u64::from(u32_at(b, 8)),
        mask: u64::from_le_bytes(b[12..20].try_into().unwrap_or([0; 8])),
    }
}

pub fn sigaction_to_i386(a: &super::signal::KernelSigaction) -> [u8; 20] {
    let mut b = [0u8; 20];
    b[0..4].copy_from_slice(&(a.handler as u32).to_le_bytes());
    b[4..8].copy_from_slice(&(a.flags as u32).to_le_bytes());
    b[8..12].copy_from_slice(&(a.restorer as u32).to_le_bytes());
    b[12..20].copy_from_slice(&a.mask.to_le_bytes());
    b
}

/// `struct user_desc` (`set_thread_area`, `clone`'s TLS on i386; 16 bytes).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct UserDesc {
    /// GDT index; `u32::MAX` asks the kernel to pick a free TLS slot.
    pub entry_number: u32,
    pub base_addr: u32,
    pub limit: u32,
    /// `seg_32bit:1, contents:2, read_exec_only:1, limit_in_pages:1,
    /// seg_not_present:1, useable:1, lm:1`.
    pub flags: u32,
}

impl UserDesc {
    pub fn from_bytes(b: &[u8; 16]) -> UserDesc {
        UserDesc {
            entry_number: u32_at(b, 0),
            base_addr: u32_at(b, 4),
            limit: u32_at(b, 8),
            flags: u32_at(b, 12),
        }
    }

    pub fn to_bytes(self) -> [u8; 16] {
        let mut b = [0u8; 16];
        for (i, v) in [self.entry_number, self.base_addr, self.limit, self.flags]
            .into_iter()
            .enumerate()
        {
            b[4 * i..4 * i + 4].copy_from_slice(&v.to_le_bytes());
        }
        b
    }

    /// An empty descriptor (`LDT_empty`): clears the slot.
    pub fn is_empty(&self) -> bool {
        self.base_addr == 0 && self.limit == 0 && (self.flags & !(1 << 5)) == 0
    }
}

/// The TLS slots of the GDT a compat (i386-on-x86-64) task sees:
/// `GDT_ENTRY_TLS_MIN` = 12 .. 14. Selector = index * 8 + 3.
pub const TLS_MIN: u32 = 12;
pub const TLS_ENTRIES: u32 = 3;

/// One thread's TLS GDT slots (`set_thread_area`, `%gs` loads).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Tls {
    pub slots: [Option<UserDesc>; TLS_ENTRIES as usize],
    /// The real slot behind [`FS_ALIAS`] (see there).
    pub fs_alias: Option<u32>,
}

/// GDT entry `armor-core` makes `%fs` look like: it answers `mov %fs, r`
/// with WoW64's 0x53 (entry 10, which Linux never hands out). i386 Wine
/// reads `%fs`, takes a GDT selector as one the preloader already set up,
/// and calls `set_thread_area` with entry 10 for its TEB; Armor backs that
/// entry with a free TLS slot so the `mov %esi, %fs` that follows finds it.
pub const FS_ALIAS: u32 = 0x53 >> 3;

/// glibc's i386 `pthread_create` fills `user_desc.entry_number` from
/// `mov %gs, r >> 3`. `armor-core` answers selector reads with WoW64's flat
/// constants (GS reads 0x2b, entry 5), so an entry of 5 means "the slot the
/// thread's %gs holds" (`gs`, the selector Armor tracks).
pub fn clone_tls_entry(entry: u32, gs: u16) -> u32 {
    let slot = u32::from(gs >> 3);
    if entry == 0x2b >> 3 && (TLS_MIN..TLS_MIN + TLS_ENTRIES).contains(&slot) {
        slot
    } else {
        entry
    }
}

impl Tls {
    /// `set_thread_area`: install `d` (a free slot for `entry_number ==
    /// -1`); returns the slot index used.
    pub fn set(&mut self, mut d: UserDesc) -> Result<u32, i64> {
        let idx = if d.entry_number == u32::MAX {
            (0..TLS_ENTRIES)
                .find(|&i| self.slots[i as usize].is_none())
                .map(|i| i + TLS_MIN)
                .ok_or(super::errno::ESRCH)?
        } else if d.entry_number == FS_ALIAS {
            let real = match self.fs_alias {
                Some(r) => r,
                None => (0..TLS_ENTRIES)
                    .find(|&i| self.slots[i as usize].is_none())
                    .map(|i| i + TLS_MIN)
                    .ok_or(super::errno::ESRCH)?,
            };
            self.fs_alias = Some(real);
            let mut r = d;
            r.entry_number = real;
            self.slots[(real - TLS_MIN) as usize] = if r.is_empty() { None } else { Some(r) };
            return Ok(FS_ALIAS);
        } else {
            d.entry_number
        };
        if !(TLS_MIN..TLS_MIN + TLS_ENTRIES).contains(&idx) {
            return Err(super::errno::EINVAL);
        }
        d.entry_number = idx;
        self.slots[(idx - TLS_MIN) as usize] = if d.is_empty() { None } else { Some(d) };
        Ok(idx)
    }

    pub fn get(&self, idx: u32) -> Option<UserDesc> {
        let idx = if idx == FS_ALIAS { self.fs_alias? } else { idx };
        idx.checked_sub(TLS_MIN)
            .and_then(|i| self.slots.get(i as usize).copied().flatten())
            .map(|mut d| {
                if Some(d.entry_number) == self.fs_alias && idx != d.entry_number {
                    d.entry_number = FS_ALIAS;
                }
                d
            })
    }

    /// Base address a selector load gives (`mov %ax, %gs`); `None` = #GP.
    /// The null selector loads base 0.
    pub fn base_for_selector(&self, sel: u16) -> Option<u64> {
        if sel & !3 == 0 {
            return Some(0);
        }
        if sel & 4 != 0 {
            return None; // LDT selectors: not supported
        }
        self.get(u32::from(sel >> 3))
            .map(|d| u64::from(d.base_addr))
    }
}

/// `struct iovec` on i386: `{ u32 base, u32 len }`.
pub fn iovecs_from_i386(b: &[u8]) -> Vec<(u64, u64)> {
    b.as_chunks::<8>()
        .0
        .iter()
        .map(|c| (u64::from(u32_at(c, 0)), u64::from(u32_at(c, 4))))
        .collect()
}

/// i386 `struct msghdr` (28 bytes): name, namelen, iov, iovlen, control,
/// controllen, flags (all 32-bit).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Msghdr32 {
    pub name: u32,
    pub namelen: u32,
    pub iov: u32,
    pub iovlen: u32,
    pub control: u32,
    pub controllen: u32,
    pub flags: u32,
}

impl Msghdr32 {
    pub fn from_bytes(b: &[u8; 28]) -> Msghdr32 {
        Msghdr32 {
            name: u32_at(b, 0),
            namelen: u32_at(b, 4),
            iov: u32_at(b, 8),
            iovlen: u32_at(b, 12),
            control: u32_at(b, 16),
            controllen: u32_at(b, 20),
            flags: u32_at(b, 24),
        }
    }
}

/// i386 `cmsghdr` is `{ u32 len; i32 level; i32 type; }` (12 bytes, 4-byte
/// aligned), the host's 16 bytes and 8-byte aligned: control messages are
/// rewritten record by record (`sendmsg`). Returns host-layout bytes.
pub fn cmsgs_i386_to_host(b: &[u8]) -> Vec<u8> {
    let mut out = Vec::new();
    let mut o = 0;
    while o + 12 <= b.len() {
        let len = u32_at(b, o) as usize;
        if len < 12 || o + len > b.len() {
            break;
        }
        let data = &b[o + 12..o + len];
        out.extend_from_slice(&((16 + data.len()) as u64).to_le_bytes());
        out.extend_from_slice(&b[o + 4..o + 12]);
        out.extend_from_slice(data);
        out.resize((out.len() + 7) & !7, 0);
        o += (len + 3) & !3;
    }
    out
}

/// Host control messages back to i386 layout (`recvmsg`).
pub fn cmsgs_host_to_i386(b: &[u8]) -> Vec<u8> {
    let mut out = Vec::new();
    let mut o = 0;
    while o + 16 <= b.len() {
        let len = u64::from_le_bytes(b[o..o + 8].try_into().unwrap_or([0; 8])) as usize;
        if len < 16 || o + len > b.len() {
            break;
        }
        let data = &b[o + 16..o + len];
        out.extend_from_slice(&((12 + data.len()) as u32).to_le_bytes());
        out.extend_from_slice(&b[o + 8..o + 16]);
        out.extend_from_slice(data);
        out.resize((out.len() + 3) & !3, 0);
        o += (len + 7) & !7;
    }
    out
}

/// `socketcall(call, args)`: the multiplexed call → the x86-64 call and how
/// many `u32` arguments it reads from `args` (`net/socket.c` `nargs`).
pub fn socketcall(call: u64) -> Option<(u64, usize)> {
    use super::x86_64::nr as x;
    Some(match call {
        1 => (x::SOCKET, 3),
        2 => (x::BIND, 3),
        3 => (x::CONNECT, 3),
        4 => (x::LISTEN, 2),
        5 => (x::ACCEPT, 3),
        6 => (x::GETSOCKNAME, 3),
        7 => (x::GETPEERNAME, 3),
        8 => (x::SOCKETPAIR, 4),
        9 => (x::SENDTO, 4),    // send: sendto(fd, buf, len, flags, NULL, 0)
        10 => (x::RECVFROM, 4), // recv: recvfrom(fd, buf, len, flags, NULL, NULL)
        11 => (x::SENDTO, 6),
        12 => (x::RECVFROM, 6),
        13 => (x::SHUTDOWN, 2),
        14 => (x::SETSOCKOPT, 5),
        15 => (x::GETSOCKOPT, 5),
        16 => (x::SENDMSG, 3),
        17 => (x::RECVMSG, 3),
        18 => (x::ACCEPT4, 4),
        _ => return None,
    })
}

/// i386 `struct timespec` (32-bit `time_t`) → a 64-bit one.
pub fn timespec32_to_64(b: &[u8; 8]) -> [u8; 16] {
    let mut o = [0u8; 16];
    o[..8].copy_from_slice(&i64::from(u32_at(b, 0) as i32).to_le_bytes());
    o[8..].copy_from_slice(&i64::from(u32_at(b, 4) as i32).to_le_bytes());
    o
}

/// A 64-bit `timespec`/`timeval` → the i386 one (seconds truncated).
pub fn timespec64_to_32(b: &[u8; 16]) -> [u8; 8] {
    let s = i64::from_le_bytes(b[..8].try_into().unwrap_or([0; 8]));
    let n = i64::from_le_bytes(b[8..].try_into().unwrap_or([0; 8]));
    let mut o = [0u8; 8];
    o[..4].copy_from_slice(&(s as i32).to_le_bytes());
    o[4..].copy_from_slice(&(n as i32).to_le_bytes());
    o
}

/// i386 `struct rlimit` (`ugetrlimit`): two `u32`, `RLIM_INFINITY` saturated.
pub fn rlimit_to_i386(cur: u64, max: u64) -> [u8; 8] {
    let c = |v: u64| u32::try_from(v).unwrap_or(u32::MAX);
    let mut o = [0u8; 8];
    o[..4].copy_from_slice(&c(cur).to_le_bytes());
    o[4..].copy_from_slice(&c(max).to_le_bytes());
    o
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn numbers_and_names() {
        assert_eq!(nr::EXIT, 1);
        assert_eq!(nr::SOCKETCALL, 102);
        assert_eq!(nr::MMAP2, 192);
        assert_eq!(nr::STAT64, 195);
        assert_eq!(nr::SET_THREAD_AREA, 243);
        assert_eq!(nr::CLOCK_GETTIME64, 403);
        assert_eq!(nr::FUTEX_TIME64, 422);
        assert_eq!(name(nr::FSTATAT64).as_deref(), Some("fstatat64"));
        let mut seen = std::collections::BTreeSet::new();
        assert!(NAMES.iter().all(|&(n, _)| seen.insert(n)), "unique numbers");
        for n in [
            nr::WAITID,
            nr::RT_SIGTIMEDWAIT,
            nr::RT_SIGTIMEDWAIT_TIME64,
            nr::RT_SIGQUEUEINFO,
        ] {
            assert!(same_as_x64(n).is_none(), "{n}: siginfo layouts differ");
        }
        for &(a, b) in SAME_AS_X64 {
            assert!(name(a).is_some(), "i386 {a}");
            assert!(crate::abi::x86_64::name(b).is_some(), "x86-64 {b}");
        }
    }

    #[test]
    fn pairs_and_structs() {
        assert_eq!(pair(0xdead_beef, 0x1), 0x1_dead_beef);
        let a = crate::abi::signal::KernelSigaction {
            handler: 0x0804_9000,
            flags: 0x0400_0004,
            restorer: 0x0804_9100,
            mask: 1 << 10,
        };
        assert_eq!(sigaction_from_i386(&sigaction_to_i386(&a)), a);
        let d = UserDesc {
            entry_number: u32::MAX,
            base_addr: 0xf7f0_0000,
            limit: 0xfffff,
            flags: 0x51,
        };
        assert_eq!(UserDesc::from_bytes(&d.to_bytes()), d);
        let t = timespec32_to_64(&[0xff, 0xff, 0xff, 0x7f, 5, 0, 0, 0]);
        assert_eq!(i64::from_le_bytes(t[..8].try_into().unwrap()), 0x7fff_ffff);
        assert_eq!(timespec64_to_32(&t), [0xff, 0xff, 0xff, 0x7f, 5, 0, 0, 0]);
        assert_eq!(
            rlimit_to_i386(u64::MAX, 8 << 20),
            [0xff, 0xff, 0xff, 0xff, 0, 0, 0x80, 0]
        );
        assert_eq!(
            iovecs_from_i386(&[1, 0, 0, 0, 2, 0, 0, 0, 3, 0, 0, 0, 4, 0, 0, 0]),
            vec![(1, 2), (3, 4)]
        );
        assert_eq!(socketcall(1), Some((crate::abi::x86_64::nr::SOCKET, 3)));
        assert_eq!(socketcall(99), None);
    }

    #[test]
    fn clone_tls_entry_maps_the_flat_gs_read() {
        assert_eq!(clone_tls_entry(5, 12 * 8 + 3), 12);
        assert_eq!(clone_tls_entry(5, 0x2b), 5);
        assert_eq!(clone_tls_entry(13, 12 * 8 + 3), 13);
        assert_eq!(clone_tls_entry(u32::MAX, 12 * 8 + 3), u32::MAX);
    }

    #[test]
    fn fs_alias_backs_wines_entry_10() {
        let mut t = Tls::default();
        // glibc's %gs first (slot 12), then Wine's TEB through entry 10.
        let gs = UserDesc {
            entry_number: u32::MAX,
            base_addr: 0x1000,
            limit: 0xfffff,
            flags: 0x51,
        };
        assert_eq!(t.set(gs), Ok(12));
        let teb = UserDesc {
            entry_number: FS_ALIAS,
            base_addr: 0x7ffd_f000,
            limit: 0xfff,
            flags: 0x41,
        };
        assert_eq!(t.set(teb), Ok(FS_ALIAS));
        assert_eq!(t.base_for_selector(0x53), Some(0x7ffd_f000));
        assert_eq!(t.get(FS_ALIAS).map(|d| d.base_addr), Some(0x7ffd_f000));
        // Moving the TEB (a new thread's) reuses the same slot.
        let teb2 = UserDesc {
            base_addr: 0x7ffd_c000,
            ..teb
        };
        assert_eq!(t.set(teb2), Ok(FS_ALIAS));
        assert_eq!(t.base_for_selector(0x53), Some(0x7ffd_c000));
        assert_eq!(t.slots.iter().flatten().count(), 2);
        assert_eq!(t.base_for_selector(0x63), Some(0x1000));
    }

    #[test]
    fn tls_slots_and_selectors() {
        let mut t = Tls::default();
        let d = UserDesc {
            entry_number: u32::MAX,
            base_addr: 0xf7e0_0000,
            limit: 0xfffff,
            flags: 0x51,
        };
        assert_eq!(t.set(d), Ok(12));
        assert_eq!(t.set(d), Ok(13));
        // Selector 0x63 = index 12, RPL 3.
        assert_eq!(t.base_for_selector(0x63), Some(0xf7e0_0000));
        assert_eq!(t.base_for_selector(0), Some(0));
        assert_eq!(t.base_for_selector(0x7b), None, "index 15: no TLS slot");
        assert_eq!(t.base_for_selector(0x67), None, "LDT selectors");
        assert_eq!(
            t.set(UserDesc {
                entry_number: 12,
                flags: 1 << 5,
                ..UserDesc::default()
            }),
            Ok(12)
        );
        assert_eq!(t.base_for_selector(0x63), None, "cleared");
        assert_eq!(
            t.set(UserDesc {
                entry_number: 5,
                ..d
            }),
            Err(crate::abi::errno::EINVAL)
        );
    }

    #[test]
    fn cmsg_rewrite_both_ways() {
        // One SCM_RIGHTS with two fds: i386 length 12 + 8 = 20.
        let mut a = Vec::new();
        a.extend_from_slice(&20u32.to_le_bytes());
        a.extend_from_slice(&1i32.to_le_bytes()); // SOL_SOCKET
        a.extend_from_slice(&1i32.to_le_bytes()); // SCM_RIGHTS
        a.extend_from_slice(&7i32.to_le_bytes());
        a.extend_from_slice(&9i32.to_le_bytes());
        let h = cmsgs_i386_to_host(&a);
        assert_eq!(h.len(), 24);
        assert_eq!(u64::from_le_bytes(h[..8].try_into().unwrap()), 24);
        assert_eq!(&h[16..24], &a[12..20]);
        assert_eq!(cmsgs_host_to_i386(&h), a);
    }
}
