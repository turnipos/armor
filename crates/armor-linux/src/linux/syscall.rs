//! First-wave x86-64 Linux syscall translator (`docs/linux-elf.md` §6).
//!
//! Three kinds of calls:
//! - **pass**: same arguments and structs on both ABIs, only the number
//!   differs ([`PASS`]);
//! - **path**: a guest path goes through the RootFS overlay first ([`PATHS`]);
//! - **translated**: flags or structs differ, or Armor owns the resource
//!   (memory map, signals, threads, FS base, `execve`).
//!
//! Everything else returns `-ENOSYS` (logged under `--strace`).

use super::host::{MapChange, errno, sys};
use super::mem;
use super::signals;
use crate::abi::errno::*;
use crate::abi::flags::{self, mmap::Placement};
use crate::abi::signal::{KernelSigaction, StackT, sig};
use crate::abi::stat::{
    Aarch64Stat, EpollEventAarch64, EpollEventX86_64, aarch64_stat_to_x86_64_stat,
};
use crate::abi::x86_64::{CloneArgs, arch_prctl, nr, reg};
use crate::abi::{is_err, neg};
use crate::layout::{BRK_MAX, Layout, MAP_32BIT_HI, MAP_32BIT_LO, PAGE, page_up};
use crate::maps::{Mapping, Maps, Name, dev_split};
use crate::rootfs::{HostView, Resolved, RootFs, VirtualFile, cpuinfo_with};
use crate::vma::Vma;
use armor_core::state::CpuState;
use std::ffi::CString;
use std::path::PathBuf;
use std::sync::Mutex;

/// x86-64 number → aarch64 number, arguments forwarded unchanged.
pub const PASS: &[(u64, libc::c_long)] = &[
    (nr::WRITE, libc::SYS_write),
    (nr::CLOSE, libc::SYS_close),
    (nr::LSEEK, libc::SYS_lseek),
    (nr::IOCTL, libc::SYS_ioctl),
    (nr::PWRITE64, libc::SYS_pwrite64),
    (nr::WRITEV, libc::SYS_writev),
    (nr::SCHED_YIELD, libc::SYS_sched_yield),
    (nr::MSYNC, libc::SYS_msync),
    (nr::MINCORE, libc::SYS_mincore),
    (nr::DUP, libc::SYS_dup),
    (nr::DUP3, libc::SYS_dup3),
    (nr::PIPE2, libc::SYS_pipe2),
    (nr::NANOSLEEP, libc::SYS_nanosleep),
    (nr::GETITIMER, libc::SYS_getitimer),
    (nr::SETITIMER, libc::SYS_setitimer),
    (nr::GETPID, libc::SYS_getpid),
    (nr::GETTID, libc::SYS_gettid),
    (nr::GETPPID, libc::SYS_getppid),
    (nr::GETUID, libc::SYS_getuid),
    (nr::GETEUID, libc::SYS_geteuid),
    (nr::GETGID, libc::SYS_getgid),
    (nr::GETEGID, libc::SYS_getegid),
    (nr::GETRESUID, libc::SYS_getresuid),
    (nr::GETRESGID, libc::SYS_getresgid),
    (nr::GETGROUPS, libc::SYS_getgroups),
    (nr::SETPGID, libc::SYS_setpgid),
    (nr::GETPGID, libc::SYS_getpgid),
    (nr::GETSID, libc::SYS_getsid),
    (nr::SETSID, libc::SYS_setsid),
    (nr::SENDFILE, libc::SYS_sendfile),
    (nr::SOCKET, libc::SYS_socket),
    (nr::CONNECT, libc::SYS_connect),
    (nr::ACCEPT, libc::SYS_accept),
    (nr::ACCEPT4, libc::SYS_accept4),
    (nr::SENDTO, libc::SYS_sendto),
    (nr::SENDMSG, libc::SYS_sendmsg),
    (nr::SENDMMSG, libc::SYS_sendmmsg),
    (nr::SHUTDOWN, libc::SYS_shutdown),
    (nr::BIND, libc::SYS_bind),
    (nr::LISTEN, libc::SYS_listen),
    (nr::GETSOCKNAME, libc::SYS_getsockname),
    (nr::GETPEERNAME, libc::SYS_getpeername),
    (nr::SOCKETPAIR, libc::SYS_socketpair),
    (nr::SETSOCKOPT, libc::SYS_setsockopt),
    (nr::GETSOCKOPT, libc::SYS_getsockopt),
    (nr::KILL, libc::SYS_kill),
    (nr::TKILL, libc::SYS_tkill),
    (nr::TGKILL, libc::SYS_tgkill),
    (nr::FLOCK, libc::SYS_flock),
    (nr::FSYNC, libc::SYS_fsync),
    (nr::FDATASYNC, libc::SYS_fdatasync),
    (nr::FTRUNCATE, libc::SYS_ftruncate),
    (nr::FCHDIR, libc::SYS_fchdir),
    (nr::FCHMOD, libc::SYS_fchmod),
    (nr::FCHOWN, libc::SYS_fchown),
    (nr::UMASK, libc::SYS_umask),
    (nr::GETTIMEOFDAY, libc::SYS_gettimeofday),
    (nr::GETRUSAGE, libc::SYS_getrusage),
    (nr::SYSINFO, libc::SYS_sysinfo),
    (nr::TIMES, libc::SYS_times),
    (nr::FSTATFS, libc::SYS_fstatfs),
    (nr::GETPRIORITY, libc::SYS_getpriority),
    (nr::SETPRIORITY, libc::SYS_setpriority),
    (nr::SCHED_GETPARAM, libc::SYS_sched_getparam),
    (nr::SCHED_SETSCHEDULER, libc::SYS_sched_setscheduler),
    (nr::SCHED_GETSCHEDULER, libc::SYS_sched_getscheduler),
    (nr::SCHED_GET_PRIORITY_MAX, libc::SYS_sched_get_priority_max),
    (nr::SCHED_GET_PRIORITY_MIN, libc::SYS_sched_get_priority_min),
    (nr::SCHED_SETAFFINITY, libc::SYS_sched_setaffinity),
    (nr::SCHED_GETAFFINITY, libc::SYS_sched_getaffinity),
    (nr::CAPGET, libc::SYS_capget),
    (nr::FUTEX, libc::SYS_futex),
    (nr::GETDENTS64, libc::SYS_getdents64),
    (nr::FADVISE64, libc::SYS_fadvise64),
    (nr::CLOCK_GETTIME, libc::SYS_clock_gettime),
    (nr::CLOCK_GETRES, libc::SYS_clock_getres),
    (nr::CLOCK_NANOSLEEP, libc::SYS_clock_nanosleep),
    (nr::TIMER_CREATE, libc::SYS_timer_create),
    (nr::TIMER_SETTIME, libc::SYS_timer_settime),
    (nr::TIMER_GETTIME, libc::SYS_timer_gettime),
    (nr::TIMER_DELETE, libc::SYS_timer_delete),
    (nr::PSELECT6, libc::SYS_pselect6),
    (nr::PPOLL, libc::SYS_ppoll),
    (nr::SPLICE, libc::SYS_splice),
    (nr::TIMERFD_CREATE, libc::SYS_timerfd_create),
    (nr::TIMERFD_SETTIME, libc::SYS_timerfd_settime),
    (nr::TIMERFD_GETTIME, libc::SYS_timerfd_gettime),
    (nr::EVENTFD2, libc::SYS_eventfd2),
    (nr::EPOLL_CREATE1, libc::SYS_epoll_create1),
    (nr::INOTIFY_INIT1, libc::SYS_inotify_init1),
    (nr::INOTIFY_RM_WATCH, libc::SYS_inotify_rm_watch),
    (nr::FALLOCATE, libc::SYS_fallocate),
    (nr::PWRITEV, libc::SYS_pwritev),
    (nr::PRLIMIT64, libc::SYS_prlimit64),
    (nr::GETCPU, libc::SYS_getcpu),
    (nr::MEMFD_CREATE, libc::SYS_memfd_create),
    (nr::MEMBARRIER, libc::SYS_membarrier),
    (nr::COPY_FILE_RANGE, libc::SYS_copy_file_range),
    (nr::PWRITEV2, libc::SYS_pwritev2),
    (nr::PIDFD_OPEN, libc::SYS_pidfd_open),
    (nr::PIDFD_SEND_SIGNAL, libc::SYS_pidfd_send_signal),
    (nr::PIDFD_GETFD, libc::SYS_pidfd_getfd),
    (nr::CLOSE_RANGE, libc::SYS_close_range),
    // Wine/wineserver and friends (5c audit): same structs on both ABIs.
    (nr::GETRLIMIT, libc::SYS_getrlimit),
    (nr::SETRLIMIT, libc::SYS_setrlimit),
    (nr::PERSONALITY, libc::SYS_personality),
    (nr::PROCESS_VM_READV, libc::SYS_process_vm_readv),
    (nr::SHMGET, libc::SYS_shmget),
    (nr::SHMCTL, libc::SYS_shmctl),
    (nr::SEMGET, libc::SYS_semget),
    (nr::SEMOP, libc::SYS_semop),
    (nr::SEMCTL, libc::SYS_semctl),
    (nr::MSGGET, libc::SYS_msgget),
    (nr::MSGSND, libc::SYS_msgsnd),
    (nr::MSGRCV, libc::SYS_msgrcv),
    (nr::MSGCTL, libc::SYS_msgctl),
    (nr::SIGNALFD4, libc::SYS_signalfd4),
    (nr::RT_SIGTIMEDWAIT, libc::SYS_rt_sigtimedwait),
    (nr::RT_SIGQUEUEINFO, libc::SYS_rt_sigqueueinfo),
    (nr::RT_TGSIGQUEUEINFO, libc::SYS_rt_tgsigqueueinfo),
    (nr::SYNC, libc::SYS_sync),
    (nr::SYNCFS, libc::SYS_syncfs),
    (nr::READAHEAD, libc::SYS_readahead),
    (nr::FGETXATTR, libc::SYS_fgetxattr),
    (nr::FSETXATTR, libc::SYS_fsetxattr),
    (nr::FLISTXATTR, libc::SYS_flistxattr),
    (nr::FREMOVEXATTR, libc::SYS_fremovexattr),
    (nr::TEE, libc::SYS_tee),
    (nr::VMSPLICE, libc::SYS_vmsplice),
    (nr::SYNC_FILE_RANGE, libc::SYS_sync_file_range),
    (nr::IOPRIO_SET, libc::SYS_ioprio_set),
    (nr::IOPRIO_GET, libc::SYS_ioprio_get),
    (nr::MLOCK, libc::SYS_mlock),
    (nr::MUNLOCK, libc::SYS_munlock),
    (nr::MLOCKALL, libc::SYS_mlockall),
    (nr::MUNLOCKALL, libc::SYS_munlockall),
    (nr::MLOCK2, libc::SYS_mlock2),
    (nr::SETUID, libc::SYS_setuid),
    (nr::SETGID, libc::SYS_setgid),
    (nr::SETREUID, libc::SYS_setreuid),
    (nr::SETREGID, libc::SYS_setregid),
    (nr::SETRESUID, libc::SYS_setresuid),
    (nr::SETRESGID, libc::SYS_setresgid),
    (nr::SETGROUPS, libc::SYS_setgroups),
    (nr::SETFSUID, libc::SYS_setfsuid),
    (nr::SETFSGID, libc::SYS_setfsgid),
    (nr::CAPSET, libc::SYS_capset),
    (nr::UNSHARE, libc::SYS_unshare),
    (nr::SETNS, libc::SYS_setns),
    (nr::KCMP, libc::SYS_kcmp),
    (nr::SCHED_SETPARAM, libc::SYS_sched_setparam),
    (nr::SCHED_RR_GET_INTERVAL, libc::SYS_sched_rr_get_interval),
    (nr::SCHED_SETATTR, libc::SYS_sched_setattr),
    (nr::SCHED_GETATTR, libc::SYS_sched_getattr),
    (nr::FUTEX_WAITV, libc::SYS_futex_waitv),
];

/// Where a path call's directory comes from.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Dir {
    /// An `*at` call: the dirfd is argument `n`.
    At(usize),
    /// No dirfd (`chdir`, `truncate`, xattrs): relative to the cwd.
    Cwd,
    /// A legacy x86 call with `n` arguments, forwarded to its `*at` form
    /// with `AT_FDCWD` prepended and the unused tail zeroed (`unlink` has
    /// one argument; `unlinkat`'s flags must not be the guest's `rsi`).
    Legacy(usize),
}

/// Path syscalls: `(x86 nr, host nr, path arg, directory)`.
const PATHS: &[(u64, libc::c_long, usize, Dir)] = &[
    (nr::STATX, libc::SYS_statx, 1, Dir::At(0)),
    (nr::MKDIRAT, libc::SYS_mkdirat, 1, Dir::At(0)),
    (nr::MKDIR, libc::SYS_mkdirat, 0, Dir::Legacy(2)),
    (nr::UNLINKAT, libc::SYS_unlinkat, 1, Dir::At(0)),
    (nr::UNLINK, libc::SYS_unlinkat, 0, Dir::Legacy(1)),
    (nr::FCHMODAT, libc::SYS_fchmodat, 1, Dir::At(0)),
    (nr::CHMOD, libc::SYS_fchmodat, 0, Dir::Legacy(2)),
    (nr::FCHOWNAT, libc::SYS_fchownat, 1, Dir::At(0)),
    (nr::CHOWN, libc::SYS_fchownat, 0, Dir::Legacy(3)),
    (nr::UTIMENSAT, libc::SYS_utimensat, 1, Dir::At(0)),
    (nr::FACCESSAT, libc::SYS_faccessat, 1, Dir::At(0)),
    (nr::FACCESSAT2, libc::SYS_faccessat2, 1, Dir::At(0)),
    (nr::ACCESS, libc::SYS_faccessat, 0, Dir::Legacy(2)),
    (nr::MKNODAT, libc::SYS_mknodat, 1, Dir::At(0)),
    (nr::MKNOD, libc::SYS_mknodat, 0, Dir::Legacy(3)),
    (nr::SYMLINKAT, libc::SYS_symlinkat, 2, Dir::At(1)),
    (nr::CHDIR, libc::SYS_chdir, 0, Dir::Cwd),
    (nr::TRUNCATE, libc::SYS_truncate, 0, Dir::Cwd),
    (nr::STATFS, libc::SYS_statfs, 0, Dir::Cwd),
    (
        nr::INOTIFY_ADD_WATCH,
        libc::SYS_inotify_add_watch,
        1,
        Dir::Cwd,
    ),
    (nr::GETXATTR, libc::SYS_getxattr, 0, Dir::Cwd),
    (nr::LGETXATTR, libc::SYS_lgetxattr, 0, Dir::Cwd),
    (nr::LISTXATTR, libc::SYS_listxattr, 0, Dir::Cwd),
    (nr::LLISTXATTR, libc::SYS_llistxattr, 0, Dir::Cwd),
    (nr::SETXATTR, libc::SYS_setxattr, 0, Dir::Cwd),
    (nr::LSETXATTR, libc::SYS_lsetxattr, 0, Dir::Cwd),
    (nr::REMOVEXATTR, libc::SYS_removexattr, 0, Dir::Cwd),
    (nr::LREMOVEXATTR, libc::SYS_lremovexattr, 0, Dir::Cwd),
];

/// O(1) lookup table for [`PASS`]: x86-64 syscall nr → aarch64 syscall nr (-1 if absent).
const PASS_LUT_LEN: usize = 512;
const PASS_LUT: [i16; PASS_LUT_LEN] = {
    let mut t = [-1i16; PASS_LUT_LEN];
    let mut i = 0;
    while i < PASS.len() {
        let (x, h) = PASS[i];
        if (x as usize) < PASS_LUT_LEN {
            t[x as usize] = h as i16;
        }
        i += 1;
    }
    t
};

/// O(1) lookup table for [`PATHS`]: x86-64 syscall nr → index in `PATHS` (-1 if absent).
const PATHS_LUT: [i8; PASS_LUT_LEN] = {
    let mut t = [-1i8; PASS_LUT_LEN];
    let mut i = 0;
    while i < PATHS.len() {
        let x = PATHS[i].0;
        if (x as usize) < PASS_LUT_LEN {
            t[x as usize] = i as i8;
        }
        i += 1;
    }
    t
};

/// Host calls that act on a symlink itself (no last-component follow).
const NOFOLLOW_CALLS: &[libc::c_long] = &[
    libc::SYS_unlinkat,
    libc::SYS_symlinkat,
    libc::SYS_lgetxattr,
    libc::SYS_llistxattr,
    libc::SYS_lsetxattr,
    libc::SYS_lremovexattr,
];

const AT_FDCWD: u64 = flags::at::AT_FDCWD as i64 as u64;
const CLONE_VM: u64 = 0x100;
const CLONE_VFORK: u64 = 0x4000;
const CLONE_THREAD: u64 = 0x10000;
const CLONE_SETTLS: u64 = 0x80000;
const CLONE_PARENT_SETTID: u64 = 0x100000;
const CLONE_CHILD_CLEARTID: u64 = 0x200000;
const CLONE_CHILD_SETTID: u64 = 0x1000000;

/// Per-process state the translator owns.
#[derive(Debug)]
pub struct Process {
    pub fs: RootFs,
    pub layout: Layout,
    /// Guest path and host file of the running program (`/proc/self/exe`).
    pub exe_guest: String,
    pub exe_host: PathBuf,
    pub vma: Mutex<Vma>,
    pub brk: Mutex<(u64, u64)>,
    pub sigactions: Mutex<[KernelSigaction; 64]>,
    /// The guest's memory map (`/proc/self/maps`; `host::GUEST_MAPS`, which
    /// `LinuxHost::query` and code fetch's NX check read too).
    pub maps: &'static std::sync::RwLock<Maps>,
    /// `READ_IMPLIES_EXEC` (`Loaded::read_implies_exec`): readable guest
    /// mappings are executable too.
    pub read_implies_exec: bool,
    /// Guest vDSO base (`AT_SYSINFO_EHDR`; 0 when off).
    pub vdso: u64,
    /// `ARMOR_LINUX_CACHE`: executable file mappings are registered with
    /// the runtime's `.armorcache` disk cache.
    pub disk_cache: bool,
    pub strace: bool,
    /// An i386 (`ELFCLASS32`) guest: `Mode::X86`, `int 0x80` syscalls,
    /// 32-bit signal frames.
    pub i386: bool,
    /// Guest-visible CPUID AVX and host crypto feature bits (for `/proc/cpuinfo`).
    pub avx: bool,
    pub aes: bool,
    pub pmull: bool,
    pub sha: bool,
    /// Armor's own flags for an `execve` re-exec.
    pub armor_flags: Vec<String>,
    /// `SECCOMP_FILTER_FLAG_TSYNC`: the list every thread adopts at its next
    /// syscall once `seccomp_gen` moves past its own.
    pub seccomp_sync: Mutex<(crate::seccomp::Chain, u8)>,
    pub seccomp_gen: std::sync::atomic::AtomicU64,
}

/// Per-thread emulated kernel state.
#[derive(Clone, Debug, Default)]
pub struct ThreadCtx {
    /// `set_tid_address` / `CLONE_CHILD_CLEARTID`: zeroed + futex-woken at
    /// guest thread exit (Armor does it; the host's own slot belongs to musl).
    pub clear_child_tid: u64,
    pub robust_list: (u64, u64),
    pub sigmask: u64,
    /// `rt_sigsuspend`/`pause`: the mask to record in the next frame.
    pub suspend_mask: Option<u64>,
    pub altstack: StackT,
    pub main: bool,
    /// Syscall User Dispatch (`PR_SET_SYSCALL_USER_DISPATCH`); per thread,
    /// not inherited.
    pub sud: crate::signal::Sud,
    /// i386: the thread's TLS GDT slots and its `%fs`/`%gs` selectors.
    pub tls: crate::abi::i386::Tls,
    pub sel: [u16; 2],
    /// Guest seccomp (run by Armor): the filter list, the mode and the
    /// `Process::seccomp_gen` this thread has adopted.
    pub seccomp: crate::seccomp::Chain,
    pub seccomp_mode: u8,
    pub seccomp_gen: u64,
    /// The thread's slot in the guest-ptrace register page (`ptrace.rs`).
    pub pt_slot: Option<u16>,
}

thread_local! {
    /// This thread's seccomp mode and filter count, for `/proc/self/status`.
    pub static SECCOMP_VIEW: core::cell::Cell<(u8, usize)> = const { core::cell::Cell::new((0, 0)) };
}

impl ThreadCtx {
    /// Publish the seccomp state for `/proc/self/status`.
    pub fn seccomp_view(&self) {
        let n = self.seccomp.as_ref().map_or(0, |f| f.depth);
        SECCOMP_VIEW.with(|v| v.set((self.seccomp_mode, n)));
    }
}

/// What the dispatcher does after a syscall.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Out {
    Ret(u64),
    /// `exit`: this guest thread ends.
    Exit(i32),
    /// `exit_group`.
    ExitGroup(i32),
}

/// Guest memory calls (x86-64 numbers) change the host map that
/// `LinuxHost::query` caches; i386 calls reach them through
/// `Process::dispatch` as well. `mmap`, `munmap`, `mprotect`, and `brk` update
/// it in place (`host::host_maps_changed`); these drop it.
pub(super) fn invalidate_after(n: u64) {
    if matches!(n, nr::MREMAP | nr::SHMAT | nr::SHMDT) {
        super::host::invalidate_host_maps();
    }
}

pub(super) fn ret(r: Result<u64, i64>) -> Out {
    Out::Ret(match r {
        Ok(v) => v,
        Err(e) => neg(e),
    })
}

pub(super) fn chk(r: u64) -> Result<u64, i64> {
    if is_err(r) { Err(-(r as i64)) } else { Ok(r) }
}

/// A resolved guest path, kept alive for the host call.
#[derive(Debug)]
pub(super) enum PathArg {
    /// Relative to a real dirfd or empty: the guest pointer as is.
    Raw,
    Host(CString),
    Virtual(VirtualFile),
    /// Another Armor process's `/proc/<pid>/exe`: its guest exe `guest`,
    /// that file on the host `target`, and the link itself `link` (for
    /// calls that don't follow it).
    PidExe {
        guest: String,
        target: CString,
        link: CString,
        follow: bool,
    },
}

pub(super) fn cstring(p: &std::path::Path) -> Result<CString, i64> {
    CString::new(p.as_os_str().as_encoded_bytes()).map_err(|_| EINVAL)
}

/// Copy guest state (not runtime words) between `CpuState`s (`clone`).
pub fn copy_guest_state(dst: &mut CpuState, src: &CpuState) {
    dst.gpr = src.gpr;
    dst.rip = src.rip;
    dst.nzcv = src.nzcv;
    dst.pf = src.pf;
    dst.af = src.af;
    dst.df = src.df;
    dst.mxcsr = src.mxcsr;
    dst.eflags_sys = src.eflags_sys;
    dst.xmm = src.xmm;
    dst.ymm_hi = src.ymm_hi;
    dst.ymm_dirty();
    dst.seg_base = src.seg_base;
    dst.x87_st = src.x87_st;
    dst.x87_fcw = src.x87_fcw;
    dst.x87_fsw = src.x87_fsw;
    dst.x87_ftw = src.x87_ftw;
}

impl Process {
    pub(super) fn guest_cwd(&self) -> String {
        let mut b = vec![0u8; 4096];
        // SAFETY: getcwd writes at most `b.len()` bytes.
        let p = unsafe { libc::getcwd(b.as_mut_ptr().cast(), b.len()) };
        if p.is_null() {
            return "/".into();
        }
        let n = b.iter().position(|&c| c == 0).unwrap_or(0);
        self.fs.to_guest(&String::from_utf8_lossy(&b[..n]))
    }

    /// Resolve the guest path at `ptr` (relative to `dirfd`); `follow`:
    /// whether the call follows a symlink in the last component.
    pub(super) fn path(&self, dirfd: u64, ptr: u64, follow: bool) -> Result<PathArg, i64> {
        let raw = mem::read_cstr(ptr, 4096)?;
        let s = String::from_utf8(raw).map_err(|_| ENOENT)?;
        if s.is_empty() || (!s.starts_with('/') && dirfd as i32 != flags::at::AT_FDCWD) {
            return Ok(PathArg::Raw);
        }
        // Absolute paths never use `cwd`: skip the `getcwd` kernel syscall + 4 KiB alloc.
        let cwd_buf;
        let cwd = if s.starts_with('/') {
            "/"
        } else {
            cwd_buf = self.guest_cwd();
            &cwd_buf
        };
        Ok(match self.fs.resolve(&s, cwd, follow, &HostView) {
            Resolved::Virtual(VirtualFile::PidExe(pid)) => self.pid_exe(pid, follow)?,
            Resolved::Virtual(v) => PathArg::Virtual(v),
            r => PathArg::Host(cstring(r.host_path().ok_or(ENOENT)?)?),
        })
    }

    /// `/proc/<pid>/exe` of another process: an Armor process shows its guest
    /// exe, like the x86 process it is; anything else is the host's link.
    fn pid_exe(&self, pid: u32, follow: bool) -> Result<PathArg, i64> {
        let link = cstring(std::path::Path::new(&format!("/proc/{pid}/exe")))?;
        let Some(guest) = super::ptrace::remote_exe(pid as i32) else {
            return Ok(PathArg::Host(link));
        };
        let target = match self.fs.resolve(&guest, "/", true, &HostView) {
            Resolved::Virtual(_) => return Ok(PathArg::Host(link)),
            r => cstring(r.host_path().ok_or(ENOENT)?)?,
        };
        Ok(PathArg::PidExe {
            guest,
            target,
            link,
            follow,
        })
    }

    /// The host pointer for a resolved path (virtual files map to their
    /// backing host file for metadata calls).
    pub(super) fn path_ptr<'a>(
        &self,
        p: &'a PathArg,
        raw: u64,
        keep: &'a mut Option<CString>,
    ) -> Result<u64, i64> {
        Ok(match p {
            PathArg::Raw => raw,
            PathArg::Host(c) => c.as_ptr() as u64,
            PathArg::PidExe {
                target,
                link,
                follow,
                ..
            } => {
                if *follow {
                    target.as_ptr() as u64
                } else {
                    link.as_ptr() as u64
                }
            }
            PathArg::Virtual(VirtualFile::PidExe(_)) => return Err(ENOENT),
            PathArg::Virtual(VirtualFile::SelfExe) => {
                *keep = Some(cstring(&self.exe_host)?);
                keep.as_ref().map(|c| c.as_ptr() as u64).unwrap_or(0)
            }
            PathArg::Virtual(VirtualFile::CpuInfo) => c"/proc/cpuinfo".as_ptr() as u64,
            PathArg::Virtual(VirtualFile::Maps) => c"/proc/self/maps".as_ptr() as u64,
            PathArg::Virtual(VirtualFile::Smaps) => c"/proc/self/smaps".as_ptr() as u64,
            PathArg::Virtual(VirtualFile::SmapsRollup) => {
                c"/proc/self/smaps_rollup".as_ptr() as u64
            }
            PathArg::Virtual(VirtualFile::Status) => c"/proc/self/status".as_ptr() as u64,
        })
    }

    /// The guest's view of a virtual `/proc/self` file.
    pub(super) fn proc_text(&self, v: VirtualFile) -> String {
        let maps = self.maps.read().unwrap_or_else(|e| e.into_inner()).clone();
        let host = |f: &str| std::fs::read_to_string(format!("/proc/self/{f}")).unwrap_or_default();
        match v {
            VirtualFile::Maps => maps.render(),
            VirtualFile::Smaps => {
                crate::procfs::render_smaps(&maps, &crate::procfs::parse_host_smaps(&host("smaps")))
            }
            VirtualFile::SmapsRollup => crate::procfs::render_smaps_rollup(
                &maps,
                &crate::procfs::parse_host_smaps(&host("smaps")),
            ),
            VirtualFile::Status => {
                let name = self.exe_guest.rsplit('/').next().unwrap_or("");
                crate::procfs::rewrite_status(
                    &host("status"),
                    name,
                    crate::procfs::guest_vm_kb(&maps),
                    SECCOMP_VIEW.with(|v| v.get()),
                )
            }
            VirtualFile::SelfExe | VirtualFile::CpuInfo | VirtualFile::PidExe(_) => String::new(),
        }
    }

    /// Write `.armorcache` files (`exit_group`, `execve`, fatal signals).
    pub fn save_caches(&self) {
        if self.disk_cache {
            super::cache().save_disk_caches();
        }
        if std::env::var_os("ARMOR_STATS").is_some() {
            let st = &super::cache().stats;
            let g = |a: &std::sync::atomic::AtomicU64| a.load(std::sync::atomic::Ordering::Relaxed);
            let (compiled, loaded) = (g(&st.compiles), g(&st.disk_loaded));
            flog!(
                "armor-stats: pid {} compiles {compiled} disk_loaded {loaded} hit {:.1}% \
                 files_loaded {} disk_saved {} files_saved {} smc {} unaligned {} doorbells {}",
                std::process::id(),
                100.0 * loaded as f64 / (compiled + loaded).max(1) as f64,
                g(&st.disk_files_loaded),
                g(&st.disk_saved),
                g(&st.disk_files_saved),
                g(&st.smc_faults),
                g(&st.unaligned),
                g(&st.doorbells),
            );
        }
    }

    pub(super) fn trace(&self, c: &crate::abi::x86_64::Call, out: Out) {
        if !self.strace {
            return;
        }
        let name = crate::abi::x86_64::name(c.nr).unwrap_or_else(|| format!("syscall_{}", c.nr));
        // SAFETY: no arguments.
        let tid = unsafe { libc::gettid() };
        let r = match out {
            Out::Ret(v) if is_err(v) => format!("-{} ({})", -(v as i64), errname(-(v as i64))),
            Out::Ret(v) => format!("{v:#x}"),
            Out::Exit(c) | Out::ExitGroup(c) => format!("exit {c}"),
        };
        // The path argument, as a string, for calls that take one.
        let path = path_arg(c.nr)
            .and_then(|i| mem::read_cstr(c.args[i], 4096).ok())
            .map(|p| format!(" \"{}\"", String::from_utf8_lossy(&p)))
            .unwrap_or_default();
        flog!(
            "[{tid}] {name}({:#x}, {:#x}, {:#x}, {:#x}, {:#x}, {:#x}){path} = {r}",
            c.args[0],
            c.args[1],
            c.args[2],
            c.args[3],
            c.args[4],
            c.args[5]
        );
    }

    /// Run one x86-64 `syscall`. `st` is exact guest state at the
    /// instruction; `next_rip` is the instruction after it.
    pub fn syscall(
        &'static self,
        ctx: &mut ThreadCtx,
        st: &mut CpuState,
        next_rip: u64,
        run_child: fn(&'static Process, CpuState, ThreadCtx),
    ) -> Out {
        let c = crate::abi::x86_64::Call::read(st, crate::abi::x86_64::Gate::Syscall);
        if c.nr == nr::KILL && c.args[1] == 9 {
            super::ptrace::stats_killed(c.args[0] as i32);
        }
        let out = self.dispatch(ctx, st, next_rip, &c, run_child);
        invalidate_after(c.nr);
        self.trace(&c, out);
        out
    }

    pub(super) fn dispatch(
        &'static self,
        ctx: &mut ThreadCtx,
        st: &mut CpuState,
        next_rip: u64,
        c: &crate::abi::x86_64::Call,
        run_child: fn(&'static Process, CpuState, ThreadCtx),
    ) -> Out {
        let a = c.args;
        // Clock reads through the host vDSO (musl), not a kernel entry. SUD,
        // tracer stops and seccomp already ran (`run_thread`).
        match c.nr {
            nr::CLOCK_GETTIME => return ret(self.clock_gettime(a[0], a[1])),
            nr::GETTIMEOFDAY if a[1] == 0 => return ret(self.gettimeofday(a[0])),
            _ => {}
        }
        if (c.nr as usize) < PASS_LUT_LEN {
            let host = PASS_LUT[c.nr as usize];
            if host >= 0 {
                // SAFETY: same arguments and structs on both ABIs; guest
                // pointers are host pointers and the kernel checks them.
                return Out::Ret(unsafe { sys(host as libc::c_long, a) });
            }
            let pi = PATHS_LUT[c.nr as usize];
            if pi >= 0 {
                let (_, host, arg_i, dir) = PATHS[pi as usize];
                return ret(self.path_call(host, a, arg_i, dir));
            }
        }
        match c.nr {
            nr::READ => Out::Ret(self.read_into(libc::SYS_read, a)),
            nr::PREAD64 => Out::Ret(self.read_into(libc::SYS_pread64, a)),
            nr::READV => Out::Ret(self.iov_read_into(libc::SYS_readv, a)),
            nr::PREADV => Out::Ret(self.iov_read_into(libc::SYS_preadv, a)),
            nr::PREADV2 => Out::Ret(self.iov_read_into(libc::SYS_preadv2, a)),
            nr::RECVFROM => Out::Ret(self.buf_write_into(libc::SYS_recvfrom, a, 1, 2)),
            nr::RECVMSG => Out::Ret(self.recvmsg_into(a)),
            nr::RECVMMSG => Out::Ret(self.recvmmsg_into(a)),
            nr::GETRANDOM => Out::Ret(self.buf_write_into(libc::SYS_getrandom, a, 0, 1)),
            nr::MADVISE => Out::Ret(self.madvise(a)),
            nr::OPEN => ret(self.openat(AT_FDCWD, a[0], a[1] as u32, a[2])),
            nr::CREAT => ret(self.openat(
                AT_FDCWD,
                a[0],
                flags::common::O_CREAT | flags::common::O_WRONLY | flags::common::O_TRUNC,
                a[1],
            )),
            nr::OPENAT => ret(self.openat(a[0], a[1], a[2] as u32, a[3])),
            nr::STAT => ret(self.fstatat(AT_FDCWD, a[0], a[1], 0)),
            nr::LSTAT => ret(self.fstatat(AT_FDCWD, a[0], a[1], flags::at::AT_SYMLINK_NOFOLLOW)),
            nr::NEWFSTATAT => ret(self.fstatat(a[0], a[1], a[2], a[3] as u32)),
            nr::FSTAT => ret(self.fstat(a[0], a[1])),
            nr::READLINK => ret(self.readlinkat(AT_FDCWD, a[0], a[1], a[2])),
            nr::READLINKAT => ret(self.readlinkat(a[0], a[1], a[2], a[3])),
            nr::RMDIR => ret(self.path_call(
                libc::SYS_unlinkat,
                [a[0], flags::at::AT_REMOVEDIR as u64, 0, 0, 0, 0],
                0,
                Dir::Legacy(2),
            )),
            nr::LCHOWN => ret(self.path_call(
                libc::SYS_fchownat,
                [
                    a[0],
                    a[1],
                    a[2],
                    flags::at::AT_SYMLINK_NOFOLLOW as u64,
                    0,
                    0,
                ],
                0,
                Dir::Legacy(4),
            )),
            nr::SYMLINK => ret(self.path_call(
                libc::SYS_symlinkat,
                [a[0], AT_FDCWD, a[1], 0, 0, 0],
                2,
                Dir::At(1),
            )),
            nr::LINK => ret(self.link(AT_FDCWD, a[0], AT_FDCWD, a[1], 0)),
            nr::LINKAT => ret(self.link(a[0], a[1], a[2], a[3], a[4])),
            nr::OPENAT2 => ret(self.openat2(a[0], a[1], a[2], a[3])),
            nr::RENAME => ret(self.rename(AT_FDCWD, a[0], AT_FDCWD, a[1], 0)),
            nr::RENAMEAT => ret(self.rename(a[0], a[1], a[2], a[3], 0)),
            nr::RENAMEAT2 => ret(self.rename(a[0], a[1], a[2], a[3], a[4])),
            nr::GETCWD => ret(self.getcwd(a[0], a[1])),
            nr::FCNTL => ret(self.fcntl(a)),
            nr::PIPE => {
                // SAFETY: kernel-checked guest pointer.
                Out::Ret(unsafe { sys(libc::SYS_pipe2, [a[0], 0, 0, 0, 0, 0]) })
            }
            nr::DUP2 => ret(self.dup2(a[0], a[1])),
            nr::POLL => ret(self.poll(a[0], a[1], a[2] as i32)),
            nr::EPOLL_CREATE => {
                // SAFETY: no pointers.
                Out::Ret(unsafe { sys(libc::SYS_epoll_create1, [0; 6]) })
            }
            nr::EVENTFD => {
                // SAFETY: no pointers.
                Out::Ret(unsafe { sys(libc::SYS_eventfd2, [a[0], 0, 0, 0, 0, 0]) })
            }
            nr::INOTIFY_INIT => {
                // SAFETY: no pointers.
                Out::Ret(unsafe { sys(libc::SYS_inotify_init1, [0; 6]) })
            }
            nr::GETPGRP => {
                // SAFETY: no pointers.
                Out::Ret(unsafe { sys(libc::SYS_getpgid, [0; 6]) })
            }
            nr::TIME => ret(self.time(a[0])),
            nr::EPOLL_CTL => ret(self.epoll_ctl(a)),
            nr::EPOLL_WAIT => ret(self.epoll_wait(a[0], a[1], a[2] as i32, a[3], 0, 0)),
            nr::EPOLL_PWAIT => ret(self.epoll_wait(a[0], a[1], a[2] as i32, a[3], a[4], a[5])),
            nr::UNAME => ret(self.uname(a[0])),
            nr::MMAP => ret(self.mmap(a)),
            nr::MUNMAP => ret(self.munmap(a[0], a[1])),
            nr::MPROTECT => ret(self.mprotect(a[0], a[1], a[2] as u32)),
            nr::MREMAP => ret(self.mremap(a)),
            nr::BRK => Out::Ret(self.brk(a[0])),
            nr::RT_SIGACTION => ret(self.rt_sigaction(a[0], a[1], a[2], a[3])),
            nr::RT_SIGPROCMASK => ret(self.rt_sigprocmask(ctx, a[0], a[1], a[2], a[3])),
            nr::RT_SIGRETURN => Out::Ret(signals::sigreturn(self, ctx, st)),
            nr::RT_SIGSUSPEND => match (a[1], mem::read_u64(a[0])) {
                (8, Ok(m)) => Out::Ret(signals::suspend(ctx, m)),
                (8, Err(e)) => Out::Ret(neg(e)),
                _ => Out::Ret(neg(EINVAL)),
            },
            nr::PAUSE => Out::Ret(signals::suspend(ctx, ctx.sigmask)),
            nr::RT_SIGPENDING => ret(self.rt_sigpending(ctx, a[0], a[1])),
            nr::SIGALTSTACK => ret(sigaltstack(ctx, st.gpr[reg::RSP], a[0], a[1])),
            nr::ALARM => ret(alarm(a[0])),
            nr::SELECT => ret(select(a)),
            nr::SIGNALFD => {
                // SAFETY: the mask is the guest's 8-byte set, same layout.
                Out::Ret(unsafe { sys(libc::SYS_signalfd4, [a[0], a[1], a[2], 0, 0, 0]) })
            }
            nr::EPOLL_PWAIT2 => ret(self.epoll_wait2(a)),
            nr::PRCTL => ret(match a[0] {
                PR_GET_SECCOMP => Ok(u64::from(ctx.seccomp_mode)),
                PR_SET_SECCOMP => match a[1] {
                    1 => self.seccomp_call(ctx, crate::seccomp::op::SET_MODE_STRICT, 0, 0),
                    2 => self.seccomp_call(ctx, crate::seccomp::op::SET_MODE_FILTER, 0, a[2]),
                    _ => Err(EINVAL),
                },
                _ => prctl(ctx, a),
            }),
            nr::SHMAT => ret(self.shmat(a[0], a[1], a[2])),
            nr::SHMDT => ret(self.shmdt(a[0])),
            // Guest seccomp filters are BPF over x86 numbers: Armor runs
            // them (`crate::seccomp`); on the host they would filter
            // Armor's own syscalls.
            nr::SECCOMP => ret(self.seccomp_call(ctx, a[0], a[1], a[2])),
            // The host's ptrace with x86 registers from the tracee's
            // register page (`linux/ptrace.rs`).
            nr::PTRACE => ret(super::ptrace::call(self.i386, a[0], a[1], a[2], a[3])),
            // Same structs on both ABIs; code written into an Armor process
            // is dropped from its translations (`ptrace::note_write`).
            nr::PROCESS_VM_WRITEV => {
                // SAFETY: as the pass-through calls.
                let r = unsafe { sys(libc::SYS_process_vm_writev, a) };
                if !is_err(r) && r > 0 {
                    super::ptrace::note_remote_writes(a[0] as i32, a[3], a[4]);
                }
                Out::Ret(r)
            }
            // Waits hide the stops of a traced Armor's own signals.
            nr::WAIT4 => ret(super::ptrace::wait4(a[0], a[2], a[3]).and_then(|(pid, s)| {
                if a[1] != 0 && pid != 0 {
                    mem::write(a[1], &s.to_le_bytes())?;
                }
                Ok(pid)
            })),
            nr::WAITID => {
                let mut info = [0u8; 128];
                ret(
                    super::ptrace::waitid(a[0], a[1], &mut info, a[3], a[4]).and_then(|r| {
                        if a[2] != 0 {
                            mem::write(a[2], &info)?;
                        }
                        Ok(r)
                    }),
                )
            }
            nr::MODIFY_LDT | nr::IO_URING_SETUP | nr::IO_URING_ENTER | nr::IO_URING_REGISTER => {
                Out::Ret(neg(ENOSYS))
            }
            nr::ARCH_PRCTL => ret(arch_prctl_call(st, a[0], a[1])),
            nr::SET_TID_ADDRESS => {
                ctx.clear_child_tid = a[0];
                // SAFETY: no arguments.
                Out::Ret(unsafe { libc::gettid() } as u64)
            }
            nr::SET_ROBUST_LIST => {
                if a[1] != 24 {
                    return Out::Ret(neg(EINVAL));
                }
                ctx.robust_list = (a[0], a[1]);
                Out::Ret(0)
            }
            nr::GET_ROBUST_LIST => ret(mem::write(a[1], &ctx.robust_list.0.to_le_bytes())
                .and_then(|_| mem::write(a[2], &ctx.robust_list.1.to_le_bytes()))
                .map(|_| 0)),
            nr::RSEQ => Out::Ret(neg(ENOSYS)),
            nr::EXIT => Out::Exit(a[0] as i32),
            nr::EXIT_GROUP => Out::ExitGroup(a[0] as i32),
            nr::CLONE => {
                ret(self.clone_call(st, ctx, next_rip, CloneArgs::from_x86_64(a), run_child))
            }
            nr::FORK => ret(self.clone_call(
                st,
                ctx,
                next_rip,
                CloneArgs::from_x86_64([sig::SIGCHLD as u64, 0, 0, 0, 0, 0]),
                run_child,
            )),
            nr::VFORK => ret(self.clone_call(
                st,
                ctx,
                next_rip,
                CloneArgs::from_x86_64([
                    CLONE_VM | CLONE_VFORK | sig::SIGCHLD as u64,
                    0,
                    0,
                    0,
                    0,
                    0,
                ]),
                run_child,
            )),
            nr::EXECVE => ret(self.execve(a[0], a[1], a[2], &ctx.seccomp)),
            nr::CLONE3 => ret(self.clone3(st, ctx, next_rip, a[0], a[1], run_child)),
            _ => Out::Ret(neg(ENOSYS)),
        }
    }

    pub(super) fn path_call(
        &self,
        host: libc::c_long,
        a: [u64; 6],
        pi: usize,
        dir: Dir,
    ) -> Result<u64, i64> {
        let dirfd = match dir {
            Dir::At(d) => a[d],
            Dir::Cwd | Dir::Legacy(_) => AT_FDCWD,
        };
        let nofollow = |i: usize| a[i] & flags::at::AT_SYMLINK_NOFOLLOW as u64 != 0;
        let follow = match (host, dir) {
            (h, _) if NOFOLLOW_CALLS.contains(&h) => false,
            (libc::SYS_statx, Dir::At(_)) => !nofollow(2),
            (libc::SYS_fchownat, _) => !nofollow(4),
            (libc::SYS_utimensat | libc::SYS_faccessat2, Dir::At(_)) => !nofollow(3),
            _ => true,
        };
        let p = self.path(dirfd, a[pi], follow)?;
        let mut keep = None;
        let ptr = self.path_ptr(&p, a[pi], &mut keep)?;
        let mut h = a;
        h[pi] = ptr;
        if let Dir::Legacy(n) = dir {
            // Prepend AT_FDCWD; arguments past the legacy call's own are 0.
            let mut l = [AT_FDCWD, 0, 0, 0, 0, 0];
            l[1..=n].copy_from_slice(&h[..n]);
            h = l;
        }
        // SAFETY: the path points at our CString (or the guest's own
        // string); every other argument is the guest's, kernel-checked.
        chk(unsafe { sys(host, h) })
    }

    pub(super) fn link(&self, od: u64, op: u64, nd: u64, np: u64, fl: u64) -> Result<u64, i64> {
        let follow = fl & flags::at::AT_SYMLINK_FOLLOW as u64 != 0;
        let (p1, p2) = (self.path(od, op, follow)?, self.path(nd, np, false)?);
        let (mut k1, mut k2) = (None, None);
        let a1 = self.path_ptr(&p1, op, &mut k1)?;
        let a2 = self.path_ptr(&p2, np, &mut k2)?;
        // SAFETY: both paths are ours or the guest's.
        chk(unsafe { sys(libc::SYS_linkat, [od, a1, nd, a2, fl, 0]) })
    }

    /// `openat2`: `struct open_how { u64 flags, mode, resolve }` is the same
    /// on both ABIs; its `flags` need the `O_*` translation.
    pub(super) fn openat2(&self, dirfd: u64, path: u64, how: u64, size: u64) -> Result<u64, i64> {
        if size < 24 {
            return Err(EINVAL);
        }
        let mut b = [0u8; 24];
        mem::read(how, &mut b)?;
        let gflags = u64::from_le_bytes(b[..8].try_into().unwrap_or([0; 8]));
        let hflags =
            u64::from(flags::x86_64_to_aarch64_open_flags(gflags as u32)) | (gflags & !0xffff_ffff);
        b[..8].copy_from_slice(&hflags.to_le_bytes());
        let p = self.path(dirfd, path, gflags as u32 & flags::x86::O_NOFOLLOW == 0)?;
        let mut keep = None;
        let ptr = self.path_ptr(&p, path, &mut keep)?;
        // SAFETY: our translated copy of `open_how`, 24 bytes.
        chk(unsafe { sys(libc::SYS_openat2, [dirfd, ptr, b.as_ptr() as u64, 24, 0, 0]) })
    }

    pub(super) fn rt_sigpending(&self, ctx: &ThreadCtx, out: u64, size: u64) -> Result<u64, i64> {
        if size != 8 {
            return Err(EINVAL);
        }
        let mut host = 0u64;
        // SAFETY: writes 8 bytes into `host`.
        chk(unsafe {
            sys(
                libc::SYS_rt_sigpending,
                [&mut host as *mut u64 as u64, 8, 0, 0, 0, 0],
            )
        })?;
        // Pending = blocked on the host (still queued there) or recorded by
        // Armor's handler while the guest blocks it.
        let set = host | (signals::pending_all() & ctx.sigmask);
        mem::write(out, &set.to_le_bytes())?;
        Ok(0)
    }

    /// `read`/`pread64` into `[a[1], a[1]+a[2])`. The kernel can't write a
    /// page Armor holds read-only for SMC and returns `EFAULT` instead of
    /// faulting: for `<= PAGE` writes onto SMC-held pages, read into a scratch
    /// buffer and apply via `patch_bytes` (keeping the page Protected with 0
    /// unrelated recompiles); otherwise release via `on_write_fault` and retry.
    pub(super) fn read_into(&self, nr: libc::c_long, a: [u64; 6]) -> u64 {
        self.buf_write_into(nr, a, 1, 2)
    }

    /// Generic kernel-write syscall whose buffer pointer is `a[buf_i]` and
    /// byte length is `a[len_i]` (`read`, `pread64`, `recvfrom`, `getrandom`).
    fn buf_write_into(&self, nr: libc::c_long, a: [u64; 6], buf_i: usize, len_i: usize) -> u64 {
        // SAFETY: kernel-checked guest buffer.
        let r = unsafe { sys(nr, a) };
        let (buf, len) = (a[buf_i], a[len_i]);
        if r != neg(EFAULT) || len == 0 {
            return r;
        }
        let cache = super::cache();
        let end = buf.saturating_add(len);
        if len <= PAGE && cache.all_held_smc(buf, end) {
            let mut tmp = [0u8; PAGE as usize];
            let mut a2 = a;
            a2[buf_i] = tmp.as_mut_ptr() as u64;
            // SAFETY: `tmp` is a writable stack buffer of at least `len` bytes.
            let r2 = unsafe { sys(nr, a2) };
            if is_err(r2) || r2 == 0 {
                return r2;
            }
            let got = (r2 as usize).min(len as usize);
            if cache.patch_bytes(buf, &tmp[..got]) {
                return r2;
            }
            // Concurrent state change: release SMC holds and commit the bytes
            // already consumed from the fd/socket so no stream data is lost.
            let mut p = buf & !(PAGE - 1);
            while p < buf.saturating_add(got as u64) {
                cache.on_write_fault(p);
                p += PAGE;
            }
            return match mem::write(buf, &tmp[..got]) {
                Ok(()) => r2,
                Err(e) => neg(e),
            };
        }
        let mut p = buf & !(PAGE - 1);
        let mut any = false;
        while p < end {
            any |= cache.on_write_fault(p);
            p += PAGE;
        }
        if !any {
            return r;
        }
        // SAFETY: as above.
        unsafe { sys(nr, a) }
    }

    fn release_smc_range(lo: u64, len: u64) -> bool {
        if len == 0 {
            return false;
        }
        let cache = super::cache();
        let mut p = lo & !(PAGE - 1);
        let end = lo.saturating_add(len);
        let mut any = false;
        while p < end {
            any |= cache.on_write_fault(p);
            p += PAGE;
        }
        any
    }

    fn release_smc_iovs(iov_ptr: u64, iovcnt: u64) -> bool {
        let n = iovcnt.min(1024);
        let mut any = false;
        for i in 0..n {
            let base = match mem::read_u64(iov_ptr.saturating_add(i * 16)) {
                Ok(v) => v,
                Err(_) => break,
            };
            let len = match mem::read_u64(iov_ptr.saturating_add(i * 16 + 8)) {
                Ok(v) => v,
                Err(_) => break,
            };
            any |= Self::release_smc_range(base, len);
        }
        any
    }

    fn iov_read_into(&self, nr: libc::c_long, a: [u64; 6]) -> u64 {
        // SAFETY: kernel-checked guest iovec array.
        let r = unsafe { sys(nr, a) };
        if r != neg(EFAULT) || a[2] == 0 {
            return r;
        }
        if !Self::release_smc_iovs(a[1], a[2]) {
            return r;
        }
        // SAFETY: as above.
        unsafe { sys(nr, a) }
    }

    fn release_smc_msghdr(msg_ptr: u64) -> bool {
        // x86-64 / aarch64 `struct msghdr`:
        // +0 msg_name, +8 msg_namelen (u32), +16 msg_iov, +24 msg_iovlen,
        // +32 msg_control, +40 msg_controllen.
        let mut any = false;
        if let (Ok(name), Ok(nlen)) = (mem::read_u64(msg_ptr), mem::read_u32(msg_ptr + 8)) {
            any |= Self::release_smc_range(name, u64::from(nlen));
        }
        if let (Ok(iov), Ok(iovlen)) = (mem::read_u64(msg_ptr + 16), mem::read_u64(msg_ptr + 24)) {
            any |= Self::release_smc_iovs(iov, iovlen);
        }
        if let (Ok(ctl), Ok(clen)) = (mem::read_u64(msg_ptr + 32), mem::read_u64(msg_ptr + 40)) {
            any |= Self::release_smc_range(ctl, clen);
        }
        any
    }

    fn recvmsg_into(&self, a: [u64; 6]) -> u64 {
        // SAFETY: kernel-checked guest msghdr.
        let r = unsafe { sys(libc::SYS_recvmsg, a) };
        if r != neg(EFAULT) {
            return r;
        }
        if !Self::release_smc_msghdr(a[1]) {
            return r;
        }
        // SAFETY: as above.
        unsafe { sys(libc::SYS_recvmsg, a) }
    }

    fn recvmmsg_into(&self, a: [u64; 6]) -> u64 {
        // SAFETY: kernel-checked guest mmsghdr array.
        let r = unsafe { sys(libc::SYS_recvmmsg, a) };
        if r != neg(EFAULT) || a[2] == 0 {
            return r;
        }
        // `struct mmsghdr { struct msghdr msg_hdr (56B); unsigned int msg_len (4B); 4B pad }` = 64 B.
        let mut any = false;
        for i in 0..a[2].min(256) {
            any |= Self::release_smc_msghdr(a[1].saturating_add(i * 64));
        }
        if !any {
            return r;
        }
        // SAFETY: as above.
        unsafe { sys(libc::SYS_recvmmsg, a) }
    }

    /// `madvise`: `MADV_DONTNEED`/`MADV_FREE`/`MADV_REMOVE` can zero or discard
    /// private anonymous pages without taking a write fault; drop any cached
    /// translations on tracked pages in `[addr, addr + len)`.
    fn madvise(&self, a: [u64; 6]) -> u64 {
        const MADV_DONTNEED: u64 = 4;
        const MADV_FREE: u64 = 8;
        const MADV_REMOVE: u64 = 9;
        let (addr, len, advice) = (a[0], a[1], a[2]);
        let mutates = len > 0 && matches!(advice, MADV_DONTNEED | MADV_FREE | MADV_REMOVE);
        let cache = super::cache();
        let tracked = mutates && cache.has_tracked_pages(addr, addr.saturating_add(len));
        if tracked {
            cache.release_pages(addr, addr.saturating_add(len));
        }
        // SAFETY: guest range checked by kernel.
        let r = unsafe { sys(libc::SYS_madvise, a) };
        if !is_err(r) && tracked {
            cache.invalidate(None, addr, addr.saturating_add(len));
        }
        r
    }

    pub(super) fn openat(&self, dirfd: u64, path: u64, gflags: u32, mode: u64) -> Result<u64, i64> {
        let hflags = flags::x86_64_to_aarch64_open_flags(gflags);
        let p = self.path(dirfd, path, gflags & flags::x86::O_NOFOLLOW == 0)?;
        if let PathArg::Virtual(VirtualFile::CpuInfo) = p {
            return memfd_with(
                b"cpuinfo",
                cpuinfo_with(online_cpus(), self.avx, self.aes, self.pmull, self.sha).as_bytes(),
            );
        }
        if let PathArg::Virtual(
            v @ (VirtualFile::Maps
            | VirtualFile::Smaps
            | VirtualFile::SmapsRollup
            | VirtualFile::Status),
        ) = p
        {
            let text = self.proc_text(v);
            return memfd_with(b"proc", text.as_bytes());
        }
        let mut keep = None;
        let ptr = self.path_ptr(&p, path, &mut keep)?;
        // SAFETY: path is ours or the guest's; flags translated.
        chk(unsafe { sys(libc::SYS_openat, [dirfd, ptr, hflags as u64, mode, 0, 0]) })
    }

    pub(super) fn write_stat(&self, raw: &[u8; Aarch64Stat::SIZE], out: u64) -> Result<u64, i64> {
        let g = aarch64_stat_to_x86_64_stat(&Aarch64Stat::from_bytes(raw));
        mem::write(out, &g.to_bytes())?;
        Ok(0)
    }

    pub(super) fn fstatat(
        &self,
        dirfd: u64,
        path: u64,
        out: u64,
        at_flags: u32,
    ) -> Result<u64, i64> {
        let p = self.path(dirfd, path, at_flags & flags::at::AT_SYMLINK_NOFOLLOW == 0)?;
        let mut keep = None;
        let ptr = self.path_ptr(&p, path, &mut keep)?;
        let mut raw = [0u8; Aarch64Stat::SIZE];
        // SAFETY: the host writes 128 bytes into `raw`.
        chk(unsafe {
            sys(
                libc::SYS_newfstatat,
                [dirfd, ptr, raw.as_mut_ptr() as u64, at_flags as u64, 0, 0],
            )
        })?;
        self.write_stat(&raw, out)
    }

    pub(super) fn fstat(&self, fd: u64, out: u64) -> Result<u64, i64> {
        let mut raw = [0u8; Aarch64Stat::SIZE];
        // SAFETY: the host writes 128 bytes into `raw`.
        chk(unsafe { sys(libc::SYS_fstat, [fd, raw.as_mut_ptr() as u64, 0, 0, 0, 0]) })?;
        self.write_stat(&raw, out)
    }

    pub(super) fn readlinkat(
        &self,
        dirfd: u64,
        path: u64,
        buf: u64,
        size: u64,
    ) -> Result<u64, i64> {
        let p = self.path(dirfd, path, false)?;
        let target: Vec<u8> = match &p {
            PathArg::Virtual(VirtualFile::SelfExe) => self.exe_guest.clone().into_bytes(),
            PathArg::PidExe { guest, .. } => guest.clone().into_bytes(),
            PathArg::Virtual(_) => return Err(EINVAL),
            _ => {
                let mut keep = None;
                let ptr = self.path_ptr(&p, path, &mut keep)?;
                let mut tmp = vec![0u8; 4096];
                // SAFETY: the host writes at most 4096 bytes into `tmp`.
                let n = chk(unsafe {
                    sys(
                        libc::SYS_readlinkat,
                        [dirfd, ptr, tmp.as_mut_ptr() as u64, 4096, 0, 0],
                    )
                })? as usize;
                // `/proc/self/fd/N` → a RootFS path: show the guest path.
                self.fs
                    .to_guest(&String::from_utf8_lossy(&tmp[..n]))
                    .into_bytes()
            }
        };
        let n = target.len().min(size as usize);
        mem::write(buf, &target[..n])?;
        Ok(n as u64)
    }

    pub(super) fn rename(&self, od: u64, op: u64, nd: u64, np: u64, fl: u64) -> Result<u64, i64> {
        let (p1, p2) = (self.path(od, op, false)?, self.path(nd, np, false)?);
        let (mut k1, mut k2) = (None, None);
        let a1 = self.path_ptr(&p1, op, &mut k1)?;
        let a2 = self.path_ptr(&p2, np, &mut k2)?;
        // SAFETY: both paths are ours or the guest's.
        chk(unsafe { sys(libc::SYS_renameat2, [od, a1, nd, a2, fl, 0]) })
    }

    pub(super) fn getcwd(&self, buf: u64, size: u64) -> Result<u64, i64> {
        let mut s = self.guest_cwd().into_bytes();
        s.push(0);
        if s.len() as u64 > size {
            return Err(ERANGE);
        }
        mem::write(buf, &s)?;
        Ok(s.len() as u64)
    }

    pub(super) fn fcntl(&self, a: [u64; 6]) -> Result<u64, i64> {
        const F_GETFL: u64 = 3;
        const F_SETFL: u64 = 4;
        let mut h = a;
        if a[1] == F_SETFL {
            h[2] = flags::x86_64_to_aarch64_open_flags(a[2] as u32) as u64;
        }
        // SAFETY: fcntl commands and `struct flock` match on both ABIs.
        let r = chk(unsafe { sys(libc::SYS_fcntl, h) })?;
        Ok(if a[1] == F_GETFL {
            flags::aarch64_to_x86_64_open_flags(r as u32) as u64
        } else {
            r
        })
    }

    pub(super) fn dup2(&self, old: u64, new: u64) -> Result<u64, i64> {
        if old == new {
            // dup2(fd, fd) returns fd if valid (dup3 would say EINVAL).
            // SAFETY: F_GETFD takes no pointer.
            return chk(unsafe { sys(libc::SYS_fcntl, [old, 1, 0, 0, 0, 0]) }).map(|_| old);
        }
        // SAFETY: no pointers.
        chk(unsafe { sys(libc::SYS_dup3, [old, new, 0, 0, 0, 0]) })
    }

    pub(super) fn poll(&self, fds: u64, n: u64, timeout_ms: i32) -> Result<u64, i64> {
        let ts = libc::timespec {
            tv_sec: (timeout_ms / 1000) as _,
            tv_nsec: ((timeout_ms % 1000) * 1_000_000) as libc::c_long,
        };
        let tsp = if timeout_ms < 0 {
            0
        } else {
            &ts as *const _ as u64
        };
        // SAFETY: `struct pollfd` matches; `ts` lives across the call.
        chk(unsafe { sys(libc::SYS_ppoll, [fds, n, tsp, 0, 8, 0]) })
    }

    /// `clock_gettime` via musl's vDSO path: the clock is checked first
    /// (`EINVAL`), then the guest's `timespec` is written (`EFAULT`), as the
    /// kernel orders them. x86-64 and arm64 `timespec` are both two `i64`.
    pub(super) fn clock_gettime(&self, clk: u64, out: u64) -> Result<u64, i64> {
        let mut ts = libc::timespec {
            tv_sec: 0,
            tv_nsec: 0,
        };
        // SAFETY: writes one timespec; any clock id is fine to ask for.
        if unsafe { libc::clock_gettime(clk as i32 as libc::clockid_t, &mut ts) } != 0 {
            return Err(errno());
        }
        let mut b = [0u8; 16];
        b[..8].copy_from_slice(&ts.tv_sec.to_le_bytes());
        b[8..].copy_from_slice(&ts.tv_nsec.to_le_bytes());
        mem::write(out, &b)?;
        Ok(0)
    }

    /// `gettimeofday(tv, NULL)` via the vDSO; a timezone argument still goes
    /// to the kernel (musl's never writes it). A null `tv` does nothing.
    pub(super) fn gettimeofday(&self, out: u64) -> Result<u64, i64> {
        if out == 0 {
            return Ok(0);
        }
        let mut ts = libc::timespec {
            tv_sec: 0,
            tv_nsec: 0,
        };
        // SAFETY: writes one timespec.
        unsafe { libc::clock_gettime(libc::CLOCK_REALTIME, &mut ts) };
        let mut b = [0u8; 16];
        b[..8].copy_from_slice(&ts.tv_sec.to_le_bytes());
        b[8..].copy_from_slice(&(ts.tv_nsec / 1000).to_le_bytes());
        mem::write(out, &b)?;
        Ok(0)
    }

    pub(super) fn time(&self, out: u64) -> Result<u64, i64> {
        let mut ts = libc::timespec {
            tv_sec: 0,
            tv_nsec: 0,
        };
        // SAFETY: writes one timespec.
        unsafe { libc::clock_gettime(libc::CLOCK_REALTIME, &mut ts) };
        let t = ts.tv_sec as u64;
        if out != 0 {
            mem::write(out, &t.to_le_bytes())?;
        }
        Ok(t)
    }

    pub(super) fn epoll_ctl(&self, a: [u64; 6]) -> Result<u64, i64> {
        let ev: Option<EpollEventAarch64> = if a[3] != 0 {
            let mut b = [0u8; EpollEventX86_64::SIZE];
            mem::read(a[3], &mut b)?;
            Some(EpollEventX86_64::from_bytes(&b).into())
        } else {
            None
        };
        let p = ev
            .as_ref()
            .map_or(0, |e| e as *const EpollEventAarch64 as u64);
        // SAFETY: `ev` is a host-layout event living across the call.
        chk(unsafe { sys(libc::SYS_epoll_ctl, [a[0], a[1], a[2], p, 0, 0]) })
    }

    /// `epoll_pwait2`: like `epoll_pwait` with a `timespec *` timeout.
    pub(super) fn epoll_wait2(&self, a: [u64; 6]) -> Result<u64, i64> {
        self.epoll_common(
            libc::SYS_epoll_pwait2,
            a[0],
            a[1],
            a[2] as i32,
            a[3],
            a[4],
            a[5],
        )
    }

    pub(super) fn epoll_wait(
        &self,
        fd: u64,
        out: u64,
        max: i32,
        timeout: u64,
        sigmask: u64,
        sigsz: u64,
    ) -> Result<u64, i64> {
        self.epoll_common(libc::SYS_epoll_pwait, fd, out, max, timeout, sigmask, sigsz)
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn epoll_common(
        &self,
        host_nr: libc::c_long,
        fd: u64,
        out: u64,
        max: i32,
        timeout: u64,
        sigmask: u64,
        sigsz: u64,
    ) -> Result<u64, i64> {
        if max <= 0 {
            return Err(EINVAL);
        }
        const STACK_MAX: usize = 64;
        let cap = (max as usize).min(4096);
        if cap <= STACK_MAX {
            let mut evs = [EpollEventAarch64::default(); STACK_MAX];
            // SAFETY: `evs[..cap]` holds `cap` host-layout events.
            let n = chk(unsafe {
                sys(
                    host_nr,
                    [
                        fd,
                        evs.as_mut_ptr() as u64,
                        cap as u64,
                        timeout,
                        sigmask,
                        sigsz,
                    ],
                )
            })? as usize;
            let mut buf = [0u8; STACK_MAX * EpollEventX86_64::SIZE];
            let out_bytes = &mut buf[..n * EpollEventX86_64::SIZE];
            crate::abi::stat::epoll_events_to_x86_64(&evs[..n], out_bytes);
            mem::write(out, out_bytes)?;
            return Ok(n as u64);
        }
        let mut evs = vec![EpollEventAarch64::default(); cap];
        // SAFETY: `evs` holds `len` host-layout events.
        let n = chk(unsafe {
            sys(
                host_nr,
                [
                    fd,
                    evs.as_mut_ptr() as u64,
                    evs.len() as u64,
                    timeout,
                    sigmask,
                    sigsz,
                ],
            )
        })? as usize;
        let mut buf = vec![0u8; n * EpollEventX86_64::SIZE];
        crate::abi::stat::epoll_events_to_x86_64(&evs[..n], &mut buf);
        mem::write(out, &buf)?;
        Ok(n as u64)
    }

    pub(super) fn uname(&self, out: u64) -> Result<u64, i64> {
        // SAFETY: zeroed utsname is valid; uname fills it.
        let mut u: libc::utsname = unsafe { core::mem::zeroed() };
        // SAFETY: writes our struct.
        if unsafe { libc::uname(&mut u) } != 0 {
            return Err(-errno());
        }
        let m = b"x86_64\0";
        for (d, s) in u
            .machine
            .iter_mut()
            .zip(m.iter().chain(core::iter::repeat(&0)))
        {
            *d = *s as libc::c_char;
        }
        // SAFETY: utsname is 6 × 65 plain bytes, same on every ABI.
        let bytes = unsafe {
            core::slice::from_raw_parts(
                &u as *const _ as *const u8,
                core::mem::size_of::<libc::utsname>(),
            )
        };
        mem::write(out, bytes)?;
        Ok(0)
    }

    /// Guest `mmap`: x86-only flags handled here, every placement inside the
    /// guest window via [`Vma`] + `MAP_FIXED_NOREPLACE`.
    pub(super) fn mmap(&self, a: [u64; 6]) -> Result<u64, i64> {
        let (addr, len, prot, gflags, fd, off) = (a[0], a[1], a[2] as u32, a[3] as u32, a[4], a[5]);
        if len == 0 || !off.is_multiple_of(PAGE) {
            return Err(EINVAL);
        }
        let len = page_up(len);
        let prot = self.guest_prot(prot);
        let (hflags, place) = flags::mmap::split(gflags);
        let hprot = flags::mmap::host_prot(prot) as u64;
        let top = self.layout.guest_top();
        let mut vma = self.vma.lock().unwrap_or_else(|e| e.into_inner());
        if place == Placement::Fixed {
            if !addr.is_multiple_of(PAGE) || addr.checked_add(len).is_none_or(|e| e > top) {
                return Err(EINVAL);
            }
            // Whatever was there goes: drop its translations and SMC holds.
            super::cache().release_pages(addr, addr + len);
            // SAFETY: the guest asked for exactly this range in its window.
            let r = chk(unsafe { sys(libc::SYS_mmap, [addr, len, hprot, hflags as u64, fd, off]) })
                .inspect_err(|_| super::host::invalidate_host_maps())?;
            super::host::host_maps_changed(r, r + len, MapChange::Map(hprot as u32));
            vma.reserve(r, len);
            drop(vma);
            self.note_mmap(r, len, prot, gflags, fd, off);
            return Ok(r);
        }
        // i386: `MAP_32BIT`/`MAP_ABOVE4G` are ignored (compat syscalls) and
        // the window ends below 4 GiB (`Layout::mmap_hi`).
        let (lo, hi) = match place {
            Placement::Low2G if !self.i386 => (MAP_32BIT_LO, MAP_32BIT_HI),
            Placement::Above4G if !self.i386 => (1 << 32, self.layout.mmap_hi),
            _ => (self.layout.mmap_lo, self.layout.mmap_hi),
        };
        for _ in 0..64 {
            let hint_ok = addr != 0
                && addr % PAGE == 0
                && addr >= lo
                && addr + len <= hi
                && vma.is_free(addr, len);
            let cand = if hint_ok {
                addr
            } else {
                vma.find_top_down(lo, hi, len, PAGE).ok_or(ENOMEM)?
            };
            let f = hflags as u64 | libc::MAP_FIXED_NOREPLACE as u64;
            // SAFETY: NOREPLACE never clobbers; the range is in the guest window.
            let r = unsafe { sys(libc::SYS_mmap, [cand, len, hprot, f, fd, off]) };
            if r == neg(EEXIST) {
                // The host owns something there: remember and try lower.
                vma.reserve(cand, len);
                continue;
            }
            let r = chk(r)?;
            if r != cand {
                // SAFETY: we just created it.
                unsafe { sys(libc::SYS_munmap, [r, len, 0, 0, 0, 0]) };
                return Err(ENOMEM);
            }
            super::host::host_maps_changed(r, r + len, MapChange::Map(hprot as u32));
            vma.reserve(r, len);
            drop(vma);
            self.note_mmap(r, len, prot, gflags, fd, off);
            return Ok(r);
        }
        Err(ENOMEM)
    }

    /// The guest `PROT_*` a mapping gets: `READ_IMPLIES_EXEC` adds
    /// `PROT_EXEC` to readable ones (x86 `do_mmap` / `do_mprotect_pkey`).
    pub(super) fn guest_prot(&self, prot: u32) -> u32 {
        if self.read_implies_exec && prot & flags::mmap::PROT_READ != 0 {
            prot | flags::mmap::PROT_EXEC
        } else {
            prot
        }
    }

    /// Record a new guest mapping in the map table (and, with the disk
    /// cache on, register immutable executable file mappings).
    pub(super) fn note_mmap(&self, addr: u64, len: u64, prot: u32, gflags: u32, fd: u64, off: u64) {
        super::vdso_fast::on_map_change(addr, addr + len);
        let anon = gflags & flags::mmap::MAP_ANONYMOUS != 0;
        let shared = gflags & 3 != flags::mmap::MAP_PRIVATE;
        let mut m = Mapping::anon(addr, addr + len, prot, Name::Anon);
        m.shared = shared;
        if !anon && let Some(id) = super::diskcache::FileId::of_fd(fd as i32) {
            m.offset = off;
            m.dev = dev_split(id.dev);
            m.inode = id.ino;
            m.name = Name::File(self.fd_path(fd));
            if self.disk_cache
                && !shared
                && prot & flags::mmap::PROT_EXEC != 0
                && prot & flags::mmap::PROT_WRITE == 0
            {
                super::diskcache::register(super::cache(), id, off, addr, len);
            }
        }
        if shared {
            super::cache().force_multi_thread(None);
        }
        if !anon && !shared && prot == flags::mmap::PROT_READ && len > 0 {
            super::register_readonly_range(super::cache(), addr, addr + len);
        }
        self.maps.write().unwrap_or_else(|e| e.into_inner()).map(m);
    }

    /// Guest path of an open fd (what `/proc/self/maps` shows).
    pub(super) fn fd_path(&self, fd: u64) -> String {
        std::fs::read_link(format!("/proc/self/fd/{fd}"))
            .ok()
            .and_then(|p| p.to_str().map(|s| self.fs.to_guest(s)))
            .unwrap_or_default()
    }

    /// Forget `[lo, hi)` in the map table, read-only proofs, and disk-cache modules.
    pub(super) fn note_unmap(&self, lo: u64, hi: u64) {
        super::vdso_fast::on_map_change(lo, hi);
        self.maps
            .write()
            .unwrap_or_else(|e| e.into_inner())
            .unmap(lo, hi);
        super::cache().invalidate_readonly_hints(lo, hi);
        super::cache().remove_pe_hints_range(lo, hi);
    }

    pub(super) fn munmap(&self, addr: u64, len: u64) -> Result<u64, i64> {
        if !addr.is_multiple_of(PAGE)
            || addr
                .checked_add(len)
                .is_none_or(|e| e > self.layout.guest_top())
        {
            return Err(EINVAL);
        }
        super::cache().release_pages(addr, addr.saturating_add(len));
        // SAFETY: guest range inside the guest window.
        chk(unsafe { sys(libc::SYS_munmap, [addr, len, 0, 0, 0, 0]) })?;
        super::host::host_maps_changed(addr, addr + page_up(len), MapChange::Unmap);
        self.vma
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .release(addr, len);
        self.note_unmap(addr, addr + page_up(len));
        Ok(0)
    }

    pub(super) fn mprotect(&self, addr: u64, len: u64, prot: u32) -> Result<u64, i64> {
        if addr
            .checked_add(len)
            .is_none_or(|e| e > self.layout.guest_top())
        {
            return Err(ENOMEM);
        }
        // `PROT_GROWSDOWN` (glibc's `_dl_make_stack_executable`): the kernel
        // extends the range down to the start of the stack mapping. The host
        // range is RW either way; the guest's `x` must cover the whole stack.
        let gstart = if prot & flags::mmap::PROT_GROWSDOWN != 0 {
            self.maps
                .read()
                .unwrap_or_else(|e| e.into_inner())
                .find(addr)
                .map_or(addr, |m| m.start.min(addr))
        } else {
            addr
        };
        let raw_prot = prot;
        let prot = self.guest_prot(prot & 7);
        let hprot = flags::mmap::host_prot(prot) as u64;
        // Private file mappings that turn RX now (not RX before): with the
        // disk cache, their code goes to `.armorcache` like `note_mmap`'s.
        let rx_hi = addr.saturating_add(page_up(len));
        let to_rx: Vec<Mapping> = if self.disk_cache
            && prot & flags::mmap::PROT_EXEC != 0
            && prot & flags::mmap::PROT_WRITE == 0
        {
            self.maps
                .read()
                .unwrap_or_else(|e| e.into_inner())
                .overlapping(addr, rx_hi)
                .filter(|m| {
                    crate::maps::Maps::is_private_file(m)
                        && (m.prot & flags::mmap::PROT_EXEC == 0
                            || m.prot & flags::mmap::PROT_WRITE != 0)
                })
                .cloned()
                .collect()
        } else {
            Vec::new()
        };
        let (lo, hi) = (addr, addr + len);
        let cache = super::cache();
        // Inspect the current private mapping state over `[lo, rx_hi)` to
        // handle common zero-modification transitions without nuking code:
        // no-op (`old == new`), lazy `RX -> RWX`, clean `RWX -> RX`, `R -> RX`,
        // and pure-NX `RX -> R/NONE`.
        let (old_exec_or_ro, fast_class) = {
            let maps = self.maps.read().unwrap_or_else(|e| e.into_inner());
            let mut had_exec = false;
            let mut had_ro = false;
            let mut covered = lo;
            let mut all_private = true;
            let mut uniform_old: Option<u32> = None;
            let mut uniform = true;
            for m in maps.overlapping(lo, rx_hi) {
                if m.prot & flags::mmap::PROT_EXEC != 0 {
                    had_exec = true;
                }
                if m.prot == flags::mmap::PROT_READ {
                    had_ro = true;
                }
                if m.shared {
                    all_private = false;
                }
                if m.start <= covered {
                    covered = covered.max(m.end.min(rx_hi));
                }
                match uniform_old {
                    None => uniform_old = Some(m.prot),
                    Some(prev) if prev != m.prot => uniform = false,
                    _ => {}
                }
            }
            let eligible = len > 0
                && addr.is_multiple_of(PAGE)
                && raw_prot & flags::mmap::PROT_GROWSDOWN == 0
                && all_private
                && covered >= rx_hi
                && uniform;
            let old_p = if eligible { uniform_old } else { None };
            ((had_exec, had_ro), old_p)
        };
        if let Some(old_p) = fast_class {
            const RX: u32 = flags::mmap::PROT_READ | flags::mmap::PROT_EXEC;
            const RWX: u32 =
                flags::mmap::PROT_READ | flags::mmap::PROT_WRITE | flags::mmap::PROT_EXEC;
            const R: u32 = flags::mmap::PROT_READ;
            const NONE: u32 = flags::mmap::PROT_NONE;
            if old_p == prot {
                return Ok(0);
            }
            if old_p == R && prot == RX {
                // Host already has `PROT_READ`; only guest `x` turns on.
                super::vdso_fast::on_map_change(lo, rx_hi);
                self.maps
                    .write()
                    .unwrap_or_else(|e| e.into_inner())
                    .protect(lo, rx_hi, prot);
                for m in &to_rx {
                    let (s, e) = (m.start.max(addr), m.end.min(rx_hi));
                    let off = m.offset + (s - m.start);
                    super::diskcache::register_content(cache, m.dev, m.inode, off, s, e - s);
                }
                return Ok(0);
            }
            if old_p == RX && (prot == R || prot == NONE) {
                let r = if prot == NONE {
                    // SAFETY: guest range inside the guest window.
                    chk(unsafe { sys(libc::SYS_mprotect, [addr, len, hprot, 0, 0, 0]) })
                } else {
                    Ok(0)
                };
                if r.is_ok() {
                    if prot == NONE {
                        super::host::host_maps_changed(lo, rx_hi, MapChange::Protect(hprot as u32));
                    }
                    super::vdso_fast::on_map_change(lo, rx_hi);
                    self.maps
                        .write()
                        .unwrap_or_else(|e| e.into_inner())
                        .protect(lo, rx_hi, prot);
                    cache.invalidate_nx(lo, rx_hi);
                    return Ok(0);
                }
                super::host::invalidate_host_maps();
                return r;
            }
            if old_p == RX && prot == RWX {
                let mut err: Option<i64> = None;
                let handled = cache.upgrade_ro_to_rwx(lo, rx_hi, |writable_runs| {
                    for &(rlo, rhi) in writable_runs {
                        // SAFETY: private guest sub-range inside the guest window.
                        if let Err(e) = chk(unsafe {
                            sys(libc::SYS_mprotect, [rlo, rhi - rlo, hprot, 0, 0, 0])
                        }) {
                            err = Some(e);
                            super::host::invalidate_host_maps();
                            return false;
                        }
                        super::host::host_maps_changed(rlo, rhi, MapChange::Protect(hprot as u32));
                    }
                    super::vdso_fast::on_map_change(lo, rx_hi);
                    self.maps
                        .write()
                        .unwrap_or_else(|e| e.into_inner())
                        .protect(lo, rx_hi, prot);
                    true
                });
                if handled {
                    return Ok(0);
                }
                if let Some(e) = err {
                    return Err(e);
                }
            }
            if old_p == RWX && prot == RX {
                let mut err: Option<i64> = None;
                let handled = cache.downgrade_rwx_to_rx(lo, rx_hi, |need_ro_runs| {
                    for &(rlo, rhi) in need_ro_runs {
                        // SAFETY: private guest sub-range inside the guest window.
                        if let Err(e) = chk(unsafe {
                            sys(libc::SYS_mprotect, [rlo, rhi - rlo, hprot, 0, 0, 0])
                        }) {
                            err = Some(e);
                            super::host::invalidate_host_maps();
                            return false;
                        }
                        super::host::host_maps_changed(rlo, rhi, MapChange::Protect(hprot as u32));
                    }
                    super::vdso_fast::on_map_change(lo, rx_hi);
                    self.maps
                        .write()
                        .unwrap_or_else(|e| e.into_inner())
                        .protect(lo, rx_hi, prot);
                    true
                });
                if handled {
                    for m in &to_rx {
                        let (s, e) = (m.start.max(addr), m.end.min(rx_hi));
                        let off = m.offset + (s - m.start);
                        super::diskcache::register_content(cache, m.dev, m.inode, off, s, e - s);
                    }
                    return Ok(0);
                }
                if let Some(e) = err {
                    return Err(e);
                }
            }
        }
        let touches_code = old_exec_or_ro.0
            || prot & flags::mmap::PROT_EXEC != 0
            || cache.has_tracked_pages(lo, hi);
        let breaks_ro =
            (prot & flags::mmap::PROT_WRITE != 0) || (prot & flags::mmap::PROT_READ == 0);
        if breaks_ro && old_exec_or_ro.1 {
            cache.invalidate_readonly_hints(lo, rx_hi);
        }
        super::vdso_fast::on_map_change(gstart.min(lo), rx_hi);
        if touches_code {
            cache.begin_protect(lo, hi, false);
        }
        // SAFETY: guest range inside the guest window.
        let r = chk(unsafe { sys(libc::SYS_mprotect, [addr, len, hprot, 0, 0, 0]) });
        // Update `HOST_MAPS` and `GUEST_MAPS` before `end_protect`, so any
        // thread resuming compiles right after sees the new guest prot.
        match r {
            Ok(_) => {
                super::host::host_maps_changed(lo, rx_hi, MapChange::Protect(hprot as u32));
                self.maps
                    .write()
                    .unwrap_or_else(|e| e.into_inner())
                    .protect(gstart.min(lo), rx_hi, prot);
            }
            // The kernel may have changed the part before a hole.
            Err(_) => super::host::invalidate_host_maps(),
        }
        if touches_code {
            cache.end_protect(
                lo,
                hi,
                r.is_ok(),
                prot & flags::mmap::PROT_WRITE != 0,
                false,
            );
        }
        if r.is_ok() {
            if prot & flags::mmap::PROT_WRITE != 0 {
                let touches_shared = self
                    .maps
                    .read()
                    .unwrap_or_else(|e| e.into_inner())
                    .overlapping(lo, rx_hi)
                    .any(|m| m.shared);
                if touches_shared {
                    cache.force_multi_thread(None);
                }
                cache.invalidate_readonly_hints(lo, rx_hi);
                cache.remove_pe_hints_range(lo, rx_hi);
            } else if breaks_ro {
                cache.invalidate_readonly_hints(lo, rx_hi);
            }
            for m in &to_rx {
                let (s, e) = (m.start.max(addr), m.end.min(rx_hi));
                let off = m.offset + (s - m.start);
                super::diskcache::register_content(cache, m.dev, m.inode, off, s, e - s);
            }
        }
        r
    }

    pub(super) fn mremap(&self, a: [u64; 6]) -> Result<u64, i64> {
        const MREMAP_MAYMOVE: u64 = 1;
        const MREMAP_FIXED: u64 = 2;
        let (old, olen, nlen, fl, naddr) = (a[0], a[1], page_up(a[2]), a[3], a[4]);
        super::cache().release_pages(old, old.saturating_add(olen));
        let mut vma = self.vma.lock().unwrap_or_else(|e| e.into_inner());
        if fl & MREMAP_FIXED != 0 {
            if naddr
                .checked_add(nlen)
                .is_none_or(|e| e > self.layout.guest_top())
            {
                return Err(EINVAL);
            }
            // SAFETY: guest ranges inside the guest window.
            let r = chk(unsafe { sys(libc::SYS_mremap, [old, olen, nlen, fl, naddr, 0]) })?;
            vma.release(old, olen);
            vma.reserve(r, nlen);
            self.note_remap(old, olen, r, nlen);
            return Ok(r);
        }
        // In place first (grows only into free space the kernel can see).
        // SAFETY: guest range; no move.
        let r = unsafe { sys(libc::SYS_mremap, [old, olen, nlen, 0, 0, 0]) };
        if !is_err(r) {
            vma.release(old, olen);
            vma.reserve(old, nlen);
            self.note_remap(old, olen, old, nlen);
            return Ok(r);
        }
        if fl & MREMAP_MAYMOVE == 0 {
            return chk(r);
        }
        // Move: claim a guest-window range with a placeholder, then move
        // over the placeholder (MREMAP_FIXED replaces only what we own).
        let cand = vma
            .find_top_down(self.layout.mmap_lo, self.layout.mmap_hi, nlen, PAGE)
            .ok_or(ENOMEM)?;
        let f = (libc::MAP_PRIVATE | libc::MAP_ANONYMOUS | libc::MAP_FIXED_NOREPLACE) as u64;
        // SAFETY: NOREPLACE placeholder in the guest window.
        let ph = chk(unsafe { sys(libc::SYS_mmap, [cand, nlen, 0, f, u64::MAX, 0]) })?;
        // SAFETY: moves the guest mapping over our own placeholder.
        let r = chk(unsafe {
            sys(
                libc::SYS_mremap,
                [old, olen, nlen, MREMAP_MAYMOVE | MREMAP_FIXED, ph, 0],
            )
        })?;
        vma.release(old, olen);
        vma.reserve(r, nlen);
        self.note_remap(old, olen, r, nlen);
        Ok(r)
    }

    pub(super) fn note_remap(&self, old: u64, olen: u64, new: u64, nlen: u64) {
        self.maps
            .write()
            .unwrap_or_else(|e| e.into_inner())
            .remap(old, page_up(olen), new, nlen);
        super::cache().invalidate_readonly_hints(old, old + page_up(olen));
        super::cache().remove_pe_hints_range(old, old + page_up(olen));
    }

    /// `shmat`: without an address, place the segment in the guest window
    /// (the host kernel would pick an address above 2^47).
    pub(super) fn shmat(&self, id: u64, addr: u64, flg: u64) -> Result<u64, i64> {
        // SAFETY: zeroed shmid_ds is valid; IPC_STAT fills it.
        let mut ds: libc::shmid_ds = unsafe { core::mem::zeroed() };
        // SAFETY: IPC_STAT (2) into our struct.
        chk(unsafe { sys(libc::SYS_shmctl, [id, 2, &mut ds as *mut _ as u64, 0, 0, 0]) })?;
        let len = page_up(ds.shm_segsz as u64);
        let mut vma = self.vma.lock().unwrap_or_else(|e| e.into_inner());
        let at = if addr == 0 {
            vma.find_top_down(self.layout.mmap_lo, self.layout.mmap_hi, len, PAGE)
                .ok_or(ENOMEM)?
        } else if addr
            .checked_add(len)
            .is_some_and(|e| e <= self.layout.guest_top())
        {
            addr
        } else {
            return Err(EINVAL);
        };
        const SHM_RDONLY: u64 = 0o10000;
        const SHM_EXEC: u64 = 0o100000;
        // SAFETY: attaches at a guest-window address; `SHM_EXEC` stays in
        // the guest map (no host `PROT_EXEC` on guest memory).
        let r = chk(unsafe { sys(libc::SYS_shmat, [id, at, flg & !SHM_EXEC, 0, 0, 0]) })?;
        super::cache().force_multi_thread(None);
        vma.reserve(r, len);
        let prot = flags::mmap::PROT_READ
            | if flg & SHM_RDONLY == 0 {
                flags::mmap::PROT_WRITE
            } else {
                0
            }
            | if flg & SHM_EXEC != 0 {
                flags::mmap::PROT_EXEC
            } else {
                0
            };
        let mut m = Mapping::anon(
            r,
            r + len,
            self.guest_prot(prot),
            Name::File(format!("/SYSV{id:08x} (deleted)")),
        );
        m.shared = true;
        self.maps.write().unwrap_or_else(|e| e.into_inner()).map(m);
        Ok(r)
    }

    pub(super) fn shmdt(&self, addr: u64) -> Result<u64, i64> {
        let range = self
            .maps
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .find(addr)
            .map(|m| (m.start, m.end));
        if let Some((lo, hi)) = range {
            super::cache().release_pages(lo, hi);
        }
        // SAFETY: detaches a guest-window segment.
        chk(unsafe { sys(libc::SYS_shmdt, [addr, 0, 0, 0, 0, 0]) })?;
        if let Some((lo, hi)) = range {
            self.vma
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .release(lo, hi - lo);
            self.note_unmap(lo, hi);
        }
        Ok(0)
    }

    /// Emulated `brk` over the range reserved after the program.
    pub(super) fn brk(&self, want: u64) -> u64 {
        let mut b = self.brk.lock().unwrap_or_else(|e| e.into_inner());
        let (start, cur) = *b;
        if want < start || want > start + BRK_MAX {
            return cur;
        }
        let (old_end, new_end) = (page_up(cur), page_up(want));
        if new_end > old_end {
            let f = (libc::MAP_PRIVATE | libc::MAP_ANONYMOUS | libc::MAP_FIXED_NOREPLACE) as u64;
            let p = (libc::PROT_READ | libc::PROT_WRITE) as u64;
            // SAFETY: fresh pages inside the reserved brk range.
            let r = unsafe {
                sys(
                    libc::SYS_mmap,
                    [old_end, new_end - old_end, p, f, u64::MAX, 0],
                )
            };
            if r != old_end {
                return cur;
            }
            super::host::host_maps_changed(old_end, new_end, MapChange::Map(p as u32));
            let rw = flags::mmap::PROT_READ | flags::mmap::PROT_WRITE;
            self.maps
                .write()
                .unwrap_or_else(|e| e.into_inner())
                .map(Mapping::anon(start, new_end, rw, Name::Heap));
        } else if new_end < old_end {
            super::cache().release_pages(new_end, old_end);
            // SAFETY: our own brk pages.
            unsafe { sys(libc::SYS_munmap, [new_end, old_end - new_end, 0, 0, 0, 0]) };
            super::host::host_maps_changed(new_end, old_end, MapChange::Unmap);
            self.note_unmap(new_end, old_end);
        }
        b.1 = want;
        want
    }

    pub(super) fn rt_sigaction(
        &self,
        signo: u64,
        act: u64,
        oact: u64,
        size: u64,
    ) -> Result<u64, i64> {
        if size != 8
            || signo == 0
            || signo > 64
            || signo == sig::SIGKILL as u64
            || signo == sig::SIGSTOP as u64
        {
            return Err(EINVAL);
        }
        let i = (signo - 1) as usize;
        let mut t = self.sigactions.lock().unwrap_or_else(|e| e.into_inner());
        if oact != 0 {
            mem::write(oact, &t[i].to_bytes())?;
        }
        if act == 0 {
            return Ok(0);
        }
        let mut b = [0u8; KernelSigaction::SIZE];
        mem::read(act, &mut b)?;
        let new = KernelSigaction::from_bytes(&b);
        t[i] = new;
        signals::set_host_disposition(signo as u32, new.handler);
        Ok(0)
    }

    pub(super) fn rt_sigprocmask(
        &self,
        ctx: &mut ThreadCtx,
        how: u64,
        set: u64,
        oset: u64,
        size: u64,
    ) -> Result<u64, i64> {
        if size != 8 {
            return Err(EINVAL);
        }
        let old = ctx.sigmask;
        if set != 0 {
            let s = mem::read_u64(set)?;
            ctx.sigmask = match how {
                0 => old | s,  // SIG_BLOCK
                1 => old & !s, // SIG_UNBLOCK
                2 => s,        // SIG_SETMASK
                _ => return Err(EINVAL),
            } & !crate::signal::UNBLOCKABLE;
            signals::set_host_mask(ctx.sigmask);
        }
        if oset != 0 {
            mem::write(oset, &old.to_le_bytes())?;
        }
        Ok(0)
    }

    pub(super) fn clone_call(
        &'static self,
        st: &mut CpuState,
        ctx: &mut ThreadCtx,
        next_rip: u64,
        c: CloneArgs,
        run_child: fn(&'static Process, CpuState, ThreadCtx),
    ) -> Result<u64, i64> {
        // The child resumes after the `syscall` with rax = 0 and the
        // architectural rcx/r11 the instruction leaves.
        let sigmask = ctx.sigmask;
        let mut child = CpuState::default();
        copy_guest_state(&mut child, st);
        // x86-64 `syscall` leaves rcx/r11 set; i386 `int 0x80` only eax.
        let gate = if self.i386 {
            crate::abi::x86_64::Gate::Int80
        } else {
            crate::abi::x86_64::Gate::Syscall
        };
        crate::abi::x86_64::complete(&mut child, gate, next_rip, 0);
        if c.newsp != 0 {
            if self.i386 {
                child.set_esp(c.newsp as u32);
            } else {
                child.gpr[reg::RSP] = c.newsp;
            }
        }
        // The child's TLS: x86-64 FS base, or (i386) a GDT slot from a
        // `struct user_desc`, which the current %gs selector then names.
        let (mut tls, sel) = (ctx.tls, ctx.sel);
        if c.flags & CLONE_SETTLS != 0 {
            if self.i386 {
                let mut b = [0u8; 16];
                mem::read(c.tls, &mut b)?;
                let mut d = crate::abi::i386::UserDesc::from_bytes(&b);
                d.entry_number = crate::abi::i386::clone_tls_entry(d.entry_number, sel[1]);
                tls.set(d)?;
                child.seg_base[1] = tls.base_for_selector(sel[1]).unwrap_or(0);
            } else {
                child.seg_base[0] = c.tls;
            }
        }
        if c.flags & CLONE_THREAD != 0 && c.flags & CLONE_VM != 0 {
            // Transition out of single-thread TSO mode synchronously BEFORE
            // spawning the 2nd thread so it never sees ST-TSO code.
            super::cache().force_multi_thread(None);
            // Seccomp filters are inherited by new threads (and forks).
            let seccomp = (ctx.seccomp.clone(), ctx.seccomp_mode, ctx.seccomp_gen);
            let ready = std::sync::Arc::new(std::sync::atomic::AtomicU32::new(0));
            let ready_child = std::sync::Arc::clone(&ready);
            std::thread::Builder::new()
                .stack_size(2 << 20)
                .spawn(move || {
                    // Replace the inherited parent altstack before waking the
                    // parent so the parent can safely exit/unmap its own.
                    super::fault::alt_stack();
                    // SAFETY: no arguments.
                    let tid = unsafe { libc::gettid() } as u32;
                    if c.flags & CLONE_CHILD_SETTID != 0 {
                        let _ = mem::write_u32(c.child_tid, tid);
                    }
                    if c.flags & CLONE_PARENT_SETTID != 0 {
                        let _ = mem::write_u32(c.parent_tid, tid);
                    }
                    ready_child.store(tid, std::sync::atomic::Ordering::Release);
                    // SAFETY: FUTEX_WAKE_PRIVATE on the AtomicU32 inside `ready_child`.
                    unsafe {
                        libc::syscall(
                            libc::SYS_futex,
                            std::sync::Arc::as_ptr(&ready_child),
                            libc::FUTEX_WAKE | libc::FUTEX_PRIVATE_FLAG,
                            1i32,
                            0usize,
                            0usize,
                            0u32,
                        );
                    }
                    drop(ready_child);
                    let ctx = ThreadCtx {
                        clear_child_tid: if c.flags & CLONE_CHILD_CLEARTID != 0 {
                            c.child_tid
                        } else {
                            0
                        },
                        // New threads inherit the mask and the TLS slots,
                        // not the altstack or Syscall User Dispatch.
                        sigmask,
                        tls,
                        sel,
                        seccomp: seccomp.0,
                        seccomp_mode: seccomp.1,
                        seccomp_gen: seccomp.2,
                        ..ThreadCtx::default()
                    };
                    ctx.seccomp_view();
                    run_child(self, child, ctx);
                })
                .map_err(|_| EAGAIN)?;
            loop {
                let tid = ready.load(std::sync::atomic::Ordering::Acquire);
                if tid != 0 {
                    return Ok(u64::from(tid));
                }
                // SAFETY: FUTEX_WAIT_PRIVATE while `ready == 0`.
                unsafe {
                    libc::syscall(
                        libc::SYS_futex,
                        std::sync::Arc::as_ptr(&ready),
                        libc::FUTEX_WAIT | libc::FUTEX_PRIVATE_FLAG,
                        0u32,
                        0usize,
                        0usize,
                        0u32,
                    );
                }
            }
        }
        // Processes (fork, vfork, posix_spawn's CLONE_VM|CLONE_VFORK): a
        // host fork; the child continues in the same dispatcher on its new
        // stack. With CLONE_VFORK the parent waits, as Linux does, until the
        // child execs or exits: a close-on-exec pipe end held by the child
        // reaches EOF at either. (Shared memory isn't, so posix_spawn's
        // in-memory error word stays 0 in the parent: an exec failure shows
        // up as the child's exit 127.)
        let vfork = c.flags & CLONE_VFORK != 0;
        let mut pipe = [-1i32; 2];
        // SAFETY: pipe2 fills two fds.
        if vfork && unsafe { libc::pipe2(pipe.as_mut_ptr(), libc::O_CLOEXEC) } != 0 {
            return Err(-errno());
        }
        // Quiesce all Cache spinlocks across fork() so the child inherits no
        // held locks, then prune dead parent threads and reset DiskCache staging
        // in the child so it cannot corrupt parent `.armorcache` appends or hang
        // on future arena flushes.
        let fork_guard = super::cache().quiesce_for_fork();
        // SAFETY: fork in the calling thread; the child only continues the
        // guest on this thread.
        let pid = unsafe { libc::fork() };
        if pid < 0 {
            drop(fork_guard);
            return Err(-errno());
        }
        if pid == 0 {
            // SAFETY: single-threaded child process; `st` is the surviving thread's CpuState.
            unsafe { fork_guard.after_fork_child(st as *mut CpuState) };
            // Syscall User Dispatch isn't inherited across fork (prctl(2)).
            ctx.sud = crate::signal::Sud::default();
            super::syscall_fast::reset_sud_after_fork();
            if c.flags & crate::abi::x86_64::CLONE_CLEAR_SIGHAND != 0 {
                signals::clear_handlers(self);
            }
            super::ptrace::retid(ctx.pt_slot);
            if vfork {
                // SAFETY: our own pipe fds; keep the write end out of the
                // guest's low fd range.
                unsafe {
                    libc::close(pipe[0]);
                    let hi = libc::fcntl(pipe[1], libc::F_DUPFD_CLOEXEC, 1000);
                    if hi >= 0 {
                        libc::close(pipe[1]);
                    }
                }
            }
            if c.newsp != 0 {
                if self.i386 {
                    st.set_esp(c.newsp as u32);
                } else {
                    st.gpr[reg::RSP] = c.newsp;
                }
            }
            if c.flags & CLONE_SETTLS != 0 {
                if self.i386 {
                    ctx.tls = tls;
                    st.seg_base[1] = child.seg_base[1];
                } else {
                    st.seg_base[0] = c.tls;
                }
            }
            // SAFETY: no arguments.
            let tid = unsafe { libc::gettid() } as u32;
            if c.flags & CLONE_CHILD_SETTID != 0 {
                let _ = mem::write_u32(c.child_tid, tid);
            }
            if c.flags & CLONE_CHILD_CLEARTID != 0 {
                ctx.clear_child_tid = c.child_tid;
            }
            return Ok(0);
        }
        if c.flags & CLONE_PARENT_SETTID != 0 {
            let _ = mem::write_u32(c.parent_tid, pid as u32);
        }
        if vfork {
            // SAFETY: our pipe; read until the child's end closes (exec/exit).
            unsafe {
                libc::close(pipe[1]);
                let mut b = [0u8; 1];
                while libc::read(pipe[0], b.as_mut_ptr().cast(), 1) < 0
                    && errno() == libc::EINTR as i64
                {}
                libc::close(pipe[0]);
            }
        }
        Ok(pid as u64)
    }

    /// `clone3(args, size)`: the same clone, from `struct clone_args`.
    pub(super) fn clone3(
        &'static self,
        st: &mut CpuState,
        ctx: &mut ThreadCtx,
        next_rip: u64,
        args: u64,
        size: u64,
        run_child: fn(&'static Process, CpuState, ThreadCtx),
    ) -> Result<u64, i64> {
        if size > 4096 {
            return Err(E2BIG);
        }
        let mut b = vec![0u8; size as usize];
        mem::read(args, &mut b)?;
        let c = CloneArgs::from_clone3(&b)?;
        self.clone_call(st, ctx, next_rip, c, run_child)
    }

    /// `execve`: x86 programs and scripts re-execute Armor, native programs
    /// run directly (`crate::exec`).
    pub(super) fn execve(
        &self,
        path: u64,
        argv: u64,
        envp: u64,
        seccomp: &crate::seccomp::Chain,
    ) -> Result<u64, i64> {
        let gpath = String::from_utf8(mem::read_cstr(path, 4096)?).map_err(|_| ENOENT)?;
        // i386 argv/envp are arrays of 32-bit pointers.
        let (argv, envp) = if self.i386 {
            (mem::read_str_array32(argv)?, mem::read_str_array32(envp)?)
        } else {
            (mem::read_str_array(argv)?, mem::read_str_array(envp)?)
        };
        let p = self.path(AT_FDCWD, path, true)?;
        let host = match &p {
            PathArg::Virtual(VirtualFile::SelfExe) => self.exe_host.clone(),
            PathArg::Host(c) | PathArg::PidExe { target: c, .. } => {
                PathBuf::from(c.to_string_lossy().into_owned())
            }
            _ => return Err(ENOENT),
        };
        let mut head = vec![0u8; crate::exec::BINPRM_BUF_SIZE];
        let n = std::fs::File::open(&host)
            .and_then(|mut f| std::io::Read::read(&mut f, &mut head))
            .map_err(|e| e.raw_os_error().map(i64::from).unwrap_or(EACCES))?;
        head.truncate(n);
        let kind = crate::exec::classify(&head);
        let argv_s: Vec<String> = argv
            .iter()
            .map(|a| String::from_utf8_lossy(a).into_owned())
            .collect();
        // Seccomp filters survive execve: the new Armor reads them from an
        // inherited fd. A native program runs without them (it has no x86
        // syscalls to filter).
        let mut flags = self.armor_flags.clone();
        let mut filter_fd = None;
        if seccomp.is_some() && !matches!(kind, crate::exec::ExecKind::Native) {
            let fd = memfd_with(b"armor-seccomp", &crate::seccomp::serialize(seccomp))? as i32;
            // SAFETY: our memfd; a copy without CLOEXEC above the guest's
            // usual fd range.
            let hi = unsafe { libc::fcntl(fd, libc::F_DUPFD, 1000) };
            // SAFETY: our memfd.
            unsafe { libc::close(fd) };
            if hi < 0 {
                return Err(-errno());
            }
            flags.push("--seccomp-fd".into());
            flags.push(hi.to_string());
            filter_fd = Some(hi);
        }
        let (prog, args): (PathBuf, Vec<String>) = match kind {
            crate::exec::ExecKind::Unknown => return Err(ENOEXEC),
            crate::exec::ExecKind::Native => (host, argv_s),
            k => (
                PathBuf::from("/proc/self/exe"),
                crate::exec::reexec_argv(&flags, &k, &gpath, &argv_s),
            ),
        };
        let c = |b: &[u8]| CString::new(b.to_vec()).map_err(|_| EINVAL);
        let prog = cstring(&prog)?;
        let args: Vec<CString> = args
            .iter()
            .map(|s| c(s.as_bytes()))
            .collect::<Result<_, _>>()?;
        let envs: Vec<CString> = envp.iter().map(|s| c(s)).collect::<Result<_, _>>()?;
        self.save_caches();
        let mut av: Vec<*const libc::c_char> = args.iter().map(|s| s.as_ptr()).collect();
        av.push(core::ptr::null());
        let mut ev: Vec<*const libc::c_char> = envs.iter().map(|s| s.as_ptr()).collect();
        ev.push(core::ptr::null());
        // SAFETY: NUL-terminated arrays of live CStrings.
        unsafe { libc::execve(prog.as_ptr(), av.as_ptr(), ev.as_ptr()) };
        let e = -errno();
        if let Some(fd) = filter_fd {
            // SAFETY: our memfd copy.
            unsafe { libc::close(fd) };
        }
        Err(e)
    }

    /// `seccomp(2)` and `prctl(PR_SET_SECCOMP)`.
    pub(super) fn seccomp_call(
        &self,
        ctx: &mut ThreadCtx,
        op: u64,
        flags: u64,
        uargs: u64,
    ) -> Result<u64, i64> {
        use crate::seccomp::{self as sc, op as o};
        self.seccomp_adopt(ctx);
        match op {
            o::SET_MODE_STRICT => {
                if flags != 0 || uargs != 0 || ctx.seccomp_mode == sc::MODE_FILTER {
                    return Err(EINVAL);
                }
                ctx.seccomp_mode = sc::MODE_STRICT;
            }
            o::SET_MODE_FILTER => {
                if flags & !o::ALL_FLAGS != 0 || flags & o::FLAG_NEW_LISTENER != 0 {
                    // No user-notification listeners (yet).
                    return Err(EINVAL);
                }
                if ctx.seccomp_mode == sc::MODE_STRICT {
                    return Err(EINVAL);
                }
                // The kernel's rule: no_new_privs, or CAP_SYS_ADMIN (root).
                // SAFETY: no pointers.
                let nnp = unsafe { libc::prctl(libc::PR_GET_NO_NEW_PRIVS, 0, 0, 0, 0) } == 1;
                // SAFETY: no arguments.
                if !nnp && unsafe { libc::geteuid() } != 0 {
                    return Err(EACCES);
                }
                // struct sock_fprog: u16 len, then the filter pointer
                // (x86-64 at 8, i386 at 4).
                let (len, ptr) = if self.i386 {
                    let mut b = [0u8; 8];
                    mem::read(uargs, &mut b)?;
                    (
                        u16::from_le_bytes([b[0], b[1]]),
                        u64::from(u32::from_le_bytes([b[4], b[5], b[6], b[7]])),
                    )
                } else {
                    let mut b = [0u8; 16];
                    mem::read(uargs, &mut b)?;
                    let mut p = [0u8; 8];
                    p.copy_from_slice(&b[8..]);
                    (u16::from_le_bytes([b[0], b[1]]), u64::from_le_bytes(p))
                };
                if len == 0 || usize::from(len) > sc::MAX_INSNS {
                    return Err(EINVAL);
                }
                let mut raw = vec![0u8; usize::from(len) * 8];
                mem::read(ptr, &mut raw)?;
                let mut prog = sc::parse(&raw)?;
                sc::check(&mut prog)?;
                let chain = sc::attach(&ctx.seccomp, prog, flags & o::FLAG_LOG != 0)?;
                // Disable fast syscalls BEFORE publishing `seccomp_gen` so sibling threads
                // cannot race past `SLOW_MASK` on `SECCOMP_FILTER_FLAG_TSYNC`.
                super::syscall_fast::disable_for_seccomp();
                if flags & o::FLAG_TSYNC != 0 {
                    let mut s = self.seccomp_sync.lock().unwrap_or_else(|e| e.into_inner());
                    *s = (chain.clone(), sc::MODE_FILTER);
                    ctx.seccomp_gen = self
                        .seccomp_gen
                        .fetch_add(1, std::sync::atomic::Ordering::AcqRel)
                        + 1;
                    drop(s);
                    armor_runtime::Host::process_barrier(&super::cache().host);
                }
                ctx.seccomp = chain;
                ctx.seccomp_mode = sc::MODE_FILTER;
            }
            o::GET_ACTION_AVAIL => {
                if flags != 0 {
                    return Err(EINVAL);
                }
                let a = mem::read_u32(uargs)?;
                return if sc::action_avail(a) {
                    Ok(0)
                } else {
                    Err(EOPNOTSUPP)
                };
            }
            o::GET_NOTIF_SIZES => {
                if flags != 0 {
                    return Err(EINVAL);
                }
                // struct seccomp_notif_sizes { u16 notif, resp, data }.
                let mut b = [0u8; 6];
                b[..2].copy_from_slice(&80u16.to_le_bytes());
                b[2..4].copy_from_slice(&24u16.to_le_bytes());
                b[4..].copy_from_slice(&64u16.to_le_bytes());
                mem::write(uargs, &b)?;
                return Ok(0);
            }
            _ => return Err(EINVAL),
        }
        ctx.seccomp_view();
        super::syscall_fast::disable_for_seccomp();
        Ok(0)
    }

    /// Take the list a `TSYNC` filter gave every thread.
    pub fn seccomp_adopt(&self, ctx: &mut ThreadCtx) {
        let g = self.seccomp_gen.load(std::sync::atomic::Ordering::Acquire);
        if g != ctx.seccomp_gen {
            let s = self.seccomp_sync.lock().unwrap_or_else(|e| e.into_inner());
            ctx.seccomp = s.0.clone();
            ctx.seccomp_mode = s.1;
            ctx.seccomp_gen = g;
            ctx.seccomp_view();
        }
    }

    /// Guest thread exit: what the kernel does for `CLONE_CHILD_CLEARTID`.
    pub fn thread_exit(&self, ctx: &ThreadCtx) {
        if ctx.clear_child_tid != 0 && mem::write_u32(ctx.clear_child_tid, 0).is_ok() {
            // SAFETY: FUTEX_WAKE on a guest word.
            unsafe { sys(libc::SYS_futex, [ctx.clear_child_tid, 1, 1, 0, 0, 0]) };
        }
    }
}

/// `sigaltstack`: the guest's alternate stack lives in `ThreadCtx` (the
/// host thread keeps Armor's own for its fault handler).
pub(super) fn sigaltstack(ctx: &mut ThreadCtx, rsp: u64, ss: u64, old: u64) -> Result<u64, i64> {
    use crate::signal::{
        MINSIGSTKSZ, SS_AUTODISARM, SS_DISABLE, SS_ONSTACK, altstack_flags, on_altstack,
    };
    let cur = ctx.altstack;
    if old != 0 {
        let mut b = [0u8; 24];
        b[..8].copy_from_slice(&cur.ss_sp.to_le_bytes());
        b[8..12].copy_from_slice(&altstack_flags(&cur, rsp).to_le_bytes());
        b[16..].copy_from_slice(&cur.ss_size.to_le_bytes());
        mem::write(old, &b)?;
    }
    if ss != 0 {
        let mut b = [0u8; 24];
        mem::read(ss, &mut b)?;
        let sp = u64::from_le_bytes(b[..8].try_into().unwrap_or([0; 8]));
        let fl = i32::from_le_bytes(b[8..12].try_into().unwrap_or([0; 4]));
        let size = u64::from_le_bytes(b[16..].try_into().unwrap_or([0; 8]));
        if on_altstack(&cur, rsp) {
            return Err(EPERM);
        }
        let mode = fl & !SS_AUTODISARM;
        if mode != 0 && mode != SS_DISABLE && mode != SS_ONSTACK {
            return Err(EINVAL);
        }
        ctx.altstack = if mode == SS_DISABLE {
            StackT {
                ss_sp: 0,
                ss_flags: SS_DISABLE,
                __pad: 0,
                ss_size: 0,
            }
        } else {
            if size < MINSIGSTKSZ {
                return Err(ENOMEM);
            }
            StackT {
                ss_sp: sp,
                ss_flags: 0,
                __pad: 0,
                ss_size: size,
            }
        };
    }
    Ok(0)
}

/// `alarm(s)`: `setitimer(ITIMER_REAL)` (aarch64 has no `alarm`).
pub(super) fn alarm(secs: u64) -> Result<u64, i64> {
    let new: [i64; 4] = [0, 0, secs as i64, 0];
    let mut old = [0i64; 4];
    // SAFETY: two `struct itimerval`s (4 × i64).
    chk(unsafe {
        sys(
            libc::SYS_setitimer,
            [0, new.as_ptr() as u64, old.as_mut_ptr() as u64, 0, 0, 0],
        )
    })?;
    // Remaining seconds, rounded up like the kernel.
    Ok((old[2] + i64::from(old[3] > 0)) as u64)
}

/// `select(n, r, w, e, timeval*)` → `pselect6` with a `timespec`, writing
/// the remaining time back as Linux does.
pub(super) fn select(a: [u64; 6]) -> Result<u64, i64> {
    let mut ts = [0i64; 2];
    let tsp = if a[4] != 0 {
        let mut tv = [0u8; 16];
        mem::read(a[4], &mut tv)?;
        let s = i64::from_le_bytes(tv[..8].try_into().unwrap_or([0; 8]));
        let us = i64::from_le_bytes(tv[8..].try_into().unwrap_or([0; 8]));
        if s < 0 || !(0..1_000_000).contains(&us) {
            return Err(EINVAL);
        }
        ts = [s, us * 1000];
        ts.as_mut_ptr() as u64
    } else {
        0
    };
    // SAFETY: fd_set pointers are the guest's (same layout); `ts` is ours.
    let r = chk(unsafe { sys(libc::SYS_pselect6, [a[0], a[1], a[2], a[3], tsp, 0]) });
    if a[4] != 0 {
        let mut tv = [0u8; 16];
        tv[..8].copy_from_slice(&ts[0].to_le_bytes());
        tv[8..].copy_from_slice(&(ts[1] / 1000).to_le_bytes());
        let _ = mem::write(a[4], &tv);
    }
    r
}

/// `prctl`: options are numbered the same on both; the ones touching
/// process-wide machinery Armor owns are refused or emulated.
const PR_GET_SECCOMP: u64 = 21;
const PR_SET_SECCOMP: u64 = 22;

pub(super) fn prctl(ctx: &mut ThreadCtx, a: [u64; 6]) -> Result<u64, i64> {
    const PR_GET_TID_ADDRESS: u64 = 40;
    const PR_SET_MM: u64 = 35;
    const PR_SET_SYSCALL_USER_DISPATCH: u64 = 59;
    const PR_GET_AUXV: u64 = 0x4155_5856;
    const PR_GET_MEM_MODEL: u64 = 0x6d4d_444c;
    const PR_SET_MEM_MODEL: u64 = 0x4d4d_444c;
    const PR_GET_DUMPABLE: u64 = 3;
    const PR_SET_DUMPABLE: u64 = 4;
    match a[0] {
        // A traced Armor stays dumpable on the host (`crate::ptrace`).
        PR_GET_DUMPABLE => Ok(super::ptrace::get_dumpable()),
        PR_SET_DUMPABLE => super::ptrace::set_dumpable(a[1]),
        // Syscall User Dispatch runs in Armor (the run loop checks every
        // `syscall`): Wine/Proton use it to trap Windows programs' raw
        // syscalls. The host must never see it (it would trap Armor's own).
        PR_SET_SYSCALL_USER_DISPATCH => {
            let was = ctx.sud.on;
            ctx.sud.set(a[1], a[2], a[3], a[4])?;
            super::syscall_fast::sud_changed(was, ctx.sud.on);
            Ok(0)
        }
        PR_SET_MM | PR_GET_AUXV | PR_GET_MEM_MODEL | PR_SET_MEM_MODEL => Err(EINVAL),
        PR_GET_TID_ADDRESS => mem::write(a[1], &ctx.clear_child_tid.to_le_bytes()).map(|_| 0),
        // PR_SET_NAME, PR_GET_NAME, PR_SET_PDEATHSIG, PR_SET_TIMERSLACK,
        // PR_SET_NO_NEW_PRIVS, PR_CAPBSET_*, ...: host.
        // SAFETY: the same arguments on both ABIs.
        _ => chk(unsafe { sys(libc::SYS_prctl, a) }),
    }
}

/// `arch_prctl`: FS/GS bases live in `CpuState.seg_base` (`fs:`/`gs:`
/// operands add them), never in a host register.
fn arch_prctl_call(st: &mut CpuState, code: u64, addr: u64) -> Result<u64, i64> {
    match code {
        arch_prctl::SET_FS | arch_prctl::SET_GS => {
            // Linux refuses non-canonical bases.
            if addr >= 1 << 47 {
                return Err(EPERM);
            }
            st.seg_base[usize::from(code == arch_prctl::SET_GS)] = addr;
            Ok(0)
        }
        arch_prctl::GET_FS | arch_prctl::GET_GS => {
            let v = st.seg_base[usize::from(code == arch_prctl::GET_GS)];
            mem::write(addr, &v.to_le_bytes())?;
            Ok(0)
        }
        _ => Err(EINVAL),
    }
}

/// Which argument of syscall `n` is a path (for `--strace`).
fn path_arg(n: u64) -> Option<usize> {
    if let Some(&(_, _, pi, _)) = PATHS.iter().find(|p| p.0 == n) {
        return Some(pi);
    }
    Some(match n {
        nr::OPEN
        | nr::STAT
        | nr::LSTAT
        | nr::READLINK
        | nr::EXECVE
        | nr::RMDIR
        | nr::LINK
        | nr::RENAME
        | nr::LCHOWN
        | nr::CREAT => 0,
        nr::OPENAT
        | nr::NEWFSTATAT
        | nr::READLINKAT
        | nr::OPENAT2
        | nr::LINKAT
        | nr::RENAMEAT
        | nr::RENAMEAT2 => 1,
        _ => return None,
    })
}

pub(super) fn online_cpus() -> usize {
    std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1)
}

/// A sealed-size anonymous file holding `data` (virtual `/proc` files).
pub(super) fn memfd_with(name: &[u8], data: &[u8]) -> Result<u64, i64> {
    let n = CString::new(name.to_vec()).map_err(|_| EINVAL)?;
    // SAFETY: name is a live CString.
    let fd = chk(unsafe {
        sys(
            libc::SYS_memfd_create,
            [n.as_ptr() as u64, libc::MFD_CLOEXEC as u64, 0, 0, 0, 0],
        )
    })?;
    // SAFETY: writes our buffer, then rewinds.
    unsafe {
        libc::write(fd as i32, data.as_ptr().cast(), data.len());
        libc::lseek(fd as i32, 0, libc::SEEK_SET);
    }
    Ok(fd)
}

fn errname(e: i64) -> &'static str {
    match e {
        EPERM => "EPERM",
        ENOENT => "ENOENT",
        EBADF => "EBADF",
        EAGAIN => "EAGAIN",
        ENOMEM => "ENOMEM",
        EACCES => "EACCES",
        EFAULT => "EFAULT",
        EEXIST => "EEXIST",
        ENOTDIR => "ENOTDIR",
        EINVAL => "EINVAL",
        ENOTTY => "ENOTTY",
        ENOSYS => "ENOSYS",
        _ => "?",
    }
}

#[cfg(test)]
mod tests {
    use super::signals::HOST_OWNED;
    use super::*;

    #[test]
    fn legacy_path_calls_zero_their_unused_arguments() {
        for &(n, _, _, d) in PATHS {
            if let Dir::Legacy(k) = d {
                assert!((1..=5).contains(&k), "{n}");
            }
        }
        let unlink = PATHS.iter().find(|p| p.0 == nr::UNLINK).unwrap();
        assert_eq!(unlink.3, Dir::Legacy(1));
    }

    #[test]
    fn pass_table_has_unique_guest_numbers() {
        let mut v: Vec<u64> = PASS.iter().map(|p| p.0).collect();
        v.sort_unstable();
        let n = v.len();
        v.dedup();
        assert_eq!(v.len(), n);
        for &(g, ..) in PATHS {
            assert!(!v.contains(&g), "{g} in both tables");
        }
    }

    #[test]
    fn host_owned_signals_are_never_blocked_on_the_host() {
        assert_ne!(HOST_OWNED & crate::signal::bit(sig::SIGSEGV), 0);
        assert_eq!(HOST_OWNED & crate::signal::bit(sig::SIGUSR1), 0);
    }
}
