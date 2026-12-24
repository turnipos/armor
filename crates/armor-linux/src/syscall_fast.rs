//! Audited fast-path policy and ABI contracts for the `armor-linux` in-asm
//! `PASS_LUT` `svc #0` trampoline (`linux/syscall_fast.rs`).
//!
//! Host-independent so the allowlist/denylist audit, register mapping
//! invariants against `armor_core::backend::HOMES`, and signal-restartability
//! classification are tested on every host (`cargo test -p armor-linux`).

use crate::abi::x86_64::{ARGS_64, nr, reg};
use armor_core::backend::{HOMES, a64::PReg};

/// Size of the O(1) x86-64 → aarch64 fast pass-through lookup table.
pub const LUT_LEN: usize = 512;

/// x86-64 syscalls from `linux::syscall::PASS` explicitly **excluded** from the
/// in-asm `svc #0` trampoline so they always route through Rust `dispatch()`:
///
/// - Signal-sending (`KILL` has `ptrace::stats_killed`, and any of these can
///   target the current thread/process synchronously): `KILL`, `TKILL`,
///   `TGKILL`, `RT_SIGQUEUEINFO`, `RT_TGSIGQUEUEINFO`, `PIDFD_SEND_SIGNAL`.
/// - Signal-consuming waits: `RT_SIGTIMEDWAIT`.
/// - Userspace vDSO-accelerated clock calls (`dispatch()` runs them through
///   musl's host vDSO in ~45 ns vs ~135 ns for a kernel `svc #0`):
///   `CLOCK_GETTIME`, `GETTIMEOFDAY`.
/// - Credential / namespace / personality / remote-VM operations (rare):
///   `PERSONALITY`, `UNSHARE`, `SETNS`, `CAPSET`, `SETUID`, `SETGID`,
///   `SETREUID`, `SETREGID`, `SETRESUID`, `SETRESGID`, `SETGROUPS`,
///   `SETFSUID`, `SETFSGID`, `PROCESS_VM_READV`.
pub const PASS_EXCLUDED: &[u64] = &[
    nr::KILL,
    nr::TKILL,
    nr::TGKILL,
    nr::RT_SIGQUEUEINFO,
    nr::RT_TGSIGQUEUEINFO,
    nr::PIDFD_SEND_SIGNAL,
    nr::RT_SIGTIMEDWAIT,
    nr::CLOCK_GETTIME,
    nr::GETTIMEOFDAY,
    nr::PERSONALITY,
    nr::UNSHARE,
    nr::SETNS,
    nr::CAPSET,
    nr::SETUID,
    nr::SETGID,
    nr::SETREUID,
    nr::SETREGID,
    nr::SETRESUID,
    nr::SETRESGID,
    nr::SETGROUPS,
    nr::SETFSUID,
    nr::SETFSGID,
    nr::PROCESS_VM_READV,
];

/// Audited x86-64 syscalls eligible for direct in-asm `svc #0` dispatch when
/// `--strace`, `ARMOR_TRACE`, seccomp, Syscall User Dispatch, ptrace, TF, and
/// `W_POLL` are all inactive.
///
/// Every entry here satisfies ALL of:
/// 1. Same argument order and struct layouts on x86-64 and aarch64 Linux.
/// 2. Zero Rust-side state updates (no `HOST_MAPS`/`GUEST_MAPS` mutations, no
///    SMC `EFAULT` buffer retry, no thread/signal/seccomp/ptrace table writes,
///    no RootFS path resolution, no `invalidate_after`).
/// 3. Safe under `W_IN_SIM = 0` during `svc #0` and exact `-EINTR` /
///    `SA_RESTART` handling on return.
pub const FAST_PASS_NRS: &[u64] = &[
    nr::WRITE,
    nr::CLOSE,
    nr::LSEEK,
    nr::IOCTL,
    nr::PWRITE64,
    nr::WRITEV,
    nr::SCHED_YIELD,
    nr::MSYNC,
    nr::MINCORE,
    nr::DUP,
    nr::DUP3,
    nr::PIPE2,
    nr::NANOSLEEP,
    nr::GETITIMER,
    nr::SETITIMER,
    nr::GETPID,
    nr::GETTID,
    nr::GETPPID,
    nr::GETUID,
    nr::GETEUID,
    nr::GETGID,
    nr::GETEGID,
    nr::GETRESUID,
    nr::GETRESGID,
    nr::GETGROUPS,
    nr::SETPGID,
    nr::GETPGID,
    nr::GETSID,
    nr::SETSID,
    nr::SENDFILE,
    nr::SOCKET,
    nr::CONNECT,
    nr::ACCEPT,
    nr::ACCEPT4,
    nr::SENDTO,
    nr::SENDMSG,
    nr::SENDMMSG,
    nr::SHUTDOWN,
    nr::BIND,
    nr::LISTEN,
    nr::GETSOCKNAME,
    nr::GETPEERNAME,
    nr::SOCKETPAIR,
    nr::SETSOCKOPT,
    nr::GETSOCKOPT,
    nr::FLOCK,
    nr::FSYNC,
    nr::FDATASYNC,
    nr::FTRUNCATE,
    nr::FCHDIR,
    nr::FCHMOD,
    nr::FCHOWN,
    nr::UMASK,
    nr::GETRUSAGE,
    nr::SYSINFO,
    nr::TIMES,
    nr::FSTATFS,
    nr::GETPRIORITY,
    nr::SETPRIORITY,
    nr::SCHED_GETPARAM,
    nr::SCHED_SETSCHEDULER,
    nr::SCHED_GETSCHEDULER,
    nr::SCHED_GET_PRIORITY_MAX,
    nr::SCHED_GET_PRIORITY_MIN,
    nr::SCHED_SETAFFINITY,
    nr::SCHED_GETAFFINITY,
    nr::CAPGET,
    nr::FUTEX,
    nr::GETDENTS64,
    nr::FADVISE64,
    nr::CLOCK_GETRES,
    nr::CLOCK_NANOSLEEP,
    nr::TIMER_CREATE,
    nr::TIMER_SETTIME,
    nr::TIMER_GETTIME,
    nr::TIMER_DELETE,
    nr::PSELECT6,
    nr::PPOLL,
    nr::SPLICE,
    nr::TIMERFD_CREATE,
    nr::TIMERFD_SETTIME,
    nr::TIMERFD_GETTIME,
    nr::EVENTFD2,
    nr::EPOLL_CREATE1,
    nr::INOTIFY_INIT1,
    nr::INOTIFY_RM_WATCH,
    nr::FALLOCATE,
    nr::PWRITEV,
    nr::PRLIMIT64,
    nr::GETCPU,
    nr::MEMFD_CREATE,
    nr::MEMBARRIER,
    nr::COPY_FILE_RANGE,
    nr::PWRITEV2,
    nr::PIDFD_OPEN,
    nr::PIDFD_GETFD,
    nr::CLOSE_RANGE,
    nr::GETRLIMIT,
    nr::SETRLIMIT,
    nr::SHMGET,
    nr::SHMCTL,
    nr::SEMGET,
    nr::SEMOP,
    nr::SEMCTL,
    nr::MSGGET,
    nr::MSGSND,
    nr::MSGRCV,
    nr::MSGCTL,
    nr::SIGNALFD4,
    nr::SYNC,
    nr::SYNCFS,
    nr::READAHEAD,
    nr::FGETXATTR,
    nr::FSETXATTR,
    nr::FLISTXATTR,
    nr::FREMOVEXATTR,
    nr::TEE,
    nr::VMSPLICE,
    nr::SYNC_FILE_RANGE,
    nr::IOPRIO_SET,
    nr::IOPRIO_GET,
    nr::MLOCK,
    nr::MUNLOCK,
    nr::MLOCKALL,
    nr::MUNLOCKALL,
    nr::MLOCK2,
    nr::KCMP,
    nr::SCHED_SETPARAM,
    nr::SCHED_RR_GET_INTERVAL,
    nr::SCHED_SETATTR,
    nr::SCHED_GETATTR,
    nr::FUTEX_WAITV,
];

/// True if `x86_nr` is in `list`.
pub const fn contains(list: &[u64], x86_nr: u64) -> bool {
    let mut i = 0;
    while i < list.len() {
        if list[i] == x86_nr {
            return true;
        }
        i += 1;
    }
    false
}

/// True iff `x86_nr` is audited safe for the direct in-asm `svc #0` trampoline.
pub const fn is_fast_pass(x86_nr: u64) -> bool {
    (x86_nr as usize) < LUT_LEN
        && contains(FAST_PASS_NRS, x86_nr)
        && !contains(PASS_EXCLUDED, x86_nr)
}

/// Build the `[i16; LUT_LEN]` lookup table from `pass` (`(x86_nr, aarch64_nr)`),
/// keeping only entries approved by [`is_fast_pass`] and asserting at compile
/// time that every `pass` entry is explicitly classified in either
/// [`FAST_PASS_NRS`] or [`PASS_EXCLUDED`].
pub const fn build_lut(pass: &[(u64, i64)]) -> [i16; LUT_LEN] {
    let mut lut = [-1i16; LUT_LEN];
    let mut i = 0;
    while i < pass.len() {
        let (x, h) = pass[i];
        assert!((x as usize) < LUT_LEN, "PASS syscall nr >= LUT_LEN");
        let in_fast = contains(FAST_PASS_NRS, x);
        let in_excl = contains(PASS_EXCLUDED, x);
        assert!(
            in_fast ^ in_excl,
            "every PASS syscall must be in exactly one of FAST_PASS_NRS or PASS_EXCLUDED"
        );
        if in_fast {
            assert!(h >= 0 && h <= i16::MAX as i64, "invalid aarch64 syscall nr");
            lut[x as usize] = h as i16;
        }
        i += 1;
    }
    let mut j = 0;
    while j < FAST_PASS_NRS.len() {
        let x = FAST_PASS_NRS[j];
        assert!(
            lut[x as usize] >= 0,
            "FAST_PASS_NRS entry missing from PASS table"
        );
        j += 1;
    }
    lut
}

/// Compile-time verification that `armor_core::backend::HOMES` matches the
/// fixed register mapping hard-coded in `linux/syscall_fast.rs`:
/// - `RAX = x8`, `RCX = x0`, `RDX = x1`, `R8 = x2`, `R9 = x3`, `R10 = x4`,
///   `R11 = x5`, `RSI = x25`, `RDI = x26`.
pub const fn assert_homes_contract() {
    assert!(HOMES[reg::RAX].0 == 8);
    assert!(HOMES[reg::RCX].0 == 0);
    assert!(HOMES[reg::RDX].0 == 1);
    assert!(HOMES[reg::R8].0 == 2);
    assert!(HOMES[reg::R9].0 == 3);
    assert!(HOMES[reg::R10].0 == 4);
    assert!(HOMES[reg::R11].0 == 5);
    assert!(HOMES[reg::RSI].0 == 25);
    assert!(HOMES[reg::RDI].0 == 26);
    assert!(ARGS_64[0] == reg::RDI && HOMES[ARGS_64[0]].0 == 26);
    assert!(ARGS_64[1] == reg::RSI && HOMES[ARGS_64[1]].0 == 25);
    assert!(ARGS_64[2] == reg::RDX && HOMES[ARGS_64[2]].0 == 1);
    assert!(ARGS_64[3] == reg::R10 && HOMES[ARGS_64[3]].0 == 4);
    assert!(ARGS_64[4] == reg::R8 && HOMES[ARGS_64[4]].0 == 2);
    assert!(ARGS_64[5] == reg::R9 && HOMES[ARGS_64[5]].0 == 3);
}

const _: () = assert_homes_contract();

/// Source ARM64 registers (`x26, x25, x1, x4, x2, x3`) feeding Linux AArch64
/// `svc #0` arguments `x0..x5` directly from `Mode::X64` guest homes.
pub const SYSCALL_ARG_HOMES: [PReg; 6] = [
    HOMES[ARGS_64[0]],
    HOMES[ARGS_64[1]],
    HOMES[ARGS_64[2]],
    HOMES[ARGS_64[3]],
    HOMES[ARGS_64[4]],
    HOMES[ARGS_64[5]],
];

/// Fast-path preconditions evaluated before executing `svc #0` directly.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FastSyscallPrecheck {
    pub reason: u64,
    pub slow_mask: u32,
    pub eflags_sys: u32,
    pub poll: u64,
    pub x86_nr: u64,
    pub ptrace_flush_mismatch: bool,
    pub ptrace_ctl: u32,
    pub has_ptrace_slot: bool,
    pub has_ptrace_page: bool,
}

/// Pure model of `armor_linux_trap_fast_common`'s entry gate (returns `true`
/// iff the trampoline executes `svc #0` directly instead of bouncing to
/// `armor_linux_real_glue_trap`).
pub const fn precheck_allows_fast(c: &FastSyscallPrecheck, lut: &[i16; LUT_LEN]) -> bool {
    if c.reason != armor_core::state::Reason::Syscall as u64 {
        return false;
    }
    if c.slow_mask != 0 || (c.eflags_sys & (1 << 8)) != 0 || c.poll != 0 {
        return false;
    }
    if (c.x86_nr >> 9) != 0 {
        return false;
    }
    if lut[c.x86_nr as usize] < 0 {
        return false;
    }
    if c.has_ptrace_page && (c.ptrace_flush_mismatch || !c.has_ptrace_slot || c.ptrace_ctl != 0) {
        return false;
    }
    true
}

/// Outcome of the post-`svc #0` `-EINTR` / `W_POLL` classification performed by
/// `armor_linux_trap_fast_common`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PostSvcAction {
    /// Jump straight back to translated code at `next_rip` via `glue_exit` (`L1`/`L2`).
    ResumeTranslated { rax: u64, rip: u64 },
    /// Exit through `W_GLUE_POLL` so `Cache::dispatch` serves pending `W_POLL`
    /// (delivering signals or acking flushes), with `rax` and `rip` exact.
    ExitViaPoll { rax: u64, rip: u64 },
}

/// Pure model of `armor_linux_trap_fast_common`'s post-`svc #0` decision,
/// including exact `EINTR` + `SA_RESTART` rewinding (`rip = next_rip - 2`,
/// `rax = orig_nr`) vs non-restartable `-EINTR` propagation.
pub fn post_svc_action(
    orig_nr: u64,
    next_rip: u64,
    svc_ret: u64,
    poll_after: u64,
    sa_restart_pending: bool,
) -> PostSvcAction {
    let eintr = crate::abi::neg(crate::abi::errno::EINTR);
    if svc_ret == eintr {
        if poll_after == 0 {
            return PostSvcAction::ResumeTranslated {
                rax: eintr,
                rip: next_rip,
            };
        }
        if sa_restart_pending && crate::signal::restartable(orig_nr) {
            return PostSvcAction::ExitViaPoll {
                rax: orig_nr,
                rip: next_rip.wrapping_sub(2),
            };
        }
        return PostSvcAction::ExitViaPoll {
            rax: eintr,
            rip: next_rip,
        };
    }
    if poll_after != 0 {
        PostSvcAction::ExitViaPoll {
            rax: svc_ret,
            rip: next_rip,
        }
    } else {
        PostSvcAction::ResumeTranslated {
            rax: svc_ret,
            rip: next_rip,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::abi::errno::{EBADF, EFAULT, EINTR};
    use crate::abi::neg;
    use armor_core::state::Reason;

    fn sample_lut() -> [i16; LUT_LEN] {
        let mut lut = [-1i16; LUT_LEN];
        for (idx, &x) in FAST_PASS_NRS.iter().enumerate() {
            lut[x as usize] = (idx as i16) + 1;
        }
        lut
    }

    #[test]
    fn fast_pass_table_is_unique_bounded_and_disjoint_from_excluded() {
        let mut seen = [false; LUT_LEN];
        for &x in FAST_PASS_NRS {
            assert!((x as usize) < LUT_LEN, "nr {x} out of LUT bounds");
            assert!(!seen[x as usize], "duplicate nr {x} in FAST_PASS_NRS");
            assert!(
                !contains(PASS_EXCLUDED, x),
                "nr {x} in both FAST_PASS_NRS and PASS_EXCLUDED"
            );
            seen[x as usize] = true;
            assert!(is_fast_pass(x));
        }
        for &x in PASS_EXCLUDED {
            assert!(!is_fast_pass(x), "excluded nr {x} must not be fast_pass");
        }
    }

    #[test]
    fn side_effecting_syscalls_never_enter_fast_pass() {
        // Memory-map, SMC-retry, thread/process, signal, seccomp, ptrace, and path calls
        // MUST fall back to Rust `dispatch()`.
        let must_fallback = [
            // SMC EFAULT buffer-write retries
            nr::READ,
            nr::PREAD64,
            nr::READV,
            nr::PREADV,
            nr::PREADV2,
            nr::RECVFROM,
            nr::RECVMSG,
            nr::RECVMMSG,
            nr::GETRANDOM,
            nr::MADVISE,
            // Memory-map & VMA mutations
            nr::MMAP,
            nr::MUNMAP,
            nr::MPROTECT,
            nr::MREMAP,
            nr::BRK,
            nr::SHMAT,
            nr::SHMDT,
            // Process / thread lifecycle
            nr::CLONE,
            nr::CLONE3,
            nr::FORK,
            nr::VFORK,
            nr::EXECVE,
            nr::EXIT,
            nr::EXIT_GROUP,
            nr::SET_TID_ADDRESS,
            nr::SET_ROBUST_LIST,
            nr::ARCH_PRCTL,
            // Signal tables, delivery, and control
            nr::RT_SIGACTION,
            nr::RT_SIGPROCMASK,
            nr::RT_SIGRETURN,
            nr::RT_SIGSUSPEND,
            nr::RT_SIGPENDING,
            nr::RT_SIGTIMEDWAIT,
            nr::SIGALTSTACK,
            nr::PAUSE,
            nr::KILL,
            nr::TKILL,
            nr::TGKILL,
            nr::RT_SIGQUEUEINFO,
            nr::RT_TGSIGQUEUEINFO,
            nr::PIDFD_SEND_SIGNAL,
            // Seccomp / SUD / ptrace / remote write
            nr::PRCTL,
            nr::SECCOMP,
            nr::PTRACE,
            nr::PROCESS_VM_WRITEV,
            nr::PROCESS_VM_READV,
            // RootFS path & struct translation
            nr::OPEN,
            nr::OPENAT,
            nr::OPENAT2,
            nr::STAT,
            nr::FSTAT,
            nr::LSTAT,
            nr::NEWFSTATAT,
            nr::STATX,
            nr::READLINK,
            nr::READLINKAT,
            nr::EPOLL_CTL,
            nr::EPOLL_WAIT,
            nr::EPOLL_PWAIT,
            nr::EPOLL_PWAIT2,
            nr::FCNTL,
            // Userspace vDSO-accelerated clock calls (~3x faster in dispatch() than kernel svc #0)
            nr::CLOCK_GETTIME,
            nr::GETTIMEOFDAY,
            // Credentials / namespaces
            nr::PERSONALITY,
            nr::UNSHARE,
            nr::SETNS,
            nr::CAPSET,
            nr::SETUID,
            nr::SETGID,
        ];
        for x in must_fallback {
            assert!(
                !is_fast_pass(x),
                "side-effecting syscall nr={x} must never be in FAST_PASS_NRS"
            );
        }
        // Hot side-effect-free pass-through syscalls MUST be fast-path enabled.
        for x in [
            nr::WRITE,
            nr::CLOSE,
            nr::LSEEK,
            nr::IOCTL,
            nr::WRITEV,
            nr::GETPID,
            nr::GETTID,
            nr::FUTEX,
            nr::SCHED_YIELD,
            nr::SENDTO,
            nr::SOCKET,
            nr::PIPE2,
            nr::DUP,
            nr::CLOCK_GETRES,
        ] {
            assert!(is_fast_pass(x), "hot pass-through nr={x} should be fast");
        }
    }

    #[test]
    fn register_mapping_matches_x86_64_syscall_abi() {
        assert_homes_contract();
        assert_eq!(
            SYSCALL_ARG_HOMES.map(|p| p.0),
            [26, 25, 1, 4, 2, 3],
            "rdi=x26, rsi=x25, rdx=x1, r10=x4, r8=x2, r9=x3"
        );
        assert_eq!(HOMES[reg::RAX].0, 8);
        assert_eq!(HOMES[reg::RCX].0, 0);
        assert_eq!(HOMES[reg::R11].0, 5);
    }

    #[test]
    fn precheck_gates_all_slow_conditions() {
        let lut = sample_lut();
        let base = FastSyscallPrecheck {
            reason: Reason::Syscall as u64,
            slow_mask: 0,
            eflags_sys: 0,
            poll: 0,
            x86_nr: nr::WRITE,
            ptrace_flush_mismatch: false,
            ptrace_ctl: 0,
            has_ptrace_slot: true,
            has_ptrace_page: true,
        };
        assert!(precheck_allows_fast(&base, &lut));
        // 39-bit host (no ptrace page) allows fast path even without a slot.
        assert!(precheck_allows_fast(
            &FastSyscallPrecheck {
                has_ptrace_page: false,
                has_ptrace_slot: false,
                ..base
            },
            &lut
        ));
        // Non-syscall traps bounce to real glue.trap.
        assert!(!precheck_allows_fast(
            &FastSyscallPrecheck {
                reason: Reason::Access as u64,
                ..base
            },
            &lut
        ));
        // strace / seccomp / SUD slow_mask disables fast path.
        assert!(!precheck_allows_fast(
            &FastSyscallPrecheck {
                slow_mask: 1,
                ..base
            },
            &lut
        ));
        // EFLAGS.TF disables fast path.
        assert!(!precheck_allows_fast(
            &FastSyscallPrecheck {
                eflags_sys: 1 << 8,
                ..base
            },
            &lut
        ));
        // Pending poll/doorbell/flush disables fast path.
        assert!(!precheck_allows_fast(
            &FastSyscallPrecheck { poll: 1, ..base },
            &lut
        ));
        // Non-fast or out-of-range syscall nr bounces to Rust dispatch.
        assert!(!precheck_allows_fast(
            &FastSyscallPrecheck {
                x86_nr: nr::READ,
                ..base
            },
            &lut
        ));
        assert!(!precheck_allows_fast(
            &FastSyscallPrecheck {
                x86_nr: nr::KILL,
                ..base
            },
            &lut
        ));
        assert!(!precheck_allows_fast(
            &FastSyscallPrecheck {
                x86_nr: 512,
                ..base
            },
            &lut
        ));
        assert!(!precheck_allows_fast(
            &FastSyscallPrecheck {
                x86_nr: u64::MAX,
                ..base
            },
            &lut
        ));
        // Ptrace attach / syscall stop / remote POKETEXT flush / missing slot.
        assert!(!precheck_allows_fast(
            &FastSyscallPrecheck {
                ptrace_flush_mismatch: true,
                ..base
            },
            &lut
        ));
        assert!(!precheck_allows_fast(
            &FastSyscallPrecheck {
                ptrace_ctl: crate::ptrace::ctl::ATTACHED,
                ..base
            },
            &lut
        ));
        assert!(!precheck_allows_fast(
            &FastSyscallPrecheck {
                has_ptrace_slot: false,
                ..base
            },
            &lut
        ));
    }

    #[test]
    fn post_svc_handles_success_errno_signal_and_sa_restart() {
        let next = 0x40_1002;
        // Normal success & non-EINTR error returns resume directly in translated code.
        assert_eq!(
            post_svc_action(nr::WRITE, next, 12, 0, false),
            PostSvcAction::ResumeTranslated { rax: 12, rip: next }
        );
        assert_eq!(
            post_svc_action(nr::WRITE, next, neg(EBADF), 0, false),
            PostSvcAction::ResumeTranslated {
                rax: neg(EBADF),
                rip: next,
            }
        );
        assert_eq!(
            post_svc_action(nr::WRITE, next, neg(EFAULT), 0, false),
            PostSvcAction::ResumeTranslated {
                rax: neg(EFAULT),
                rip: next,
            }
        );
        // Non-EINTR completion with signal/flush arriving during svc #0 exits via poll.
        assert_eq!(
            post_svc_action(nr::WRITE, next, 12, 1, true),
            PostSvcAction::ExitViaPoll { rax: 12, rip: next }
        );
        // -EINTR with no queued signal/poll (spurious) propagates -EINTR directly.
        assert_eq!(
            post_svc_action(nr::FUTEX, next, neg(EINTR), 0, false),
            PostSvcAction::ResumeTranslated {
                rax: neg(EINTR),
                rip: next,
            }
        );
        // -EINTR on a restartable syscall with SA_RESTART handler rewinds RIP -= 2 and RAX = nr.
        assert_eq!(
            post_svc_action(nr::FUTEX, next, neg(EINTR), 1, true),
            PostSvcAction::ExitViaPoll {
                rax: nr::FUTEX,
                rip: next - 2,
            }
        );
        assert_eq!(
            post_svc_action(nr::WRITE, next, neg(EINTR), 1, true),
            PostSvcAction::ExitViaPoll {
                rax: nr::WRITE,
                rip: next - 2,
            }
        );
        // -EINTR on a restartable syscall WITHOUT SA_RESTART keeps -EINTR and next_rip.
        assert_eq!(
            post_svc_action(nr::FUTEX, next, neg(EINTR), 1, false),
            PostSvcAction::ExitViaPoll {
                rax: neg(EINTR),
                rip: next,
            }
        );
        // -EINTR on a non-restartable syscall (nanosleep/ppoll/pselect6) NEVER rewinds.
        for nr_nonrestart in [nr::NANOSLEEP, nr::CLOCK_NANOSLEEP, nr::PPOLL, nr::PSELECT6] {
            assert_eq!(
                post_svc_action(nr_nonrestart, next, neg(EINTR), 1, true),
                PostSvcAction::ExitViaPoll {
                    rax: neg(EINTR),
                    rip: next,
                }
            );
        }
    }
}
