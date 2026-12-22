//! i386 guest syscalls (`docs/linux-elf.md` §6.6). Calls in
//! `abi::i386::SAME_AS_X64` run through the x86-64 translator with their
//! arguments zero-extended (RootFS paths, `O_*` flags, the memory map, ...
//! all shared). The rest are here: 32-bit structs (`stat64`, `iovec`,
//! `msghdr`/`cmsghdr`, `sigaction`, `stack_t`, `timespec`/`timeval`,
//! `rlimit`, `flock`, `rusage`, `statfs`, `sysinfo`, `itimerval`, `tms`),
//! 64-bit values split over two registers, the `socketcall` multiplexer,
//! `set_thread_area` TLS, and the i386 signal frames.

use super::host::sys;
use super::mem;
use super::signals;
use super::syscall::{Out, Process, ThreadCtx, chk, ret};
use crate::abi::errno::*;
use crate::abi::i386::{self as a32, nr, pair, u32_at};
use crate::abi::neg;
use crate::abi::signal::{KernelSigaction, StackT, sig};
use crate::abi::stat::{Aarch64Stat, aarch64_stat_to_i386_stat64};
use crate::abi::x86_64::{Call, Gate, nr as x};
use armor_core::state::CpuState;

const AT_FDCWD: u64 = crate::abi::flags::at::AT_FDCWD as i64 as u64;

impl Process {
    /// Run one i386 syscall (`int 0x80`, or `sysenter` with the sixth
    /// argument at `[ebp]`). Returns the 32-bit result in `Out::Ret`.
    pub fn syscall32(
        &'static self,
        ctx: &mut ThreadCtx,
        st: &mut CpuState,
        next_rip: u64,
        gate: Gate,
        run_child: fn(&'static Process, CpuState, ThreadCtx),
    ) -> Out {
        let mut c = Call::read(st, Gate::Int80);
        if gate == Gate::Sysenter {
            c.args[5] = mem::read_u32(c.args[5]).map_or(0, u64::from);
        }
        let out = self.dispatch32(ctx, st, next_rip, &c, run_child);
        if self.strace {
            let name = a32::name(c.nr).unwrap_or_else(|| format!("syscall_{}", c.nr));
            // SAFETY: no arguments.
            let tid = unsafe { libc::gettid() };
            flog!(
                "[{tid}] i386 {name}({:#x}, {:#x}, {:#x}, {:#x}, {:#x}, {:#x}) = {out:?}",
                c.args[0],
                c.args[1],
                c.args[2],
                c.args[3],
                c.args[4],
                c.args[5]
            );
        }
        match out {
            // eax: errors sign-extend in the kernel's 64-bit pt_regs; the
            // guest sees the low 32 bits either way.
            Out::Ret(r) => Out::Ret(r & 0xffff_ffff),
            o => o,
        }
    }

    /// The x86-64 path for a call that maps directly.
    fn as_x64(
        &'static self,
        ctx: &mut ThreadCtx,
        st: &mut CpuState,
        next_rip: u64,
        n: u64,
        args: [u64; 6],
        run_child: fn(&'static Process, CpuState, ThreadCtx),
    ) -> Out {
        let c = Call {
            gate: Gate::Syscall,
            nr: n,
            args,
        };
        let out = self.dispatch(ctx, st, next_rip, &c, run_child);
        // Without this, i386 mmap2/mprotect left the host map stale and new
        // code pages were never write-protected (no SMC detection).
        super::syscall::invalidate_after(n);
        out
    }

    fn dispatch32(
        &'static self,
        ctx: &mut ThreadCtx,
        st: &mut CpuState,
        next_rip: u64,
        c: &Call,
        run_child: fn(&'static Process, CpuState, ThreadCtx),
    ) -> Out {
        let a = c.args;
        if let Some(n) = a32::same_as_x64(c.nr) {
            return self.as_x64(ctx, st, next_rip, n, a, run_child);
        }
        let x64 =
            |s: &'static Self, ctx: &mut ThreadCtx, st: &mut CpuState, n: u64, args: [u64; 6]| {
                s.as_x64(ctx, st, next_rip, n, args, run_child)
            };
        match c.nr {
            nr::STAT64 => ret(self.stat64(AT_FDCWD, a[0], a[1], 0)),
            nr::LSTAT64 => ret(self.stat64(
                AT_FDCWD,
                a[0],
                a[1],
                crate::abi::flags::at::AT_SYMLINK_NOFOLLOW,
            )),
            nr::FSTATAT64 => ret(self.stat64(a[0], a[1], a[2], a[3] as u32)),
            nr::FSTAT64 => ret(self.fstat64(a[0], a[1])),
            nr::LLSEEK => ret(llseek(a[0], pair(a[2], a[1]), a[3], a[4])),
            nr::LSEEK => ret(lseek32(a[0], a[1], a[2])),
            nr::MMAP2 => x64(
                self,
                ctx,
                st,
                x::MMAP,
                [a[0], a[1], a[2], a[3], fd32(a[4]), a[5] << 12],
            ),
            nr::MMAP => match old_mmap_args(a[0]) {
                Ok(m) => x64(self, ctx, st, x::MMAP, m),
                Err(e) => Out::Ret(neg(e)),
            },
            nr::READV | nr::WRITEV => ret(rwv(c.nr == nr::WRITEV, a[0], a[1], a[2])),
            nr::PREAD64 => x64(
                self,
                ctx,
                st,
                x::PREAD64,
                [a[0], a[1], a[2], pair(a[3], a[4]), 0, 0],
            ),
            nr::PWRITE64 => x64(
                self,
                ctx,
                st,
                x::PWRITE64,
                [a[0], a[1], a[2], pair(a[3], a[4]), 0, 0],
            ),
            nr::FTRUNCATE64 => x64(
                self,
                ctx,
                st,
                x::FTRUNCATE,
                [a[0], pair(a[1], a[2]), 0, 0, 0, 0],
            ),
            nr::TRUNCATE64 => x64(
                self,
                ctx,
                st,
                x::TRUNCATE,
                [a[0], pair(a[1], a[2]), 0, 0, 0, 0],
            ),
            nr::FTRUNCATE => x64(self, ctx, st, x::FTRUNCATE, [a[0], sext(a[1]), 0, 0, 0, 0]),
            nr::TRUNCATE => x64(self, ctx, st, x::TRUNCATE, [a[0], sext(a[1]), 0, 0, 0, 0]),
            nr::FALLOCATE => x64(
                self,
                ctx,
                st,
                x::FALLOCATE,
                [a[0], a[1], pair(a[2], a[3]), pair(a[4], a[5]), 0, 0],
            ),
            nr::SET_THREAD_AREA => ret(set_thread_area(ctx, a[0])),
            nr::GET_THREAD_AREA => ret(get_thread_area(ctx, a[0])),
            nr::SET_ROBUST_LIST => {
                if a[1] != 12 {
                    return Out::Ret(neg(EINVAL));
                }
                ctx.robust_list = (a[0], a[1]);
                Out::Ret(0)
            }
            nr::CLONE => ret(self.clone_call(
                st,
                ctx,
                next_rip,
                crate::abi::x86_64::CloneArgs::from_i386(a),
                run_child,
            )),
            nr::CLONE3 => ret(self.clone3(st, ctx, next_rip, a[0], a[1], run_child)),
            nr::FORK => ret(self.clone_call(
                st,
                ctx,
                next_rip,
                crate::abi::x86_64::CloneArgs::from_i386([u64::from(sig::SIGCHLD), 0, 0, 0, 0, 0]),
                run_child,
            )),
            nr::VFORK => ret(self.clone_call(
                st,
                ctx,
                next_rip,
                crate::abi::x86_64::CloneArgs::from_i386([
                    0x4000 | 0x100 | u64::from(sig::SIGCHLD),
                    0,
                    0,
                    0,
                    0,
                    0,
                ]),
                run_child,
            )),
            nr::EXECVE => ret(self.execve(a[0], a[1], a[2], &ctx.seccomp)),
            nr::WAITPID => x64(self, ctx, st, x::WAIT4, [sext(a[0]), a[1], a[2], 0, 0, 0]),
            nr::WAIT4 => ret(wait4(a[0], a[1], a[2], a[3])),
            nr::RT_SIGACTION => ret(self.rt_sigaction32(a[0], a[1], a[2], a[3])),
            nr::SIGALTSTACK => ret(sigaltstack32(ctx, u64::from(st.esp()), a[0], a[1])),
            nr::RT_SIGRETURN => Out::Ret(signals::sigreturn(self, ctx, st)),
            nr::SIGRETURN => {
                // glibc's `__restore` pops a word before `sigreturn`.
                let frame = u64::from(st.esp()).wrapping_sub(8);
                Out::Ret(signals::sigreturn32(self, ctx, st, frame))
            }
            nr::GETTIMEOFDAY => ret(gettimeofday32(a[0], a[1])),
            nr::TIME => ret(time32(a[0])),
            nr::CLOCK_GETTIME | nr::CLOCK_GETRES => {
                ret(clock32(c.nr == nr::CLOCK_GETRES, a[0], a[1]))
            }
            nr::NANOSLEEP => ret(nanosleep32(None, a[0], a[1])),
            nr::CLOCK_NANOSLEEP => ret(nanosleep32(Some((a[0], a[1])), a[2], a[3])),
            nr::FUTEX => ret(futex32(a)),
            nr::UGETRLIMIT => ret(ugetrlimit(a[0], a[1])),
            nr::FCNTL64 | nr::FCNTL => match fcntl32(c.nr == nr::FCNTL64, a) {
                Some(r) => ret(r),
                None => x64(self, ctx, st, x::FCNTL, a),
            },
            nr::NEWSELECT => ret(newselect(a)),
            nr::PSELECT6 | nr::PSELECT6_TIME64 => ret(pselect32(c.nr == nr::PSELECT6, a)),
            nr::PPOLL => ret(ppoll32(a)),
            nr::SOCKETCALL => match socketcall_args(a[0], a[1]) {
                Ok((n, args)) => self.socket_x64(ctx, st, next_rip, n, args, run_child),
                Err(e) => Out::Ret(neg(e)),
            },
            nr::SENDMSG => ret(sendmsg32(a[0], a[1], a[2])),
            nr::RECVMSG => ret(recvmsg32(a[0], a[1], a[2])),
            nr::STATFS64 | nr::STATFS => {
                ret(self.statfs32(Some(a[0]), None, a, c.nr == nr::STATFS64))
            }
            nr::FSTATFS64 | nr::FSTATFS => {
                ret(self.statfs32(None, Some(a[0]), a, c.nr == nr::FSTATFS64))
            }
            nr::SYSINFO => ret(sysinfo32(a[0])),
            nr::TIMES => ret(times32(a[0])),
            nr::GETITIMER => ret(itimer32(false, a[0], 0, a[1])),
            nr::SETITIMER => ret(itimer32(true, a[0], a[1], a[2])),
            // KGSL (Adreno) structs differ for i386 (`abi::kgsl`); the rest
            // passes as the x86-64 call does.
            nr::IOCTL => ret(ioctl32(a)),
            nr::WAITID => ret(waitid32(a)),
            nr::RT_SIGTIMEDWAIT | nr::RT_SIGTIMEDWAIT_TIME64 => {
                ret(sigtimedwait32(c.nr == nr::RT_SIGTIMEDWAIT, a))
            }
            nr::GETDENTS | nr::MODIFY_LDT | nr::RT_SIGQUEUEINFO => Out::Ret(neg(ENOSYS)),
            nr::ARCH_PRCTL => Out::Ret(neg(EINVAL)),
            nr::UTIMENSAT => match utimens32(a[2]) {
                Ok(p) => {
                    let r = x64(
                        self,
                        ctx,
                        st,
                        x::UTIMENSAT,
                        [
                            a[0],
                            a[1],
                            p.as_ref().map_or(0, |b| b.as_ptr() as u64),
                            a[3],
                            0,
                            0,
                        ],
                    );
                    drop(p);
                    r
                }
                Err(e) => Out::Ret(neg(e)),
            },
            _ => Out::Ret(neg(ENOSYS)),
        }
    }

    /// `stat64`/`lstat64`/`fstatat64`: the host's `stat` as i386 `stat64`.
    fn stat64(&self, dirfd: u64, path: u64, out: u64, flags: u32) -> Result<u64, i64> {
        let follow = flags & crate::abi::flags::at::AT_SYMLINK_NOFOLLOW == 0;
        let p = self.path(dirfd, path, follow)?;
        let mut keep = None;
        let ptr = self.path_ptr(&p, path, &mut keep)?;
        let mut raw = [0u8; Aarch64Stat::SIZE];
        // SAFETY: the host writes 128 bytes into `raw`.
        chk(unsafe {
            sys(
                libc::SYS_newfstatat,
                [dirfd, ptr, raw.as_mut_ptr() as u64, u64::from(flags), 0, 0],
            )
        })?;
        mem::write(
            out,
            &aarch64_stat_to_i386_stat64(&Aarch64Stat::from_bytes(&raw)).to_bytes(),
        )?;
        Ok(0)
    }

    fn fstat64(&self, fd: u64, out: u64) -> Result<u64, i64> {
        let mut raw = [0u8; Aarch64Stat::SIZE];
        // SAFETY: the host writes 128 bytes into `raw`.
        chk(unsafe { sys(libc::SYS_fstat, [fd, raw.as_mut_ptr() as u64, 0, 0, 0, 0]) })?;
        mem::write(
            out,
            &aarch64_stat_to_i386_stat64(&Aarch64Stat::from_bytes(&raw)).to_bytes(),
        )?;
        Ok(0)
    }

    /// `rt_sigaction` with the 20-byte i386 `struct sigaction`.
    fn rt_sigaction32(&self, signo: u64, act: u64, oact: u64, size: u64) -> Result<u64, i64> {
        if size != 8
            || signo == 0
            || signo > 64
            || signo == u64::from(sig::SIGKILL)
            || signo == u64::from(sig::SIGSTOP)
        {
            return Err(EINVAL);
        }
        let i = (signo - 1) as usize;
        let mut t = self.sigactions.lock().unwrap_or_else(|e| e.into_inner());
        if oact != 0 {
            mem::write(oact, &a32::sigaction_to_i386(&t[i]))?;
        }
        if act != 0 {
            let mut b = [0u8; 20];
            mem::read(act, &mut b)?;
            let new: KernelSigaction = a32::sigaction_from_i386(&b);
            t[i] = new;
            signals::set_host_disposition(signo as u32, new.handler);
        }
        Ok(0)
    }

    /// `socketcall` and direct socket calls share the x86-64 path, except
    /// `sendmsg`/`recvmsg` (32-bit `msghdr`).
    fn socket_x64(
        &'static self,
        ctx: &mut ThreadCtx,
        st: &mut CpuState,
        next_rip: u64,
        n: u64,
        args: [u64; 6],
        run_child: fn(&'static Process, CpuState, ThreadCtx),
    ) -> Out {
        match n {
            x::SENDMSG => ret(sendmsg32(args[0], args[1], args[2])),
            x::RECVMSG => ret(recvmsg32(args[0], args[1], args[2])),
            _ => self.as_x64(ctx, st, next_rip, n, args, run_child),
        }
    }

    /// `statfs`/`statfs64`/`fstatfs`/`fstatfs64` into i386 layouts.
    fn statfs32(
        &self,
        path: Option<u64>,
        fd: Option<u64>,
        a: [u64; 6],
        wide: bool,
    ) -> Result<u64, i64> {
        // statfs64(path, size, buf); statfs(path, buf).
        let out = if wide { a[2] } else { a[1] };
        let mut host = [0u8; 120];
        match (path, fd) {
            (Some(p), _) => {
                let pa = self.path(AT_FDCWD, p, true)?;
                let mut keep = None;
                let ptr = self.path_ptr(&pa, p, &mut keep)?;
                // SAFETY: the host writes a 120-byte statfs.
                chk(unsafe {
                    sys(
                        libc::SYS_statfs,
                        [ptr, host.as_mut_ptr() as u64, 0, 0, 0, 0],
                    )
                })?;
            }
            (_, Some(f)) => {
                // SAFETY: as above.
                chk(unsafe { sys(libc::SYS_fstatfs, [f, host.as_mut_ptr() as u64, 0, 0, 0, 0]) })?;
            }
            _ => return Err(EINVAL),
        }
        mem::write(out, &statfs_to_i386(&host, wide))?;
        Ok(0)
    }
}

/// Sign-extend a 32-bit argument (pids, offsets).
fn sext(v: u64) -> u64 {
    v as u32 as i32 as i64 as u64
}

/// `fd` of an anonymous `mmap2` (-1 arrives as 0xffffffff).
fn fd32(v: u64) -> u64 {
    sext(v)
}

fn llseek(fd: u64, off: u64, result: u64, whence: u64) -> Result<u64, i64> {
    // SAFETY: no pointers.
    let r = chk(unsafe { sys(libc::SYS_lseek, [fd, off, whence, 0, 0, 0]) })?;
    mem::write(result, &r.to_le_bytes())?;
    Ok(0)
}

/// `lseek` with a 32-bit `off_t`: offsets past 2 GiB are `EOVERFLOW`.
fn lseek32(fd: u64, off: u64, whence: u64) -> Result<u64, i64> {
    // SAFETY: no pointers.
    let r = chk(unsafe { sys(libc::SYS_lseek, [fd, sext(off), whence, 0, 0, 0]) })?;
    if r > i32::MAX as u64 {
        return Err(EOVERFLOW);
    }
    Ok(r)
}

/// Old `mmap(struct mmap_arg_struct *)`: six `u32` (offset in bytes).
fn old_mmap_args(p: u64) -> Result<[u64; 6], i64> {
    let mut b = [0u8; 24];
    mem::read(p, &mut b)?;
    let g = |i: usize| u64::from(u32_at(&b, 4 * i));
    if g(5) & 0xfff != 0 {
        return Err(EINVAL);
    }
    Ok([g(0), g(1), g(2), g(3), sext(g(4)), g(5)])
}

fn host_iovecs(iov: u64, cnt: u64) -> Result<Vec<libc::iovec>, i64> {
    if cnt > 1024 {
        return Err(EINVAL);
    }
    let mut b = vec![0u8; 8 * cnt as usize];
    mem::read(iov, &mut b)?;
    Ok(a32::iovecs_from_i386(&b)
        .into_iter()
        .map(|(base, len)| libc::iovec {
            iov_base: base as *mut libc::c_void,
            iov_len: len as usize,
        })
        .collect())
}

/// `readv`/`writev` with 8-byte i386 iovecs.
fn rwv(write: bool, fd: u64, iov: u64, cnt: u64) -> Result<u64, i64> {
    let v = host_iovecs(iov, cnt)?;
    let nr = if write {
        libc::SYS_writev
    } else {
        libc::SYS_readv
    };
    // SAFETY: host iovecs pointing at guest buffers (kernel-checked).
    chk(unsafe { sys(nr, [fd, v.as_ptr() as u64, v.len() as u64, 0, 0, 0]) })
}

fn set_thread_area(ctx: &mut ThreadCtx, p: u64) -> Result<u64, i64> {
    let mut b = [0u8; 16];
    mem::read(p, &mut b)?;
    let d = a32::UserDesc::from_bytes(&b);
    let idx = ctx.tls.set(d)?;
    // Tell the guest which slot it got.
    mem::write_u32(p, idx)?;
    Ok(0)
}

fn get_thread_area(ctx: &ThreadCtx, p: u64) -> Result<u64, i64> {
    let idx = mem::read_u32(p)?;
    let d = ctx.tls.get(idx).unwrap_or(a32::UserDesc {
        entry_number: idx,
        flags: 1 << 5,
        ..a32::UserDesc::default()
    });
    mem::write(p, &d.to_bytes())?;
    Ok(0)
}

/// `wait4` with an i386 `struct rusage` (72 bytes).
fn wait4(pid: u64, status: u64, opts: u64, ru: u64) -> Result<u64, i64> {
    let mut host = [0u8; 144];
    let rp = if ru != 0 { host.as_mut_ptr() as u64 } else { 0 };
    let (r, s) = super::ptrace::wait4(sext(pid), opts, rp)?;
    if status != 0 && r != 0 {
        mem::write(status, &s.to_le_bytes())?;
    }
    if ru != 0 {
        mem::write(ru, &rusage_to_i386(&host))?;
    }
    Ok(r)
}

/// Host `struct rusage` (two `timeval`, 14 `long`) → i386 (72 bytes).
pub fn rusage_to_i386(h: &[u8; 144]) -> [u8; 72] {
    let mut o = [0u8; 72];
    let q = |i: usize| i64::from_le_bytes(h[8 * i..8 * i + 8].try_into().unwrap_or([0; 8]));
    for i in 0..18 {
        o[4 * i..4 * i + 4].copy_from_slice(&(q(i) as i32).to_le_bytes());
    }
    o
}

fn sigaltstack32(ctx: &mut ThreadCtx, esp: u64, ss: u64, old: u64) -> Result<u64, i64> {
    use crate::signal::{
        MINSIGSTKSZ, SS_AUTODISARM, SS_DISABLE, SS_ONSTACK, altstack_flags, on_altstack,
    };
    let cur = ctx.altstack;
    if old != 0 {
        let mut b = [0u8; 12];
        b[..4].copy_from_slice(&(cur.ss_sp as u32).to_le_bytes());
        b[4..8].copy_from_slice(&altstack_flags(&cur, esp).to_le_bytes());
        b[8..].copy_from_slice(&(cur.ss_size as u32).to_le_bytes());
        mem::write(old, &b)?;
    }
    if ss != 0 {
        let mut b = [0u8; 12];
        mem::read(ss, &mut b)?;
        if on_altstack(&cur, esp) {
            return Err(EPERM);
        }
        let mode = (u32_at(&b, 4) as i32) & !SS_AUTODISARM;
        let size = u64::from(u32_at(&b, 8));
        ctx.altstack = match mode {
            SS_DISABLE => StackT {
                ss_flags: SS_DISABLE,
                ..StackT::default()
            },
            0 | SS_ONSTACK if size >= MINSIGSTKSZ => StackT {
                ss_sp: u64::from(u32_at(&b, 0)),
                ss_flags: 0,
                __pad: 0,
                ss_size: size,
            },
            0 | SS_ONSTACK => return Err(ENOMEM),
            _ => return Err(EINVAL),
        };
    }
    Ok(0)
}

fn now(clock: libc::clockid_t) -> [u8; 16] {
    let mut ts = libc::timespec {
        tv_sec: 0,
        tv_nsec: 0,
    };
    // SAFETY: writes one timespec.
    unsafe { libc::clock_gettime(clock, &mut ts) };
    let mut b = [0u8; 16];
    b[..8].copy_from_slice(&ts.tv_sec.to_le_bytes());
    b[8..].copy_from_slice(&ts.tv_nsec.to_le_bytes());
    b
}

fn gettimeofday32(tv: u64, tz: u64) -> Result<u64, i64> {
    if tv != 0 {
        let mut t = now(libc::CLOCK_REALTIME);
        let ns = i64::from_le_bytes(t[8..].try_into().unwrap_or([0; 8]));
        t[8..].copy_from_slice(&(ns / 1000).to_le_bytes());
        mem::write(tv, &a32::timespec64_to_32(&t))?;
    }
    if tz != 0 {
        mem::write(tz, &[0u8; 8])?;
    }
    Ok(0)
}

fn time32(out: u64) -> Result<u64, i64> {
    let t = now(libc::CLOCK_REALTIME);
    let s = i64::from_le_bytes(t[..8].try_into().unwrap_or([0; 8])) as u32;
    if out != 0 {
        mem::write_u32(out, s)?;
    }
    Ok(u64::from(s))
}

fn clock32(res: bool, clk: u64, out: u64) -> Result<u64, i64> {
    let mut t = [0u8; 16];
    let n = if res {
        libc::SYS_clock_getres
    } else {
        libc::SYS_clock_gettime
    };
    // SAFETY: the host writes one timespec into `t`.
    chk(unsafe { sys(n, [sext(clk), t.as_mut_ptr() as u64, 0, 0, 0, 0]) })?;
    if out != 0 {
        mem::write(out, &a32::timespec64_to_32(&t))?;
    }
    Ok(0)
}

fn read_ts32(p: u64) -> Result<[u8; 16], i64> {
    let mut b = [0u8; 8];
    mem::read(p, &mut b)?;
    Ok(a32::timespec32_to_64(&b))
}

/// `nanosleep`/`clock_nanosleep` with 32-bit timespecs (remaining time
/// written back on `EINTR`).
fn nanosleep32(clock: Option<(u64, u64)>, req: u64, rem: u64) -> Result<u64, i64> {
    let r = read_ts32(req)?;
    let mut left = [0u8; 16];
    let lp = if rem != 0 {
        left.as_mut_ptr() as u64
    } else {
        0
    };
    // SAFETY: our two timespecs.
    let out = unsafe {
        match clock {
            Some((clk, flags)) => sys(
                libc::SYS_clock_nanosleep,
                [sext(clk), flags, r.as_ptr() as u64, lp, 0, 0],
            ),
            None => sys(libc::SYS_nanosleep, [r.as_ptr() as u64, lp, 0, 0, 0, 0]),
        }
    };
    if out == neg(EINTR) && rem != 0 {
        mem::write(rem, &a32::timespec64_to_32(&left))?;
    }
    chk(out)
}

/// `futex` with a 32-bit `timespec` (only the waiting ops take one; the
/// requeue ops pass a count in that slot).
fn futex32(a: [u64; 6]) -> Result<u64, i64> {
    const FUTEX_WAIT: u64 = 0;
    const FUTEX_LOCK_PI: u64 = 6;
    const FUTEX_WAIT_BITSET: u64 = 9;
    const FUTEX_WAIT_REQUEUE_PI: u64 = 11;
    const FUTEX_LOCK_PI2: u64 = 13;
    let cmd = a[1] & 0x7f;
    let ts;
    let mut h = a;
    if matches!(
        cmd,
        FUTEX_WAIT | FUTEX_LOCK_PI | FUTEX_WAIT_BITSET | FUTEX_WAIT_REQUEUE_PI | FUTEX_LOCK_PI2
    ) && a[3] != 0
    {
        ts = read_ts32(a[3])?;
        h[3] = ts.as_ptr() as u64;
    }
    // SAFETY: futex words are guest u32s; `ts` lives across the call.
    chk(unsafe { sys(libc::SYS_futex, h) })
}

fn ugetrlimit(res: u64, out: u64) -> Result<u64, i64> {
    let mut r = [0u64; 2];
    // SAFETY: writes two u64.
    chk(unsafe {
        sys(
            libc::SYS_getrlimit,
            [res, r.as_mut_ptr() as u64, 0, 0, 0, 0],
        )
    })?;
    mem::write(out, &a32::rlimit_to_i386(r[0], r[1]))?;
    Ok(0)
}

/// i386 `ioctl`: KGSL requests whose structs hold `long`s, pointers or
/// differently padded `u64`s are rewritten for the 64-bit kernel path
/// (`abi::kgsl`); everything else goes to the host unchanged.
fn ioctl32(a: [u64; 6]) -> Result<u64, i64> {
    use crate::abi::kgsl::{self as k, Conv};
    let (fd, cmd, arg) = (a[0], a[1] as u32, a[2]);
    let host = |c: u32, p: u64| {
        // SAFETY: the guest's fd; `p` is the guest's argument or one of our
        // converted structs, live for the call.
        chk(unsafe { sys(libc::SYS_ioctl, [fd, u64::from(c), p, 0, 0, 0]) })
    };
    match k::classify_i386(cmd) {
        Conv::Pass => host(cmd, arg),
        Conv::GetProperty => {
            let mut g = [0u8; 12];
            mem::read(arg, &mut g)?;
            let (ty, value, size) = k::getprop_from_32(&g);
            if ty == k::PROP_DEVICE_INFO && size as usize == k::DEVINFO_32 {
                let mut d = [0u8; k::DEVINFO_64];
                let h = k::getprop_64(ty, d.as_mut_ptr() as u64, k::DEVINFO_64 as u64);
                let r = host(k::req::GETPROPERTY.1, h.as_ptr() as u64)?;
                mem::write(value, &k::devinfo_to_32(&d))?;
                Ok(r)
            } else {
                // Other properties are plain u32/u64 values.
                let h = k::getprop_64(ty, value, size);
                host(k::req::GETPROPERTY.1, h.as_ptr() as u64)
            }
        }
        Conv::TimestampEvent => {
            let mut g = [0u8; 20];
            mem::read(arg, &mut g)?;
            let h = k::timestamp_event_64(&g);
            host(k::req::TIMESTAMP_EVENT.1, h.as_ptr() as u64)
        }
        Conv::AllocId => {
            let mut g = [0u8; 28];
            mem::read(arg, &mut g)?;
            let mut h = k::alloc_id_64(&g);
            let r = host(k::req::GPUMEM_ALLOC_ID.1, h.as_mut_ptr() as u64)?;
            mem::write(arg, &k::alloc_id_32(&h))?;
            Ok(r)
        }
        Conv::GetInfo => {
            let mut g = [0u8; 40];
            mem::read(arg, &mut g)?;
            let mut h = k::get_info_64(&g);
            let r = host(k::req::GPUMEM_GET_INFO.1, h.as_mut_ptr() as u64)?;
            mem::write(arg, &k::get_info_32(&h))?;
            Ok(r)
        }
        Conv::Pad {
            host: hc,
            guest_size,
            host_size,
        } => {
            let mut b = [0u8; 64];
            mem::read(arg, &mut b[..guest_size])?;
            let r = host(hc, b.as_mut_ptr() as u64)?;
            // _IOC_READ: the kernel wrote results back.
            if (cmd >> 30) & 2 != 0 {
                mem::write(arg, &b[..guest_size.min(host_size)])?;
            }
            Ok(r)
        }
    }
}

/// `waitid` writing a compat `siginfo_t` (and i386 `rusage`).
fn waitid32(a: [u64; 6]) -> Result<u64, i64> {
    let mut info = [0u8; 128];
    let mut ru = [0u8; 144];
    let rp = if a[4] != 0 { ru.as_mut_ptr() as u64 } else { 0 };
    let r = super::ptrace::waitid(a[0], a[1], &mut info, a[3], rp)?;
    if a[2] != 0 {
        mem::write(
            a[2],
            &crate::signal::siginfo_to_compat(&crate::signal::SigInfo(info)),
        )?;
    }
    if a[4] != 0 {
        mem::write(a[4], &rusage_to_i386(&ru))?;
    }
    Ok(r)
}

/// `rt_sigtimedwait` (32-bit or `_time64` timespec) writing a compat
/// `siginfo_t`.
fn sigtimedwait32(ts32: bool, a: [u64; 6]) -> Result<u64, i64> {
    let ts = if a[2] == 0 {
        None
    } else if ts32 {
        Some(read_ts32(a[2])?)
    } else {
        let mut b = [0u8; 16];
        mem::read(a[2], &mut b)?;
        Some(b)
    };
    let mut info = [0u8; 128];
    let tp = ts.as_ref().map_or(0, |t| t.as_ptr() as u64);
    // SAFETY: the guest's sigset (8 bytes, same layout); our siginfo/timespec.
    let r = chk(unsafe {
        sys(
            libc::SYS_rt_sigtimedwait,
            [a[0], info.as_mut_ptr() as u64, tp, a[3], 0, 0],
        )
    })?;
    if a[1] != 0 {
        mem::write(
            a[1],
            &crate::signal::siginfo_to_compat(&crate::signal::SigInfo(info)),
        )?;
    }
    Ok(r)
}

/// `fcntl`/`fcntl64` lock commands with i386 `flock`/`flock64`; `None` for
/// commands the x86-64 path handles (flags, fds, leases).
fn fcntl32(is64: bool, a: [u64; 6]) -> Option<Result<u64, i64>> {
    const F_GETLK: u64 = 5;
    const F_SETLKW: u64 = 7;
    const F_GETLK64: u64 = 12;
    const F_SETLKW64: u64 = 14;
    const F_OFD_GETLK: u64 = 36;
    const F_OFD_SETLKW: u64 = 38;
    let (host_cmd, wide) = match a[1] {
        c @ F_GETLK..=F_SETLKW => (c, false),
        c @ F_GETLK64..=F_SETLKW64 if is64 => (c - 7, true),
        c @ F_OFD_GETLK..=F_OFD_SETLKW => (c, true),
        _ => return None,
    };
    Some((|| {
        // i386 flock: short type, short whence, off32 start, off32 len, pid (16);
        // flock64: short, short, off64 start, off64 len, pid (24, packed 4).
        let n = if wide { 24 } else { 16 };
        let mut g_buf = [0u8; 24];
        let g = &mut g_buf[..n];
        mem::read(a[2], g)?;
        let (start, len, pid) = if wide {
            (
                u64::from_le_bytes(g[4..12].try_into().unwrap_or([0; 8])),
                u64::from_le_bytes(g[12..20].try_into().unwrap_or([0; 8])),
                u32_at(&g, 20),
            )
        } else {
            (
                sext(u64::from(u32_at(&g, 4))),
                sext(u64::from(u32_at(&g, 8))),
                u32_at(&g, 12),
            )
        };
        let mut h = [0u8; 32];
        h[..4].copy_from_slice(&g[..4]);
        h[8..16].copy_from_slice(&start.to_le_bytes());
        h[16..24].copy_from_slice(&len.to_le_bytes());
        h[24..28].copy_from_slice(&pid.to_le_bytes());
        // SAFETY: our host flock.
        let r = chk(unsafe {
            sys(
                libc::SYS_fcntl,
                [a[0], host_cmd, h.as_mut_ptr() as u64, 0, 0, 0],
            )
        })?;
        if host_cmd == F_GETLK || host_cmd == F_OFD_GETLK {
            g[..4].copy_from_slice(&h[..4]);
            let s = u64::from_le_bytes(h[8..16].try_into().unwrap_or([0; 8]));
            let l = u64::from_le_bytes(h[16..24].try_into().unwrap_or([0; 8]));
            if wide {
                g[4..12].copy_from_slice(&s.to_le_bytes());
                g[12..20].copy_from_slice(&l.to_le_bytes());
                g[20..24].copy_from_slice(&h[24..28]);
            } else {
                g[4..8].copy_from_slice(&(s as u32).to_le_bytes());
                g[8..12].copy_from_slice(&(l as u32).to_le_bytes());
                g[12..16].copy_from_slice(&h[24..28]);
            }
            mem::write(a[2], g)?;
        }
        Ok(r)
    })())
}

/// `_newselect` with a 32-bit `timeval` (remaining time written back).
fn newselect(a: [u64; 6]) -> Result<u64, i64> {
    let mut ts = [0u8; 16];
    let tp = if a[4] != 0 {
        let mut tv = [0u8; 8];
        mem::read(a[4], &mut tv)?;
        let t = a32::timespec32_to_64(&tv);
        let us = i64::from_le_bytes(t[8..].try_into().unwrap_or([0; 8]));
        ts[..8].copy_from_slice(&t[..8]);
        ts[8..].copy_from_slice(&(us * 1000).to_le_bytes());
        ts.as_mut_ptr() as u64
    } else {
        0
    };
    // SAFETY: fd_sets are guest bytes (same layout); `ts` is ours.
    let r = chk(unsafe { sys(libc::SYS_pselect6, [a[0], a[1], a[2], a[3], tp, 0]) });
    if a[4] != 0 {
        let ns = i64::from_le_bytes(ts[8..].try_into().unwrap_or([0; 8]));
        ts[8..].copy_from_slice(&(ns / 1000).to_le_bytes());
        let _ = mem::write(a[4], &a32::timespec64_to_32(&ts));
    }
    r
}

/// `pselect6` (32-bit `timespec` or `_time64`) with its i386 `{ sigset*,
/// size }` sixth argument.
fn pselect32(ts32: bool, a: [u64; 6]) -> Result<u64, i64> {
    let mut ts = if a[4] == 0 {
        [0u8; 16]
    } else {
        if ts32 {
            read_ts32(a[4])?
        } else {
            let mut b = [0u8; 16];
            mem::read(a[4], &mut b)?;
            b
        }
    };
    let tp = if a[4] == 0 { 0 } else { ts.as_mut_ptr() as u64 };
    let mut sig = [0u64; 2];
    if a[5] != 0 {
        let mut b = [0u8; 8];
        mem::read(a[5], &mut b)?;
        sig = [u64::from(u32_at(&b, 0)), u64::from(u32_at(&b, 4))];
    }
    let sp = if a[5] != 0 { sig.as_ptr() as u64 } else { 0 };
    // SAFETY: guest fd_sets; our timespec and sigset pair.
    chk(unsafe { sys(libc::SYS_pselect6, [a[0], a[1], a[2], a[3], tp, sp]) })
}

fn ppoll32(a: [u64; 6]) -> Result<u64, i64> {
    let ts;
    let tp = if a[2] != 0 {
        ts = read_ts32(a[2])?;
        ts.as_ptr() as u64
    } else {
        0
    };
    // SAFETY: guest pollfds and sigset; our timespec.
    chk(unsafe { sys(libc::SYS_ppoll, [a[0], a[1], tp, a[3], a[4], 0]) })
}

/// `socketcall(call, args)`: the x86-64 call and its arguments.
fn socketcall_args(call: u64, p: u64) -> Result<(u64, [u64; 6]), i64> {
    let (n, k) = a32::socketcall(call).ok_or(EINVAL)?;
    let mut b = vec![0u8; 4 * k];
    mem::read(p, &mut b)?;
    let mut args = [0u64; 6];
    for (i, v) in args.iter_mut().enumerate().take(k) {
        *v = u64::from(u32_at(&b, 4 * i));
    }
    Ok((n, args))
}

/// Host-side copy of an i386 `msghdr`: iovecs and control rewritten.
struct HostMsg {
    hdr: libc::msghdr,
    _iov: Vec<libc::iovec>,
    control: Vec<u8>,
    g: a32::Msghdr32,
}

fn host_msg(p: u64, send: bool) -> Result<HostMsg, i64> {
    let mut b = [0u8; 28];
    mem::read(p, &mut b)?;
    let g = a32::Msghdr32::from_bytes(&b);
    let iov = host_iovecs(u64::from(g.iov), u64::from(g.iovlen))?;
    let mut control = vec![0u8; g.controllen as usize];
    if g.control != 0 && g.controllen != 0 {
        mem::read(u64::from(g.control), &mut control)?;
    }
    let mut control = if send {
        a32::cmsgs_i386_to_host(&control)
    } else {
        // Room for the host's larger headers (16 vs 12 bytes each).
        vec![0u8; g.controllen as usize * 2 + 16]
    };
    // SAFETY: an all-zero msghdr is valid; fields set below.
    let mut hdr: libc::msghdr = unsafe { core::mem::zeroed() };
    hdr.msg_name = u64::from(g.name) as *mut libc::c_void;
    hdr.msg_namelen = g.namelen;
    hdr.msg_iov = iov.as_ptr() as *mut libc::iovec;
    hdr.msg_iovlen = iov.len() as _;
    if g.control != 0 && !control.is_empty() {
        hdr.msg_control = control.as_mut_ptr().cast();
        hdr.msg_controllen = control.len() as _;
    }
    hdr.msg_flags = g.flags as i32;
    Ok(HostMsg {
        hdr,
        _iov: iov,
        control,
        g,
    })
}

fn sendmsg32(fd: u64, p: u64, flags: u64) -> Result<u64, i64> {
    let m = host_msg(p, true)?;
    // SAFETY: our msghdr; iovecs point at guest buffers (kernel-checked).
    chk(unsafe {
        sys(
            libc::SYS_sendmsg,
            [fd, &m.hdr as *const _ as u64, flags, 0, 0, 0],
        )
    })
}

fn recvmsg32(fd: u64, p: u64, flags: u64) -> Result<u64, i64> {
    let mut m = host_msg(p, false)?;
    // SAFETY: as above; the host writes name, control and flags.
    let r = chk(unsafe {
        sys(
            libc::SYS_recvmsg,
            [fd, &mut m.hdr as *mut _ as u64, flags, 0, 0, 0],
        )
    })?;
    let mut out = [0u8; 28];
    let g = m.g;
    #[allow(clippy::unnecessary_cast)] // `usize` on glibc, `socklen_t` on musl
    let used = m.hdr.msg_controllen as usize;
    let cm = if g.control != 0 {
        a32::cmsgs_host_to_i386(&m.control[..used.min(m.control.len())])
    } else {
        Vec::new()
    };
    let cm = &cm[..cm.len().min(g.controllen as usize)];
    if g.control != 0 && !cm.is_empty() {
        mem::write(u64::from(g.control), cm)?;
    }
    for (i, v) in [
        g.name,
        m.hdr.msg_namelen,
        g.iov,
        g.iovlen,
        g.control,
        cm.len() as u32,
        m.hdr.msg_flags as u32,
    ]
    .into_iter()
    .enumerate()
    {
        out[4 * i..4 * i + 4].copy_from_slice(&v.to_le_bytes());
    }
    mem::write(p, &out)?;
    Ok(r)
}

/// Host `statfs` (120) → i386 `statfs64` (84) or `statfs` (64).
pub fn statfs_to_i386(h: &[u8; 120], wide: bool) -> Vec<u8> {
    let q = |i: usize| u64::from_le_bytes(h[8 * i..8 * i + 8].try_into().unwrap_or([0; 8]));
    let mut o = Vec::with_capacity(84);
    let w32 = |o: &mut Vec<u8>, v: u64| o.extend_from_slice(&(v as u32).to_le_bytes());
    w32(&mut o, q(0)); // f_type
    w32(&mut o, q(1)); // f_bsize
    for i in 2..7 {
        // blocks, bfree, bavail, files, ffree
        if wide {
            o.extend_from_slice(&q(i).to_le_bytes());
        } else {
            w32(&mut o, q(i));
        }
    }
    o.extend_from_slice(&h[56..64]); // f_fsid
    w32(&mut o, q(8)); // f_namelen
    w32(&mut o, q(9)); // f_frsize
    w32(&mut o, q(10)); // f_flags
    o.extend_from_slice(&[0u8; 16]); // f_spare[4]
    o
}

fn sysinfo32(out: u64) -> Result<u64, i64> {
    let mut h = [0u8; 112];
    // SAFETY: the host writes a struct sysinfo.
    chk(unsafe { sys(libc::SYS_sysinfo, [h.as_mut_ptr() as u64, 0, 0, 0, 0, 0]) })?;
    mem::write(out, &sysinfo_to_i386(&h))?;
    Ok(0)
}

/// Host `struct sysinfo` (112) → i386 (64): longs become `u32`, `procs`
/// stays `u16`, `mem_unit` `u32`.
pub fn sysinfo_to_i386(h: &[u8; 112]) -> [u8; 64] {
    let q = |o: usize| u64::from_le_bytes(h[o..o + 8].try_into().unwrap_or([0; 8]));
    let mut o = [0u8; 64];
    // uptime, loads[3], totalram, freeram, sharedram, bufferram, totalswap, freeswap
    for i in 0..10 {
        o[4 * i..4 * i + 4].copy_from_slice(&(q(8 * i) as u32).to_le_bytes());
    }
    o[40..42].copy_from_slice(&h[80..82]); // procs
    o[44..48].copy_from_slice(&(q(88) as u32).to_le_bytes()); // totalhigh
    o[48..52].copy_from_slice(&(q(96) as u32).to_le_bytes()); // freehigh
    o[52..56].copy_from_slice(&h[104..108]); // mem_unit
    o
}

fn times32(out: u64) -> Result<u64, i64> {
    let mut h = [0u64; 4];
    // SAFETY: the host writes four clock_t.
    let r = chk(unsafe { sys(libc::SYS_times, [h.as_mut_ptr() as u64, 0, 0, 0, 0, 0]) })?;
    if out != 0 {
        let mut o = [0u8; 16];
        for (i, v) in h.iter().enumerate() {
            o[4 * i..4 * i + 4].copy_from_slice(&(*v as u32).to_le_bytes());
        }
        mem::write(out, &o)?;
    }
    Ok(r & 0xffff_ffff)
}

/// `getitimer`/`setitimer` with i386 `itimerval` (four `i32`).
fn itimer32(set: bool, which: u64, new: u64, old: u64) -> Result<u64, i64> {
    let mut n = [0i64; 4];
    if set && new != 0 {
        let mut b = [0u8; 16];
        mem::read(new, &mut b)?;
        for (i, v) in n.iter_mut().enumerate() {
            *v = i64::from(u32_at(&b, 4 * i) as i32);
        }
    }
    let mut o = [0i64; 4];
    // SAFETY: our itimervals.
    unsafe {
        if set {
            chk(sys(
                libc::SYS_setitimer,
                [which, n.as_ptr() as u64, o.as_mut_ptr() as u64, 0, 0, 0],
            ))?;
        } else {
            chk(sys(
                libc::SYS_getitimer,
                [which, o.as_mut_ptr() as u64, 0, 0, 0, 0],
            ))?;
        }
    }
    if old != 0 {
        let mut b = [0u8; 16];
        for (i, v) in o.iter().enumerate() {
            b[4 * i..4 * i + 4].copy_from_slice(&(*v as i32).to_le_bytes());
        }
        mem::write(old, &b)?;
    }
    Ok(0)
}

/// `utimensat` times: two i386 `timespec` → two 64-bit ones.
fn utimens32(p: u64) -> Result<Option<Box<[u8; 32]>>, i64> {
    if p == 0 {
        return Ok(None);
    }
    let mut b = [0u8; 16];
    mem::read(p, &mut b)?;
    let mut o = Box::new([0u8; 32]);
    o[..16].copy_from_slice(&a32::timespec32_to_64(&b[..8].try_into().unwrap_or([0; 8])));
    o[16..].copy_from_slice(&a32::timespec32_to_64(&b[8..].try_into().unwrap_or([0; 8])));
    Ok(Some(o))
}
