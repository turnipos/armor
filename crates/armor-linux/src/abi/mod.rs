//! x86-64 (and i386) Linux user ABI as the guest sees it, and translators to
//! the aarch64 host ABI (`docs/linux-elf.md` §4 hazard matrix).
//!
//! Every layout here is written out by hand from Linux UAPI headers and
//! checked by size/offset tests; none is taken from the host's `libc`
//! (which describes the *host* ABI).

pub mod flags;
pub mod i386;
pub mod kgsl;
pub mod signal;
pub mod stat;
pub mod x86_64;

/// Linux errno values (`asm-generic/errno*.h`; x86 and arm64 share them).
pub mod errno {
    pub const EPERM: i64 = 1;
    pub const ENOENT: i64 = 2;
    pub const ESRCH: i64 = 3;
    pub const EINTR: i64 = 4;
    pub const EIO: i64 = 5;
    pub const E2BIG: i64 = 7;
    pub const ENOEXEC: i64 = 8;
    pub const EBADF: i64 = 9;
    pub const ECHILD: i64 = 10;
    pub const EAGAIN: i64 = 11;
    pub const ENOMEM: i64 = 12;
    pub const EACCES: i64 = 13;
    pub const EFAULT: i64 = 14;
    pub const EEXIST: i64 = 17;
    pub const ENOTDIR: i64 = 20;
    pub const EISDIR: i64 = 21;
    pub const EINVAL: i64 = 22;
    pub const ENOTTY: i64 = 25;
    pub const ERANGE: i64 = 34;
    pub const ENOSYS: i64 = 38;
    pub const ENAMETOOLONG: i64 = 36;
    pub const ELOOP: i64 = 40;
    pub const EOVERFLOW: i64 = 75;
    pub const EOPNOTSUPP: i64 = 95;
}

/// `-errno` as the raw syscall return (`rax`).
pub const fn neg(e: i64) -> u64 {
    (-e) as u64
}

/// A raw return in `[-4095, -1]` is an error.
pub const fn is_err(ret: u64) -> bool {
    ret > (-4096i64) as u64
}
