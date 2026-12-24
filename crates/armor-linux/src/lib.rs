//! Armor's Linux ELF frontend: runs x86-64 and i386 Linux user programs on
//! aarch64 Linux over `armor-core` + `armor-runtime`, as one static-PIE
//! binary (design: `docs/linux-elf.md`).
//!
//! Pure, host-independent parts (ELF parsing, the guest stack, the Linux ABI
//! tables and translators, RootFS path resolution, the guest address-space
//! allocator, `execve` planning, the command line) build and test on every
//! host. The parts that call Linux (`linux::*`) build only for aarch64 Linux.

pub mod abi;
pub mod cli;
pub mod elf;
pub mod emulate;
pub mod exec;
pub mod layout;
pub mod maps;
pub mod procfs;
pub mod ptrace;
pub mod rootfs;
pub mod seccomp;
pub mod signal;
pub mod syscall_fast;
pub mod vdso;
pub mod vma;

#[cfg(all(target_os = "linux", target_arch = "aarch64"))]
pub mod linux;
