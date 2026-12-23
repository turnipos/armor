//! Flag words whose bits differ between x86 and aarch64 Linux.
//!
//! `open`/`openat`/`fcntl(F_GETFL/F_SETFL)`: x86 (32 and 64) uses the
//! asm-generic `O_*` values; arm64 overrides four of them
//! (`arch/arm64/include/uapi/asm/fcntl.h`), so they swap places:
//!
//! | flag          | x86 (octal) | aarch64 (octal) |
//! |---------------|-------------|-----------------|
//! | `O_DIRECT`    | `0040000`   | `0200000`       |
//! | `O_LARGEFILE` | `0100000`   | `0400000`       |
//! | `O_DIRECTORY` | `0200000`   | `0040000`       |
//! | `O_NOFOLLOW`  | `0400000`   | `0100000`       |
//!
//! Every other bit is the same. Passing x86 flags straight through turns
//! `O_DIRECTORY` into `O_DIRECT` (EINVAL on tmpfs, or a silent un-cached
//! open) and `O_NOFOLLOW` into `O_LARGEFILE` (follows the symlink).

/// Flags with the same value on both (`asm-generic/fcntl.h`).
pub mod common {
    pub const O_ACCMODE: u32 = 0o3;
    pub const O_RDONLY: u32 = 0o0;
    pub const O_WRONLY: u32 = 0o1;
    pub const O_RDWR: u32 = 0o2;
    pub const O_CREAT: u32 = 0o100;
    pub const O_EXCL: u32 = 0o200;
    pub const O_NOCTTY: u32 = 0o400;
    pub const O_TRUNC: u32 = 0o1000;
    pub const O_APPEND: u32 = 0o2000;
    pub const O_NONBLOCK: u32 = 0o4000;
    pub const O_DSYNC: u32 = 0o10000;
    pub const FASYNC: u32 = 0o20000;
    pub const O_NOATIME: u32 = 0o1000000;
    pub const O_CLOEXEC: u32 = 0o2000000;
    pub const O_SYNC: u32 = 0o4010000;
    pub const O_PATH: u32 = 0o10000000;
    /// `__O_TMPFILE`; the user-visible `O_TMPFILE` adds `O_DIRECTORY`.
    pub const O_TMPFILE_BIT: u32 = 0o20000000;
}

pub mod x86 {
    pub const O_DIRECT: u32 = 0o40000;
    pub const O_LARGEFILE: u32 = 0o100000;
    pub const O_DIRECTORY: u32 = 0o200000;
    pub const O_NOFOLLOW: u32 = 0o400000;
    pub const O_TMPFILE: u32 = super::common::O_TMPFILE_BIT | O_DIRECTORY;
}

pub mod aarch64 {
    pub const O_DIRECTORY: u32 = 0o40000;
    pub const O_NOFOLLOW: u32 = 0o100000;
    pub const O_DIRECT: u32 = 0o200000;
    pub const O_LARGEFILE: u32 = 0o400000;
    pub const O_TMPFILE: u32 = super::common::O_TMPFILE_BIT | O_DIRECTORY;
}

/// `(x86 bit, aarch64 bit)` pairs that move.
const MOVED: [(u32, u32); 4] = [
    (x86::O_DIRECT, aarch64::O_DIRECT),
    (x86::O_LARGEFILE, aarch64::O_LARGEFILE),
    (x86::O_DIRECTORY, aarch64::O_DIRECTORY),
    (x86::O_NOFOLLOW, aarch64::O_NOFOLLOW),
];
const MOVED_MASK: u32 = 0o740000;

/// Guest `open`/`openat`/`F_SETFL` flags to host flags.
pub fn x86_64_to_aarch64_open_flags(f: u32) -> u32 {
    MOVED.iter().fold(
        f & !MOVED_MASK,
        |acc, &(x, a)| if f & x != 0 { acc | a } else { acc },
    )
}

/// Host `F_GETFL` flags to guest flags. The host kernel adds `O_LARGEFILE`
/// to every 64-bit open (`force_o_largefile`); x86-64 does too, so it stays.
pub fn aarch64_to_x86_64_open_flags(f: u32) -> u32 {
    MOVED.iter().fold(
        f & !MOVED_MASK,
        |acc, &(x, a)| if f & a != 0 { acc | x } else { acc },
    )
}

/// `mmap` flags. All shared bits match (`asm-generic/mman*.h` vs
/// `arch/x86/include/uapi/asm/mman.h`); x86 adds two the host lacks.
pub mod mmap {
    pub const MAP_SHARED: u32 = 0x01;
    pub const MAP_PRIVATE: u32 = 0x02;
    pub const MAP_FIXED: u32 = 0x10;
    pub const MAP_ANONYMOUS: u32 = 0x20;
    /// x86 only: place in `[1 GiB, 2 GiB)` (`crate::layout::MAP_32BIT_LO`).
    pub const MAP_32BIT: u32 = 0x40;
    /// x86 only (6.x): never below 4 GiB.
    pub const MAP_ABOVE4G: u32 = 0x80;
    pub const MAP_GROWSDOWN: u32 = 0x100;
    pub const MAP_NORESERVE: u32 = 0x4000;
    pub const MAP_POPULATE: u32 = 0x8000;
    pub const MAP_STACK: u32 = 0x20000;
    pub const MAP_FIXED_NOREPLACE: u32 = 0x10_0000;

    /// Where a guest `mmap` may go.
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub enum Placement {
        /// `MAP_FIXED` / `MAP_FIXED_NOREPLACE`: exactly at `addr`.
        Fixed,
        /// `MAP_32BIT`: inside the `[1 GiB, 2 GiB)` window.
        Low2G,
        /// `MAP_ABOVE4G`: guest window above 4 GiB.
        Above4G,
        /// Anywhere in the guest window (hint honoured if free).
        Any,
    }

    /// Split guest flags into host flags (x86-only bits removed) and where
    /// Armor's allocator must place the mapping.
    pub fn split(f: u32) -> (u32, Placement) {
        let host = f & !(MAP_32BIT | MAP_ABOVE4G);
        let p = if f & (MAP_FIXED | MAP_FIXED_NOREPLACE) != 0 {
            Placement::Fixed
        } else if f & MAP_32BIT != 0 {
            Placement::Low2G
        } else if f & MAP_ABOVE4G != 0 {
            Placement::Above4G
        } else {
            Placement::Any
        };
        (host, p)
    }

    pub const PROT_NONE: u32 = 0;
    pub const PROT_READ: u32 = 1;
    pub const PROT_WRITE: u32 = 2;
    pub const PROT_EXEC: u32 = 4;

    /// `PROT_GROWSDOWN`: apply to the whole stack mapping below `addr`.
    pub const PROT_GROWSDOWN: u32 = 0x0100_0000;

    /// Host protection for a guest range: the guest's read/write bits, and
    /// readable where the guest asked for `PROT_EXEC`, but never host
    /// `PROT_EXEC`. The CPU never runs guest x86 bytes: Armor reads them
    /// (`PROT_READ`) and runs its own code cache. Android's app domains and
    /// noexec mounts (`/data`, SD cards) refuse `PROT_EXEC` on file
    /// mappings with `EACCES`. The guest's own `x`
    /// lives in the guest map table: `LinuxHost::query` reports it (SMC,
    /// `.armorcache`), `/proc/self/maps` shows it, and code fetch enforces
    /// it (NX).
    pub fn host_prot(guest: u32) -> u32 {
        guest & (PROT_READ | PROT_WRITE) | if guest & PROT_EXEC != 0 { PROT_READ } else { 0 }
    }
}

/// `*at` flags (`AT_*`) and `fcntl` commands are identical on x86-64 and
/// aarch64 (`asm-generic/fcntl.h`, `linux/fcntl.h`).
pub mod at {
    pub const AT_FDCWD: i32 = -100;
    pub const AT_SYMLINK_NOFOLLOW: u32 = 0x100;
    pub const AT_REMOVEDIR: u32 = 0x200;
    pub const AT_SYMLINK_FOLLOW: u32 = 0x400;
    pub const AT_EMPTY_PATH: u32 = 0x1000;
}

#[cfg(test)]
mod tests {
    use super::common::*;
    use super::*;

    #[test]
    fn the_four_moved_bits_translate_both_ways() {
        for (x, a) in MOVED {
            assert_eq!(x86_64_to_aarch64_open_flags(x), a);
            assert_eq!(aarch64_to_x86_64_open_flags(a), x);
        }
        assert_eq!(
            x86_64_to_aarch64_open_flags(x86::O_DIRECTORY),
            aarch64::O_DIRECTORY
        );
        assert_eq!(x86_64_to_aarch64_open_flags(x86::O_DIRECTORY), 0o40000);
        assert_eq!(x86_64_to_aarch64_open_flags(x86::O_DIRECT), 0o200000);
        assert_eq!(x86_64_to_aarch64_open_flags(x86::O_NOFOLLOW), 0o100000);
        assert_eq!(x86_64_to_aarch64_open_flags(x86::O_LARGEFILE), 0o400000);
        // The bit pattern is a permutation on the same mask.
        let all = MOVED.iter().fold(0, |m, &(x, _)| m | x);
        assert_eq!(all, MOVED_MASK);
        assert_eq!(MOVED.iter().fold(0, |m, &(_, a)| m | a), MOVED_MASK);
    }

    #[test]
    fn shared_bits_pass_through_and_round_trip() {
        let shared = O_WRONLY | O_CREAT | O_EXCL | O_TRUNC | O_APPEND | O_NONBLOCK | O_CLOEXEC;
        assert_eq!(x86_64_to_aarch64_open_flags(shared), shared);
        // glibc's opendir: O_RDONLY|O_NONBLOCK|O_CLOEXEC|O_DIRECTORY.
        let g = O_RDONLY | O_NONBLOCK | O_CLOEXEC | x86::O_DIRECTORY;
        let h = x86_64_to_aarch64_open_flags(g);
        assert_eq!(h, O_NONBLOCK | O_CLOEXEC | aarch64::O_DIRECTORY);
        assert_eq!(
            h & aarch64::O_DIRECT,
            0,
            "O_DIRECTORY must not become O_DIRECT"
        );
        for f in [0u32, g, shared | x86::O_NOFOLLOW | O_PATH, 0o37777777] {
            assert_eq!(
                aarch64_to_x86_64_open_flags(x86_64_to_aarch64_open_flags(f)),
                f
            );
        }
    }

    #[test]
    fn o_tmpfile_carries_its_directory_bit() {
        assert_eq!(x86::O_TMPFILE, 0o20200000);
        assert_eq!(aarch64::O_TMPFILE, 0o20040000);
        assert_eq!(
            x86_64_to_aarch64_open_flags(x86::O_TMPFILE | O_RDWR),
            aarch64::O_TMPFILE | O_RDWR
        );
    }

    #[test]
    fn mmap_flag_split() {
        use mmap::*;
        assert_eq!(
            split(MAP_PRIVATE | MAP_ANONYMOUS | MAP_32BIT),
            (MAP_PRIVATE | MAP_ANONYMOUS, Placement::Low2G)
        );
        assert_eq!(split(MAP_SHARED | MAP_FIXED).1, Placement::Fixed);
        assert_eq!(
            split(MAP_PRIVATE | MAP_FIXED_NOREPLACE | MAP_32BIT).1,
            Placement::Fixed
        );
        assert_eq!(split(MAP_PRIVATE | MAP_ABOVE4G).1, Placement::Above4G);
        assert_eq!(split(MAP_PRIVATE).1, Placement::Any);
    }

    #[test]
    fn host_prot_never_sets_exec() {
        use mmap::*;
        // Guest code is readable on the host (Armor fetches it), never
        // executable (Android refuses PROT_EXEC on noexec file mappings).
        assert_eq!(host_prot(PROT_EXEC), PROT_READ);
        assert_eq!(host_prot(PROT_READ | PROT_EXEC), PROT_READ);
        assert_eq!(
            host_prot(PROT_READ | PROT_WRITE | PROT_EXEC),
            PROT_READ | PROT_WRITE
        );
        assert_eq!(host_prot(PROT_WRITE | PROT_EXEC), PROT_READ | PROT_WRITE);
        assert_eq!(host_prot(PROT_READ), PROT_READ);
        assert_eq!(host_prot(PROT_WRITE), PROT_WRITE);
        assert_eq!(host_prot(0), 0);
        assert_eq!(host_prot(PROT_GROWSDOWN | PROT_READ | PROT_EXEC), PROT_READ);
        for g in 0..=0xffu32 {
            assert_eq!(host_prot(g) & PROT_EXEC, 0, "guest {g:#x}");
            assert_eq!(host_prot(g << 24) & PROT_EXEC, 0);
        }
    }
}
