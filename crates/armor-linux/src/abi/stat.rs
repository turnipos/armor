//! Structs whose layout differs between x86 and aarch64 Linux.
//!
//! | struct | x86-64 | aarch64 | i386 |
//! |---|---|---|---|
//! | `struct stat` (`fstat`, `newfstatat`) | 144 B, `st_nlink` u64 @16 | 128 B, `st_mode` @16, `st_nlink` u32 @20 | `stat64` 96 B, packed(4) |
//! | `struct epoll_event` | 12 B, `__attribute__((packed))`, `data` @4 | 16 B, `data` @8 | 12 B |
//! | `struct flock` | 32 B | 32 B (same) | `flock64` 24 B, packed(4) |
//! | `struct statx`, `struct statfs`, `struct timespec`, `struct rlimit64` | same on both 64-bit ABIs | | differ (5d) |
//!
//! Sources: `arch/x86/include/uapi/asm/stat.h`, `include/uapi/asm-generic/stat.h`,
//! `include/uapi/linux/eventpoll.h` (`EPOLL_PACKED` is x86-64 only),
//! `include/uapi/asm-generic/fcntl.h`.

/// x86-64 `struct stat` (`arch/x86/include/uapi/asm/stat.h`, 144 bytes).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct X86_64Stat {
    pub st_dev: u64,
    pub st_ino: u64,
    pub st_nlink: u64,
    pub st_mode: u32,
    pub st_uid: u32,
    pub st_gid: u32,
    pub __pad0: u32,
    pub st_rdev: u64,
    pub st_size: i64,
    pub st_blksize: i64,
    pub st_blocks: i64,
    pub st_atime: i64,
    pub st_atime_nsec: u64,
    pub st_mtime: i64,
    pub st_mtime_nsec: u64,
    pub st_ctime: i64,
    pub st_ctime_nsec: u64,
    pub __unused: [i64; 3],
}

/// aarch64 `struct stat` (`asm-generic/stat.h`, 128 bytes).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Aarch64Stat {
    pub st_dev: u64,
    pub st_ino: u64,
    pub st_mode: u32,
    pub st_nlink: u32,
    pub st_uid: u32,
    pub st_gid: u32,
    pub st_rdev: u64,
    pub __pad1: u64,
    pub st_size: i64,
    pub st_blksize: i32,
    pub __pad2: i32,
    pub st_blocks: i64,
    pub st_atime: i64,
    pub st_atime_nsec: u64,
    pub st_mtime: i64,
    pub st_mtime_nsec: u64,
    pub st_ctime: i64,
    pub st_ctime_nsec: u64,
    pub __unused4: u32,
    pub __unused5: u32,
}

/// i386 `struct stat64` (`arch/x86/include/uapi/asm/stat.h`, 96 bytes;
/// i386 aligns `u64` to 4).
#[repr(C, packed(4))]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct I386Stat64 {
    pub st_dev: u64,
    pub __pad0: [u8; 4],
    pub __st_ino: u32,
    pub st_mode: u32,
    pub st_nlink: u32,
    pub st_uid: u32,
    pub st_gid: u32,
    pub st_rdev: u64,
    pub __pad3: [u8; 4],
    pub st_size: i64,
    pub st_blksize: u32,
    pub st_blocks: u64,
    pub st_atime: u32,
    pub st_atime_nsec: u32,
    pub st_mtime: u32,
    pub st_mtime_nsec: u32,
    pub st_ctime: u32,
    pub st_ctime_nsec: u32,
    pub st_ino: u64,
}

fn rd<const N: usize>(b: &[u8], o: usize) -> [u8; N] {
    let mut a = [0u8; N];
    a.copy_from_slice(&b[o..o + N]);
    a
}

impl Aarch64Stat {
    pub const SIZE: usize = 128;

    /// Decode the bytes the host kernel wrote.
    pub fn from_bytes(b: &[u8; Self::SIZE]) -> Aarch64Stat {
        let u64_ = |o| u64::from_le_bytes(rd(b, o));
        let u32_ = |o| u32::from_le_bytes(rd(b, o));
        Aarch64Stat {
            st_dev: u64_(0),
            st_ino: u64_(8),
            st_mode: u32_(16),
            st_nlink: u32_(20),
            st_uid: u32_(24),
            st_gid: u32_(28),
            st_rdev: u64_(32),
            __pad1: u64_(40),
            st_size: u64_(48) as i64,
            st_blksize: u32_(56) as i32,
            __pad2: u32_(60) as i32,
            st_blocks: u64_(64) as i64,
            st_atime: u64_(72) as i64,
            st_atime_nsec: u64_(80),
            st_mtime: u64_(88) as i64,
            st_mtime_nsec: u64_(96),
            st_ctime: u64_(104) as i64,
            st_ctime_nsec: u64_(112),
            __unused4: u32_(120),
            __unused5: u32_(124),
        }
    }
}

/// Field-by-field conversion (`fstat`, `stat`, `lstat`, `newfstatat`).
pub fn aarch64_stat_to_x86_64_stat(h: &Aarch64Stat) -> X86_64Stat {
    X86_64Stat {
        st_dev: h.st_dev,
        st_ino: h.st_ino,
        st_nlink: u64::from(h.st_nlink),
        st_mode: h.st_mode,
        st_uid: h.st_uid,
        st_gid: h.st_gid,
        __pad0: 0,
        st_rdev: h.st_rdev,
        st_size: h.st_size,
        st_blksize: i64::from(h.st_blksize),
        st_blocks: h.st_blocks,
        st_atime: h.st_atime,
        st_atime_nsec: h.st_atime_nsec,
        st_mtime: h.st_mtime,
        st_mtime_nsec: h.st_mtime_nsec,
        st_ctime: h.st_ctime,
        st_ctime_nsec: h.st_ctime_nsec,
        __unused: [0; 3],
    }
}

impl X86_64Stat {
    pub const SIZE: usize = 144;

    /// The bytes the guest reads (little-endian, padding zeroed).
    pub fn to_bytes(&self) -> [u8; Self::SIZE] {
        let mut b = [0u8; Self::SIZE];
        let mut put = |o: usize, v: &[u8]| b[o..o + v.len()].copy_from_slice(v);
        put(0, &self.st_dev.to_le_bytes());
        put(8, &self.st_ino.to_le_bytes());
        put(16, &self.st_nlink.to_le_bytes());
        put(24, &self.st_mode.to_le_bytes());
        put(28, &self.st_uid.to_le_bytes());
        put(32, &self.st_gid.to_le_bytes());
        put(40, &self.st_rdev.to_le_bytes());
        put(48, &self.st_size.to_le_bytes());
        put(56, &self.st_blksize.to_le_bytes());
        put(64, &self.st_blocks.to_le_bytes());
        put(72, &self.st_atime.to_le_bytes());
        put(80, &self.st_atime_nsec.to_le_bytes());
        put(88, &self.st_mtime.to_le_bytes());
        put(96, &self.st_mtime_nsec.to_le_bytes());
        put(104, &self.st_ctime.to_le_bytes());
        put(112, &self.st_ctime_nsec.to_le_bytes());
        b
    }
}

/// `ERANGE`-free narrowing to i386 `stat64` (5d; the kernel's
/// `cp_new_stat64` truncates times and `st_blksize` the same way).
pub fn aarch64_stat_to_i386_stat64(h: &Aarch64Stat) -> I386Stat64 {
    I386Stat64 {
        st_dev: h.st_dev,
        __pad0: [0; 4],
        __st_ino: h.st_ino as u32,
        st_mode: h.st_mode,
        st_nlink: h.st_nlink,
        st_uid: h.st_uid,
        st_gid: h.st_gid,
        st_rdev: h.st_rdev,
        __pad3: [0; 4],
        st_size: h.st_size,
        st_blksize: h.st_blksize as u32,
        st_blocks: h.st_blocks as u64,
        st_atime: h.st_atime as u32,
        st_atime_nsec: h.st_atime_nsec as u32,
        st_mtime: h.st_mtime as u32,
        st_mtime_nsec: h.st_mtime_nsec as u32,
        st_ctime: h.st_ctime as u32,
        st_ctime_nsec: h.st_ctime_nsec as u32,
        st_ino: h.st_ino,
    }
}

impl I386Stat64 {
    pub const SIZE: usize = 96;

    /// The bytes an i386 guest reads (little-endian, padding zeroed).
    pub fn to_bytes(&self) -> [u8; Self::SIZE] {
        let mut b = [0u8; Self::SIZE];
        let mut put = |o: usize, v: &[u8]| b[o..o + v.len()].copy_from_slice(v);
        put(0, &{ self.st_dev }.to_le_bytes());
        put(12, &{ self.__st_ino }.to_le_bytes());
        put(16, &{ self.st_mode }.to_le_bytes());
        put(20, &{ self.st_nlink }.to_le_bytes());
        put(24, &{ self.st_uid }.to_le_bytes());
        put(28, &{ self.st_gid }.to_le_bytes());
        put(32, &{ self.st_rdev }.to_le_bytes());
        put(44, &{ self.st_size }.to_le_bytes());
        put(52, &{ self.st_blksize }.to_le_bytes());
        put(56, &{ self.st_blocks }.to_le_bytes());
        put(64, &{ self.st_atime }.to_le_bytes());
        put(68, &{ self.st_atime_nsec }.to_le_bytes());
        put(72, &{ self.st_mtime }.to_le_bytes());
        put(76, &{ self.st_mtime_nsec }.to_le_bytes());
        put(80, &{ self.st_ctime }.to_le_bytes());
        put(84, &{ self.st_ctime_nsec }.to_le_bytes());
        put(88, &{ self.st_ino }.to_le_bytes());
        b
    }
}

/// x86-64 `struct epoll_event` (packed, 12 bytes).
#[repr(C, packed)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct EpollEventX86_64 {
    pub events: u32,
    pub data: u64,
}

/// aarch64 `struct epoll_event` (natural alignment, 16 bytes).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct EpollEventAarch64 {
    pub events: u32,
    pub __pad: u32,
    pub data: u64,
}

impl EpollEventX86_64 {
    pub const SIZE: usize = 12;

    pub fn from_bytes(b: &[u8]) -> EpollEventX86_64 {
        EpollEventX86_64 {
            events: u32::from_le_bytes(rd(b, 0)),
            data: u64::from_le_bytes(rd(b, 4)),
        }
    }

    pub fn to_bytes(self) -> [u8; Self::SIZE] {
        let mut b = [0u8; Self::SIZE];
        b[..4].copy_from_slice(&{ self.events }.to_le_bytes());
        b[4..].copy_from_slice(&{ self.data }.to_le_bytes());
        b
    }
}

impl From<EpollEventX86_64> for EpollEventAarch64 {
    fn from(e: EpollEventX86_64) -> Self {
        EpollEventAarch64 {
            events: e.events,
            __pad: 0,
            data: e.data,
        }
    }
}

impl From<EpollEventAarch64> for EpollEventX86_64 {
    fn from(e: EpollEventAarch64) -> Self {
        EpollEventX86_64 {
            events: e.events,
            data: e.data,
        }
    }
}

/// `epoll_wait` results: host 16-byte events to a guest 12-byte array.
pub fn epoll_events_to_x86_64(host: &[EpollEventAarch64], out: &mut [u8]) {
    for (e, o) in host
        .iter()
        .zip(out.as_chunks_mut::<{ EpollEventX86_64::SIZE }>().0)
    {
        o.copy_from_slice(&EpollEventX86_64::from(*e).to_bytes());
    }
}

/// `struct flock` on 64-bit x86 and aarch64 alike (32 bytes; `F_GETLK`=5,
/// `F_SETLK`=6, `F_SETLKW`=7 on both). Passed through untouched.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Flock {
    pub l_type: i16,
    pub l_whence: i16,
    pub l_start: i64,
    pub l_len: i64,
    pub l_pid: i32,
}

/// i386 `struct flock64` (24 bytes, i386 alignment), for `fcntl64` (5d).
#[repr(C, packed(4))]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct I386Flock64 {
    pub l_type: i16,
    pub l_whence: i16,
    pub l_start: i64,
    pub l_len: i64,
    pub l_pid: i32,
}

/// `struct statfs` (`statfs`, `fstatfs`): 120 bytes, the same fields at
/// the same offsets on x86-64 and aarch64 (`__statfs_word` = `long`), so
/// both calls pass through.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Statfs {
    pub f_type: i64,
    pub f_bsize: i64,
    pub f_blocks: u64,
    pub f_bfree: u64,
    pub f_bavail: u64,
    pub f_files: u64,
    pub f_ffree: u64,
    pub f_fsid: [i32; 2],
    pub f_namelen: i64,
    pub f_frsize: i64,
    pub f_flags: i64,
    pub f_spare: [i64; 4],
}

/// `struct msghdr` (`sendmsg`, `recvmsg`): 56 bytes on both 64-bit ABIs.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Msghdr {
    pub msg_name: u64,
    pub msg_namelen: u32,
    pub __pad1: u32,
    pub msg_iov: u64,
    pub msg_iovlen: u64,
    pub msg_control: u64,
    pub msg_controllen: u64,
    pub msg_flags: i32,
    pub __pad2: i32,
}

/// `struct cmsghdr`: `size_t cmsg_len; int cmsg_level; int cmsg_type;`
/// 16 bytes, data at 16, `CMSG_ALIGN` to 8 on both 64-bit ABIs, so
/// `SCM_RIGHTS`/`SCM_CREDENTIALS` control messages pass through unchanged
/// (i386's 12-byte header with 4-byte alignment is 5d's problem).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Cmsghdr {
    pub cmsg_len: u64,
    pub cmsg_level: i32,
    pub cmsg_type: i32,
}

/// `CMSG_ALIGN` on x86-64 (and aarch64).
pub const fn cmsg_align(len: u64) -> u64 {
    (len + 7) & !7
}

pub const SOL_SOCKET: i32 = 1;
pub const SCM_RIGHTS: i32 = 1;
pub const SCM_CREDENTIALS: i32 = 2;

#[cfg(test)]
mod tests {
    use super::*;
    use core::mem::{offset_of, size_of};

    #[test]
    fn x86_64_stat_layout() {
        assert_eq!(size_of::<X86_64Stat>(), 144);
        assert_eq!(offset_of!(X86_64Stat, st_ino), 8);
        assert_eq!(offset_of!(X86_64Stat, st_nlink), 16);
        assert_eq!(offset_of!(X86_64Stat, st_mode), 24);
        assert_eq!(offset_of!(X86_64Stat, st_uid), 28);
        assert_eq!(offset_of!(X86_64Stat, st_gid), 32);
        assert_eq!(offset_of!(X86_64Stat, st_rdev), 40);
        assert_eq!(offset_of!(X86_64Stat, st_size), 48);
        assert_eq!(offset_of!(X86_64Stat, st_blksize), 56);
        assert_eq!(offset_of!(X86_64Stat, st_blocks), 64);
        assert_eq!(offset_of!(X86_64Stat, st_atime), 72);
        assert_eq!(offset_of!(X86_64Stat, st_mtime), 88);
        assert_eq!(offset_of!(X86_64Stat, st_ctime), 104);
        assert_eq!(offset_of!(X86_64Stat, st_ctime_nsec), 112);
        assert_eq!(offset_of!(X86_64Stat, __unused), 120);
    }

    #[test]
    fn aarch64_stat_layout() {
        assert_eq!(size_of::<Aarch64Stat>(), 128);
        assert_eq!(offset_of!(Aarch64Stat, st_mode), 16);
        assert_eq!(offset_of!(Aarch64Stat, st_nlink), 20);
        assert_eq!(offset_of!(Aarch64Stat, st_uid), 24);
        assert_eq!(offset_of!(Aarch64Stat, st_gid), 28);
        assert_eq!(offset_of!(Aarch64Stat, st_rdev), 32);
        assert_eq!(offset_of!(Aarch64Stat, st_size), 48);
        assert_eq!(offset_of!(Aarch64Stat, st_blksize), 56);
        assert_eq!(offset_of!(Aarch64Stat, st_blocks), 64);
        assert_eq!(offset_of!(Aarch64Stat, st_atime), 72);
        assert_eq!(offset_of!(Aarch64Stat, st_ctime_nsec), 112);
        assert_eq!(offset_of!(Aarch64Stat, __unused4), 120);
    }

    #[cfg(all(target_os = "linux", target_arch = "aarch64"))]
    #[test]
    fn aarch64_stat_matches_host_libc() {
        assert_eq!(size_of::<libc::stat>(), size_of::<Aarch64Stat>());
        assert_eq!(offset_of!(libc::stat, st_nlink), 20);
        assert_eq!(size_of::<libc::epoll_event>(), 16);
    }

    #[test]
    fn i386_stat64_layout() {
        assert_eq!(size_of::<I386Stat64>(), 96);
        assert_eq!(offset_of!(I386Stat64, __st_ino), 12);
        assert_eq!(offset_of!(I386Stat64, st_mode), 16);
        assert_eq!(offset_of!(I386Stat64, st_rdev), 32);
        assert_eq!(offset_of!(I386Stat64, st_size), 44);
        assert_eq!(offset_of!(I386Stat64, st_blksize), 52);
        assert_eq!(offset_of!(I386Stat64, st_blocks), 56);
        assert_eq!(offset_of!(I386Stat64, st_atime), 64);
        assert_eq!(offset_of!(I386Stat64, st_ino), 88);
    }

    #[test]
    fn stat_conversion_moves_every_field() {
        let mut raw = [0u8; 128];
        let mut put = |o: usize, v: &[u8]| raw[o..o + v.len()].copy_from_slice(v);
        put(0, &0x801u64.to_le_bytes()); // dev
        put(8, &1234u64.to_le_bytes()); // ino
        put(16, &0o100644u32.to_le_bytes()); // mode
        put(20, &3u32.to_le_bytes()); // nlink
        put(24, &1000u32.to_le_bytes()); // uid
        put(28, &1001u32.to_le_bytes()); // gid
        put(48, &5_000_000_000i64.to_le_bytes()); // size > 4 GiB
        put(56, &4096i32.to_le_bytes()); // blksize
        put(64, &16i64.to_le_bytes()); // blocks
        put(72, &1_700_000_000i64.to_le_bytes());
        put(80, &999u64.to_le_bytes());
        put(104, &1_700_000_002i64.to_le_bytes());
        let h = Aarch64Stat::from_bytes(&raw);
        assert_eq!(h.st_nlink, 3);
        let g = aarch64_stat_to_x86_64_stat(&h);
        let b = g.to_bytes();
        let u64_at = |o: usize| u64::from_le_bytes(rd(&b, o));
        let u32_at = |o: usize| u32::from_le_bytes(rd(&b, o));
        assert_eq!(u64_at(0), 0x801);
        assert_eq!(u64_at(8), 1234);
        assert_eq!(u64_at(16), 3); // st_nlink is 64-bit at 16 on x86-64
        assert_eq!(u32_at(24), 0o100644);
        assert_eq!(u32_at(28), 1000);
        assert_eq!(u32_at(32), 1001);
        assert_eq!(u64_at(48), 5_000_000_000);
        assert_eq!(u64_at(56), 4096);
        assert_eq!(u64_at(64), 16);
        assert_eq!(u64_at(72), 1_700_000_000);
        assert_eq!(u64_at(80), 999);
        assert_eq!(u64_at(104), 1_700_000_002);
        assert!(b[120..].iter().all(|&x| x == 0));
        let s32 = aarch64_stat_to_i386_stat64(&h);
        assert_eq!({ s32.st_ino }, 1234);
        assert_eq!({ s32.st_size }, 5_000_000_000);
        let b = s32.to_bytes();
        let u32_at = |o: usize| u32::from_le_bytes(rd(&b, o));
        assert_eq!(u32_at(12), 1234, "__st_ino");
        assert_eq!(u32_at(16), 0o100644);
        assert_eq!(u32_at(20), 3);
        assert_eq!(
            u64::from_le_bytes(rd(&b, 44)),
            5_000_000_000,
            "st_size at 44"
        );
        assert_eq!(u32_at(52), 4096);
        assert_eq!(u64::from_le_bytes(rd(&b, 56)), 16);
        assert_eq!(u32_at(64), 1_700_000_000);
        assert_eq!(u64::from_le_bytes(rd(&b, 88)), 1234, "st_ino at 88");
    }

    #[test]
    fn epoll_event_is_12_bytes_packed_on_x86_64() {
        assert_eq!(size_of::<EpollEventX86_64>(), 12);
        assert_eq!(offset_of!(EpollEventX86_64, data), 4);
        assert_eq!(size_of::<EpollEventAarch64>(), 16);
        assert_eq!(offset_of!(EpollEventAarch64, data), 8);
        let g = EpollEventX86_64 {
            events: 0x8000_0001,
            data: 0x1122_3344_5566_7788,
        };
        let b = g.to_bytes();
        assert_eq!(&b[..4], &0x8000_0001u32.to_le_bytes());
        assert_eq!(&b[4..], &0x1122_3344_5566_7788u64.to_le_bytes());
        assert_eq!(EpollEventX86_64::from_bytes(&b), g);
        let h = EpollEventAarch64::from(g);
        assert_eq!(h.data, 0x1122_3344_5566_7788);
        let mut out = [0u8; 24];
        epoll_events_to_x86_64(&[h, h], &mut out);
        assert_eq!(&out[12..], &b);
    }

    #[test]
    fn statfs_msghdr_cmsghdr_layouts() {
        assert_eq!(size_of::<Statfs>(), 120);
        assert_eq!(offset_of!(Statfs, f_ffree), 48);
        assert_eq!(offset_of!(Statfs, f_fsid), 56);
        assert_eq!(offset_of!(Statfs, f_namelen), 64);
        assert_eq!(offset_of!(Statfs, f_flags), 80);
        assert_eq!(size_of::<Msghdr>(), 56);
        assert_eq!(offset_of!(Msghdr, msg_iov), 16);
        assert_eq!(offset_of!(Msghdr, msg_control), 32);
        assert_eq!(offset_of!(Msghdr, msg_controllen), 40);
        assert_eq!(offset_of!(Msghdr, msg_flags), 48);
        assert_eq!(size_of::<Cmsghdr>(), 16);
        // CMSG_LEN / CMSG_SPACE for one fd (SCM_RIGHTS): 20 and 24.
        assert_eq!(size_of::<Cmsghdr>() as u64 + 4, 20);
        assert_eq!(cmsg_align(16) + cmsg_align(4), 24);
    }

    #[cfg(all(target_os = "linux", target_arch = "aarch64"))]
    #[test]
    fn host_abi_matches_for_passthrough_structs() {
        assert_eq!(size_of::<libc::statfs>(), size_of::<Statfs>());
        assert_eq!(size_of::<libc::msghdr>(), size_of::<Msghdr>());
        assert_eq!(size_of::<libc::cmsghdr>(), size_of::<Cmsghdr>());
    }

    #[test]
    fn flock_layouts() {
        assert_eq!(size_of::<Flock>(), 32);
        assert_eq!(offset_of!(Flock, l_start), 8);
        assert_eq!(offset_of!(Flock, l_len), 16);
        assert_eq!(offset_of!(Flock, l_pid), 24);
        assert_eq!(size_of::<I386Flock64>(), 24);
        assert_eq!(offset_of!(I386Flock64, l_start), 4);
        assert_eq!(offset_of!(I386Flock64, l_pid), 20);
    }
}
