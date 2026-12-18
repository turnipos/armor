//! `.armorcache` for ELF code (`ARMOR_LINUX_CACHE=DIR`, `docs/linux-elf.md`
//! §7.1), built only from `armor-runtime`'s public API: each private,
//! executable, non-writable file mapping (the program, `ld.so`, every
//! library's text) is registered as a "module" with `Cache::add_pe_hints`
//! and an identity derived from the file (device, inode, size, mtime,
//! offset, length) and its load address. The runtime keys its
//! `.armorcache` file on that identity and persists through
//! `Host::cache_read` / `cache_write_atomic` (`LinuxHost`). Any file
//! change, rebase or Armor rebuild misses cleanly.

use super::host::LinuxHost;
use armor_core::policy::AddrRange;
use armor_runtime::Cache;
use armor_runtime::hints::{ModuleHints, PeIdentity};

/// What identifies a mapped file's bytes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FileId {
    pub dev: u64,
    pub ino: u64,
    pub size: u64,
    pub mtime_ns: u64,
}

impl FileId {
    pub fn of_fd(fd: i32) -> Option<FileId> {
        // SAFETY: zeroed stat is valid; fstat fills it.
        let mut s: libc::stat = unsafe { core::mem::zeroed() };
        // SAFETY: writes our struct.
        if unsafe { libc::fstat(fd, &mut s) } != 0 {
            return None;
        }
        Some(FileId {
            dev: s.st_dev,
            ino: s.st_ino,
            size: s.st_size as u64,
            mtime_ns: (s.st_mtime as u64)
                .wrapping_mul(1_000_000_000)
                .wrapping_add(s.st_mtime_nsec as u64),
        })
    }
}

fn fnv(mut h: u64, v: u64) -> u64 {
    for b in v.to_le_bytes() {
        h ^= u64::from(b);
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    h
}

/// The runtime's module identity for `[base, base+len)` mapped from file
/// offset `off`. `header_hash` folds in a tag so ELF and PE keys never meet.
pub fn identity(f: FileId, off: u64, base: u64, len: u64) -> PeIdentity {
    let mut h = fnv(0xcbf2_9ce4_8422_2325, 0x454c_465f_4c4e_5831); // "ELF_LNX1"
    for v in [f.dev, f.ino, f.size, f.mtime_ns, off, len] {
        h = fnv(h, v);
    }
    PeIdentity {
        image_base: base,
        time_date_stamp: f.mtime_ns as u32,
        size_of_image: len as u32,
        checksum: f.ino as u32,
        header_hash: h,
    }
}

/// Register an immutable executable mapping with the disk cache.
pub fn register(cache: &Cache<LinuxHost>, f: FileId, off: u64, base: u64, len: u64) {
    cache.add_pe_hints(ModuleHints {
        base,
        end: base + len,
        identity: identity(f, off, base, len),
        exec_ranges: vec![AddrRange::new(base, base + len)],
        ..ModuleHints::default()
    });
}

/// Register a private file mapping the guest just made RX with `mprotect`
/// (Wine maps PE images RW, relocates, then protects each section). Its
/// bytes may differ from the file's (relocations, ELF text relocations,
/// anything written while it was writable), so the identity hashes the
/// bytes themselves, with the file and offset they came from: different
/// bytes never share a `.armorcache`. `false` when a page can't be read.
pub fn register_content(
    cache: &Cache<LinuxHost>,
    dev: (u32, u32),
    ino: u64,
    off: u64,
    base: u64,
    len: u64,
) -> bool {
    let mut h = fnv(0xcbf2_9ce4_8422_2325, 0x454c_465f_5258_3032); // "ELF_RX02"
    for v in [
        u64::from(dev.0) << 32 | u64::from(dev.1),
        ino,
        off,
        base,
        len,
    ] {
        h = fnv(h, v);
    }
    let mut buf = vec![0u8; 64 << 10];
    let mut at = 0;
    while at < len {
        let n = (len - at).min(buf.len() as u64) as usize;
        if super::mem::read(base + at, &mut buf[..n]).is_err() {
            return false;
        }
        h = fnv(h, u64::from(armor_runtime::crc32c::crc32c(&buf[..n])));
        at += n as u64;
    }
    cache.add_pe_hints(ModuleHints {
        base,
        end: base + len,
        identity: PeIdentity {
            image_base: base,
            time_date_stamp: h as u32,
            size_of_image: len as u32,
            checksum: ino as u32,
            header_hash: h,
        },
        exec_ranges: vec![AddrRange::new(base, base + len)],
        ..ModuleHints::default()
    });
    true
}
