//! NT path normalization for `.armorcache`, UTF-16 helpers, and small-bin
//! allocator size-class mapping.

use alloc::vec::Vec;

/// Power-of-two size classes (32 B..=16 KiB) of the DLL's allocator: each a free
/// list refilled from 64 KiB chunks of direct-syscall pages (no ntdll heap).
/// Allocations > 16 KiB get their own pages and are released directly on free.
pub const BIN_CLASSES: usize = 10;
pub const BIN_MIN_SHIFT: u32 = 5; // 32 B
pub const BIN_MAX_SIZE: usize = 1 << (BIN_MIN_SHIFT + BIN_CLASSES as u32 - 1); // 16 KiB

/// Map an allocation size to `(bin_index, rounded_alloc_size)` for the size
/// classes, or `None` for zero-sized / > 16 KiB allocations (their own pages).
#[inline(always)]
pub fn bin_class(size: usize) -> Option<(usize, usize)> {
    if size == 0 || size > BIN_MAX_SIZE {
        return None;
    }
    let pow = size.max(1 << BIN_MIN_SHIFT).next_power_of_two();
    let idx = (pow.trailing_zeros() - BIN_MIN_SHIFT) as usize;
    Some((idx, pow))
}

/// Cap on hot intrusive free-list entries for page-sized bins (4K: 16, 8K: 8,
/// 16K: 4 = 64 KiB hot per class) before excess freed blocks move to the
/// out-of-band cold ring and unpin physical pages via `MADV_DONTNEED`.
#[inline(always)]
pub const fn bin_hot_cap(size: usize) -> usize {
    match size {
        4096 => 16,
        8192 => 8,
        16384 => 4,
        _ => usize::MAX,
    }
}

pub fn env_is(v: &[u16], s: &str) -> bool {
    v.len() == s.len() && v.iter().zip(s.bytes()).all(|(&a, b)| a == b as u16)
}

pub fn push_ascii_u16(dst: &mut Vec<u16>, s: &str) {
    dst.extend(s.bytes().map(u16::from));
}

pub fn push_u64_u16(dst: &mut Vec<u16>, mut v: u64) {
    let mut tmp = [0u16; 20];
    let mut i = tmp.len();
    loop {
        i -= 1;
        tmp[i] = b'0' as u16 + (v % 10) as u16;
        v /= 10;
        if v == 0 {
            break;
        }
    }
    dst.extend_from_slice(&tmp[i..]);
}

/// Normalize a DOS (`C:\...`), Unix (`/tmp/...` -> `\??\Z:\tmp\...`), or NT
/// (`\??\...`) directory path into an NT object path with no trailing `\`.
pub fn to_nt_dir_path(raw: &[u16], suffix: Option<&str>) -> Option<Vec<u16>> {
    let mut end = raw.len();
    while end > 0
        && (raw[end - 1] == b'\\' as u16 || raw[end - 1] == b'/' as u16 || raw[end - 1] == 0)
    {
        end -= 1;
    }
    if end == 0 {
        return None;
    }
    let trimmed = &raw[..end];
    let mut out = Vec::with_capacity(trimmed.len() + 24);
    let starts_nt = trimmed.len() >= 4
        && trimmed[0] == b'\\' as u16
        && trimmed[1] == b'?' as u16
        && trimmed[2] == b'?' as u16
        && trimmed[3] == b'\\' as u16;
    if starts_nt {
        // Already an NT path.
    } else if trimmed[0] == b'/' as u16 || trimmed[0] == b'\\' as u16 {
        // Unix path inside Wine maps onto drive `Z:`.
        push_ascii_u16(&mut out, "\\??\\Z:");
    } else if trimmed.len() >= 2 && trimmed[1] == b':' as u16 {
        push_ascii_u16(&mut out, "\\??\\");
    } else {
        return None;
    }
    for &c in trimmed {
        out.push(if c == b'/' as u16 { b'\\' as u16 } else { c });
    }
    if let Some(suf) = suffix {
        if out.last() != Some(&(b'\\' as u16)) {
            out.push(b'\\' as u16);
        }
        push_ascii_u16(&mut out, suf);
    }
    while out.len() > 6 && out.last() == Some(&(b'\\' as u16)) {
        out.pop();
    }
    (out.len() >= 6 && out.len() <= 1024).then_some(out)
}

pub fn join_nt_path(nt_dir: &[u16], name: &str) -> Vec<u16> {
    let mut p = Vec::with_capacity(nt_dir.len() + 1 + name.len());
    p.extend_from_slice(nt_dir);
    p.push(b'\\' as u16);
    push_ascii_u16(&mut p, name);
    p
}

#[cfg(test)]
mod tests {
    use super::*;

    fn u16s(s: &str) -> Vec<u16> {
        s.encode_utf16().collect()
    }
    fn from_u16s(v: &[u16]) -> String {
        String::from_utf16(v).unwrap()
    }

    #[test]
    fn bin_class_covers_boundaries_and_rejects_out_of_range() {
        assert_eq!(BIN_MAX_SIZE, 16384);
        assert_eq!(bin_class(0), None);
        assert_eq!(bin_class(1), Some((0, 32)));
        assert_eq!(bin_class(32), Some((0, 32)));
        assert_eq!(bin_class(33), Some((1, 64)));
        assert_eq!(bin_class(64), Some((1, 64)));
        assert_eq!(bin_class(2049), Some((7, 4096)));
        assert_eq!(bin_class(4096), Some((7, 4096)));
        assert_eq!(bin_class(4097), Some((8, 8192)));
        assert_eq!(bin_class(8192), Some((8, 8192)));
        assert_eq!(bin_class(8193), Some((9, 16384)));
        assert_eq!(bin_class(16384), Some((9, 16384)));
        assert_eq!(bin_class(16385), None);
        assert_eq!(bin_class(65536), None);
        assert_eq!(bin_class(usize::MAX), None);
        assert_eq!(bin_hot_cap(2048), usize::MAX);
        assert_eq!(bin_hot_cap(4096), 16);
        assert_eq!(bin_hot_cap(8192), 8);
        assert_eq!(bin_hot_cap(16384), 4);
    }

    #[test]
    fn to_nt_dir_path_normalizes_dos_unix_and_nt_paths() {
        assert_eq!(
            from_u16s(
                &to_nt_dir_path(&u16s(r"C:\Users\me\AppData\Local\"), Some("ArmorCache")).unwrap()
            ),
            r"\??\C:\Users\me\AppData\Local\ArmorCache"
        );
        assert_eq!(
            from_u16s(&to_nt_dir_path(&u16s("/tmp/armor-cache///"), None).unwrap()),
            r"\??\Z:\tmp\armor-cache"
        );
        assert_eq!(
            from_u16s(&to_nt_dir_path(&u16s(r"\??\D:\cache\"), Some("sub")).unwrap()),
            r"\??\D:\cache\sub"
        );
        // Rejects empty, slash-only, relative, and over-long paths
        assert_eq!(to_nt_dir_path(&[], None), None);
        assert_eq!(to_nt_dir_path(&u16s("///"), None), None);
        assert_eq!(to_nt_dir_path(&u16s("relative/path"), None), None);
        let too_long = u16s(&format!("C:\\{}", "a".repeat(1025)));
        assert_eq!(to_nt_dir_path(&too_long, None), None);
    }

    #[test]
    fn join_and_u64_formatting() {
        let dir = to_nt_dir_path(&u16s("/cache"), None).unwrap();
        assert_eq!(
            from_u16s(&join_nt_path(&dir, "a.armorcache")),
            r"\??\Z:\cache\a.armorcache"
        );
        let mut num = Vec::new();
        push_u64_u16(&mut num, 0);
        assert_eq!(from_u16s(&num), "0");
        num.clear();
        push_u64_u16(&mut num, 1234567890);
        assert_eq!(from_u16s(&num), "1234567890");
        assert!(env_is(&u16s("armor"), "armor"));
        assert!(!env_is(&u16s("Armor"), "armor"));
    }
}
