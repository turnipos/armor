//! The guest's own memory map (`docs/linux-elf.md` §2.5): every mapping the
//! guest made or the loader made for it (ELF segments, interpreter, stack,
//! `[heap]`, `[vdso]`, guest `mmap`s), and nothing of Armor's (its static-PIE
//! image, code cache, heap, thread stacks). `/proc/self/maps` and
//! `/proc/<pid>/maps` are rendered from this table, so Wine, glibc's
//! `pthread_getattr_np` and anti-cheat scanners see an x86-64 process.
//!
//! Lines follow `fs/proc/task_mmu.c` `show_vma_header_prefix` /
//! `show_map_vma` byte for byte: `%08x-%08x perms %08x MM:mm inode `, then
//! the name padded to column 73.

use crate::abi::flags::mmap::{PROT_EXEC, PROT_READ, PROT_WRITE};
use std::collections::BTreeMap;

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Name {
    Anon,
    /// Guest path of the mapped file.
    File(String),
    Heap,
    Stack,
    Vdso,
}

/// One guest mapping, `[start, end)`, page-aligned.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Mapping {
    pub start: u64,
    pub end: u64,
    /// Guest `PROT_*`. The host never has `PROT_EXEC` on guest memory
    /// (`abi::flags::mmap::host_prot`): this is the only record of the
    /// guest's `x`.
    pub prot: u32,
    pub shared: bool,
    /// File offset of `start` (0 for anonymous mappings).
    pub offset: u64,
    /// `(major, minor)` of the file's device.
    pub dev: (u32, u32),
    pub inode: u64,
    pub name: Name,
}

impl Mapping {
    pub fn anon(start: u64, end: u64, prot: u32, name: Name) -> Mapping {
        Mapping {
            start,
            end,
            prot,
            shared: false,
            offset: 0,
            dev: (0, 0),
            inode: 0,
            name,
        }
    }

    fn is_file(&self) -> bool {
        matches!(self.name, Name::File(_))
    }

    /// The part of `self` in `[lo, hi)`, with the file offset moved along.
    fn slice(&self, lo: u64, hi: u64) -> Mapping {
        let lo = lo.max(self.start);
        let hi = hi.min(self.end);
        Mapping {
            start: lo,
            end: hi,
            offset: if self.is_file() {
                self.offset + (lo - self.start)
            } else {
                0
            },
            ..self.clone()
        }
    }

    /// Kernel `vma_merge` would join `next` onto `self`.
    fn joins(&self, next: &Mapping) -> bool {
        self.end == next.start
            && self.prot == next.prot
            && self.shared == next.shared
            && self.dev == next.dev
            && self.inode == next.inode
            && self.name == next.name
            && (!self.is_file() || self.offset + (self.end - self.start) == next.offset)
    }
}

/// Coalesce adjacent equal-value entries around `[lo_idx..hi_idx]`.
fn coalesce_around<T: Copy + PartialEq>(v: &mut Vec<(u64, u64, T)>, lo_idx: usize, hi_idx: usize) {
    if v.is_empty() {
        return;
    }
    let start = lo_idx.saturating_sub(1);
    let end = (hi_idx + 1).min(v.len());
    if start + 1 >= end {
        return;
    }
    let mut write = start;
    for read in (start + 1)..end {
        if v[write].1 == v[read].0 && v[write].2 == v[read].2 {
            v[write].1 = v[read].1;
        } else {
            write += 1;
            v[write] = v[read];
        }
    }
    let new_end = write + 1;
    if new_end < end {
        v.drain(new_end..end);
    }
}

/// In a sorted list of disjoint `(start, end, value)` ranges, set the value
/// of the parts of `[lo, hi)` that are covered (holes stay holes), splitting
/// ranges at the edges (`mprotect`, the runtime's SMC holds). `LinuxHost`
/// keeps its cached host map this way. Touches only the overlapping entries
/// and coalesces adjacent equal-value entries so SMC splits don't fragment it.
pub fn set_covered<T: Copy + PartialEq>(v: &mut Vec<(u64, u64, T)>, lo: u64, hi: u64, val: T) {
    if lo >= hi {
        return;
    }
    let i = v.partition_point(|r| r.1 <= lo);
    let j = v.partition_point(|r| r.0 < hi);
    if i >= j {
        return;
    }
    // Fast path: single entry already has `val`.
    if i + 1 == j && v[i].2 == val {
        return;
    }
    let mut repl = Vec::with_capacity(j - i + 2);
    for &(s, e, t) in &v[i..j] {
        if s < lo {
            repl.push((s, lo, t));
        }
        let seg = (s.max(lo), e.min(hi), val);
        match repl.last_mut() {
            Some(l) if l.1 == seg.0 && l.2 == seg.2 => l.1 = seg.1,
            _ => repl.push(seg),
        }
        if e > hi {
            repl.push((hi, e, t));
        }
    }
    let repl_len = repl.len();
    v.splice(i..j, repl);
    coalesce_around(v, i, i + repl_len);
}

/// In a sorted list of disjoint ranges, make `[lo, hi)` one range with
/// value `val` (`mmap`, holes filled) or a hole (`None`: `munmap`),
/// splitting the ranges it cuts. Touches only the overlapping entries.
pub fn set_range<T: Copy + PartialEq>(
    v: &mut Vec<(u64, u64, T)>,
    lo: u64,
    hi: u64,
    val: Option<T>,
) {
    if lo >= hi {
        return;
    }
    let i = v.partition_point(|r| r.1 <= lo);
    let j = v.partition_point(|r| r.0 < hi);
    let mut repl = Vec::with_capacity(3);
    if i < j && v[i].0 < lo {
        repl.push((v[i].0, lo, v[i].2));
    }
    if let Some(x) = val {
        repl.push((lo, hi, x));
    }
    if i < j && v[j - 1].1 > hi {
        repl.push((hi, v[j - 1].1, v[j - 1].2));
    }
    let repl_len = repl.len();
    v.splice(i..j, repl);
    coalesce_around(v, i, i + repl_len);
}

/// The range of a sorted, disjoint list containing `addr`.
pub fn lookup<T: Copy>(v: &[(u64, u64, T)], addr: u64) -> Option<(u64, u64, T)> {
    let i = v.partition_point(|r| r.1 <= addr);
    v.get(i).copied().filter(|r| r.0 <= addr)
}

/// Linux `dev_t` → `(major, minor)` (`MAJOR`/`MINOR` of the 64-bit encoding).
pub fn dev_split(dev: u64) -> (u32, u32) {
    let major = ((dev >> 8) & 0xfff) | ((dev >> 32) & !0xfff);
    let minor = (dev & 0xff) | ((dev >> 12) & !0xff);
    (major as u32, minor as u32)
}

#[derive(Clone, Debug, Default)]
pub struct Maps {
    m: BTreeMap<u64, Mapping>,
}

impl Maps {
    pub const fn new() -> Maps {
        Maps { m: BTreeMap::new() }
    }

    /// Code fetch's NX check: how many of the `max` bytes from `addr` lie in
    /// contiguous guest mappings with `PROT_EXEC` (0 when `addr`'s mapping
    /// has none: the guest's instruction fetch faults there, as on x86
    /// hardware). `None` when no guest mapping covers `addr`.
    pub fn exec_len(&self, addr: u64, max: u64) -> Option<u64> {
        let first = self.find(addr)?;
        let end = addr.saturating_add(max);
        let mut at = addr;
        let mut cur = Some(first);
        while let Some(v) = cur {
            if v.start > at || v.prot & PROT_EXEC == 0 {
                break;
            }
            at = v.end;
            if at >= end {
                return Some(max);
            }
            cur = self.m.get(&at);
        }
        Some(at - addr)
    }

    /// The guest `PROT_*` of the mapping covering `addr`.
    pub fn prot_at(&self, addr: u64) -> Option<(u64, u64, u32)> {
        self.find(addr).map(|v| (v.start, v.end, v.prot))
    }

    /// Remove `[lo, hi)`, splitting mappings that straddle it.
    pub fn unmap(&mut self, lo: u64, hi: u64) {
        let hit: Vec<u64> = self
            .m
            .range(..hi)
            .rev()
            .take_while(|(_, v)| v.end > lo)
            .map(|(&k, _)| k)
            .collect();
        for k in hit {
            let Some(v) = self.m.remove(&k) else { continue };
            if v.start < lo {
                let l = v.slice(v.start, lo);
                self.m.insert(l.start, l);
            }
            if v.end > hi {
                let r = v.slice(hi, v.end);
                self.m.insert(r.start, r);
            }
        }
    }

    /// Add a mapping, replacing whatever it overlaps (`MAP_FIXED`) and
    /// coalescing with adjacent mergeable mappings (`vma_merge`).
    pub fn map(&mut self, mut v: Mapping) {
        if v.start >= v.end {
            return;
        }
        self.unmap(v.start, v.end);
        // Merge with an immediately following neighbor if compatible.
        if let Some(next) = self.m.get(&v.end)
            && v.joins(next)
        {
            let next_end = next.end;
            self.m.remove(&v.end);
            v.end = next_end;
        }
        // Merge with an immediately preceding neighbor if compatible.
        if let Some((&prev_k, prev)) = self.m.range(..v.start).next_back()
            && prev.joins(&v)
            && let Some(p) = self.m.get_mut(&prev_k)
        {
            p.end = v.end;
            return;
        }
        self.m.insert(v.start, v);
    }

    /// `mprotect`: new protection on `[lo, hi)` where mapped.
    pub fn protect(&mut self, lo: u64, hi: u64, prot: u32) {
        let hit: Vec<Mapping> = self
            .m
            .range(..hi)
            .rev()
            .take_while(|(_, v)| v.end > lo)
            .map(|(_, v)| v.clone())
            .collect();
        for v in hit {
            let mut mid = v.slice(lo, hi);
            mid.prot = prot;
            self.map(mid);
        }
    }

    /// `mremap`: the mapping at `old` (length `olen`) now lives at `new`
    /// with length `nlen` (grown or shrunk; a grown file mapping keeps its
    /// offsets).
    pub fn remap(&mut self, old: u64, olen: u64, new: u64, nlen: u64) {
        let Some(first) = self.find(old).cloned() else {
            return;
        };
        self.unmap(old, old + olen);
        let mut v = first.slice(old, old + 1);
        v.start = new;
        v.end = new + nlen;
        self.map(v);
    }

    pub fn find(&self, addr: u64) -> Option<&Mapping> {
        self.m
            .range(..=addr)
            .next_back()
            .map(|(_, v)| v)
            .filter(|v| addr < v.end)
    }

    pub fn iter(&self) -> impl Iterator<Item = &Mapping> {
        self.m.values()
    }

    /// The mappings that overlap `[lo, hi)`, highest first.
    pub fn overlapping(&self, lo: u64, hi: u64) -> impl Iterator<Item = &Mapping> {
        self.m
            .range(..hi)
            .rev()
            .map(|(_, v)| v)
            .take_while(move |v| v.end > lo)
    }

    /// A private file mapping (what `/proc/self/maps` names by path).
    pub fn is_private_file(m: &Mapping) -> bool {
        m.is_file() && !m.shared
    }

    /// The kernel's view: adjacent compatible mappings merged.
    pub fn merged(&self) -> Vec<Mapping> {
        let mut out: Vec<Mapping> = Vec::new();
        for v in self.m.values() {
            match out.last_mut() {
                Some(l) if l.joins(v) => l.end = v.end,
                _ => out.push(v.clone()),
            }
        }
        out
    }

    /// `/proc/self/maps` text.
    pub fn render(&self) -> String {
        let mut s = String::new();
        for v in self.merged() {
            render_line(&mut s, &v);
        }
        s
    }
}

fn render_line(s: &mut String, v: &Mapping) {
    use std::fmt::Write;
    let start = s.len();
    let _ = write!(
        s,
        "{:08x}-{:08x} {}{}{}{} {:08x} {:02x}:{:02x} {} ",
        v.start,
        v.end,
        if v.prot & PROT_READ != 0 { 'r' } else { '-' },
        if v.prot & PROT_WRITE != 0 { 'w' } else { '-' },
        if v.prot & PROT_EXEC != 0 { 'x' } else { '-' },
        if v.shared { 's' } else { 'p' },
        v.offset,
        v.dev.0,
        v.dev.1,
        v.inode,
    );
    let name = match &v.name {
        Name::Anon => None,
        Name::File(p) => Some(p.as_str()),
        Name::Heap => Some("[heap]"),
        Name::Stack => Some("[stack]"),
        Name::Vdso => Some("[vdso]"),
    };
    if let Some(n) = name {
        // seq_setwidth(25 + 6 * sizeof(void *) - 1) then seq_pad(' ').
        let width = 72;
        let used = s.len() - start;
        for _ in used..width {
            s.push(' ');
        }
        s.push(' ');
        s.push_str(n);
    }
    s.push('\n');
}

#[cfg(test)]
mod tests {
    /// `set_range` and `set_covered` against a page-by-page model: 20 000
    /// random maps, unmaps and reprotects over 64 pages, the list staying
    /// sorted and disjoint with no empty entries.
    #[test]
    fn range_updates_match_a_page_model() {
        let mut v: Vec<(u64, u64, u8)> = Vec::new();
        let mut model = [None::<u8>; 64];
        let mut seed = 0x2545_f491_4f6c_dd1du64;
        let mut next = |n: u64| {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed % n
        };
        for _ in 0..20_000 {
            let a = next(64);
            let b = a + 1 + next(64 - a);
            let val = next(4) as u8;
            match next(3) {
                0 => {
                    set_range(&mut v, a << 12, b << 12, Some(val));
                    model[a as usize..b as usize].fill(Some(val));
                }
                1 => {
                    set_range(&mut v, a << 12, b << 12, None);
                    model[a as usize..b as usize].fill(None);
                }
                _ => {
                    set_covered(&mut v, a << 12, b << 12, val);
                    for m in &mut model[a as usize..b as usize] {
                        if m.is_some() {
                            *m = Some(val);
                        }
                    }
                }
            }
            assert!(v.iter().all(|r| r.0 < r.1), "{v:x?}");
            assert!(v.windows(2).all(|w| w[0].1 <= w[1].0), "{v:x?}");
            for (p, &m) in model.iter().enumerate() {
                assert_eq!(
                    lookup(&v, (p as u64) << 12).map(|r| r.2),
                    m,
                    "page {p}: {v:x?}"
                );
            }
        }
    }

    use super::*;

    const R: u32 = PROT_READ;
    const RW: u32 = PROT_READ | PROT_WRITE;
    const RX: u32 = PROT_READ | PROT_EXEC;

    fn file(start: u64, end: u64, prot: u32, off: u64) -> Mapping {
        Mapping {
            start,
            end,
            prot,
            shared: false,
            offset: off,
            dev: (8, 1),
            inode: 1835097,
            name: Name::File("/usr/bin/cat".into()),
        }
    }

    #[test]
    fn lines_match_the_kernel_byte_for_byte() {
        let mut m = Maps::new();
        m.map(file(0x55d5_c7a3_b000, 0x55d5_c7a3_d000, R, 0));
        m.map(Mapping::anon(
            0x7ffd_1000_0000,
            0x7ffd_1002_1000,
            RW,
            Name::Stack,
        ));
        m.map(Mapping::anon(
            0x7f00_0000_0000,
            0x7f00_0000_1000,
            RW,
            Name::Anon,
        ));
        m.map(Mapping::anon(0x1000, 0x2000, 0, Name::Anon));
        let text = m.render();
        let lines: Vec<&str> = text.lines().collect();
        assert_eq!(lines[0], "00001000-00002000 ---p 00000000 00:00 0 ");
        assert_eq!(
            lines[1],
            "55d5c7a3b000-55d5c7a3d000 r--p 00000000 08:01 1835097                    /usr/bin/cat"
        );
        assert_eq!(lines[2], "7f0000000000-7f0000001000 rw-p 00000000 00:00 0 ");
        assert_eq!(
            lines[3],
            "7ffd10000000-7ffd10021000 rw-p 00000000 00:00 0                          [stack]"
        );
        assert!(text.ends_with('\n'));
    }

    #[test]
    fn unmap_and_protect_split_and_keep_file_offsets() {
        let mut m = Maps::new();
        m.map(file(0x10000, 0x20000, RX, 0x3000));
        m.unmap(0x14000, 0x16000);
        m.protect(0x18000, 0x19000, R);
        let v: Vec<(u64, u64, u32, u64)> = m
            .iter()
            .map(|x| (x.start, x.end, x.prot, x.offset))
            .collect();
        assert_eq!(
            v,
            vec![
                (0x10000, 0x14000, RX, 0x3000),
                (0x16000, 0x18000, RX, 0x9000),
                (0x18000, 0x19000, R, 0xb000),
                (0x19000, 0x20000, RX, 0xc000),
            ]
        );
        // Protecting back merges in the rendered view (offsets contiguous).
        m.protect(0x18000, 0x19000, RX);
        let merged = m.merged();
        assert_eq!(merged.len(), 2);
        assert_eq!(
            (merged[1].start, merged[1].end, merged[1].offset),
            (0x16000, 0x20000, 0x9000)
        );
    }

    #[test]
    fn fixed_maps_replace_and_anon_neighbours_merge() {
        let mut m = Maps::new();
        m.map(Mapping::anon(0x1000, 0x5000, RW, Name::Anon));
        m.map(Mapping::anon(0x2000, 0x3000, R, Name::Anon)); // MAP_FIXED over the middle
        assert_eq!(m.iter().count(), 3);
        m.map(Mapping::anon(0x2000, 0x3000, RW, Name::Anon));
        assert_eq!(m.merged().len(), 1);
        assert_eq!(m.iter().count(), 1);
        assert_eq!(
            m.find(0x4fff).map(|v| (v.start, v.end)),
            Some((0x1000, 0x5000))
        );
        assert!(m.find(0x5000).is_none());
    }

    #[test]
    fn mremap_moves_and_grows() {
        let mut m = Maps::new();
        m.map(file(0x10000, 0x12000, R, 0x1000));
        m.remap(0x10000, 0x2000, 0x40000, 0x4000);
        assert!(m.find(0x10000).is_none());
        let v = m.find(0x43fff).unwrap();
        assert_eq!((v.start, v.end, v.offset), (0x40000, 0x44000, 0x1000));
    }

    #[test]
    fn covered_ranges_split_and_lookup() {
        let mut v = vec![(0x1000u64, 0x4000u64, 'a'), (0x6000, 0x8000, 'b')];
        set_covered(&mut v, 0x2000, 0x7000, 'z');
        assert_eq!(
            v,
            vec![
                (0x1000, 0x2000, 'a'),
                (0x2000, 0x4000, 'z'),
                (0x6000, 0x7000, 'z'),
                (0x7000, 0x8000, 'b')
            ]
        );
        assert_eq!(lookup(&v, 0x2fff), Some((0x2000, 0x4000, 'z')));
        assert_eq!(lookup(&v, 0x5000), None, "holes stay holes");
        assert_eq!(lookup(&v, 0x7000), Some((0x7000, 0x8000, 'b')));
        assert_eq!(lookup(&v, 0x8000), None);
        assert_eq!(lookup(&v, 0), None);
    }

    #[test]
    fn exec_len_stops_at_the_first_non_exec_byte() {
        let mut m = Maps::new();
        m.map(file(0x10000, 0x12000, RX, 0));
        m.map(Mapping::anon(0x12000, 0x13000, RX, Name::Anon));
        m.map(Mapping::anon(0x13000, 0x14000, RW, Name::Anon));
        m.map(Mapping::anon(0x20000, 0x21000, RX, Name::Anon));
        assert_eq!(m.exec_len(0x10ff0, 0x10), Some(0x10));
        // Runs across adjacent executable mappings, stops at rw-.
        assert_eq!(m.exec_len(0x11ff0, 0x4000), Some(0x13000 - 0x11ff0));
        assert_eq!(m.exec_len(0x13000, 16), Some(0), "rw- is NX");
        // A hole ends the run too.
        assert_eq!(m.exec_len(0x20ff8, 16), Some(8));
        assert_eq!(m.exec_len(0x30000, 16), None, "unmapped: not ours");
        m.protect(0x10000, 0x11000, R);
        assert_eq!(m.exec_len(0x10000, 16), Some(0));
        assert_eq!(m.prot_at(0x11000), Some((0x11000, 0x12000, RX)));
    }

    #[test]
    fn dev_numbers() {
        assert_eq!(dev_split(0x801), (8, 1));
        assert_eq!(dev_split(0xfd00), (0xfd, 0));
        // A large minor in the 64-bit encoding.
        assert_eq!(dev_split((0x12 << 8) | 0x34 | (0x5 << 20)), (0x12, 0x534));
    }
}
