//! Guest address-space bookkeeping. The host kernel hands out non-fixed
//! mappings top-down from near 2^48, above any x86-64 address, so every
//! guest `mmap`/`mremap` without `MAP_FIXED` picks its range here and then
//! maps it with `MAP_FIXED_NOREPLACE` (`docs/linux-elf.md` §2.3). Ranges the
//! host already owns come back `EEXIST`; the caller [`Vma::reserve`]s them
//! and asks again.

use crate::layout::{PAGE, page_up};
use std::collections::BTreeMap;

/// Used ranges `start -> end` (half-open, page-aligned, non-overlapping)
/// inside the window `[lo, hi)`.
#[derive(Clone, Debug, Default)]
pub struct Vma {
    used: BTreeMap<u64, u64>,
}

impl Vma {
    pub fn new() -> Vma {
        Vma::default()
    }

    /// Whether `[start, start+len)` touches no used range.
    pub fn is_free(&self, start: u64, len: u64) -> bool {
        let Some(end) = start.checked_add(len) else {
            return false;
        };
        // The last range starting before `end` is the only one that can overlap.
        match self.used.range(..end).next_back() {
            Some((_, &e)) => e <= start,
            None => true,
        }
    }

    /// Mark `[start, start+len)` used (rounded out to pages), merging with
    /// whatever it overlaps (a `MAP_FIXED` over existing mappings).
    pub fn reserve(&mut self, start: u64, len: u64) {
        let mut s = start & !(PAGE - 1);
        let mut e = page_up(start.saturating_add(len));
        let overlapping: Vec<(u64, u64)> = self
            .used
            .range(..=e)
            .rev()
            .take_while(|&(_, &ue)| ue >= s)
            .map(|(&us, &ue)| (us, ue))
            .collect();
        for (us, ue) in overlapping {
            self.used.remove(&us);
            s = s.min(us);
            e = e.max(ue);
        }
        self.used.insert(s, e);
    }

    /// Forget `[start, start+len)` (`munmap`), splitting ranges it cuts.
    pub fn release(&mut self, start: u64, len: u64) {
        let s = start & !(PAGE - 1);
        let e = page_up(start.saturating_add(len));
        let cut: Vec<(u64, u64)> = self
            .used
            .range(..e)
            .rev()
            .take_while(|&(_, &ue)| ue > s)
            .map(|(&us, &ue)| (us, ue))
            .collect();
        for (us, ue) in cut {
            self.used.remove(&us);
            if us < s {
                self.used.insert(us, s);
            }
            if e < ue {
                self.used.insert(e, ue);
            }
        }
    }

    /// Highest free `len`-byte range in `[lo, hi)` aligned to `align` (a power
    /// of two, at least a page), without reserving it.
    pub fn find_top_down(&self, lo: u64, hi: u64, len: u64, align: u64) -> Option<u64> {
        let len = page_up(len.max(1));
        let align = align.max(PAGE);
        debug_assert!(align.is_power_of_two());
        let fit = |gap_lo: u64, gap_end: u64| {
            let cand = gap_end.checked_sub(len)? & !(align - 1);
            (cand >= gap_lo).then_some(cand)
        };
        let mut gap_end = hi;
        // Walk used ranges downward; each bounds the gap above it from below.
        for (&us, &ue) in self.used.range(..hi).rev() {
            if let Some(c) = fit(ue.max(lo), gap_end) {
                return Some(c);
            }
            gap_end = gap_end.min(us);
            if gap_end <= lo {
                return None;
            }
        }
        fit(lo, gap_end)
    }

    /// [`Vma::find_top_down`] and reserve it.
    pub fn alloc_top_down(&mut self, lo: u64, hi: u64, len: u64, align: u64) -> Option<u64> {
        let a = self.find_top_down(lo, hi, len, align)?;
        self.reserve(a, len);
        Some(a)
    }

    /// Bytes in use (tests, `--strace` summaries).
    pub fn used_bytes(&self) -> u64 {
        self.used.iter().map(|(s, e)| e - s).sum()
    }

    pub fn ranges(&self) -> impl Iterator<Item = (u64, u64)> + '_ {
        self.used.iter().map(|(&s, &e)| (s, e))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn top_down_fills_from_the_top() {
        let mut v = Vma::new();
        let a = v.alloc_top_down(0x10000, 0x100000, 0x3000, PAGE).unwrap();
        assert_eq!(a, 0x100000 - 0x3000);
        let b = v.alloc_top_down(0x10000, 0x100000, 0x1000, PAGE).unwrap();
        assert_eq!(b, a - 0x1000);
        assert_eq!(v.ranges().collect::<Vec<_>>(), vec![(b, 0x100000)]);
    }

    #[test]
    fn release_splits_and_holes_are_reused() {
        let mut v = Vma::new();
        v.reserve(0x10000, 0x10000); // [0x10000, 0x20000)
        v.release(0x14000, 0x2000); // hole [0x14000, 0x16000)
        assert_eq!(
            v.ranges().collect::<Vec<_>>(),
            vec![(0x10000, 0x14000), (0x16000, 0x20000)]
        );
        assert!(v.is_free(0x14000, 0x2000));
        assert!(!v.is_free(0x13000, 0x2000));
        // The only fitting gap below 0x20000 above 0x10000 is the hole.
        let a = v.alloc_top_down(0x10000, 0x20000, 0x2000, PAGE).unwrap();
        assert_eq!(a, 0x14000);
        assert!(v.alloc_top_down(0x10000, 0x20000, 0x1000, PAGE).is_none());
    }

    #[test]
    fn reserve_merges_overlaps_and_rounds_to_pages() {
        let mut v = Vma::new();
        v.reserve(0x1000, 0x1000);
        v.reserve(0x3000, 0x1000);
        v.reserve(0x1800, 0x2000); // touches both
        assert_eq!(v.ranges().collect::<Vec<_>>(), vec![(0x1000, 0x4000)]);
        assert_eq!(v.used_bytes(), 0x3000);
    }

    #[test]
    fn alignment_and_window_bounds() {
        let mut v = Vma::new();
        let a = v
            .alloc_top_down(0x4000_0000, 0x8000_0000, 0x1000, 0x10_0000)
            .unwrap();
        assert_eq!(a, 0x7ff0_0000);
        assert!(
            v.find_top_down(0x4000_0000, 0x4000_1000, 0x2000, PAGE)
                .is_none()
        );
        // A host mapping in the middle of the window is stepped over.
        let mut w = Vma::new();
        w.reserve(0x7000, 0x9000 - 0x7000);
        assert_eq!(w.find_top_down(0x1000, 0x9000, 0x2000, PAGE), Some(0x5000));
        assert_eq!(w.find_top_down(0x6000, 0x9000, 0x2000, PAGE), None);
    }
}
