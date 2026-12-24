//! Allocation- and syscall-free virtual-memory metadata cache shared by the
//! Wine ARM64EC and WoW64 runtimes.
//!
//! Holds a fixed-capacity 2048-entry sorted interval table ([`VmCache`]) for
//! leaf-spinlock-protected process-wide `NtQueryVirtualMemory` caching, plus a
//! 4-entry generation-checked per-thread front-cache ([`ThreadVmCache`]) for
//! lock-free O(1) hits.

/// Regions [`VmCache`] holds at once.
pub const VM_CACHE_CAP: usize = 2048;

/// One `NtQueryVirtualMemory(MemoryBasicInformation)` answer: the region
/// holding the queried address.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VmInfo {
    pub base: u64,
    pub alloc_base: u64,
    pub size: u64,
    pub state: u32,
    pub protect: u32,
}

impl VmInfo {
    pub const EMPTY: Self = Self {
        base: 0,
        alloc_base: 0,
        size: 0,
        state: 0,
        protect: 0,
    };

    /// Exclusive end address `base + size` (saturating).
    #[inline(always)]
    pub const fn end(&self) -> u64 {
        self.base.saturating_add(self.size)
    }
}

/// Fixed-capacity sorted, non-overlapping interval cache for
/// `NtQueryVirtualMemory` results. Every method is allocation- and
/// syscall-free so it can run under a leaf spinlock.
#[derive(Debug)]
pub struct VmCache {
    len: usize,
    entries: [VmInfo; VM_CACHE_CAP],
}

impl Default for VmCache {
    fn default() -> Self {
        Self::new()
    }
}

impl VmCache {
    pub const fn new() -> Self {
        Self {
            len: 0,
            entries: [VmInfo::EMPTY; VM_CACHE_CAP],
        }
    }

    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    pub fn clear(&mut self) {
        self.len = 0;
    }

    pub fn lookup(&self, addr: u64) -> Option<VmInfo> {
        let s = &self.entries[..self.len];
        let e = s.get(s.partition_point(|e| e.base <= addr).checked_sub(1)?)?;
        (addr - e.base < e.size).then_some(*e)
    }

    /// Drop every cached region overlapping the half-open interval `[lo, hi)`.
    pub fn remove_overlap_range(&mut self, lo: u64, hi: u64) {
        if self.len == 0 || lo >= hi {
            return;
        }
        let first = self.entries[..self.len].partition_point(|e| e.end() <= lo);
        let mut last = first;
        while last < self.len && self.entries[last].base < hi {
            last += 1;
        }
        if first < last {
            let tail = self.len - last;
            if tail != 0 {
                self.entries.copy_within(last..self.len, first);
            }
            self.len -= last - first;
        }
    }

    /// Drop every cached region overlapping the 4 KiB pages of `[lo, lo + len)`.
    pub fn remove_overlap(&mut self, lo: u64, len: u64) {
        let page_lo = lo & !0xfff;
        let page_hi = lo.saturating_add(len).saturating_add(0xfff) & !0xfff;
        self.remove_overlap_range(page_lo, page_hi);
    }

    /// Drop every cached region belonging to the allocation containing `addr`
    /// (resolving `alloc_base` from any cached interior entry first so interior
    /// 64 KiB-aligned `UnmapViewOfSection` calls evict the whole view), plus
    /// any entry overlapping `addr`'s page. Returns `true` if at least one
    /// cached entry matched.
    pub fn remove_alloc(&mut self, addr: u64) -> bool {
        let page = addr & !0xfff;
        let resolved_alloc = self
            .lookup(page)
            .filter(|e| e.alloc_base != 0)
            .map(|e| e.alloc_base);
        let target_alloc = resolved_alloc.unwrap_or(page);
        let mut dst = 0usize;
        let mut matched_alloc = resolved_alloc.is_some();
        for src in 0..self.len {
            let e = self.entries[src];
            let by_alloc =
                e.alloc_base != 0 && (e.alloc_base == target_alloc || e.alloc_base == page);
            let matches = by_alloc || (e.base <= page && page - e.base < e.size);
            if by_alloc {
                matched_alloc = true;
            }
            if !matches {
                if dst != src {
                    self.entries[dst] = e;
                }
                dst += 1;
            }
        }
        let removed = dst != self.len;
        self.len = dst;
        removed && matched_alloc
    }

    /// Cache `m`, replacing any overlapping entries. When full, retains every
    /// even-indexed entry across the address space instead of wiping the whole
    /// cache.
    pub fn insert(&mut self, m: VmInfo) {
        if m.size == 0 {
            return;
        }
        self.remove_overlap_range(m.base, m.end());
        if self.len == VM_CACHE_CAP {
            let mut dst = 0usize;
            let mut src = 0usize;
            while src < self.len {
                self.entries[dst] = self.entries[src];
                dst += 1;
                src += 2;
            }
            self.len = dst;
        }
        let pos = self.entries[..self.len].partition_point(|e| e.base < m.base);
        if pos < self.len {
            self.entries.copy_within(pos..self.len, pos + 1);
        }
        self.entries[pos] = m;
        self.len += 1;
    }
}

/// 4-entry generation-checked per-thread front-cache in front of the shared
/// `VmCache` spinlock. Every global invalidation bumps the generation counter,
/// giving lock-free O(1) invalidation on the next lookup.
#[derive(Clone, Copy, Debug)]
pub struct ThreadVmCache {
    epoch: u64,
    next: usize,
    slots: [VmInfo; 4],
}

impl Default for ThreadVmCache {
    fn default() -> Self {
        Self::new()
    }
}

impl ThreadVmCache {
    pub const fn new() -> Self {
        Self {
            epoch: u64::MAX,
            next: 0,
            slots: [VmInfo::EMPTY; 4],
        }
    }

    #[inline(always)]
    pub fn lookup(&self, addr: u64, cur_gen: u64) -> Option<VmInfo> {
        if self.epoch != cur_gen {
            return None;
        }
        for e in &self.slots {
            if e.size != 0 && addr >= e.base && addr - e.base < e.size {
                return Some(*e);
            }
        }
        None
    }

    #[inline(always)]
    pub fn insert(&mut self, cur_gen: u64, m: VmInfo) {
        if m.size == 0 {
            return;
        }
        if self.epoch != cur_gen {
            self.epoch = cur_gen;
            self.next = 0;
            self.slots = [VmInfo::EMPTY; 4];
        }
        for e in &mut self.slots {
            if e.size != 0 && e.base == m.base && e.size == m.size {
                *e = m;
                return;
            }
        }
        let i = self.next & 3;
        self.slots[i] = m;
        self.next = self.next.wrapping_add(1);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use alloc::boxed::Box;

    fn info(base: u64, alloc_base: u64, size: u64, prot: u32) -> VmInfo {
        VmInfo {
            base,
            alloc_base,
            size,
            state: 0x1000,
            protect: prot,
        }
    }

    #[test]
    fn vm_cache_remove_alloc_resolves_interior_address() {
        let mut c = Box::new(VmCache::new());
        let a1 = info(0x20_0000, 0x20_0000, 0x1_0000, 0x02);
        let a2 = info(0x21_0000, 0x20_0000, 0x2_0000, 0x20);
        let other = info(0x30_0000, 0x30_0000, 0x1_0000, 0x04);
        c.insert(a1);
        c.insert(a2);
        c.insert(other);
        // Interior 64 KiB-aligned address inside `a2` resolves `alloc_base = 0x20_0000`
        // and drops BOTH `a1` and `a2` while preserving `other`.
        assert!(c.remove_alloc(0x22_0000));
        assert_eq!(c.len(), 1);
        assert_eq!(c.lookup(0x20_0000), None);
        assert_eq!(c.lookup(0x21_5000), None);
        assert_eq!(c.lookup(0x30_0000), Some(other));
        // Uncached address returns `false` so callers can fall back to `clear()`.
        assert!(!c.remove_alloc(0x40_0000));
        assert_eq!(c.len(), 1);
    }

    #[test]
    fn vm_cache_capacity_eviction_and_thread_cache() {
        let mut c = Box::new(VmCache::new());
        for i in 0..VM_CACHE_CAP as u64 {
            c.insert(info(
                0x10_0000 + i * 0x2000,
                0x10_0000 + i * 0x2000,
                0x1000,
                0x04,
            ));
        }
        assert_eq!(c.len(), VM_CACHE_CAP);
        c.insert(info(0x1000, 0x1000, 0x1000, 0x20));
        assert_eq!(c.len(), VM_CACHE_CAP / 2 + 1);
        assert!(c.lookup(0x10_0000).is_some());
        assert_eq!(c.lookup(0x10_2000), None);
        assert_eq!(c.lookup(0x1000).map(|m| m.protect), Some(0x20));

        let mut tc = ThreadVmCache::new();
        let r0 = info(0x10_0000, 0x10_0000, 0x4000, 0x20);
        tc.insert(7, r0);
        assert_eq!(tc.lookup(0x10_1234, 7), Some(r0));
        assert_eq!(tc.lookup(0x10_1234, 8), None);
    }
}
