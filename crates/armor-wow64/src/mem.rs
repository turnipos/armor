//! The 32-bit address-space invariant: a WoW64 game owns everything below
//! 4 GiB, so Armor's code arenas, thread state and heap live above it.
//! The one exception is the bridge page (F4a's `int 0x2e; ret` + `int 0x2f; ret`): Wine
//! stores its address in 32-bit `ntdll`, so it must sit below 2 GiB, the
//! way FEX allocates it (`Source/Windows/WOW64/Module.cpp:627-634`).
//!
//! Allocation uses `NtAllocateVirtualMemoryEx` with a
//! `MEM_ADDRESS_REQUIREMENTS` extended parameter, which Wine honours
//! (`dlls/ntdll/unix/virtual.c:5213-5245`, f62d10f7).

/// First address a 32-bit guest can't reach.
pub const LIMIT_4G: u64 = 1 << 32;
/// Highest address for the bridge page (Wine reads it as a `ULONG`, FEX keeps it under 2 GiB).
pub const BRIDGE_HIGHEST: u64 = 0x7fff_ffff;
/// Allocation granularity Wine checks `LowestStartingAddress` against.
pub const GRANULARITY: u64 = 0x1_0000;

pub const MEM_COMMIT: u32 = 0x1000;
pub const MEM_RESERVE: u32 = 0x2000;
pub const MEM_RELEASE: u32 = 0x8000;
pub const MEM_TOP_DOWN: u32 = 0x10_0000;
pub const PAGE_NOACCESS: u32 = 0x01;
pub const PAGE_READONLY: u32 = 0x02;
pub const PAGE_READWRITE: u32 = 0x04;
pub const PAGE_WRITECOPY: u32 = 0x08;
pub const PAGE_EXECUTE: u32 = 0x10;
pub const PAGE_EXECUTE_READ: u32 = 0x20;
pub const PAGE_EXECUTE_READWRITE: u32 = 0x40;
pub const PAGE_EXECUTE_WRITECOPY: u32 = 0x80;
pub const PAGE_GUARD: u32 = 0x100;

/// `MEM_EXTENDED_PARAMETER_TYPE::MemExtendedParameterAddressRequirements`.
pub const MEM_EXTENDED_PARAMETER_ADDRESS_REQUIREMENTS: u64 = 1;

/// `MEM_ADDRESS_REQUIREMENTS`.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MemAddressRequirements {
    pub lowest_starting_address: u64,
    pub highest_ending_address: u64,
    pub alignment: u64,
}

/// `MEM_EXTENDED_PARAMETER`: `Type` in the low 8 bits, then a pointer-sized union.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MemExtendedParameter {
    pub ty: u64,
    pub value: u64,
}

/// Armor's own memory: anywhere at or above 4 GiB up to Wine's 47-bit user limit.
pub const HIGH: MemAddressRequirements = MemAddressRequirements {
    lowest_starting_address: LIMIT_4G,
    highest_ending_address: 0x0000_7fff_fffe_ffff,
    alignment: 0,
};

/// The bridge page: below 2 GiB (allocated top-down to stay out of the game's way).
pub const BRIDGE: MemAddressRequirements = MemAddressRequirements {
    lowest_starting_address: 0,
    highest_ending_address: BRIDGE_HIGHEST,
    alignment: 0,
};

/// Wine's validity rules for a requirements block (`virtual.c:5218-5244`),
/// with its 47-bit `user_space_limit`.
pub fn wine_accepts(r: &MemAddressRequirements) -> bool {
    const USER_SPACE_LIMIT: u64 = 0x7fff_ffff_ffff;
    const PAGE_MASK: u64 = 0xfff;
    let lo = r.lowest_starting_address;
    if lo != 0 && (lo >= USER_SPACE_LIMIT || lo & (GRANULARITY - 1) != 0) {
        return false;
    }
    let hi = r.highest_ending_address;
    if hi != 0 && (hi > USER_SPACE_LIMIT || hi <= lo || (hi + 1) & (PAGE_MASK - 1) != 0) {
        return false;
    }
    r.alignment == 0 || (r.alignment.is_power_of_two() && r.alignment > GRANULARITY - 1)
}

/// `[base, base + len)` sits entirely at or above 4 GiB.
pub fn is_high(base: u64, len: u64) -> bool {
    base >= LIMIT_4G && base.checked_add(len).is_some()
}

/// The part of `[addr, addr + len)` a 32-bit guest can execute or write
/// (below 4 GiB), as `(lo, hi)`. `None` when it's all Armor's or 64-bit
/// Wine's: notifications for those ranges are ignored.
pub fn guest_range(addr: u64, len: u64) -> Option<(u64, u64)> {
    if len == 0 || addr >= LIMIT_4G {
        return None;
    }
    Some((addr, addr.saturating_add(len).min(LIMIT_4G)))
}

/// Guest-visible protection that allows instruction fetch. With DEP off
/// (`MEM_EXECUTE_OPTION_ENABLE`) any readable page does.
pub fn fetchable(protect: u32, dep_off: bool) -> bool {
    if protect & PAGE_GUARD != 0 {
        return false;
    }
    match protect & 0xff {
        PAGE_EXECUTE | PAGE_EXECUTE_READ | PAGE_EXECUTE_READWRITE | PAGE_EXECUTE_WRITECOPY => true,
        PAGE_READONLY | PAGE_READWRITE | PAGE_WRITECOPY => dep_off,
        _ => false,
    }
}

/// `MEM_EXECUTE_OPTION_*` from `BTCpuNotifyProcessExecuteFlagsChange`.
pub const MEM_EXECUTE_OPTION_DISABLE: u32 = 0x1;
pub const MEM_EXECUTE_OPTION_ENABLE: u32 = 0x2;

/// DEP is off for this process.
pub fn dep_off(exec_flags: u32) -> bool {
    exec_flags & MEM_EXECUTE_OPTION_ENABLE != 0 && exec_flags & MEM_EXECUTE_OPTION_DISABLE == 0
}

/// How many guest code bytes to copy at `pc`: to the end of the readable
/// region, the caller's buffer, and the 4 GiB edge (32-bit EIP wraps there).
pub fn fetch_len(pc: u64, region_end: u64, buf: usize) -> usize {
    if pc >= LIMIT_4G || region_end <= pc {
        return 0;
    }
    (region_end.min(LIMIT_4G) - pc).min(buf as u64) as usize
}

/// Regions the VM query cache (`dll/host.rs`) holds at once.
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

/// Whether an answer may be cached: a committed, non-guard guest region
/// below 4 GiB whose protection Wine only changes through a notification.
/// Write-copy pages turn read-write on their first write, and guard and
/// no-access pages change on faults, so those always go to the kernel.
pub fn vm_cacheable(m: &VmInfo) -> bool {
    m.state == MEM_COMMIT
        && m.protect & PAGE_GUARD == 0
        && matches!(
            m.protect & 0xff,
            PAGE_READONLY
                | PAGE_READWRITE
                | PAGE_EXECUTE
                | PAGE_EXECUTE_READ
                | PAGE_EXECUTE_READWRITE
        )
        && m.size != 0
        && m.base.checked_add(m.size).is_some_and(|e| e <= LIMIT_4G)
}

/// Sorted, non-overlapping cached regions. Every method is allocation- and
/// syscall-free so it can run under a leaf lock.
#[derive(Debug)]
pub struct VmCache {
    len: usize,
    entries: [VmInfo; VM_CACHE_CAP],
}

impl VmCache {
    const EMPTY: VmInfo = VmInfo {
        base: 0,
        alloc_base: 0,
        size: 0,
        state: 0,
        protect: 0,
    };

    pub const fn new() -> Self {
        Self {
            len: 0,
            entries: [Self::EMPTY; VM_CACHE_CAP],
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

    /// Drop every region overlapping the pages of `[lo, lo + len)`.
    pub fn remove_overlap(&mut self, lo: u64, len: u64) {
        let page_lo = lo & !0xfff;
        let page_hi = lo.saturating_add(len).saturating_add(0xfff) & !0xfff;
        if self.len == 0 || page_lo >= page_hi {
            return;
        }
        let first = self.entries[..self.len].partition_point(|e| e.base + e.size <= page_lo);
        let mut last = first;
        while last < self.len && self.entries[last].base < page_hi {
            last += 1;
        }
        if first < last {
            self.entries.copy_within(last..self.len, first);
            self.len -= last - first;
        }
    }

    /// Drop every region belonging to the allocation containing `addr`
    /// (resolving `alloc_base` from any cached interior entry first so interior
    /// 64 KiB-aligned `UnmapViewOfSection` calls evict the whole view).
    /// Returns `true` if at least one cached entry matched.
    pub fn remove_alloc(&mut self, addr: u64) -> bool {
        let page = addr & !0xfff;
        let target_alloc = self.entries[..self.len]
            .iter()
            .find(|e| e.base <= page && page < e.base + e.size)
            .map_or(page, |e| e.alloc_base);
        let mut dst = 0usize;
        for src in 0..self.len {
            let e = self.entries[src];
            let matches = e.alloc_base == target_alloc
                || e.alloc_base == page
                || (e.base <= page && page < e.base + e.size);
            if !matches {
                if dst != src {
                    self.entries[dst] = e;
                }
                dst += 1;
            }
        }
        let removed = dst != self.len;
        self.len = dst;
        removed
    }

    /// Cache `m` (a [`vm_cacheable`] answer), replacing what it overlaps.
    /// A full cache retains half the entries evenly across the address space.
    pub fn insert(&mut self, m: VmInfo) {
        self.remove_overlap(m.base, m.size);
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
        self.entries.copy_within(pos..self.len, pos + 1);
        self.entries[pos] = m;
        self.len += 1;
    }
}

impl Default for VmCache {
    fn default() -> Self {
        Self::new()
    }
}

/// 4-entry generation-checked per-thread front-cache in front of the shared
/// `VM_CACHE` spinlock. Every invalidation bumps `VM_GEN`, causing lock-free
/// O(1) invalidation on the next lookup.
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
            slots: [VmCache::EMPTY; 4],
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
            self.slots = [VmCache::EMPTY; 4];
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

    #[test]
    fn layouts_match_winnt_h() {
        assert_eq!(core::mem::size_of::<MemAddressRequirements>(), 24);
        assert_eq!(core::mem::size_of::<MemExtendedParameter>(), 16);
    }

    #[test]
    fn requirements_pass_wines_checks() {
        assert!(wine_accepts(&HIGH));
        assert!(wine_accepts(&BRIDGE));
        // An unaligned floor or a high limit that isn't page-1 are refused.
        assert!(!wine_accepts(&MemAddressRequirements {
            lowest_starting_address: LIMIT_4G + 0x1000,
            ..HIGH
        }));
        assert!(!wine_accepts(&MemAddressRequirements {
            highest_ending_address: 0x7fff_f00e,
            ..BRIDGE
        }));
    }

    #[test]
    fn high_memory_and_guest_ranges() {
        assert!(is_high(LIMIT_4G, 0x1000));
        assert!(!is_high(LIMIT_4G - 0x1000, 0x1000));
        assert!(!is_high(u64::MAX, 2));
        assert_eq!(guest_range(0x40_0000, 0x1000), Some((0x40_0000, 0x40_1000)));
        assert_eq!(
            guest_range(0xffff_f000, 0x2000),
            Some((0xffff_f000, LIMIT_4G))
        );
        assert_eq!(guest_range(LIMIT_4G, 0x1000), None);
        assert_eq!(guest_range(0x1000, 0), None);
    }

    #[test]
    fn fetch_rules() {
        assert!(fetchable(PAGE_EXECUTE_READ, false));
        assert!(!fetchable(PAGE_READWRITE, false));
        assert!(fetchable(PAGE_READWRITE, true));
        assert!(!fetchable(PAGE_EXECUTE_READ | PAGE_GUARD, true));
        assert!(!fetchable(PAGE_NOACCESS, true));
        assert!(dep_off(MEM_EXECUTE_OPTION_ENABLE));
        assert!(!dep_off(MEM_EXECUTE_OPTION_DISABLE));
        assert_eq!(fetch_len(0x1000, 0x2000, 64), 64);
        assert_eq!(fetch_len(0x1ff0, 0x2000, 64), 16);
        assert_eq!(fetch_len(0xffff_fff0, 0x1_0001_0000, 64), 16);
        assert_eq!(fetch_len(LIMIT_4G, LIMIT_4G + 0x1000, 64), 0);
    }

    fn rw(base: u64, size: u64) -> VmInfo {
        VmInfo {
            base,
            alloc_base: base & !0xffff,
            size,
            state: MEM_COMMIT,
            protect: PAGE_READWRITE,
        }
    }

    #[test]
    fn vm_cache_caches_only_stable_low_regions() {
        assert!(vm_cacheable(&rw(0x1000, 0x1000)));
        assert!(vm_cacheable(&rw(LIMIT_4G - 0x1000, 0x1000)));
        assert!(
            !vm_cacheable(&rw(LIMIT_4G - 0x1000, 0x2000)),
            "crosses 4 GiB"
        );
        assert!(
            !vm_cacheable(&rw(LIMIT_4G, 0x1000)),
            "Armor's or 64-bit Wine's"
        );
        assert!(!vm_cacheable(&rw(0x1000, 0)));
        let with = |protect, state| VmInfo {
            protect,
            state,
            ..rw(0x1000, 0x1000)
        };
        assert!(!vm_cacheable(&with(
            PAGE_READWRITE | PAGE_GUARD,
            MEM_COMMIT
        )));
        assert!(!vm_cacheable(&with(PAGE_WRITECOPY, MEM_COMMIT)));
        assert!(!vm_cacheable(&with(PAGE_EXECUTE_WRITECOPY, MEM_COMMIT)));
        assert!(!vm_cacheable(&with(PAGE_NOACCESS, MEM_COMMIT)));
        assert!(!vm_cacheable(&with(PAGE_READWRITE, MEM_RESERVE)));
        assert!(vm_cacheable(&with(PAGE_EXECUTE_READ, MEM_COMMIT)));
    }

    #[test]
    fn vm_cache_lookup_insert_and_invalidate() {
        let mut c = Box::new(VmCache::new());
        assert_eq!(c.lookup(0x1000), None);
        c.insert(rw(0x3000, 0x2000));
        c.insert(rw(0x1000, 0x1000));
        c.insert(rw(0x8000, 0x1000));
        assert_eq!(c.len(), 3);
        assert_eq!(c.lookup(0x0fff), None);
        assert_eq!(c.lookup(0x1000), Some(rw(0x1000, 0x1000)));
        assert_eq!(c.lookup(0x1fff), Some(rw(0x1000, 0x1000)));
        assert_eq!(c.lookup(0x2000), None);
        assert_eq!(c.lookup(0x4fff), Some(rw(0x3000, 0x2000)));
        assert_eq!(c.lookup(0x5000), None);
        // One byte inside a region drops all of it (page-rounded).
        c.remove_overlap(0x4abc, 1);
        assert_eq!(c.lookup(0x3000), None);
        assert_eq!(c.len(), 2);
        // A range ending exactly at a region's base leaves it.
        c.remove_overlap(0x7000, 0x1000);
        assert_eq!(c.lookup(0x8000), Some(rw(0x8000, 0x1000)));
        c.remove_overlap(0, u64::MAX);
        assert!(c.is_empty());
    }

    #[test]
    fn vm_cache_insert_replaces_overlaps_and_restarts_when_full() {
        let mut c = Box::new(VmCache::new());
        c.insert(rw(0x1000, 0x3000));
        let ro = VmInfo {
            protect: PAGE_READONLY,
            ..rw(0x2000, 0x1000)
        };
        c.insert(ro);
        assert_eq!(c.len(), 1);
        assert_eq!(c.lookup(0x1000), None);
        assert_eq!(c.lookup(0x2000), Some(ro));
        c.clear();
        for i in 0..VM_CACHE_CAP as u64 {
            c.insert(rw(0x10_0000 + i * 0x2000, 0x1000));
        }
        assert_eq!(c.len(), VM_CACHE_CAP);
        assert!(c.lookup(0x10_0000).is_some());
        c.insert(rw(0x1000, 0x1000));
        assert_eq!(c.len(), VM_CACHE_CAP / 2 + 1);
        assert!(c.lookup(0x10_0000).is_some()); // even index 0 kept
        assert_eq!(c.lookup(0x10_2000), None); // odd index 1 evicted
        assert_eq!(c.lookup(0x1000), Some(rw(0x1000, 0x1000)));
    }

    #[test]
    fn vm_cache_remove_alloc_drops_only_matching_allocation() {
        let mut c = Box::new(VmCache::new());
        let a1 = VmInfo {
            base: 0x20_0000,
            alloc_base: 0x20_0000,
            size: 0x2000,
            state: MEM_COMMIT,
            protect: PAGE_READONLY,
        };
        let a2 = VmInfo {
            base: 0x20_2000,
            alloc_base: 0x20_0000,
            size: 0x4000,
            state: MEM_COMMIT,
            protect: PAGE_READWRITE,
        };
        let other = VmInfo {
            base: 0x30_0000,
            alloc_base: 0x30_0000,
            size: 0x1000,
            state: MEM_COMMIT,
            protect: PAGE_EXECUTE_READ,
        };
        c.insert(a1);
        c.insert(a2);
        c.insert(other);
        assert_eq!(c.len(), 3);
        c.remove_alloc(0x20_0000);
        assert_eq!(c.len(), 1);
        assert_eq!(c.lookup(0x20_0000), None);
        assert_eq!(c.lookup(0x20_3000), None);
        assert_eq!(c.lookup(0x30_0000), Some(other));
    }

    #[test]
    fn thread_vm_cache_hits_evicts_and_invalidates_on_gen_bump() {
        let mut tc = ThreadVmCache::new();
        assert_eq!(tc.lookup(0x10_0000, 0), None);
        let r0 = rw(0x10_0000, 0x4000);
        tc.insert(0, r0);
        assert_eq!(tc.lookup(0x10_2345, 0), Some(r0));
        // Generation bump invalidates immediately.
        assert_eq!(tc.lookup(0x10_2345, 1), None);
        let r1 = rw(0x20_0000, 0x2000);
        tc.insert(1, r1);
        assert_eq!(tc.lookup(0x10_2345, 1), None);
        assert_eq!(tc.lookup(0x20_1000, 1), Some(r1));
        for i in 0..4u64 {
            tc.insert(1, rw(0x30_0000 + i * 0x1_0000, 0x1000));
        }
        assert_eq!(tc.lookup(0x20_1000, 1), None);
        for i in 0..4u64 {
            assert!(tc.lookup(0x30_0000 + i * 0x1_0000, 1).is_some());
        }
    }
}
