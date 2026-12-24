//! VM metadata query cache, W^X/guard cacheability, view extent walk, and
//! x64 `ntdll.dll` syscall stub matching.

pub use armor_runtime::vm_cache::VM_CACHE_CAP;
pub const MEM_COMMIT: u32 = 0x1000;
pub const PAGE_NOACCESS: u32 = 0x01;
pub const PAGE_READONLY: u32 = 0x02;
pub const PAGE_READWRITE: u32 = 0x04;
pub const PAGE_WRITECOPY: u32 = 0x08;
pub const PAGE_EXECUTE: u32 = 0x10;
pub const PAGE_EXECUTE_READ: u32 = 0x20;
pub const PAGE_EXECUTE_READWRITE: u32 = 0x40;
pub const PAGE_EXECUTE_WRITECOPY: u32 = 0x80;
pub const PAGE_GUARD: u32 = 0x100;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VmEntry {
    pub base: u64,
    pub alloc_base: u64,
    pub end: u64,
    pub state: u32,
    pub protect: u32,
}

impl VmEntry {
    pub const EMPTY: Self = Self {
        base: 0,
        alloc_base: 0,
        end: 0,
        state: 0,
        protect: 0,
    };
}

/// Fixed-capacity sorted interval cache for `NtQueryVirtualMemory` results,
/// backed by [`armor_runtime::vm_cache::VmCache`].
#[derive(Debug, Default)]
pub struct VmCache(armor_runtime::vm_cache::VmCache);

impl VmCache {
    pub const fn new() -> Self {
        Self(armor_runtime::vm_cache::VmCache::new())
    }

    pub fn len(&self) -> usize {
        self.0.len()
    }

    pub fn is_empty(&self) -> bool {
        self.0.is_empty()
    }

    pub fn clear(&mut self) {
        self.0.clear();
    }

    pub fn lookup(&self, addr: u64) -> Option<(u64, u64, u32, u32)> {
        self.0
            .lookup(addr)
            .map(|m| (m.base, m.size, m.state, m.protect))
    }

    pub fn remove_overlap(&mut self, lo: u64, hi: u64) {
        self.0.remove_overlap_range(lo, hi);
    }

    /// Drop every region belonging to the allocation containing `addr`
    /// (resolving `alloc_base` from any cached interior entry first so interior
    /// 64 KiB-aligned `UnmapViewOfSection` calls evict the whole view), plus
    /// any region overlapping that page. Returns `true` if any entry matched.
    pub fn remove_alloc(&mut self, addr: u64) -> bool {
        self.0.remove_alloc(addr)
    }

    pub fn insert(&mut self, entry: VmEntry) {
        let size = entry.end.saturating_sub(entry.base);
        self.0.insert(armor_runtime::vm_cache::VmInfo {
            base: entry.base,
            alloc_base: entry.alloc_base,
            size,
            state: entry.state,
            protect: entry.protect,
        });
    }
}

/// 4-entry generation-checked per-thread front-cache in front of the shared
/// `VM_CACHE` spinlock, backed by [`armor_runtime::vm_cache::ThreadVmCache`].
#[derive(Clone, Copy, Debug, Default)]
pub struct ThreadVmCache(armor_runtime::vm_cache::ThreadVmCache);

impl ThreadVmCache {
    pub const fn new() -> Self {
        Self(armor_runtime::vm_cache::ThreadVmCache::new())
    }

    #[inline(always)]
    pub fn lookup(&self, addr: u64, cur_gen: u64) -> Option<(u64, u64, u32, u32)> {
        self.0
            .lookup(addr, cur_gen)
            .map(|m| (m.base, m.size, m.state, m.protect))
    }

    #[inline(always)]
    pub fn insert(&mut self, cur_gen: u64, base: u64, size: u64, state: u32, protect: u32) {
        if base.checked_add(size).is_none() {
            return;
        }
        self.0.insert(
            cur_gen,
            armor_runtime::vm_cache::VmInfo {
                base,
                alloc_base: 0,
                size,
                state,
                protect,
            },
        );
    }
}

/// Page-aligned half-open `[page_lo, page_hi)` covering `[lo, lo + len)`.
/// Returns `None` when `len == 0`.
pub fn page_aligned_range(lo: u64, len: usize) -> Option<(u64, u64)> {
    if len == 0 {
        return None;
    }
    let page_lo = lo & !0xfff;
    let page_hi = lo.saturating_add(len as u64).saturating_add(0xfff) & !0xfff;
    Some((page_lo, page_hi))
}

/// Only committed, non-guard, standard RW/RX/RWX/RO/X pages are cached.
/// Write-copy (`0x08`, `0x80`), `PAGE_NOACCESS`, guard pages, and uncommitted
/// ranges are never cached so their transitions always hit the kernel.
pub fn vm_cacheable(state: u32, protect: u32) -> bool {
    state == MEM_COMMIT
        && (protect & PAGE_GUARD) == 0
        && matches!(
            protect & 0xff,
            PAGE_READONLY
                | PAGE_READWRITE
                | PAGE_EXECUTE
                | PAGE_EXECUTE_READ
                | PAGE_EXECUTE_READWRITE
        )
}

/// Extent in bytes of the allocation (view) containing `base`, measured from
/// `base` over contiguous regions sharing one `AllocationBase`.
/// `query(addr)` returns `Some((region_base, alloc_base, region_size))` with
/// `region_size != 0`. Returns `0` when `base` is unmapped.
pub fn view_extent_with(base: u64, query: impl Fn(u64) -> Option<(u64, u64, u64)>) -> u64 {
    let Some((rbase, alloc, size)) = query(base) else {
        return 0;
    };
    let Some(mut end) = rbase.checked_add(size) else {
        return u64::MAX - base;
    };
    for _ in 0..65536 {
        match query(end) {
            Some((b, a, n)) if a == alloc && b == end => match b.checked_add(n) {
                Some(e) if e > end => end = e,
                _ => break,
            },
            _ => break,
        }
    }
    end.saturating_sub(base)
}

/// Unpatched x64 ntdll syscall stub tail after `mov r10, rcx; mov eax, id`:
/// `test byte ptr [0x7ffe0308], 1; jne +3; syscall; ret; int 0x2e; ret`.
pub const X64_SYSCALL_TAIL: [u8; 16] = [
    0xf6, 0x04, 0x25, 0x08, 0x03, 0xfe, 0x7f, 0x01, 0x75, 0x03, 0x0f, 0x05, 0xc3, 0xcd, 0x2e, 0xc3,
];

/// Extract the syscall id from `mov r10, rcx; mov eax, imm32` (`4c 8b d1 b8 <u32>`).
pub fn x64_stub_id_bytes(b: &[u8; 8]) -> Option<usize> {
    (b[..4] == [0x4c, 0x8b, 0xd1, 0xb8])
        .then(|| u32::from_le_bytes([b[4], b[5], b[6], b[7]]) as usize)
}

/// True iff `b` is a pristine (unhooked) 24-byte x64 `ntdll.dll` syscall stub.
pub fn is_unpatched_x64_syscall_stub(b: &[u8; 24]) -> bool {
    b[..4] == [0x4c, 0x8b, 0xd1, 0xb8] && b[8..24] == X64_SYSCALL_TAIL
}

#[cfg(test)]
mod tests {
    use super::*;

    fn entry(base: u64, size: u64, prot: u32) -> VmEntry {
        VmEntry {
            base,
            alloc_base: base,
            end: base + size,
            state: MEM_COMMIT,
            protect: prot,
        }
    }

    #[test]
    fn vm_cache_insert_lookup_and_wx_transitions() {
        let mut c = VmCache::new();
        assert!(c.is_empty());
        // Insert out of order -> stays sorted
        c.insert(entry(0x30000, 0x4000, PAGE_EXECUTE_READ));
        c.insert(entry(0x10000, 0x8000, PAGE_READWRITE));
        c.insert(entry(0x20000, 0x2000, PAGE_READONLY));
        assert_eq!(c.len(), 3);

        assert_eq!(c.lookup(0x0ffff), None);
        assert_eq!(
            c.lookup(0x10000),
            Some((0x10000, 0x8000, MEM_COMMIT, PAGE_READWRITE))
        );
        assert_eq!(
            c.lookup(0x17fff),
            Some((0x10000, 0x8000, MEM_COMMIT, PAGE_READWRITE))
        );
        assert_eq!(c.lookup(0x18000), None);
        assert_eq!(
            c.lookup(0x33fff),
            Some((0x30000, 0x4000, MEM_COMMIT, PAGE_EXECUTE_READ))
        );
        assert_eq!(c.lookup(0x34000), None);

        // W^X flip: sub-page of [0x10000, 0x18000) flips to RX -> invalidates overlapping entry,
        // then re-inserts the new split regions.
        let (lo, hi) = page_aligned_range(0x12345, 0x100).unwrap();
        assert_eq!((lo, hi), (0x12000, 0x13000));
        c.remove_overlap(lo, hi);
        assert_eq!(c.lookup(0x10000), None);
        assert_eq!(
            c.lookup(0x20000),
            Some((0x20000, 0x2000, MEM_COMMIT, PAGE_READONLY))
        );
        assert_eq!(c.len(), 2);

        // Overwrite with overlapping span replaces old entry cleanly.
        c.insert(entry(0x1f000, 0x12000, PAGE_EXECUTE_READWRITE));
        assert_eq!(c.len(), 1);
        assert_eq!(
            c.lookup(0x20000),
            Some((0x1f000, 0x12000, MEM_COMMIT, PAGE_EXECUTE_READWRITE))
        );
    }

    #[test]
    fn vm_cache_capacity_overflow_resets_cleanly() {
        let mut c = VmCache::new();
        for i in 0..VM_CACHE_CAP {
            let base = (i as u64 + 1) * 0x10000;
            c.insert(entry(base, 0x1000, PAGE_READWRITE));
        }
        assert_eq!(c.len(), VM_CACHE_CAP);
        assert!(c.lookup(0x10000).is_some());
        // Inserting one more evicts half evenly and inserts the new entry.
        let extra = (VM_CACHE_CAP as u64 + 10) * 0x10000;
        c.insert(entry(extra, 0x1000, PAGE_EXECUTE_READ));
        assert_eq!(c.len(), VM_CACHE_CAP / 2 + 1);
        assert!(c.lookup(0x10000).is_some()); // even index 0 kept
        assert_eq!(c.lookup(0x20000), None); // odd index 1 evicted
        assert_eq!(
            c.lookup(extra),
            Some((extra, 0x1000, MEM_COMMIT, PAGE_EXECUTE_READ))
        );
    }

    #[test]
    fn vm_cache_remove_alloc_drops_only_matching_allocation() {
        let mut c = VmCache::new();
        c.insert(VmEntry {
            base: 0x20_0000,
            alloc_base: 0x20_0000,
            end: 0x20_2000,
            state: MEM_COMMIT,
            protect: PAGE_READONLY,
        });
        c.insert(VmEntry {
            base: 0x20_2000,
            alloc_base: 0x20_0000,
            end: 0x20_6000,
            state: MEM_COMMIT,
            protect: PAGE_READWRITE,
        });
        c.insert(entry(0x30_0000, 0x1000, PAGE_EXECUTE_READ));
        assert_eq!(c.len(), 3);
        assert!(c.remove_alloc(0x20_0000));
        assert_eq!(c.len(), 1);
        assert_eq!(c.lookup(0x20_0000), None);
        assert_eq!(c.lookup(0x20_3000), None);
        assert!(c.lookup(0x30_0000).is_some());
    }

    #[test]
    fn vm_cache_remove_alloc_evicts_whole_view_from_interior_address() {
        let mut c = VmCache::new();
        c.insert(VmEntry {
            base: 0x20_0000,
            alloc_base: 0x20_0000,
            end: 0x21_0000,
            state: MEM_COMMIT,
            protect: PAGE_READONLY,
        });
        c.insert(VmEntry {
            base: 0x21_0000,
            alloc_base: 0x20_0000,
            end: 0x23_0000,
            state: MEM_COMMIT,
            protect: PAGE_EXECUTE_READ,
        });
        c.insert(entry(0x30_0000, 0x1000, PAGE_EXECUTE_READ));
        assert!(c.remove_alloc(0x22_0000));
        assert_eq!(c.len(), 1);
        assert_eq!(c.lookup(0x20_0000), None);
        assert_eq!(c.lookup(0x21_0000), None);
        assert!(c.lookup(0x30_0000).is_some());
        assert!(!c.remove_alloc(0x40_0000));
    }

    #[test]
    fn vm_cache_remove_overlap_edge_cases() {
        let mut c = VmCache::new();
        c.insert(entry(0x10000, 0x2000, PAGE_READWRITE));
        c.insert(entry(0x20000, 0x2000, PAGE_READWRITE));
        // Empty / inverted range is a no-op
        c.remove_overlap(0x10000, 0x10000);
        c.remove_overlap(0x20000, 0x10000);
        // Adjacent non-overlapping ranges touch boundaries without removing
        c.remove_overlap(0x0e000, 0x10000);
        c.remove_overlap(0x12000, 0x20000);
        c.remove_overlap(0x22000, 0x30000);
        assert_eq!(c.len(), 2);
        // Overlapping both removes both
        c.remove_overlap(0x11000, 0x21000);
        assert!(c.is_empty());
    }

    #[test]
    fn vm_cacheable_filters_guard_noaccess_writecopy_and_uncommitted() {
        assert!(vm_cacheable(MEM_COMMIT, PAGE_READONLY));
        assert!(vm_cacheable(MEM_COMMIT, PAGE_READWRITE));
        assert!(vm_cacheable(MEM_COMMIT, PAGE_EXECUTE));
        assert!(vm_cacheable(MEM_COMMIT, PAGE_EXECUTE_READ));
        assert!(vm_cacheable(MEM_COMMIT, PAGE_EXECUTE_READWRITE));
        // Must NOT cache guard, noaccess, write-copy, or non-committed pages
        assert!(!vm_cacheable(MEM_COMMIT, PAGE_READWRITE | PAGE_GUARD));
        assert!(!vm_cacheable(MEM_COMMIT, PAGE_EXECUTE_READ | PAGE_GUARD));
        assert!(!vm_cacheable(MEM_COMMIT, PAGE_NOACCESS));
        assert!(!vm_cacheable(MEM_COMMIT, PAGE_WRITECOPY));
        assert!(!vm_cacheable(MEM_COMMIT, PAGE_EXECUTE_WRITECOPY));
        assert!(!vm_cacheable(0x2000 /* MEM_RESERVE */, PAGE_READWRITE));
        assert!(!vm_cacheable(0x10000 /* MEM_FREE */, PAGE_NOACCESS));
    }

    #[test]
    fn page_aligned_range_handles_straddling_and_zero() {
        assert_eq!(page_aligned_range(0x1000, 0), None);
        assert_eq!(page_aligned_range(0x1000, 1), Some((0x1000, 0x2000)));
        assert_eq!(page_aligned_range(0x1fff, 2), Some((0x1000, 0x3000)));
        assert_eq!(page_aligned_range(0x1000, 0x2000), Some((0x1000, 0x3000)));
    }

    #[test]
    fn view_extent_walks_contiguous_regions_of_same_allocation() {
        let regions = [
            (0x1_0000u64, 0x1_0000u64, 0x1000u64), // PE headers
            (0x1_1000, 0x1_0000, 0x4000),          // .text
            (0x1_5000, 0x1_0000, 0x2000),          // .rdata
            (0x1_7000, 0x1_7000, 0x3000),          // different AllocationBase
        ];
        let q = |a: u64| {
            regions
                .iter()
                .find(|&&(b, _, s)| a >= b && a < b + s)
                .copied()
        };
        assert_eq!(view_extent_with(0x1_0000, q), 0x7000);
        // Starting inside the second region measures from `base` to end of allocation
        assert_eq!(view_extent_with(0x1_2000, q), 0x5000);
        assert_eq!(view_extent_with(0x1_7000, q), 0x3000);
        assert_eq!(view_extent_with(0x9_0000, q), 0);
    }

    #[test]
    fn x64_syscall_stub_detection_rejects_hooks() {
        let mut stub = [0u8; 24];
        stub[..4].copy_from_slice(&[0x4c, 0x8b, 0xd1, 0xb8]);
        stub[4..8].copy_from_slice(&0x0055u32.to_le_bytes());
        stub[8..24].copy_from_slice(&X64_SYSCALL_TAIL);

        assert_eq!(x64_stub_id_bytes(stub[..8].try_into().unwrap()), Some(0x55));
        assert!(is_unpatched_x64_syscall_stub(&stub));

        // Detour hook (`jmp rel32` = 0xe9) at start -> must fall through as x64
        let mut hooked = stub;
        hooked[0] = 0xe9;
        assert_eq!(x64_stub_id_bytes(hooked[..8].try_into().unwrap()), None);
        assert!(!is_unpatched_x64_syscall_stub(&hooked));

        // Modified tail (e.g. inline hook after mov eax) -> rejected
        let mut hooked_tail = stub;
        hooked_tail[18] = 0x90;
        assert!(!is_unpatched_x64_syscall_stub(&hooked_tail));
    }

    #[test]
    fn thread_vm_cache_hits_evicts_and_invalidates_on_gen_bump() {
        let mut tc = ThreadVmCache::new();
        assert_eq!(tc.lookup(0x10000, 0), None);
        tc.insert(0, 0x10000, 0x4000, MEM_COMMIT, PAGE_EXECUTE_READ);
        assert_eq!(
            tc.lookup(0x12345, 0),
            Some((0x10000, 0x4000, MEM_COMMIT, PAGE_EXECUTE_READ))
        );
        // Any generation bump invalidates all slots immediately.
        assert_eq!(tc.lookup(0x12345, 1), None);
        // Inserting under the new generation resets old slots.
        tc.insert(1, 0x20000, 0x2000, MEM_COMMIT, PAGE_READWRITE);
        assert_eq!(tc.lookup(0x10000, 1), None);
        assert_eq!(
            tc.lookup(0x21000, 1),
            Some((0x20000, 0x2000, MEM_COMMIT, PAGE_READWRITE))
        );
        // Ring wraps cleanly across 4 slots.
        for i in 0..4u64 {
            tc.insert(1, 0x30000 + i * 0x10000, 0x1000, MEM_COMMIT, PAGE_READONLY);
        }
        assert_eq!(tc.lookup(0x20000, 1), None);
        for i in 0..4u64 {
            assert!(tc.lookup(0x30000 + i * 0x10000, 1).is_some());
        }
    }
}
