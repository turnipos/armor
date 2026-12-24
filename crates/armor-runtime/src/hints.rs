//! PE64 memory-ordering hints for [`armor_core::policy::Policy::Proven`]:
//! - Read-only, non-executable image sections (e.g. `.rdata`) supply
//!   `readonly_ranges` (`PROOF_READONLY_PAGE`). Code sections stay out: detours
//!   and R2R stubs patch `.text` via `VirtualProtect`, which would otherwise
//!   force a full flush. Managed (.NET / ReadyToRun) PEs get no readonly ranges.
//! - MSVC `/volatileMetadata` (`IMAGE_LOAD_CONFIG_DIRECTORY64.VolatileMetadataPointer`)
//!   supplies non-volatile code ranges (`metadata_ranges`) by subtracting every
//!   listed volatile instruction RVA in `VolatileAccessTable` from the code ranges
//!   in `VolatileInfoRangeTable`, and the listed RVAs inside those ranges
//!   (`volatile_ranges`), whose accesses keep TSO and get fences. The runtime
//!   uses both only with `Config::volatile_metadata` (off by default).
//!
//! - The x64 `.pdata` exception directory supplies `unwind_ranges`, the code
//!   its functions cover. Code outside them (DRM and packer VMs) is outside
//!   the x64 ABI and may keep live data below RSP, so its scalar TSO accesses
//!   must never take an alignment fault (`HintSnapshot::no_unwind_ranges`,
//!   `armor_core::policy::fault_free_unwindless`). Used under every policy.
//!
//! All reads go through a caller-provided bounds/protection-checked reader so
//! malformed, packed, non-PE, or partially uncommitted views never panic or fault.

use alloc::sync::Arc;
use alloc::vec::Vec;
use armor_core::policy::AddrRange;
use core::sync::atomic::{AtomicBool, Ordering};

const PAGE_SIZE: u64 = 4096;
const PAGE_MASK: u64 = PAGE_SIZE - 1;

const IMAGE_SCN_MEM_DISCARDABLE: u32 = 0x0200_0000;
const IMAGE_SCN_MEM_EXECUTE: u32 = 0x2000_0000;
const IMAGE_SCN_MEM_READ: u32 = 0x4000_0000;
const IMAGE_SCN_MEM_WRITE: u32 = 0x8000_0000;
const IMAGE_FILE_MACHINE_I386: u16 = 0x014c;
const IMAGE_FILE_MACHINE_AMD64: u16 = 0x8664;
const PE32_MAGIC: u16 = 0x010b;
const PE32PLUS_MAGIC: u16 = 0x020b;

const MAX_LFANEW: u64 = 1 << 20;
const MAX_SECTIONS: usize = 512;
const MAX_OPT_HEADER: usize = 0x4000;
const MAX_IMAGE_SIZE: u64 = 0x8000_0000; // 2 GiB
const EXCEPTION_DIR_INDEX: usize = 3;
const LOAD_CONFIG_DIR_INDEX: usize = 10;
const IAT_DIR_INDEX: usize = 12;
const DELAY_IMPORT_DIR_INDEX: usize = 13;
const CLR_RUNTIME_DIR_INDEX: usize = 14;
const VOLATILE_METADATA_PTR_OFF_64: u64 = 0x100;
const LOAD_CONFIG_MIN_SIZE_64: u32 = 0x108;
const VOLATILE_METADATA_PTR_OFF_32: u64 = 0xA0;
const LOAD_CONFIG_MIN_SIZE_32: u32 = 0xA4;
const VOLATILE_METADATA_MIN_SIZE: u32 = 24;
const VOLATILE_METADATA_MAX_SIZE: u32 = 64;
const MAX_VOLATILE_RANGE_BYTES: u32 = 1 << 20; // 128K range entries
const MAX_VOLATILE_ACCESS_BYTES: u32 = 16 << 20; // 4M access RVAs
const MAX_PDATA_BYTES: u64 = 48 << 20; // 4M `RUNTIME_FUNCTION`s

/// Stable PE64 module identity used to key persistent `.armorcache` files.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PeIdentity {
    pub image_base: u64,
    pub time_date_stamp: u32,
    pub size_of_image: u32,
    pub checksum: u32,
    /// 64-bit FNV-1a hash over COFF/OptionalHeader, section headers, and
    /// `/volatileMetadata` ranges so any DLL edit/relink misses cleanly even
    /// when `time_date_stamp` and `checksum` are zero.
    pub header_hash: u64,
}

/// Parsed per-module PE64 hints (all range lists sorted ascending, non-overlapping).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ModuleHints {
    pub base: u64,
    pub end: u64,
    pub identity: PeIdentity,
    /// Immutable executable sections (`IMAGE_SCN_MEM_EXECUTE`, `!WRITE`, `!DISCARDABLE`).
    pub exec_ranges: Vec<AddrRange>,
    /// Every executable section (`IMAGE_SCN_MEM_EXECUTE`, `!DISCARDABLE`),
    /// writable ones included (a packed image's RWX `.text`). `.armorcache`
    /// keeps code here outside `exec_ranges` as byte-verified records.
    pub code_ranges: Vec<AddrRange>,
    pub readonly_ranges: Vec<AddrRange>,
    pub metadata_ranges: Vec<AddrRange>,
    /// Listed `/volatileMetadata` access PCs inside `metadata_ranges`' code
    /// ranges (one byte each): TSO plus fences (`PolicyHints::volatile_ranges`).
    pub volatile_ranges: Vec<AddrRange>,
    /// Code-PC ranges proven to touch only exact private frame slots
    /// (`armor-pdata` whole-function escape analysis, `PROOF_FRAME_SLOT`).
    pub frame_ranges: Vec<AddrRange>,
    /// Code-PC ranges proven to touch only the private frame through
    /// frame-derived pointers (`PROOF_FRAME_DERIVED`).
    pub frame_derived_ranges: Vec<AddrRange>,
    /// Code the x64 `.pdata` functions cover (sorted, merged); `None` for
    /// i386 and managed (.NET) images or an unreadable directory: no claim
    /// about their code. A PE32+ image without the directory covers nothing.
    pub unwind_ranges: Option<Arc<[AddrRange]>>,
}

/// One loaded module's per-module code ranges (`.pdata` coverage and
/// `/volatileMetadata`) in a [`HintSnapshot`].
#[derive(Clone, Debug)]
pub struct UnwindModule {
    pub base: u64,
    pub end: u64,
    /// `Some(ranges)` for native x64 PE modules (sorted, merged `.pdata`
    /// coverage); `None` for managed (.NET), i386, or unreadable `.pdata`
    /// modules (no claim: their code is not treated as unwindless).
    pub ranges: Option<Arc<[AddrRange]>>,
    /// Per-module `/volatileMetadata` non-volatile code ranges (sorted, merged).
    pub metadata_ranges: Arc<[AddrRange]>,
    /// Per-module `/volatileMetadata` listed volatile PCs (sorted, 1-byte ranges).
    pub volatile_ranges: Arc<[AddrRange]>,
}

/// Immutable merged hint snapshot shared lock-free with `Cache::compile` via `Arc`.
#[derive(Debug, Default)]
pub struct HintSnapshot {
    pub readonly_ranges: Vec<AddrRange>,
    pub frame_ranges: Vec<AddrRange>,
    pub frame_derived_ranges: Vec<AddrRange>,
    /// Loaded modules sorted by `base` for O(log M) `.pdata` and
    /// `/volatileMetadata` lookup without O(M²) snapshot flattening.
    pub unwind: Vec<UnwindModule>,
    /// True iff at least one native x64 PE module with `.pdata` tracking is
    /// registered (false for i386/WoW64, Linux, and bare test caches).
    pub has_unwind: bool,
    /// Set once a region compiles using `PROOF_READONLY_PAGE` against this snapshot.
    pub ro_used: AtomicBool,
}

impl HintSnapshot {
    fn module_at(&self, rip: u64) -> Option<&UnwindModule> {
        let i = self.unwind.partition_point(|m| m.base <= rip);
        let m = self.unwind.get(i.checked_sub(1)?)?;
        (rip < m.end).then_some(m)
    }

    /// Non-volatile `/volatileMetadata` ranges overlapping `[lo, hi)` for the
    /// module containing `lo` (O(log M) module lookup + O(log R) range slice).
    pub fn metadata_overlapping(&self, lo: u64, hi: u64) -> &[AddrRange] {
        let Some(m) = self.module_at(lo) else {
            return &[];
        };
        slice_overlapping(&m.metadata_ranges, lo, hi)
    }

    /// Listed volatile `/volatileMetadata` PCs overlapping `[lo, hi)` for the
    /// module containing `lo` (O(log M) module lookup + O(log R) range slice).
    pub fn volatile_overlapping(&self, lo: u64, hi: u64) -> &[AddrRange] {
        let Some(m) = self.module_at(lo) else {
            return &[];
        };
        slice_overlapping(&m.volatile_ranges, lo, hi)
    }

    /// Code PCs in `[lo, hi)` not covered by any x64 `.pdata` entry
    /// (`PolicyHints::no_unwind_ranges`): both uncovered holes inside native
    /// x64 PE modules (DRM/packer VMs, raw asm) and anonymous RWX / JIT code
    /// outside every loaded module. Empty when no x64 PE modules are tracked
    /// (Linux, WoW64, unit tests) or inside managed (.NET) / i386 modules.
    pub fn no_unwind_ranges(&self, lo: u64, hi: u64) -> Vec<AddrRange> {
        if !self.has_unwind || lo >= hi {
            return Vec::new();
        }
        let mut out: Vec<AddrRange> = Vec::new();
        let push = |out: &mut Vec<AddrRange>, a: u64, b: u64| {
            if a >= b {
                return;
            }
            if let Some(last) = out.last_mut()
                && last.end == a
            {
                last.end = b;
            } else {
                out.push(AddrRange::new(a, b));
            }
        };
        let mut cur = lo;
        let start = self.unwind.partition_point(|m| m.end <= lo);
        for m in &self.unwind[start..] {
            if m.base >= hi {
                break;
            }
            if m.base > cur {
                push(&mut out, cur, m.base);
                cur = m.base;
            }
            let m_hi = hi.min(m.end);
            if let Some(ranges) = &m.ranges {
                for r in slice_overlapping(ranges, cur, m_hi) {
                    if r.start > cur {
                        push(&mut out, cur, r.start);
                    }
                    cur = cur.max(r.end);
                }
                if cur < m_hi {
                    push(&mut out, cur, m_hi);
                }
            }
            cur = m_hi;
        }
        if cur < hi {
            push(&mut out, cur, hi);
        }
        out
    }
}

#[derive(Clone, Debug)]
struct ModuleEntry {
    hints: ModuleHints,
    metadata: Arc<[AddrRange]>,
    volatile: Arc<[AddrRange]>,
    /// True once any compiled region may have relied on `PROOF_READONLY_PAGE`
    /// while this module was present (so making its `.rdata` writable requires
    /// a code-cache flush). False right after `NotifyMapViewOfSection`, so
    /// Wine's loader binding imports on a newly mapped DLL causes zero flushes.
    ro_may_be_cached: bool,
}

/// Process-wide table of loaded PE modules' hints and their merged snapshot.
#[derive(Debug)]
pub struct PolicyHintTable {
    modules: Vec<ModuleEntry>,
    snapshot: Arc<HintSnapshot>,
}

impl Default for PolicyHintTable {
    fn default() -> Self {
        Self::new()
    }
}

impl PolicyHintTable {
    pub fn new() -> Self {
        Self {
            modules: Vec::new(),
            snapshot: Arc::new(HintSnapshot::default()),
        }
    }

    /// Cheap lock-free-after-clone snapshot for `Cache::compile`.
    pub fn snapshot(&self) -> Arc<HintSnapshot> {
        Arc::clone(&self.snapshot)
    }

    /// Counts `(modules, readonly_ranges, metadata_ranges)` for diagnostics.
    pub fn counts(&self) -> (usize, usize, usize) {
        (
            self.modules.len(),
            self.snapshot.readonly_ranges.len(),
            self.modules.iter().map(|m| m.metadata.len()).sum(),
        )
    }

    /// Insert or replace a module's hints (evicting any overlapping stale entry).
    pub fn add_module(&mut self, mut module: ModuleHints) {
        if module.base >= module.end {
            return;
        }
        normalize_ranges(&mut module.exec_ranges);
        normalize_ranges(&mut module.readonly_ranges);
        normalize_ranges(&mut module.metadata_ranges);
        module.volatile_ranges.retain(|r| r.start < r.end);
        module
            .volatile_ranges
            .sort_unstable_by_key(|r| (r.start, r.end));
        module.volatile_ranges.dedup();
        normalize_ranges(&mut module.frame_ranges);
        normalize_ranges(&mut module.frame_derived_ranges);
        let metadata: Arc<[AddrRange]> = Arc::from(core::mem::take(&mut module.metadata_ranges));
        let volatile: Arc<[AddrRange]> = Arc::from(core::mem::take(&mut module.volatile_ranges));
        self.modules
            .retain(|m| m.hints.end <= module.base || m.hints.base >= module.end);
        self.modules.push(ModuleEntry {
            hints: module,
            metadata,
            volatile,
            ro_may_be_cached: false,
        });
        self.rebuild_snapshot();
    }

    /// Record that a region compiled with `PROOF_READONLY_PAGE` while the
    /// current modules were live, so a future `make_writable` on any of their
    /// read-only sections will request a code-cache flush.
    pub fn mark_all_ro_cached(&mut self) {
        for m in &mut self.modules {
            if !m.hints.readonly_ranges.is_empty() {
                m.ro_may_be_cached = true;
            }
        }
    }

    /// Remove the module containing `addr` (`NotifyUnmapViewOfSection` / `MEM_RELEASE`).
    /// Returns the removed module's `(base, end)` if found.
    pub fn remove_containing(&mut self, addr: u64) -> Option<(u64, u64)> {
        let pos = self
            .modules
            .iter()
            .position(|m| m.hints.base <= addr && addr < m.hints.end)?;
        let m = self.modules.swap_remove(pos);
        self.rebuild_snapshot();
        Some((m.hints.base, m.hints.end))
    }

    /// Remove any module overlapping `[lo, hi)` (`NotifyMemoryFree`).
    pub fn remove_overlap(&mut self, lo: u64, hi: u64) -> bool {
        if lo >= hi {
            return false;
        }
        let before = self.modules.len();
        self.modules
            .retain(|m| m.hints.end <= lo || m.hints.base >= hi);
        if self.modules.len() != before {
            self.rebuild_snapshot();
            true
        } else {
            false
        }
    }

    /// Remove or split any `readonly_ranges` overlapping `[lo, hi)` when pages
    /// become writable (`NotifyMemoryProtect`). Returns `(changed, needs_flush)`:
    /// `changed` means a range was removed/split (caller bumps `hints_gen`);
    /// `needs_flush` means at least one affected module already had cached
    /// `PROOF_READONLY_PAGE` translations and the caller must flush the cache.
    pub fn make_writable(&mut self, lo: u64, hi: u64) -> (bool, bool) {
        if lo >= hi {
            return (false, false);
        }
        let page_lo = lo & !PAGE_MASK;
        let page_hi = hi.saturating_add(PAGE_MASK) & !PAGE_MASK;
        let snap_used = self.snapshot.ro_used.load(Ordering::Acquire);
        let mut changed = false;
        let mut needs_flush = false;
        for m in &mut self.modules {
            if m.hints.end <= page_lo || m.hints.base >= page_hi {
                continue;
            }
            subtract_interval(&mut m.hints.exec_ranges, page_lo, page_hi);
            if subtract_interval(&mut m.hints.readonly_ranges, page_lo, page_hi) {
                changed = true;
                if m.ro_may_be_cached || snap_used {
                    needs_flush = true;
                }
            }
        }
        if changed {
            self.rebuild_snapshot();
        }
        (changed, needs_flush)
    }

    /// Guest bytes in `[lo, hi)` changed behind Armor's back (a cross-process
    /// write, then `FlushInstructionCache` or `NotifyMemoryDirty`): drop the
    /// `/volatileMetadata` ranges and listed PCs over those pages, which
    /// describe the old instructions. Returns `true` if anything was dropped
    /// (caller bumps `hints_gen`). `.rdata` proofs go through
    /// [`PolicyHintTable::make_writable`].
    pub fn forget_code(&mut self, lo: u64, hi: u64) -> bool {
        if lo >= hi {
            return false;
        }
        let page_lo = lo & !PAGE_MASK;
        let page_hi = hi.saturating_add(PAGE_MASK) & !PAGE_MASK;
        let mut changed = false;
        for m in &mut self.modules {
            if m.hints.end <= page_lo || m.hints.base >= page_hi {
                continue;
            }
            if !slice_overlapping(&m.metadata, page_lo, page_hi).is_empty() {
                let mut md = m.metadata.to_vec();
                if subtract_interval(&mut md, page_lo, page_hi) {
                    m.metadata = Arc::from(md);
                    changed = true;
                }
            }
            if !slice_overlapping(&m.volatile, page_lo, page_hi).is_empty() {
                let mut vo = m.volatile.to_vec();
                let before = vo.len();
                vo.retain(|r| r.end <= page_lo || r.start >= page_hi);
                if vo.len() != before {
                    m.volatile = Arc::from(vo);
                    changed = true;
                }
            }
        }
        if changed {
            self.rebuild_snapshot();
        }
        changed
    }

    fn rebuild_snapshot(&mut self) {
        let ro_cap: usize = self
            .modules
            .iter()
            .map(|m| m.hints.readonly_ranges.len())
            .sum();
        let mut ro = Vec::with_capacity(ro_cap);
        let mut fr = Vec::new();
        let mut fd = Vec::new();
        for m in &self.modules {
            ro.extend_from_slice(&m.hints.readonly_ranges);
            fr.extend_from_slice(&m.hints.frame_ranges);
            fd.extend_from_slice(&m.hints.frame_derived_ranges);
        }
        normalize_ranges(&mut ro);
        normalize_ranges(&mut fr);
        normalize_ranges(&mut fd);
        let mut has_unwind = false;
        let mut unwind: Vec<UnwindModule> = self
            .modules
            .iter()
            .map(|m| {
                let ranges = m.hints.unwind_ranges.as_ref().map(Arc::clone);
                if ranges.is_some() {
                    has_unwind = true;
                }
                UnwindModule {
                    base: m.hints.base,
                    end: m.hints.end,
                    ranges,
                    metadata_ranges: Arc::clone(&m.metadata),
                    volatile_ranges: Arc::clone(&m.volatile),
                }
            })
            .collect();
        unwind.sort_unstable_by_key(|m| m.base);
        self.snapshot = Arc::new(HintSnapshot {
            readonly_ranges: ro,
            frame_ranges: fr,
            frame_derived_ranges: fd,
            unwind,
            has_unwind,
            ro_used: AtomicBool::new(false),
        });
    }
}

/// Return the minimal sorted non-overlapping subslice of `ranges` overlapping `[lo, hi)`.
pub fn slice_overlapping(ranges: &[AddrRange], lo: u64, hi: u64) -> &[AddrRange] {
    if ranges.is_empty() || lo >= hi {
        return &[];
    }
    let start = ranges.partition_point(|r| r.end <= lo);
    let end = start + ranges[start..].partition_point(|r| r.start < hi);
    &ranges[start..end]
}

fn rd_u16(b: &[u8], off: usize) -> u16 {
    u16::from_le_bytes([b[off], b[off + 1]])
}

fn rd_u32(b: &[u8], off: usize) -> u32 {
    u32::from_le_bytes([b[off], b[off + 1], b[off + 2], b[off + 3]])
}

fn rd_u64(b: &[u8], off: usize) -> u64 {
    u64::from_le_bytes([
        b[off],
        b[off + 1],
        b[off + 2],
        b[off + 3],
        b[off + 4],
        b[off + 5],
        b[off + 6],
        b[off + 7],
    ])
}

/// Sort ascending by `start`, drop empty ranges, and merge overlapping/adjacent intervals.
pub fn normalize_ranges(ranges: &mut Vec<AddrRange>) {
    ranges.retain(|r| r.start < r.end);
    if ranges.len() <= 1 {
        return;
    }
    ranges.sort_unstable_by_key(|r| (r.start, r.end));
    let mut w = 0usize;
    for i in 1..ranges.len() {
        let cur = ranges[i];
        if cur.start <= ranges[w].end {
            if cur.end > ranges[w].end {
                ranges[w].end = cur.end;
            }
        } else {
            w += 1;
            ranges[w] = cur;
        }
    }
    ranges.truncate(w + 1);
}

/// Subtract `[lo, hi)` from a sorted non-overlapping list of ranges.
/// Returns `true` iff any range was removed or split.
fn subtract_interval(ranges: &mut Vec<AddrRange>, lo: u64, hi: u64) -> bool {
    if ranges.is_empty() || lo >= hi {
        return false;
    }
    let first = ranges.partition_point(|r| r.end <= lo);
    if first >= ranges.len() || ranges[first].start >= hi {
        return false;
    }
    let mut out = Vec::with_capacity(ranges.len() + 1);
    out.extend_from_slice(&ranges[..first]);
    let mut i = first;
    while i < ranges.len() && ranges[i].start < hi {
        let r = ranges[i];
        if r.start < lo {
            out.push(AddrRange::new(r.start, lo));
        }
        if r.end > hi {
            out.push(AddrRange::new(hi, r.end));
        }
        i += 1;
    }
    out.extend_from_slice(&ranges[i..]);
    *ranges = out;
    true
}

/// Punch single-byte holes `[pc, pc + 1)` for every sorted `volatile_pcs` entry
/// out of sorted non-overlapping `ranges`.
fn subtract_volatile_pcs(ranges: &[AddrRange], volatile_pcs: &[u64]) -> Vec<AddrRange> {
    if ranges.is_empty() {
        return Vec::new();
    }
    if volatile_pcs.is_empty() {
        return ranges.to_vec();
    }
    let mut out = Vec::with_capacity(ranges.len() + volatile_pcs.len());
    let mut vi = 0usize;
    for &r in ranges {
        while vi < volatile_pcs.len() && volatile_pcs[vi] < r.start {
            vi += 1;
        }
        let mut cur = r.start;
        while vi < volatile_pcs.len() && volatile_pcs[vi] < r.end {
            let v = volatile_pcs[vi];
            if v > cur {
                out.push(AddrRange::new(cur, v));
            }
            cur = v.saturating_add(1);
            vi += 1;
        }
        if cur < r.end {
            out.push(AddrRange::new(cur, r.end));
        }
    }
    out
}

fn fnv1a_update(mut h: u64, bytes: &[u8]) -> u64 {
    for &b in bytes {
        h ^= b as u64;
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    h
}

/// Safely parse a mapped PE64 (AMD64) or PE32 (i386) image at `image_base`
/// using `read(addr, buf)`. Returns `None` for non-PE, non-x86/x64 (e.g. ARM64),
/// malformed, or unreadable views (zero panics).
pub fn parse_pe_hints(
    image_base: u64,
    read: impl Fn(u64, &mut [u8]) -> bool,
) -> Option<ModuleHints> {
    if image_base == 0 {
        return None;
    }

    // 1. DOS header (`MZ` + `e_lfanew`).
    let mut dos = [0u8; 0x40];
    if !read(image_base, &mut dos) || dos[0] != b'M' || dos[1] != b'Z' {
        return None;
    }
    let lfanew = rd_u32(&dos, 0x3c) as u64;
    if !(0x40..=MAX_LFANEW).contains(&lfanew) {
        return None;
    }

    // 2. NT signature + COFF FileHeader (24 bytes).
    let nt_addr = image_base.checked_add(lfanew)?;
    let mut nt = [0u8; 24];
    if !read(nt_addr, &mut nt) || &nt[0..4] != b"PE\0\0" {
        return None;
    }
    let machine = rd_u16(&nt, 4);
    let (is_pe64, want_magic, opt_fixed) = match machine {
        IMAGE_FILE_MACHINE_AMD64 => (true, PE32PLUS_MAGIC, 112usize),
        IMAGE_FILE_MACHINE_I386 => (false, PE32_MAGIC, 96usize),
        _ => return None,
    };
    let num_sections = rd_u16(&nt, 6) as usize;
    let time_date_stamp = rd_u32(&nt, 8);
    let opt_size = rd_u16(&nt, 20) as usize;
    if num_sections == 0
        || num_sections > MAX_SECTIONS
        || !(opt_fixed..=MAX_OPT_HEADER).contains(&opt_size)
    {
        return None;
    }

    // 3. PE32+ (112 B) or PE32 (96 B) OptionalHeader fixed fields.
    let opt_addr = nt_addr.checked_add(24)?;
    let mut opt = [0u8; 112];
    if !read(opt_addr, &mut opt[..opt_fixed]) || rd_u16(&opt, 0) != want_magic {
        return None;
    }
    let section_align = rd_u32(&opt, 32) as u64;
    let size_of_image = rd_u32(&opt, 56) as u64;
    let checksum = rd_u32(&opt, 64);
    if !(PAGE_SIZE..=MAX_IMAGE_SIZE).contains(&size_of_image) {
        return None;
    }
    let image_end = image_base.checked_add(size_of_image)?;
    let num_data_dirs = rd_u32(&opt, opt_fixed - 4) as usize;

    let mut header_hash = 0xcbf2_9ce4_8422_2325u64;
    header_hash = fnv1a_update(header_hash, &nt);
    header_hash = fnv1a_update(header_hash, &opt[..opt_fixed]);

    // 4. Section headers: collect read-only & immutable executable sections and
    //    subtract any page overlapping a writable section.
    let mut exec_ranges = Vec::new();
    let mut code_ranges = Vec::new();
    let mut readonly_ranges = Vec::new();
    if section_align >= PAGE_SIZE {
        let sec_base = opt_addr.checked_add(opt_size as u64)?;
        let mut rw_pages = Vec::new();
        let mut sh = [0u8; 40];
        for i in 0..num_sections {
            let addr = sec_base.checked_add((i as u64) * 40)?;
            if !read(addr, &mut sh) {
                return None;
            }
            header_hash = fnv1a_update(header_hash, &sh);
            let vsize = rd_u32(&sh, 8) as u64;
            let va = rd_u32(&sh, 12) as u64;
            let rsize = rd_u32(&sh, 16) as u64;
            let ch = rd_u32(&sh, 36);
            let span = if vsize != 0 { vsize } else { rsize };
            if va == 0 || span == 0 || va >= size_of_image {
                continue;
            }
            let end_rva = va.saturating_add(span).min(size_of_image);
            let start = image_base + va;
            let end = image_base + end_rva;
            if (ch & IMAGE_SCN_MEM_EXECUTE != 0) && (ch & IMAGE_SCN_MEM_DISCARDABLE == 0) {
                code_ranges.push(AddrRange::new(start, end));
            }
            if ch & IMAGE_SCN_MEM_WRITE != 0 || sh[..8].starts_with(b".idata\0") {
                let p0 = start & !PAGE_MASK;
                let p1 = end.saturating_add(PAGE_MASK) & !PAGE_MASK;
                rw_pages.push(AddrRange::new(p0, p1));
            } else {
                if (ch & IMAGE_SCN_MEM_READ != 0)
                    && (ch & IMAGE_SCN_MEM_EXECUTE == 0)
                    && (ch & IMAGE_SCN_MEM_DISCARDABLE == 0)
                {
                    readonly_ranges.push(AddrRange::new(start, end));
                }
                if (ch & IMAGE_SCN_MEM_EXECUTE != 0) && (ch & IMAGE_SCN_MEM_DISCARDABLE == 0) {
                    exec_ranges.push(AddrRange::new(start, end));
                }
            }
        }
        // Exclude the Import Address Table (`DataDirectory[12]`) and Delay-Import
        // (`DataDirectory[13]`) pages: Wine's loader writes them via
        // `VirtualProtect(RW)` during `LdrLoadDll` / delay-load resolution, and
        // hooks patch IAT slots at runtime. Keeping them out of `readonly_ranges`
        // avoids false full-cache flushes on dynamic `LoadLibrary` calls.
        let read_dir = |index: usize| -> Option<(u64, u64)> {
            let off = opt_fixed + index * 8;
            if num_data_dirs <= index || opt_size < off + 8 {
                return None;
            }
            let mut dd = [0u8; 8];
            if !read(opt_addr.checked_add(off as u64)?, &mut dd) {
                return None;
            }
            let (rva, sz) = (rd_u32(&dd, 0) as u64, rd_u32(&dd, 4) as u64);
            (rva != 0 && sz != 0).then_some((rva, sz))
        };
        for index in [IAT_DIR_INDEX, DELAY_IMPORT_DIR_INDEX] {
            if let Some((rva, sz)) = read_dir(index).filter(|&(rva, _)| rva < size_of_image) {
                let end_rva = rva.saturating_add(sz).min(size_of_image);
                let p0 = (image_base + rva) & !PAGE_MASK;
                let p1 = (image_base + end_rva).saturating_add(PAGE_MASK) & !PAGE_MASK;
                rw_pages.push(AddrRange::new(p0, p1));
            }
        }
        // Managed (.NET / ReadyToRun) PE (`DataDirectory[14]` COM descriptor):
        // CoreCLR owns its sections and patches R2R fixup tables via
        // `VirtualProtect`, so claim no readonly pages. `exec_ranges` stay for
        // `.armorcache`.
        if read_dir(CLR_RUNTIME_DIR_INDEX).is_some() {
            readonly_ranges.clear();
        }
        normalize_ranges(&mut exec_ranges);
        normalize_ranges(&mut code_ranges);
        normalize_ranges(&mut readonly_ranges);
        normalize_ranges(&mut rw_pages);
        for rw in rw_pages {
            subtract_interval(&mut exec_ranges, rw.start, rw.end);
            subtract_interval(&mut readonly_ranges, rw.start, rw.end);
        }
    }

    // 5. x64 `.pdata` coverage (PE32+ only; managed images make no claim).
    let unwind_ranges = if is_pe64 {
        parse_unwind_ranges(
            image_base,
            size_of_image,
            opt_addr,
            opt_size,
            num_data_dirs,
            &read,
        )
    } else {
        None
    };

    // 6. Optional `/volatileMetadata` from DataDirectory[10]
    // (`IMAGE_LOAD_CONFIG_DIRECTORY64` for PE32+, `IMAGE_LOAD_CONFIG_DIRECTORY32` for PE32).
    let (metadata_ranges, volatile_ranges) = parse_volatile_metadata(
        is_pe64,
        image_base,
        image_end,
        size_of_image,
        opt_addr,
        opt_size,
        num_data_dirs,
        &read,
    )
    .unwrap_or_default();

    for r in &metadata_ranges {
        header_hash = fnv1a_update(header_hash, &(r.start - image_base).to_le_bytes());
        header_hash = fnv1a_update(header_hash, &(r.end - image_base).to_le_bytes());
    }
    for r in &volatile_ranges {
        header_hash = fnv1a_update(header_hash, &(r.start - image_base).to_le_bytes());
    }

    Some(ModuleHints {
        base: image_base,
        end: image_end,
        identity: PeIdentity {
            image_base,
            time_date_stamp,
            size_of_image: size_of_image as u32,
            checksum,
            header_hash,
        },
        exec_ranges,
        code_ranges,
        readonly_ranges,
        metadata_ranges,
        volatile_ranges,
        frame_ranges: Vec::new(),
        frame_derived_ranges: Vec::new(),
        unwind_ranges,
    })
}

/// The code a PE32+ image's `.pdata` (`DataDirectory[3]`) functions cover,
/// sorted and merged (`ModuleHints::unwind_ranges`). `None` for a managed
/// image (`DataDirectory[14]`) or an unreadable or oversized directory;
/// empty without the directory.
fn parse_unwind_ranges(
    image_base: u64,
    size_of_image: u64,
    opt_addr: u64,
    opt_size: usize,
    num_data_dirs: usize,
    read: &impl Fn(u64, &mut [u8]) -> bool,
) -> Option<Arc<[AddrRange]>> {
    const OPT_FIXED: usize = 112;
    let dir = |index: usize| -> Option<Option<(u64, u64)>> {
        let off = OPT_FIXED + index * 8;
        if num_data_dirs <= index || opt_size < off + 8 {
            return Some(None);
        }
        let mut dd = [0u8; 8];
        if !read(opt_addr.checked_add(off as u64)?, &mut dd) {
            return None;
        }
        let (rva, sz) = (rd_u32(&dd, 0) as u64, rd_u32(&dd, 4) as u64);
        Some((rva != 0 && sz != 0).then_some((rva, sz)))
    };
    if dir(CLR_RUNTIME_DIR_INDEX)?.is_some() {
        return None;
    }
    let Some((rva, size)) = dir(EXCEPTION_DIR_INDEX)? else {
        return Some(Arc::from(Vec::new()));
    };
    if size > MAX_PDATA_BYTES || rva.checked_add(size)? > size_of_image {
        return None;
    }
    // Coalesce sorted PE32+ `.pdata` entries on the fly (avoids multi-MiB
    // transient allocation and sorting on large binaries); fall back to full
    // `normalize_ranges` only if an out-of-order entry is encountered.
    let mut ranges: Vec<AddrRange> = Vec::new();
    let mut sorted = true;
    let mut prev_start = 0u64;
    let mut buf = [0u8; 12 * 128]; // Small: the DLLs have no `__chkstk`.
    let total = size - size % 12;
    let mut at = 0u64;
    while at < total {
        let n = (total - at).min(buf.len() as u64) as usize;
        if !read(image_base + rva + at, &mut buf[..n]) {
            return None;
        }
        for e in buf[..n].as_chunks::<12>().0 {
            let (begin, end) = (rd_u32(e, 0) as u64, rd_u32(e, 4) as u64);
            if begin < end && end <= size_of_image {
                let r = AddrRange::new(image_base + begin, image_base + end);
                if !sorted {
                    ranges.push(r);
                } else if let Some(last) = ranges.last_mut() {
                    if r.start < prev_start {
                        sorted = false;
                        ranges.push(r);
                    } else if r.start <= last.end {
                        if r.end > last.end {
                            last.end = r.end;
                        }
                    } else {
                        ranges.push(r);
                    }
                } else {
                    ranges.push(r);
                }
                prev_start = r.start;
            }
        }
        at += n as u64;
    }
    if !sorted {
        normalize_ranges(&mut ranges);
    }
    Some(Arc::from(ranges))
}

/// Fold externally supplied frame-proof ranges into `identity.header_hash` so
/// `.armorcache` files compiled with different `armor-pdata` hints never mix.
pub fn fold_frame_hints(module: &mut ModuleHints) {
    if module.frame_ranges.is_empty() && module.frame_derived_ranges.is_empty() {
        return;
    }
    let mut h = fnv1a_update(module.identity.header_hash, b"armor-pdata/1");
    for (tag, list) in [
        (1u8, &module.frame_ranges),
        (2u8, &module.frame_derived_ranges),
    ] {
        h = fnv1a_update(h, &[tag]);
        for r in list {
            h = fnv1a_update(h, &r.start.wrapping_sub(module.base).to_le_bytes());
            h = fnv1a_update(h, &r.end.wrapping_sub(module.base).to_le_bytes());
        }
    }
    module.identity.header_hash = h;
}

#[allow(clippy::too_many_arguments)]
fn parse_volatile_metadata(
    is_pe64: bool,
    image_base: u64,
    image_end: u64,
    size_of_image: u64,
    opt_addr: u64,
    opt_size: usize,
    num_data_dirs: usize,
    read: &impl Fn(u64, &mut [u8]) -> bool,
) -> Option<(Vec<AddrRange>, Vec<AddrRange>)> {
    let opt_fixed = if is_pe64 { 112 } else { 96 };
    let lc_min_size = if is_pe64 {
        LOAD_CONFIG_MIN_SIZE_64
    } else {
        LOAD_CONFIG_MIN_SIZE_32
    };
    let vmp_off = if is_pe64 {
        VOLATILE_METADATA_PTR_OFF_64
    } else {
        VOLATILE_METADATA_PTR_OFF_32
    };
    let dir_off = opt_fixed + LOAD_CONFIG_DIR_INDEX * 8;
    if num_data_dirs <= LOAD_CONFIG_DIR_INDEX || opt_size < dir_off + 8 {
        return None;
    }
    let mut dd = [0u8; 8];
    if !read(opt_addr.checked_add(dir_off as u64)?, &mut dd) {
        return None;
    }
    let lc_rva = rd_u32(&dd, 0) as u64;
    if lc_rva == 0 || lc_rva.checked_add(lc_min_size as u64)? > size_of_image {
        return None;
    }
    let lc_addr = image_base.checked_add(lc_rva)?;
    let mut lc_sz_b = [0u8; 4];
    if !read(lc_addr, &mut lc_sz_b) {
        return None;
    }
    let lc_struct_size = rd_u32(&lc_sz_b, 0);
    if lc_struct_size < lc_min_size {
        return None;
    }
    let vmp = if is_pe64 {
        let mut vmp_b = [0u8; 8];
        if !read(lc_addr.checked_add(vmp_off)?, &mut vmp_b) {
            return None;
        }
        rd_u64(&vmp_b, 0)
    } else {
        let mut vmp_b = [0u8; 4];
        if !read(lc_addr.checked_add(vmp_off)?, &mut vmp_b) {
            return None;
        }
        rd_u32(&vmp_b, 0) as u64
    };
    if vmp < image_base || vmp.checked_add(VOLATILE_METADATA_MIN_SIZE as u64)? > image_end {
        return None;
    }

    let mut vm = [0u8; 24];
    if !read(vmp, &mut vm) {
        return None;
    }
    let vm_size = rd_u32(&vm, 0);
    let acc_rva = rd_u32(&vm, 8) as u64;
    let acc_size = rd_u32(&vm, 12);
    let rng_rva = rd_u32(&vm, 16) as u64;
    let rng_size = rd_u32(&vm, 20);

    if !(VOLATILE_METADATA_MIN_SIZE..=VOLATILE_METADATA_MAX_SIZE).contains(&vm_size)
        || !acc_size.is_multiple_of(4)
        || !rng_size.is_multiple_of(8)
        || rng_size == 0
        || rng_size > MAX_VOLATILE_RANGE_BYTES
        || acc_size > MAX_VOLATILE_ACCESS_BYTES
    {
        return None;
    }
    if rng_rva == 0 || rng_rva.checked_add(rng_size as u64)? > size_of_image {
        return None;
    }
    if acc_size != 0 && (acc_rva == 0 || acc_rva.checked_add(acc_size as u64)? > size_of_image) {
        return None;
    }

    // Read VolatileInfoRangeTable in 512-byte chunks (64 entries/chunk).
    let mut ranges = Vec::with_capacity((rng_size / 8) as usize);
    let mut buf = [0u8; 512];
    let mut off = 0u64;
    while off < rng_size as u64 {
        let chunk = ((rng_size as u64 - off) as usize).min(buf.len());
        if !read(image_base + rng_rva + off, &mut buf[..chunk]) {
            return None;
        }
        let mut i = 0;
        while i + 8 <= chunk {
            let rva = rd_u32(&buf, i) as u64;
            let len = rd_u32(&buf, i + 4) as u64;
            if len != 0 {
                let end_rva = rva.checked_add(len)?;
                if end_rva > size_of_image {
                    return None;
                }
                ranges.push(AddrRange::new(image_base + rva, image_base + end_rva));
            }
            i += 8;
        }
        off += chunk as u64;
    }
    normalize_ranges(&mut ranges);
    if ranges.is_empty() {
        return None;
    }

    // Read VolatileAccessTable in 512-byte chunks (128 RVAs/chunk).
    let mut volatile_pcs = Vec::with_capacity((acc_size / 4) as usize);
    let mut off = 0u64;
    while off < acc_size as u64 {
        let chunk = ((acc_size as u64 - off) as usize).min(buf.len());
        if !read(image_base + acc_rva + off, &mut buf[..chunk]) {
            return None;
        }
        let mut i = 0;
        while i + 4 <= chunk {
            let rva = rd_u32(&buf, i) as u64;
            if rva >= size_of_image {
                return None;
            }
            volatile_pcs.push(image_base + rva);
            i += 4;
        }
        off += chunk as u64;
    }
    volatile_pcs.sort_unstable();
    volatile_pcs.dedup();

    let listed = volatile_pcs
        .iter()
        .filter(|&&pc| {
            let i = ranges.partition_point(|r| r.start <= pc);
            i > 0 && ranges[i - 1].contains(pc)
        })
        .map(|&pc| AddrRange::new(pc, pc + 1))
        .collect();
    Some((subtract_volatile_pcs(&ranges, &volatile_pcs), listed))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn put_u16(img: &mut [u8], off: usize, v: u16) {
        img[off..off + 2].copy_from_slice(&v.to_le_bytes());
    }
    fn put_u32(img: &mut [u8], off: usize, v: u32) {
        img[off..off + 4].copy_from_slice(&v.to_le_bytes());
    }
    fn put_u64(img: &mut [u8], off: usize, v: u64) {
        img[off..off + 8].copy_from_slice(&v.to_le_bytes());
    }

    /// Build a minimal valid mapped PE64 image with `.text` (RX), `.rdata` (R),
    /// `.data` (RW), and optional `/volatileMetadata`.
    fn synthetic_pe64(
        base: u64,
        with_volatile: bool,
        ranges: &[(u32, u32)],
        accesses: &[u32],
    ) -> Vec<u8> {
        let mut img = alloc::vec![0u8; 0x5000];
        img[0] = b'M';
        img[1] = b'Z';
        let lfanew = 0x80usize;
        put_u32(&mut img, 0x3c, lfanew as u32);
        img[lfanew..lfanew + 4].copy_from_slice(b"PE\0\0");
        put_u16(&mut img, lfanew + 4, 0x8664); // AMD64
        put_u16(&mut img, lfanew + 6, 3); // 3 sections
        let opt_size = 0xf0usize;
        put_u16(&mut img, lfanew + 20, opt_size as u16);

        let opt = lfanew + 24;
        put_u16(&mut img, opt, 0x20b); // PE32+
        put_u32(&mut img, opt + 32, 0x1000); // SectionAlignment
        put_u32(&mut img, opt + 56, 0x5000); // SizeOfImage
        put_u32(&mut img, opt + 108, 16); // NumberOfRvaAndSizes

        // Section headers: .text (RX 0x1000..0x2000), .rdata (R 0x2000..0x3800), .data (RW 0x4000..0x4800)
        let sec = opt + opt_size;
        let sections: [(&[u8], u32, u32, u32); 3] = [
            (b".text", 0x1000, 0x1000, IMAGE_SCN_MEM_READ | 0x2000_0000),
            (b".rdata", 0x2000, 0x1800, IMAGE_SCN_MEM_READ),
            (
                b".data",
                0x4000,
                0x0800,
                IMAGE_SCN_MEM_READ | IMAGE_SCN_MEM_WRITE,
            ),
        ];
        for (i, (name, va, vsz, ch)) in sections.iter().enumerate() {
            let o = sec + i * 40;
            img[o..o + name.len()].copy_from_slice(name);
            put_u32(&mut img, o + 8, *vsz);
            put_u32(&mut img, o + 12, *va);
            put_u32(&mut img, o + 16, *vsz);
            put_u32(&mut img, o + 36, *ch);
        }

        if with_volatile {
            let lc_rva = 0x2100usize;
            let vm_rva = 0x2300usize;
            let acc_rva = 0x2400usize;
            let rng_rva = 0x2500usize;
            // DataDirectory[10] = LoadConfig
            put_u32(&mut img, opt + 112 + 10 * 8, lc_rva as u32);
            put_u32(&mut img, opt + 112 + 10 * 8 + 4, 0x140);
            // LoadConfig64
            put_u32(&mut img, lc_rva, 0x140);
            put_u64(&mut img, lc_rva + 0x100, base + vm_rva as u64);
            // IMAGE_VOLATILE_METADATA
            put_u32(&mut img, vm_rva, 24);
            put_u32(&mut img, vm_rva + 4, 0x8002_8002); // real MSVC version format
            put_u32(&mut img, vm_rva + 8, acc_rva as u32);
            put_u32(&mut img, vm_rva + 12, (accesses.len() * 4) as u32);
            put_u32(&mut img, vm_rva + 16, rng_rva as u32);
            put_u32(&mut img, vm_rva + 20, (ranges.len() * 8) as u32);
            for (i, &rva) in accesses.iter().enumerate() {
                put_u32(&mut img, acc_rva + i * 4, rva);
            }
            for (i, &(rva, sz)) in ranges.iter().enumerate() {
                put_u32(&mut img, rng_rva + i * 8, rva);
                put_u32(&mut img, rng_rva + i * 8 + 4, sz);
            }
        }
        img
    }

    fn reader_for(base: u64, img: &[u8]) -> impl Fn(u64, &mut [u8]) -> bool + '_ {
        move |addr, dst| {
            let Some(off) = addr.checked_sub(base) else {
                return false;
            };
            let Some(end) = off.checked_add(dst.len() as u64) else {
                return false;
            };
            if end as usize > img.len() {
                return false;
            }
            dst.copy_from_slice(&img[off as usize..end as usize]);
            true
        }
    }

    #[test]
    fn parses_pe64_readonly_and_volatile_metadata_ranges() {
        let base = 0x1_4000_0000u64;
        let img = synthetic_pe64(
            base,
            true,
            &[(0x1000, 0x100), (0x1200, 0x40)],
            &[0x1020, 0x1000, 0x10ff, 0x1300], // unsorted + boundary edges + outside
        );
        let m = parse_pe_hints(base, reader_for(base, &img)).expect("valid PE64");
        assert_eq!((m.base, m.end), (base, base + 0x5000));
        assert_eq!(
            m.readonly_ranges,
            [AddrRange::new(base + 0x2000, base + 0x3800)]
        );
        assert_eq!(
            m.metadata_ranges,
            [
                AddrRange::new(base + 0x1001, base + 0x1020),
                AddrRange::new(base + 0x1021, base + 0x10ff),
                AddrRange::new(base + 0x1200, base + 0x1240),
            ]
        );
        // The listed accesses inside the ranges, for their fences (FEX patch
        // 0002). 0x1300 lies outside every range: it stays TSO among TSO
        // accesses and needs none.
        assert_eq!(
            m.volatile_ranges,
            [
                AddrRange::new(base + 0x1000, base + 0x1001),
                AddrRange::new(base + 0x1020, base + 0x1021),
                AddrRange::new(base + 0x10ff, base + 0x1100),
            ]
        );
        let mut table = PolicyHintTable::new();
        table.add_module(m);
        assert_eq!(
            table
                .snapshot()
                .volatile_overlapping(base, base + 0x5000)
                .len(),
            3
        );
        table.remove_containing(base);
        assert!(
            table
                .snapshot()
                .volatile_overlapping(base, base + 0x5000)
                .is_empty()
        );
    }

    /// `.pdata` coverage: entries merged, garbage dropped, and the snapshot
    /// reports the code between functions (DRM VMs), not the functions;
    /// i386 and managed images and code outside every module make no claim.
    #[test]
    fn pdata_coverage_gives_no_unwind_ranges() {
        let base = 0x1_4000_0000u64;
        let mut img = synthetic_pe64(base, false, &[], &[]);
        let opt = 0x80 + 24;
        // DataDirectory[3]: 4 RUNTIME_FUNCTIONs at RVA 0x2600.
        put_u32(&mut img, opt + 112 + 3 * 8, 0x2600);
        put_u32(&mut img, opt + 112 + 3 * 8 + 4, 4 * 12);
        for (i, (b, e)) in [
            (0x1000u32, 0x1100u32),
            (0x1100, 0x1180),
            (0x1400, 0x1500),
            (0x9000, 0x9100),
        ]
        .iter()
        .enumerate()
        {
            put_u32(&mut img, 0x2600 + i * 12, *b);
            put_u32(&mut img, 0x2600 + i * 12 + 4, *e);
        }
        let m = parse_pe_hints(base, reader_for(base, &img)).expect("valid PE64");
        let cover = m.unwind_ranges.clone().expect("x64 image");
        // Adjacent functions merge; the entry past SizeOfImage is dropped.
        assert_eq!(
            &*cover,
            [
                AddrRange::new(base + 0x1000, base + 0x1180),
                AddrRange::new(base + 0x1400, base + 0x1500),
            ]
        );
        let mut table = PolicyHintTable::new();
        table.add_module(m);
        let snap = table.snapshot();
        assert_eq!(
            snap.no_unwind_ranges(base + 0x1100, base + 0x1600),
            [
                AddrRange::new(base + 0x1180, base + 0x1400),
                AddrRange::new(base + 0x1500, base + 0x1600),
            ]
        );
        assert!(
            snap.no_unwind_ranges(base + 0x1010, base + 0x1080)
                .is_empty()
        );
        // Spanning the module's end merges uncovered in-module code with the
        // anonymous RWX range outside it.
        assert_eq!(
            snap.no_unwind_ranges(base + 0x4ff0, base + 0x5010),
            [AddrRange::new(base + 0x4ff0, base + 0x5010)]
        );
        // Anonymous VirtualAlloc RWX code outside any loaded PE module has no
        // `.pdata` and must be treated as unwindless once x64 PEs are tracked.
        assert_eq!(
            snap.no_unwind_ranges(base + 0x6000, base + 0x6010),
            [AddrRange::new(base + 0x6000, base + 0x6010)]
        );
        assert_eq!(
            snap.no_unwind_ranges(base - 0x10, base - 4),
            [AddrRange::new(base - 0x10, base - 4)]
        );
        // No directory: a PE32+ image covers nothing.
        let bare = synthetic_pe64(base, false, &[], &[]);
        let m = parse_pe_hints(base, reader_for(base, &bare)).unwrap();
        assert_eq!(m.unwind_ranges.as_deref(), Some(&[][..]));
        // Managed (.NET): no claim even alongside a native x64 PE module.
        let managed_base = base + 0x10_0000;
        let mut managed_img = synthetic_pe64(managed_base, false, &[], &[]);
        put_u32(&mut managed_img, opt + 112 + 14 * 8, 0x2700);
        put_u32(&mut managed_img, opt + 112 + 14 * 8 + 4, 0x48);
        let managed = parse_pe_hints(managed_base, reader_for(managed_base, &managed_img)).unwrap();
        assert_eq!(managed.unwind_ranges, None);
        // A table with ONLY a managed (or no) module makes no unwindless claim
        // (Linux / WoW64 / bare unit-test caches stay unaffected).
        let mut managed_only = PolicyHintTable::new();
        assert!(
            managed_only
                .snapshot()
                .no_unwind_ranges(0x1000, 0x2000)
                .is_empty()
        );
        managed_only.add_module(managed.clone());
        assert!(
            managed_only
                .snapshot()
                .no_unwind_ranges(0x1000, 0x2000)
                .is_empty()
        );
        // Alongside a native x64 PE, the managed module itself makes no claim
        // while anonymous code outside both still gets unwindless protection.
        table.add_module(managed);
        let snap2 = table.snapshot();
        assert!(
            snap2
                .no_unwind_ranges(managed_base + 0x1000, managed_base + 0x2000)
                .is_empty()
        );
        assert_eq!(
            snap2.no_unwind_ranges(managed_base - 0x100, managed_base + 0x100),
            [AddrRange::new(managed_base - 0x100, managed_base)]
        );
    }

    #[test]
    fn table_splits_readonly_ranges_on_make_writable_and_clears_on_unmap() {
        let base = 0x1_8000_0000u64;
        let img = synthetic_pe64(base, true, &[(0x1000, 0x200)], &[0x1050]);
        let m = parse_pe_hints(base, reader_for(base, &img)).unwrap();
        let mut table = PolicyHintTable::new();
        table.add_module(m);
        assert_eq!(table.counts(), (1, 1, 2));

        // Making the middle page [base+0x2000, base+0x3000) writable before any
        // region compiled with `PROOF_READONLY_PAGE` splits the range with no flush.
        assert_eq!(
            table.make_writable(base + 0x2010, base + 0x2020),
            (true, false)
        );
        let snap = table.snapshot();
        assert_eq!(
            snap.readonly_ranges,
            [AddrRange::new(base + 0x3000, base + 0x3800)]
        );
        // Once RO hints have been cited by a compile, making another RO page writable requests a flush.
        table.mark_all_ro_cached();
        assert_eq!(
            table.make_writable(base + 0x3000, base + 0x3100),
            (true, true)
        );
        // Repeating on an already-writable page is a no-op.
        assert_eq!(
            table.make_writable(base + 0x2000, base + 0x2500),
            (false, false)
        );
        assert_eq!(
            table.make_writable(base + 0x4000, base + 0x4800),
            (false, false)
        );

        // Slicing per-module metadata_ranges returns only intervals overlapping [rip, rip+n).
        let sub = snap.metadata_overlapping(base + 0x1040, base + 0x1060);
        assert_eq!(
            sub,
            [
                AddrRange::new(base + 0x1000, base + 0x1050),
                AddrRange::new(base + 0x1051, base + 0x1200),
            ]
        );
        assert!(
            snap.metadata_overlapping(base + 0x3000, base + 0x3100)
                .is_empty()
        );

        // Unmap clears both readonly and metadata ranges.
        assert_eq!(
            table.remove_containing(base + 0x1000),
            Some((base, base + 0x5000))
        );
        assert_eq!(table.counts(), (0, 0, 0));
    }

    /// Patched code (cross-process write + flush) keeps no metadata over its
    /// pages; other pages and modules keep theirs.
    #[test]
    fn forget_code_drops_metadata_and_listed_pcs_over_patched_pages() {
        let base = 0x1_8000_0000u64;
        let img = synthetic_pe64(base, true, &[(0x1000, 0x2000)], &[0x1050, 0x2050]);
        let m = parse_pe_hints(base, reader_for(base, &img)).unwrap();
        let mut table = PolicyHintTable::new();
        table.add_module(m);
        assert_eq!(
            table
                .snapshot()
                .volatile_overlapping(base, base + 0x5000)
                .len(),
            2
        );
        assert!(table.forget_code(base + 0x1060, base + 0x1068));
        let snap = table.snapshot();
        assert_eq!(
            snap.metadata_overlapping(base, base + 0x5000),
            [
                AddrRange::new(base + 0x2000, base + 0x2050),
                AddrRange::new(base + 0x2051, base + 0x3000),
            ]
        );
        assert_eq!(
            snap.volatile_overlapping(base, base + 0x5000),
            [AddrRange::new(base + 0x2050, base + 0x2051)]
        );
        // Outside every range: nothing changes.
        assert!(!table.forget_code(base + 0x4000, base + 0x4010));
        assert!(!table.forget_code(base + 0x1000, base + 0x1000));
    }

    #[test]
    fn pdata_coalesces_sorted_and_handles_out_of_order_entries() {
        let base = 0x1_6000_0000u64;
        let opt = 0x80 + 24;
        // Out-of-order entries with overlaps and nested sub-ranges.
        let mut img = synthetic_pe64(base, false, &[], &[]);
        put_u32(&mut img, opt + 112 + 3 * 8, 0x2600);
        put_u32(&mut img, opt + 112 + 3 * 8 + 4, 5 * 12);
        for (i, (b, e)) in [
            (0x1400u32, 0x1500u32),
            (0x1000, 0x1100),
            (0x1050, 0x1080),
            (0x10f0, 0x1200),
            (0x1480, 0x1600),
        ]
        .iter()
        .enumerate()
        {
            put_u32(&mut img, 0x2600 + i * 12, *b);
            put_u32(&mut img, 0x2600 + i * 12 + 4, *e);
        }
        let m = parse_pe_hints(base, reader_for(base, &img)).expect("valid PE64");
        assert_eq!(
            m.unwind_ranges.as_deref(),
            Some(
                &[
                    AddrRange::new(base + 0x1000, base + 0x1200),
                    AddrRange::new(base + 0x1400, base + 0x1600),
                ][..]
            )
        );

        // Multi-module per-module Arc metadata/volatile lookup resolves in O(log M).
        let base2 = 0x1_9000_0000u64;
        let img1 = synthetic_pe64(base, true, &[(0x1000, 0x100)], &[0x1010]);
        let img2 = synthetic_pe64(base2, true, &[(0x1000, 0x200)], &[0x1120]);
        let m1 = parse_pe_hints(base, reader_for(base, &img1)).unwrap();
        let m2 = parse_pe_hints(base2, reader_for(base2, &img2)).unwrap();
        let mut table = PolicyHintTable::new();
        table.add_module(m2);
        table.add_module(m1);
        let snap = table.snapshot();
        assert_eq!(
            snap.volatile_overlapping(base + 0x1000, base + 0x1100),
            [AddrRange::new(base + 0x1010, base + 0x1011)]
        );
        assert_eq!(
            snap.volatile_overlapping(base2 + 0x1000, base2 + 0x1200),
            [AddrRange::new(base2 + 0x1120, base2 + 0x1121)]
        );
        assert!(
            snap.metadata_overlapping(base + 0x5000, base + 0x6000)
                .is_empty()
        );
    }

    #[test]
    fn rejects_malformed_non_pe_and_corrupt_volatile_metadata_cleanly() {
        let base = 0x2_0000_0000u64;
        let junk = alloc::vec![0x90u8; 0x2000];
        assert!(parse_pe_hints(base, reader_for(base, &junk)).is_none());
        assert!(parse_pe_hints(0, reader_for(base, &junk)).is_none());

        // Corrupt VolatileMetadata (like packed/encrypted binaries): PE sections still work,
        // corrupt volatile metadata is safely skipped.
        let mut img = synthetic_pe64(base, true, &[(0x1000, 0x100)], &[0x1010]);
        put_u32(&mut img, 0x2300, 0x3438_3034); // bogus Size
        put_u32(&mut img, 0x2300 + 12, 0x8338_0000); // bogus AccessTableSize
        let m = parse_pe_hints(base, reader_for(base, &img)).expect("sections still parse");
        assert_eq!(
            m.readonly_ranges,
            [AddrRange::new(base + 0x2000, base + 0x3800)]
        );
        assert!(m.metadata_ranges.is_empty());
    }

    #[test]
    fn excludes_iat_pages_from_readonly_ranges() {
        let base = 0x1_4000_0000u64;
        let mut img = synthetic_pe64(base, false, &[], &[]);
        // Point DataDirectory[12] (IAT) inside `.rdata` page [0x2000, 0x3000).
        let opt = 0x80 + 24;
        put_u32(&mut img, opt + 112 + 12 * 8, 0x2040);
        put_u32(&mut img, opt + 112 + 12 * 8 + 4, 0x180);
        let m = parse_pe_hints(base, reader_for(base, &img)).expect("valid PE64");
        // Upper `.rdata` [0x3000, 0x3800) remains RO; IAT page [0x2000, 0x3000) excluded.
        assert_eq!(
            m.readonly_ranges,
            [AddrRange::new(base + 0x3000, base + 0x3800)]
        );
    }

    #[test]
    fn keeps_text_out_of_readonly_ranges() {
        let base = 0x1_4000_0000u64;
        let img = synthetic_pe64(base, false, &[], &[]);
        let m = parse_pe_hints(base, reader_for(base, &img)).expect("valid PE64");
        assert_eq!(
            m.exec_ranges,
            [AddrRange::new(base + 0x1000, base + 0x2000)]
        );
        assert_eq!(
            m.readonly_ranges,
            [AddrRange::new(base + 0x2000, base + 0x3800)]
        );
    }

    #[test]
    fn excludes_delay_iat_pages_from_readonly_ranges() {
        let base = 0x1_4000_0000u64;
        let mut img = synthetic_pe64(base, false, &[], &[]);
        // DataDirectory[13] (Delay-Import) in the upper `.rdata` page [0x3000, 0x4000).
        let opt = 0x80 + 24;
        put_u32(&mut img, opt + 112 + 13 * 8, 0x3100);
        put_u32(&mut img, opt + 112 + 13 * 8 + 4, 0x40);
        let m = parse_pe_hints(base, reader_for(base, &img)).expect("valid PE64");
        assert_eq!(
            m.readonly_ranges,
            [AddrRange::new(base + 0x2000, base + 0x3000)]
        );
    }

    #[test]
    fn managed_pe_has_no_readonly_ranges_but_keeps_exec() {
        let base = 0x1_4000_0000u64;
        let mut img = synthetic_pe64(base, true, &[(0x1000, 0x100)], &[0x1010]);
        // DataDirectory[14] (COM descriptor) marks a .NET / ReadyToRun image.
        let opt = 0x80 + 24;
        put_u32(&mut img, opt + 112 + 14 * 8, 0x2800);
        put_u32(&mut img, opt + 112 + 14 * 8 + 4, 0x48);
        let m = parse_pe_hints(base, reader_for(base, &img)).expect("valid PE64");
        assert!(m.readonly_ranges.is_empty());
        assert_eq!(
            m.exec_ranges,
            [AddrRange::new(base + 0x1000, base + 0x2000)]
        );
        assert!(!m.metadata_ranges.is_empty());
    }

    #[test]
    fn skips_non_x86_pe_images() {
        let base = 0x6fff_fa00_0000u64;
        let mut img = synthetic_pe64(base, false, &[], &[]);
        put_u16(&mut img, 0x80 + 4, 0xaa64); // ARM64 / Wine ARM64EC builtin
        assert!(parse_pe_hints(base, reader_for(base, &img)).is_none());
    }

    #[test]
    fn parses_pe32_i386_readonly_exec_and_excludes_iat_pages() {
        let base = 0x0040_0000u64;
        let mut img = alloc::vec![0u8; 0x5000];
        img[0] = b'M';
        img[1] = b'Z';
        let lfanew = 0x80usize;
        put_u32(&mut img, 0x3c, lfanew as u32);
        img[lfanew..lfanew + 4].copy_from_slice(b"PE\0\0");
        put_u16(&mut img, lfanew + 4, IMAGE_FILE_MACHINE_I386);
        put_u16(&mut img, lfanew + 6, 3);
        let opt_size = 0xe0usize; // 96 + 16 * 8
        put_u16(&mut img, lfanew + 20, opt_size as u16);

        let opt = lfanew + 24;
        put_u16(&mut img, opt, PE32_MAGIC);
        put_u32(&mut img, opt + 32, 0x1000);
        put_u32(&mut img, opt + 56, 0x5000);
        put_u32(&mut img, opt + 92, 16);
        // DataDirectory[12] (IAT) in first page of `.rdata` [0x2000, 0x3000)
        put_u32(&mut img, opt + 96 + 12 * 8, 0x2040);
        put_u32(&mut img, opt + 96 + 12 * 8 + 4, 0x120);

        let sec = opt + opt_size;
        let sections: [(&[u8], u32, u32, u32); 3] = [
            (
                b".text",
                0x1000,
                0x1000,
                IMAGE_SCN_MEM_READ | IMAGE_SCN_MEM_EXECUTE,
            ),
            (b".rdata", 0x2000, 0x1800, IMAGE_SCN_MEM_READ),
            (
                b".data",
                0x4000,
                0x0800,
                IMAGE_SCN_MEM_READ | IMAGE_SCN_MEM_WRITE,
            ),
        ];
        for (i, (name, va, vsz, ch)) in sections.iter().enumerate() {
            let o = sec + i * 40;
            img[o..o + name.len()].copy_from_slice(name);
            put_u32(&mut img, o + 8, *vsz);
            put_u32(&mut img, o + 12, *va);
            put_u32(&mut img, o + 16, *vsz);
            put_u32(&mut img, o + 36, *ch);
        }

        let m = parse_pe_hints(base, reader_for(base, &img)).expect("valid PE32");
        assert_eq!((m.base, m.end), (base, base + 0x5000));
        assert_eq!(
            m.exec_ranges,
            [AddrRange::new(base + 0x1000, base + 0x2000)]
        );
        assert_eq!(
            m.readonly_ranges,
            [AddrRange::new(base + 0x3000, base + 0x3800)]
        );
        assert!(m.metadata_ranges.is_empty());

        // Add PE32 `IMAGE_LOAD_CONFIG_DIRECTORY32` (+0xA0 VolatileMetadataPointer, 32-bit VA)
        // at DataDirectory[10] -> RVA 0x2200, pointing to metadata at RVA 0x2300.
        put_u32(&mut img, opt + 96 + LOAD_CONFIG_DIR_INDEX * 8, 0x2200);
        put_u32(
            &mut img,
            opt + 96 + LOAD_CONFIG_DIR_INDEX * 8 + 4,
            LOAD_CONFIG_MIN_SIZE_32,
        );
        put_u32(&mut img, 0x2200, LOAD_CONFIG_MIN_SIZE_32);
        put_u32(
            &mut img,
            0x2200 + VOLATILE_METADATA_PTR_OFF_32 as usize,
            (base + 0x2300) as u32,
        );
        put_u32(&mut img, 0x2300, 24);
        put_u32(&mut img, 0x2300 + 8, 0x2400); // VolatileAccessTable RVA
        put_u32(&mut img, 0x2300 + 12, 4); // 1 volatile RVA
        put_u32(&mut img, 0x2300 + 16, 0x2410); // VolatileInfoRangeTable RVA
        put_u32(&mut img, 0x2300 + 20, 8); // 1 range
        put_u32(&mut img, 0x2400, 0x1100);
        put_u32(&mut img, 0x2410, 0x1000);
        put_u32(&mut img, 0x2414, 0x0200);

        let m2 = parse_pe_hints(base, reader_for(base, &img)).expect("PE32 with volatileMetadata");
        assert_eq!(
            m2.metadata_ranges,
            [
                AddrRange::new(base + 0x1000, base + 0x1100),
                AddrRange::new(base + 0x1101, base + 0x1200),
            ]
        );
        assert_eq!(
            m2.volatile_ranges,
            [AddrRange::new(base + 0x1100, base + 0x1101)]
        );
    }
}
