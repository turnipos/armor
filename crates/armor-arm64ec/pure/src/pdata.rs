//! PE `.pdata` readable-span helpers, PE32+ header metadata parsing, interval
//! overlap helpers, and the per-module `.pdata` index lifecycle state machine.

use crate::access::{is_readable_prot, is_writable_prot};
use crate::vm_cache::MEM_COMMIT;
use alloc::boxed::Box;
use alloc::collections::BTreeMap;
use alloc::sync::Arc;
use alloc::vec::Vec;
use armor_runtime::sync::SpinLock;

pub const MAX_PDATA_IMAGE_BYTES: usize = 512 << 20;
pub const MAX_PDATA_ENTRIES: usize = 1_048_576;
pub const MAX_PDATA_ANALYZED_PER_MOD: usize = 32_768;

/// Registry slots reserved up front so registering rarely grows the `Vec`.
pub const PD_MODS: usize = 1024;
/// Resets (code or `.pdata` made writable/unreadable after indexing) before a
/// module is given up.
pub const PD_MAX_RESETS: u8 = 8;
/// Failed index builds (protections not final) before a module is given up.
pub const PD_MAX_FAILS: u8 = 32;
/// Images found on demand through `PEB->Ldr` after a registry miss, at most.
pub const PD_MAX_DISCOVER: u64 = 4096;

/// Exact-fit `(frame_ranges, frame_derived_ranges)` for one analysed function.
pub type PdataRanges = Arc<(
    Box<[armor_core::policy::AddrRange]>,
    Box<[armor_core::policy::AddrRange]>,
)>;

/// `None` = analysed with no proof (most functions): no heap allocation.
pub type PdataAnalyzedMap = SpinLock<BTreeMap<u32, (u32, Option<PdataRanges>)>>;

/// A module's `.pdata` index, built lazily on its first query.
#[derive(Debug)]
pub struct PdBuilt {
    pub index: armor_pdata::PdataIndex,
    /// Committed readable spans at build time. A protect that could shrink
    /// them resets the module; unmap and free drop it.
    pub readable: Vec<(u64, u64)>,
    /// `primary_begin_rva -> (primary_end_rva, Some((frame_ranges, frame_derived_ranges)))`.
    pub analyzed: PdataAnalyzedMap,
}

#[derive(Debug)]
pub enum PdState {
    /// Mapped, not indexed. `true`: the last build found code still writable
    /// (loader relocations, CRT pseudo-relocs, DRM unpacking); retry only
    /// after a protect touches the module.
    Pending(bool),
    Built(Arc<PdBuilt>),
    Dead,
}

#[derive(Debug)]
pub struct PdataModule {
    pub base: u64,
    pub end: u64,
    pub stamp: u32,
    /// New on every reset and every protect touching a pending module:
    /// builds and analyses of an older epoch are discarded.
    pub epoch: u64,
    pub resets: u8,
    pub fails: u8,
    pub state: PdState,
}

#[derive(Debug)]
pub enum PdLookup {
    Miss,
    Skip,
    Pending(u64, u64, u64),
    Built(u64, u64, Arc<PdBuilt>),
}

/// Action requested by [`register_step`] so the caller can allocate or drop
/// evicted modules strictly outside the `PDATA` spinlock.
#[derive(Debug, PartialEq, Eq)]
pub enum RegisterNeed {
    Done,
    Evict,
    Grow(usize),
}

/// Walk `[addr, addr + len)` via `query` and collect sorted, coalesced
/// committed non-guard readable VA spans `[start, end)`. Uncommitted, guard,
/// or non-readable gaps are skipped without touching them, and so is a page
/// whose query fails, so one bad page never hides the rest of the image.
pub fn collect_readable_spans_with(
    addr: u64,
    len: usize,
    query: impl Fn(u64) -> Option<(u64, u64, u32, u32)>,
) -> Vec<(u64, u64)> {
    let mut spans: Vec<(u64, u64)> = Vec::new();
    let Some(limit) = addr.checked_add(len as u64) else {
        return spans;
    };
    let mut cur = addr;
    while cur < limit {
        let next = match query(cur) {
            Some((base, size, state, protect)) => {
                let Some(region_end) = base.checked_add(size).filter(|&e| e > cur) else {
                    break;
                };
                let seg_end = region_end.min(limit);
                if state == MEM_COMMIT && is_readable_prot(protect) {
                    match spans.last_mut() {
                        Some(last) if last.1 == cur => last.1 = seg_end,
                        _ => spans.push((cur, seg_end)),
                    }
                }
                seg_end
            }
            None => (cur & !0xfff).saturating_add(0x1000),
        };
        if next <= cur {
            break;
        }
        cur = next;
    }
    spans
}

/// True iff `[va, va + len)` lies wholly inside a single sorted non-overlapping
/// span in `spans`.
pub fn span_contains(spans: &[(u64, u64)], va: u64, len: usize) -> bool {
    if len == 0 {
        return true;
    }
    let Some(end) = va.checked_add(len as u64) else {
        return false;
    };
    let i = spans.partition_point(|&(a, _)| a <= va);
    i > 0 && end <= spans[i - 1].1
}

/// `(SizeOfImage, TimeDateStamp)` of a mapped x86-64 PE32+ image at `base`.
pub fn pe64_meta_with(
    base: u64,
    read_bytes: impl Fn(u64, &mut [u8]) -> bool,
) -> Option<(u64, u32)> {
    let mut dos = [0u8; 0x40];
    if !read_bytes(base, &mut dos) || &dos[..2] != b"MZ" {
        return None;
    }
    let lfanew = u32::from_le_bytes([dos[0x3c], dos[0x3d], dos[0x3e], dos[0x3f]]) as u64;
    if !(0x40..=(1 << 20)).contains(&lfanew) {
        return None;
    }
    let mut nt = [0u8; 24 + 60];
    if !read_bytes(base.checked_add(lfanew)?, &mut nt)
        || &nt[..4] != b"PE\0\0"
        || u16::from_le_bytes([nt[4], nt[5]]) != 0x8664
        || u16::from_le_bytes([nt[24], nt[25]]) != 0x20b
    {
        return None;
    }
    let stamp = u32::from_le_bytes([nt[8], nt[9], nt[10], nt[11]]);
    let size = u32::from_le_bytes([nt[24 + 56], nt[24 + 57], nt[24 + 58], nt[24 + 59]]) as u64;
    (size > 0 && size as usize <= MAX_PDATA_IMAGE_BYTES && base.checked_add(size).is_some())
        .then_some((size, stamp))
}

pub fn overlaps_rva(base: u64, ranges: &[(u32, u32)], lo: u64, hi: u64) -> bool {
    ranges
        .iter()
        .any(|&(s, e)| lo < base + e as u64 && hi > base + s as u64)
}

pub fn overlaps_va(ranges: &[(u64, u64)], lo: u64, hi: u64) -> bool {
    ranges.iter().any(|&(s, e)| lo < e && hi > s)
}

/// True when a protection change on `[a, hi)` to `prot` invalidates a built
/// `.pdata` index (makes any readable span unreadable, or makes any code /
/// read-only section writable).
pub fn protect_is_harmful(b: &PdBuilt, a: u64, hi: u64, prot: u32) -> bool {
    let unreadable = !is_readable_prot(prot);
    let writable = is_writable_prot(prot);
    (unreadable && overlaps_va(&b.readable, a, hi))
        || (writable
            && (overlaps_rva(b.index.base, &b.index.exec, a, hi)
                || overlaps_va(&b.index.readonly, a, hi)))
}

/// True when raw byte writes in `[lo, hi)` overlap code or read-only sections
/// that `.pdata` analysis depended on.
pub fn bytes_changed_is_harmful(b: &PdBuilt, lo: u64, hi: u64) -> bool {
    overlaps_rva(b.index.base, &b.index.exec, lo, hi) || overlaps_va(&b.index.readonly, lo, hi)
}

/// Lock-free-drop step for registering `(base, end, stamp)` into `reg`.
/// Caller loops until `RegisterNeed::Done`, clearing `evicted` / growing `grown`
/// outside any spinlock.
pub fn register_step(
    reg: &mut Vec<PdataModule>,
    evicted: &mut Vec<PdataModule>,
    grown: &mut Vec<PdataModule>,
    base: u64,
    end: u64,
    stamp: u32,
    next_epoch: impl FnOnce() -> u64,
) -> RegisterNeed {
    if reg
        .iter()
        .any(|m| m.base == base && m.end == end && m.stamp == stamp)
    {
        return RegisterNeed::Done;
    }
    let mut i = 0;
    while i < reg.len() && evicted.len() < evicted.capacity() {
        if reg[i].end > base && reg[i].base < end {
            evicted.push(reg.swap_remove(i));
        } else {
            i += 1;
        }
    }
    if reg.iter().any(|m| m.end > base && m.base < end) {
        RegisterNeed::Evict
    } else if reg.len() == reg.capacity() && grown.capacity() <= reg.len() {
        RegisterNeed::Grow((reg.len() * 2).max(PD_MODS))
    } else {
        if reg.len() == reg.capacity() {
            grown.append(reg);
            core::mem::swap(reg, grown);
        }
        reg.push(PdataModule {
            base,
            end,
            stamp,
            epoch: next_epoch(),
            resets: 0,
            fails: 0,
            state: PdState::Pending(false),
        });
        RegisterNeed::Done
    }
}

/// Lock-free-drop step for removing all modules overlapping `[lo, hi)`.
/// Returns `true` if more overlapping modules remain because `evicted` filled.
pub fn drop_step(
    reg: &mut Vec<PdataModule>,
    evicted: &mut Vec<PdataModule>,
    lo: u64,
    hi: u64,
) -> bool {
    let mut i = 0;
    while i < reg.len() && evicted.len() < evicted.capacity() {
        if reg[i].end > lo && reg[i].base < hi {
            evicted.push(reg.swap_remove(i));
        } else {
            i += 1;
        }
    }
    reg.iter().any(|m| m.end > lo && m.base < hi)
}

/// Lock-free-drop step for touching all modules overlapping `[lo, hi)`.
/// Pending modules get a fresh epoch and clear their retry-blocked flag; built
/// modules for which `harmful` holds are reset to `Pending(false)` (or `Dead`
/// after `PD_MAX_RESETS`). Returns `(more, reset_count)`.
pub fn touch_step(
    reg: &mut [PdataModule],
    old: &mut Vec<Arc<PdBuilt>>,
    lo: u64,
    hi: u64,
    harmful: impl Fn(&PdBuilt) -> bool,
    mut next_epoch: impl FnMut() -> u64,
) -> (bool, usize) {
    let mut more = false;
    let mut resets = 0usize;
    for m in reg.iter_mut() {
        if m.end <= lo || m.base >= hi {
            continue;
        }
        let reset = match &m.state {
            PdState::Dead => continue,
            PdState::Pending(_) => false,
            PdState::Built(b) if harmful(b) => true,
            PdState::Built(_) => continue,
        };
        if reset && old.len() == old.capacity() {
            more = true;
            break;
        }
        m.epoch = next_epoch();
        let next = if reset {
            m.resets = m.resets.saturating_add(1);
            resets += 1;
            if m.resets >= PD_MAX_RESETS {
                PdState::Dead
            } else {
                PdState::Pending(false)
            }
        } else {
            PdState::Pending(false)
        };
        if let PdState::Built(b) = core::mem::replace(&mut m.state, next) {
            old.push(b);
        }
    }
    (more, resets)
}

/// Look up the `.pdata` module containing `pc`.
pub fn lookup_module(reg: &[PdataModule], pc: u64) -> PdLookup {
    let Some(m) = reg.iter().find(|m| pc >= m.base && pc < m.end) else {
        return PdLookup::Miss;
    };
    match &m.state {
        PdState::Dead | PdState::Pending(true) => PdLookup::Skip,
        PdState::Pending(false) => PdLookup::Pending(m.base, m.end, m.epoch),
        PdState::Built(b) => PdLookup::Built(m.base, m.epoch, Arc::clone(b)),
    }
}

/// Publish a build result into `reg` iff the module at `base` is still
/// `Pending(false)` at `epoch`.
pub fn publish_module(
    reg: &mut [PdataModule],
    base: u64,
    epoch: u64,
    built: &Result<Arc<PdBuilt>, bool>,
) -> Option<Arc<PdBuilt>> {
    let m = reg
        .iter_mut()
        .find(|m| m.base == base && m.epoch == epoch)?;
    if !matches!(m.state, PdState::Pending(false)) {
        return None;
    }
    let mut keep = None;
    m.state = match built {
        Ok(b) => {
            keep = Some(Arc::clone(b));
            PdState::Built(Arc::clone(b))
        }
        Err(true) => {
            m.fails = m.fails.saturating_add(1);
            if m.fails >= PD_MAX_FAILS {
                PdState::Dead
            } else {
                PdState::Pending(true)
            }
        }
        Err(false) => PdState::Dead,
    };
    keep
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::vm_cache::{
        PAGE_EXECUTE_READ, PAGE_GUARD, PAGE_NOACCESS, PAGE_READONLY, PAGE_READWRITE,
    };

    /// Build a minimal synthetic PE32+ image in memory with `.text`, `.rdata`, `.pdata`.
    fn make_minimal_pe64(base: u64, stamp: u32, size_of_image: u32) -> Vec<u8> {
        let mut img = vec![0u8; 0x3000];
        // DOS header
        img[0..2].copy_from_slice(b"MZ");
        let lfanew: u32 = 0x80;
        img[0x3c..0x40].copy_from_slice(&lfanew.to_le_bytes());
        // PE signature + COFF header
        let nt = lfanew as usize;
        img[nt..nt + 4].copy_from_slice(b"PE\0\0");
        img[nt + 4..nt + 6].copy_from_slice(&0x8664u16.to_le_bytes()); // Machine = AMD64
        img[nt + 6..nt + 8].copy_from_slice(&2u16.to_le_bytes()); // NumberOfSections = 2
        img[nt + 8..nt + 12].copy_from_slice(&stamp.to_le_bytes());
        img[nt + 20..nt + 22].copy_from_slice(&0xf0u16.to_le_bytes()); // SizeOfOptionalHeader
        // Optional header (PE32+)
        let opt = nt + 24;
        img[opt..opt + 2].copy_from_slice(&0x20bu16.to_le_bytes());
        img[opt + 56..opt + 60].copy_from_slice(&size_of_image.to_le_bytes());
        // DataDirectory[3] = Exception Table (.pdata) at opt + 112 + 3*8 = opt + 136
        img[opt + 136..opt + 140].copy_from_slice(&0x2000u32.to_le_bytes()); // RVA
        img[opt + 140..opt + 144].copy_from_slice(&12u32.to_le_bytes()); // Size = 1 RUNTIME_FUNCTION
        // Section headers start at opt + 0xf0
        let sec = opt + 0xf0;
        // Section 0: .text [0x1000, 0x2000) EXEC|READ
        img[sec..sec + 5].copy_from_slice(b".text");
        img[sec + 8..sec + 12].copy_from_slice(&0x1000u32.to_le_bytes()); // VirtualSize
        img[sec + 12..sec + 16].copy_from_slice(&0x1000u32.to_le_bytes()); // VirtualAddress
        img[sec + 36..sec + 40].copy_from_slice(&0x6000_0020u32.to_le_bytes()); // CODE|EXEC|READ
        // Section 1: .rdata [0x2000, 0x3000) READ (non-writable)
        let sec1 = sec + 40;
        img[sec1..sec1 + 6].copy_from_slice(b".rdata");
        img[sec1 + 8..sec1 + 12].copy_from_slice(&0x1000u32.to_le_bytes());
        img[sec1 + 12..sec1 + 16].copy_from_slice(&0x2000u32.to_le_bytes());
        img[sec1 + 36..sec1 + 40].copy_from_slice(&0x4000_0040u32.to_le_bytes()); // INIT|READ
        // One RUNTIME_FUNCTION at 0x2000: Begin=0x1000, End=0x1020, UnwindInfo=0x2100
        img[0x2000..0x2004].copy_from_slice(&0x1000u32.to_le_bytes());
        img[0x2004..0x2008].copy_from_slice(&0x1020u32.to_le_bytes());
        img[0x2008..0x200c].copy_from_slice(&0x2100u32.to_le_bytes());
        // Minimal UNWIND_INFO at 0x2100: version=1, flags=0, prolog=0, codes=0
        img[0x2100] = 0x01;
        let _ = base;
        img
    }

    fn make_built(base: u64) -> Arc<PdBuilt> {
        let img = make_minimal_pe64(base, 0x1234_5678, 0x4000);
        let read = |va: u64, dst: &mut [u8]| {
            let Some(off) = va.checked_sub(base).and_then(|o| usize::try_from(o).ok()) else {
                return false;
            };
            if off.checked_add(dst.len()).is_none_or(|e| e > img.len()) {
                return false;
            }
            dst.copy_from_slice(&img[off..off + dst.len()]);
            true
        };
        let index = armor_pdata::PdataIndex::parse_with_reader(base, read).expect("valid PE");
        Arc::new(PdBuilt {
            index,
            readable: vec![(base, base + 0x3000)],
            analyzed: SpinLock::new(BTreeMap::new()),
        })
    }

    #[test]
    fn collect_readable_spans_coalesces_adjacent_and_skips_gaps() {
        let regions = [
            (0x10_0000u64, 0x1000u64, MEM_COMMIT, PAGE_READONLY),
            (0x10_1000, 0x2000, MEM_COMMIT, PAGE_EXECUTE_READ),
            (0x10_3000, 0x1000, MEM_COMMIT, PAGE_READONLY | PAGE_GUARD),
            (0x10_4000, 0x1000, MEM_COMMIT, PAGE_NOACCESS),
            (0x10_5000, 0x2000, MEM_COMMIT, PAGE_READWRITE),
            (
                0x10_7000,
                0x1000,
                0x2000, /* MEM_RESERVE */
                PAGE_READONLY,
            ),
            // Gap at 0x10_8000 (query returns None -> skip 1 page)
            (0x10_9000, 0x1000, MEM_COMMIT, PAGE_READONLY),
        ];
        let q = |a: u64| {
            regions
                .iter()
                .find(|&&(b, s, _, _)| a >= b && a < b + s)
                .copied()
        };
        let spans = collect_readable_spans_with(0x10_0000, 0xa000, q);
        assert_eq!(
            spans,
            vec![
                (0x10_0000, 0x10_3000),
                (0x10_5000, 0x10_7000),
                (0x10_9000, 0x10_a000),
            ]
        );
        assert!(span_contains(&spans, 0x10_0000, 0x3000));
        assert!(!span_contains(&spans, 0x10_2ff0, 0x20)); // crosses into guard page
        assert!(span_contains(&spans, 0x10_5000, 0)); // empty always ok
        assert!(!span_contains(&spans, u64::MAX, 4)); // overflow rejected
    }

    #[test]
    fn pe64_meta_validates_headers_and_bounds() {
        let base = 0x1_4000_0000u64;
        let img = make_minimal_pe64(base, 0x55aa_1122, 0x4000);
        let read = |va: u64, dst: &mut [u8]| {
            let Some(off) = va.checked_sub(base).and_then(|o| usize::try_from(o).ok()) else {
                return false;
            };
            if off.checked_add(dst.len()).is_none_or(|e| e > img.len()) {
                return false;
            }
            dst.copy_from_slice(&img[off..off + dst.len()]);
            true
        };
        assert_eq!(pe64_meta_with(base, read), Some((0x4000, 0x55aa_1122)));

        // Non-x64 machine rejected (e.g. i386 = 0x014c)
        let mut img32 = img.clone();
        img32[0x84..0x86].copy_from_slice(&0x014cu16.to_le_bytes());
        assert_eq!(
            pe64_meta_with(base, |va, dst| {
                let off = (va - base) as usize;
                dst.copy_from_slice(&img32[off..off + dst.len()]);
                true
            }),
            None
        );

        // Oversized SizeOfImage (> 512 MiB) rejected
        let mut huge = img.clone();
        let too_big = (MAX_PDATA_IMAGE_BYTES as u32) + 0x1000;
        huge[0x80 + 24 + 56..0x80 + 24 + 60].copy_from_slice(&too_big.to_le_bytes());
        assert_eq!(
            pe64_meta_with(base, |va, dst| {
                let off = (va - base) as usize;
                dst.copy_from_slice(&huge[off..off + dst.len()]);
                true
            }),
            None
        );
    }

    #[test]
    fn pdata_registry_lifecycle_build_protect_reset_retry_and_dead() {
        let base = 0x1_4000_0000u64;
        let end = base + 0x4000;
        let mut reg: Vec<PdataModule> = Vec::with_capacity(8);
        let mut evicted: Vec<PdataModule> = Vec::with_capacity(4);
        let mut grown: Vec<PdataModule> = Vec::new();
        let mut epoch = 1u64;
        let mut next_ep = || {
            let e = epoch;
            epoch += 1;
            e
        };

        // 1. Register -> Pending(false)
        assert_eq!(
            register_step(
                &mut reg,
                &mut evicted,
                &mut grown,
                base,
                end,
                0x111,
                &mut next_ep
            ),
            RegisterNeed::Done
        );
        let PdLookup::Pending(b, e, ep1) = lookup_module(&reg, base + 0x1000) else {
            panic!("expected Pending");
        };
        assert_eq!((b, e), (base, end));

        // 2. Publish built index -> Built
        let built = make_built(base);
        assert!(publish_module(&mut reg, base, ep1, &Ok(Arc::clone(&built))).is_some());
        assert!(matches!(
            lookup_module(&reg, base + 0x1000),
            PdLookup::Built(..)
        ));

        // Re-registering same (base, end, stamp) preserves Built index
        assert_eq!(
            register_step(
                &mut reg,
                &mut evicted,
                &mut grown,
                base,
                end,
                0x111,
                &mut next_ep
            ),
            RegisterNeed::Done
        );
        assert!(matches!(
            lookup_module(&reg, base + 0x1000),
            PdLookup::Built(..)
        ));

        // 3. Harmless protect on `.data` [base+0x3000, base+0x4000) keeps Built
        let mut old: Vec<Arc<PdBuilt>> = Vec::with_capacity(4);
        let (more, resets) = touch_step(
            &mut reg,
            &mut old,
            base + 0x3000,
            base + 0x4000,
            |b| protect_is_harmful(b, base + 0x3000, base + 0x4000, PAGE_READWRITE),
            &mut next_ep,
        );
        assert!(!more && resets == 0 && old.is_empty());
        assert!(matches!(
            lookup_module(&reg, base + 0x1000),
            PdLookup::Built(..)
        ));

        // 4. Harmful protect making `.text` writable resets Built -> Pending(false)
        let (more, resets) = touch_step(
            &mut reg,
            &mut old,
            base + 0x1000,
            base + 0x2000,
            |b| protect_is_harmful(b, base + 0x1000, base + 0x2000, PAGE_READWRITE),
            &mut next_ep,
        );
        assert!(!more && resets == 1 && old.len() == 1);
        old.clear();

        // Stale publish with old `ep1` is rejected!
        assert!(publish_module(&mut reg, base, ep1, &Ok(Arc::clone(&built))).is_none());

        // 5. Retryable build failure puts module in Pending(true) -> Skip until next protect
        let PdLookup::Pending(_, _, ep2) = lookup_module(&reg, base + 0x1000) else {
            panic!("expected Pending after reset");
        };
        assert!(publish_module(&mut reg, base, ep2, &Err(true)).is_none());
        assert!(matches!(lookup_module(&reg, base + 0x1000), PdLookup::Skip));

        // Protect touching module unblocks Pending(true) -> Pending(false)
        let (_, resets) = touch_step(
            &mut reg,
            &mut old,
            base + 0x1000,
            base + 0x1100,
            |_| false,
            &mut next_ep,
        );
        assert_eq!(resets, 0);
        assert!(matches!(
            lookup_module(&reg, base + 0x1000),
            PdLookup::Pending(..)
        ));

        // 6. Hitting PD_MAX_RESETS transitions permanently to Dead
        for _ in 1..PD_MAX_RESETS {
            let PdLookup::Pending(_, _, ep) = lookup_module(&reg, base + 0x1000) else {
                panic!("expected Pending");
            };
            assert!(publish_module(&mut reg, base, ep, &Ok(Arc::clone(&built))).is_some());
            let (_, r) = touch_step(
                &mut reg,
                &mut old,
                base + 0x1000,
                base + 0x1100,
                |b| bytes_changed_is_harmful(b, base + 0x1000, base + 0x1100),
                &mut next_ep,
            );
            assert_eq!(r, 1);
            old.clear();
        }
        assert!(matches!(reg[0].state, PdState::Dead));
        assert!(matches!(lookup_module(&reg, base + 0x1000), PdLookup::Skip));

        // 7. Re-registering overlapping module with different stamp evicts Dead module
        assert_eq!(
            register_step(
                &mut reg,
                &mut evicted,
                &mut grown,
                base,
                end,
                0x222,
                &mut next_ep
            ),
            RegisterNeed::Done
        );
        assert_eq!(evicted.len(), 1);
        assert_eq!(evicted[0].stamp, 0x111);
        evicted.clear();
        assert!(matches!(
            lookup_module(&reg, base + 0x1000),
            PdLookup::Pending(..)
        ));

        // 8. drop_step removes overlapping module
        assert!(!drop_step(
            &mut reg,
            &mut evicted,
            base + 0x2000,
            base + 0x2001
        ));
        assert_eq!(evicted.len(), 1);
        assert!(reg.is_empty());
    }
}
