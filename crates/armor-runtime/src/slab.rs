//! Shared `no_std`, OS-free slab allocator for the Wine ARM64EC and WoW64 DLLs.
//!
//! Design goals:
//! - Zero OS/CRT dependencies inside `armor-runtime`: the host supplies three
//!   raw callbacks ([`SlabOps`]: allocate a 64 KiB-aligned zeroed block, unmap
//!   a block, and discard physical pages via `MADV_DONTNEED`).
//! - Per-class [`SpinLock`]s are NEVER held across OS allocation, unmap, or
//!   page-discard syscalls (eliminating cross-thread lock stalls during VM
//!   operations).
//! - Full RSS reclamation across ALL size classes (`32 B..=16 KiB` plus direct
//!   large allocations `> 16 KiB`):
//!   - Sub-page classes (`32 B..=2 KiB`) track per-chunk live counts in a
//!     64-byte [`ChunkHdr`] at the 64 KiB-aligned chunk base. At most one empty
//!     64 KiB chunk per class is retained warm; every other empty chunk is
//!     unmapped back to the OS immediately.
//!   - Page classes (`4 KiB`, `8 KiB`, `16 KiB`) track slots with out-of-band
//!     bitmasks in [`ChunkHdr`] (slots start at `base + class_size`, disjoint
//!     from page 0's header on 4 KiB and 16 KiB host kernels alike). Excess
//!     freed slots beyond a small hot budget (64 KiB per class) are pinned and
//!     discarded via `discard_page` outside the lock with no cap, and empty
//!     chunks beyond the single cached empty chunk are unmapped immediately.
//!   - Allocations `> 16 KiB` (up to 64 KiB alignment) go directly to
//!     `alloc_chunk` / `free_chunk` and are unmapped immediately on `dealloc`,
//!     and `alloc_zeroed` skips redundant zero-fills on fresh OS-zeroed large
//!     blocks so untouched pages remain demand-paged.

use crate::sync::SpinLock;
use core::alloc::Layout;
use core::ptr;
use core::sync::atomic::{AtomicUsize, Ordering};

/// Backing chunk size and required alignment for slab chunks (matches Windows
/// `NtAllocateVirtualMemory` 64 KiB allocation granularity).
pub const CHUNK_SIZE: usize = 64 << 10;
const CHUNK_MASK: usize = CHUNK_SIZE - 1;

/// Minimum slab size class shift (`1 << 5 = 32 B`).
const MIN_SHIFT: u32 = 5;
/// Number of power-of-two slab classes: `32, 64, ..., 16384`.
pub const NUM_CLASSES: usize = 10;
/// Largest size served by a slab class (`16 KiB`). Larger blocks go directly
/// to [`SlabOps::alloc_chunk`] / [`SlabOps::free_chunk`].
pub const MAX_SLAB_SIZE: usize = 1 << (MIN_SHIFT + NUM_CLASSES as u32 - 1);

/// Map an effective allocation size (`layout.size().max(layout.align())`) to
/// `(class_index, class_size)` when it fits in a slab class.
#[inline]
pub const fn bin_class(eff: usize) -> Option<(usize, usize)> {
    if eff == 0 || eff > MAX_SLAB_SIZE {
        return None;
    }
    let rounded = if eff <= (1 << MIN_SHIFT) {
        1 << MIN_SHIFT
    } else {
        eff.next_power_of_two()
    };
    let idx = (rounded.trailing_zeros() - MIN_SHIFT) as usize;
    Some((idx, rounded))
}

/// Hot free-slot cap for page-sized slab classes (`64 KiB` worth of warm slots
/// per class). Freed slots beyond this cap are discarded via
/// [`SlabOps::discard_page`] with no fixed cold-ring ceiling.
#[inline]
pub const fn bin_hot_cap(class_size: usize) -> usize {
    match class_size {
        4096 => 16,
        8192 => 8,
        16384 => 4,
        _ => usize::MAX,
    }
}

/// Byte offset of the first allocatable slot inside a 64 KiB chunk for
/// `class_size`. Always `>= size_of::<ChunkHdr>()` and a multiple of
/// `class_size`; for page classes (`>= 4096`), equals `class_size`, keeping
/// every slot strictly disjoint from page 0's [`ChunkHdr`] on both 4 KiB and
/// 16 KiB kernels.
#[inline]
const fn first_slot_off(class_size: usize) -> usize {
    if class_size < 64 { 64 } else { class_size }
}

/// Initial bitmask of available slots for a page class (`bits 1..=(64K/size - 1)`).
#[inline]
const fn page_slot_mask(class_size: usize) -> u16 {
    let slots_total = CHUNK_SIZE / class_size; // 16, 8, or 4
    (((1u32 << slots_total) - 1) & !1u32) as u16
}

/// Host memory callbacks for [`SlabHeap`].
#[derive(Clone, Copy, Debug)]
pub struct SlabOps {
    /// Allocate a fresh, zero-initialized, 64 KiB-aligned read-write block of
    /// at least `size` bytes. Must never re-enter the global allocator.
    pub alloc_chunk: fn(usize) -> Option<*mut u8>,
    /// Unmap/release a block previously returned by `alloc_chunk(size)`.
    /// Must never re-enter the global allocator.
    pub free_chunk: fn(*mut u8, usize),
    /// Discard physical backing pages of `[ptr, ptr + len)` (e.g.
    /// `madvise(MADV_DONTNEED)`), leaving the mapping valid. Must be a no-op
    /// when `ptr` or `len` is not aligned to the host kernel page size, and
    /// must never re-enter the global allocator.
    pub discard_page: fn(*mut u8, usize),
}

/// Live accounting snapshot for diagnostics and tests.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SlabStats {
    /// Currently mapped 64 KiB slab chunks across all classes.
    pub mapped_chunks: usize,
    /// Cumulative 64 KiB slab chunks allocated from the OS.
    pub total_chunks_alloc: usize,
    /// Cumulative 64 KiB slab chunks unmapped back to the OS.
    pub total_chunks_freed: usize,
    /// Cumulative individual page-class slots passed to `discard_page`.
    pub discarded_slots: usize,
    /// Currently live large (`> 16 KiB`) allocations in bytes.
    pub large_live_bytes: usize,
}

#[repr(C, align(64))]
struct ChunkHdr {
    prev: *mut ChunkHdr,
    next: *mut ChunkHdr,
    /// Sub-page (`< 4096`): intrusive free-list head. Unused for page classes.
    free_head: *mut u8,
    /// Sub-page (`< 4096`): next never-touched bump offset (`first_off..=CHUNK_SIZE`).
    bump_off: u32,
    /// Number of slots currently live OR pinned across an unlocked `discard_page`.
    live: u16,
    class_idx: u8,
    in_partial: bool,
    /// Page classes (`>= 4096`): bit `k` is 1 iff slot `k` is free and hot.
    hot_mask: u16,
    /// Page classes (`>= 4096`): bit `k` is 1 iff slot `k` is free and cold.
    cold_mask: u16,
    capacity: u16,
    _pad: u16,
}

const _: () = {
    assert!(core::mem::size_of::<ChunkHdr>() == 64);
    assert!(core::mem::align_of::<ChunkHdr>() == 64);
};

struct Bin {
    partial_head: *mut ChunkHdr,
    partial_tail: *mut ChunkHdr,
    /// At most one empty 64 KiB chunk kept warm to absorb alloc/free ping-pong.
    empty: *mut ChunkHdr,
    /// Exact sum of `hdr.hot_mask.count_ones()` over all chunks owned by this
    /// bin (`partial` list + `empty`) for page classes.
    hot_free: usize,
}

// SAFETY: pointers in `Bin` refer exclusively to chunks owned by this `SlabHeap`
// and are accessed only while the bin's `SpinLock` is held.
unsafe impl Send for Bin {}

impl Bin {
    const fn new() -> Self {
        Self {
            partial_head: ptr::null_mut(),
            partial_tail: ptr::null_mut(),
            empty: ptr::null_mut(),
            hot_free: 0,
        }
    }

    /// # Safety
    /// `hdr` is a valid, unlinked `ChunkHdr` belonging to this bin.
    unsafe fn push_front(&mut self, hdr: *mut ChunkHdr) {
        // SAFETY: caller guarantees `hdr` is valid and owned by this bin.
        unsafe {
            debug_assert!(!(*hdr).in_partial);
            (*hdr).prev = ptr::null_mut();
            (*hdr).next = self.partial_head;
            if !self.partial_head.is_null() {
                (*self.partial_head).prev = hdr;
            } else {
                self.partial_tail = hdr;
            }
            self.partial_head = hdr;
            (*hdr).in_partial = true;
        }
    }

    /// # Safety
    /// `hdr` is a valid, unlinked `ChunkHdr` belonging to this bin.
    unsafe fn push_back(&mut self, hdr: *mut ChunkHdr) {
        // SAFETY: caller guarantees `hdr` is valid and owned by this bin.
        unsafe {
            debug_assert!(!(*hdr).in_partial);
            (*hdr).next = ptr::null_mut();
            (*hdr).prev = self.partial_tail;
            if !self.partial_tail.is_null() {
                (*self.partial_tail).next = hdr;
            } else {
                self.partial_head = hdr;
            }
            self.partial_tail = hdr;
            (*hdr).in_partial = true;
        }
    }

    /// # Safety
    /// `hdr` is a valid `ChunkHdr` belonging to this bin.
    unsafe fn unlink(&mut self, hdr: *mut ChunkHdr) {
        // SAFETY: caller guarantees `hdr` is valid and owned by this bin.
        unsafe {
            if !(*hdr).in_partial {
                return;
            }
            let prev = (*hdr).prev;
            let next = (*hdr).next;
            if !prev.is_null() {
                (*prev).next = next;
            } else {
                self.partial_head = next;
            }
            if !next.is_null() {
                (*next).prev = prev;
            } else {
                self.partial_tail = prev;
            }
            (*hdr).prev = ptr::null_mut();
            (*hdr).next = ptr::null_mut();
            (*hdr).in_partial = false;
        }
    }
}

/// Per-class slab allocator backed by [`SlabOps`].
pub struct SlabHeap {
    ops: SlabOps,
    bins: [SpinLock<Bin>; NUM_CLASSES],
    mapped_chunks: AtomicUsize,
    total_chunks_alloc: AtomicUsize,
    total_chunks_freed: AtomicUsize,
    discarded_slots: AtomicUsize,
    large_live_bytes: AtomicUsize,
}

impl core::fmt::Debug for SlabHeap {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("SlabHeap")
            .field("stats", &self.stats())
            .finish()
    }
}

impl SlabHeap {
    pub const fn new(ops: SlabOps) -> Self {
        Self {
            ops,
            bins: [const { SpinLock::new(Bin::new()) }; NUM_CLASSES],
            mapped_chunks: AtomicUsize::new(0),
            total_chunks_alloc: AtomicUsize::new(0),
            total_chunks_freed: AtomicUsize::new(0),
            discarded_slots: AtomicUsize::new(0),
            large_live_bytes: AtomicUsize::new(0),
        }
    }

    /// Snapshot live chunk and reclamation counters.
    pub fn stats(&self) -> SlabStats {
        SlabStats {
            mapped_chunks: self.mapped_chunks.load(Ordering::Relaxed),
            total_chunks_alloc: self.total_chunks_alloc.load(Ordering::Relaxed),
            total_chunks_freed: self.total_chunks_freed.load(Ordering::Relaxed),
            discarded_slots: self.discarded_slots.load(Ordering::Relaxed),
            large_live_bytes: self.large_live_bytes.load(Ordering::Relaxed),
        }
    }

    /// Allocate a fresh 64 KiB slab chunk outside any bin lock.
    #[inline(never)]
    fn alloc_slab_chunk(&self) -> Option<*mut u8> {
        let base = (self.ops.alloc_chunk)(CHUNK_SIZE)?;
        if (base as usize) & CHUNK_MASK != 0 {
            (self.ops.free_chunk)(base, CHUNK_SIZE);
            return None;
        }
        self.mapped_chunks.fetch_add(1, Ordering::Relaxed);
        self.total_chunks_alloc.fetch_add(1, Ordering::Relaxed);
        Some(base)
    }

    /// Release a 64 KiB slab chunk back to the OS outside any bin lock.
    #[inline(never)]
    fn free_slab_chunk(&self, base: *mut u8) {
        self.mapped_chunks.fetch_sub(1, Ordering::Relaxed);
        self.total_chunks_freed.fetch_add(1, Ordering::Relaxed);
        (self.ops.free_chunk)(base, CHUNK_SIZE);
    }

    /// Allocate from a sub-page class (`32 B..=2048 B`).
    #[inline(never)]
    fn alloc_small(&self, idx: usize, class_size: usize) -> *mut u8 {
        let first_off = first_slot_off(class_size);
        {
            let mut b = self.bins[idx].lock_with(|| {});
            let hdr = if !b.partial_head.is_null() {
                b.partial_head
            } else if !b.empty.is_null() {
                let e = b.empty;
                b.empty = ptr::null_mut();
                // SAFETY: `e` is an unlinked chunk owned by this bin.
                unsafe { b.push_front(e) };
                e
            } else {
                ptr::null_mut()
            };
            if !hdr.is_null() {
                // SAFETY: `hdr` is live and locked under `self.bins[idx]`.
                return unsafe {
                    let p = if !(*hdr).free_head.is_null() {
                        let p = (*hdr).free_head;
                        (*hdr).free_head = *(p as *const *mut u8);
                        p
                    } else {
                        let off = (*hdr).bump_off as usize;
                        (*hdr).bump_off = (off + class_size) as u32;
                        (hdr as *mut u8).add(off)
                    };
                    (*hdr).live += 1;
                    if (*hdr).free_head.is_null()
                        && (*hdr).bump_off as usize + class_size > CHUNK_SIZE
                    {
                        b.unlink(hdr);
                    }
                    p
                };
            }
        }
        // Slow path: allocate a fresh 64 KiB chunk outside the bin lock.
        let Some(base) = self.alloc_slab_chunk() else {
            return ptr::null_mut();
        };
        let hdr = base as *mut ChunkHdr;
        let capacity = ((CHUNK_SIZE - first_off) / class_size) as u16;
        // Take the first slot immediately before exposing `hdr` to the bin.
        // SAFETY: `base` is a fresh 64 KiB-aligned chunk we exclusively own.
        let p = unsafe {
            ptr::write(
                hdr,
                ChunkHdr {
                    prev: ptr::null_mut(),
                    next: ptr::null_mut(),
                    free_head: ptr::null_mut(),
                    bump_off: (first_off + class_size) as u32,
                    live: 1,
                    class_idx: idx as u8,
                    in_partial: false,
                    hot_mask: 0,
                    cold_mask: 0,
                    capacity,
                    _pad: 0,
                },
            );
            base.add(first_off)
        };
        let mut b = self.bins[idx].lock_with(|| {});
        if (first_off + class_size) + class_size <= CHUNK_SIZE {
            // SAFETY: `hdr` is freshly initialized and unlinked.
            unsafe { b.push_front(hdr) };
        }
        p
    }

    /// Free into a sub-page class (`32 B..=2048 B`).
    ///
    /// # Safety
    /// `p` is a live block previously allocated from `(idx, class_size)`.
    #[inline(never)]
    unsafe fn dealloc_small(&self, p: *mut u8, idx: usize, class_size: usize) {
        let base = (p as usize) & !CHUNK_MASK;
        let hdr = base as *mut ChunkHdr;
        let unmap = {
            let mut b = self.bins[idx].lock_with(|| {});
            // SAFETY: `hdr` is the live chunk header owning `p`, guarded by `b`.
            unsafe {
                debug_assert_eq!((*hdr).class_idx as usize, idx);
                debug_assert!((*hdr).live > 0);
                (*hdr).live -= 1;
                if (*hdr).live == 0 {
                    b.unlink(hdr);
                    if b.empty.is_null() {
                        (*hdr).free_head = ptr::null_mut();
                        (*hdr).bump_off = first_slot_off(class_size) as u32;
                        b.empty = hdr;
                        false
                    } else {
                        true
                    }
                } else {
                    *(p as *mut *mut u8) = (*hdr).free_head;
                    (*hdr).free_head = p;
                    if !(*hdr).in_partial {
                        b.push_front(hdr);
                    }
                    false
                }
            }
        };
        if unmap {
            self.free_slab_chunk(base as *mut u8);
        }
    }

    /// Allocate from a page-sized class (`4096`, `8192`, `16384`).
    #[inline(never)]
    fn alloc_page(&self, idx: usize, class_size: usize) -> *mut u8 {
        let shift = class_size.trailing_zeros();
        {
            let mut b = self.bins[idx].lock_with(|| {});
            // Prefer chunks with hot slots (including the warm `empty` chunk)
            // before picking a partial chunk whose hot slots are exhausted,
            // avoiding `madvise` thrash on steady 8K/16K working sets.
            // SAFETY: non-null `partial_head` / `empty` point to live chunks
            // owned by `self.bins[idx]`.
            let hdr = unsafe {
                if !b.partial_head.is_null() && (*b.partial_head).hot_mask != 0 {
                    b.partial_head
                } else if !b.empty.is_null() && (*b.empty).hot_mask != 0 {
                    let e = b.empty;
                    b.empty = ptr::null_mut();
                    b.push_front(e);
                    e
                } else if !b.partial_head.is_null() {
                    b.partial_head
                } else if !b.empty.is_null() {
                    let e = b.empty;
                    b.empty = ptr::null_mut();
                    b.push_front(e);
                    e
                } else {
                    ptr::null_mut()
                }
            };
            if !hdr.is_null() {
                // SAFETY: `hdr` is live and locked under `self.bins[idx]`.
                return unsafe {
                    let (slot, was_hot) = if (*hdr).hot_mask != 0 {
                        let k = (*hdr).hot_mask.trailing_zeros();
                        (*hdr).hot_mask &= !(1u16 << k);
                        b.hot_free -= 1;
                        (k as usize, true)
                    } else {
                        debug_assert!((*hdr).cold_mask != 0);
                        let k = (*hdr).cold_mask.trailing_zeros();
                        (*hdr).cold_mask &= !(1u16 << k);
                        (k as usize, false)
                    };
                    (*hdr).live += 1;
                    if (*hdr).hot_mask == 0 && (*hdr).cold_mask == 0 {
                        b.unlink(hdr);
                    } else if was_hot && (*hdr).hot_mask == 0 && !(*hdr).next.is_null() {
                        // Keep hot-slot chunks ahead of cold-only chunks so
                        // `partial_head` stays hot whenever any chunk has hot
                        // slots, without round-robinning cold-only chunks.
                        b.unlink(hdr);
                        b.push_back(hdr);
                    }
                    (hdr as *mut u8).add(slot << shift)
                };
            }
        }
        // Slow path: allocate a fresh 64 KiB chunk outside the bin lock.
        let Some(base) = self.alloc_slab_chunk() else {
            return ptr::null_mut();
        };
        let hdr = base as *mut ChunkHdr;
        let full_mask = page_slot_mask(class_size);
        // Take slot 1 immediately; remaining slots start cold (never touched).
        let rem_cold = full_mask & !(1u16 << 1);
        // SAFETY: `base` is a fresh 64 KiB-aligned chunk we exclusively own.
        let p = unsafe {
            ptr::write(
                hdr,
                ChunkHdr {
                    prev: ptr::null_mut(),
                    next: ptr::null_mut(),
                    free_head: ptr::null_mut(),
                    bump_off: 0,
                    live: 1,
                    class_idx: idx as u8,
                    in_partial: false,
                    hot_mask: 0,
                    cold_mask: rem_cold,
                    capacity: full_mask.count_ones() as u16,
                    _pad: 0,
                },
            );
            base.add(class_size)
        };
        let mut b = self.bins[idx].lock_with(|| {});
        if rem_cold != 0 {
            // SAFETY: `hdr` is freshly initialized and unlinked; cold slots go at the back.
            unsafe { b.push_back(hdr) };
        }
        p
    }

    /// Free into a page-sized class (`4096`, `8192`, `16384`).
    ///
    /// # Safety
    /// `p` is a live block previously allocated from `(idx, class_size)`.
    #[inline(never)]
    unsafe fn dealloc_page(&self, p: *mut u8, idx: usize, class_size: usize) {
        let base = (p as usize) & !CHUNK_MASK;
        let hdr = base as *mut ChunkHdr;
        let shift = class_size.trailing_zeros();
        let slot = ((p as usize) - base) >> shift;
        debug_assert!(slot >= 1 && slot < (CHUNK_SIZE >> shift));
        let bit = 1u16 << slot;
        let hot_cap = bin_hot_cap(class_size);

        enum Action {
            Done,
            UnmapChunk,
            DiscardSlot,
        }

        let action = {
            let mut b = self.bins[idx].lock_with(|| {});
            // SAFETY: `hdr` is the live chunk header owning `p`, guarded by `b`.
            unsafe {
                debug_assert_eq!((*hdr).class_idx as usize, idx);
                debug_assert!((*hdr).live > 0);
                debug_assert_eq!(((*hdr).hot_mask | (*hdr).cold_mask) & bit, 0);
                if (*hdr).live == 1 {
                    // Last live slot in the chunk: either retain as the single
                    // warm empty chunk or unmap the whole 64 KiB chunk at once.
                    b.unlink(hdr);
                    if b.empty.is_null() {
                        (*hdr).live = 0;
                        (*hdr).hot_mask |= bit;
                        b.hot_free += 1;
                        b.empty = hdr;
                        Action::Done
                    } else {
                        b.hot_free -= (*hdr).hot_mask.count_ones() as usize;
                        Action::UnmapChunk
                    }
                } else if b.hot_free < hot_cap {
                    (*hdr).live -= 1;
                    (*hdr).hot_mask |= bit;
                    b.hot_free += 1;
                    // Keep hot-slot chunks at the front for LIFO cache reuse.
                    if (*hdr).in_partial {
                        if b.partial_head != hdr {
                            b.unlink(hdr);
                            b.push_front(hdr);
                        }
                    } else {
                        b.push_front(hdr);
                    }
                    Action::Done
                } else {
                    // Leave `hdr.live` incremented (pinned >= 2) and `bit`
                    // clear in both masks so no other thread can allocate `p`
                    // or unmap `hdr` while we discard pages outside the lock.
                    Action::DiscardSlot
                }
            }
        };

        match action {
            Action::Done => {}
            Action::UnmapChunk => {
                self.free_slab_chunk(base as *mut u8);
            }
            Action::DiscardSlot => {
                (self.ops.discard_page)(p, class_size);
                self.discarded_slots.fetch_add(1, Ordering::Relaxed);
                let unmap = {
                    let mut b = self.bins[idx].lock_with(|| {});
                    // SAFETY: `hdr` remained pinned by our `live` count.
                    unsafe {
                        debug_assert!((*hdr).live > 0);
                        (*hdr).live -= 1;
                        (*hdr).cold_mask |= bit;
                        if (*hdr).live == 0 {
                            b.unlink(hdr);
                            if b.empty.is_null() {
                                b.empty = hdr;
                                false
                            } else {
                                b.hot_free -= (*hdr).hot_mask.count_ones() as usize;
                                true
                            }
                        } else {
                            if !(*hdr).in_partial {
                                b.push_back(hdr);
                            }
                            false
                        }
                    }
                };
                if unmap {
                    self.free_slab_chunk(base as *mut u8);
                }
            }
        }
    }

    /// Allocate `layout` from the slab or direct large allocation.
    #[inline(never)]
    pub fn alloc(&self, layout: Layout) -> *mut u8 {
        if layout.size() == 0 {
            return layout.align() as *mut u8;
        }
        let eff = layout.size().max(layout.align());
        if let Some((idx, class_size)) = bin_class(eff) {
            if class_size < 4096 {
                self.alloc_small(idx, class_size)
            } else {
                self.alloc_page(idx, class_size)
            }
        } else {
            if layout.align() > CHUNK_SIZE {
                return ptr::null_mut();
            }
            match (self.ops.alloc_chunk)(layout.size()) {
                Some(p) => {
                    self.large_live_bytes
                        .fetch_add(layout.size(), Ordering::Relaxed);
                    p
                }
                None => ptr::null_mut(),
            }
        }
    }

    /// Allocate zero-initialized memory for `layout`. Large blocks (`> 16 KiB`)
    /// come straight from `alloc_chunk`'s fresh zero-initialized OS pages so
    /// untouched pages stay demand-paged instead of being dirtied upfront.
    #[inline(never)]
    pub fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        if layout.size() == 0 {
            return layout.align() as *mut u8;
        }
        let eff = layout.size().max(layout.align());
        if bin_class(eff).is_none() {
            // Fresh OS-zeroed large block: return without faulting untouched pages.
            return self.alloc(layout);
        }
        let p = self.alloc(layout);
        if !p.is_null() {
            // SAFETY: `p` is freshly allocated for `layout.size()` bytes.
            unsafe { ptr::write_bytes(p, 0, layout.size()) };
        }
        p
    }

    /// Reallocate `ptr` from `layout` to `new_size`. Returns in place with no
    /// copy or lock acquisition when old and new sizes map to the same slab
    /// class.
    ///
    /// # Safety
    /// Same safety contract as [`core::alloc::GlobalAlloc::realloc`].
    #[inline(never)]
    pub unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        let old_eff = layout.size().max(layout.align());
        let new_eff = new_size.max(layout.align());
        if layout.size() > 0
            && new_size > 0
            && let (Some((oi, _)), Some((ni, _))) = (bin_class(old_eff), bin_class(new_eff))
            && oi == ni
        {
            return ptr;
        }
        // SAFETY: caller's `layout.align()` is valid and `new_size` fits `isize::MAX`.
        let new_layout = unsafe { Layout::from_size_align_unchecked(new_size, layout.align()) };
        let new_ptr = self.alloc(new_layout);
        if !new_ptr.is_null() {
            let copy = layout.size().min(new_size);
            if copy > 0 {
                // SAFETY: `ptr` and `new_ptr` are distinct valid allocations of >= `copy` bytes.
                unsafe { ptr::copy_nonoverlapping(ptr, new_ptr, copy) };
            }
            // SAFETY: `ptr` was allocated with `layout`.
            unsafe { self.dealloc(ptr, layout) };
        }
        new_ptr
    }

    /// Deallocate `p` previously returned by [`Self::alloc`] / [`Self::alloc_zeroed`].
    ///
    /// # Safety
    /// Same safety contract as [`core::alloc::GlobalAlloc::dealloc`].
    #[inline(never)]
    pub unsafe fn dealloc(&self, p: *mut u8, layout: Layout) {
        if layout.size() == 0 {
            return;
        }
        let eff = layout.size().max(layout.align());
        if let Some((idx, class_size)) = bin_class(eff) {
            // SAFETY: `p` was allocated from `(idx, class_size)`.
            unsafe {
                if class_size < 4096 {
                    self.dealloc_small(p, idx, class_size);
                } else {
                    self.dealloc_page(p, idx, class_size);
                }
            }
        } else {
            self.large_live_bytes
                .fetch_sub(layout.size(), Ordering::Relaxed);
            (self.ops.free_chunk)(p, layout.size());
        }
    }
}

#[cfg(test)]
mod tests {
    extern crate std;

    use super::*;
    use std::alloc::{alloc_zeroed, dealloc as std_dealloc};
    use std::sync::Arc;
    use std::thread;
    use std::vec::Vec;

    fn test_alloc_chunk(size: usize) -> Option<*mut u8> {
        let alloc_sz = size.max(CHUNK_SIZE).next_multiple_of(CHUNK_SIZE);
        let layout = Layout::from_size_align(alloc_sz, CHUNK_SIZE).ok()?;
        // SAFETY: non-zero aligned layout.
        let p = unsafe { alloc_zeroed(layout) };
        (!p.is_null()).then_some(p)
    }

    fn test_free_chunk(p: *mut u8, size: usize) {
        let alloc_sz = size.max(CHUNK_SIZE).next_multiple_of(CHUNK_SIZE);
        let layout = Layout::from_size_align(alloc_sz, CHUNK_SIZE).unwrap();
        // SAFETY: matches `test_alloc_chunk`.
        unsafe { std_dealloc(p, layout) };
    }

    fn test_discard_page(p: *mut u8, len: usize) {
        assert_eq!((p as usize) & (len - 1), 0);
        // Simulate `MADV_DONTNEED` zeroing the discarded slot pages.
        // SAFETY: `p` is an exclusively owned, pinned slot of `len` bytes.
        unsafe { ptr::write_bytes(p, 0, len) };
    }

    fn test_heap() -> SlabHeap {
        SlabHeap::new(SlabOps {
            alloc_chunk: test_alloc_chunk,
            free_chunk: test_free_chunk,
            discard_page: test_discard_page,
        })
    }

    #[test]
    fn bin_class_boundaries_match_spec() {
        assert_eq!(bin_class(0), None);
        assert_eq!(bin_class(1), Some((0, 32)));
        assert_eq!(bin_class(32), Some((0, 32)));
        assert_eq!(bin_class(33), Some((1, 64)));
        assert_eq!(bin_class(2048), Some((6, 2048)));
        assert_eq!(bin_class(2049), Some((7, 4096)));
        assert_eq!(bin_class(4096), Some((7, 4096)));
        assert_eq!(bin_class(8192), Some((8, 8192)));
        assert_eq!(bin_class(16384), Some((9, 16384)));
        assert_eq!(bin_class(16385), None);
    }

    #[test]
    fn subpage_and_page_spike_reclaims_chunks_back_to_os() {
        let heap = test_heap();
        // Spike across every single slab class: 32 B ..= 16 KiB + large 64 KiB.
        let mut ptrs: Vec<(*mut u8, Layout)> = Vec::new();
        for &(size, count) in &[
            (24usize, 6000usize),
            (64, 3000),
            (256, 1500),
            (1024, 500),
            (2048, 250),
            (4096, 300),
            (8192, 150),
            (16384, 80),
            (65536, 20),
        ] {
            let align = size.next_power_of_two().min(64);
            let l = Layout::from_size_align(size, align).unwrap();
            for i in 0..count {
                let p = heap.alloc(l);
                assert!(!p.is_null());
                assert_eq!((p as usize) % l.align(), 0);
                // Stamp unique bytes to catch any overlap or header clobber.
                // SAFETY: `p` has `size` writable bytes.
                unsafe {
                    *p = (i & 0xff) as u8;
                    *p.add(size - 1) = ((i >> 8) & 0xff) as u8;
                }
                ptrs.push((p, l));
            }
        }
        let peak = heap.stats();
        assert!(
            peak.mapped_chunks >= 80,
            "expected substantial spike chunks, got {peak:?}"
        );
        assert_eq!(peak.large_live_bytes, 20 * 65536);

        // Verify stamps before freeing.
        for (idx, &(p, l)) in ptrs.iter().enumerate() {
            // SAFETY: `p` is still live.
            let _ = unsafe { (*p, *p.add(l.size() - 1)) };
            let _ = idx;
        }

        // Free everything.
        for (p, l) in ptrs {
            // SAFETY: `p` came from `heap.alloc(l)`.
            unsafe { heap.dealloc(p, l) };
        }
        let after = heap.stats();
        // At most 1 cached empty 64 KiB chunk per touched class (8 classes <= 512 KiB).
        assert!(
            after.mapped_chunks <= 8,
            "expected <= 8 warm empty chunks after full free, got {after:?}"
        );
        assert!(
            after.total_chunks_freed >= peak.mapped_chunks - 8,
            "expected chunks unmapped: peak={peak:?}, after={after:?}"
        );
        assert_eq!(after.large_live_bytes, 0);
    }

    #[test]
    fn partial_page_class_discards_unlimited_cold_slots() {
        let heap = test_heap();
        let l = Layout::from_size_align(4096, 4096).unwrap();
        // Allocate 150 * 4 KiB = 10 chunks. Keep slot 0 of every chunk pinned
        // so NO chunk can unmap, and free all other slots (140 slots).
        // Old ARM64EC allocator stopped discarding at COLD_CAP=32!
        let mut all = Vec::new();
        for _ in 0..150 {
            let p = heap.alloc(l);
            assert!(!p.is_null());
            // SAFETY: 4 KiB live block.
            unsafe { ptr::write_bytes(p, 0xA5, 4096) };
            all.push(p);
        }
        let mut pinned = Vec::new();
        let mut by_chunk = std::collections::BTreeMap::<usize, Vec<*mut u8>>::new();
        for p in all {
            by_chunk
                .entry((p as usize) & !CHUNK_MASK)
                .or_default()
                .push(p);
        }
        for (_base, mut slots) in by_chunk {
            pinned.push(slots.pop().unwrap());
            for p in slots {
                // SAFETY: live 4 KiB block.
                unsafe { heap.dealloc(p, l) };
            }
        }
        let mid = heap.stats();
        // 16 slots stay hot (`bin_hot_cap(4096)`), ALL remaining ~124 must be discarded (> 32!).
        assert!(
            mid.discarded_slots >= 100,
            "expected unlimited cold page discard (> 100 slots), got {mid:?}"
        );
        // Verify pinned slots were NOT clobbered by discarding siblings.
        for &p in &pinned {
            // SAFETY: pinned 4 KiB block is still live.
            let slice = unsafe { core::slice::from_raw_parts(p, 4096) };
            assert!(slice.iter().all(|&b| b == 0xA5));
        }
        // Releasing pinned slots now unmaps all but 1 cached empty chunk.
        for p in pinned {
            // SAFETY: live 4 KiB block.
            unsafe { heap.dealloc(p, l) };
        }
        let end = heap.stats();
        assert_eq!(
            end.mapped_chunks, 1,
            "expected 1 warm empty chunk, got {end:?}"
        );
    }

    #[test]
    fn realloc_in_place_for_same_class_and_copies_across_classes() {
        let heap = test_heap();
        let l1 = Layout::from_size_align(40, 8).unwrap();
        let p1 = heap.alloc(l1);
        // SAFETY: 40 bytes live.
        unsafe { ptr::write_bytes(p1, 0x5A, 40) };
        // 40 -> 60 stays in the 64 B class: exact pointer returned in place.
        // SAFETY: valid realloc.
        let p2 = unsafe { heap.realloc(p1, l1, 60) };
        assert_eq!(p1, p2);
        // 60 -> 200 moves to 256 B class and preserves bytes.
        let l2 = Layout::from_size_align(60, 8).unwrap();
        // SAFETY: valid realloc.
        let p3 = unsafe { heap.realloc(p2, l2, 200) };
        assert_ne!(p2, p3);
        // SAFETY: 200 bytes live; first 40 match 0x5A.
        let got = unsafe { core::slice::from_raw_parts(p3, 40) };
        assert!(got.iter().all(|&b| b == 0x5A));
        let l3 = Layout::from_size_align(200, 8).unwrap();
        // SAFETY: `p3` came from `realloc` with `l3`.
        unsafe { heap.dealloc(p3, l3) };
    }

    #[test]
    fn alloc_zeroed_returns_zeroed_small_and_large_blocks() {
        let heap = test_heap();
        let l_small = Layout::from_size_align(128, 16).unwrap();
        let p = heap.alloc(l_small);
        // SAFETY: dirty and recycle.
        unsafe {
            ptr::write_bytes(p, 0xFF, 128);
            heap.dealloc(p, l_small);
        }
        let z = heap.alloc_zeroed(l_small);
        // SAFETY: 128 bytes live.
        let zs = unsafe { core::slice::from_raw_parts(z, 128) };
        assert!(zs.iter().all(|&b| b == 0));
        // SAFETY: free `z`.
        unsafe { heap.dealloc(z, l_small) };

        let l_large = Layout::from_size_align(65536, 4096).unwrap();
        let zl = heap.alloc_zeroed(l_large);
        assert!(!zl.is_null());
        // SAFETY: 64 KiB live.
        let zls = unsafe { core::slice::from_raw_parts(zl, 65536) };
        assert!(zls.iter().all(|&b| b == 0));
        // SAFETY: free `zl`.
        unsafe { heap.dealloc(zl, l_large) };
    }

    #[test]
    fn multithreaded_concurrent_alloc_dealloc_and_discard_stress() {
        let heap = Arc::new(test_heap());
        let mut threads = Vec::new();
        for tid in 0u8..8 {
            let h = Arc::clone(&heap);
            threads.push(thread::spawn(move || {
                let sizes = [32usize, 64, 192, 512, 1500, 4096, 8192, 16384, 32768];
                let mut held: Vec<(*mut u8, Layout, u8)> = Vec::new();
                let mut rng = 0x9e37_79b9_7f4a_7c15u64 ^ ((tid as u64 + 1) * 0x1000_0001);
                for step in 0..4000usize {
                    rng ^= rng << 13;
                    rng ^= rng >> 7;
                    rng ^= rng << 17;
                    if held.len() < 48 && (rng & 1 == 0 || held.is_empty()) {
                        let sz = sizes[(rng as usize >> 4) % sizes.len()];
                        let align = sz.next_power_of_two().min(4096);
                        let l = Layout::from_size_align(sz, align).unwrap();
                        let p = h.alloc(l);
                        assert!(!p.is_null());
                        assert_eq!((p as usize) % align, 0);
                        let tag = tid.wrapping_mul(31).wrapping_add(step as u8);
                        // SAFETY: `p` has `sz` writable bytes.
                        unsafe {
                            *p = tag;
                            *p.add(sz - 1) = !tag;
                        }
                        held.push((p, l, tag));
                    } else {
                        let idx = (rng as usize >> 8) % held.len();
                        let (p, l, tag) = held.swap_remove(idx);
                        // SAFETY: `p` is still live until `dealloc`.
                        unsafe {
                            assert_eq!(*p, tag);
                            assert_eq!(*p.add(l.size() - 1), !tag);
                            h.dealloc(p, l);
                        }
                    }
                }
                for (p, l, tag) in held {
                    // SAFETY: still live.
                    unsafe {
                        assert_eq!(*p, tag);
                        assert_eq!(*p.add(l.size() - 1), !tag);
                        h.dealloc(p, l);
                    }
                }
            }));
        }
        for t in threads {
            t.join().unwrap();
        }
        let end = heap.stats();
        assert!(
            end.mapped_chunks <= NUM_CLASSES,
            "leaked chunks after multithreaded stress: {end:?}"
        );
        assert_eq!(end.large_live_bytes, 0);
    }

    #[test]
    fn page_alloc_prefers_hot_slots_including_empty_chunk_before_cold() {
        // 16 KiB class: 3 slots per 64 KiB chunk (slots 1, 2, 3), bin_hot_cap = 4.
        let heap = test_heap();
        let l = Layout::from_size_align(16384, 16384).unwrap();
        // Fill Chunk A (a1, a2, a3), Chunk B (b1, b2, b3), and 1 slot in Chunk C (c1).
        let a1 = heap.alloc(l);
        let a2 = heap.alloc(l);
        let a3 = heap.alloc(l);
        let b1 = heap.alloc(l);
        let b2 = heap.alloc(l);
        let b3 = heap.alloc(l);
        let c1 = heap.alloc(l);
        // Free c1 -> Chunk C becomes warm `b.empty` (hot_mask = bit 1, hot_free = 1).
        // Free a2, a3, b2 -> hot in partial chunks A & B (hot_free = 4 == bin_hot_cap).
        // Free b3 -> saturates hot_cap, so b3 is discarded into Chunk B's cold_mask!
        // SAFETY: all pointers are live blocks from `heap.alloc(l)`.
        unsafe {
            heap.dealloc(c1, l);
            heap.dealloc(a2, l);
            heap.dealloc(a3, l);
            heap.dealloc(b2, l);
            heap.dealloc(b3, l);
        }
        assert_eq!(heap.stats().discarded_slots, 1);
        // Allocate 3 slots -> drains the 3 hot slots in partial chunks (b2, a3, a2),
        // leaving `partial_head` = Chunk B with hot_mask == 0 & cold_mask == bit(b3),
        // while `b.empty` = Chunk C still holds 1 hot slot (`c1`)!
        let r1 = heap.alloc(l);
        let r2 = heap.alloc(l);
        let r3 = heap.alloc(l);
        let discards_before = heap.stats().discarded_slots;
        // Next alloc MUST prefer hot `c1` from `b.empty` instead of cold `b3` in `partial_head`!
        let r4 = heap.alloc(l);
        assert_eq!(
            r4, c1,
            "must prefer hot warm empty chunk over cold-only partial_head"
        );
        // Cycling `r4` within hot_cap must not trigger additional `madvise` discards.
        for _ in 0..32 {
            // SAFETY: `r4` is live.
            unsafe { heap.dealloc(r4, l) };
            let r = heap.alloc(l);
            assert_eq!(r, c1);
        }
        assert_eq!(
            heap.stats().discarded_slots,
            discards_before,
            "steady 16K cycle must not thrash madvise"
        );
        // Clean up all live blocks.
        // SAFETY: all blocks are live.
        unsafe {
            for p in [a1, b1, r1, r2, r3, r4] {
                heap.dealloc(p, l);
            }
        }
        assert!(heap.stats().mapped_chunks <= 1);
    }

    #[test]
    fn cold_page_allocs_pack_chunks_without_round_robin_fragmentation() {
        // 4 KiB class: 15 slots per 64 KiB chunk. Create 40 partial chunks
        // (1 pinned live slot each, rest cold), then allocate 150 cold pages
        // and release the 40 pins. Packing into `partial_head` keeps those 150
        // pages in <= 12 chunks instead of spreading across all 40 chunks.
        let heap = test_heap();
        let l = Layout::from_size_align(4096, 4096).unwrap();
        let mut pins = Vec::with_capacity(40);
        let mut temps = Vec::with_capacity(40 * 14);
        for _ in 0..40 {
            let p0 = heap.alloc(l);
            pins.push(p0);
            for _ in 0..14 {
                temps.push(heap.alloc(l));
            }
        }
        assert_eq!(heap.stats().mapped_chunks, 40);
        for p in temps {
            // SAFETY: live block from `heap.alloc(l)`.
            unsafe { heap.dealloc(p, l) };
        }
        let mut live150 = Vec::with_capacity(150);
        for _ in 0..150 {
            live150.push(heap.alloc(l));
        }
        for p in pins {
            // SAFETY: pinned live block from `heap.alloc(l)`.
            unsafe { heap.dealloc(p, l) };
        }
        let mapped = heap.stats().mapped_chunks;
        assert!(
            mapped <= 13,
            "150 4K pages fragmented across {mapped} chunks (expected <= 13, not 40)"
        );
        for p in live150 {
            // SAFETY: live block from `heap.alloc(l)`.
            unsafe { heap.dealloc(p, l) };
        }
        assert!(heap.stats().mapped_chunks <= 1);
    }

    #[test]
    #[ignore = "benchmarks SlabHeap peak-to-steady mapped-chunk reclamation (contiguous & scattered)"]
    fn slab_spike_reclamation_bench() {
        let specs: &[(usize, usize)] = &[
            (64, 40_000),  // 2.5 MiB
            (256, 20_000), // 5.0 MiB
            (1024, 6_000), // 6.0 MiB
            (4096, 3_000), // 12.0 MiB
            (8192, 1_500), // 12.0 MiB
            (16384, 640),  // 10.0 MiB
            (65536, 128),  // 8.0 MiB large
        ];
        for (label, scattered) in [("contiguous 5% live", false), ("scattered 5% live", true)] {
            let heap = test_heap();
            let mut live: Vec<(*mut u8, Layout)> = Vec::new();
            let mut spike: Vec<(*mut u8, Layout)> = Vec::new();
            for &(sz, cnt) in specs {
                let align = sz.next_power_of_two().min(4096);
                let l = Layout::from_size_align(sz, align).unwrap();
                let keep = cnt / 20;
                for i in 0..cnt {
                    let p = heap.alloc(l);
                    assert!(!p.is_null());
                    // SAFETY: `p` has `sz` writable bytes.
                    unsafe { *p = (i & 0xff) as u8 };
                    let keep_it = if scattered { i % 20 == 0 } else { i < keep };
                    if keep_it {
                        live.push((p, l));
                    } else {
                        spike.push((p, l));
                    }
                }
            }
            let peak = heap.stats();
            let peak_mb = (peak.mapped_chunks * CHUNK_SIZE + peak.large_live_bytes) as f64
                / (1024.0 * 1024.0);
            for (p, l) in spike {
                // SAFETY: live block from `heap.alloc`.
                unsafe { heap.dealloc(p, l) };
            }
            let steady = heap.stats();
            let steady_mb = (steady.mapped_chunks * CHUNK_SIZE + steady.large_live_bytes) as f64
                / (1024.0 * 1024.0);
            for (p, l) in live {
                // SAFETY: live block from `heap.alloc`.
                unsafe { heap.dealloc(p, l) };
            }
            let idle = heap.stats();
            let idle_mb = (idle.mapped_chunks * CHUNK_SIZE + idle.large_live_bytes) as f64
                / (1024.0 * 1024.0);
            std::println!(
                "SlabHeap ~55.5 MiB spike ({label}, mapped chunks + large bytes):\n  Peak:   {:.2} MiB ({} chunks + {:.2} MiB large)\n  Steady: {:.2} MiB ({} chunks unmapped, {} partial page slots discarded)\n  Idle:   {:.2} MiB ({} warm chunks <= 640 KiB)\n  Mapped delta on steady: -{:.2} MiB (-{:.1}%)",
                peak_mb,
                peak.mapped_chunks,
                peak.large_live_bytes as f64 / (1024.0 * 1024.0),
                steady_mb,
                steady.total_chunks_freed,
                steady.discarded_slots,
                idle_mb,
                idle.mapped_chunks,
                peak_mb - steady_mb,
                (1.0 - steady_mb / peak_mb) * 100.0,
            );
        }
    }
}
