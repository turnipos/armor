//! Armor's private WoW64 heap: shared `no_std` chunk-reclaiming slab allocator
//! (`armor_runtime::slab::SlabHeap`) backed directly by `virt_alloc_high` above
//! 4 GiB, never the process heap and never a pre-committed `RtlCreateHeap`
//! subheap (Wine's `RtlHeap` never decommits a 256 MiB committed subheap,
//! pinning every transient compile/cache/pdata spike permanently in RSS and
//! serializing threads on Wine's heap lock).
//!
//! - Up to 16 KiB: 10 power-of-two slab classes carved from 64 KiB-aligned high
//!   chunks (`MADV_NOHUGEPAGE`). Empty chunks beyond 1 warm chunk per class are
//!   unmapped immediately via `NtFreeVirtualMemory(MEM_RELEASE)`. Excess free
//!   slots in 4/8/16 KiB classes are discarded via raw Linux
//!   `madvise(MADV_DONTNEED)` (guarded by probed host `PAGE_SIZE`).
//! - Above 16 KiB (up to 64 KiB align): direct `virt_alloc_high` / `free`,
//!   unmapped immediately on `dealloc`, with demand-paged `alloc_zeroed`.

use super::host::{free, virt_alloc_high};
use super::nt::NTSTATUS;
use crate::mem::{MEM_COMMIT, MEM_RESERVE, PAGE_READWRITE};
use armor_runtime::slab::{CHUNK_SIZE, SlabHeap, SlabOps};
use core::alloc::{GlobalAlloc, Layout};
use core::sync::atomic::{AtomicUsize, Ordering};

/// Host Linux kernel page size (probed once via read-only `madvise(MADV_NORMAL)`).
static HOST_PAGE_SIZE: AtomicUsize = AtomicUsize::new(0);

fn madvise_raw(addr: u64, len: usize, advice: u64) -> i64 {
    const SYS_MADVISE: u64 = 233;
    let r: i64;
    // SAFETY: plain Linux arm64 `madvise(addr, len, advice)` syscall on memory owned by this process.
    unsafe {
        core::arch::asm!(
            "svc #0",
            in("x8") SYS_MADVISE,
            inlateout("x0") addr => r,
            in("x1") len as u64,
            in("x2") advice,
            options(nostack),
        );
    }
    r
}

fn host_page_size(probe_block: u64) -> usize {
    let cached = HOST_PAGE_SIZE.load(Ordering::Relaxed);
    if cached != 0 {
        return cached;
    }
    const MADV_NORMAL: u64 = 0;
    let base64 = probe_block & !0xffff;
    let ps = if madvise_raw(base64 + 4096, 4096, MADV_NORMAL) == 0 {
        4096
    } else if madvise_raw(base64 + 16384, 16384, MADV_NORMAL) == 0 {
        16384
    } else {
        65536
    };
    HOST_PAGE_SIZE.store(ps, Ordering::Relaxed);
    ps
}

fn madvise_nohugepage(addr: u64, len: usize) {
    const MADV_NOHUGEPAGE: u64 = 15;
    let _ = madvise_raw(addr, len, MADV_NOHUGEPAGE);
}

fn madvise_dontneed(addr: u64, len: usize) {
    const MADV_DONTNEED: u64 = 4;
    let ps = host_page_size(addr);
    if len >= ps && (addr as usize).is_multiple_of(ps) {
        let _ = madvise_raw(addr, len, MADV_DONTNEED);
    }
}

fn alloc_chunk(size: usize) -> Option<*mut u8> {
    let a = virt_alloc_high(size, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE).ok()?;
    madvise_nohugepage(a, size);
    Some(a as *mut u8)
}

fn free_chunk(p: *mut u8, _size: usize) {
    free(p as u64);
}

fn discard_page(p: *mut u8, len: usize) {
    madvise_dontneed(p as u64, len);
}

static SLAB: SlabHeap = SlabHeap::new(SlabOps {
    alloc_chunk,
    free_chunk,
    discard_page,
});

#[derive(Debug)]
pub struct Heap;

impl Heap {
    /// Verify high (`>= 4 GiB`) allocation works, warm `HIGH_EX_SUPPORTED`, and
    /// probe the host page size once in `BTCpuProcessInit`. Fails rather than
    /// falling back to low 32-bit memory.
    pub fn init(&self) -> Result<u64, NTSTATUS> {
        let probe = virt_alloc_high(CHUNK_SIZE, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE)?;
        let _ = host_page_size(probe);
        free(probe);
        Ok(probe)
    }
}

// SAFETY: `SLAB` serves aligned blocks backed solely by `virt_alloc_high` above
// 4 GiB and unmaps/discards reclaimed blocks via `free` / `MADV_DONTNEED`.
unsafe impl GlobalAlloc for Heap {
    #[inline(never)]
    unsafe fn alloc(&self, l: Layout) -> *mut u8 {
        SLAB.alloc(l)
    }

    #[inline(never)]
    unsafe fn alloc_zeroed(&self, l: Layout) -> *mut u8 {
        SLAB.alloc_zeroed(l)
    }

    #[inline(never)]
    unsafe fn realloc(&self, p: *mut u8, l: Layout, new_size: usize) -> *mut u8 {
        // SAFETY: forwarded with identical `GlobalAlloc::realloc` contract.
        unsafe { SLAB.realloc(p, l, new_size) }
    }

    #[inline(never)]
    unsafe fn dealloc(&self, p: *mut u8, l: Layout) {
        // SAFETY: forwarded with identical `GlobalAlloc::dealloc` contract.
        unsafe { SLAB.dealloc(p, l) };
    }
}

#[global_allocator]
pub static HEAP: Heap = Heap;
