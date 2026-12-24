//! Armor's private heap: an `RtlCreateHeap` heap inside one reservation
//! above 4 GiB, never the process heap (the guest may hold its lock, and
//! it can hand out low addresses the 32-bit game needs).

use super::host::{free, virt_alloc_high};
use super::nt::*;
use super::rt::line;
use crate::mem::{MEM_COMMIT, MEM_RESERVE, PAGE_READWRITE, is_high};
use core::sync::atomic::{AtomicPtr, Ordering};

/// Address space for the small-block heap above 4 GiB (Linux demand-pages
/// anonymous `MEM_COMMIT` lazily, so only touched pages consume RSS).
pub const HEAP_RESERVE: usize = 256 << 20;
const HEAP_GROWABLE: u32 = 2;
/// Threshold above which allocations go directly through `virt_alloc_high`
/// (keeps 16–64 KiB allocations like `Thread`'s 16 KiB `l1` table on the
/// 256 MiB high `RtlHeap` instead of burning 64 KiB syscalls, while sending
/// large tables like L2 directly to `virt_alloc_high`).
const LARGE_ALLOC: usize = 128 << 10;
/// `RtlAllocateHeap`'s alignment on 64-bit.
const HEAP_ALIGN: usize = 16;

#[derive(Debug)]
pub struct Heap(AtomicPtr<core::ffi::c_void>);

impl Heap {
    /// Create the heap (once, in `BTCpuProcessInit`). Fails rather than fall
    /// back to low memory.
    pub fn init(&self) -> Result<u64, NTSTATUS> {
        let cur = self.0.load(Ordering::Acquire);
        if !cur.is_null() {
            return Ok(cur as u64);
        }
        let base = virt_alloc_high(HEAP_RESERVE, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE)?;
        // SAFETY: `base` is our fresh high committed block of `HEAP_RESERVE` bytes.
        let h = unsafe {
            RtlCreateHeap(
                HEAP_GROWABLE,
                base as PVOID,
                HEAP_RESERVE,
                HEAP_RESERVE,
                core::ptr::null_mut(),
                core::ptr::null_mut(),
            )
        };
        if h.is_null() || !is_high(h as u64, HEAP_RESERVE as u64) {
            line("heap: RtlCreateHeap rejected handle=")
                .x(h as u64)
                .err();
            free(base);
            return Err(STATUS_NOT_IMPLEMENTED);
        }
        match self.0.compare_exchange(
            core::ptr::null_mut(),
            h,
            Ordering::AcqRel,
            Ordering::Acquire,
        ) {
            Ok(_) => Ok(h as u64),
            Err(won) => Ok(won as u64),
        }
    }

    fn get(&self) -> PVOID {
        self.0.load(Ordering::Acquire)
    }
}

// SAFETY: small blocks come from RtlAllocateHeap above 4 GiB; large blocks
// (`>= LARGE_ALLOC`) come directly from `virt_alloc_high` (64 KiB aligned).
unsafe impl core::alloc::GlobalAlloc for Heap {
    unsafe fn alloc(&self, l: core::alloc::Layout) -> *mut u8 {
        if l.size() >= LARGE_ALLOC && l.align() <= 0x1_0000 {
            return match virt_alloc_high(l.size(), MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE) {
                Ok(a) => a as *mut u8,
                Err(_) => core::ptr::null_mut(),
            };
        }
        let mut heap = self.get();
        if heap.is_null() {
            // Allocated before `BTCpuProcessInit` made the heap (a bug there:
            // it reads only stack buffers first). Make it now rather than
            // fail into `handle_alloc_error`; the 4 GiB wrap guard may then
            // miss its spot and turn itself off.
            heap = match self.init() {
                Ok(h) => h as PVOID,
                Err(_) => return core::ptr::null_mut(),
            };
        }
        if l.align() <= HEAP_ALIGN {
            // SAFETY: a valid heap handle.
            return unsafe { RtlAllocateHeap(heap, 0, l.size()) } as *mut u8;
        }
        // SAFETY: as above; room for the pointer and the alignment slack.
        unsafe {
            let raw = RtlAllocateHeap(heap, 0, l.size() + l.align() + 8) as usize;
            if raw == 0 {
                return core::ptr::null_mut();
            }
            let p = (raw + 8 + l.align() - 1) & !(l.align() - 1);
            *((p - 8) as *mut usize) = raw;
            p as *mut u8
        }
    }

    unsafe fn dealloc(&self, p: *mut u8, l: core::alloc::Layout) {
        if l.size() >= LARGE_ALLOC && l.align() <= 0x1_0000 {
            free(p as u64);
            return;
        }
        let raw = if l.align() <= HEAP_ALIGN {
            p as PVOID
        } else {
            // SAFETY: written by `alloc` just below the block.
            unsafe { *((p as usize - 8) as *const usize) as PVOID }
        };
        // SAFETY: a block of this heap.
        unsafe { RtlFreeHeap(self.get(), 0, raw) };
    }
}

#[global_allocator]
pub static HEAP: Heap = Heap(AtomicPtr::new(core::ptr::null_mut()));
