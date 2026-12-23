//! The shared guest → host table (spec §3.1–3.2): open addressing,
//! 16-byte `{guest, host}` slots, written under CodeLock, read lock-free.
//! A full table is replaced by a bigger copy; the old one goes to limbo
//! until the next ack round, since readers may still hold it.

use alloc::boxed::Box;
use alloc::vec::Vec;
use core::sync::atomic::{AtomicU64, AtomicUsize, Ordering, fence};

pub const EMPTY: u64 = u64::MAX;
pub const TOMB: u64 = u64::MAX - 1;

#[derive(Debug)]
#[repr(C, align(16))]
pub struct Slot {
    pub guest: AtomicU64,
    pub host: AtomicU64,
}

#[derive(Debug)]
#[repr(C)]
pub struct Table {
    /// Backing array of `cap` slots (`#[repr(C)]` at offset 0 for asm L2 probe).
    pub slots_ptr: *mut Slot,
    /// `cap - 1` (at offset 8 for asm L2 probe).
    pub mask: u64,
    /// Slots ever used (live + tombstones); writer-side only (atomic so
    /// writers and lock-free readers can share `&Table`).
    used: AtomicUsize,
    /// Allocation length for `Drop`.
    cap: usize,
}

// SAFETY: `Table` exclusively owns its `slots_ptr[0..cap]` heap allocation of
// atomic `Slot`s and only frees it in `Drop` after limbo reclamation.
unsafe impl Send for Table {}
// SAFETY: lock-free readers only issue atomic loads on `slots_ptr[0..cap]`.
unsafe impl Sync for Table {}

impl Drop for Table {
    fn drop(&mut self) {
        if !self.slots_ptr.is_null() {
            // SAFETY: `slots_ptr` came from `Box::into_raw(slots.into_boxed_slice())`
            // with length `self.cap`.
            let _ = unsafe {
                Box::from_raw(core::ptr::slice_from_raw_parts_mut(
                    self.slots_ptr,
                    self.cap,
                ))
            };
        }
    }
}

const _: () = {
    assert!(core::mem::offset_of!(Table, slots_ptr) == 0);
    assert!(core::mem::offset_of!(Table, mask) == 8);
    assert!(core::mem::size_of::<Slot>() == 16);
    assert!(core::mem::offset_of!(Slot, guest) == 0);
    assert!(core::mem::offset_of!(Slot, host) == 8);
};

#[inline]
fn hash(g: u64) -> usize {
    crate::crc32c::crc32cx_zero(g) as usize
}

impl Table {
    pub fn new(log2: u32) -> Table {
        let n = 1usize << log2;
        let slots: Vec<Slot> = (0..n)
            .map(|_| Slot {
                guest: AtomicU64::new(EMPTY),
                host: AtomicU64::new(0),
            })
            .collect();
        let slots_ptr = Box::into_raw(slots.into_boxed_slice()) as *mut Slot;
        Table {
            slots_ptr,
            mask: (n - 1) as u64,
            used: AtomicUsize::new(0),
            cap: n,
        }
    }

    #[inline]
    fn slots(&self) -> &[Slot] {
        // SAFETY: `slots_ptr` points to `cap` initialized `Slot`s owned by `self`.
        unsafe { core::slice::from_raw_parts(self.slots_ptr, self.cap) }
    }

    pub fn capacity(&self) -> usize {
        self.cap
    }

    /// Lock-free lookup. A slot is accepted only if its guest tag reads the
    /// same before and after its host word (a tombstone + reuse in between
    /// would pair the key with another region's host).
    pub fn get(&self, guest: u64) -> Option<u64> {
        let mask = self.mask as usize;
        let slots = self.slots();
        let mut i = hash(guest) & mask;
        for _ in 0..=mask {
            let s = &slots[i];
            let g = s.guest.load(Ordering::Acquire);
            if g == EMPTY {
                return None;
            }
            if g == guest {
                let h = s.host.load(Ordering::Acquire);
                if s.guest.load(Ordering::Acquire) == guest {
                    return Some(h);
                }
            }
            i = (i + 1) & mask;
        }
        None
    }

    /// Insert or replace (writer side, under CodeLock). Reuses the first
    /// tombstone in the probe chain after confirming `guest` is not already
    /// later in the chain, so repeated SMC invalidations at the same PC stay
    /// O(1) instead of accumulating O(n²) tombstone runs. False when the table
    /// should grow first.
    pub fn insert(&self, guest: u64, host: u64) -> bool {
        let mask = self.mask as usize;
        let slots = self.slots();
        let mut i = hash(guest) & mask;
        let mut first_tomb: Option<usize> = None;
        for _ in 0..=mask {
            let s = &slots[i];
            let g = s.guest.load(Ordering::Relaxed);
            if g == guest {
                s.host.store(host, Ordering::Release);
                return true;
            }
            if g == TOMB && first_tomb.is_none() {
                first_tomb = Some(i);
            }
            if g == EMPTY {
                if let Some(t) = first_tomb {
                    // `remove` ordered TOMB with SeqCst; writing host then
                    // guest with Release ensures a concurrent reader that saw
                    // the old key and loads this new host will re-read TOMB or
                    // `guest` (not the old key) on its closing Acquire load.
                    let ts = &slots[t];
                    ts.host.store(host, Ordering::Release);
                    ts.guest.store(guest, Ordering::Release);
                    return true;
                }
                let used = self.used.load(Ordering::Relaxed);
                if (used + 1) * 2 > self.capacity() {
                    return false;
                }
                s.host.store(host, Ordering::Relaxed);
                s.guest.store(guest, Ordering::Release);
                self.used.store(used + 1, Ordering::Relaxed);
                return true;
            }
            i = (i + 1) & mask;
        }
        false
    }

    /// Tombstone `guest` only while it still maps to `host` (§3.3 unlink step 2).
    pub fn remove(&self, guest: u64, host: u64) -> bool {
        if self.remove_no_fence(guest, host) {
            fence(Ordering::SeqCst);
            true
        } else {
            false
        }
    }

    /// Tombstone `guest` without issuing a per-entry `SeqCst` fence. Callers
    /// removing a batch under `CodeLock` must issue a single `fence(SeqCst)`
    /// after the batch before releasing `CodeLock` or clearing thread L1s.
    pub fn remove_no_fence(&self, guest: u64, host: u64) -> bool {
        let mask = self.mask as usize;
        let slots = self.slots();
        let mut i = hash(guest) & mask;
        for _ in 0..=mask {
            let s = &slots[i];
            let g = s.guest.load(Ordering::Relaxed);
            if g == EMPTY {
                return false;
            }
            if g == guest {
                if s.host.load(Ordering::Relaxed) == host {
                    s.guest.store(TOMB, Ordering::Release);
                    return true;
                }
                return false;
            }
            i = (i + 1) & mask;
        }
        false
    }

    /// Like [`Self::remove_no_fence`], comparing the 8-byte-aligned entry
    /// address `(s.host & !7) == entry` (ignoring low 3-bit L2 delta/Checked tags).
    pub fn remove_no_fence_masked(&self, guest: u64, entry: u64) -> bool {
        let mask = self.mask as usize;
        let slots = self.slots();
        let mut i = hash(guest) & mask;
        for _ in 0..=mask {
            let s = &slots[i];
            let g = s.guest.load(Ordering::Relaxed);
            if g == EMPTY {
                return false;
            }
            if g == guest {
                if (s.host.load(Ordering::Relaxed) & !7) == entry {
                    s.guest.store(TOMB, Ordering::Release);
                    return true;
                }
                return false;
            }
            i = (i + 1) & mask;
        }
        false
    }

    /// A bigger table with the live entries (tombstones dropped).
    pub fn grown(&self) -> Table {
        let live = self.live().count();
        let mut log2 = self.capacity().trailing_zeros();
        while (live + 1) * 4 > (1 << log2) {
            log2 += 1;
        }
        let t = Table::new(log2.max(self.capacity().trailing_zeros()));
        for (g, h) in self.live() {
            t.insert(g, h);
        }
        t
    }

    /// Pre-size the table in one allocation to accommodate `extra` additional
    /// entries without multiple sequential rehashes during batch warm loads.
    /// Returns `None` if current capacity already fits `used + extra` below 50%.
    pub fn grown_for(&self, extra: usize) -> Option<Table> {
        let used = self.used.load(Ordering::Relaxed);
        if used
            .saturating_add(extra)
            .saturating_add(1)
            .saturating_mul(2)
            <= self.capacity()
        {
            return None;
        }
        let live = self.live().count();
        let target = live.saturating_add(extra).saturating_add(1);
        let mut log2 = self.capacity().trailing_zeros();
        while target.saturating_mul(2) > (1usize << log2) && log2 < 24 {
            log2 += 1;
        }
        let t = Table::new(log2);
        for (g, h) in self.live() {
            t.insert(g, h);
        }
        Some(t)
    }

    pub fn live(&self) -> impl Iterator<Item = (u64, u64)> + '_ {
        self.slots().iter().filter_map(|s| {
            let g = s.guest.load(Ordering::Relaxed);
            (g != EMPTY && g != TOMB).then(|| (g, s.host.load(Ordering::Relaxed)))
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn insert_get_remove_grow() {
        let t = Table::new(4);
        for g in 0..8u64 {
            assert!(t.insert(g * 4096, g + 100));
        }
        assert!(!t.insert(99, 1), "half full");
        assert_eq!(t.get(3 * 4096), Some(103));
        assert!(!t.remove(3 * 4096, 7), "host must match");
        assert!(t.remove(3 * 4096, 103));
        assert_eq!(t.get(3 * 4096), None);
        let g = t.grown();
        assert!(g.capacity() >= 32);
        assert!(g.insert(99, 1));
        assert_eq!(
            (g.get(6 * 4096), g.get(3 * 4096), g.get(99)),
            (Some(106), None, Some(1))
        );
    }

    #[test]
    fn tombstone_reuse_does_not_grow() {
        let t = Table::new(4);
        for i in 0..10_000u64 {
            assert!(t.insert(0x4000, 100 + i), "reinsert failed at {i}");
            assert_eq!(t.get(0x4000), Some(100 + i));
            assert!(t.remove(0x4000, 100 + i));
            assert_eq!(t.get(0x4000), None);
        }
        // Only a single slot in the 16-slot table was ever consumed.
        assert_eq!(t.used.load(Ordering::Relaxed), 1);
    }
}
