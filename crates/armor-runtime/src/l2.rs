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
pub struct Table {
    slots: Box<[Slot]>,
    mask: usize,
    /// Slots ever used (live + tombstones); writer-side only (atomic so
    /// writers and lock-free readers can share `&Table`).
    used: AtomicUsize,
}

fn hash(g: u64) -> usize {
    (g ^ (g >> 12) ^ (g >> 29)).wrapping_mul(0x9e37_79b9_7f4a_7c15) as usize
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
        Table {
            slots: slots.into_boxed_slice(),
            mask: n - 1,
            used: AtomicUsize::new(0),
        }
    }

    pub fn capacity(&self) -> usize {
        self.mask + 1
    }

    /// Lock-free lookup. A slot is accepted only if its guest tag reads the
    /// same before and after its host word (a tombstone + reuse in between
    /// would pair the key with another region's host).
    pub fn get(&self, guest: u64) -> Option<u64> {
        let mut i = hash(guest) & self.mask;
        for _ in 0..=self.mask {
            let s = &self.slots[i];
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
            i = (i + 1) & self.mask;
        }
        None
    }

    /// Insert or replace (writer side, under CodeLock). Reuses the first
    /// tombstone in the probe chain after confirming `guest` is not already
    /// later in the chain, so repeated SMC invalidations at the same PC stay
    /// O(1) instead of accumulating O(n²) tombstone runs. False when the table
    /// should grow first.
    pub fn insert(&self, guest: u64, host: u64) -> bool {
        let mut i = hash(guest) & self.mask;
        let mut first_tomb: Option<usize> = None;
        for _ in 0..=self.mask {
            let s = &self.slots[i];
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
                    let ts = &self.slots[t];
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
            i = (i + 1) & self.mask;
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
        let mut i = hash(guest) & self.mask;
        for _ in 0..=self.mask {
            let s = &self.slots[i];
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
            i = (i + 1) & self.mask;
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

    pub fn live(&self) -> impl Iterator<Item = (u64, u64)> + '_ {
        self.slots.iter().filter_map(|s| {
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
