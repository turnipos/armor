//! Small exact-lookup maps for compile-time tables. Both only answer
//! `get`/`insert`/`retain`/`clear`, so results never depend on order: they
//! replace `BTreeMap`s whose node allocations and key comparisons were hot.

use alloc::vec;
use alloc::vec::Vec;
use core::hash::{Hash, Hasher};

/// FxHash (rustc's): one multiply per word.
struct Fx(u64);

impl Hasher for Fx {
    fn write(&mut self, bytes: &[u8]) {
        for &b in bytes {
            self.write_u64(b as u64);
        }
    }
    fn write_u8(&mut self, i: u8) {
        self.write_u64(i as u64);
    }
    fn write_u16(&mut self, i: u16) {
        self.write_u64(i as u64);
    }
    fn write_u32(&mut self, i: u32) {
        self.write_u64(i as u64);
    }
    fn write_usize(&mut self, i: usize) {
        self.write_u64(i as u64);
    }
    fn write_u64(&mut self, i: u64) {
        self.0 = (self.0.rotate_left(5) ^ i).wrapping_mul(0x517c_c1b7_2722_0a95);
    }
    fn finish(&self) -> u64 {
        self.0
    }
}

/// Open-addressing hash map (linear probing, power-of-two table, ≤ 50 % full).
#[derive(Clone)]
pub(crate) struct FxMap<K, V> {
    slots: Vec<Option<(K, V)>>,
    len: usize,
    /// Occupied slot indices, so `clear` costs O(len), not O(capacity).
    used: Vec<u32>,
}

impl<K: Hash + Eq + Copy, V: Copy> FxMap<K, V> {
    pub fn new() -> Self {
        FxMap {
            slots: Vec::new(),
            len: 0,
            used: Vec::new(),
        }
    }

    fn slot(&self, k: &K) -> usize {
        let mut h = Fx(0);
        k.hash(&mut h);
        let mask = self.slots.len() - 1;
        let mut i = (h.finish() >> 7) as usize & mask;
        while let Some((sk, _)) = &self.slots[i] {
            if sk == k {
                break;
            }
            i = (i + 1) & mask;
        }
        i
    }

    pub fn get(&self, k: &K) -> Option<&V> {
        if self.len == 0 {
            return None;
        }
        self.slots[self.slot(k)].as_ref().map(|(_, v)| v)
    }

    pub fn insert(&mut self, k: K, v: V) {
        if 2 * (self.len + 1) > self.slots.len() {
            let cap = (2 * self.slots.len()).max(16);
            let old = core::mem::replace(&mut self.slots, vec![None; cap]);
            self.used.clear();
            for (k, v) in old.into_iter().flatten() {
                let i = self.slot(&k);
                self.slots[i] = Some((k, v));
                self.used.push(i as u32);
            }
        }
        let i = self.slot(&k);
        if self.slots[i].is_none() {
            self.len += 1;
            self.used.push(i as u32);
        }
        self.slots[i] = Some((k, v));
    }

    pub fn clear(&mut self) {
        for &i in &self.used {
            self.slots[i as usize] = None;
        }
        self.used.clear();
        self.len = 0;
    }

    /// Copy `src` into `self`, reusing `self`'s buffers when capacity suffices.
    pub fn copy_from(&mut self, src: &Self) {
        self.clear();
        if src.len == 0 {
            return;
        }
        if self.slots.len() == src.slots.len() {
            for &i in &src.used {
                self.slots[i as usize] = src.slots[i as usize];
            }
            self.used.extend_from_slice(&src.used);
            self.len = src.len;
        } else {
            if self.slots.len() < src.slots.len() {
                self.slots.resize(src.slots.len(), None);
            }
            for &i in &src.used {
                if let Some((k, v)) = src.slots[i as usize] {
                    let dst = self.slot(&k);
                    self.slots[dst] = Some((k, v));
                    self.used.push(dst as u32);
                    self.len += 1;
                }
            }
        }
    }
}

/// Unordered association list: tiny tables with cheap `retain`.
#[derive(Clone, Debug, Default)]
pub(crate) struct VecMap<K, V>(Vec<(K, V)>);

impl<K: Eq, V> VecMap<K, V> {
    pub fn new() -> Self {
        VecMap(Vec::new())
    }

    pub fn get(&self, k: &K) -> Option<&V> {
        self.0.iter().find(|e| e.0 == *k).map(|e| &e.1)
    }

    pub fn insert(&mut self, k: K, v: V) {
        match self.0.iter_mut().find(|e| e.0 == k) {
            Some(e) => e.1 = v,
            None => self.0.push((k, v)),
        }
    }

    pub fn retain(&mut self, mut f: impl FnMut(&K, &mut V) -> bool) {
        self.0.retain_mut(|(k, v)| f(k, v));
    }

    pub fn clear(&mut self) {
        self.0.clear();
    }

    pub fn iter(&self) -> core::slice::Iter<'_, (K, V)> {
        self.0.iter()
    }
}

impl<K: Eq + Copy, V: Copy> VecMap<K, V> {
    /// Copy `src` into `self`, reusing `self`'s buffer.
    pub fn copy_from(&mut self, src: &Self) {
        self.0.clear();
        self.0.extend_from_slice(&src.0);
    }
}
