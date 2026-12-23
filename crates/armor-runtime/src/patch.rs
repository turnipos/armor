//! Patch stores (spec §4.2a): small guest stores into code pages the SMC
//! tracker holds read-only. JIT runtimes and hooks rewrite a call site or
//! co-located data field with one `mov`/`xchg`/`lock cmpxchg` (or coalesced
//! pair store); [`crate::Cache::on_patch_fault`] finishes such a store in the
//! fault handler, on the briefly writable page, instead of giving the whole
//! page back. This module decodes the store forms `armor-core` emits for guest
//! GPR stores and runs them as single host atomics.

use crate::unaligned::{Access, Kind};
use core::sync::atomic::Ordering::SeqCst;
use core::sync::atomic::{AtomicU8, AtomicU16, AtomicU32, AtomicU64};

/// A decoded patchable store instruction.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PatchStore {
    /// Immediate/unscaled/atomic store (`str #imm`, `stur`, `stlur`, `stlr`,
    /// `swpal`, `ld<op>al`, `casal`).
    Single(Access),
    /// Register-offset store `str B/H/W/X Rt, [Rn, Rm{, ext/sh}]`.
    RegOffset {
        size: u32,
        rt: usize,
        rn: usize,
        rm: usize,
        option: u8,
        shift: u32,
    },
    /// Signed-offset non-writeback pair store `stp Wt1, Wt2, [Xn, #imm]` or
    /// `stp Xt1, Xt2, [Xn, #imm]`.
    Pair {
        is64: bool,
        rt: usize,
        rt2: usize,
        rn: usize,
        offset: i64,
    },
}

/// Decode `insn` if it is a guest GPR store `armor-core` emits (`B`/`H`/`W`/`X`):
/// `str` (unsigned immediate or register-offset), `stur`, `stp` (signed offset,
/// no writeback), `stlur`, `stlr`, `swpal`, `ld{add,clr,eor,set}al`, `casal`.
/// Loads, FP/SIMD stores, exclusives, and writeback forms are `None`.
pub fn decode(insn: u32) -> Option<PatchStore> {
    let size = insn >> 30;
    let rn = ((insn >> 5) & 31) as usize;
    let rt = (insn & 31) as usize;
    // str (immediate, unsigned offset): size 111 0 01 00 imm12 Rn Rt
    if insn & 0x3fc0_0000 == 0x3900_0000 {
        let imm12 = ((insn >> 10) & 0xfff) as i64;
        return Some(PatchStore::Single(Access {
            size,
            rt,
            rn,
            offset: imm12 << size,
            kind: Kind::Store,
        }));
    }
    // stur: size 111 0 00 00 0 imm9 00 Rn Rt
    if insn & 0x3fe0_0c00 == 0x3800_0000 {
        let imm9 = ((insn >> 12) & 0x1ff) as i64;
        return Some(PatchStore::Single(Access {
            size,
            rt,
            rn,
            offset: (imm9 << 55) >> 55,
            kind: Kind::Store,
        }));
    }
    // str (register): size 111 0 00 00 1 Rm option S 10 Rn Rt
    if insn & 0x3fe0_0c00 == 0x3820_0800 {
        let option = ((insn >> 13) & 7) as u8;
        if option & 0b010 == 0 {
            return None;
        }
        let rm = ((insn >> 16) & 31) as usize;
        let shift = if (insn >> 12) & 1 != 0 { size } else { 0 };
        return Some(PatchStore::RegOffset {
            size,
            rt,
            rn,
            rm,
            option,
            shift,
        });
    }
    // stp (signed offset, non-writeback): opc 101 0 010 0 imm7 Rt2 Rn Rt (opc = 00 W, 10 X)
    if insn & 0x7fc0_0000 == 0x2900_0000 {
        let is64 = (insn >> 31) != 0;
        let imm7 = ((insn >> 15) & 0x7f) as i64;
        let rt2 = ((insn >> 10) & 31) as usize;
        let scale = if is64 { 3 } else { 2 };
        let offset = ((imm7 << 57) >> 57) << scale;
        return Some(PatchStore::Pair {
            is64,
            rt,
            rt2,
            rn,
            offset,
        });
    }
    crate::unaligned::decode(insn)
        .filter(|a| !a.kind.is_load())
        .map(PatchStore::Single)
}

/// Effective address computed from `regs` (`regs[31]` is SP for `Rn`; `31` is XZR for `Rm`).
pub fn ea(p: &PatchStore, regs: &[u64; 32]) -> u64 {
    match *p {
        PatchStore::Single(a) => regs[a.rn].wrapping_add(a.offset as u64),
        PatchStore::RegOffset {
            rn,
            rm,
            option,
            shift,
            ..
        } => {
            let rm_val = if rm == 31 { 0 } else { regs[rm] };
            let ext = match option {
                0b010 => (rm_val as u32) as u64,
                0b110 => (rm_val as u32 as i32 as i64) as u64,
                _ => rm_val,
            };
            regs[rn].wrapping_add(ext.wrapping_shl(shift))
        }
        PatchStore::Pair { rn, offset, .. } => regs[rn].wrapping_add(offset as u64),
    }
}

/// Bytes `p` writes (1, 2, 4, 8, or 16).
pub fn len(p: &PatchStore) -> u64 {
    match *p {
        PatchStore::Single(a) => 1 << a.size,
        PatchStore::RegOffset { size, .. } => 1 << size,
        PatchStore::Pair { is64, .. } => {
            if is64 {
                16
            } else {
                8
            }
        }
    }
}

/// True when `p` is a plain non-RMW store (`str`/`stur`/`stlur`/`stlr`/`stp`).
pub fn is_plain(p: &PatchStore) -> bool {
    match *p {
        PatchStore::Single(a) => a.kind == Kind::Store,
        PatchStore::RegOffset { .. } | PatchStore::Pair { .. } => true,
    }
}

/// True when `p` at `ea` runs as single-copy-atomic host access(es):
/// read-modify-writes need natural alignment (as the host instruction itself),
/// plain single stores must stay inside one aligned 8-byte word, and pair
/// stores need natural element alignment (4B for `stp W`, 8B for `stp X`).
pub fn fits(p: &PatchStore, ea: u64) -> bool {
    match *p {
        PatchStore::Single(a) => {
            let n = 1u64 << a.size;
            match a.kind {
                Kind::Store => (ea & 7) + n <= 8,
                _ => ea & (n - 1) == 0,
            }
        }
        PatchStore::RegOffset { size, .. } => (ea & 7) + (1u64 << size) <= 8,
        PatchStore::Pair { is64, .. } => {
            let elem = if is64 { 8 } else { 4 };
            ea & (elem - 1) == 0
        }
    }
}

/// One host atomic of the access width.
trait Atom {
    fn swap(&self, v: u64) -> u64;
    fn rmw(&self, op: u32, v: u64) -> u64;
    fn cas(&self, old: u64, new: u64) -> u64;
}

macro_rules! atom {
    ($t:ty, $u:ty) => {
        impl Atom for $t {
            fn swap(&self, v: u64) -> u64 {
                <$t>::swap(self, v as $u, SeqCst) as u64
            }
            fn rmw(&self, op: u32, v: u64) -> u64 {
                let v = v as $u;
                (match op {
                    0 => self.fetch_add(v, SeqCst),
                    1 => self.fetch_and(!v, SeqCst),
                    2 => self.fetch_xor(v, SeqCst),
                    _ => self.fetch_or(v, SeqCst),
                }) as u64
            }
            fn cas(&self, old: u64, new: u64) -> u64 {
                match self.compare_exchange(old as $u, new as $u, SeqCst, SeqCst) {
                    Ok(x) | Err(x) => x as u64,
                }
            }
        }
    };
}
atom!(AtomicU8, u8);
atom!(AtomicU16, u16);
atom!(AtomicU32, u32);
atom!(AtomicU64, u64);

/// Run single-element `a` at `ea` as one SeqCst host atomic.
///
/// # Safety
/// `[ea & !7, (ea & !7) + 8)` is mapped writable, and `fits(&PatchStore::Single(*a), ea)`.
unsafe fn run_single(a: &Access, ea: u64, regs: &mut [u64; 32]) -> (u64, u64) {
    let n = 1u64 << a.size;
    let mask = if n == 8 { u64::MAX } else { (1 << (8 * n)) - 1 };
    let data = |r: usize| if r == 31 { 0 } else { regs[r] } & mask;
    if a.kind == Kind::Store && ea & (n - 1) != 0 {
        // A plain store inside one aligned word: merge into it with a CAS.
        // SAFETY: the caller guarantees the aligned word is mapped writable.
        let w = unsafe { &*((ea & !7) as *const AtomicU64) };
        let sh = 8 * (ea & 7);
        let (m, v) = (mask << sh, data(a.rt) << sh);
        let mut cur = w.load(SeqCst);
        loop {
            match w.compare_exchange_weak(cur, (cur & !m) | v, SeqCst, SeqCst) {
                Ok(_) => return ((cur & m) >> sh, data(a.rt)),
                Err(c) => cur = c,
            }
        }
    }
    // SAFETY: naturally aligned (`fits`) and writable (caller).
    let p: &dyn Atom = unsafe {
        match a.size {
            0 => &*(ea as *const AtomicU8),
            1 => &*(ea as *const AtomicU16),
            2 => &*(ea as *const AtomicU32),
            _ => &*(ea as *const AtomicU64),
        }
    };
    let (old, new, dst) = match a.kind {
        Kind::Store => {
            let v = data(a.rt);
            (p.swap(v), v, 31)
        }
        Kind::Swap { rs } => {
            let v = data(rs);
            (p.swap(v), v, a.rt)
        }
        Kind::Rmw { rs, op } => {
            let v = data(rs);
            let old = p.rmw(op, v);
            let new = match op {
                0 => old.wrapping_add(v),
                1 => old & !v,
                2 => old ^ v,
                _ => old | v,
            };
            (old, new & mask, a.rt)
        }
        Kind::Cas { rs } => {
            let (expect, v) = (data(rs), data(a.rt));
            let old = p.cas(expect, v);
            (old, if old == expect { v } else { old }, rs)
        }
        Kind::Load | Kind::LoadSigned { .. } => unreachable!("decode never yields loads"),
    };
    let old = old & mask;
    if dst != 31 {
        regs[dst] = old;
    }
    (old, new)
}

/// Run `p` at `ea` as the store instruction would (SeqCst host atomics,
/// stronger than any ordering `armor-core` asks for), updating `regs`
/// (x0–x30; data register 31 reads as zero, base 31 is SP). Returns the
/// `(old, new)` byte slices (first `len(p)` bytes valid, little-endian).
///
/// # Safety
/// The written bytes (and aligned enclosing 8-byte word for unaligned plain
/// stores) are mapped writable, and [`fits`]`(p, ea)`.
pub unsafe fn run(p: &PatchStore, ea: u64, regs: &mut [u64; 32]) -> ([u8; 16], [u8; 16]) {
    let mut old_b = [0u8; 16];
    let mut new_b = [0u8; 16];
    match *p {
        PatchStore::Single(a) => {
            // SAFETY: caller's contract.
            let (old, new) = unsafe { run_single(&a, ea, regs) };
            old_b[..8].copy_from_slice(&old.to_le_bytes());
            new_b[..8].copy_from_slice(&new.to_le_bytes());
        }
        PatchStore::RegOffset { size, rt, rn, .. } => {
            let a = Access {
                size,
                rt,
                rn,
                offset: 0,
                kind: Kind::Store,
            };
            // SAFETY: caller's contract.
            let (old, new) = unsafe { run_single(&a, ea, regs) };
            old_b[..8].copy_from_slice(&old.to_le_bytes());
            new_b[..8].copy_from_slice(&new.to_le_bytes());
        }
        PatchStore::Pair {
            is64, rt, rt2, ..
        } => {
            let v1 = if rt == 31 { 0 } else { regs[rt] };
            let v2 = if rt2 == 31 { 0 } else { regs[rt2] };
            if is64 {
                // SAFETY: 8-byte aligned and writable (caller).
                let old1 = unsafe { (&*(ea as *const AtomicU64)).swap(v1, SeqCst) };
                // SAFETY: as above.
                let old2 = unsafe { (&*((ea + 8) as *const AtomicU64)).swap(v2, SeqCst) };
                old_b[..8].copy_from_slice(&old1.to_le_bytes());
                old_b[8..16].copy_from_slice(&old2.to_le_bytes());
                new_b[..8].copy_from_slice(&v1.to_le_bytes());
                new_b[8..16].copy_from_slice(&v2.to_le_bytes());
            } else {
                // SAFETY: 4-byte aligned and writable (caller).
                let old1 = unsafe { (&*(ea as *const AtomicU32)).swap(v1 as u32, SeqCst) };
                // SAFETY: as above.
                let old2 = unsafe { (&*((ea + 4) as *const AtomicU32)).swap(v2 as u32, SeqCst) };
                old_b[..4].copy_from_slice(&old1.to_le_bytes());
                old_b[4..8].copy_from_slice(&old2.to_le_bytes());
                new_b[..4].copy_from_slice(&(v1 as u32).to_le_bytes());
                new_b[4..8].copy_from_slice(&(v2 as u32).to_le_bytes());
            }
        }
    }
    (old_b, new_b)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn enc(base: u32, size: u32, rs: u32, rn: u32, rt: u32) -> u32 {
        base | size << 30 | rs << 16 | rn << 5 | rt
    }

    fn single(p: Option<PatchStore>) -> Access {
        match p {
            Some(PatchStore::Single(a)) => a,
            other => panic!("expected Single, got {other:?}"),
        }
    }

    #[test]
    fn decodes_every_store_form_armor_core_emits() {
        // str x1, [x2, #16]; strb w1, [x2, #3]; stur w1, [x2, #-4]; stlur x1, [x2, #-11]
        let a = single(decode(0xf900_0841));
        assert_eq!(
            (a.size, a.rt, a.rn, a.offset, a.kind),
            (3, 1, 2, 16, Kind::Store)
        );
        let a = single(decode(0x3900_0c41));
        assert_eq!((a.size, a.offset), (0, 3));
        let a = single(decode(0xb81f_c041));
        assert_eq!((a.size, a.offset, a.kind), (2, -4, Kind::Store));
        let a = single(decode(0xd91f_5041));
        assert_eq!((a.size, a.offset, a.kind), (3, -11, Kind::Store));
        // stlr w1, [x2]; swpal x3, x1, [x2]; ldclral h3, h1, [x2]; casal w3, w1, [x2]
        assert_eq!(single(decode(0x889f_fc41)).kind, Kind::Store);
        assert_eq!(
            single(decode(enc(0x38e0_8000, 3, 3, 2, 1))).kind,
            Kind::Swap { rs: 3 }
        );
        assert_eq!(
            single(decode(enc(0x38e0_1000, 1, 3, 2, 1))).kind,
            Kind::Rmw { rs: 3, op: 1 }
        );
        assert_eq!(
            single(decode(enc(0x08e0_fc00, 2, 3, 2, 1))).kind,
            Kind::Cas { rs: 3 }
        );
        // Register-offset stores: `str x1, [x2, x3]` and `str w1, [x2, w3, uxtw #2]`.
        assert_eq!(
            decode(0xf823_6841),
            Some(PatchStore::RegOffset {
                size: 3,
                rt: 1,
                rn: 2,
                rm: 3,
                option: 0b011,
                shift: 0,
            })
        );
        assert_eq!(
            decode(0xb823_5841),
            Some(PatchStore::RegOffset {
                size: 2,
                rt: 1,
                rn: 2,
                rm: 3,
                option: 0b010,
                shift: 2,
            })
        );
        // Signed-offset pair stores: `stp x1, x2, [x2]` and `stp w1, w2, [x2, #-8]`.
        assert_eq!(
            decode(0xa900_0841),
            Some(PatchStore::Pair {
                is64: true,
                rt: 1,
                rt2: 2,
                rn: 2,
                offset: 0,
            })
        );
        assert_eq!(
            decode(0x293f_0841),
            Some(PatchStore::Pair {
                is64: false,
                rt: 1,
                rt2: 2,
                rn: 2,
                offset: -8,
            })
        );
        // Everything else falls back to the page path.
        for w in [
            0xf940_0841u32, // ldr x1, [x2, #16]
            0xd95f_5041,    // ldapur x1, [x2, #-11]
            0xc8df_fc41,    // ldar x1, [x2]
            0xf800_8c41,    // str x1, [x2, #8]! (pre-index)
            0xf800_8441,    // str x1, [x2], #8 (post-index)
            0xa940_0841,    // ldp x1, x2, [x2]
            0xa980_0841,    // stp x1, x2, [x2]! (pre-index)
            0xa880_0841,    // stp x1, x2, [x2], #0 (post-index)
            0xa800_0841,    // stnp x1, x2, [x2]
            0xfd00_0841,    // str d1, [x2, #16]
            0x3d80_0041,    // str q1, [x2]
            0xc820_8841,    // stlxp w0, x1, x2, [x2]
            0xc800_7c41,    // stxr w0, x1, [x2]
        ] {
            assert!(decode(w).is_none(), "{w:#x}");
        }
    }

    #[test]
    fn fits_only_single_copy_atomic_accesses() {
        let st = |size| {
            PatchStore::Single(Access {
                size,
                rt: 1,
                rn: 2,
                offset: 0,
                kind: Kind::Store,
            })
        };
        let swp = |size| {
            PatchStore::Single(Access {
                size,
                rt: 1,
                rn: 2,
                offset: 0,
                kind: Kind::Swap { rs: 3 },
            })
        };
        assert!(fits(&st(3), 0x1000) && !fits(&st(3), 0x1001));
        assert!(fits(&st(2), 0x1004) && fits(&st(2), 0x1003) && !fits(&st(2), 0x1005));
        assert!(fits(&st(1), 0x1007 - 1) && !fits(&st(1), 0x1007));
        assert!(fits(&st(0), 0x1fff));
        assert!(fits(&swp(3), 0x1008) && !fits(&swp(3), 0x1004));
        assert!(fits(&swp(2), 0x1004) && !fits(&swp(2), 0x1002));
        assert!(fits(&swp(0), 0x1003));
        let pair64 = PatchStore::Pair {
            is64: true,
            rt: 1,
            rt2: 2,
            rn: 3,
            offset: 0,
        };
        let pair32 = PatchStore::Pair {
            is64: false,
            rt: 1,
            rt2: 2,
            rn: 3,
            offset: 0,
        };
        assert!(fits(&pair64, 0x1008) && !fits(&pair64, 0x1004));
        assert!(fits(&pair32, 0x1004) && !fits(&pair32, 0x1002));
    }

    #[test]
    fn runs_stores_swaps_rmws_cas_regoff_and_pairs_like_the_hardware() {
        let mut mem = [0u64; 4];
        let base = mem.as_mut_ptr() as u64;
        let mut regs = [0u64; 32];
        let acc = |size, kind| {
            PatchStore::Single(Access {
                size,
                rt: 1,
                rn: 2,
                offset: 0,
                kind,
            })
        };
        let u64_pair = |(o, n): ([u8; 16], [u8; 16])| {
            (
                u64::from_le_bytes(o[..8].try_into().unwrap()),
                u64::from_le_bytes(n[..8].try_into().unwrap()),
            )
        };
        // Unaligned 4-byte store inside a word merges, keeping its neighbours.
        mem[0] = 0x1111_1111_1111_1111;
        regs[1] = 0xdead_beef_cafe_f00d;
        // SAFETY: `mem` is ours and writable.
        let r = u64_pair(unsafe { run(&acc(2, Kind::Store), base + 3, &mut regs) });
        assert_eq!(r, (0x1111_1111, 0xcafe_f00d));
        assert_eq!(mem[0], 0x11ca_fef0_0d11_1111);
        // Swap returns the old value zero-extended into rt.
        regs[3] = 0x77;
        // SAFETY: as above.
        let r = u64_pair(unsafe { run(&acc(0, Kind::Swap { rs: 3 }), base + 1, &mut regs) });
        assert_eq!((r, regs[1]), ((0x11, 0x77), 0x11));
        assert_eq!(mem[0] & 0xff00, 0x7700);
        // ldaddal x3, x1 on 8 bytes; ldsetal w3, w1.
        mem[1] = 40;
        regs[3] = 2;
        // SAFETY: as above.
        let r = u64_pair(unsafe { run(&acc(3, Kind::Rmw { rs: 3, op: 0 }), base + 8, &mut regs) });
        assert_eq!((r, regs[1], mem[1]), ((40, 42), 40, 42));
        regs[3] = 0x100;
        // SAFETY: as above.
        let r = u64_pair(unsafe { run(&acc(2, Kind::Rmw { rs: 3, op: 3 }), base + 8, &mut regs) });
        assert_eq!((r, mem[1]), ((42, 0x12a), 0x12a));
        // casal: success stores rt and returns the old value in rs; failure keeps memory.
        regs[3] = 0x12a;
        regs[1] = 9;
        // SAFETY: as above.
        let r = u64_pair(unsafe { run(&acc(3, Kind::Cas { rs: 3 }), base + 8, &mut regs) });
        assert_eq!((r, regs[3], mem[1]), ((0x12a, 9), 0x12a, 9));
        regs[3] = 5;
        regs[1] = 77;
        // SAFETY: as above.
        let r = u64_pair(unsafe { run(&acc(3, Kind::Cas { rs: 3 }), base + 8, &mut regs) });
        assert_eq!((r, regs[3], mem[1]), ((9, 9), 9, 9));
        // Data register 31 is the zero register.
        let z = PatchStore::Single(Access {
            size: 3,
            rt: 31,
            rn: 2,
            offset: 0,
            kind: Kind::Store,
        });
        // SAFETY: as above.
        unsafe { run(&z, base + 8, &mut regs) };
        assert_eq!(mem[1], 0);
        // Register-offset `str w1, [x2, w3, uxtw #2]`: writes mem[2] low 32 bits.
        let ro = decode(0xb823_5841).unwrap();
        regs[2] = base;
        regs[3] = 0xffff_ffff_0000_0004; // upper 32 bits ignored by UXTW; 4 << 2 = 16
        regs[1] = 0x5566_7788;
        let addr = ea(&ro, &regs);
        assert_eq!(addr, base + 16);
        // SAFETY: as above.
        let r = u64_pair(unsafe { run(&ro, addr, &mut regs) });
        assert_eq!(r, (0, 0x5566_7788));
        assert_eq!(mem[2] as u32, 0x5566_7788);
        // 64-bit `stp x1, x2, [x3, #16]`: writes mem[2] and mem[3].
        let sp = PatchStore::Pair {
            is64: true,
            rt: 1,
            rt2: 2,
            rn: 3,
            offset: 16,
        };
        regs[3] = base;
        regs[1] = 0xaaaa_bbbb_cccc_dddd;
        regs[2] = 0x1111_2222_3333_4444;
        let addr = ea(&sp, &regs);
        assert_eq!(addr, base + 16);
        // SAFETY: as above.
        let (ob, nb) = unsafe { run(&sp, addr, &mut regs) };
        assert_eq!(u64::from_le_bytes(ob[..8].try_into().unwrap()), 0x5566_7788);
        assert_eq!(u64::from_le_bytes(ob[8..16].try_into().unwrap()), 0);
        assert_eq!(
            u64::from_le_bytes(nb[..8].try_into().unwrap()),
            0xaaaa_bbbb_cccc_dddd
        );
        assert_eq!(
            u64::from_le_bytes(nb[8..16].try_into().unwrap()),
            0x1111_2222_3333_4444
        );
        assert_eq!(mem[2], 0xaaaa_bbbb_cccc_dddd);
        assert_eq!(mem[3], 0x1111_2222_3333_4444);
    }
}
