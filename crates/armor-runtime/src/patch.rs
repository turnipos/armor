//! Patch stores (spec §4.2a): small guest stores into code pages the SMC
//! tracker holds read-only. JIT runtimes (Mono, CoreCLR, Unity) rewrite a
//! call site with one `mov`/`xchg`/`lock cmpxchg` of at most 8 bytes;
//! [`crate::Cache::on_patch_fault`] finishes such a store in the fault
//! handler, on the briefly writable page, instead of giving the whole page
//! back. This module decodes the store forms `armor-core` emits for guest
//! GPR stores and runs them as single host atomics.

use crate::unaligned::{Access, Kind};
use core::sync::atomic::Ordering::SeqCst;
use core::sync::atomic::{AtomicU8, AtomicU16, AtomicU32, AtomicU64};

/// Decode `insn` if it is a guest GPR store `armor-core` emits (`B`/`H`/`W`/`X`):
/// `str` (unsigned immediate), `stur`, `stlur`, `stlr`, `swpal`,
/// `ld{add,clr,eor,set}al`, `casal`. Loads, pairs, FP/SIMD stores,
/// exclusives, register-offset and writeback forms are `None`.
pub fn decode(insn: u32) -> Option<Access> {
    let size = insn >> 30;
    let rn = ((insn >> 5) & 31) as usize;
    let rt = (insn & 31) as usize;
    // str (immediate, unsigned offset): size 111 0 01 00 imm12 Rn Rt
    if insn & 0x3fc0_0000 == 0x3900_0000 {
        let imm12 = ((insn >> 10) & 0xfff) as i64;
        return Some(Access {
            size,
            rt,
            rn,
            offset: imm12 << size,
            kind: Kind::Store,
        });
    }
    // stur: size 111 0 00 00 0 imm9 00 Rn Rt
    if insn & 0x3fe0_0c00 == 0x3800_0000 {
        let imm9 = ((insn >> 12) & 0x1ff) as i64;
        return Some(Access {
            size,
            rt,
            rn,
            offset: (imm9 << 55) >> 55,
            kind: Kind::Store,
        });
    }
    crate::unaligned::decode(insn).filter(|a| !a.kind.is_load())
}

/// Bytes `a` writes.
pub fn len(a: &Access) -> u64 {
    1 << a.size
}

/// True when `a` at `ea` runs as one single-copy-atomic host access:
/// read-modify-writes need natural alignment (as the host instruction
/// itself, which would have raised an alignment fault otherwise), plain
/// stores must stay inside one aligned 8-byte word (x86 keeps those atomic).
pub fn fits(a: &Access, ea: u64) -> bool {
    let n = len(a);
    match a.kind {
        Kind::Store => (ea & 7) + n <= 8,
        _ => ea & (n - 1) == 0,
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

/// Run `a` at `ea` as the store instruction would (SeqCst host atomics,
/// stronger than any ordering `armor-core` asks for), updating `regs`
/// (x0–x30; data register 31 reads as zero, base 31 is SP). Returns the
/// `(old, new)` values of the written bytes, zero-extended.
///
/// # Safety
/// `[ea & !7, (ea & !7) + 8)` is mapped writable, and [`fits`]`(a, ea)`.
pub unsafe fn run(a: &Access, ea: u64, regs: &mut [u64; 32]) -> (u64, u64) {
    let n = len(a);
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

#[cfg(test)]
mod tests {
    use super::*;

    fn enc(base: u32, size: u32, rs: u32, rn: u32, rt: u32) -> u32 {
        base | size << 30 | rs << 16 | rn << 5 | rt
    }

    #[test]
    fn decodes_every_store_form_armor_core_emits() {
        // str x1, [x2, #16]; strb w1, [x2, #3]; stur w1, [x2, #-4]; stlur x1, [x2, #-11]
        let a = decode(0xf900_0841).unwrap();
        assert_eq!(
            (a.size, a.rt, a.rn, a.offset, a.kind),
            (3, 1, 2, 16, Kind::Store)
        );
        let a = decode(0x3900_0c41).unwrap();
        assert_eq!((a.size, a.offset), (0, 3));
        let a = decode(0xb81f_c041).unwrap();
        assert_eq!((a.size, a.offset, a.kind), (2, -4, Kind::Store));
        let a = decode(0xd91f_5041).unwrap();
        assert_eq!((a.size, a.offset, a.kind), (3, -11, Kind::Store));
        // stlr w1, [x2]; swpal x3, x1, [x2]; ldclral h3, h1, [x2]; casal w3, w1, [x2]
        assert_eq!(decode(0x889f_fc41).unwrap().kind, Kind::Store);
        assert_eq!(
            decode(enc(0x38e0_8000, 3, 3, 2, 1)).unwrap().kind,
            Kind::Swap { rs: 3 }
        );
        assert_eq!(
            decode(enc(0x38e0_1000, 1, 3, 2, 1)).unwrap().kind,
            Kind::Rmw { rs: 3, op: 1 }
        );
        assert_eq!(
            decode(enc(0x08e0_fc00, 2, 3, 2, 1)).unwrap().kind,
            Kind::Cas { rs: 3 }
        );
        // Everything else falls back to the page path.
        for w in [
            0xf940_0841u32, // ldr x1, [x2, #16]
            0xd95f_5041,    // ldapur x1, [x2, #-11]
            0xc8df_fc41,    // ldar x1, [x2]
            0xf800_8c41,    // str x1, [x2, #8]! (pre-index)
            0xf800_8441,    // str x1, [x2], #8 (post-index)
            0xf823_6841,    // str x1, [x2, x3] (register offset)
            0xa900_0841,    // stp x1, x2, [x2]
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
        let st = |size| Access {
            size,
            rt: 1,
            rn: 2,
            offset: 0,
            kind: Kind::Store,
        };
        let swp = |size| Access {
            kind: Kind::Swap { rs: 3 },
            ..st(size)
        };
        assert!(fits(&st(3), 0x1000) && !fits(&st(3), 0x1001));
        assert!(fits(&st(2), 0x1004) && fits(&st(2), 0x1003) && !fits(&st(2), 0x1005));
        assert!(fits(&st(1), 0x1007 - 1) && !fits(&st(1), 0x1007));
        assert!(fits(&st(0), 0x1fff));
        assert!(fits(&swp(3), 0x1008) && !fits(&swp(3), 0x1004));
        assert!(fits(&swp(2), 0x1004) && !fits(&swp(2), 0x1002));
        assert!(fits(&swp(0), 0x1003));
    }

    #[test]
    fn runs_stores_swaps_rmws_and_cas_like_the_hardware() {
        let mut mem = [0u64; 2];
        let base = mem.as_mut_ptr() as u64;
        let mut regs = [0u64; 32];
        let acc = |size, kind| Access {
            size,
            rt: 1,
            rn: 2,
            offset: 0,
            kind,
        };
        // Unaligned 4-byte store inside a word merges, keeping its neighbours.
        mem[0] = 0x1111_1111_1111_1111;
        regs[1] = 0xdead_beef_cafe_f00d;
        // SAFETY: `mem` is ours and writable.
        let r = unsafe { run(&acc(2, Kind::Store), base + 3, &mut regs) };
        assert_eq!(r, (0x1111_1111, 0xcafe_f00d));
        assert_eq!(mem[0], 0x11ca_fef0_0d11_1111);
        // Swap returns the old value zero-extended into rt.
        regs[3] = 0x77;
        // SAFETY: as above.
        let r = unsafe { run(&acc(0, Kind::Swap { rs: 3 }), base + 1, &mut regs) };
        assert_eq!((r, regs[1]), ((0x11, 0x77), 0x11));
        assert_eq!(mem[0] & 0xff00, 0x7700);
        // ldaddal x3, x1 on 8 bytes; ldsetal w3, w1.
        mem[1] = 40;
        regs[3] = 2;
        // SAFETY: as above.
        let r = unsafe { run(&acc(3, Kind::Rmw { rs: 3, op: 0 }), base + 8, &mut regs) };
        assert_eq!((r, regs[1], mem[1]), ((40, 42), 40, 42));
        regs[3] = 0x100;
        // SAFETY: as above.
        let r = unsafe { run(&acc(2, Kind::Rmw { rs: 3, op: 3 }), base + 8, &mut regs) };
        assert_eq!((r, mem[1]), ((42, 0x12a), 0x12a));
        // casal: success stores rt and returns the old value in rs; failure keeps memory.
        regs[3] = 0x12a;
        regs[1] = 9;
        // SAFETY: as above.
        let r = unsafe { run(&acc(3, Kind::Cas { rs: 3 }), base + 8, &mut regs) };
        assert_eq!((r, regs[3], mem[1]), ((0x12a, 9), 0x12a, 9));
        regs[3] = 5;
        regs[1] = 77;
        // SAFETY: as above.
        let r = unsafe { run(&acc(3, Kind::Cas { rs: 3 }), base + 8, &mut regs) };
        assert_eq!((r, regs[3], mem[1]), ((9, 9), 9, 9));
        // Data register 31 is the zero register.
        let mut z = acc(3, Kind::Store);
        z.rt = 31;
        // SAFETY: as above.
        unsafe { run(&z, base + 8, &mut regs) };
        assert_eq!(mem[1], 0);
    }
}
