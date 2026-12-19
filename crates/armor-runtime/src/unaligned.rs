//! Unaligned acquire/release accesses. With LSE2, `ldapur`/`stlur` (LRCPC2),
//! `ldapr`/`ldar`/`stlr` (non-LRCPC2), and the LSE atomics (`swpal`,
//! `ld<op>al`, `casal`) fault when they cross a 16-byte boundary (and on
//! hosts without LSE2, whenever misaligned); a host fault handler calls
//! [`emulate`] to finish such an access with plain loads/stores between full
//! barriers, then resumes after it. Read-modify-writes hold one process-wide
//! split lock, so they are atomic against each other (spec §5.4); they may
//! still tear against plain or aligned accesses to the same bytes, as in FEX.

use core::sync::atomic::{AtomicBool, Ordering, fence};

/// The split lock: one emulated read-modify-write at a time.
static SPLIT: AtomicBool = AtomicBool::new(false);

/// A decoded access we can emulate.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Access {
    /// log2 of the size in bytes.
    pub size: u32,
    pub rt: usize,
    pub rn: usize,
    pub offset: i64,
    pub kind: Kind,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    /// Zero-extending load into `rt`.
    Load,
    /// Sign-extending load (`ldapursb`/`ldapursh`/`ldapursw`) into `rt` (64-bit if `wide64`, else 32-bit zero-extended).
    LoadSigned { wide64: bool },
    /// Store of `rt`.
    Store,
    /// Swap: store `rs`, load the old value into `rt`.
    Swap { rs: usize },
    /// `ld<op>al`: memory = `old <op> rs` (0 add, 1 clr, 2 eor, 3 set); `rt` = old.
    Rmw { rs: usize, op: u32 },
    /// `casal`: store `rt` if memory equals `rs`; `rs` = old.
    Cas { rs: usize },
}

impl Kind {
    /// True for a read-only load (zero- or sign-extending).
    pub fn is_load(self) -> bool {
        matches!(self, Kind::Load | Kind::LoadSigned { .. })
    }

    /// True for a plain (non-RMW) load or store.
    pub fn is_plain(self) -> bool {
        matches!(self, Kind::Load | Kind::LoadSigned { .. } | Kind::Store)
    }
}

/// Decode `insn` if it is an access [`emulate`] handles.
pub fn decode(insn: u32) -> Option<Access> {
    let size = insn >> 30;
    let rn = ((insn >> 5) & 31) as usize;
    let rt = (insn & 31) as usize;
    // ldapur/stlur/ldapurs*: size 011001 opc 0 imm9 00 Rn Rt
    if insn & 0x3f20_0c00 == 0x1900_0000 {
        let opc = (insn >> 22) & 3;
        let imm9 = ((insn >> 12) & 0x1ff) as i64;
        let offset = (imm9 << 55) >> 55;
        let kind = match opc {
            0 => Kind::Store,
            1 => Kind::Load,
            2 if size < 3 => Kind::LoadSigned { wide64: true },
            3 if size < 2 => Kind::LoadSigned { wide64: false },
            _ => return None,
        };
        return Some(Access {
            size,
            rt,
            rn,
            offset,
            kind,
        });
    }
    let rs = ((insn >> 16) & 31) as usize;
    let kind = if insn & 0x3fff_fc00 == 0x38bf_c000 || insn & 0x3fff_fc00 == 0x08df_fc00 {
        // ldapr[b/h]: size 111000 101 11111 1100 00 Rn Rt
        // ldar[b/h]:  size 001000 110 11111 1 11111 Rn Rt
        Kind::Load
    } else if insn & 0x3fff_fc00 == 0x089f_fc00 {
        // stlr[b/h]:  size 001000 100 11111 1 11111 Rn Rt
        Kind::Store
    } else if insn & 0x3fe0_fc00 == 0x38e0_8000 {
        // swpal: size 111000 1 1 1 Rs 1 000 00 Rn Rt
        Kind::Swap { rs }
    } else if insn & 0x3fe0_cc00 == 0x38e0_0000 {
        // ld<op>al: size 111000 1 1 1 Rs 0 0 opc 00 Rn Rt (opc 0..3)
        Kind::Rmw {
            rs,
            op: (insn >> 12) & 3,
        }
    } else if insn & 0x3fe0_fc00 == 0x08e0_fc00 {
        // casal: size 001000 1 1 1 Rs 1 11111 Rn Rt
        Kind::Cas { rs }
    } else {
        return None;
    };
    Some(Access {
        size,
        rt,
        rn,
        offset: 0,
        kind,
    })
}

/// Finish `a` against `regs` (x0–x30; index 31 is SP as a base, ZR as data).
///
/// # Safety
/// The address `regs[rn] + offset` must be valid for `1 << size` bytes.
pub unsafe fn emulate(a: Access, regs: &mut [u64; 32]) {
    let addr = regs[a.rn].wrapping_add(a.offset as u64) as *mut u8;
    let n = 1usize << a.size;
    let data = |r: usize, regs: &[u64; 32]| if r == 31 { 0 } else { regs[r] };
    let rmw = !a.kind.is_plain();
    if rmw {
        while SPLIT
            .compare_exchange_weak(false, true, Ordering::Acquire, Ordering::Relaxed)
            .is_err()
        {
            core::hint::spin_loop();
        }
    }
    fence(Ordering::SeqCst);
    let mut buf = [0u8; 8];
    if a.kind != Kind::Store {
        // SAFETY: the caller guarantees `addr` is valid for `n` bytes.
        unsafe { core::ptr::copy_nonoverlapping(addr, buf.as_mut_ptr(), n) };
    }
    let old = u64::from_le_bytes(buf);
    let mask = if n == 8 { u64::MAX } else { (1 << (8 * n)) - 1 };
    let store = match a.kind {
        Kind::Store => Some(data(a.rt, regs)),
        Kind::Swap { rs } => Some(data(rs, regs)),
        Kind::Rmw { rs, op } => {
            let v = data(rs, regs);
            Some(match op {
                0 => old.wrapping_add(v),
                1 => old & !v,
                2 => old ^ v,
                _ => old | v,
            })
        }
        Kind::Cas { rs } => (old == data(rs, regs) & mask).then(|| data(a.rt, regs)),
        Kind::Load | Kind::LoadSigned { .. } => None,
    };
    if let Some(v) = store {
        // SAFETY: as above.
        unsafe { core::ptr::copy_nonoverlapping(v.to_le_bytes().as_ptr(), addr, n) };
    }
    fence(Ordering::SeqCst);
    if rmw {
        SPLIT.store(false, Ordering::Release);
    }
    let dst = match a.kind {
        Kind::Store => 31,
        Kind::Cas { rs } => rs,
        _ => a.rt,
    };
    if dst != 31 {
        regs[dst] = match a.kind {
            Kind::LoadSigned { wide64 } => {
                let sh = 64 - 8 * n;
                let sx = ((old << sh) as i64 >> sh) as u64;
                if wide64 { sx } else { sx as u32 as u64 }
            }
            _ => old,
        };
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn split_read_modify_writes_lose_no_updates() {
        extern crate std;
        // ldaddal x1, x2, [x0] on 8 bytes straddling a 16-byte boundary.
        let a = decode(0xf8e10002).unwrap();
        let mut mem = [0u8; 32];
        let at = mem.as_mut_ptr() as u64 + 12;
        std::thread::scope(|s| {
            for _ in 0..4 {
                s.spawn(move || {
                    let mut regs = [0u64; 32];
                    regs[0] = at;
                    regs[1] = 1;
                    for _ in 0..10_000 {
                        // SAFETY: `at..at + 8` lies inside `mem`, alive for the scope.
                        unsafe { emulate(a, &mut regs) };
                    }
                });
            }
        });
        assert_eq!(u64::from_le_bytes(mem[12..20].try_into().unwrap()), 40_000);
    }

    #[test]
    fn decodes_our_forms() {
        // ldapur x1, [x2, #-4]; stlurh w1, [x2, #255]; swpal x1, x2, [x3]; ldapurb w1, [x2]
        let l = decode(0xd95fc041).unwrap();
        assert_eq!(
            (l.size, l.rt, l.rn, l.offset, l.kind),
            (3, 1, 2, -4, Kind::Load)
        );
        let s = decode(0x590ff041).unwrap();
        assert_eq!((s.size, s.offset, s.kind), (1, 255, Kind::Store));
        let w = decode(0xf8e18062).unwrap();
        assert_eq!(w.kind, Kind::Swap { rs: 1 });
        assert_eq!((w.rt, w.rn), (2, 3));
        assert_eq!(decode(0xd503201f), None); // nop
    }

    #[test]
    fn emulates_across_a_boundary() {
        let mut mem = [0u8; 32];
        for (i, b) in mem.iter_mut().enumerate() {
            *b = i as u8;
        }
        let base = mem.as_mut_ptr() as u64;
        let mut regs = [0u64; 32];
        regs[2] = base + 16;
        regs[1] = 0x1122_3344_5566_7788;
        // SAFETY: every access stays inside `mem`.
        unsafe {
            emulate(decode(0xd95fc043).unwrap(), &mut regs); // ldapur x3, [x2, #-4]
            assert_eq!(regs[3], 0x1312_1110_0f0e_0d0c);
            emulate(decode(0xd91fc041).unwrap(), &mut regs); // stlur x1, [x2, #-4]
            emulate(decode(0xd95fc043).unwrap(), &mut regs);
            assert_eq!(regs[3], regs[1]);
            regs[5] = 0xaa;
            emulate(decode(0x38e58044).unwrap(), &mut regs); // swpalb w5, w4, [x2]
            assert_eq!((regs[4], mem[16]), (0x44, 0xaa)); // byte 4 of the stored value
            regs[2] = base + 14;
            regs[5] = 0x0101;
            emulate(decode(0x78e50044).unwrap(), &mut regs); // ldaddalh w5, w4, [x2]
            // mem[14..16] = 0x5566 from the stlur above.
            assert_eq!((regs[4], mem[14], mem[15]), (0x5566, 0x67, 0x56));
            regs[5] = 0x5667; // matches: store w4
            regs[4] = 0xbeef;
            emulate(decode(0x48e5fc44).unwrap(), &mut regs); // casalh w5, w4, [x2]
            assert_eq!((regs[5], mem[14], mem[15]), (0x5667, 0xef, 0xbe));
            regs[5] = 0;
            emulate(decode(0x48e5fc44).unwrap(), &mut regs); // no match: no store
            assert_eq!((regs[5], mem[14]), (0xbeef, 0xef));
        }
    }

    #[test]
    fn decodes_and_emulates_non_lrcpc2_forms() {
        use armor_core::backend::a64::{Inst, MSz, PReg};
        let enc = |i: Inst<PReg>| i.encode(0, &|_| 0).unwrap();
        let sizes = [MSz::B, MSz::H, MSz::W, MSz::X];
        for (idx, sz) in sizes.into_iter().enumerate() {
            let sz_u32 = idx as u32;
            // ldapr[b/h] x3, [x2] and [sp]
            for rn in [PReg::x(2), PReg::SP] {
                let rn_enc = if rn == PReg::SP { 31 } else { rn.0 as usize };
                let w = enc(Inst::LdAcq {
                    sz,
                    rt: PReg::x(3),
                    rn,
                    rcpc: true,
                });
                assert_eq!(
                    decode(w),
                    Some(Access {
                        size: sz_u32,
                        rt: 3,
                        rn: rn_enc,
                        offset: 0,
                        kind: Kind::Load,
                    })
                );
                // ldar[b/h] x4, [rn]
                let w = enc(Inst::LdAcq {
                    sz,
                    rt: PReg::x(4),
                    rn,
                    rcpc: false,
                });
                assert_eq!(
                    decode(w),
                    Some(Access {
                        size: sz_u32,
                        rt: 4,
                        rn: rn_enc,
                        offset: 0,
                        kind: Kind::Load,
                    })
                );
                // stlr[b/h] x5, [rn] and zr
                for rt in [PReg::x(5), PReg::ZR] {
                    let w = enc(Inst::StRel { sz, rt, rn });
                    assert_eq!(
                        decode(w),
                        Some(Access {
                            size: sz_u32,
                            rt: rt.0 as usize,
                            rn: rn_enc,
                            offset: 0,
                            kind: Kind::Store,
                        })
                    );
                }
            }
        }
        // Reject near-miss encodings (ldaxp, stlxp, ldxr, stxr).
        assert_eq!(
            decode(enc(Inst::Ldaxp {
                rt: PReg::x(0),
                rt2: PReg::x(1),
                rn: PReg::x(2)
            })),
            None
        );
        assert_eq!(
            decode(enc(Inst::Stlxp {
                rs: PReg::x(3),
                rt: PReg::x(0),
                rt2: PReg::x(1),
                rn: PReg::x(2)
            })),
            None
        );
        assert_eq!(decode(0x085f_fc41), None); // ldxr w1, [x2]
        assert_eq!(decode(0x0803_fc41), None); // stxr w3, w1, [x2]

        // Emulate misaligned stlr / ldapr / ldar across a 16-byte boundary for all widths.
        let mut mem = [0xaau8; 32];
        let base = mem.as_mut_ptr() as u64;
        let mut regs = [0u64; 32];
        regs[31] = base + 15; // SP straddling bytes 15..23
        regs[1] = 0x1122_3344_5566_7788;
        // SAFETY: all accesses [base+15 .. base+23) lie inside `mem`.
        unsafe {
            for (sz, mask) in [
                (MSz::B, 0xffu64),
                (MSz::H, 0xffff),
                (MSz::W, 0xffff_ffff),
                (MSz::X, u64::MAX),
            ] {
                mem.fill(0xaa);
                let st = decode(enc(Inst::StRel {
                    sz,
                    rt: PReg::x(1),
                    rn: PReg::SP,
                }))
                .unwrap();
                emulate(st, &mut regs);

                regs[2] = u64::MAX;
                let ld_rcpc = decode(enc(Inst::LdAcq {
                    sz,
                    rt: PReg::x(2),
                    rn: PReg::SP,
                    rcpc: true,
                }))
                .unwrap();
                emulate(ld_rcpc, &mut regs);
                assert_eq!(regs[2], regs[1] & mask);

                regs[3] = u64::MAX;
                let ld_ar = decode(enc(Inst::LdAcq {
                    sz,
                    rt: PReg::x(3),
                    rn: PReg::SP,
                    rcpc: false,
                }))
                .unwrap();
                emulate(ld_ar, &mut regs);
                assert_eq!(regs[3], regs[1] & mask);

                // stlr zr zeroes those exact bytes; ldapr zr leaves regs[31] (SP) intact.
                let st_zr = decode(enc(Inst::StRel {
                    sz,
                    rt: PReg::ZR,
                    rn: PReg::SP,
                }))
                .unwrap();
                emulate(st_zr, &mut regs);
                emulate(ld_ar, &mut regs);
                assert_eq!(regs[3], 0);
                let ld_zr = decode(enc(Inst::LdAcq {
                    sz,
                    rt: PReg::ZR,
                    rn: PReg::SP,
                    rcpc: true,
                }))
                .unwrap();
                emulate(ld_zr, &mut regs);
                assert_eq!(regs[31], base + 15);
            }
        }
    }

    #[test]
    fn decodes_and_emulates_signed_ldapur() {
        use armor_core::backend::a64::{Inst, MSz, PReg, Sz};
        let enc = |i: Inst<PReg>| i.encode(0, &|_| 0).unwrap();
        let mut mem = [0u8; 32];
        // Bytes 14..18 straddle the 16-byte boundary with negative values.
        mem[14] = 0x80;
        mem[15] = 0xfe;
        mem[16] = 0x01;
        mem[17] = 0x80;
        let base = mem.as_mut_ptr() as u64;
        let mut regs = [0u64; 32];
        regs[2] = base + 16;
        // SAFETY: all accesses stay within `mem[14..18]`.
        unsafe {
            // ldapursb x3, [x2, #-2] -> 0x80 sign-extended to i64
            let a = decode(enc(Inst::LdSigned {
                sz: MSz::B,
                wide: Sz::X,
                rt: PReg::x(3),
                rn: PReg::x(2),
                off: -2,
                acq: true,
            }))
            .unwrap();
            assert_eq!(a.kind, Kind::LoadSigned { wide64: true });
            emulate(a, &mut regs);
            assert_eq!(regs[3], (-128i64) as u64);

            // ldapursb w3, [x2, #-2] -> 0x80 sign-extended to i32, zero-extended to u64
            let a = decode(enc(Inst::LdSigned {
                sz: MSz::B,
                wide: Sz::W,
                rt: PReg::x(3),
                rn: PReg::x(2),
                off: -2,
                acq: true,
            }))
            .unwrap();
            assert_eq!(a.kind, Kind::LoadSigned { wide64: false });
            emulate(a, &mut regs);
            assert_eq!(regs[3], 0xffff_ff80);

            // ldapursh x3, [x2, #-1] -> 0x01fe (positive i16)
            let a = decode(enc(Inst::LdSigned {
                sz: MSz::H,
                wide: Sz::X,
                rt: PReg::x(3),
                rn: PReg::x(2),
                off: -1,
                acq: true,
            }))
            .unwrap();
            emulate(a, &mut regs);
            assert_eq!(regs[3], 0x01fe);

            // ldapursh w3, [x2, #-2] -> 0xfe80 (negative i16 -> 0xffff_fe80)
            let a = decode(enc(Inst::LdSigned {
                sz: MSz::H,
                wide: Sz::W,
                rt: PReg::x(3),
                rn: PReg::x(2),
                off: -2,
                acq: true,
            }))
            .unwrap();
            emulate(a, &mut regs);
            assert_eq!(regs[3], 0xffff_fe80);

            // ldapursw x3, [x2, #-2] -> 0x8001_fe80 sign-extended to i64
            let a = decode(enc(Inst::LdSigned {
                sz: MSz::W,
                wide: Sz::X,
                rt: PReg::x(3),
                rn: PReg::x(2),
                off: -2,
                acq: true,
            }))
            .unwrap();
            emulate(a, &mut regs);
            assert_eq!(regs[3], 0xffff_ffff_8001_fe80);
        }
    }
}
