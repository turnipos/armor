//! MXCSR ↔ FPCR/FPSR. Translated SSE float
//! code runs with an FPCR derived from the guest MXCSR; the glue sets it on
//! entry and folds FPSR's sticky bits back into MXCSR on exit.
//!
//! | MXCSR | FPCR |
//! |---|---|
//! | RC (bits 13–14: 00 nearest, 01 down, 10 up, 11 zero) | RMode (22–23: 00 RN, 01 RP, 10 RM, 11 RZ): the two bits swap |
//! | FTZ (15) | FZ (24) |
//! | DAZ (6) | FIZ (0), and FZ16 (19), where Wine's ARM64EC context keeps DAZ |
//! | — | AH (1): x86 NaN, min/max, default-NaN and tininess rules |
//! | — | NEP (2): scalar ops keep the other lanes, as `*ss`/`*sd` do |
//!
//! Exception masks are not mapped: Armor assumes all are masked (unmasked
//! SSE exceptions would need #XM, not supported yet). FPSR IOC/DZC/OFC/UFC/IXC
//! map to IE/ZE/OE/UE/PE; IDC is ignored (ARM never raises it for x86's DE
//! cases; DE is computed in software).

use super::a64::{AluOp, BfOp, Inst, LogOp, MovOp, PReg, Shift, Sz};
use alloc::vec;
use alloc::vec::Vec;

pub const FIZ: u64 = 1 << 0;
pub const AH: u64 = 1 << 1;
pub const NEP: u64 = 1 << 2;
pub const FZ16: u64 = 1 << 19;
pub const FZ: u64 = 1 << 24;

/// The FPCR translated code runs with for this MXCSR on an AFP host.
pub fn mxcsr_to_fpcr(mxcsr: u32) -> u64 {
    mxcsr_to_fpcr_for(mxcsr, true)
}

/// The FPCR translated code runs with for this MXCSR. Without AFP, the
/// `AH`, `NEP`, and `FIZ` bits are omitted (`docs/runtime.md` §5b).
pub fn mxcsr_to_fpcr_for(mxcsr: u32, afp: bool) -> u64 {
    let bit = |n: u32| ((mxcsr >> n) & 1) as u64;
    let base = if afp { AH | NEP } else { 0 };
    let daz = if afp { FIZ | FZ16 } else { FZ16 };
    base | bit(13) << 23 | bit(14) << 22 | bit(15) << 24 | (bit(6) * daz)
}

/// MXCSR status bits for FPSR's cumulative exception bits.
pub fn fpsr_to_mxcsr(fpsr: u64) -> u32 {
    ((fpsr & 1) | (fpsr & 0x1e) << 1) as u32
}

/// `out = mxcsr_to_fpcr(w<mx>)`, using `tmp`.
pub fn emit_fpcr(mx: PReg, out: PReg, tmp: PReg) -> Vec<Inst<PReg>> {
    emit_fpcr_for(mx, out, tmp, true)
}

/// `out = mxcsr_to_fpcr_for(w<mx>, afp)`, using `tmp`.
pub fn emit_fpcr_for(mx: PReg, out: PReg, tmp: PReg, afp: bool) -> Vec<Inst<PReg>> {
    let mut v = vec![Inst::MovWide {
        op: MovOp::Z,
        sz: Sz::W,
        rd: out,
        imm16: if afp { (AH | NEP) as u16 } else { 0 },
        hw: 0,
    }];
    let map: &[(u8, u8)] = if afp {
        &[(13, 23), (14, 22), (15, 24), (6, 0), (6, 19)]
    } else {
        &[(13, 23), (14, 22), (15, 24), (6, 19)]
    };
    for &(from, to) in map {
        v.push(Inst::Bitfield {
            op: BfOp::Ubfm,
            sz: Sz::W,
            rd: tmp,
            rn: mx,
            immr: from,
            imms: from,
        });
        v.push(Inst::Alu {
            op: AluOp::Orr,
            sz: Sz::W,
            rd: out,
            rn: out,
            rm: tmp,
            shift: Shift::Lsl,
            amt: to,
        });
    }
    v
}

/// `w<mx> |= fpsr_to_mxcsr(fpsr)`, using `tmp`.
pub fn emit_fold_fpsr(mx: PReg, fpsr: PReg, tmp: PReg) -> Vec<Inst<PReg>> {
    vec![
        Inst::LogImm {
            op: LogOp::And,
            sz: Sz::W,
            rd: tmp,
            rn: fpsr,
            imm: 1,
        },
        Inst::Alu {
            op: AluOp::Orr,
            sz: Sz::W,
            rd: mx,
            rn: mx,
            rm: tmp,
            shift: Shift::Lsl,
            amt: 0,
        },
        Inst::LogImm {
            op: LogOp::And,
            sz: Sz::W,
            rd: tmp,
            rn: fpsr,
            imm: 0x1e,
        },
        Inst::Alu {
            op: AluOp::Orr,
            sz: Sz::W,
            rd: mx,
            rn: mx,
            rm: tmp,
            shift: Shift::Lsl,
            amt: 1,
        },
    ]
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Run the W-register subset the sequences use.
    fn run(seq: &[Inst<PReg>], regs: &mut [u64; 32]) {
        for i in seq {
            match *i {
                Inst::MovWide {
                    op: MovOp::Z,
                    rd,
                    imm16,
                    hw: 0,
                    ..
                } => regs[rd.0 as usize] = imm16 as u64,
                Inst::Bitfield {
                    op: BfOp::Ubfm,
                    rd,
                    rn,
                    immr,
                    imms,
                    ..
                } if immr == imms => regs[rd.0 as usize] = (regs[rn.0 as usize] >> immr) & 1,
                Inst::Alu {
                    op: AluOp::Orr,
                    rd,
                    rn,
                    rm,
                    shift: Shift::Lsl,
                    amt,
                    ..
                } => {
                    regs[rd.0 as usize] =
                        (regs[rn.0 as usize] | regs[rm.0 as usize] << amt) & 0xffff_ffff
                }
                Inst::LogImm {
                    op: LogOp::And,
                    rd,
                    rn,
                    imm,
                    ..
                } => regs[rd.0 as usize] = regs[rn.0 as usize] & imm,
                ref o => panic!("unexpected {o:?}"),
            }
            assert!(i.encode(0, &|_| 0).is_ok(), "{i:?}");
        }
    }

    #[test]
    fn fpcr_follows_mxcsr() {
        assert_eq!(mxcsr_to_fpcr(0x1f80), AH | NEP);
        assert_eq!(mxcsr_to_fpcr(0x1f80 | 1 << 13), AH | NEP | 2 << 22); // down → RM
        assert_eq!(mxcsr_to_fpcr(0x1f80 | 2 << 13), AH | NEP | 1 << 22); // up → RP
        assert_eq!(mxcsr_to_fpcr(0x1f80 | 3 << 13), AH | NEP | 3 << 22);
        assert_eq!(mxcsr_to_fpcr(0x9fc0), AH | NEP | FZ | FIZ | FZ16);
        for m in 0..0x1_0000u32 {
            let mut r = [0u64; 32];
            r[9] = m as u64;
            run(&emit_fpcr(PReg(9), PReg(10), PReg(11)), &mut r);
            assert_eq!(r[10], mxcsr_to_fpcr(m), "{m:#x}");
        }
        assert_eq!(mxcsr_to_fpcr_for(0x1f80, false), 0);
        assert_eq!(mxcsr_to_fpcr_for(0x9fc0, false), FZ | FZ16);
        for m in 0..0x1_0000u32 {
            let mut r = [0u64; 32];
            r[9] = m as u64;
            run(&emit_fpcr_for(PReg(9), PReg(10), PReg(11), false), &mut r);
            let want = mxcsr_to_fpcr_for(m, false);
            assert_eq!(r[10], want, "no-afp {m:#x}");
            assert_eq!(want & (AH | NEP | FIZ), 0, "no-afp {m:#x}");
        }
    }

    #[test]
    fn fpsr_folds_into_mxcsr_status() {
        // IOC DZC OFC UFC IXC → IE ZE OE UE PE; IDC (bit 7) ignored.
        assert_eq!(fpsr_to_mxcsr(0x1f), 0x3d);
        assert_eq!(fpsr_to_mxcsr(0x80), 0);
        for f in 0..0x100u64 {
            let mut r = [0u64; 32];
            r[9] = f;
            r[10] = 0x1f80;
            run(&emit_fold_fpsr(PReg(10), PReg(9), PReg(11)), &mut r);
            assert_eq!(r[10], 0x1f80 | fpsr_to_mxcsr(f) as u64);
        }
    }
}
