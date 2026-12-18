//! SSE/SSE2 floating point (Intel SDM Vol. 1 §10–11). Rounding, FTZ, DAZ,
//! NaN rules and the MXCSR status flags come from the host FPCR/FPSR the
//! glue sets from MXCSR (`backend::fpenv`); DE is computed in software
//! when [`crate::Options::denormal_flag`] is on.

use super::{Tr, unsupported};
use crate::Error;
use crate::ir::{CvtV, Denorm, ExitKind, FOp, FlagOp, IntCc, Op, TrapKind, Ty, Value};
use iced_x86::{Code, Instruction, Mnemonic as M, OpKind};

impl Tr {
    /// Unmasked MXCSR exception bits `[5:0]` (`0` when all are masked).
    pub(super) fn unmasked_xm(&self) -> u8 {
        (!self.mxcsr_masks) & crate::MXCSR_ALL_MASKED
    }

    /// Lane 0 of an XMM register, or `esz`-sized memory loaded into lane 0.
    pub(super) fn read_scalar(&mut self, i: &Instruction, n: u32, esz: u8) -> Result<Value, Error> {
        match i.op_kind(n) {
            OpKind::Register => {
                let r = Self::xmm_reg(i, i.op_register(n))?;
                Ok(self.xmm_val(r))
            }
            OpKind::Memory => {
                let a = self.addr(i)?;
                let ty = if esz == 2 { Ty::I32 } else { Ty::I64 };
                let x = self.load_fp(a, ty);
                Ok(self.push(Op::VFromInt(x), Ty::V128))
            }
            _ => Err(unsupported(i, "operand kind")),
        }
    }

    /// Emit software MXCSR.DE detection when `denormal_flag` or unmasked DM
    /// requires it. When `#XM` checks are active, returns the `0`/`2` flag
    /// value for [`Self::check_xm`] instead of storing it eagerly.
    pub(super) fn denorm(
        &mut self,
        kind: Denorm,
        esz: u8,
        scalar: bool,
        a: Value,
        b: Value,
    ) -> Option<Value> {
        let unmasked = self.unmasked_xm();
        if unmasked == 0 {
            if self.denormal_flag {
                self.push(
                    Op::FDenorm {
                        kind,
                        esz,
                        scalar,
                        a,
                        b,
                        store: true,
                    },
                    Ty::Unit,
                );
            }
            return None;
        }
        if self.denormal_flag || (unmasked & 2 != 0) {
            Some(self.push(
                Op::FDenorm {
                    kind,
                    esz,
                    scalar,
                    a,
                    b,
                    store: false,
                },
                Ty::I32,
            ))
        } else {
            None
        }
    }

    /// 3-operand software MXCSR.DE detection for FMA3.
    pub(super) fn denorm3(
        &mut self,
        op: crate::ir::FmaOp,
        esz: u8,
        scalar: bool,
        a: Value,
        b: Value,
        c: Value,
    ) -> Option<Value> {
        let unmasked = self.unmasked_xm();
        if unmasked == 0 {
            if self.denormal_flag {
                self.push(
                    Op::FDenorm3 {
                        op,
                        esz,
                        scalar,
                        a,
                        b,
                        c,
                        store: true,
                    },
                    Ty::Unit,
                );
            }
            return None;
        }
        if self.denormal_flag || (unmasked & 2 != 0) {
            Some(self.push(
                Op::FDenorm3 {
                    op,
                    esz,
                    scalar,
                    a,
                    b,
                    c,
                    store: false,
                },
                Ty::I32,
            ))
        } else {
            None
        }
    }

    /// If any SSE exception is unmasked, fold newly raised flags into MXCSR,
    /// clear FPSR, and side-exit with `#XM` (`TrapKind::SimdFp`) at `i.ip()`
    /// before the caller commits the destination.
    pub(super) fn check_xm(&mut self, i: &Instruction, scalar: bool, de: Option<Value>) {
        let unmasked = self.unmasked_xm();
        if unmasked == 0 {
            return;
        }
        let trap = self.push(
            Op::FCheckXm {
                unmasked,
                scalar,
                de,
            },
            Ty::I32,
        );
        let z = self.konst(Ty::I32, 0);
        let c = self.push(Op::Icmp(IntCc::Ne, trap, z), Ty::B1);
        self.side_exit(
            c,
            ExitKind::Trap {
                kind: TrapKind::SimdFp,
                pc: i.ip(),
            },
        );
    }

    /// Scalar SSE float; `Ok(false)` when `m` is not one.
    pub(super) fn float_scalar(&mut self, i: &Instruction, m: M) -> Result<bool, Error> {
        let arith = match m {
            M::Addss | M::Addsd => Some(FOp::Add),
            M::Subss | M::Subsd => Some(FOp::Sub),
            M::Mulss | M::Mulsd => Some(FOp::Mul),
            M::Divss | M::Divsd => Some(FOp::Div),
            M::Minss | M::Minsd => Some(FOp::Min),
            M::Maxss | M::Maxsd => Some(FOp::Max),
            _ => None,
        };
        let esz = |s: M| -> u8 {
            if matches!(
                s,
                M::Addsd
                    | M::Subsd
                    | M::Mulsd
                    | M::Divsd
                    | M::Minsd
                    | M::Maxsd
                    | M::Sqrtsd
                    | M::Cvtsd2ss
                    | M::Cvtsd2si
                    | M::Cvttsd2si
                    | M::Comisd
                    | M::Ucomisd
                    | M::Cmpsd
                    | M::Cvtsi2sd
            ) {
                3
            } else {
                2
            }
        };
        if let Some(op) = arith {
            let e = esz(m);
            let d = Self::xmm_reg(i, i.op0_register())?;
            let a = self.xmm_val(d);
            let b = self.read_scalar(i, 1, e)?;
            let kind = if op == FOp::Div {
                Denorm::Div
            } else {
                Denorm::Two
            };
            let de = self.denorm(kind, e, true, a, b);
            let r = self.push(
                Op::FBin {
                    op,
                    esz: e,
                    scalar: true,
                    a,
                    b,
                },
                Ty::V128,
            );
            self.check_xm(i, true, de);
            self.xmm[d] = Some(r);
            return Ok(true);
        }
        match m {
            M::Sqrtss | M::Sqrtsd => {
                let e = esz(m);
                let d = Self::xmm_reg(i, i.op0_register())?;
                let base = self.xmm_val(d);
                let src = self.read_scalar(i, 1, e)?;
                let de = self.denorm(Denorm::Sqrt, e, true, src, src);
                let r = self.push(
                    Op::FSqrt {
                        esz: e,
                        scalar: true,
                        base,
                        src,
                    },
                    Ty::V128,
                );
                self.check_xm(i, true, de);
                self.xmm[d] = Some(r);
            }
            M::Cvtss2sd | M::Cvtsd2ss => {
                let from = esz(m);
                let d = Self::xmm_reg(i, i.op0_register())?;
                let base = self.xmm_val(d);
                let src = self.read_scalar(i, 1, from)?;
                let de = self.denorm(Denorm::One, from, true, src, src);
                let r = self.push(
                    Op::FCvt {
                        to: 5 - from,
                        base,
                        src,
                    },
                    Ty::V128,
                );
                self.check_xm(i, true, de);
                self.xmm[d] = Some(r);
            }
            M::Cvtsi2ss | M::Cvtsi2sd => {
                let d = Self::xmm_reg(i, i.op0_register())?;
                let base = self.xmm_val(d);
                let ty = match i.code() {
                    Code::Cvtsi2ss_xmm_rm32 | Code::Cvtsi2sd_xmm_rm32 => Ty::I32,
                    Code::Cvtsi2ss_xmm_rm64 | Code::Cvtsi2sd_xmm_rm64 => Ty::I64,
                    _ => return Err(unsupported(i, "CVTSI2SS/SD form")),
                };
                let x = self.read(i, 1, ty)?;
                let r = self.push(
                    Op::FFromInt {
                        esz: esz(m),
                        base,
                        v: x,
                    },
                    Ty::V128,
                );
                self.check_xm(i, true, None);
                self.xmm[d] = Some(r);
            }
            M::Cvtss2si | M::Cvttss2si | M::Cvtsd2si | M::Cvttsd2si => {
                let e = esz(m);
                let ty = Ty::from_bytes(i.op0_register().size())
                    .filter(|t| matches!(t, Ty::I32 | Ty::I64))
                    .ok_or_else(|| unsupported(i, "destination"))?;
                let x = self.read_scalar(i, 1, e)?;
                let r = self.push(
                    Op::FToInt {
                        esz: e,
                        trunc: matches!(m, M::Cvttss2si | M::Cvttsd2si),
                        v: x,
                    },
                    ty,
                );
                self.check_xm(i, true, None);
                self.write_reg(i, i.op0_register(), r)?;
            }
            M::Comiss | M::Comisd | M::Ucomiss | M::Ucomisd => {
                let e = esz(m);
                let a = Self::xmm_reg(i, i.op0_register())?;
                let a = self.xmm_val(a);
                let b = self.read_scalar(i, 1, e)?;
                let de = self.denorm(Denorm::Two, e, true, a, b);
                let f = self.flags_op(
                    FlagOp::FCmp {
                        esz: e,
                        signal: matches!(m, M::Comiss | M::Comisd),
                    },
                    a,
                    b,
                    a,
                );
                self.check_xm(i, true, de);
                self.flags = Some(f);
            }
            M::Cmpss | M::Cmpsd => {
                if !matches!(
                    i.code(),
                    Code::Cmpss_xmm_xmmm32_imm8 | Code::Cmpsd_xmm_xmmm64_imm8
                ) {
                    return Ok(false);
                }
                let e = esz(m);
                let d = Self::xmm_reg(i, i.op0_register())?;
                let a = self.xmm_val(d);
                let b = self.read_scalar(i, 1, e)?;
                let de = self.denorm(Denorm::Two, e, true, a, b);
                let r = self.push(
                    Op::FCmpMask {
                        pred: (i.immediate8() & 7),
                        esz: e,
                        scalar: true,
                        a,
                        b,
                    },
                    Ty::V128,
                );
                self.check_xm(i, true, de);
                self.xmm[d] = Some(r);
            }
            _ => return Ok(false),
        }
        Ok(true)
    }

    /// Packed SSE/SSE2 float; `Ok(false)` when `m` is not one.
    /// ROUNDPS/PD/SS/SD (no DE: the SDM lists only IE and PE), SSE3 ADDSUB
    /// PS/PD, and SSE3 HADD/HSUB PS/PD as one lane-wise op on the even and odd
    /// lanes of `a ‖ b`. `Ok(false)` for anything else.
    pub(super) fn float_sse4(&mut self, i: &Instruction, m: M) -> Result<bool, Error> {
        match m {
            M::Roundps | M::Roundpd | M::Roundss | M::Roundsd => {
                let esz = if matches!(m, M::Roundpd | M::Roundsd) {
                    3
                } else {
                    2
                };
                let scalar = matches!(m, M::Roundss | M::Roundsd);
                let d = Self::xmm_reg(i, i.op0_register())?;
                let src = if scalar {
                    self.read_scalar(i, 1, esz)?
                } else {
                    self.read_x(i, 1, true)?
                };
                let base = self.xmm_val(d);
                let v = self.push(
                    Op::FRound {
                        esz,
                        scalar,
                        imm: i.immediate8() & 15,
                        base,
                        src,
                    },
                    Ty::V128,
                );
                self.check_xm(i, scalar, None);
                self.xmm[d] = Some(v);
            }
            M::Haddps | M::Haddpd | M::Hsubps | M::Hsubpd => {
                let esz = if matches!(m, M::Haddpd | M::Hsubpd) {
                    3
                } else {
                    2
                };
                let d = Self::xmm_reg(i, i.op0_register())?;
                let a = self.xmm_val(d);
                let b = self.read_x(i, 1, true)?;
                let (even, odd) = if esz == 2 {
                    ([0, 2, 4, 6, 0, 0, 0, 0], [1, 3, 5, 7, 0, 0, 0, 0])
                } else {
                    ([0, 2, 0, 0, 0, 0, 0, 0], [1, 3, 0, 0, 0, 0, 0, 0])
                };
                let x = self.push(
                    Op::VShuffle {
                        esz,
                        a,
                        b,
                        sel: even,
                    },
                    Ty::V128,
                );
                let y = self.push(
                    Op::VShuffle {
                        esz,
                        a,
                        b,
                        sel: odd,
                    },
                    Ty::V128,
                );
                let de = self.denorm(Denorm::Two, esz, false, x, y);
                let op = if matches!(m, M::Haddps | M::Haddpd) {
                    FOp::Add
                } else {
                    FOp::Sub
                };
                let v = self.push(
                    Op::FBin {
                        op,
                        esz,
                        scalar: false,
                        a: x,
                        b: y,
                    },
                    Ty::V128,
                );
                self.check_xm(i, false, de);
                self.xmm[d] = Some(v);
            }
            M::Addsubps | M::Addsubpd => {
                // Even lanes subtract, odd lanes add; the m128 form is 16-byte aligned.
                let esz = if m == M::Addsubpd { 3 } else { 2 };
                let d = Self::xmm_reg(i, i.op0_register())?;
                let a = self.xmm_val(d);
                let b = self.read_x(i, 1, true)?;
                let (v, de) = self.avx_addsub_128(esz, a, b);
                self.check_xm(i, false, de);
                self.xmm[d] = Some(v);
            }
            M::Dpps | M::Dppd => self.dot_product(i, m)?,
            _ => return Ok(false),
        }
        Ok(true)
    }

    /// DPPS/DPPD (SDM order): lanes not in imm[7:4] become +0.0 *before* the
    /// multiply, so they raise nothing; DPPS adds (p0+p1)+(p2+p3), DPPD p0+p1;
    /// the sum goes to the lanes in imm[3:0], +0.0 elsewhere.
    fn dot_product(&mut self, i: &Instruction, m: M) -> Result<(), Error> {
        let (esz, n) = if m == M::Dpps { (2u8, 4u8) } else { (3, 2) };
        let d = Self::xmm_reg(i, i.op0_register())?;
        let a = self.xmm_val(d);
        let b = self.read_x(i, 1, true)?;
        let imm = i.immediate8();
        let z = self.konst(Ty::I64, 0);
        let zero = self.push(Op::VFromInt(z), Ty::V128);
        let pick = |bits: u8| -> [u8; 8] {
            let mut sel = [0u8; 8];
            for (k, s) in sel.iter_mut().enumerate().take(n as usize) {
                *s = if bits >> k & 1 == 1 { k as u8 } else { n };
            }
            sel
        };
        let sel_in = pick(imm >> 4);
        let shuf = |t: &mut Self, a: Value, b: Value, sel: [u8; 8]| {
            t.push(Op::VShuffle { esz, a, b, sel }, Ty::V128)
        };
        let am = shuf(self, a, zero, sel_in);
        let bm = shuf(self, b, zero, sel_in);
        let fbin = |t: &mut Self, op: FOp, scalar: bool, a: Value, b: Value| {
            let de = t.denorm(Denorm::Two, esz, scalar, a, b);
            let r = t.push(
                Op::FBin {
                    op,
                    esz,
                    scalar,
                    a,
                    b,
                },
                Ty::V128,
            );
            t.check_xm(i, scalar, de);
            r
        };
        let mut p = fbin(self, FOp::Mul, false, am, bm);
        if m == M::Dpps {
            // Lanes 2 and 3 get +0.0: a packed add of leftovers could raise flags.
            // [p0, p2, 0, 0] and [p1, p3, 0, 0] are one UZP1 / UZP2 with the zero vector.
            let x = shuf(self, p, zero, [0, 2, 4, 6, 0, 0, 0, 0]);
            let y = shuf(self, p, zero, [1, 3, 5, 7, 0, 0, 0, 0]);
            p = fbin(self, FOp::Add, false, x, y);
        }
        // The scalar add reads only lane 0 of `hi`: broadcast lane 1 (one DUP).
        let hi = shuf(self, p, p, [1, 1, 1, 1, 0, 0, 0, 0]);
        let s = fbin(self, FOp::Add, true, p, hi);
        let mut sel_out = [0u8; 8];
        for (k, o) in sel_out.iter_mut().enumerate().take(n as usize) {
            *o = if imm >> k & 1 == 1 { 0 } else { n };
        }
        let v = shuf(self, s, zero, sel_out);
        self.xmm[d] = Some(v);
        Ok(())
    }

    pub(super) fn float_packed(&mut self, i: &Instruction, m: M) -> Result<bool, Error> {
        let pd = |s: M| -> u8 {
            if matches!(
                s,
                M::Addpd
                    | M::Subpd
                    | M::Mulpd
                    | M::Divpd
                    | M::Minpd
                    | M::Maxpd
                    | M::Sqrtpd
                    | M::Cmppd
            ) {
                3
            } else {
                2
            }
        };
        let arith = match m {
            M::Addps | M::Addpd => Some(FOp::Add),
            M::Subps | M::Subpd => Some(FOp::Sub),
            M::Mulps | M::Mulpd => Some(FOp::Mul),
            M::Divps | M::Divpd => Some(FOp::Div),
            M::Minps | M::Minpd => Some(FOp::Min),
            M::Maxps | M::Maxpd => Some(FOp::Max),
            _ => None,
        };
        if let Some(op) = arith {
            let e = pd(m);
            let d = Self::xmm_reg(i, i.op0_register())?;
            let a = self.xmm_val(d);
            let b = self.read_x(i, 1, true)?;
            let kind = if op == FOp::Div {
                Denorm::Div
            } else {
                Denorm::Two
            };
            let de = self.denorm(kind, e, false, a, b);
            let r = self.push(
                Op::FBin {
                    op,
                    esz: e,
                    scalar: false,
                    a,
                    b,
                },
                Ty::V128,
            );
            self.check_xm(i, false, de);
            self.xmm[d] = Some(r);
            return Ok(true);
        }
        let d = || Self::xmm_reg(i, i.op0_register());
        match m {
            M::Sqrtps | M::Sqrtpd => {
                let e = pd(m);
                let d = d()?;
                let src = self.read_x(i, 1, true)?;
                let de = self.denorm(Denorm::Sqrt, e, false, src, src);
                let r = self.push(
                    Op::FSqrt {
                        esz: e,
                        scalar: false,
                        base: src,
                        src,
                    },
                    Ty::V128,
                );
                self.check_xm(i, false, de);
                self.xmm[d] = Some(r);
            }
            M::Cmpps | M::Cmppd => {
                let e = pd(m);
                let d = d()?;
                let a = self.xmm_val(d);
                let b = self.read_x(i, 1, true)?;
                let de = self.denorm(Denorm::Two, e, false, a, b);
                let r = self.push(
                    Op::FCmpMask {
                        pred: i.immediate8() & 7,
                        esz: e,
                        scalar: false,
                        a,
                        b,
                    },
                    Ty::V128,
                );
                self.check_xm(i, false, de);
                self.xmm[d] = Some(r);
            }
            M::Cvtdq2ps
            | M::Cvtps2dq
            | M::Cvttps2dq
            | M::Cvtdq2pd
            | M::Cvtpd2dq
            | M::Cvttpd2dq
            | M::Cvtps2pd
            | M::Cvtpd2ps => {
                let d = d()?;
                // CVTDQ2PD and CVTPS2PD read 64 bits (any alignment).
                let half = matches!(m, M::Cvtdq2pd | M::Cvtps2pd);
                let src = if half {
                    self.read_scalar(i, 1, 3)?
                } else {
                    self.read_x(i, 1, true)?
                };
                let kind = match m {
                    M::Cvtdq2ps => CvtV::DqToPs,
                    M::Cvtps2dq => CvtV::PsToDq { trunc: false },
                    M::Cvttps2dq => CvtV::PsToDq { trunc: true },
                    M::Cvtdq2pd => CvtV::DqToPd,
                    M::Cvtpd2dq => CvtV::PdToDq { trunc: false },
                    M::Cvttpd2dq => CvtV::PdToDq { trunc: true },
                    M::Cvtps2pd => CvtV::PsToPd,
                    _ => CvtV::PdToPs,
                };
                let de = match kind {
                    CvtV::PsToPd => {
                        let lo = self.push(Op::VZext64(src), Ty::V128);
                        self.denorm(Denorm::One, 2, false, lo, lo)
                    }
                    CvtV::PdToPs => self.denorm(Denorm::One, 3, false, src, src),
                    _ => None,
                };
                let r = self.push(Op::FCvtV { kind, a: src }, Ty::V128);
                self.check_xm(i, false, de);
                self.xmm[d] = Some(r);
            }
            _ => return Ok(false),
        }
        Ok(true)
    }
}
