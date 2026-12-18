//! SSE3, SSSE3 and SSE4.1/4.2 integer and lane instructions (no MXCSR):
//! lane inserts/extracts, blends, widening moves, PSHUFB, PALIGNR, PTEST,
//! horizontal adds, min/max and compares. Legacy 16-byte memory operands
//! must be aligned (#GP), except LDDQU; narrower ones load only their size.

use super::{Loc, Tr, unsupported};
use crate::Error;
use crate::ir::{BinOp, Cast, FlagOp, IntCc, Op, Ty, VOp, VShift, Value};
use iced_x86::{Instruction, Mnemonic as M, OpKind};

impl Tr {
    /// `Ok(false)` when `m` is none of these.
    pub(super) fn sse4(&mut self, i: &Instruction, m: M) -> Result<bool, Error> {
        let min_max = |signed: bool, esz: u8, max: bool| {
            if max {
                VOp::Max { signed, esz }
            } else {
                VOp::Min { signed, esz }
            }
        };
        let vop = match m {
            M::Pshufb => Some(VOp::Shufb),
            M::Phaddw => Some(VOp::HAdd(1)),
            M::Phaddd => Some(VOp::HAdd(2)),
            M::Phaddsw => Some(VOp::HAddSw),
            M::Phsubw => Some(VOp::HSub(1)),
            M::Phsubd => Some(VOp::HSub(2)),
            M::Phsubsw => Some(VOp::HSubSw),
            M::Psignb => Some(VOp::Sign(0)),
            M::Psignw => Some(VOp::Sign(1)),
            M::Psignd => Some(VOp::Sign(2)),
            M::Pmulhrsw => Some(VOp::MulHrsw),
            M::Pmuldq => Some(VOp::MulSDq),
            M::Pmulld => Some(VOp::MulLo(2)),
            M::Pmaddubsw => Some(VOp::MAddUbsw),
            M::Pminsb => Some(min_max(true, 0, false)),
            M::Pminsd => Some(min_max(true, 2, false)),
            M::Pminuw => Some(min_max(false, 1, false)),
            M::Pminud => Some(min_max(false, 2, false)),
            M::Pmaxsb => Some(min_max(true, 0, true)),
            M::Pmaxsd => Some(min_max(true, 2, true)),
            M::Pmaxuw => Some(min_max(false, 1, true)),
            M::Pmaxud => Some(min_max(false, 2, true)),
            M::Pcmpeqq => Some(VOp::CmpEq(3)),
            M::Pcmpgtq => Some(VOp::CmpGt(3)),
            M::Packusdw => Some(VOp::PackUs(2)),
            _ => None,
        };
        if let Some(op) = vop {
            if i.op1_kind() == OpKind::Register && !i.op1_register().is_xmm() {
                return Err(unsupported(i, "MMX operand"));
            }
            let d = Self::xmm_reg(i, i.op0_register())?;
            let a = self.xmm_val(d);
            let b = self.read_x(i, 1, true)?;
            let v = self.push(Op::VBin(op, a, b), Ty::V128);
            self.xmm[d] = Some(v);
            return Ok(true);
        }
        match m {
            M::Pextrb | M::Pextrw | M::Pextrd | M::Pextrq | M::Extractps => self.extract(i, m)?,
            M::Pinsrb | M::Pinsrw | M::Pinsrd | M::Pinsrq => self.insert(i, m)?,
            M::Insertps => self.insertps(i)?,
            M::Crc32 => self.crc32(i)?,
            M::Maskmovdqu => self.maskmovdqu(i)?,
            M::Phminposuw => {
                let d = Self::xmm_reg(i, i.op0_register())?;
                let s = self.read_x(i, 1, true)?;
                let v = self.phminposuw_value(s);
                self.xmm[d] = Some(v);
            }
            M::Mpsadbw => {
                let d = Self::xmm_reg(i, i.op0_register())?;
                let a = self.xmm_val(d);
                let b = self.read_x(i, 1, true)?;
                let v = self.mpsadbw_value(a, b, i.immediate8());
                self.xmm[d] = Some(v);
            }
            M::Pcmpistri
            | M::Pcmpestri
            | M::Pcmpestri64
            | M::Pcmpistrm
            | M::Pcmpestrm
            | M::Pcmpestrm64 => self.pcmpstr(i, m)?,
            M::Blendps | M::Blendpd | M::Pblendw => {
                let (esz, n) = match m {
                    M::Blendps => (2, 4),
                    M::Blendpd => (3, 2),
                    _ => (1, 8),
                };
                let d = Self::xmm_reg(i, i.op0_register())?;
                let a = self.xmm_val(d);
                let b = self.read_x(i, 1, true)?;
                let k = i.immediate8();
                let mut sel = [0u8; 8];
                for (l, s) in sel.iter_mut().enumerate().take(n) {
                    *s = if k >> l & 1 != 0 {
                        (n + l) as u8
                    } else {
                        l as u8
                    };
                }
                let v = self.push(Op::VShuffle { esz, a, b, sel }, Ty::V128);
                self.xmm[d] = Some(v);
            }
            M::Blendvps | M::Blendvpd | M::Pblendvb => {
                // Lanes of the source where XMM0's lane is negative.
                let esz = match m {
                    M::Blendvps => 2,
                    M::Blendvpd => 3,
                    _ => 0,
                };
                let d = Self::xmm_reg(i, i.op0_register())?;
                let a = self.xmm_val(d);
                let b = self.read_x(i, 1, true)?;
                let x0 = self.xmm_val(0);
                let mask = self.push(
                    Op::VShiftImm {
                        kind: VShift::Ashr,
                        esz,
                        a: x0,
                        amt: (8 << esz) - 1,
                    },
                    Ty::V128,
                );
                let keep = self.push(Op::VBin(VOp::AndNot, mask, a), Ty::V128);
                let take = self.push(Op::VBin(VOp::And, mask, b), Ty::V128);
                let v = self.push(Op::VBin(VOp::Or, keep, take), Ty::V128);
                self.xmm[d] = Some(v);
            }
            M::Pmovsxbw
            | M::Pmovsxbd
            | M::Pmovsxbq
            | M::Pmovsxwd
            | M::Pmovsxwq
            | M::Pmovsxdq
            | M::Pmovzxbw
            | M::Pmovzxbd
            | M::Pmovzxbq
            | M::Pmovzxwd
            | M::Pmovzxwq
            | M::Pmovzxdq => {
                let name = alloc::format!("{m:?}");
                let sz = |c: u8| match c {
                    b'b' => 0,
                    b'w' => 1,
                    b'd' => 2,
                    _ => 3,
                };
                let b = name.as_bytes();
                let (from, to) = (sz(b[6]), sz(b[7]));
                let d = Self::xmm_reg(i, i.op0_register())?;
                let src = self.read_low(i, 1)?;
                let v = self.push(
                    Op::VExtend {
                        signed: b[4] == b's',
                        from,
                        to,
                        a: src,
                    },
                    Ty::V128,
                );
                self.xmm[d] = Some(v);
            }
            M::Palignr => {
                if i.op1_kind() == OpKind::Register && !i.op1_register().is_xmm() {
                    return Err(unsupported(i, "MMX operand"));
                }
                let d = Self::xmm_reg(i, i.op0_register())?;
                let hi = self.xmm_val(d);
                let lo = self.read_x(i, 1, true)?;
                let v = self.push(
                    Op::VAlign {
                        hi,
                        lo,
                        amt: i.immediate8(),
                    },
                    Ty::V128,
                );
                self.xmm[d] = Some(v);
            }
            M::Movddup | M::Movshdup | M::Movsldup => {
                let d = Self::xmm_reg(i, i.op0_register())?;
                let (esz, sel) = match m {
                    M::Movddup => (3, [0, 0, 0, 0, 0, 0, 0, 0]),
                    M::Movshdup => (2, [1, 1, 3, 3, 0, 0, 0, 0]),
                    _ => (2, [0, 0, 2, 2, 0, 0, 0, 0]),
                };
                // MOVDDUP reads only 8 bytes from memory.
                let s = if m == M::Movddup {
                    self.read_low(i, 1)?
                } else {
                    self.read_x(i, 1, true)?
                };
                let v = self.push(
                    Op::VShuffle {
                        esz,
                        a: s,
                        b: s,
                        sel,
                    },
                    Ty::V128,
                );
                self.xmm[d] = Some(v);
            }
            M::Rcpps | M::Rsqrtps | M::Rcpss | M::Rsqrtss => {
                let scalar = matches!(m, M::Rcpss | M::Rsqrtss);
                let d = Self::xmm_reg(i, i.op0_register())?;
                let src = if scalar {
                    self.read_low(i, 1)?
                } else {
                    self.read_x(i, 1, true)?
                };
                let base = self.xmm_val(d);
                let v = self.push(
                    Op::FRecip {
                        rsqrt: matches!(m, M::Rsqrtps | M::Rsqrtss),
                        scalar,
                        base,
                        src,
                    },
                    Ty::V128,
                );
                self.xmm[d] = Some(v);
            }
            M::Lddqu | M::Movntdqa => {
                let d = Self::xmm_reg(i, i.op0_register())?;
                let v = self.read_x(i, 1, m == M::Movntdqa)?;
                self.xmm[d] = Some(v);
            }
            M::Pabsb | M::Pabsw | M::Pabsd => {
                let esz = match m {
                    M::Pabsb => 0,
                    M::Pabsw => 1,
                    _ => 2,
                };
                let d = Self::xmm_reg(i, i.op0_register())?;
                let s = self.read_x(i, 1, true)?;
                let v = self.push(Op::VBin(VOp::Abs(esz), s, s), Ty::V128);
                self.xmm[d] = Some(v);
            }
            M::Ptest => {
                // ZF = (a & b) == 0, CF = (!a & b) == 0; the rest cleared.
                let d = Self::xmm_reg(i, i.op0_register())?;
                let a = self.xmm_val(d);
                let b = self.read_x(i, 1, true)?;
                let and = self.push(Op::VBin(VOp::And, a, b), Ty::V128);
                let andn = self.push(Op::VBin(VOp::AndNot, a, b), Ty::V128);
                let zf = self.v_is_zero(and);
                let cf = self.v_is_zero(andn);
                let six = self.konst(Ty::I64, 6);
                let zf = self.bin(BinOp::Shl, zf, six);
                let bits = self.bin(BinOp::Or, zf, cf);
                self.flags = Some(self.flags_op(FlagOp::Raw, bits, bits, bits));
            }
            M::Aesenc | M::Aesenclast | M::Aesdec | M::Aesdeclast => {
                if !self.aes {
                    return Err(unsupported(i, "AES-NI requires Features.aes"));
                }
                let d = Self::xmm_reg(i, i.op0_register())?;
                let a = self.xmm_val(d);
                let b = self.read_x(i, 1, true)?;
                let op = match m {
                    M::Aesenc => VOp::AesEnc,
                    M::Aesenclast => VOp::AesEncLast,
                    M::Aesdec => VOp::AesDec,
                    _ => VOp::AesDecLast,
                };
                let v = self.push(Op::VBin(op, a, b), Ty::V128);
                self.xmm[d] = Some(v);
            }
            M::Aesimc => {
                if !self.aes {
                    return Err(unsupported(i, "AES-NI requires Features.aes"));
                }
                let d = Self::xmm_reg(i, i.op0_register())?;
                let s = self.read_x(i, 1, true)?;
                let v = self.push(Op::VBin(VOp::AesImc, s, s), Ty::V128);
                self.xmm[d] = Some(v);
            }
            M::Aeskeygenassist => {
                if !self.aes {
                    return Err(unsupported(i, "AES-NI requires Features.aes"));
                }
                let d = Self::xmm_reg(i, i.op0_register())?;
                let s = self.read_x(i, 1, true)?;
                let imm = i.immediate8();
                let v = self.push(Op::VBin(VOp::AesKeyGenAssist(imm), s, s), Ty::V128);
                self.xmm[d] = Some(v);
            }
            M::Pclmulqdq => {
                if !self.pmull {
                    return Err(unsupported(i, "PCLMULQDQ requires Features.pmull"));
                }
                let d = Self::xmm_reg(i, i.op0_register())?;
                let a = self.xmm_val(d);
                let b = self.read_x(i, 1, true)?;
                let sel = i.immediate8() & 0x11;
                let v = self.push(Op::VBin(VOp::Pclmul(sel), a, b), Ty::V128);
                self.xmm[d] = Some(v);
            }
            M::Sha1rnds4 => {
                if !self.sha {
                    return Err(unsupported(i, "SHA-NI requires Features.sha"));
                }
                let d = Self::xmm_reg(i, i.op0_register())?;
                let a = self.xmm_val(d);
                let b = self.read_x(i, 1, true)?;
                let func = i.immediate8() & 3;
                let v = self.push(Op::VBin(VOp::Sha1Rnds4(func), a, b), Ty::V128);
                self.xmm[d] = Some(v);
            }
            M::Sha1nexte | M::Sha1msg1 | M::Sha1msg2 | M::Sha256msg1 | M::Sha256msg2 => {
                if !self.sha {
                    return Err(unsupported(i, "SHA-NI requires Features.sha"));
                }
                let d = Self::xmm_reg(i, i.op0_register())?;
                let a = self.xmm_val(d);
                let b = self.read_x(i, 1, true)?;
                let op = match m {
                    M::Sha1nexte => VOp::Sha1NextE,
                    M::Sha1msg1 => VOp::Sha1Msg1,
                    M::Sha1msg2 => VOp::Sha1Msg2,
                    M::Sha256msg1 => VOp::Sha256Msg1,
                    _ => VOp::Sha256Msg2,
                };
                let v = self.push(Op::VBin(op, a, b), Ty::V128);
                self.xmm[d] = Some(v);
            }
            M::Sha256rnds2 => {
                if !self.sha {
                    return Err(unsupported(i, "SHA-NI requires Features.sha"));
                }
                let d = Self::xmm_reg(i, i.op0_register())?;
                let dst = self.xmm_val(d);
                let src = self.read_x(i, 1, true)?;
                let wk = self.xmm_val(0);
                let v = self.push(Op::VSha256Rnds2 { dst, src, wk }, Ty::V128);
                self.xmm[d] = Some(v);
            }
            _ => return Ok(false),
        }
        Ok(true)
    }

    /// 1 when all 128 bits are zero, else 0 (I64).
    pub(super) fn v_is_zero(&mut self, v: Value) -> Value {
        let lo = self.push(Op::VLaneToInt(v, 0), Ty::I64);
        let hi = self.push(Op::VLaneToInt(v, 1), Ty::I64);
        let or = self.bin(BinOp::Or, lo, hi);
        let z = self.konst(Ty::I64, 0);
        let c = self.push(Op::Icmp(IntCc::Eq, or, z), Ty::B1);
        self.cast(Cast::Zext, c, Ty::I64)
    }

    /// An XMM register, or a narrow memory operand (its own size) loaded
    /// into the low lanes with the rest zero.
    pub(super) fn read_low(&mut self, i: &Instruction, n: u32) -> Result<Value, Error> {
        if i.op_kind(n) == OpKind::Register {
            let r = Self::xmm_reg(i, i.op_register(n))?;
            return Ok(self.xmm_val(r));
        }
        let a = self.addr(i)?;
        let ty = Ty::from_bytes(i.memory_size().size())
            .ok_or_else(|| unsupported(i, "memory operand size"))?;
        let x = self.load_fp(a, ty);
        let x = if ty.bits() < 32 {
            self.cast(Cast::Zext, x, Ty::I32)
        } else {
            x
        };
        Ok(self.push(Op::VFromInt(x), Ty::V128))
    }

    /// PEXTRB/W/D/Q, EXTRACTPS: a lane to a GPR (zero-extended) or memory.
    fn extract(&mut self, i: &Instruction, m: M) -> Result<(), Error> {
        let esz = match m {
            M::Pextrb => 0,
            M::Pextrw => 1,
            M::Pextrd | M::Extractps => 2,
            _ => 3,
        };
        if !i.op1_register().is_xmm() {
            return Err(unsupported(i, "MMX operand"));
        }
        let s = Self::xmm_reg(i, i.op1_register())?;
        let a = self.xmm_val(s);
        let lane = i.immediate8() & ((16 >> esz) - 1);
        let ty = if esz == 3 { Ty::I64 } else { Ty::I32 };
        let x = self.push(Op::VGetLane { a, esz, lane }, ty);
        match self.loc(i, 0)? {
            Loc::Reg(r) => {
                let x = self.cast(Cast::Zext, x, Ty::from_bytes(r.size()).unwrap_or(ty));
                self.write_reg(i, r, x)
            }
            Loc::Mem(addr, _) => {
                let t = Ty::from_bytes(1 << esz).unwrap_or(ty);
                let x = self.cast(Cast::Trunc, x, t);
                self.store_fp(addr, x);
                Ok(())
            }
        }
    }

    /// PINSRB/W/D/Q: a GPR's low bits or a memory element into a lane.
    fn insert(&mut self, i: &Instruction, m: M) -> Result<(), Error> {
        let esz = match m {
            M::Pinsrb => 0,
            M::Pinsrw => 1,
            M::Pinsrd => 2,
            _ => 3,
        };
        if !i.op0_register().is_xmm() {
            return Err(unsupported(i, "MMX operand"));
        }
        let d = Self::xmm_reg(i, i.op0_register())?;
        let ty = if esz == 3 { Ty::I64 } else { Ty::I32 };
        let x = match i.op1_kind() {
            OpKind::Register => {
                let v = self.read_reg(i, i.op1_register())?;
                self.cast(Cast::Trunc, v, ty)
            }
            _ => {
                let a = self.addr(i)?;
                let t = Ty::from_bytes(1 << esz).unwrap_or(ty);
                let v = self.load_fp(a, t);
                self.cast(Cast::Zext, v, ty)
            }
        };
        let base = self.xmm_val(d);
        let lane = i.immediate8() & ((16 >> esz) - 1);
        let v = self.push(
            Op::VSetLane {
                base,
                v: x,
                esz,
                lane,
            },
            Ty::V128,
        );
        self.xmm[d] = Some(v);
        Ok(())
    }

    /// INSERTPS: source lane imm[7:6] (register) or the m32 into lane
    /// imm[5:4], then zero the lanes in imm[3:0].
    fn insertps(&mut self, i: &Instruction) -> Result<(), Error> {
        let d = Self::xmm_reg(i, i.op0_register())?;
        let k = i.immediate8();
        let (src, si) = match i.op1_kind() {
            OpKind::Register => {
                let s = Self::xmm_reg(i, i.op1_register())?;
                (self.xmm_val(s), k >> 6)
            }
            _ => (self.read_low(i, 1)?, 0),
        };
        let base = self.xmm_val(d);
        let mut v = self.push(
            Op::VLane {
                base,
                v: src,
                esz: 2,
                di: (k >> 4) & 3,
                si,
            },
            Ty::V128,
        );
        if k & 15 != 0 {
            let z = self.konst(Ty::I64, 0);
            let zero = self.push(Op::VFromInt(z), Ty::V128);
            let mut sel = [0u8; 8];
            for (l, s) in sel.iter_mut().enumerate().take(4) {
                *s = if k >> l & 1 != 0 {
                    4 + l as u8
                } else {
                    l as u8
                };
            }
            v = self.push(
                Op::VShuffle {
                    esz: 2,
                    a: v,
                    b: zero,
                    sel,
                },
                Ty::V128,
            );
        }
        self.xmm[d] = Some(v);
        Ok(())
    }
}
