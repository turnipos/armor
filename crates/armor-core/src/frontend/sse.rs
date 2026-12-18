//! SSE/SSE2 moves, integer/bitwise ops, shuffles and packs: bit-exact, no
//! MXCSR involved (float ops are in `float.rs`). Legacy SSE 16-byte memory
//! operands must be aligned (#GP otherwise), except for the explicitly
//! unaligned moves.

use super::{Tr, unsupported};
use crate::Error;
use crate::ir::{BinOp, Cast, ExitKind, IntCc, Op, TrapKind, Ty, VOp, VShift, Value};
use iced_x86::{Code, Instruction, Mnemonic as M, OpKind, Register};

impl Tr {
    pub(super) fn xmm_reg(i: &Instruction, r: Register) -> Result<usize, Error> {
        if r.is_xmm() && r.number() < 16 {
            Ok(r.number())
        } else {
            Err(unsupported(i, "register operand"))
        }
    }

    fn set_xmm(&mut self, n: usize, v: Value) {
        self.xmm[n] = Some(v);
    }

    /// The memory operand's address, with a #GP side exit when `aligned`
    /// and the address is not a multiple of 16.
    pub(super) fn m128(&mut self, i: &Instruction, aligned: bool) -> Result<Value, Error> {
        let a = self.addr(i)?;
        if aligned {
            let m = self.konst(Ty::I64, 15);
            let t = self.bin(BinOp::And, a, m);
            let z = self.konst(Ty::I64, 0);
            let c = self.push(Op::Icmp(IntCc::Ne, t, z), Ty::B1);
            self.side_exit(
                c,
                ExitKind::Trap {
                    kind: TrapKind::Protection,
                    pc: i.ip(),
                },
            );
        }
        Ok(a)
    }

    /// An XMM or 16-byte memory source.
    pub(super) fn read_x(
        &mut self,
        i: &Instruction,
        n: u32,
        aligned: bool,
    ) -> Result<Value, Error> {
        match i.op_kind(n) {
            OpKind::Register => {
                let r = Self::xmm_reg(i, i.op_register(n))?;
                Ok(self.xmm_val(r))
            }
            OpKind::Memory => {
                let a = self.m128(i, aligned)?;
                Ok(self.load(a, Ty::V128))
            }
            _ => Err(unsupported(i, "operand kind")),
        }
    }

    pub(super) fn sse(&mut self, i: &Instruction, m: M) -> Result<(), Error> {
        let shift = |k: VShift, e: u8| Some(VOp::Shift(k, e));
        let vop = match m {
            M::Andps | M::Andpd | M::Pand => Some(VOp::And),
            M::Andnps | M::Andnpd | M::Pandn => Some(VOp::AndNot),
            M::Orps | M::Orpd | M::Por => Some(VOp::Or),
            M::Xorps | M::Xorpd | M::Pxor => Some(VOp::Xor),
            M::Paddb => Some(VOp::Add(0)),
            M::Paddw => Some(VOp::Add(1)),
            M::Paddd => Some(VOp::Add(2)),
            M::Paddq => Some(VOp::Add(3)),
            M::Psubb => Some(VOp::Sub(0)),
            M::Psubw => Some(VOp::Sub(1)),
            M::Psubd => Some(VOp::Sub(2)),
            M::Psubq => Some(VOp::Sub(3)),
            M::Paddsb | M::Paddsw | M::Paddusb | M::Paddusw => Some(VOp::AddSat {
                signed: matches!(m, M::Paddsb | M::Paddsw),
                esz: matches!(m, M::Paddsw | M::Paddusw) as u8,
            }),
            M::Psubsb | M::Psubsw | M::Psubusb | M::Psubusw => Some(VOp::SubSat {
                signed: matches!(m, M::Psubsb | M::Psubsw),
                esz: matches!(m, M::Psubsw | M::Psubusw) as u8,
            }),
            M::Pcmpeqb => Some(VOp::CmpEq(0)),
            M::Pcmpeqw => Some(VOp::CmpEq(1)),
            M::Pcmpeqd => Some(VOp::CmpEq(2)),
            M::Pcmpgtb => Some(VOp::CmpGt(0)),
            M::Pcmpgtw => Some(VOp::CmpGt(1)),
            M::Pcmpgtd => Some(VOp::CmpGt(2)),
            M::Pmullw => Some(VOp::MulLo(1)),
            M::Pmulhw => Some(VOp::MulHi { signed: true }),
            M::Pmulhuw => Some(VOp::MulHi { signed: false }),
            M::Pmuludq => Some(VOp::MulUDq),
            M::Pmaddwd => Some(VOp::MAddWd),
            M::Psadbw => Some(VOp::SadBw),
            M::Pavgb => Some(VOp::Avg(0)),
            M::Pavgw => Some(VOp::Avg(1)),
            M::Pmaxsw => Some(VOp::Max {
                signed: true,
                esz: 1,
            }),
            M::Pmaxub => Some(VOp::Max {
                signed: false,
                esz: 0,
            }),
            M::Pminsw => Some(VOp::Min {
                signed: true,
                esz: 1,
            }),
            M::Pminub => Some(VOp::Min {
                signed: false,
                esz: 0,
            }),
            M::Punpcklbw => Some(VOp::UnpackLo(0)),
            M::Punpcklwd => Some(VOp::UnpackLo(1)),
            M::Punpckldq | M::Unpcklps => Some(VOp::UnpackLo(2)),
            M::Punpcklqdq | M::Unpcklpd => Some(VOp::UnpackLo(3)),
            M::Punpckhbw => Some(VOp::UnpackHi(0)),
            M::Punpckhwd => Some(VOp::UnpackHi(1)),
            M::Punpckhdq | M::Unpckhps => Some(VOp::UnpackHi(2)),
            M::Punpckhqdq | M::Unpckhpd => Some(VOp::UnpackHi(3)),
            M::Packsswb => Some(VOp::PackSs(1)),
            M::Packssdw => Some(VOp::PackSs(2)),
            M::Packuswb => Some(VOp::PackUs(1)),
            _ if i.op1_kind() == OpKind::Immediate8 => None,
            M::Psllw => shift(VShift::Shl, 1),
            M::Pslld => shift(VShift::Shl, 2),
            M::Psllq => shift(VShift::Shl, 3),
            M::Psrlw => shift(VShift::Lshr, 1),
            M::Psrld => shift(VShift::Lshr, 2),
            M::Psrlq => shift(VShift::Lshr, 3),
            M::Psraw => shift(VShift::Ashr, 1),
            M::Psrad => shift(VShift::Ashr, 2),
            _ => None,
        };
        if let Some(op) = vop {
            let d = Self::xmm_reg(i, i.op0_register())?;
            let a = self.xmm_val(d);
            let b = self.read_x(i, 1, true)?;
            let v = self.push(Op::VBin(op, a, b), Ty::V128);
            self.set_xmm(d, v);
            return Ok(());
        }
        if self.sse_shuffle(i, m)? {
            return Ok(());
        }
        if self.sse4(i, m)? {
            return Ok(());
        }
        match m {
            M::Movaps | M::Movapd | M::Movdqa | M::Movups | M::Movupd | M::Movdqu => {
                let aligned = matches!(m, M::Movaps | M::Movapd | M::Movdqa);
                if i.op0_kind() == OpKind::Register {
                    let d = Self::xmm_reg(i, i.op0_register())?;
                    let v = self.read_x(i, 1, aligned)?;
                    self.set_xmm(d, v);
                } else {
                    let s = Self::xmm_reg(i, i.op1_register())?;
                    let a = self.m128(i, aligned)?;
                    let v = self.xmm_val(s);
                    self.store(a, v);
                }
                Ok(())
            }
            M::Movd | M::Movq => self.movdq(i),
            M::Movss | M::Movsd if self.movs_form(i) => self.movs(i),
            _ if self.float_scalar(i, m)? => Ok(()),
            _ if self.float_packed(i, m)? => Ok(()),
            _ if self.float_sse4(i, m)? => Ok(()),
            _ => Err(unsupported(i, "instruction")),
        }
    }

    /// Immediate shifts, shuffles, masks and half moves; `Ok(false)` when `m`
    /// is none of them.
    fn sse_shuffle(&mut self, i: &Instruction, m: M) -> Result<bool, Error> {
        let imm_shift = match m {
            M::Psllw => Some((VShift::Shl, 1)),
            M::Pslld => Some((VShift::Shl, 2)),
            M::Psllq => Some((VShift::Shl, 3)),
            M::Psrlw => Some((VShift::Lshr, 1)),
            M::Psrld => Some((VShift::Lshr, 2)),
            M::Psrlq => Some((VShift::Lshr, 3)),
            M::Psraw => Some((VShift::Ashr, 1)),
            M::Psrad => Some((VShift::Ashr, 2)),
            _ => None,
        };
        if let Some((kind, esz)) = imm_shift {
            let d = Self::xmm_reg(i, i.op0_register())?;
            let a = self.xmm_val(d);
            let v = self.push(
                Op::VShiftImm {
                    kind,
                    esz,
                    a,
                    amt: i.immediate8(),
                },
                Ty::V128,
            );
            self.set_xmm(d, v);
            return Ok(true);
        }
        match m {
            M::Pslldq | M::Psrldq => {
                let d = Self::xmm_reg(i, i.op0_register())?;
                let a = self.xmm_val(d);
                let v = self.push(
                    Op::VByteShift {
                        left: m == M::Pslldq,
                        a,
                        amt: i.immediate8(),
                    },
                    Ty::V128,
                );
                self.set_xmm(d, v);
            }
            M::Shufps | M::Shufpd | M::Pshufd | M::Pshuflw | M::Pshufhw => {
                let d = Self::xmm_reg(i, i.op0_register())?;
                let src = self.read_x(i, 1, true)?;
                let k = i.immediate8();
                let f = |n: u8| (k >> (2 * n)) & 3;
                let (esz, a, b, sel) = match m {
                    M::Shufps => {
                        let a = self.xmm_val(d);
                        (2, a, src, [f(0), f(1), 4 + f(2), 4 + f(3), 0, 0, 0, 0])
                    }
                    M::Shufpd => {
                        let a = self.xmm_val(d);
                        (3, a, src, [k & 1, 2 + ((k >> 1) & 1), 0, 0, 0, 0, 0, 0])
                    }
                    M::Pshufd => (2, src, src, [f(0), f(1), f(2), f(3), 0, 0, 0, 0]),
                    M::Pshuflw => (1, src, src, [f(0), f(1), f(2), f(3), 4, 5, 6, 7]),
                    _ => (
                        1,
                        src,
                        src,
                        [0, 1, 2, 3, 4 + f(0), 4 + f(1), 4 + f(2), 4 + f(3)],
                    ),
                };
                let v = self.push(Op::VShuffle { esz, a, b, sel }, Ty::V128);
                self.set_xmm(d, v);
            }
            M::Pmovmskb | M::Movmskps | M::Movmskpd => {
                let s = Self::xmm_reg(i, i.op1_register())?;
                let a = self.xmm_val(s);
                let esz = match m {
                    M::Pmovmskb => 0,
                    M::Movmskps => 2,
                    _ => 3,
                };
                let r = self.push(Op::VMovMask { esz, a }, Ty::I32);
                let r = match i.op0_register().size() {
                    4 => r,
                    8 => self.cast(Cast::Zext, r, Ty::I64),
                    _ => return Err(unsupported(i, "destination")),
                };
                self.write_reg(i, i.op0_register(), r)?;
            }
            M::Movhlps | M::Movlhps => {
                let d = Self::xmm_reg(i, i.op0_register())?;
                let s = Self::xmm_reg(i, i.op1_register())?;
                let (base, v) = (self.xmm_val(d), self.xmm_val(s));
                let (di, si) = if m == M::Movhlps { (0, 1) } else { (1, 0) };
                let r = self.push(
                    Op::VLane {
                        base,
                        v,
                        esz: 3,
                        di,
                        si,
                    },
                    Ty::V128,
                );
                self.set_xmm(d, r);
            }
            M::Movlps | M::Movlpd | M::Movhps | M::Movhpd => {
                let high = matches!(m, M::Movhps | M::Movhpd);
                let a = self.addr(i)?;
                if i.op0_kind() == OpKind::Register {
                    let d = Self::xmm_reg(i, i.op0_register())?;
                    let base = self.xmm_val(d);
                    let x = self.load_fp(a, Ty::I64);
                    let v = self.push(Op::VFromInt(x), Ty::V128);
                    let r = self.push(
                        Op::VLane {
                            base,
                            v,
                            esz: 3,
                            di: high as u8,
                            si: 0,
                        },
                        Ty::V128,
                    );
                    self.set_xmm(d, r);
                } else {
                    let s = Self::xmm_reg(i, i.op1_register())?;
                    let x = self.xmm_val(s);
                    let v = self.push(Op::VLaneToInt(x, high as u8), Ty::I64);
                    self.store_fp(a, v);
                }
            }
            _ => return Ok(false),
        }
        Ok(true)
    }

    /// MOVD/MOVQ between XMM and GPR/memory, and MOVQ xmm, xmm/m64.
    fn movdq(&mut self, i: &Instruction) -> Result<(), Error> {
        let ty = match i.code() {
            Code::Movd_xmm_rm32 | Code::Movd_rm32_xmm => Ty::I32,
            Code::Movq_xmm_rm64
            | Code::Movq_rm64_xmm
            | Code::Movq_xmm_xmmm64
            | Code::Movq_xmmm64_xmm => Ty::I64,
            _ => return Err(unsupported(i, "MOVD/MOVQ form")),
        };
        let to_xmm = matches!(
            i.code(),
            Code::Movd_xmm_rm32 | Code::Movq_xmm_rm64 | Code::Movq_xmm_xmmm64
        ) || (i.code() == Code::Movq_xmmm64_xmm && i.op0_kind() == OpKind::Register);
        if to_xmm {
            let d = Self::xmm_reg(i, i.op0_register())?;
            let v = match i.op1_kind() {
                OpKind::Register if i.op1_register().is_xmm() => {
                    let s = Self::xmm_reg(i, i.op1_register())?;
                    let x = self.xmm_val(s);
                    self.push(Op::VZext64(x), Ty::V128)
                }
                OpKind::Memory => {
                    let a = self.addr(i)?;
                    let x = self.load_fp(a, ty);
                    self.push(Op::VFromInt(x), Ty::V128)
                }
                _ => {
                    let x = self.read(i, 1, ty)?;
                    self.push(Op::VFromInt(x), Ty::V128)
                }
            };
            self.set_xmm(d, v);
            return Ok(());
        }
        let s = Self::xmm_reg(i, i.op1_register())?;
        let x = self.xmm_val(s);
        let v = self.push(Op::VToInt(x), ty);
        if i.op0_kind() == OpKind::Memory {
            let a = self.addr(i)?;
            self.store_fp(a, v);
            return Ok(());
        }
        let d = self.loc(i, 0)?;
        self.put(i, d, v)
    }

    fn movs_form(&self, i: &Instruction) -> bool {
        matches!(
            i.code(),
            Code::Movss_xmm_xmmm32
                | Code::Movss_xmmm32_xmm
                | Code::Movsd_xmm_xmmm64
                | Code::Movsd_xmmm64_xmm
        )
    }

    /// MOVSS/MOVSD (the SSE forms, not the string moves).
    fn movs(&mut self, i: &Instruction) -> Result<(), Error> {
        let (esz, ty) = match i.code() {
            Code::Movss_xmm_xmmm32 | Code::Movss_xmmm32_xmm => (2, Ty::I32),
            Code::Movsd_xmm_xmmm64 | Code::Movsd_xmmm64_xmm => (3, Ty::I64),
            _ => return Err(unsupported(i, "string move")),
        };
        match (i.op0_kind(), i.op1_kind()) {
            (OpKind::Register, OpKind::Register) => {
                let d = Self::xmm_reg(i, i.op0_register())?;
                let s = Self::xmm_reg(i, i.op1_register())?;
                let base = self.xmm_val(d);
                let x = self.xmm_val(s);
                let v = self.push(Op::VInsLow { base, v: x, esz }, Ty::V128);
                self.set_xmm(d, v);
            }
            (OpKind::Register, OpKind::Memory) => {
                // A load clears the upper lanes.
                let d = Self::xmm_reg(i, i.op0_register())?;
                let a = self.addr(i)?;
                let x = self.load_fp(a, ty);
                let v = self.push(Op::VFromInt(x), Ty::V128);
                self.set_xmm(d, v);
            }
            (OpKind::Memory, OpKind::Register) => {
                let s = Self::xmm_reg(i, i.op1_register())?;
                let a = self.addr(i)?;
                let x = self.xmm_val(s);
                let v = self.push(Op::VToInt(x), ty);
                self.store_fp(a, v);
            }
            _ => return Err(unsupported(i, "operands")),
        }
        Ok(())
    }
}
