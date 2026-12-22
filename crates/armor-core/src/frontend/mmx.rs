//! MMX instruction translation (Intel SDM Vol. 1 §9, Vol. 2).
//!
//! `mm0`–`mm7` alias the low 64 bits of physical x87 slots `CpuState.x87_st[0..8]`
//! (indexed physically, independent of `TOP`). Per Intel SDM Vol. 1 Table 9-1:
//! - Writes to an MMX register clear `x87_fsw.TOP` to 0 and set `x87_ftw = 0x0000` (all valid).
//! - Reads from an MMX register clear `x87_fsw.TOP` to 0.
//! - `EMMS` sets `x87_ftw = 0xffff` (all empty) and clears `x87_fsw.TOP` to 0.
//!
//! Invariant I3: every memory operand (`Op::Load` / `Op::Store` / `Op::MaskMovQ`)
//! runs before any `x87_st`, `x87_fsw`, or `x87_ftw` mutation.

use super::{Loc, Tr, unsupported};
use crate::Error;
use crate::ir::{BinOp, Cast, CvtV, HostReg, IntCc, Op, Ordering, Ty, VOp, VShift, Value, X87Ctrl};
use crate::state::X87_FTW_EMPTY;
use iced_x86::{Instruction, Mnemonic as M, OpKind, Register};

impl Tr {
    /// True when `i` is an MMX instruction (uses `mm0`–`mm7` or is `EMMS`).
    pub(super) fn is_mmx(i: &Instruction, m: M) -> bool {
        matches!(
            m,
            M::Emms
                | M::Movntq
                | M::Maskmovq
                | M::Pshufw
                | M::Movq2dq
                | M::Movdq2q
                | M::Cvtps2pi
                | M::Cvttps2pi
                | M::Cvtpd2pi
                | M::Cvttpd2pi
                | M::Cvtpi2ps
                | M::Cvtpi2pd
        ) || (0..i.op_count()).any(|n| i.op_kind(n) == OpKind::Register && i.op_register(n).is_mm())
    }

    /// Linear address of the implicit `[rDI]`/`[eDI]` store operand of MASKMOVQ/MASKMOVDQU
    /// (segment override and 32-bit wrap included).
    pub(super) fn maskmov_addr(&mut self, i: &Instruction) -> Result<Value, Error> {
        let mut addr = match i.op0_kind() {
            OpKind::MemorySegEDI => {
                let edi = self.read_reg(i, Register::EDI)?;
                self.cast(Cast::Zext, edi, Ty::I64)
            }
            OpKind::MemorySegRDI | OpKind::Register => self.reg64(7),
            _ => return Err(unsupported(i, "maskmov addressing")),
        };
        match i.memory_segment() {
            Register::FS => {
                let base = self.push(Op::ReadHost(HostReg::FsBase), Ty::I64);
                addr = self.bin(BinOp::Add, addr, base);
            }
            Register::GS => {
                let base = self.push(Op::ReadHost(HostReg::GsBase), Ty::I64);
                addr = self.bin(BinOp::Add, addr, base);
            }
            _ => {}
        }
        if self.x86 {
            addr = self.zext32(addr);
            addr = self.lin(addr);
        }
        Ok(addr)
    }

    /// MASKMOVDQU / VMASKMOVDQU: byte `k` of the data register goes to `[rDI + k]` iff bit 7
    /// of byte `k` of the mask register is set; masked-off bytes neither write nor fault.
    pub(super) fn maskmovdqu(&mut self, i: &Instruction) -> Result<(), Error> {
        let n = i.op_count();
        if n < 3 {
            return Err(unsupported(i, "maskmovdqu operands"));
        }
        let d = Self::xmm_reg(i, i.op_register(n - 2))?;
        let k = Self::xmm_reg(i, i.op_register(n - 1))?;
        let data = self.xmm_val(d);
        let mask = self.xmm_val(k);
        let addr = self.maskmov_addr(i)?;
        self.push(
            Op::VMaskStore {
                addr,
                mask,
                data,
                esz: 0,
                ord: Ordering::Tso,
            },
            Ty::Unit,
        );
        Ok(())
    }

    pub(super) fn mmx(&mut self, i: &Instruction, m: M) -> Result<(), Error> {
        self.x87_flush_and_sync_ie();
        match m {
            M::Emms => {
                let empty = self.konst(Ty::I16, X87_FTW_EMPTY as u64);
                self.push(Op::SetX87Ctrl(X87Ctrl::Ftw, empty), Ty::Unit);
                let z = self.konst(Ty::I16, 0);
                self.push(Op::SetX87Ctrl(X87Ctrl::MmxMask, z), Ty::Unit);
                self.mmx_clear_top();
                return Ok(());
            }
            M::Movq | M::Movd => return self.mmx_movdq(i),
            M::Cvtps2pi | M::Cvttps2pi | M::Cvtpd2pi | M::Cvttpd2pi => {
                return self.mmx_cvt_to_pi(i, m);
            }
            M::Cvtpi2ps | M::Cvtpi2pd => return self.mmx_cvt_from_pi(i, m),
            M::Movq2dq => {
                let d = Self::xmm_reg(i, i.op0_register())?;
                let s = Self::mm_reg(i, i.op1_register())?;
                let v64 = self.mmx_read_reg(s);
                let v128 = self.push(Op::VFromInt(v64), Ty::V128);
                self.xmm[d] = Some(v128);
                self.mmx_mark_read();
                return Ok(());
            }
            M::Movdq2q => {
                let d = Self::mm_reg(i, i.op0_register())?;
                let s = Self::xmm_reg(i, i.op1_register())?;
                let x = self.xmm_val(s);
                let v64 = self.push(Op::VToInt(x), Ty::I64);
                self.mmx_write_reg(d, v64);
                return Ok(());
            }
            M::Movntq => {
                let s = Self::mm_reg(i, i.op1_register())?;
                let a = self.addr(i)?;
                let v64 = self.mmx_read_reg(s);
                let st = self.store_fp(a, v64);
                self.mark_nontemporal(st);
                self.mmx_mark_read();
                return Ok(());
            }
            M::Maskmovq => {
                // iced-x86 `Maskmovq_rDI_mm_mm`: op0 is MemorySegRDI/EDI, op1 = data, op2 = mask.
                let (d_reg, m_reg) = if i.op_count() == 3 {
                    (
                        Self::mm_reg(i, i.op1_register())?,
                        Self::mm_reg(i, i.op2_register())?,
                    )
                } else {
                    (
                        Self::mm_reg(i, i.op0_register())?,
                        Self::mm_reg(i, i.op1_register())?,
                    )
                };
                let data = self.mmx_read_reg(d_reg);
                let mask = self.mmx_read_reg(m_reg);
                let addr = self.maskmov_addr(i)?;
                self.push(
                    Op::MaskMovQ {
                        addr,
                        data,
                        mask,
                        ord: Ordering::Tso,
                    },
                    Ty::Unit,
                );
                self.mmx_mark_read();
                return Ok(());
            }
            M::Pshufw => {
                let d = Self::mm_reg(i, i.op0_register())?;
                let src = self.mmx_read_src(i, 1)?;
                let sv = self.push(Op::VFromInt(src), Ty::V128);
                let k = i.immediate8();
                let f = |n: u8| (k >> (2 * n)) & 3;
                let sel = [f(0), f(1), f(2), f(3), 4, 5, 6, 7];
                let res = self.push(
                    Op::VShuffle {
                        esz: 1,
                        a: sv,
                        b: sv,
                        sel,
                    },
                    Ty::V128,
                );
                let r64 = self.push(Op::VToInt(res), Ty::I64);
                self.mmx_write_reg(d, r64);
                return Ok(());
            }
            M::Pinsrw => {
                let d = Self::mm_reg(i, i.op0_register())?;
                let x = match i.op1_kind() {
                    OpKind::Register => {
                        let v = self.read_reg(i, i.op1_register())?;
                        self.cast(Cast::Trunc, v, Ty::I32)
                    }
                    OpKind::Memory => {
                        let a = self.addr(i)?;
                        let v = self.load(a, Ty::I16);
                        self.cast(Cast::Zext, v, Ty::I32)
                    }
                    _ => return Err(unsupported(i, "pinsrw operand")),
                };
                let base64 = self.mmx_read_reg(d);
                let base = self.push(Op::VFromInt(base64), Ty::V128);
                let lane = i.immediate8() & 3;
                let res = self.push(
                    Op::VSetLane {
                        base,
                        v: x,
                        esz: 1,
                        lane,
                    },
                    Ty::V128,
                );
                let r64 = self.push(Op::VToInt(res), Ty::I64);
                self.mmx_write_reg(d, r64);
                return Ok(());
            }
            M::Pextrw => {
                let s = Self::mm_reg(i, i.op1_register())?;
                let src64 = self.mmx_read_reg(s);
                let src = self.push(Op::VFromInt(src64), Ty::V128);
                let lane = i.immediate8() & 3;
                let x = self.push(
                    Op::VGetLane {
                        a: src,
                        esz: 1,
                        lane,
                    },
                    Ty::I32,
                );
                let dst = i.op0_register();
                let x = self.cast(Cast::Zext, x, Ty::from_bytes(dst.size()).unwrap_or(Ty::I32));
                self.write_reg(i, dst, x)?;
                self.mmx_mark_read();
                return Ok(());
            }
            M::Pmovmskb => {
                let s = Self::mm_reg(i, i.op1_register())?;
                let src64 = self.mmx_read_reg(s);
                let src = self.push(Op::VFromInt(src64), Ty::V128);
                let r = self.push(Op::VMovMask { esz: 0, a: src }, Ty::I32);
                let dst = i.op0_register();
                let r = match dst.size() {
                    4 => r,
                    8 => self.cast(Cast::Zext, r, Ty::I64),
                    _ => return Err(unsupported(i, "pmovmskb destination")),
                };
                self.write_reg(i, dst, r)?;
                self.mmx_mark_read();
                return Ok(());
            }
            M::Punpcklbw | M::Punpcklwd | M::Punpckldq => {
                let esz = match m {
                    M::Punpcklbw => 0,
                    M::Punpcklwd => 1,
                    _ => 2,
                };
                let d = Self::mm_reg(i, i.op0_register())?;
                let b64 = self.mmx_read_src(i, 1)?;
                let a64 = self.mmx_read_reg(d);
                let av = self.push(Op::VFromInt(a64), Ty::V128);
                let bv = self.push(Op::VFromInt(b64), Ty::V128);
                let res = self.push(Op::VBin(VOp::UnpackLo(esz), av, bv), Ty::V128);
                let r64 = self.push(Op::VToInt(res), Ty::I64);
                self.mmx_write_reg(d, r64);
                return Ok(());
            }
            M::Punpckhbw | M::Punpckhwd | M::Punpckhdq => {
                let esz = match m {
                    M::Punpckhbw => 0,
                    M::Punpckhwd => 1,
                    _ => 2,
                };
                let d = Self::mm_reg(i, i.op0_register())?;
                let b64 = self.mmx_read_src(i, 1)?;
                let a64 = self.mmx_read_reg(d);
                let av = self.push(Op::VFromInt(a64), Ty::V128);
                let bv = self.push(Op::VFromInt(b64), Ty::V128);
                // High 64 bits of 128-bit ZIP1 interleave the upper 32 bits of both low halves.
                let res = self.push(Op::VBin(VOp::UnpackLo(esz), av, bv), Ty::V128);
                let r64 = self.push(Op::VLaneToInt(res, 1), Ty::I64);
                self.mmx_write_reg(d, r64);
                return Ok(());
            }
            M::Packsswb | M::Packssdw | M::Packuswb => {
                let op = match m {
                    M::Packsswb => VOp::PackSs(1),
                    M::Packssdw => VOp::PackSs(2),
                    _ => VOp::PackUs(1),
                };
                let d = Self::mm_reg(i, i.op0_register())?;
                let b64 = self.mmx_read_src(i, 1)?;
                let a64 = self.mmx_read_reg(d);
                let ab = self.mmx_pair(a64, b64);
                let res = self.push(Op::VBin(op, ab, ab), Ty::V128);
                let r64 = self.push(Op::VToInt(res), Ty::I64);
                self.mmx_write_reg(d, r64);
                return Ok(());
            }
            M::Pshufb => {
                let d = Self::mm_reg(i, i.op0_register())?;
                let b64 = self.mmx_read_src(i, 1)?;
                let a64 = self.mmx_read_reg(d);
                // 64-bit MMX PSHUFB indexes modulo 8 (bits [2:0]), zeroing when bit 7 is set.
                let mask = self.konst(Ty::I64, 0x8787_8787_8787_8787);
                let bm = self.bin(BinOp::And, b64, mask);
                let av = self.push(Op::VFromInt(a64), Ty::V128);
                let bv = self.push(Op::VFromInt(bm), Ty::V128);
                let res = self.push(Op::VBin(VOp::Shufb, av, bv), Ty::V128);
                let r64 = self.push(Op::VToInt(res), Ty::I64);
                self.mmx_write_reg(d, r64);
                return Ok(());
            }
            M::Palignr => {
                let d = Self::mm_reg(i, i.op0_register())?;
                let lo64 = self.mmx_read_src(i, 1)?;
                let hi64 = self.mmx_read_reg(d);
                let amt = i.immediate8();
                let r64 = if amt >= 16 {
                    self.konst(Ty::I64, 0)
                } else {
                    let ab = self.mmx_pair(lo64, hi64);
                    let sh = self.push(
                        Op::VByteShift {
                            left: false,
                            a: ab,
                            amt,
                        },
                        Ty::V128,
                    );
                    self.push(Op::VToInt(sh), Ty::I64)
                };
                self.mmx_write_reg(d, r64);
                return Ok(());
            }
            M::Phaddw | M::Phaddd | M::Phaddsw | M::Phsubw | M::Phsubd | M::Phsubsw => {
                let op = match m {
                    M::Phaddw => VOp::HAdd(1),
                    M::Phaddd => VOp::HAdd(2),
                    M::Phaddsw => VOp::HAddSw,
                    M::Phsubw => VOp::HSub(1),
                    M::Phsubd => VOp::HSub(2),
                    _ => VOp::HSubSw,
                };
                let d = Self::mm_reg(i, i.op0_register())?;
                let b64 = self.mmx_read_src(i, 1)?;
                let a64 = self.mmx_read_reg(d);
                let ab = self.mmx_pair(a64, b64);
                let res = self.push(Op::VBin(op, ab, ab), Ty::V128);
                let r64 = self.push(Op::VToInt(res), Ty::I64);
                self.mmx_write_reg(d, r64);
                return Ok(());
            }
            M::Pabsb | M::Pabsw | M::Pabsd => {
                let esz = match m {
                    M::Pabsb => 0,
                    M::Pabsw => 1,
                    _ => 2,
                };
                let d = Self::mm_reg(i, i.op0_register())?;
                let s64 = self.mmx_read_src(i, 1)?;
                let sv = self.push(Op::VFromInt(s64), Ty::V128);
                let res = self.push(Op::VBin(VOp::Abs(esz), sv, sv), Ty::V128);
                let r64 = self.push(Op::VToInt(res), Ty::I64);
                self.mmx_write_reg(d, r64);
                return Ok(());
            }
            _ => {}
        }

        // Immediate lane shifts: PSLL{W,D,Q}, PSRL{W,D,Q}, PSRA{W,D} mm, imm8.
        if i.op1_kind() == OpKind::Immediate8 {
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
                let d = Self::mm_reg(i, i.op0_register())?;
                let a64 = self.mmx_read_reg(d);
                let av = self.push(Op::VFromInt(a64), Ty::V128);
                let res = self.push(
                    Op::VShiftImm {
                        kind,
                        esz,
                        a: av,
                        amt: i.immediate8(),
                    },
                    Ty::V128,
                );
                let r64 = self.push(Op::VToInt(res), Ty::I64);
                self.mmx_write_reg(d, r64);
                return Ok(());
            }
        }

        // Lane-independent 64-bit binary MMX ops (low 64 bits of 128-bit NEON op).
        let vop = match m {
            M::Pand => Some(VOp::And),
            M::Pandn => Some(VOp::AndNot),
            M::Por => Some(VOp::Or),
            M::Pxor => Some(VOp::Xor),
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
            M::Psllw => Some(VOp::Shift(VShift::Shl, 1)),
            M::Pslld => Some(VOp::Shift(VShift::Shl, 2)),
            M::Psllq => Some(VOp::Shift(VShift::Shl, 3)),
            M::Psrlw => Some(VOp::Shift(VShift::Lshr, 1)),
            M::Psrld => Some(VOp::Shift(VShift::Lshr, 2)),
            M::Psrlq => Some(VOp::Shift(VShift::Lshr, 3)),
            M::Psraw => Some(VOp::Shift(VShift::Ashr, 1)),
            M::Psrad => Some(VOp::Shift(VShift::Ashr, 2)),
            M::Pmaddubsw => Some(VOp::MAddUbsw),
            M::Pmulhrsw => Some(VOp::MulHrsw),
            M::Psignb => Some(VOp::Sign(0)),
            M::Psignw => Some(VOp::Sign(1)),
            M::Psignd => Some(VOp::Sign(2)),
            _ => None,
        };
        if let Some(op) = vop {
            let d = Self::mm_reg(i, i.op0_register())?;
            let b64 = self.mmx_read_src(i, 1)?;
            let a64 = self.mmx_read_reg(d);
            let av = self.push(Op::VFromInt(a64), Ty::V128);
            let bv = self.push(Op::VFromInt(b64), Ty::V128);
            let res = self.push(Op::VBin(op, av, bv), Ty::V128);
            let r64 = self.push(Op::VToInt(res), Ty::I64);
            self.mmx_write_reg(d, r64);
            return Ok(());
        }
        Err(unsupported(i, "MMX instruction"))
    }

    /// MOVQ / MOVD involving an MMX register (`mm, mm/m64`, `mm/m64, mm`,
    /// `mm, r/m32`, `r/m32, mm`, `mm, r/m64`, `r/m64, mm`).
    fn mmx_movdq(&mut self, i: &Instruction) -> Result<(), Error> {
        let dst_is_mm = i.op0_kind() == OpKind::Register && i.op0_register().is_mm();
        if dst_is_mm {
            let d = Self::mm_reg(i, i.op0_register())?;
            let v64 = match i.op1_kind() {
                OpKind::Register if i.op1_register().is_mm() => {
                    let s = Self::mm_reg(i, i.op1_register())?;
                    self.mmx_read_reg(s)
                }
                OpKind::Register => {
                    let v = self.read_reg(i, i.op1_register())?;
                    self.cast(Cast::Zext, v, Ty::I64)
                }
                OpKind::Memory => {
                    let a = self.addr(i)?;
                    let ty = Ty::from_bytes(i.memory_size().size())
                        .filter(|t| matches!(t, Ty::I32 | Ty::I64))
                        .ok_or_else(|| unsupported(i, "MMX mov memory size"))?;
                    let v = self.load_fp(a, ty);
                    self.cast(Cast::Zext, v, Ty::I64)
                }
                _ => return Err(unsupported(i, "MMX mov source")),
            };
            self.mmx_write_reg(d, v64);
            return Ok(());
        }
        // Destination is GPR or memory; source is MMX register.
        let s = Self::mm_reg(i, i.op1_register())?;
        let v64 = self.mmx_read_reg(s);
        let dst = self.loc(i, 0)?;
        let out = match dst {
            Loc::Reg(r) if r.size() == 4 => self.cast(Cast::Trunc, v64, Ty::I32),
            Loc::Reg(r) if r.size() == 8 => v64,
            Loc::Mem(_, Ty::I32) => self.cast(Cast::Trunc, v64, Ty::I32),
            Loc::Mem(_, Ty::I64) => v64,
            _ => return Err(unsupported(i, "MMX mov destination size")),
        };
        match dst {
            Loc::Mem(a, _) => {
                self.store_fp(a, out);
            }
            Loc::Reg(_) => self.put(i, dst, out)?,
        }
        self.mmx_mark_read();
        Ok(())
    }

    /// CVT(T)PS2PI `mm, xmm/m64` and CVT(T)PD2PI `mm, xmm/m128` (aligned):
    /// two lanes to two i32 like CVT(T)PS2DQ / CVT(T)PD2DQ (MXCSR.RC unless
    /// truncating, `0x8000_0000` on an invalid conversion, #XM when unmasked).
    /// The source read and the #XM check run before the MMX write (I3).
    fn mmx_cvt_to_pi(&mut self, i: &Instruction, m: M) -> Result<(), Error> {
        let d = Self::mm_reg(i, i.op0_register())?;
        let trunc = matches!(m, M::Cvttps2pi | M::Cvttpd2pi);
        let (kind, src) = if matches!(m, M::Cvtpd2pi | M::Cvttpd2pi) {
            (CvtV::PdToDq { trunc }, self.read_x(i, 1, true)?)
        } else {
            // Only lanes 0-1: zero lanes 2-3 so they raise no MXCSR flags.
            let s = match i.op1_kind() {
                OpKind::Register => {
                    let x = Self::xmm_reg(i, i.op1_register())?;
                    let x = self.xmm_val(x);
                    self.push(Op::VZext64(x), Ty::V128)
                }
                OpKind::Memory => {
                    let a = self.addr(i)?;
                    let v = self.load_fp(a, Ty::I64);
                    self.push(Op::VFromInt(v), Ty::V128)
                }
                _ => return Err(unsupported(i, "cvtps2pi source")),
            };
            (CvtV::PsToDq { trunc }, s)
        };
        let r = self.push(Op::FCvtV { kind, a: src }, Ty::V128);
        self.check_xm(i, false, None);
        let r64 = self.push(Op::VToInt(r), Ty::I64);
        self.mmx_write_reg(d, r64);
        Ok(())
    }

    /// CVTPI2PS `xmm, mm/m64` (lanes 0-1, MXCSR.RC, upper half kept) and
    /// CVTPI2PD `xmm, mm/m64` (exact, whole register). An `mm` source is an
    /// MMX read (TOP = 0); a memory source is a plain SSE instruction.
    fn mmx_cvt_from_pi(&mut self, i: &Instruction, m: M) -> Result<(), Error> {
        let d = Self::xmm_reg(i, i.op0_register())?;
        let from_mm = i.op1_kind() == OpKind::Register;
        let s64 = self.mmx_read_src(i, 1)?;
        let sv = self.push(Op::VFromInt(s64), Ty::V128);
        let r = if m == M::Cvtpi2ps {
            let c = self.push(
                Op::FCvtV {
                    kind: CvtV::DqToPs,
                    a: sv,
                },
                Ty::V128,
            );
            self.check_xm(i, false, None);
            let base = self.xmm_val(d);
            self.push(Op::VInsLow { base, v: c, esz: 3 }, Ty::V128)
        } else {
            self.push(
                Op::FCvtV {
                    kind: CvtV::DqToPd,
                    a: sv,
                },
                Ty::V128,
            )
        };
        self.xmm[d] = Some(r);
        if from_mm {
            self.mmx_mark_read();
        }
        Ok(())
    }

    // ---- Helpers ----

    fn mm_reg(i: &Instruction, r: Register) -> Result<u8, Error> {
        Ok(match r {
            Register::MM0 => 0,
            Register::MM1 => 1,
            Register::MM2 => 2,
            Register::MM3 => 3,
            Register::MM4 => 4,
            Register::MM5 => 5,
            Register::MM6 => 6,
            Register::MM7 => 7,
            _ => return Err(unsupported(i, "non-MM register")),
        })
    }

    fn mmx_read_reg(&mut self, idx: u8) -> Value {
        let raw = self.x87_st_read_phys(idx as usize);
        let mask = self.push(Op::GetX87Ctrl(X87Ctrl::MmxMask), Ty::I16);
        let mask64 = self.cast(Cast::Zext, mask, Ty::I64);
        // High byte [15:8] marks slots last written by x87; extract their 80-bit
        // significand on MMX read, while keeping raw 64-bit MMX/preloaded values intact.
        let bit = self.konst(Ty::I64, 1u64 << (8 + idx));
        let masked = self.bin(BinOp::And, mask64, bit);
        let z = self.konst(Ty::I64, 0);
        let is_x87 = self.push(Op::Icmp(IntCc::Ne, masked, z), Ty::B1);
        let (f80_lo, _) = self.x87_f64_to_f80_ir(raw);
        self.push(Op::Select(is_x87, f80_lo, raw), Ty::I64)
    }

    fn mmx_read_src(&mut self, i: &Instruction, n: u32) -> Result<Value, Error> {
        match i.op_kind(n) {
            OpKind::Register => {
                let s = Self::mm_reg(i, i.op_register(n))?;
                Ok(self.mmx_read_reg(s))
            }
            OpKind::Memory => {
                let a = self.addr(i)?;
                let ty = Ty::from_bytes(i.memory_size().size())
                    .filter(|t| matches!(t, Ty::I32 | Ty::I64))
                    .ok_or_else(|| unsupported(i, "MMX memory operand size"))?;
                let v = self.load_fp(a, ty);
                Ok(self.cast(Cast::Zext, v, Ty::I64))
            }
            _ => Err(unsupported(i, "MMX source operand")),
        }
    }

    /// Pack two 64-bit values into `[lo64, hi64]` as a `V128`.
    fn mmx_pair(&mut self, lo64: Value, hi64: Value) -> Value {
        let lo = self.push(Op::VFromInt(lo64), Ty::V128);
        let hi = self.push(Op::VFromInt(hi64), Ty::V128);
        self.push(
            Op::VLane {
                base: lo,
                v: hi,
                esz: 3,
                di: 1,
                si: 0,
            },
            Ty::V128,
        )
    }

    fn mmx_clear_top(&mut self) {
        let fsw = self.push(Op::GetX87Ctrl(X87Ctrl::Fsw), Ty::I16);
        let mask = self.konst(Ty::I16, !0x3800u64 & 0xffff);
        let next = self.bin(BinOp::And, fsw, mask);
        self.push(Op::SetX87Ctrl(X87Ctrl::Fsw, next), Ty::Unit);
        if self.f.x87_pinned() {
            self.x87.base_top_known = Some(0);
        }
    }

    fn mmx_mark_read(&mut self) {
        self.mmx_clear_top();
    }

    fn mmx_write_reg(&mut self, idx: u8, v: Value) {
        self.x87_st_write_phys(idx as usize, v);
        self.mmx_clear_top();
        let valid = self.konst(Ty::I16, 0);
        self.push(Op::SetX87Ctrl(X87Ctrl::Ftw, valid), Ty::Unit);
        let cur_mask = self.push(Op::GetX87Ctrl(X87Ctrl::MmxMask), Ty::I16);
        // Set low-byte MMX bit `idx` and clear high-byte x87 bit `8 + idx`.
        let keep = self.konst(Ty::I16, (!(1u16 << (8 + idx))) as u64);
        let cleared = self.bin(BinOp::And, cur_mask, keep);
        let bit = self.konst(Ty::I16, 1u64 << idx);
        let next_mask = self.bin(BinOp::Or, cleared, bit);
        self.push(Op::SetX87Ctrl(X87Ctrl::MmxMask, next_mask), Ty::Unit);
    }
}
