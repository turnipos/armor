//! Bit scans and counts (BSF, BSR, TZCNT, LZCNT, POPCNT) and MOVBE.
//!
//! The base CPUID table hides LZCNT and BMI1, but `F3 0F BC/BD` still run with
//! their LZCNT/TZCNT meaning: code compiled for CPUs without them emits the
//! prefix only where BSF/BSR results agree (non-zero input, flags unread).

use super::{Tr, unsupported};
use crate::Error;
use crate::ir::{BinOp, Cast, FlagOp, FlagSet, IntCc, Op, Ty, UnOp, Value};
use iced_x86::{EncodingKind, Instruction, Mnemonic as M, Register};

impl Tr {
    pub(super) fn bit_count(&mut self, i: &Instruction, m: M) -> Result<(), Error> {
        let s = self.read_src(i, 1)?;
        let ty = self.f.ty(s);
        let bits = ty.bits() as u64;
        // 16-bit forms compute in 32 bits on the zero-extended source.
        let w = if ty == Ty::I16 { Ty::I32 } else { ty };
        let x = self.cast(Cast::Zext, s, w);
        let z = self.konst(ty, 0);
        let is0 = self.push(Op::Icmp(IntCc::Eq, s, z), Ty::B1);
        let k = |t: &mut Tr, v: u64| t.konst(w, v);
        let r = match m {
            M::Bsr | M::Lzcnt => {
                let clz = self.push(Op::Un(UnOp::Clz, x), w);
                if m == M::Bsr {
                    let top = k(self, w.bits() as u64 - 1);
                    self.bin(BinOp::Sub, top, clz)
                } else {
                    let extra = k(self, w.bits() as u64 - bits);
                    self.bin(BinOp::Sub, clz, extra)
                }
            }
            M::Bsf | M::Tzcnt => {
                let rev = self.push(Op::Un(UnOp::Rbit, x), w);
                let ctz = self.push(Op::Un(UnOp::Clz, rev), w);
                if m == M::Tzcnt && w != ty {
                    // ctz of a zero-extended 16-bit 0 is 32, TZCNT says 16.
                    let n = k(self, bits);
                    self.push(Op::Select(is0, n, ctz), w)
                } else {
                    ctz
                }
            }
            _ => self.popcount(x),
        };
        let r = self.cast(Cast::Trunc, r, ty);
        let is0_64 = self.cast(Cast::Zext, is0, Ty::I64);
        let six = self.konst(Ty::I64, 6);
        match m {
            M::Bsf | M::Bsr => {
                // ZF = (src == 0); the rest undefined. A zero source leaves
                // the destination unchanged (Intel and AMD; SDM: undefined).
                let zf = self.bin(BinOp::Shl, is0_64, six);
                let raw = self.flags_op(FlagOp::Raw, zf, zf, zf);
                self.merge(FlagSet::ZF, raw);
                let idx = self.gpr_index(i, i.op0_register())?;
                let old = self.reg64(idx);
                self.write_reg(i, i.op0_register(), r)?;
                let new = self.reg64(idx);
                let v = self.push(Op::Select(is0, old, new), Ty::I64);
                self.regs[idx] = Some(v);
                return Ok(());
            }
            M::Tzcnt | M::Lzcnt => {
                // CF = (src == 0), ZF = (result == 0); the rest undefined.
                let rz = self.konst(ty, 0);
                let r0 = self.push(Op::Icmp(IntCc::Eq, r, rz), Ty::B1);
                let r0 = self.cast(Cast::Zext, r0, Ty::I64);
                let zf = self.bin(BinOp::Shl, r0, six);
                let b = self.bin(BinOp::Or, zf, is0_64);
                let raw = self.flags_op(FlagOp::Raw, b, b, b);
                self.merge(FlagSet::CF.union(FlagSet::ZF), raw);
            }
            _ => {
                // POPCNT: ZF = (src == 0), CF OF SF AF PF cleared.
                let zf = self.bin(BinOp::Shl, is0_64, six);
                self.flags = Some(self.flags_op(FlagOp::Raw, zf, zf, zf));
            }
        }
        self.write_reg(i, i.op0_register(), r)
    }

    /// Set bits of an I32/I64 (SWAR: no scalar CNT before CSSC).
    fn popcount(&mut self, x: Value) -> Value {
        let ty = self.f.ty(x);
        let k = |t: &mut Tr, v: u64| t.konst(ty, v);
        let (m1, m2, m4, h01) = (
            k(self, 0x5555_5555_5555_5555),
            k(self, 0x3333_3333_3333_3333),
            k(self, 0x0f0f_0f0f_0f0f_0f0f),
            k(self, 0x0101_0101_0101_0101),
        );
        let (one, two, four) = (k(self, 1), k(self, 2), k(self, 4));
        let t = self.bin(BinOp::Lshr, x, one);
        let t = self.bin(BinOp::And, t, m1);
        let x = self.bin(BinOp::Sub, x, t);
        let a = self.bin(BinOp::And, x, m2);
        let t = self.bin(BinOp::Lshr, x, two);
        let t = self.bin(BinOp::And, t, m2);
        let x = self.bin(BinOp::Add, a, t);
        let t = self.bin(BinOp::Lshr, x, four);
        let x = self.bin(BinOp::Add, x, t);
        let x = self.bin(BinOp::And, x, m4);
        let x = self.bin(BinOp::Mul, x, h01);
        let sh = k(self, ty.bits() as u64 - 8);
        self.bin(BinOp::Lshr, x, sh)
    }

    /// MOVBE: a load or store with the bytes reversed.
    pub(super) fn movbe(&mut self, i: &Instruction) -> Result<(), Error> {
        let d = self.loc(i, 0)?;
        let s = self.read_src(i, 1)?;
        let ty = self.f.ty(s);
        let r = if ty == Ty::I16 {
            let k = self.konst(Ty::I16, 8);
            self.bin(BinOp::Rotl, s, k)
        } else {
            self.push(Op::Un(UnOp::Bswap, s), ty)
        };
        self.put(i, d, r)
    }

    /// BMI1 & BMI2 (gated on `Options.avx`): ANDN, BEXTR, BLSI, BLSMSK, BLSR,
    /// BZHI, MULX, PDEP, PEXT, RORX, SARX, SHLX, SHRX.
    pub(super) fn bmi(&mut self, i: &Instruction, m: M) -> Result<(), Error> {
        if i.encoding() != EncodingKind::VEX {
            return Err(unsupported(i, "non-VEX BMI form"));
        }
        if !self.avx {
            return Err(unsupported(i, "BMI1/BMI2 requires Options.avx"));
        }
        let dst_reg = i.op0_register();
        let ty = Ty::from_bytes(dst_reg.size())
            .filter(|t| matches!(t, Ty::I32 | Ty::I64))
            .ok_or_else(|| unsupported(i, "BMI operand size"))?;
        let bits = ty.bits() as u64;
        let k = |t: &mut Tr, v: u64| t.konst(ty, v);

        match m {
            M::Andn => {
                // DEST := (!SRC1) & SRC2; SF/ZF from result, OF=CF=0.
                let s1 = self.read(i, 1, ty)?;
                let s2 = self.read(i, 2, ty)?;
                let not1 = self.push(Op::Un(UnOp::Not, s1), ty);
                let r = self.bin(BinOp::And, s2, not1);
                self.flags = Some(self.flags_op(FlagOp::Logic, r, r, r));
                self.write_reg(i, dst_reg, r)
            }
            M::Bextr => {
                // SRC1 = op1 (r/m), CTRL = op2 (r): start = ctrl[7:0], len = ctrl[15:8].
                let src = self.read(i, 1, ty)?;
                let ctrl = self.read(i, 2, ty)?;
                let mff = k(self, 0xff);
                let k8 = k(self, 8);
                let start = self.bin(BinOp::And, ctrl, mff);
                let len_raw = self.bin(BinOp::Lshr, ctrl, k8);
                let len = self.bin(BinOp::And, len_raw, mff);
                let kb = k(self, bits);
                let zero = k(self, 0);
                let one = k(self, 1);
                let all1 = k(self, u64::MAX);
                let start_ok = self.push(Op::Icmp(IntCc::Ult, start, kb), Ty::B1);
                let sh = self.bin(BinOp::Lshr, src, start);
                let shifted = self.push(Op::Select(start_ok, sh, zero), ty);
                let len_ge = self.push(Op::Icmp(IntCc::Uge, len, kb), Ty::B1);
                let bit = self.bin(BinOp::Shl, one, len);
                let low_mask = self.bin(BinOp::Sub, bit, one);
                let mask = self.push(Op::Select(len_ge, all1, low_mask), ty);
                let r = self.bin(BinOp::And, shifted, mask);
                // ZF = (r == 0), CF = OF = 0 (SF/AF/PF undefined).
                self.flags = Some(self.flags_op(FlagOp::Logic, r, r, r));
                self.write_reg(i, dst_reg, r)
            }
            M::Blsi | M::Blsmsk | M::Blsr => {
                let src = self.read(i, 1, ty)?;
                let zero = k(self, 0);
                let one = k(self, 1);
                let r = match m {
                    M::Blsi => {
                        let neg = self.push(Op::Un(UnOp::Neg, src), ty);
                        self.bin(BinOp::And, src, neg)
                    }
                    M::Blsmsk => {
                        let sm1 = self.bin(BinOp::Sub, src, one);
                        self.bin(BinOp::Xor, sm1, src)
                    }
                    _ => {
                        let sm1 = self.bin(BinOp::Sub, src, one);
                        self.bin(BinOp::And, sm1, src)
                    }
                };
                // SF/ZF from result, OF=0; CF = (src != 0) for BLSI, (src == 0) for BLSMSK/BLSR.
                self.flags = Some(self.flags_op(FlagOp::Logic, r, r, r));
                let cf_cc = if m == M::Blsi { IntCc::Ne } else { IntCc::Eq };
                let cf = self.push(Op::Icmp(cf_cc, src, zero), Ty::B1);
                let cf64 = self.cast(Cast::Zext, cf, Ty::I64);
                let raw = self.flags_op(FlagOp::Raw, cf64, cf64, cf64);
                self.merge(FlagSet::CF, raw);
                self.write_reg(i, dst_reg, r)
            }
            M::Bzhi => {
                // op0 = dst, op1 = src (r/m), op2 = index (low byte only).
                let src = self.read(i, 1, ty)?;
                let idx_reg = self.read(i, 2, ty)?;
                let mff = k(self, 0xff);
                let idx = self.bin(BinOp::And, idx_reg, mff);
                let kb = k(self, bits);
                let one = k(self, 1);
                let ge = self.push(Op::Icmp(IntCc::Uge, idx, kb), Ty::B1);
                let bit = self.bin(BinOp::Shl, one, idx);
                let mask = self.bin(BinOp::Sub, bit, one);
                let masked = self.bin(BinOp::And, src, mask);
                let r = self.push(Op::Select(ge, src, masked), ty);
                // SF/ZF from result, OF=0, CF = (idx >= bits).
                self.flags = Some(self.flags_op(FlagOp::Logic, r, r, r));
                let cf64 = self.cast(Cast::Zext, ge, Ty::I64);
                let raw = self.flags_op(FlagOp::Raw, cf64, cf64, cf64);
                self.merge(FlagSet::CF, raw);
                self.write_reg(i, dst_reg, r)
            }
            M::Mulx => {
                // op0 = dest_hi, op1 = dest_lo, op2 = src; implicit EDX/RDX; 0 flags.
                let lo_reg = i.op1_register();
                let dx = if ty == Ty::I32 {
                    Register::EDX
                } else {
                    Register::RDX
                };
                let a = self.read_reg(i, dx)?;
                let b = self.read(i, 2, ty)?;
                let (lo, hi) = if ty == Ty::I32 {
                    let a64 = self.cast(Cast::Zext, a, Ty::I64);
                    let b64 = self.cast(Cast::Zext, b, Ty::I64);
                    let prod = self.bin(BinOp::Mul, a64, b64);
                    let k32 = self.konst(Ty::I64, 32);
                    let hi64 = self.bin(BinOp::Lshr, prod, k32);
                    (
                        self.cast(Cast::Trunc, prod, Ty::I32),
                        self.cast(Cast::Trunc, hi64, Ty::I32),
                    )
                } else {
                    (self.bin(BinOp::Mul, a, b), self.bin(BinOp::Umulh, a, b))
                };
                // SDM: if dest_hi == dest_lo, high half wins -> write lo first, hi second.
                self.write_reg(i, lo_reg, lo)?;
                self.write_reg(i, dst_reg, hi)
            }
            M::Rorx => {
                let src = self.read(i, 1, ty)?;
                let cnt = i.immediate8() as u64 & (bits - 1);
                let r = if cnt == 0 {
                    src
                } else {
                    let c = k(self, cnt);
                    self.bin(BinOp::Rotr, src, c)
                };
                self.write_reg(i, dst_reg, r)
            }
            M::Shlx | M::Shrx | M::Sarx => {
                let src = self.read(i, 1, ty)?;
                let cnt = self.read(i, 2, ty)?;
                let mask = k(self, bits - 1);
                let n = self.bin(BinOp::And, cnt, mask);
                let bop = match m {
                    M::Shlx => BinOp::Shl,
                    M::Shrx => BinOp::Lshr,
                    _ => BinOp::Ashr,
                };
                let r = self.bin(bop, src, n);
                self.write_reg(i, dst_reg, r)
            }
            M::Pext => {
                let src = self.read(i, 1, ty)?;
                let mask = self.read(i, 2, ty)?;
                let r = self.pext_ir(src, mask, ty);
                self.write_reg(i, dst_reg, r)
            }
            M::Pdep => {
                let src = self.read(i, 1, ty)?;
                let mask = self.read(i, 2, ty)?;
                let r = self.pdep_ir(src, mask, ty);
                self.write_reg(i, dst_reg, r)
            }
            _ => Err(unsupported(i, "BMI instruction")),
        }
    }

    /// Parallel prefix XOR: `mp = x ^ (x << 1) ^ ...` across `ty` width.
    fn prefix_xor(&mut self, mut x: Value, ty: Ty) -> Value {
        let steps = if ty == Ty::I64 { 6 } else { 5 };
        for s in 0..steps {
            let sh = self.konst(ty, 1u64 << s);
            let t = self.bin(BinOp::Shl, x, sh);
            x = self.bin(BinOp::Xor, x, t);
        }
        x
    }

    /// Branchless O(log N) PEXT (`compress`, Hacker's Delight Fig. 7-10).
    fn pext_ir(&mut self, src: Value, mut m: Value, ty: Ty) -> Value {
        let steps = if ty == Ty::I64 { 6 } else { 5 };
        let one = self.konst(ty, 1);
        let mut x = self.bin(BinOp::And, src, m);
        let not_m = self.push(Op::Un(UnOp::Not, m), ty);
        let mut mk = self.bin(BinOp::Shl, not_m, one);
        for s in 0..steps {
            let mp = self.prefix_xor(mk, ty);
            let mv = self.bin(BinOp::And, mp, m);
            let sh = self.konst(ty, 1u64 << s);
            let m_xor = self.bin(BinOp::Xor, m, mv);
            let mv_sh = self.bin(BinOp::Lshr, mv, sh);
            m = self.bin(BinOp::Or, m_xor, mv_sh);
            let t = self.bin(BinOp::And, x, mv);
            let x_xor = self.bin(BinOp::Xor, x, t);
            let t_sh = self.bin(BinOp::Lshr, t, sh);
            x = self.bin(BinOp::Or, x_xor, t_sh);
            let not_mp = self.push(Op::Un(UnOp::Not, mp), ty);
            mk = self.bin(BinOp::And, mk, not_mp);
        }
        x
    }

    /// Branchless O(log N) PDEP (`expand`, Hacker's Delight Fig. 7-12).
    fn pdep_ir(&mut self, mut x: Value, m0: Value, ty: Ty) -> Value {
        let steps = if ty == Ty::I64 { 6 } else { 5 };
        let one = self.konst(ty, 1);
        let mut m = m0;
        let not_m = self.push(Op::Un(UnOp::Not, m), ty);
        let mut mk = self.bin(BinOp::Shl, not_m, one);
        let mut array = [Value(0); 6];
        for (s, slot) in array.iter_mut().enumerate().take(steps) {
            let mp = self.prefix_xor(mk, ty);
            let mv = self.bin(BinOp::And, mp, m);
            *slot = mv;
            let sh = self.konst(ty, 1u64 << s);
            let m_xor = self.bin(BinOp::Xor, m, mv);
            let mv_sh = self.bin(BinOp::Lshr, mv, sh);
            m = self.bin(BinOp::Or, m_xor, mv_sh);
            let not_mp = self.push(Op::Un(UnOp::Not, mp), ty);
            mk = self.bin(BinOp::And, mk, not_mp);
        }
        for s in (0..steps).rev() {
            let mv = array[s];
            let sh = self.konst(ty, 1u64 << s);
            let t = self.bin(BinOp::Shl, x, sh);
            let not_mv = self.push(Op::Un(UnOp::Not, mv), ty);
            let keep = self.bin(BinOp::And, x, not_mv);
            let moved = self.bin(BinOp::And, t, mv);
            x = self.bin(BinOp::Or, keep, moved);
        }
        self.bin(BinOp::And, x, m0)
    }
}
