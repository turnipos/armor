//! MUL/IMUL/DIV/IDIV. Divide faults (#DE: zero divisor or a quotient that
//! does not fit) are side exits taken before any register is written.
//! 128/64-bit division has no ARM instruction: it is built from two
//! 64/32-bit digit steps (Hacker's Delight `divlu`, corrections unrolled).

use super::{Tr, unsupported};
use crate::Error;
use crate::ir::{BinOp, Cast, ExitKind, FlagOp, FlagSet, IntCc, Op, TrapKind, Ty, UnOp, Value};
use iced_x86::{Instruction, Mnemonic as M, Register};

/// (low, high) halves of the accumulator for an operand size.
fn acc(ty: Ty) -> (Register, Register) {
    match ty {
        Ty::I8 => (Register::AL, Register::AH),
        Ty::I16 => (Register::AX, Register::DX),
        Ty::I32 => (Register::EAX, Register::EDX),
        _ => (Register::RAX, Register::RDX),
    }
}

impl Tr {
    fn k64(&mut self, v: u64) -> Value {
        self.konst(Ty::I64, v)
    }

    fn icmp(&mut self, cc: IntCc, a: Value, b: Value) -> Value {
        self.push(Op::Icmp(cc, a, b), Ty::B1)
    }

    /// 0/1 as I64.
    fn flag64(&mut self, c: Value) -> Value {
        self.cast(Cast::Zext, c, Ty::I64)
    }

    fn select(&mut self, c: Value, a: Value, b: Value) -> Value {
        let ty = self.f.ty(a);
        self.push(Op::Select(c, a, b), ty)
    }

    /// CF = OF = `overflow` (I8 0/1); SF/ZF/AF/PF are undefined after a multiply.
    fn mul_flags(&mut self, overflow: Value) {
        let c = self.cast(Cast::Zext, overflow, Ty::I8);
        let f = self.flags_op(FlagOp::Mul, c, c, c);
        self.flags = Some(f);
    }

    pub(super) fn mul(&mut self, i: &Instruction, m: M) -> Result<(), Error> {
        let signed = m == M::Imul;
        if i.op_count() == 1 {
            let s = self.loc(i, 0)?;
            let ty = s.ty();
            let src = self.get(i, s)?;
            let (lo_r, hi_r) = acc(ty);
            let a = self.read_reg(i, lo_r)?;
            return self.widening_mul(i, signed, a, src, ty, lo_r, hi_r);
        }
        // IMUL r, r/m [, imm]: truncated product, CF = OF = signed overflow.
        let d = self.loc(i, 0)?;
        let ty = d.ty();
        let (a, b) = if i.op_count() == 3 {
            (self.read(i, 1, ty)?, self.read(i, 2, ty)?)
        } else {
            (self.get(i, d)?, self.read(i, 1, ty)?)
        };
        let (lo, overflow) = if ty == Ty::I64 {
            let lo = self.bin(BinOp::Mul, a, b);
            let hi = self.bin(BinOp::Smulh, a, b);
            let sh = self.k64(63);
            let sign = self.bin(BinOp::Ashr, lo, sh);
            (lo, self.icmp(IntCc::Ne, hi, sign))
        } else {
            // Compute the truncated product directly so DCE drops the 64-bit
            // overflow check when flags are dead (32-bit `imul` -> 1 `mul w`).
            let lo = self.bin(BinOp::Mul, a, b);
            let wa = self.cast(Cast::Sext, a, Ty::I64);
            let wb = self.cast(Cast::Sext, b, Ty::I64);
            let p = self.bin(BinOp::Mul, wa, wb);
            let back = self.cast(Cast::Sext, lo, Ty::I64);
            (lo, self.icmp(IntCc::Ne, back, p))
        };
        self.mul_flags(overflow);
        self.put(i, d, lo)
    }

    #[allow(clippy::too_many_arguments)]
    fn widening_mul(
        &mut self,
        i: &Instruction,
        signed: bool,
        a: Value,
        b: Value,
        ty: Ty,
        lo_r: Register,
        hi_r: Register,
    ) -> Result<(), Error> {
        let bits = ty.bits();
        let (lo, hi, overflow) = if ty == Ty::I64 {
            let lo = self.bin(BinOp::Mul, a, b);
            let hi = self.bin(if signed { BinOp::Smulh } else { BinOp::Umulh }, a, b);
            let ov = if signed {
                let sh = self.k64(63);
                let sign = self.bin(BinOp::Ashr, lo, sh);
                self.icmp(IntCc::Ne, hi, sign)
            } else {
                let z = self.k64(0);
                self.icmp(IntCc::Ne, hi, z)
            };
            (lo, hi, ov)
        } else {
            let c = if signed { Cast::Sext } else { Cast::Zext };
            let wa = self.cast(c, a, Ty::I64);
            let wb = self.cast(c, b, Ty::I64);
            let p = self.bin(BinOp::Mul, wa, wb);
            let lo = self.cast(Cast::Trunc, p, ty);
            let hi = self.push(Op::Extract(p, bits as u8), ty);
            let ov = if signed {
                let back = self.cast(Cast::Sext, lo, Ty::I64);
                self.icmp(IntCc::Ne, back, p)
            } else {
                let z = self.konst(ty, 0);
                self.icmp(IntCc::Ne, hi, z)
            };
            if ty == Ty::I8 {
                // AX = AH:AL, the low 16 bits of the product.
                self.mul_flags(ov);
                let ax = self.cast(Cast::Trunc, p, Ty::I16);
                return self.write_reg(i, Register::AX, ax);
            }
            (lo, hi, ov)
        };
        self.mul_flags(overflow);
        self.write_reg(i, lo_r, lo)?;
        self.write_reg(i, hi_r, hi)
    }

    /// Unwrap redundant `Trunc(Zext(x))` pairs back to the underlying value.
    fn strip_tz(&self, mut v: Value) -> Value {
        while let Op::Cast(Cast::Trunc, z) = self.f.op(v) {
            if let Op::Cast(Cast::Zext, inner) = self.f.op(z)
                && self.f.ty(inner) == self.f.ty(v)
            {
                v = inner;
                continue;
            }
            break;
        }
        v
    }

    /// Structural equality across duplicated sub-register casts (`xor edx, edx`, `cdq`).
    fn same_expr(&self, a: Value, b: Value) -> bool {
        let (a, b) = (self.strip_tz(a), self.strip_tz(b));
        if a == b {
            return true;
        }
        match (self.f.op(a), self.f.op(b)) {
            (Op::Cast(ca, xa), Op::Cast(cb, xb)) if ca == cb && self.f.ty(a) == self.f.ty(b) => {
                self.same_expr(xa, xb)
            }
            _ => false,
        }
    }

    fn is_zero_val(&self, v: Value) -> bool {
        match self.f.op(v) {
            Op::Const(0) => true,
            Op::Cast(Cast::Zext | Cast::Sext | Cast::Trunc, x) => self.is_zero_val(x),
            Op::Bin(BinOp::Xor | BinOp::Sub, a, b) => self.same_expr(a, b),
            _ => false,
        }
    }

    /// True if `hi` is the sign extension of `lo` (`cdq`/`cqo`/`sar rdx, bits-1`).
    fn is_sign_of(&self, hi: Value, lo: Value, bits: u64) -> bool {
        let h = self.strip_tz(hi);
        if let Op::Bin(BinOp::Ashr, s, k) = self.f.op(h)
            && let Op::Const(sh) = self.f.op(k)
            && sh == bits - 1
        {
            return self.same_expr(s, lo);
        }
        false
    }

    /// Native 32/32 or 64/64 division when the upper dividend half is statically
    /// zero (`xor edx,edx; div`) or sign-extended (`cdq`/`cqo; idiv`).
    fn div_narrow_fast(
        &mut self,
        i: &Instruction,
        signed: bool,
        lo: Value,
        d: Value,
        ty: Ty,
    ) -> (Value, Value) {
        let z = self.konst(ty, 0);
        let zero = self.icmp(IntCc::Eq, d, z);
        self.trap_if(i, zero, TrapKind::Divide);
        if signed {
            // Only INT_MIN / -1 overflows: `(lo ^ INT_MIN) | (d + 1) == 0`.
            let int_min = self.konst(ty, 1u64 << (ty.bits() - 1));
            let one = self.konst(ty, 1);
            let t1 = self.bin(BinOp::Xor, lo, int_min);
            let t2 = self.bin(BinOp::Add, d, one);
            let both = self.bin(BinOp::Or, t1, t2);
            let over = self.icmp(IntCc::Eq, both, z);
            self.trap_if(i, over, TrapKind::Overflow);
        }
        let q = self.bin(if signed { BinOp::Sdiv } else { BinOp::Udiv }, lo, d);
        let p = self.bin(BinOp::Mul, q, d);
        let r = self.bin(BinOp::Sub, lo, p);
        (q, r)
    }

    pub(super) fn div(&mut self, i: &Instruction, m: M) -> Result<(), Error> {
        let signed = m == M::Idiv;
        let s = self.loc(i, 0)?;
        let ty = s.ty();
        let src = self.get(i, s)?;
        let (lo_r, hi_r) = acc(ty);
        let (q, r) = if ty == Ty::I64 {
            let lo = self.read_reg(i, lo_r)?;
            let hi = self.read_reg(i, hi_r)?;
            if !signed && self.is_zero_val(hi) {
                self.div_narrow_fast(i, false, lo, src, Ty::I64)
            } else if signed && self.is_sign_of(hi, lo, 64) {
                self.div_narrow_fast(i, true, lo, src, Ty::I64)
            } else if signed {
                self.idiv128(i, hi, lo, src)?
            } else {
                let z = self.k64(0);
                let zero = self.icmp(IntCc::Eq, src, z);
                self.trap_if(i, zero, TrapKind::Divide);
                let big = self.icmp(IntCc::Uge, hi, src);
                self.trap_if(i, big, TrapKind::Overflow);
                self.udiv128(hi, lo, src)
            }
        } else if ty == Ty::I32 {
            let lo = self.read_reg(i, lo_r)?;
            let hi = self.read_reg(i, hi_r)?;
            if !signed && self.is_zero_val(hi) {
                self.div_narrow_fast(i, false, lo, src, Ty::I32)
            } else if signed && self.is_sign_of(hi, lo, 32) {
                self.div_narrow_fast(i, true, lo, src, Ty::I32)
            } else {
                let lo64 = self.cast(Cast::Zext, lo, Ty::I64);
                let hi64 = self.cast(Cast::Zext, hi, Ty::I64);
                let k = self.k64(32);
                let hi64 = self.bin(BinOp::Shl, hi64, k);
                let n = self.bin(BinOp::Or, hi64, lo64);
                let d = self.cast(if signed { Cast::Sext } else { Cast::Zext }, src, Ty::I64);
                let z = self.k64(0);
                let zero = self.icmp(IntCc::Eq, d, z);
                self.trap_if(i, zero, TrapKind::Divide);
                let q = self.bin(if signed { BinOp::Sdiv } else { BinOp::Udiv }, n, d);
                let qn = self.cast(Cast::Trunc, q, ty);
                let back = self.cast(if signed { Cast::Sext } else { Cast::Zext }, qn, Ty::I64);
                let big = self.icmp(IntCc::Ne, back, q);
                self.trap_if(i, big, TrapKind::Overflow);
                let p = self.bin(BinOp::Mul, q, d);
                let r = self.bin(BinOp::Sub, n, p);
                (qn, self.cast(Cast::Trunc, r, ty))
            }
        } else {
            // The dividend fits in 64 bits: one ARM division.
            let bits = ty.bits() as u64;
            let n = if ty == Ty::I8 {
                let ax = self.read_reg(i, Register::AX)?;
                self.cast(if signed { Cast::Sext } else { Cast::Zext }, ax, Ty::I64)
            } else {
                let lo = self.read_reg(i, lo_r)?;
                let hi = self.read_reg(i, hi_r)?;
                let lo = self.cast(Cast::Zext, lo, Ty::I64);
                let hi = self.cast(Cast::Zext, hi, Ty::I64);
                let k = self.k64(bits);
                let hi = self.bin(BinOp::Shl, hi, k);
                let n = self.bin(BinOp::Or, hi, lo);
                if signed {
                    let k = self.k64(64 - 2 * bits);
                    let t = self.bin(BinOp::Shl, n, k);
                    self.bin(BinOp::Ashr, t, k)
                } else {
                    n
                }
            };
            let d = self.cast(if signed { Cast::Sext } else { Cast::Zext }, src, Ty::I64);
            let z = self.k64(0);
            let zero = self.icmp(IntCc::Eq, d, z);
            self.trap_if(i, zero, TrapKind::Divide);
            let q = self.bin(if signed { BinOp::Sdiv } else { BinOp::Udiv }, n, d);
            // The quotient must fit the operand size.
            let qn = self.cast(Cast::Trunc, q, ty);
            let back = self.cast(if signed { Cast::Sext } else { Cast::Zext }, qn, Ty::I64);
            let big = self.icmp(IntCc::Ne, back, q);
            self.trap_if(i, big, TrapKind::Overflow);
            let p = self.bin(BinOp::Mul, q, d);
            let r = self.bin(BinOp::Sub, n, p);
            (qn, self.cast(Cast::Trunc, r, ty))
        };
        // Flags are undefined after a divide; leave them as they were.
        if ty == Ty::I8 {
            self.write_reg(i, Register::AL, q)?;
            return self.write_reg(i, Register::AH, r);
        }
        self.write_reg(i, lo_r, q)?;
        self.write_reg(i, hi_r, r)
    }

    /// Side-exit trap at `i.ip()` when `cond` holds.
    fn trap_if(&mut self, i: &Instruction, cond: Value, kind: TrapKind) {
        self.side_exit(cond, ExitKind::Trap { kind, pc: i.ip() });
    }

    /// Signed RDX:RAX / src with #DE on zero (`Divide`) or overflow (`Overflow`).
    fn idiv128(
        &mut self,
        i: &Instruction,
        hi: Value,
        lo: Value,
        d: Value,
    ) -> Result<(Value, Value), Error> {
        let z = self.k64(0);
        let nneg = self.icmp(IntCc::Slt, hi, z);
        let dneg = self.icmp(IntCc::Slt, d, z);
        // |n| as 128 bits: negate both halves with a borrow from the low half.
        let nlo = self.push(Op::Un(UnOp::Neg, lo), Ty::I64);
        let nhi = self.push(Op::Un(UnOp::Not, hi), Ty::I64);
        let lz = self.icmp(IntCc::Eq, lo, z);
        let carry = self.flag64(lz);
        let nhi = self.bin(BinOp::Add, nhi, carry);
        let alo = self.select(nneg, nlo, lo);
        let ahi = self.select(nneg, nhi, hi);
        let nd = self.push(Op::Un(UnOp::Neg, d), Ty::I64);
        let ad = self.select(dneg, nd, d);
        // #DE: zero divisor, |q| >= 2^64, or |q| beyond the signed range.
        let zero = self.icmp(IntCc::Eq, d, z);
        self.trap_if(i, zero, TrapKind::Divide);
        let big = self.icmp(IntCc::Uge, ahi, ad);
        self.trap_if(i, big, TrapKind::Overflow);
        let (uq, ur) = self.udiv128(ahi, alo, ad);
        let nn = self.flag64(nneg);
        let dn = self.flag64(dneg);
        let qneg = self.bin(BinOp::Xor, nn, dn);
        // |q| may reach 2^63 when negative, 2^63 - 1 otherwise.
        let limit = self.k64((1 << 63) - 1);
        let maxq = self.bin(BinOp::Add, limit, qneg);
        let over = self.icmp(IntCc::Ugt, uq, maxq);
        self.trap_if(i, over, TrapKind::Overflow);
        let qn = self.push(Op::Un(UnOp::Neg, uq), Ty::I64);
        let one = self.k64(1);
        let qneg_b = self.icmp(IntCc::Eq, qneg, one);
        let q = self.select(qneg_b, qn, uq);
        let rn = self.push(Op::Un(UnOp::Neg, ur), Ty::I64);
        let r = self.select(nneg, rn, ur);
        Ok((q, r))
    }

    /// Unsigned (hi:lo) / d for hi < d, d != 0: quotient and remainder.
    fn udiv128(&mut self, hi: Value, lo: Value, d: Value) -> (Value, Value) {
        let i64 = Ty::I64;
        let s = self.push(Op::Un(UnOp::Clz, d), i64);
        let v = self.bin(BinOp::Shl, d, s);
        let k32 = self.k64(32);
        let m32 = self.k64(0xffff_ffff);
        let vn1 = self.bin(BinOp::Lshr, v, k32);
        let vn0 = self.bin(BinOp::And, v, m32);
        // un32 = hi << s | lo >> (64 - s), with s = 0 giving 0 for the second part.
        let h = self.bin(BinOp::Shl, hi, s);
        let one = self.k64(1);
        let l1 = self.bin(BinOp::Lshr, lo, one);
        let k63 = self.k64(63);
        let rs = self.bin(BinOp::Sub, k63, s);
        let l = self.bin(BinOp::Lshr, l1, rs);
        let un32 = self.bin(BinOp::Or, h, l);
        let un10 = self.bin(BinOp::Shl, lo, s);
        let un1 = self.bin(BinOp::Lshr, un10, k32);
        let un0 = self.bin(BinOp::And, un10, m32);
        let q1 = self.digit(un32, un1, vn1, vn0);
        // un21 = un32 * 2^32 + un1 - q1 * v (fits in 64 bits).
        let t = self.bin(BinOp::Shl, un32, k32);
        let t = self.bin(BinOp::Add, t, un1);
        let p = self.bin(BinOp::Mul, q1, v);
        let un21 = self.bin(BinOp::Sub, t, p);
        let q0 = self.digit(un21, un0, vn1, vn0);
        let t = self.bin(BinOp::Shl, un21, k32);
        let t = self.bin(BinOp::Add, t, un0);
        let p = self.bin(BinOp::Mul, q0, v);
        let r = self.bin(BinOp::Sub, t, p);
        let r = self.bin(BinOp::Lshr, r, s);
        let q = self.bin(BinOp::Shl, q1, k32);
        let q = self.bin(BinOp::Add, q, q0);
        (q, r)
    }

    /// One 32-bit quotient digit of `num:un / vn1:vn0`, with both corrections.
    fn digit(&mut self, num: Value, un: Value, vn1: Value, vn0: Value) -> Value {
        let k32 = self.k64(32);
        let b = self.k64(1 << 32);
        let mut q = self.bin(BinOp::Udiv, num, vn1);
        let p = self.bin(BinOp::Mul, q, vn1);
        let mut rhat = self.bin(BinOp::Sub, num, p);
        let mut prev: Option<Value> = None;
        for _ in 0..2 {
            // c = q >= b || q * vn0 > rhat * b + un
            let ge = self.icmp(IntCc::Uge, q, b);
            let lhs = self.bin(BinOp::Mul, q, vn0);
            let rb = self.bin(BinOp::Shl, rhat, k32);
            let rhs = self.bin(BinOp::Add, rb, un);
            let gt = self.icmp(IntCc::Ugt, lhs, rhs);
            let ge = self.flag64(ge);
            let gt = self.flag64(gt);
            let mut c = self.bin(BinOp::Or, ge, gt);
            if let Some(p) = prev {
                // Repeat only after a first correction that kept rhat < b.
                let small = self.icmp(IntCc::Ult, rhat, b);
                let small = self.flag64(small);
                c = self.bin(BinOp::And, c, p);
                c = self.bin(BinOp::And, c, small);
            }
            q = self.bin(BinOp::Sub, q, c);
            let z = self.k64(0);
            let cb = self.icmp(IntCc::Ne, c, z);
            let add = self.select(cb, vn1, z);
            rhat = self.bin(BinOp::Add, rhat, add);
            prev = Some(c);
        }
        q
    }

    /// Compute `(eff_addr, ty, bit_idx)` for `BT`/`BTS`/`BTR`/`BTC [mem], reg`
    /// (unlocked and `LOCK` forms). Per SDM Vol. 2A, the `W`-bit register bit
    /// offset (`W` in {16, 32, 64}) is signed: the word index `sext(off) >> log2(W)`
    /// offsets the effective address by `(W / 8)` bytes per word (wrapping at the
    /// address size before segment / `guest_base`), and `bit_idx = off & (W - 1)`.
    pub(super) fn bt_mem_reg_addr(&mut self, i: &Instruction) -> Result<(Value, Ty, Value), Error> {
        let ty = Ty::from_bytes(i.memory_size().size())
            .ok_or_else(|| unsupported(i, "BT* memory operand size"))?;
        let (log2_w, shift_bytes) = match ty {
            Ty::I16 => (4u64, 1u64),
            Ty::I32 => (5u64, 2u64),
            Ty::I64 => (6u64, 3u64),
            _ => return Err(unsupported(i, "BT* operand size")),
        };
        let off = self.read(i, 1, ty)?;
        let off64 = self.cast(Cast::Sext, off, Ty::I64);
        let k_word = self.k64(log2_w);
        let q = self.bin(BinOp::Ashr, off64, k_word);
        let k_bytes = self.k64(shift_bytes);
        let byte_delta = self.bin(BinOp::Shl, q, k_bytes);
        let eff_addr = self.addr_with_delta(i, Some(byte_delta))?;
        let mask = self.konst(ty, ty.bits() as u64 - 1);
        let bit_idx = self.bin(BinOp::And, off, mask);
        Ok((eff_addr, ty, bit_idx))
    }

    /// BT/BTS/BTR/BTC: CF = the bit; ZF kept; OF/SF/AF/PF undefined.
    pub(super) fn bt(&mut self, i: &Instruction, m: M) -> Result<(), Error> {
        let (d, ty, a, n) = if i.op0_kind() == iced_x86::OpKind::Memory
            && i.op1_kind() == iced_x86::OpKind::Register
        {
            let (addr, ty, n) = self.bt_mem_reg_addr(i)?;
            let a = self.load(addr, ty);
            (super::Loc::Mem(addr, ty), ty, a, n)
        } else {
            let d = self.loc(i, 0)?;
            let ty = d.ty();
            let a = self.get(i, d)?;
            let off = self.read(i, 1, ty)?;
            let mask = self.konst(ty, ty.bits() as u64 - 1);
            let n = self.bin(BinOp::And, off, mask);
            (d, ty, a, n)
        };
        let sh = self.bin(BinOp::Lshr, a, n);
        let one = self.konst(ty, 1);
        let bit = self.bin(BinOp::And, sh, one);
        let bit8 = self.cast(Cast::Trunc, bit, Ty::I8);
        let raw = self.flags_op(FlagOp::Raw, bit8, bit8, bit8);
        self.merge(FlagSet::ALL.minus(FlagSet::ZF), raw);
        if m == M::Bt {
            return Ok(());
        }
        let b = self.bin(BinOp::Shl, one, n);
        let r = match m {
            M::Bts => self.bin(BinOp::Or, a, b),
            M::Btr => {
                let nb = self.push(Op::Un(UnOp::Not, b), ty);
                self.bin(BinOp::And, a, nb)
            }
            _ => self.bin(BinOp::Xor, a, b),
        };
        self.put(i, d, r)
    }
}
