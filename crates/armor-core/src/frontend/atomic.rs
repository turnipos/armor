//! LOCK-prefixed instructions, XADD and CMPXCHG. A locked operation is one
//! sequentially consistent atomic (`Op::Rmw` / `Op::Cas`, lowered to LSE
//! `ld<op>al` / `swpal` / `casal`, which order like x86 locked ops). The
//! result and flags are recomputed from the old value it returns.

use super::{Flow, Loc, Tr, unsupported};
use crate::Error;
use crate::ir::{
    BinOp, Cast, Cc, ExitKind, FlagOp, FlagSet, IntCc, Op, RmwOp, TrapKind, Ty, UnOp, Value,
};
use iced_x86::{Instruction, Mnemonic as M, OpKind, Register};

impl Tr {
    fn rmw(&mut self, op: RmwOp, addr: Value, v: Value) -> Value {
        let ty = self.f.ty(v);
        self.push(Op::Rmw { op, addr, v }, ty)
    }

    /// An instruction with a LOCK prefix.
    pub(super) fn locked(&mut self, i: &Instruction, m: M) -> Result<Flow, Error> {
        let lockable = matches!(
            m,
            M::Add
                | M::Adc
                | M::And
                | M::Btc
                | M::Btr
                | M::Bts
                | M::Cmpxchg
                | M::Cmpxchg8b
                | M::Cmpxchg16b
                | M::Dec
                | M::Inc
                | M::Neg
                | M::Not
                | M::Or
                | M::Sbb
                | M::Sub
                | M::Xor
                | M::Xadd
                | M::Xchg
        );
        // SDM: LOCK on anything else, or with a register destination, is #UD.
        if !lockable || i.op0_kind() != OpKind::Memory {
            self.exit(ExitKind::Trap {
                kind: TrapKind::InvalidOpcode,
                pc: i.ip(),
            });
            return Ok(Flow::End);
        }
        match m {
            M::Xchg => return self.xchg(i).map(|_| Flow::Next),
            M::Xadd => return self.xadd(i).map(|_| Flow::Next),
            M::Cmpxchg => return self.cmpxchg(i).map(|_| Flow::Next),
            M::Cmpxchg16b => return self.cmpxchg16b(i).map(|_| Flow::Next),
            M::Cmpxchg8b => return self.cmpxchg8b(i).map(|_| Flow::Next),
            M::Bts | M::Btr | M::Btc => return self.locked_bt(i, m).map(|_| Flow::Next),
            _ => {}
        }
        let Loc::Mem(addr, ty) = self.loc(i, 0)? else {
            return Err(unsupported(i, "locked operand"));
        };
        match m {
            M::Add | M::Sub | M::Adc | M::Sbb | M::Inc | M::Dec => {
                let b = if matches!(m, M::Inc | M::Dec) {
                    self.konst(ty, 1)
                } else {
                    self.read(i, 1, ty)?
                };
                let cf = if matches!(m, M::Adc | M::Sbb) {
                    let c = self.cond(Cc::B);
                    Some(self.cast(Cast::Zext, c, ty))
                } else {
                    None
                };
                // Memory gets old + delta; the result is recomputed as the plain op would.
                let sub = matches!(m, M::Sub | M::Sbb | M::Dec);
                let mut delta = b;
                if let Some(c) = cf {
                    delta = self.bin(BinOp::Add, delta, c);
                }
                if sub {
                    let z = self.konst(ty, 0);
                    delta = self.bin(BinOp::Sub, z, delta);
                }
                let old = self.rmw(RmwOp::Add, addr, delta);
                let op = if sub { BinOp::Sub } else { BinOp::Add };
                let mut r = self.bin(op, old, b);
                if let Some(c) = cf {
                    r = self.bin(op, r, c);
                }
                let fop = match (sub, cf.is_some()) {
                    (false, false) => FlagOp::Add,
                    (true, false) => FlagOp::Sub,
                    (false, true) => FlagOp::Adc,
                    (true, true) => FlagOp::Sbb,
                };
                let f = self.flags_op(fop, old, b, r);
                if matches!(m, M::Inc | M::Dec) {
                    self.merge(FlagSet::ALL.minus(FlagSet::CF), f);
                } else {
                    self.flags = Some(f);
                }
            }
            M::And | M::Or | M::Xor => {
                let b = self.read(i, 1, ty)?;
                let (rop, bop, v) = match m {
                    M::And => {
                        let nb = self.push(Op::Un(UnOp::Not, b), ty);
                        (RmwOp::Clr, BinOp::And, nb)
                    }
                    M::Or => (RmwOp::Or, BinOp::Or, b),
                    _ => (RmwOp::Xor, BinOp::Xor, b),
                };
                let old = self.rmw(rop, addr, v);
                let r = self.bin(bop, old, b);
                self.flags = Some(self.flags_op(FlagOp::Logic, r, r, r));
            }
            M::Not => {
                let ones = self.konst(ty, u64::MAX);
                self.rmw(RmwOp::Xor, addr, ones);
            }
            M::Neg => {
                // No single LSE op negates: compare-and-swap `-old`, and when another thread
                // changed the word in between, run the instruction again (back-edge exit).
                // Nothing architectural is written before the CAS succeeds.
                let old = self.load(addr, ty);
                let zero = self.konst(ty, 0);
                let new = self.bin(BinOp::Sub, zero, old);
                let seen = self.push(
                    Op::Cas {
                        addr,
                        expected: old,
                        new,
                    },
                    ty,
                );
                let raced = self.push(Op::Icmp(IntCc::Ne, seen, old), Ty::B1);
                self.side_exit(
                    raced,
                    ExitKind::Direct {
                        target: i.ip(),
                        backedge: true,
                    },
                );
                self.flags = Some(self.flags_op(FlagOp::Sub, zero, old, new));
            }
            _ => return Err(unsupported(i, "locked form")),
        }
        Ok(Flow::Next)
    }

    /// `LOCK BTS/BTR/BTC m{16,32,64}, imm8 | r{16,32,64}`: one LSE atomic RMW
    /// (`ldsetal`/`ldclral`/`ldeoral`) at the effective bit-string word address.
    fn locked_bt(&mut self, i: &Instruction, m: M) -> Result<(), Error> {
        let rop = match m {
            M::Bts => RmwOp::Or,
            M::Btr => RmwOp::Clr,
            _ => RmwOp::Xor,
        };
        match i.op1_kind() {
            OpKind::Immediate8 => {
                let Loc::Mem(addr, ty) = self.loc(i, 0)? else {
                    return Err(unsupported(i, "locked operand"));
                };
                let n = i.immediate(1) & (ty.bits() as u64 - 1);
                let mask = self.konst(ty, 1 << n);
                let old = self.rmw(rop, addr, mask);
                let k = self.konst(ty, n);
                let sh = self.bin(BinOp::Lshr, old, k);
                let bit = self.cast(Cast::Trunc, sh, Ty::I8);
                let one = self.konst(Ty::I8, 1);
                let bit = self.bin(BinOp::And, bit, one);
                let raw = self.flags_op(FlagOp::Raw, bit, bit, bit);
                self.merge(FlagSet::ALL.minus(FlagSet::ZF), raw);
            }
            OpKind::Register => {
                let (addr, ty, n) = self.bt_mem_reg_addr(i)?;
                let one = self.konst(ty, 1);
                let mask = self.bin(BinOp::Shl, one, n);
                let old = self.rmw(rop, addr, mask);
                let sh = self.bin(BinOp::Lshr, old, n);
                let bit = self.bin(BinOp::And, sh, one);
                let bit8 = self.cast(Cast::Trunc, bit, Ty::I8);
                let raw = self.flags_op(FlagOp::Raw, bit8, bit8, bit8);
                self.merge(FlagSet::ALL.minus(FlagSet::ZF), raw);
            }
            _ => return Err(unsupported(i, "locked form")),
        }
        Ok(())
    }

    /// XADD: TEMP = SRC + DEST; SRC = DEST; DEST = TEMP. Atomic with memory.
    pub(super) fn xadd(&mut self, i: &Instruction) -> Result<(), Error> {
        let d = self.loc(i, 0)?;
        let src = i.op1_register();
        let b = self.read_reg(i, src)?;
        let old = match d {
            Loc::Mem(addr, _) => self.rmw(RmwOp::Add, addr, b),
            Loc::Reg(_) => self.get(i, d)?,
        };
        let r = self.bin(BinOp::Add, old, b);
        self.flags = Some(self.flags_op(FlagOp::Add, old, b, r));
        self.write_reg(i, src, old)?;
        if let Loc::Reg(_) = d {
            self.put(i, d, r)?;
        }
        Ok(())
    }

    /// CMPXCHG r/m, r: compare the accumulator with DEST. Equal: DEST = SRC.
    /// Else the accumulator gets DEST; on failure a 32-bit register DEST keeps
    /// its upper 32 bits intact (real x86-64 hardware, FEX, QEMU 10).
    pub(super) fn cmpxchg(&mut self, i: &Instruction) -> Result<(), Error> {
        let d = self.loc(i, 0)?;
        let ty = d.ty();
        let acc = match ty {
            Ty::I8 => Register::AL,
            Ty::I16 => Register::AX,
            Ty::I32 => Register::EAX,
            _ => Register::RAX,
        };
        let src = self.read_reg(i, i.op1_register())?;
        let a = self.read_reg(i, acc)?;
        let old = match d {
            Loc::Mem(addr, _) => self.push(
                Op::Cas {
                    addr,
                    expected: a,
                    new: src,
                },
                ty,
            ),
            Loc::Reg(_) => self.get(i, d)?,
        };
        let r = self.bin(BinOp::Sub, a, old);
        self.flags = Some(self.flags_op(FlagOp::Sub, a, old, r));
        let eq = self.push(Op::Icmp(IntCc::Eq, a, old), Ty::B1);
        // Hardware / QEMU 10 / FEX: the accumulator is written only on failure
        // (so a 32-bit one keeps RAX's upper half on success), and a register
        // destination is written only on success (so a 32-bit one keeps its
        // upper half on failure; Rosetta zero-extends both).
        if ty == Ty::I32 {
            let full = self.reg64(0);
            let z = self.cast(Cast::Zext, old, Ty::I64);
            let v = self.push(Op::Select(eq, full, z), Ty::I64);
            self.regs[0] = Some(v);
        } else {
            self.write_reg(i, acc, old)?;
        }
        if let Loc::Reg(reg) = d {
            if ty == Ty::I32 {
                let idx = self.gpr_index(i, reg)?;
                let full_dst = self.reg64(idx);
                let z_src = self.cast(Cast::Zext, src, Ty::I64);
                let v = self.push(Op::Select(eq, z_src, full_dst), Ty::I64);
                self.regs[idx] = Some(v);
            } else {
                let v = self.push(Op::Select(eq, src, old), ty);
                self.put(i, d, v)?;
            }
        }
        Ok(())
    }

    /// CMPXCHG8B m64: EDX:EAX equal to memory → ZF = 1 and ECX:EBX stored;
    /// else ZF = 0 and EDX:EAX = memory. Always one atomic (Win32
    /// `InterlockedCompareExchange64`). On success EAX/EDX (and, in 64-bit
    /// mode, the upper halves of RAX/RDX) are not written.
    pub(super) fn cmpxchg8b(&mut self, i: &Instruction) -> Result<(), Error> {
        let Loc::Mem(addr, _) = self.loc(i, 0)? else {
            return Err(unsupported(i, "cmpxchg8b operand"));
        };
        let pair = |t: &mut Tr, lo: usize, hi: usize| {
            let l = t.reg64(lo);
            let l = t.cast(Cast::Trunc, l, Ty::I32);
            let l = t.cast(Cast::Zext, l, Ty::I64);
            let h = t.reg64(hi);
            let k = t.konst(Ty::I64, 32);
            let h = t.bin(BinOp::Shl, h, k);
            t.bin(BinOp::Or, h, l)
        };
        let expected = pair(self, 0, 2);
        let new = pair(self, 3, 1);
        let old = self.push(
            Op::Cas {
                addr,
                expected,
                new,
            },
            Ty::I64,
        );
        let eq = self.push(Op::Icmp(IntCc::Eq, old, expected), Ty::B1);
        let e64 = self.cast(Cast::Zext, eq, Ty::I64);
        let six = self.konst(Ty::I64, 6);
        let zf = self.bin(BinOp::Shl, e64, six);
        let raw = self.flags_op(FlagOp::Raw, zf, zf, zf);
        self.merge(FlagSet::ZF, raw);
        let lo = self.cast(Cast::Trunc, old, Ty::I32);
        let lo = self.cast(Cast::Zext, lo, Ty::I64);
        let k32 = self.konst(Ty::I64, 32);
        let hi = self.bin(BinOp::Lshr, old, k32);
        let (rax, rdx) = (self.reg64(0), self.reg64(2));
        let eax = self.push(Op::Select(eq, rax, lo), Ty::I64);
        let edx = self.push(Op::Select(eq, rdx, hi), Ty::I64);
        self.regs[0] = Some(eax);
        self.regs[2] = Some(edx);
        Ok(())
    }

    /// CMPXCHG16B m128 (16-byte aligned, else #GP): RDX:RAX equal to memory
    /// → ZF = 1 and RCX:RBX stored; else ZF = 0 and RDX:RAX = memory (written
    /// back unchanged). Always one atomic, with or without LOCK.
    pub(super) fn cmpxchg16b(&mut self, i: &Instruction) -> Result<(), Error> {
        let addr = self.m128(i, true)?;
        let pair = |t: &mut Tr, lo: usize, hi: usize| {
            let (l, h) = (t.reg64(lo), t.reg64(hi));
            let v = t.push(Op::VFromInt(l), Ty::V128);
            t.push(
                Op::VSetLane {
                    base: v,
                    v: h,
                    esz: 3,
                    lane: 1,
                },
                Ty::V128,
            )
        };
        let expected = pair(self, 0, 2);
        let new = pair(self, 3, 1);
        let old = self.push(
            Op::Cas128 {
                addr,
                expected,
                new,
            },
            Ty::V128,
        );
        let lo = self.push(Op::VLaneToInt(old, 0), Ty::I64);
        let hi = self.push(Op::VLaneToInt(old, 1), Ty::I64);
        let (rax, rdx) = (self.reg64(0), self.reg64(2));
        let a = self.bin(BinOp::Xor, lo, rax);
        let b = self.bin(BinOp::Xor, hi, rdx);
        let x = self.bin(BinOp::Or, a, b);
        let z = self.konst(Ty::I64, 0);
        let eq = self.push(Op::Icmp(IntCc::Eq, x, z), Ty::B1);
        let eq = self.cast(Cast::Zext, eq, Ty::I64);
        let six = self.konst(Ty::I64, 6);
        let zf = self.bin(BinOp::Shl, eq, six);
        let raw = self.flags_op(FlagOp::Raw, zf, zf, zf);
        self.merge(FlagSet::ZF, raw);
        // Equal: old == RDX:RAX, so writing old back is right either way.
        self.regs[0] = Some(lo);
        self.regs[2] = Some(hi);
        Ok(())
    }
}
