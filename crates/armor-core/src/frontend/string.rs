//! String instructions: MOVS, STOS, LODS, CMPS, SCAS in all widths, with
//! REP/REPE/REPNE and RFLAGS.DF.
//!
//! `REP MOVS*` and `REP STOS*` lower via [`ExitKind::RepString`] to a tight
//! bounded inline ARM64 loop (polling fuel/doorbell/xpwl every chunk, with
//! exact `I3` fault state on every element). `REP LODS/CMPS/SCAS`, as well as
//! 32-bit address-size override (`67h`) `REP` strings in 64-bit mode, run one
//! element per pass with a back-edge side exit so `ESI`/`EDI`/`ECX` wrap and
//! zero-extend to 64 bits accurately. Segment overrides are not translated in
//! 64-bit mode; in [`crate::Mode::X86`] ESI/EDI addressing is native (16-bit
//! SI/DI and FS/GS overrides are not translated). The inline loop advances the
//! pointers in 64 bits: exact unless one crosses 4 GiB, which faults either way.

use super::{Flow, Tr, unsupported};
use crate::Error;
use crate::ir::{BinOp, Cast, Cc, ExitKind, FlagOp, IntCc, Op, Ordering, RepStringOp, Ty, Value};
use iced_x86::{Instruction, Mnemonic as M, OpKind, Register};

const RCX: usize = 1;
const RSI: usize = 6;
const RDI: usize = 7;

impl Tr {
    pub(super) fn string(&mut self, i: &Instruction, m: M) -> Result<Flow, Error> {
        let ty = Ty::from_bytes(i.memory_size().size())
            .filter(|t| t.is_int())
            .ok_or_else(|| unsupported(i, "string operand size"))?;
        let addr16 = (0..i.op_count())
            .any(|n| matches!(i.op_kind(n), OpKind::MemorySegSI | OpKind::MemoryESDI));
        let addr32 = (0..i.op_count())
            .any(|n| matches!(i.op_kind(n), OpKind::MemorySegESI | OpKind::MemoryESEDI));
        if self.x86 {
            // i386: ESI/EDI addressing is native; DS/ES/SS/CS are flat.
            if addr16 || matches!(i.segment_prefix(), Register::FS | Register::GS) {
                return Err(unsupported(i, "string addressing"));
            }
        } else if addr16 || i.segment_prefix() != Register::None {
            return Err(unsupported(i, "string addressing"));
        }
        let a32_x64 = !self.x86 && addr32;
        let use32 = self.x86 || addr32;
        let rep = i.has_rep_prefix() || i.has_repne_prefix();
        // The inline REP loop uses the 64-bit guest pointers and RCX directly, so
        // skip it for `67h` in 64-bit mode where ESI/EDI/ECX must mask & zero-extend.
        if rep && self.guest_base == 0 && !a32_x64 {
            let inline_op = match m {
                M::Movsb | M::Movsw | M::Movsd | M::Movsq => Some(RepStringOp::Movs),
                M::Stosb | M::Stosw | M::Stosd | M::Stosq => Some(RepStringOp::Stos),
                M::Cmpsb => Some(RepStringOp::Cmps {
                    repne: i.has_repne_prefix(),
                }),
                M::Scasb => Some(RepStringOp::Scas {
                    repne: i.has_repne_prefix(),
                }),
                _ => None,
            };
            if let Some(op) = inline_op {
                self.exit(ExitKind::RepString {
                    op,
                    ty,
                    ord: Ordering::Tso,
                    pc: i.ip(),
                    next_ip: i.next_ip(),
                    gapped: false,
                });
                return Ok(Flow::End);
            }
        }
        if rep {
            let cnt = if use32 {
                self.read_reg(i, Register::ECX)?
            } else {
                self.reg64(RCX)
            };
            let z = self.konst(self.f.ty(cnt), 0);
            let done = self.push(Op::Icmp(IntCc::Eq, cnt, z), Ty::B1);
            self.side_exit(
                done,
                ExitKind::Direct {
                    target: i.next_ip(),
                    backedge: false,
                },
            );
        }
        // Step = size, or -size when DF is set.
        let size = ty.bits() as u64 / 8;
        let df = self.push(Op::GetDf, Ty::I64);
        let sh = self.konst(Ty::I64, size.trailing_zeros() as u64 + 1);
        let back = self.bin(BinOp::Shl, df, sh);
        let sz = self.konst(Ty::I64, size);
        let step = self.bin(BinOp::Sub, sz, back);
        let advance = |t: &mut Tr, r: usize| {
            let p = t.reg64(r);
            let n = t.bin(BinOp::Add, p, step);
            // 32-bit address size: ESI/EDI wrap at 32 bits (and zero-extend in x64).
            let n = if use32 { t.zext32(n) } else { n };
            t.regs[r] = Some(n);
        };
        // The host address of [rSI] / [rDI].
        let ptr = |t: &mut Tr, r: usize| {
            let p = t.reg64(r);
            if t.x86 {
                t.lin(p)
            } else if addr32 {
                t.zext32(p)
            } else {
                p
            }
        };
        let acc = match ty {
            Ty::I8 => Register::AL,
            Ty::I16 => Register::AX,
            Ty::I32 => Register::EAX,
            _ => Register::RAX,
        };
        match m {
            M::Movsb | M::Movsw | M::Movsd | M::Movsq => {
                let s = ptr(self, RSI);
                let v = self.load(s, ty);
                self.f.memcpy_accesses.push(v);
                let d = ptr(self, RDI);
                let st = self.store(d, v);
                self.f.memcpy_accesses.push(st);
                advance(self, RSI);
                advance(self, RDI);
            }
            M::Stosb | M::Stosw | M::Stosd | M::Stosq => {
                let v = self.read_reg(i, acc)?;
                let d = ptr(self, RDI);
                let st = self.store(d, v);
                self.f.memcpy_accesses.push(st);
                advance(self, RDI);
            }
            M::Lodsb | M::Lodsw | M::Lodsd | M::Lodsq => {
                let s = ptr(self, RSI);
                let v = self.load(s, ty);
                self.write_reg(i, acc, v)?;
                advance(self, RSI);
            }
            M::Cmpsb | M::Cmpsw | M::Cmpsd | M::Cmpsq => {
                // Flags of [RSI] - [RDI].
                let s = ptr(self, RSI);
                let a = self.load(s, ty);
                let d = ptr(self, RDI);
                let b = self.load(d, ty);
                self.cmp_flags(a, b);
                advance(self, RSI);
                advance(self, RDI);
            }
            M::Scasb | M::Scasw | M::Scasd | M::Scasq => {
                // Flags of rAX - [RDI].
                let a = self.read_reg(i, acc)?;
                let d = ptr(self, RDI);
                let b = self.load(d, ty);
                self.cmp_flags(a, b);
                advance(self, RDI);
            }
            _ => return Err(unsupported(i, "string instruction")),
        }
        if rep {
            let (n, z) = if use32 {
                let ecx = self.read_reg(i, Register::ECX)?;
                let one = self.konst(Ty::I32, 1);
                let n = self.bin(BinOp::Sub, ecx, one);
                self.write_reg(i, Register::ECX, n)?;
                (n, self.konst(Ty::I32, 0))
            } else {
                let rcx = self.reg64(RCX);
                let one = self.konst(Ty::I64, 1);
                let n = self.bin(BinOp::Sub, rcx, one);
                self.regs[RCX] = Some(n);
                (n, self.konst(Ty::I64, 0))
            };
            let more = self.push(Op::Icmp(IntCc::Ne, n, z), Ty::B1);
            let compares = matches!(
                m,
                M::Cmpsb
                    | M::Cmpsw
                    | M::Cmpsd
                    | M::Cmpsq
                    | M::Scasb
                    | M::Scasw
                    | M::Scasd
                    | M::Scasq
            );
            let again = if compares {
                // REPE goes on while ZF, REPNE while !ZF.
                let zf = self.cond(if i.has_repne_prefix() { Cc::Ne } else { Cc::E });
                self.and_b1(more, zf)
            } else {
                more
            };
            self.side_exit(
                again,
                ExitKind::Direct {
                    target: i.ip(),
                    backedge: true,
                },
            );
        }
        Ok(Flow::Next)
    }

    fn cmp_flags(&mut self, a: Value, b: Value) {
        let r = self.bin(BinOp::Sub, a, b);
        self.flags = Some(self.flags_op(FlagOp::Sub, a, b, r));
    }

    /// `x && y` for B1 values.
    fn and_b1(&mut self, x: Value, y: Value) -> Value {
        let x = self.cast(Cast::Zext, x, Ty::I64);
        let y = self.cast(Cast::Zext, y, Ty::I64);
        let a = self.bin(BinOp::And, x, y);
        let z = self.konst(Ty::I64, 0);
        self.push(Op::Icmp(IntCc::Ne, a, z), Ty::B1)
    }
}
