//! SSE4.2 / AVX string compares: `[V]PCMPISTRI`/`[V]PCMPESTRI` (index in ECX)
//! and `[V]PCMPISTRM`/`[V]PCMPESTRM` (mask in XMM0; VEX forms zero `ymm_hi[0]`),
//! Intel SDM Vol. 2 § 4.1. The immediate is known at translation time, so each
//! form becomes a straight line of vector ops for its element size, aggregation
//! and polarity. The memory operand needs no alignment.

use super::Tr;
use crate::Error;
use crate::ir::{BinOp, Cast, FlagOp, IntCc, Op, Ty, UnOp, VOp, VShift, Value};
use iced_x86::{EncodingKind, Instruction, Mnemonic as M, Register};

impl Tr {
    pub(super) fn pcmpstr(&mut self, i: &Instruction, m: M) -> Result<(), Error> {
        let imm = i.immediate8();
        let esz = imm & 1;
        let signed = imm & 2 != 0;
        let n = 16u32 >> esz;
        let size = 1u8 << esz;
        let d = Self::xmm_reg(i, i.op0_register())?;
        let a = self.xmm_val(d);
        let b = self.read_x(i, 1, false)?;
        let ones = self.vconst(u64::MAX, u64::MAX);
        let zero = self.vconst(0, 0);
        let explicit = matches!(
            m,
            M::Pcmpestri
                | M::Pcmpestri64
                | M::Pcmpestrm
                | M::Pcmpestrm64
                | M::Vpcmpestri
                | M::Vpcmpestri64
                | M::Vpcmpestrm
                | M::Vpcmpestrm64
        );
        let (va, vb) = if explicit {
            let wide = matches!(
                m,
                M::Pcmpestri64 | M::Pcmpestrm64 | M::Vpcmpestri64 | M::Vpcmpestrm64
            );
            (
                self.explicit_valid(Register::RAX, wide, esz, n),
                self.explicit_valid(Register::RDX, wide, esz, n),
            )
        } else {
            (
                self.implicit_valid(a, esz, ones, zero),
                self.implicit_valid(b, esz, ones, zero),
            )
        };
        let res1 = match (imm >> 2) & 3 {
            0 => {
                // Equal any: b[j] is one of the valid a[k].
                let mut acc = zero;
                for k in 0..n as u8 {
                    let ak = self.bcast(a, esz, k);
                    let vk = self.bcast(va, esz, k);
                    let eq = self.v(VOp::CmpEq(esz), b, ak);
                    let t = self.v(VOp::And, eq, vk);
                    acc = self.v(VOp::Or, acc, t);
                }
                self.v(VOp::And, acc, vb)
            }
            1 => {
                // Ranges: a[k] <= b[j] <= a[k+1] for a valid pair.
                let mut acc = zero;
                for k in (0..n as u8).step_by(2) {
                    let lo = self.bcast(a, esz, k);
                    let hi = self.bcast(a, esz, k + 1);
                    let ge = self.ge(b, lo, esz, signed);
                    let le = self.ge(hi, b, esz, signed);
                    let v0 = self.bcast(va, esz, k);
                    let v1 = self.bcast(va, esz, k + 1);
                    let t = self.v(VOp::And, ge, le);
                    let t = self.v(VOp::And, t, v0);
                    let t = self.v(VOp::And, t, v1);
                    acc = self.v(VOp::Or, acc, t);
                }
                self.v(VOp::And, acc, vb)
            }
            2 => {
                // Equal each: both valid and equal, or both invalid.
                let eq = self.v(VOp::CmpEq(esz), a, b);
                let both = self.v(VOp::And, va, vb);
                let t = self.v(VOp::And, eq, both);
                let any = self.v(VOp::Or, va, vb);
                let none = self.v(VOp::AndNot, any, ones);
                self.v(VOp::Or, t, none)
            }
            _ => {
                // Equal ordered: a (the needle) starts at b[j]. An invalid
                // a[k] matches anything; a valid one needs a valid equal
                // b[j+k]; positions past the end of the register don't count.
                let mut acc = ones;
                for k in 0..n as u8 {
                    let amt = k * size;
                    let bk = self.byte_shr(b, amt);
                    let vbk = self.byte_shr(vb, amt);
                    let inr = self.byte_shr(ones, amt);
                    let ak = self.bcast(a, esz, k);
                    let vak = self.bcast(va, esz, k);
                    let eq = self.v(VOp::CmpEq(esz), bk, ak);
                    let eq = self.v(VOp::And, eq, vbk);
                    let no_a = self.v(VOp::AndNot, vak, ones);
                    let out = self.v(VOp::AndNot, inr, ones);
                    let t = self.v(VOp::Or, eq, no_a);
                    let t = self.v(VOp::Or, t, out);
                    acc = self.v(VOp::And, acc, t);
                }
                acc
            }
        };
        let res2v = match (imm >> 4) & 3 {
            1 => self.v(VOp::Xor, res1, ones),
            3 => self.v(VOp::Xor, res1, vb),
            _ => res1,
        };
        let res2 = self.elem_mask(res2v, esz, zero);
        let ma = self.elem_mask(va, esz, zero);
        let mb = self.elem_mask(vb, esz, zero);
        // Flags: CF = IntRes2 != 0, ZF = b shorter than n, SF = a shorter
        // than n, OF = IntRes2[0]; AF = PF = 0.
        let k = |t: &mut Tr, v: u64| t.konst(Ty::I32, v);
        let (z, full, one) = (k(self, 0), k(self, (1 << n) - 1), k(self, 1));
        let cf = self.push(Op::Icmp(IntCc::Ne, res2, z), Ty::B1);
        let zf = self.push(Op::Icmp(IntCc::Ne, mb, full), Ty::B1);
        let sf = self.push(Op::Icmp(IntCc::Ne, ma, full), Ty::B1);
        let of = self.bin(BinOp::And, res2, one);
        let mut bits = self.cast(Cast::Zext, of, Ty::I64);
        let k11 = self.konst(Ty::I64, 11);
        bits = self.bin(BinOp::Shl, bits, k11);
        for (c, pos) in [(cf, 0u64), (zf, 6), (sf, 7)] {
            let x = self.cast(Cast::Zext, c, Ty::I64);
            let p = self.konst(Ty::I64, pos);
            let x = self.bin(BinOp::Shl, x, p);
            bits = self.bin(BinOp::Or, bits, x);
        }
        self.flags = Some(self.flags_op(FlagOp::Raw, bits, bits, bits));
        if matches!(
            m,
            M::Pcmpistri
                | M::Pcmpestri
                | M::Pcmpestri64
                | M::Vpcmpistri
                | M::Vpcmpestri
                | M::Vpcmpestri64
        ) {
            // Lowest (imm[6] = 0) or highest set index; n when none.
            let idx = if imm & 0x40 != 0 {
                let clz = self.push(Op::Un(UnOp::Clz, res2), Ty::I32);
                let top = k(self, 31);
                self.bin(BinOp::Sub, top, clz)
            } else {
                let r = self.push(Op::Un(UnOp::Rbit, res2), Ty::I32);
                self.push(Op::Un(UnOp::Clz, r), Ty::I32)
            };
            let nn = k(self, n as u64);
            let none = self.push(Op::Icmp(IntCc::Eq, res2, z), Ty::B1);
            let idx = self.push(Op::Select(none, nn, idx), Ty::I32);
            self.write_reg(i, Register::ECX, idx)?;
        } else {
            // Bit mask zero-extended (imm[6] = 0) or one element mask per element.
            let v = if imm & 0x40 != 0 {
                res2v
            } else {
                self.push(Op::VFromInt(res2), Ty::V128)
            };
            if i.encoding() == EncodingKind::VEX {
                self.set_vex_xmm(0, v);
            } else {
                self.xmm[0] = Some(v);
            }
        }
        Ok(())
    }

    fn v(&mut self, op: VOp, a: Value, b: Value) -> Value {
        self.push(Op::VBin(op, a, b), Ty::V128)
    }

    /// CRC32 r32/r64, r/m8/16/32/64: CRC-32C of the source folded into the low 32 bits of the
    /// destination; the 32-bit result zero-extends into the full register, flags untouched.
    pub(super) fn crc32(&mut self, i: &Instruction) -> Result<(), Error> {
        let dst = i.op0_register();
        let acc = self.read_reg(i, dst)?;
        let acc = self.cast(Cast::Trunc, acc, Ty::I32);
        let src = self.read_src(i, 1)?;
        let r = self.push(Op::Crc32 { acc, src }, Ty::I32);
        let r = self.cast(Cast::Zext, r, Ty::from_bytes(dst.size()).unwrap_or(Ty::I32));
        self.write_reg(i, dst, r)
    }

    /// PHMINPOSUW: `[min_u16, index_of_first_min, 0, 0, 0, 0, 0, 0]` of the eight u16 lanes.
    /// Each lane becomes the u32 key `value << 16 | index`, so one unsigned min picks the
    /// smallest value and, on ties, the lowest index.
    pub(super) fn phminposuw_value(&mut self, s: Value) -> Value {
        let lo = self.push(
            Op::VExtend {
                signed: false,
                from: 1,
                to: 2,
                a: s,
            },
            Ty::V128,
        );
        let top = self.push(
            Op::VByteShift {
                left: false,
                a: s,
                amt: 8,
            },
            Ty::V128,
        );
        let hi = self.push(
            Op::VExtend {
                signed: false,
                from: 1,
                to: 2,
                a: top,
            },
            Ty::V128,
        );
        let idx_lo = self.vconst(0x0000_0001_0000_0000, 0x0000_0003_0000_0002);
        let idx_hi = self.vconst(0x0000_0005_0000_0004, 0x0000_0007_0000_0006);
        let mut keys = [lo, hi];
        for (k, idx) in keys.iter_mut().zip([idx_lo, idx_hi]) {
            let sh = self.push(
                Op::VShiftImm {
                    kind: VShift::Shl,
                    esz: 2,
                    a: *k,
                    amt: 16,
                },
                Ty::V128,
            );
            *k = self.v(VOp::Or, sh, idx);
        }
        let umin = VOp::Min {
            signed: false,
            esz: 2,
        };
        let mut m = self.v(umin, keys[0], keys[1]);
        for sel in [[2, 3, 0, 1, 0, 0, 0, 0], [1, 0, 3, 2, 0, 0, 0, 0]] {
            let s = self.push(
                Op::VShuffle {
                    esz: 2,
                    a: m,
                    b: m,
                    sel,
                },
                Ty::V128,
            );
            m = self.v(umin, m, s);
        }
        let key = self.push(
            Op::VGetLane {
                a: m,
                esz: 2,
                lane: 0,
            },
            Ty::I32,
        );
        // Result word 0 is the minimum, word 1 its index: swap the key's halves.
        let sixteen = self.konst(Ty::I32, 16);
        let out = self.bin(BinOp::Rotl, key, sixteen);
        let out = self.cast(Cast::Zext, out, Ty::I64);
        self.push(Op::VFromInt(out), Ty::V128)
    }

    /// One 128-bit lane of MPSADBW: eight sums of four absolute byte differences between
    /// `a[off1 + i ..][..4]` and `b[off2 ..][..4]`; `imm[2]` picks `off1`, `imm[1:0]` `off2`.
    pub(super) fn mpsadbw_value(&mut self, a: Value, b: Value, imm: u8) -> Value {
        let off1 = ((imm >> 2) & 1) * 4;
        let off2 = (imm & 3) * 4;
        let zero = self.vzero();
        let widen = |t: &mut Tr, v: Value| {
            t.push(
                Op::VExtend {
                    signed: false,
                    from: 0,
                    to: 1,
                    a: v,
                },
                Ty::V128,
            )
        };
        let bs = self.push(
            Op::VAlign {
                hi: zero,
                lo: b,
                amt: off2,
            },
            Ty::V128,
        );
        let bw = widen(self, bs);
        let umax = VOp::Max {
            signed: false,
            esz: 1,
        };
        let umin = VOp::Min {
            signed: false,
            esz: 1,
        };
        let mut acc: Option<Value> = None;
        for j in 0..4u8 {
            let aj = self.push(
                Op::VAlign {
                    hi: zero,
                    lo: a,
                    amt: off1 + j,
                },
                Ty::V128,
            );
            let aw = widen(self, aj);
            let bj = self.bcast(bw, 1, j);
            let mx = self.v(umax, aw, bj);
            let mn = self.v(umin, aw, bj);
            let d = self.v(VOp::Sub(1), mx, mn);
            acc = Some(match acc {
                Some(x) => self.v(VOp::Add(1), x, d),
                None => d,
            });
        }
        acc.unwrap_or(zero)
    }

    fn vconst(&mut self, lo: u64, hi: u64) -> Value {
        let l = self.konst(Ty::I64, lo);
        let v = self.push(Op::VFromInt(l), Ty::V128);
        let h = self.konst(Ty::I64, hi);
        self.push(
            Op::VSetLane {
                base: v,
                v: h,
                esz: 3,
                lane: 1,
            },
            Ty::V128,
        )
    }

    /// Element `k` of `v` in every element.
    fn bcast(&mut self, v: Value, esz: u8, k: u8) -> Value {
        if esz == 0 {
            let rep = u64::from(k) * 0x0101_0101_0101_0101;
            let idx = self.vconst(rep, rep);
            self.v(VOp::Shufb, v, idx)
        } else {
            self.push(
                Op::VShuffle {
                    esz,
                    a: v,
                    b: v,
                    sel: [k; 8],
                },
                Ty::V128,
            )
        }
    }

    fn byte_shr(&mut self, v: Value, amt: u8) -> Value {
        if amt == 0 {
            return v;
        }
        self.push(
            Op::VByteShift {
                left: false,
                a: v,
                amt,
            },
            Ty::V128,
        )
    }

    /// All-ones elements where `x >= y`.
    fn ge(&mut self, x: Value, y: Value, esz: u8, signed: bool) -> Value {
        let mx = self.v(VOp::Max { signed, esz }, x, y);
        self.v(VOp::CmpEq(esz), mx, x)
    }

    /// Implicit length: elements before the first zero element are valid.
    fn implicit_valid(&mut self, v: Value, esz: u8, ones: Value, zero: Value) -> Value {
        let mut z = self.v(VOp::CmpEq(esz), v, zero);
        let mut amt = 1u8 << esz;
        while amt < 16 {
            let s = self.push(
                Op::VByteShift {
                    left: true,
                    a: z,
                    amt,
                },
                Ty::V128,
            );
            z = self.v(VOp::Or, z, s);
            amt *= 2;
        }
        self.v(VOp::AndNot, z, ones)
    }

    /// Explicit length: |EAX| (|RAX| with REX.W) saturated to `n`; elements
    /// below it are valid.
    fn explicit_valid(&mut self, r: Register, wide: bool, esz: u8, n: u32) -> Value {
        let x = self.reg64(r.number());
        let x = if wide {
            x
        } else {
            let t = self.cast(Cast::Trunc, x, Ty::I32);
            self.cast(Cast::Sext, t, Ty::I64)
        };
        let z = self.konst(Ty::I64, 0);
        let neg = self.push(Op::Icmp(IntCc::Slt, x, z), Ty::B1);
        let nx = self.bin(BinOp::Sub, z, x);
        let abs = self.push(Op::Select(neg, nx, x), Ty::I64);
        let kn = self.konst(Ty::I64, n as u64);
        // |INT_MIN| stays negative: unsigned, it is huge and saturates too.
        let big = self.push(Op::Icmp(IntCc::Ugt, abs, kn), Ty::B1);
        let len = self.push(Op::Select(big, kn, abs), Ty::I64);
        let lv = self.push(Op::VFromInt(len), Ty::V128);
        let lv = self.bcast(lv, esz, 0);
        let idx = if esz == 0 {
            self.vconst(0x0706_0504_0302_0100, 0x0f0e_0d0c_0b0a_0908)
        } else {
            self.vconst(0x0003_0002_0001_0000, 0x0007_0006_0005_0004)
        };
        self.v(VOp::CmpGt(esz), lv, idx)
    }

    /// One bit per element (I32): the sign bits of an element mask.
    fn elem_mask(&mut self, v: Value, esz: u8, zero: Value) -> Value {
        let bytes = if esz == 0 {
            v
        } else {
            self.v(VOp::PackSs(1), v, zero)
        };
        self.push(Op::VMovMask { esz: 0, a: bytes }, Ty::I32)
    }
}
