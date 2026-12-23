//! AVX, AVX2, FMA3 and F16C (VEX-encoded 128-bit and 256-bit instructions,
//! gated on [`crate::Options::avx`]).
//!
//! 256-bit YMM registers are split into `(lo128, hi128)` `Ty::V128` pairs:
//! - Every 128-bit VEX write to `xmmN` zeros `ymm_hi[N]` (Intel SDM).
//! - Legacy SSE writes leave `ymm_hi[N]` untouched.
//! - VEX memory operands are unaligned except `vmovaps`/`vmovapd`/`vmovdqa`/
//!   `vmovntps`/`vmovntpd`/`vmovntdq`/`vmovntdqa` (16B `#GP` for 128-bit,
//!   32B `#GP` for 256-bit).

use super::{Flow, Tr, unsupported};
use crate::Error;
use crate::ir::{
    BinOp, Cast, CvtV, Denorm, ExitKind, FOp, FlagOp, FmaOp, HostReg, IntCc, Op, Ordering,
    TrapKind, Ty, VOp, VShift, Value,
};
use iced_x86::{Code, EncodingKind, Instruction, Mnemonic as M, OpKind, Register};

impl Tr {
    /// Translate any VEX-encoded AVX/AVX2/FMA3/F16C instruction.
    /// Returns `Ok(None)` for non-VEX instructions (so legacy SSE runs normally).
    #[inline(never)]
    pub(super) fn try_avx(&mut self, i: &Instruction, m: M) -> Result<Option<Flow>, Error> {
        if i.encoding() != EncodingKind::VEX {
            return Ok(None);
        }
        if !self.avx {
            return Err(unsupported(i, "AVX requires Options.avx"));
        }
        match m {
            M::Vzeroupper => {
                let z = self.vzero();
                let nxmm = if self.x86 { 8 } else { 16 };
                for n in 0..nxmm {
                    self.ymm_hi[n] = Some(z);
                }
                return Ok(Some(Flow::Next));
            }
            M::Vzeroall => {
                let z = self.vzero();
                // In Mode::X86, v8..v15 are pinned x87 homes: only XMM0..7 exist.
                let nxmm = if self.x86 { 8 } else { 16 };
                for n in 0..nxmm {
                    self.xmm[n] = Some(z);
                    self.ymm_hi[n] = Some(z);
                }
                return Ok(Some(Flow::Next));
            }
            M::Vpgatherdd
            | M::Vpgatherdq
            | M::Vpgatherqd
            | M::Vpgatherqq
            | M::Vgatherdps
            | M::Vgatherdpd
            | M::Vgatherqps
            | M::Vgatherqpd => return self.avx_gather(i, m).map(Some),
            _ => {}
        }
        if self.avx_moves(i, m)?
            || self.avx_fp(i, m)?
            || self.avx_fma(i, m)?
            || self.avx_f16c(i, m)?
            || self.avx_int(i, m)?
            || self.avx_cross_lane(i, m)?
            || self.avx_crypto(i, m)?
        {
            return Ok(Some(Flow::Next));
        }
        Err(unsupported(i, "VEX instruction"))
    }

    /// Register index and width (`false` = XMM 128-bit, `true` = YMM 256-bit).
    fn vec_reg(i: &Instruction, r: Register) -> Result<(usize, bool), Error> {
        if r.is_xmm() && r.number() < 16 {
            Ok((r.number(), false))
        } else if r.is_ymm() && r.number() < 16 {
            Ok((r.number(), true))
        } else {
            Err(unsupported(i, "vector register operand"))
        }
    }

    /// 32-byte-aligned (when `aligned`) memory address for 256-bit VEX ops.
    fn m256(&mut self, i: &Instruction, aligned: bool) -> Result<Value, Error> {
        let a = self.addr(i)?;
        if aligned {
            let m = self.konst(Ty::I64, 31);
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

    /// Read a 128-bit or 256-bit register or memory source as `(lo, Option<hi>)`.
    fn read_vec(
        &mut self,
        i: &Instruction,
        n: u32,
        is256: bool,
        aligned: bool,
    ) -> Result<(Value, Option<Value>), Error> {
        match i.op_kind(n) {
            OpKind::Register => {
                let (r, w) = Self::vec_reg(i, i.op_register(n))?;
                if w != is256 {
                    return Err(unsupported(i, "vector width mismatch"));
                }
                Ok((self.xmm_val(r), is256.then(|| self.ymm_hi_val(r))))
            }
            OpKind::Memory => {
                if !is256 {
                    let a = self.m128(i, aligned)?;
                    Ok((self.load(a, Ty::V128), None))
                } else {
                    let a = self.m256(i, aligned)?;
                    let lo = self.load(a, Ty::V128);
                    let k16 = self.konst(Ty::I64, 16);
                    let a_hi = self.bin(BinOp::Add, a, k16);
                    let hi = self.load(a_hi, Ty::V128);
                    Ok((lo, Some(hi)))
                }
            }
            _ => Err(unsupported(i, "vector operand kind")),
        }
    }

    /// Store 128-bit or 256-bit vector to `addr` (`Store256` ensures I3 atomicity).
    fn store_vec(&mut self, addr: Value, lo: Value, hi: Option<Value>) -> Value {
        match hi {
            None => self.store(addr, lo),
            Some(hi) => self.push(
                Op::Store256 {
                    addr,
                    lo,
                    hi,
                    ord: Ordering::Tso,
                },
                Ty::Unit,
            ),
        }
    }

    /// Commit a 128-bit (zeroing `ymm_hi[d]`) or 256-bit VEX result to register `d`.
    fn write_vec(&mut self, d: usize, lo: Value, hi: Option<Value>) {
        match hi {
            None => self.set_vex_xmm(d, lo),
            Some(hi) => self.set_ymm(d, lo, hi),
        }
    }

    /// Combine optional `DE` flags from two halves of a 256-bit FP op.
    fn combine_de(&mut self, a: Option<Value>, b: Option<Value>) -> Option<Value> {
        match (a, b) {
            (Some(x), Some(y)) => Some(self.bin(BinOp::Or, x, y)),
            (Some(x), None) | (None, Some(x)) => Some(x),
            (None, None) => None,
        }
    }

    /// Moves, loads, stores, masks, `vmaskmov*` / `vpmaskmov*`.
    fn avx_moves(&mut self, i: &Instruction, m: M) -> Result<bool, Error> {
        match m {
            M::Vmovaps
            | M::Vmovapd
            | M::Vmovdqa
            | M::Vmovups
            | M::Vmovupd
            | M::Vmovdqu
            | M::Vlddqu
            | M::Vmovntdqa => {
                let aligned = matches!(m, M::Vmovaps | M::Vmovapd | M::Vmovdqa | M::Vmovntdqa);
                if i.op0_kind() == OpKind::Register {
                    let (d, is256) = Self::vec_reg(i, i.op0_register())?;
                    let (lo, hi) = self.read_vec(i, 1, is256, aligned)?;
                    self.write_vec(d, lo, hi);
                } else {
                    let (s, is256) = Self::vec_reg(i, i.op1_register())?;
                    let a = if is256 {
                        self.m256(i, aligned)?
                    } else {
                        self.m128(i, aligned)?
                    };
                    let lo = self.xmm_val(s);
                    let hi = is256.then(|| self.ymm_hi_val(s));
                    self.store_vec(a, lo, hi);
                }
            }
            M::Vmovntps | M::Vmovntpd | M::Vmovntdq => {
                let (s, is256) = Self::vec_reg(i, i.op1_register())?;
                let a = if is256 {
                    self.m256(i, true)?
                } else {
                    self.m128(i, true)?
                };
                let lo = self.xmm_val(s);
                let hi = is256.then(|| self.ymm_hi_val(s));
                let st = self.store_vec(a, lo, hi);
                self.mark_nontemporal(st);
            }
            M::Vmovss | M::Vmovsd => {
                let (esz, ty) = if m == M::Vmovss {
                    (2, Ty::I32)
                } else {
                    (3, Ty::I64)
                };
                if i.op_count() == 3 {
                    let (d, _) = Self::vec_reg(i, i.op0_register())?;
                    let (s1, _) = Self::vec_reg(i, i.op1_register())?;
                    let (s2, _) = Self::vec_reg(i, i.op2_register())?;
                    let base = self.xmm_val(s1);
                    let x = self.xmm_val(s2);
                    let v = self.push(Op::VInsLow { base, v: x, esz }, Ty::V128);
                    self.set_vex_xmm(d, v);
                } else if i.op0_kind() == OpKind::Register {
                    let (d, _) = Self::vec_reg(i, i.op0_register())?;
                    let a = self.addr(i)?;
                    let x = self.load_fp(a, ty);
                    let v = self.push(Op::VFromInt(x), Ty::V128);
                    self.set_vex_xmm(d, v);
                } else {
                    let (s, _) = Self::vec_reg(i, i.op1_register())?;
                    let a = self.addr(i)?;
                    let x = self.xmm_val(s);
                    let v = self.push(Op::VToInt(x), ty);
                    self.store_fp(a, v);
                }
            }
            M::Vmovd | M::Vmovq => {
                let ty = match i.code() {
                    Code::VEX_Vmovd_xmm_rm32 | Code::VEX_Vmovd_rm32_xmm => Ty::I32,
                    Code::VEX_Vmovq_xmm_rm64
                    | Code::VEX_Vmovq_rm64_xmm
                    | Code::VEX_Vmovq_xmm_xmmm64
                    | Code::VEX_Vmovq_xmmm64_xmm => Ty::I64,
                    _ => return Err(unsupported(i, "VMOVD/VMOVQ form")),
                };
                let to_xmm = matches!(
                    i.code(),
                    Code::VEX_Vmovd_xmm_rm32
                        | Code::VEX_Vmovq_xmm_rm64
                        | Code::VEX_Vmovq_xmm_xmmm64
                ) || (i.code() == Code::VEX_Vmovq_xmmm64_xmm
                    && i.op0_kind() == OpKind::Register);
                if to_xmm {
                    let (d, _) = Self::vec_reg(i, i.op0_register())?;
                    let v = match i.op1_kind() {
                        OpKind::Register if i.op1_register().is_xmm() => {
                            let (s, _) = Self::vec_reg(i, i.op1_register())?;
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
                    self.set_vex_xmm(d, v);
                } else {
                    let (s, _) = Self::vec_reg(i, i.op1_register())?;
                    let x = self.xmm_val(s);
                    let v = self.push(Op::VToInt(x), ty);
                    if i.op0_kind() == OpKind::Memory {
                        let a = self.addr(i)?;
                        self.store_fp(a, v);
                    } else {
                        let d = self.loc(i, 0)?;
                        self.put(i, d, v)?;
                    }
                }
            }
            M::Vmovlps | M::Vmovlpd | M::Vmovhps | M::Vmovhpd => {
                let high = matches!(m, M::Vmovhps | M::Vmovhpd);
                let a = self.addr(i)?;
                if i.op0_kind() == OpKind::Register {
                    let (d, _) = Self::vec_reg(i, i.op0_register())?;
                    let (s1, _) = Self::vec_reg(i, i.op1_register())?;
                    let base = self.xmm_val(s1);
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
                    self.set_vex_xmm(d, r);
                } else {
                    let (s, _) = Self::vec_reg(i, i.op1_register())?;
                    let x = self.xmm_val(s);
                    let v = self.push(Op::VLaneToInt(x, high as u8), Ty::I64);
                    self.store_fp(a, v);
                }
            }
            M::Vmovlhps | M::Vmovhlps => {
                let (d, _) = Self::vec_reg(i, i.op0_register())?;
                let (s1, _) = Self::vec_reg(i, i.op1_register())?;
                let (s2, _) = Self::vec_reg(i, i.op2_register())?;
                let (base, v) = (self.xmm_val(s1), self.xmm_val(s2));
                let (di, si) = if m == M::Vmovhlps { (0, 1) } else { (1, 0) };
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
                self.set_vex_xmm(d, r);
            }
            M::Vmovshdup | M::Vmovsldup | M::Vmovddup => {
                let (d, is256) = Self::vec_reg(i, i.op0_register())?;
                let (esz, sel) = match m {
                    M::Vmovddup => (3, [0, 0, 0, 0, 0, 0, 0, 0]),
                    M::Vmovshdup => (2, [1, 1, 3, 3, 0, 0, 0, 0]),
                    _ => (2, [0, 0, 2, 2, 0, 0, 0, 0]),
                };
                if m == M::Vmovddup && !is256 {
                    // 128-bit VMOVDDUP reads only 8 bytes from memory.
                    let s = self.read_low(i, 1)?;
                    let v = self.push(
                        Op::VShuffle {
                            esz,
                            a: s,
                            b: s,
                            sel,
                        },
                        Ty::V128,
                    );
                    self.set_vex_xmm(d, v);
                } else {
                    let (lo, hi) = self.read_vec(i, 1, is256, false)?;
                    let r_lo = self.push(
                        Op::VShuffle {
                            esz,
                            a: lo,
                            b: lo,
                            sel,
                        },
                        Ty::V128,
                    );
                    let r_hi = hi.map(|h| {
                        self.push(
                            Op::VShuffle {
                                esz,
                                a: h,
                                b: h,
                                sel,
                            },
                            Ty::V128,
                        )
                    });
                    self.write_vec(d, r_lo, r_hi);
                }
            }
            M::Vmovmskps | M::Vmovmskpd | M::Vpmovmskb => {
                let (s, is256) = Self::vec_reg(i, i.op1_register())?;
                let esz = match m {
                    M::Vpmovmskb => 0,
                    M::Vmovmskps => 2,
                    _ => 3,
                };
                let lo = self.xmm_val(s);
                let mut r = self.push(Op::VMovMask { esz, a: lo }, Ty::I32);
                if is256 {
                    let hi = self.ymm_hi_val(s);
                    let rh = self.push(Op::VMovMask { esz, a: hi }, Ty::I32);
                    let sh = self.konst(Ty::I32, 16u64 >> esz);
                    let rh = self.bin(BinOp::Shl, rh, sh);
                    r = self.bin(BinOp::Or, r, rh);
                }
                let r = match i.op0_register().size() {
                    4 => r,
                    8 => self.cast(Cast::Zext, r, Ty::I64),
                    _ => return Err(unsupported(i, "destination")),
                };
                self.write_reg(i, i.op0_register(), r)?;
            }
            M::Vmaskmovps | M::Vmaskmovpd | M::Vpmaskmovd | M::Vpmaskmovq => {
                let esz = if matches!(m, M::Vmaskmovps | M::Vpmaskmovd) {
                    2
                } else {
                    3
                };
                let base_addr = self.addr(i)?;
                if i.op0_kind() == OpKind::Register {
                    let (d, is256) = Self::vec_reg(i, i.op0_register())?;
                    let (ms, _) = Self::vec_reg(i, i.op1_register())?;
                    let m_lo = self.xmm_val(ms);
                    let r_lo = self.maskmov_load_128(base_addr, m_lo, esz);
                    let r_hi = if is256 {
                        let k16 = self.konst(Ty::I64, 16);
                        let a_hi = self.bin(BinOp::Add, base_addr, k16);
                        let m_hi = self.ymm_hi_val(ms);
                        Some(self.maskmov_load_128(a_hi, m_hi, esz))
                    } else {
                        None
                    };
                    self.write_vec(d, r_lo, r_hi);
                } else {
                    let (ms, is256) = Self::vec_reg(i, i.op1_register())?;
                    let (ds, _) = Self::vec_reg(i, i.op2_register())?;
                    let m_lo = self.xmm_val(ms);
                    let d_lo = self.xmm_val(ds);
                    self.push(
                        Op::VMaskProbe {
                            addr: base_addr,
                            mask: m_lo,
                            esz,
                        },
                        Ty::Unit,
                    );
                    let hi_pair = if is256 {
                        let k16 = self.konst(Ty::I64, 16);
                        let a_hi = self.bin(BinOp::Add, base_addr, k16);
                        let m_hi = self.ymm_hi_val(ms);
                        let d_hi = self.ymm_hi_val(ds);
                        self.push(
                            Op::VMaskProbe {
                                addr: a_hi,
                                mask: m_hi,
                                esz,
                            },
                            Ty::Unit,
                        );
                        Some((a_hi, m_hi, d_hi))
                    } else {
                        None
                    };
                    self.push(
                        Op::VMaskStore {
                            addr: base_addr,
                            mask: m_lo,
                            data: d_lo,
                            esz,
                            ord: Ordering::Tso,
                        },
                        Ty::Unit,
                    );
                    if let Some((a_hi, m_hi, d_hi)) = hi_pair {
                        self.push(
                            Op::VMaskStore {
                                addr: a_hi,
                                mask: m_hi,
                                data: d_hi,
                                esz,
                                ord: Ordering::Tso,
                            },
                            Ty::Unit,
                        );
                    }
                }
            }
            _ => return Ok(false),
        }
        Ok(true)
    }

    fn maskmov_load_128(&mut self, base_addr: Value, mask: Value, esz: u8) -> Value {
        let ty = if esz == 2 { Ty::I32 } else { Ty::I64 };
        let nlanes = 16u8 >> esz;
        let lane_bytes = 1u64 << esz;
        let zero = self.konst(ty, 0);
        let sign_shift = self.konst(ty, ty.bits() as u64 - 1);
        let mut acc = self.vzero();
        for k in 0..nlanes {
            let ml = self.push(
                Op::VGetLane {
                    a: mask,
                    esz,
                    lane: k,
                },
                ty,
            );
            let sbit = self.bin(BinOp::Lshr, ml, sign_shift);
            let cond = self.push(Op::Icmp(IntCc::Ne, sbit, zero), Ty::B1);
            let addr = if k == 0 {
                base_addr
            } else {
                let off = self.konst(Ty::I64, k as u64 * lane_bytes);
                self.bin(BinOp::Add, base_addr, off)
            };
            let val = self.push(
                Op::CondLoad {
                    cond,
                    addr,
                    fallback: zero,
                    ord: Ordering::Tso,
                },
                ty,
            );
            acc = self.push(
                Op::VSetLane {
                    base: acc,
                    v: val,
                    esz,
                    lane: k,
                },
                Ty::V128,
            );
        }
        acc
    }

    /// Scalar and packed AVX floating-point arithmetic, compares, converts,
    /// rounding, dot product, horizontal add/sub, addsub, blends, shuffles, vtest*.
    fn avx_fp(&mut self, i: &Instruction, m: M) -> Result<bool, Error> {
        // Scalar 3-op binary arithmetic.
        let scalar_arith = match m {
            M::Vaddss => Some((FOp::Add, 2)),
            M::Vaddsd => Some((FOp::Add, 3)),
            M::Vsubss => Some((FOp::Sub, 2)),
            M::Vsubsd => Some((FOp::Sub, 3)),
            M::Vmulss => Some((FOp::Mul, 2)),
            M::Vmulsd => Some((FOp::Mul, 3)),
            M::Vdivss => Some((FOp::Div, 2)),
            M::Vdivsd => Some((FOp::Div, 3)),
            M::Vminss => Some((FOp::Min, 2)),
            M::Vminsd => Some((FOp::Min, 3)),
            M::Vmaxss => Some((FOp::Max, 2)),
            M::Vmaxsd => Some((FOp::Max, 3)),
            _ => None,
        };
        if let Some((op, esz)) = scalar_arith {
            let (d, _) = Self::vec_reg(i, i.op0_register())?;
            let (s1, _) = Self::vec_reg(i, i.op1_register())?;
            let a = self.xmm_val(s1);
            let b = self.read_scalar(i, 2, esz)?;
            let kind = if op == FOp::Div {
                Denorm::Div
            } else {
                Denorm::Two
            };
            let de = self.denorm(kind, esz, true, a, b);
            let r = self.push(
                Op::FBin {
                    op,
                    esz,
                    scalar: true,
                    a,
                    b,
                },
                Ty::V128,
            );
            self.check_xm(i, true, de);
            self.set_vex_xmm(d, r);
            return Ok(true);
        }

        // Packed 3-op binary arithmetic (128 & 256).
        let packed_arith = match m {
            M::Vaddps => Some((FOp::Add, 2)),
            M::Vaddpd => Some((FOp::Add, 3)),
            M::Vsubps => Some((FOp::Sub, 2)),
            M::Vsubpd => Some((FOp::Sub, 3)),
            M::Vmulps => Some((FOp::Mul, 2)),
            M::Vmulpd => Some((FOp::Mul, 3)),
            M::Vdivps => Some((FOp::Div, 2)),
            M::Vdivpd => Some((FOp::Div, 3)),
            M::Vminps => Some((FOp::Min, 2)),
            M::Vminpd => Some((FOp::Min, 3)),
            M::Vmaxps => Some((FOp::Max, 2)),
            M::Vmaxpd => Some((FOp::Max, 3)),
            _ => None,
        };
        if let Some((op, esz)) = packed_arith {
            let (d, is256) = Self::vec_reg(i, i.op0_register())?;
            let (s1, _) = Self::vec_reg(i, i.op1_register())?;
            let a_lo = self.xmm_val(s1);
            let a_hi = is256.then(|| self.ymm_hi_val(s1));
            let (b_lo, b_hi) = self.read_vec(i, 2, is256, false)?;
            let kind = if op == FOp::Div {
                Denorm::Div
            } else {
                Denorm::Two
            };
            let de_lo = self.denorm(kind, esz, false, a_lo, b_lo);
            let r_lo = self.push(
                Op::FBin {
                    op,
                    esz,
                    scalar: false,
                    a: a_lo,
                    b: b_lo,
                },
                Ty::V128,
            );
            let (r_hi, de_hi) = match (a_hi, b_hi) {
                (Some(ah), Some(bh)) => {
                    let dh = self.denorm(kind, esz, false, ah, bh);
                    let rh = self.push(
                        Op::FBin {
                            op,
                            esz,
                            scalar: false,
                            a: ah,
                            b: bh,
                        },
                        Ty::V128,
                    );
                    (Some(rh), dh)
                }
                _ => (None, None),
            };
            let de = self.combine_de(de_lo, de_hi);
            self.check_xm(i, false, de);
            self.write_vec(d, r_lo, r_hi);
            return Ok(true);
        }

        match m {
            M::Vsqrtss | M::Vsqrtsd => {
                let esz = if m == M::Vsqrtsd { 3 } else { 2 };
                let (d, _) = Self::vec_reg(i, i.op0_register())?;
                let (s1, _) = Self::vec_reg(i, i.op1_register())?;
                let base = self.xmm_val(s1);
                let src = self.read_scalar(i, 2, esz)?;
                let de = self.denorm(Denorm::Sqrt, esz, true, src, src);
                let r = self.push(
                    Op::FSqrt {
                        esz,
                        scalar: true,
                        base,
                        src,
                    },
                    Ty::V128,
                );
                self.check_xm(i, true, de);
                self.set_vex_xmm(d, r);
            }
            M::Vsqrtps | M::Vsqrtpd => {
                let esz = if m == M::Vsqrtpd { 3 } else { 2 };
                let (d, is256) = Self::vec_reg(i, i.op0_register())?;
                let (s_lo, s_hi) = self.read_vec(i, 1, is256, false)?;
                let de_lo = self.denorm(Denorm::Sqrt, esz, false, s_lo, s_lo);
                let r_lo = self.push(
                    Op::FSqrt {
                        esz,
                        scalar: false,
                        base: s_lo,
                        src: s_lo,
                    },
                    Ty::V128,
                );
                let (r_hi, de_hi) = match s_hi {
                    Some(sh) => {
                        let dh = self.denorm(Denorm::Sqrt, esz, false, sh, sh);
                        let rh = self.push(
                            Op::FSqrt {
                                esz,
                                scalar: false,
                                base: sh,
                                src: sh,
                            },
                            Ty::V128,
                        );
                        (Some(rh), dh)
                    }
                    None => (None, None),
                };
                let de = self.combine_de(de_lo, de_hi);
                self.check_xm(i, false, de);
                self.write_vec(d, r_lo, r_hi);
            }
            M::Vrcpss | M::Vrsqrtss => {
                let (d, _) = Self::vec_reg(i, i.op0_register())?;
                let (s1, _) = Self::vec_reg(i, i.op1_register())?;
                let base = self.xmm_val(s1);
                let src = self.read_scalar(i, 2, 2)?;
                let r = self.push(
                    Op::FRecip {
                        rsqrt: m == M::Vrsqrtss,
                        scalar: true,
                        base,
                        src,
                    },
                    Ty::V128,
                );
                self.set_vex_xmm(d, r);
            }
            M::Vrcpps | M::Vrsqrtps => {
                let rsqrt = m == M::Vrsqrtps;
                let (d, is256) = Self::vec_reg(i, i.op0_register())?;
                let (s_lo, s_hi) = self.read_vec(i, 1, is256, false)?;
                let r_lo = self.push(
                    Op::FRecip {
                        rsqrt,
                        scalar: false,
                        base: s_lo,
                        src: s_lo,
                    },
                    Ty::V128,
                );
                let r_hi = s_hi.map(|sh| {
                    self.push(
                        Op::FRecip {
                            rsqrt,
                            scalar: false,
                            base: sh,
                            src: sh,
                        },
                        Ty::V128,
                    )
                });
                self.write_vec(d, r_lo, r_hi);
            }
            M::Vcmpss | M::Vcmpsd => {
                let esz = if m == M::Vcmpsd { 3 } else { 2 };
                let (d, _) = Self::vec_reg(i, i.op0_register())?;
                let (s1, _) = Self::vec_reg(i, i.op1_register())?;
                let a = self.xmm_val(s1);
                let b = self.read_scalar(i, 2, esz)?;
                let de = self.denorm(Denorm::Two, esz, true, a, b);
                let r = self.push(
                    Op::FCmpMask {
                        pred: i.immediate8() & 31,
                        esz,
                        scalar: true,
                        a,
                        b,
                    },
                    Ty::V128,
                );
                self.check_xm(i, true, de);
                self.set_vex_xmm(d, r);
            }
            M::Vcmpps | M::Vcmppd => {
                let esz = if m == M::Vcmppd { 3 } else { 2 };
                let pred = i.immediate8() & 31;
                let (d, is256) = Self::vec_reg(i, i.op0_register())?;
                let (s1, _) = Self::vec_reg(i, i.op1_register())?;
                let a_lo = self.xmm_val(s1);
                let a_hi = is256.then(|| self.ymm_hi_val(s1));
                let (b_lo, b_hi) = self.read_vec(i, 2, is256, false)?;
                let de_lo = self.denorm(Denorm::Two, esz, false, a_lo, b_lo);
                let r_lo = self.push(
                    Op::FCmpMask {
                        pred,
                        esz,
                        scalar: false,
                        a: a_lo,
                        b: b_lo,
                    },
                    Ty::V128,
                );
                let (r_hi, de_hi) = match (a_hi, b_hi) {
                    (Some(ah), Some(bh)) => {
                        let dh = self.denorm(Denorm::Two, esz, false, ah, bh);
                        let rh = self.push(
                            Op::FCmpMask {
                                pred,
                                esz,
                                scalar: false,
                                a: ah,
                                b: bh,
                            },
                            Ty::V128,
                        );
                        (Some(rh), dh)
                    }
                    _ => (None, None),
                };
                let de = self.combine_de(de_lo, de_hi);
                self.check_xm(i, false, de);
                self.write_vec(d, r_lo, r_hi);
            }
            M::Vcomiss | M::Vcomisd | M::Vucomiss | M::Vucomisd => {
                let esz = if matches!(m, M::Vcomisd | M::Vucomisd) {
                    3
                } else {
                    2
                };
                let (a, _) = Self::vec_reg(i, i.op0_register())?;
                let a = self.xmm_val(a);
                let b = self.read_scalar(i, 1, esz)?;
                let de = self.denorm(Denorm::Two, esz, true, a, b);
                let f = self.flags_op(
                    FlagOp::FCmp {
                        esz,
                        signal: matches!(m, M::Vcomiss | M::Vcomisd),
                    },
                    a,
                    b,
                    a,
                );
                self.check_xm(i, true, de);
                self.flags = Some(f);
            }
            M::Vcvtss2sd | M::Vcvtsd2ss => {
                let from = if m == M::Vcvtsd2ss { 3 } else { 2 };
                let (d, _) = Self::vec_reg(i, i.op0_register())?;
                let (s1, _) = Self::vec_reg(i, i.op1_register())?;
                let base = self.xmm_val(s1);
                let src = self.read_scalar(i, 2, from)?;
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
                self.set_vex_xmm(d, r);
            }
            M::Vcvtsi2ss | M::Vcvtsi2sd => {
                let esz = if m == M::Vcvtsi2sd { 3 } else { 2 };
                let (d, _) = Self::vec_reg(i, i.op0_register())?;
                let (s1, _) = Self::vec_reg(i, i.op1_register())?;
                let base = self.xmm_val(s1);
                let ty = match i.code() {
                    Code::VEX_Vcvtsi2ss_xmm_xmm_rm32 | Code::VEX_Vcvtsi2sd_xmm_xmm_rm32 => Ty::I32,
                    Code::VEX_Vcvtsi2ss_xmm_xmm_rm64 | Code::VEX_Vcvtsi2sd_xmm_xmm_rm64 => Ty::I64,
                    _ => return Err(unsupported(i, "VCVTSI2SS/SD form")),
                };
                let x = self.read(i, 2, ty)?;
                let r = self.push(Op::FFromInt { esz, base, v: x }, Ty::V128);
                self.check_xm(i, true, None);
                self.set_vex_xmm(d, r);
            }
            M::Vcvtss2si | M::Vcvttss2si | M::Vcvtsd2si | M::Vcvttsd2si => {
                let esz = if matches!(m, M::Vcvtsd2si | M::Vcvttsd2si) {
                    3
                } else {
                    2
                };
                let ty = Ty::from_bytes(i.op0_register().size())
                    .filter(|t| matches!(t, Ty::I32 | Ty::I64))
                    .ok_or_else(|| unsupported(i, "destination"))?;
                let x = self.read_scalar(i, 1, esz)?;
                let r = self.push(
                    Op::FToInt {
                        esz,
                        trunc: matches!(m, M::Vcvttss2si | M::Vcvttsd2si),
                        v: x,
                    },
                    ty,
                );
                self.check_xm(i, true, None);
                self.write_reg(i, i.op0_register(), r)?;
            }
            M::Vcvtdq2ps | M::Vcvtps2dq | M::Vcvttps2dq => {
                let kind = match m {
                    M::Vcvtdq2ps => CvtV::DqToPs,
                    M::Vcvtps2dq => CvtV::PsToDq { trunc: false },
                    _ => CvtV::PsToDq { trunc: true },
                };
                let (d, is256) = Self::vec_reg(i, i.op0_register())?;
                let (s_lo, s_hi) = self.read_vec(i, 1, is256, false)?;
                let r_lo = self.push(Op::FCvtV { kind, a: s_lo }, Ty::V128);
                let r_hi = s_hi.map(|sh| self.push(Op::FCvtV { kind, a: sh }, Ty::V128));
                self.check_xm(i, false, None);
                self.write_vec(d, r_lo, r_hi);
            }
            M::Vcvtdq2pd | M::Vcvtps2pd => {
                let kind = if m == M::Vcvtdq2pd {
                    CvtV::DqToPd
                } else {
                    CvtV::PsToPd
                };
                let (d, is256) = Self::vec_reg(i, i.op0_register())?;
                if !is256 {
                    let src = self.read_scalar(i, 1, 3)?;
                    let de = if kind == CvtV::PsToPd {
                        let lo = self.push(Op::VZext64(src), Ty::V128);
                        self.denorm(Denorm::One, 2, false, lo, lo)
                    } else {
                        None
                    };
                    let r = self.push(Op::FCvtV { kind, a: src }, Ty::V128);
                    self.check_xm(i, false, de);
                    self.set_vex_xmm(d, r);
                } else {
                    let src = self.read_x(i, 1, false)?;
                    let de = if kind == CvtV::PsToPd {
                        self.denorm(Denorm::One, 2, false, src, src)
                    } else {
                        None
                    };
                    let r_lo = self.push(Op::FCvtV { kind, a: src }, Ty::V128);
                    let src_hi = self.push(
                        Op::VShuffle {
                            esz: 3,
                            a: src,
                            b: src,
                            sel: [1, 1, 0, 0, 0, 0, 0, 0],
                        },
                        Ty::V128,
                    );
                    let r_hi = self.push(Op::FCvtV { kind, a: src_hi }, Ty::V128);
                    self.check_xm(i, false, de);
                    self.set_ymm(d, r_lo, r_hi);
                }
            }
            M::Vcvtpd2dq | M::Vcvttpd2dq | M::Vcvtpd2ps => {
                let kind = match m {
                    M::Vcvtpd2dq => CvtV::PdToDq { trunc: false },
                    M::Vcvttpd2dq => CvtV::PdToDq { trunc: true },
                    _ => CvtV::PdToPs,
                };
                let (d, _) = Self::vec_reg(i, i.op0_register())?;
                let src256 = match i.op1_kind() {
                    OpKind::Register => i.op1_register().is_ymm(),
                    OpKind::Memory => i.memory_size().size() == 32,
                    _ => return Err(unsupported(i, "VCVTPD2* source")),
                };
                let (s_lo, s_hi) = self.read_vec(i, 1, src256, false)?;
                let de_lo = if kind == CvtV::PdToPs {
                    self.denorm(Denorm::One, 3, false, s_lo, s_lo)
                } else {
                    None
                };
                let r_lo = self.push(Op::FCvtV { kind, a: s_lo }, Ty::V128);
                let (r, de) = match s_hi {
                    Some(sh) => {
                        let de_hi = if kind == CvtV::PdToPs {
                            self.denorm(Denorm::One, 3, false, sh, sh)
                        } else {
                            None
                        };
                        let r_hi = self.push(Op::FCvtV { kind, a: sh }, Ty::V128);
                        let packed = self.push(Op::VBin(VOp::UnpackLo(3), r_lo, r_hi), Ty::V128);
                        (packed, self.combine_de(de_lo, de_hi))
                    }
                    None => (r_lo, de_lo),
                };
                self.check_xm(i, false, de);
                self.set_vex_xmm(d, r);
            }
            M::Vroundss | M::Vroundsd => {
                let esz = if m == M::Vroundsd { 3 } else { 2 };
                let (d, _) = Self::vec_reg(i, i.op0_register())?;
                let (s1, _) = Self::vec_reg(i, i.op1_register())?;
                let base = self.xmm_val(s1);
                let src = self.read_scalar(i, 2, esz)?;
                let r = self.push(
                    Op::FRound {
                        esz,
                        scalar: true,
                        imm: i.immediate8() & 15,
                        base,
                        src,
                    },
                    Ty::V128,
                );
                self.check_xm(i, true, None);
                self.set_vex_xmm(d, r);
            }
            M::Vroundps | M::Vroundpd => {
                let esz = if m == M::Vroundpd { 3 } else { 2 };
                let imm = i.immediate8() & 15;
                let (d, is256) = Self::vec_reg(i, i.op0_register())?;
                let (s_lo, s_hi) = self.read_vec(i, 1, is256, false)?;
                let r_lo = self.push(
                    Op::FRound {
                        esz,
                        scalar: false,
                        imm,
                        base: s_lo,
                        src: s_lo,
                    },
                    Ty::V128,
                );
                let r_hi = s_hi.map(|sh| {
                    self.push(
                        Op::FRound {
                            esz,
                            scalar: false,
                            imm,
                            base: sh,
                            src: sh,
                        },
                        Ty::V128,
                    )
                });
                self.check_xm(i, false, None);
                self.write_vec(d, r_lo, r_hi);
            }
            M::Vdpps | M::Vdppd => {
                let esz = if m == M::Vdpps { 2 } else { 3 };
                let imm = i.immediate8();
                let (d, is256) = Self::vec_reg(i, i.op0_register())?;
                let (s1, _) = Self::vec_reg(i, i.op1_register())?;
                let a_lo = self.xmm_val(s1);
                let a_hi = is256.then(|| self.ymm_hi_val(s1));
                let (b_lo, b_hi) = self.read_vec(i, 2, is256, false)?;
                let r_lo = self.avx_dot_128(i, esz, a_lo, b_lo, imm);
                let r_hi = match (a_hi, b_hi) {
                    (Some(ah), Some(bh)) => Some(self.avx_dot_128(i, esz, ah, bh, imm)),
                    _ => None,
                };
                self.write_vec(d, r_lo, r_hi);
            }
            M::Vhaddps | M::Vhaddpd | M::Vhsubps | M::Vhsubpd => {
                let esz = if matches!(m, M::Vhaddpd | M::Vhsubpd) {
                    3
                } else {
                    2
                };
                let op = if matches!(m, M::Vhaddps | M::Vhaddpd) {
                    FOp::Add
                } else {
                    FOp::Sub
                };
                let (d, is256) = Self::vec_reg(i, i.op0_register())?;
                let (s1, _) = Self::vec_reg(i, i.op1_register())?;
                let a_lo = self.xmm_val(s1);
                let a_hi = is256.then(|| self.ymm_hi_val(s1));
                let (b_lo, b_hi) = self.read_vec(i, 2, is256, false)?;
                let (r_lo, de_lo) = self.avx_haddsub_128(op, esz, a_lo, b_lo);
                let (r_hi, de_hi) = match (a_hi, b_hi) {
                    (Some(ah), Some(bh)) => {
                        let (rh, dh) = self.avx_haddsub_128(op, esz, ah, bh);
                        (Some(rh), dh)
                    }
                    _ => (None, None),
                };
                let de = self.combine_de(de_lo, de_hi);
                self.check_xm(i, false, de);
                self.write_vec(d, r_lo, r_hi);
            }
            M::Vaddsubps | M::Vaddsubpd => {
                let esz = if m == M::Vaddsubpd { 3 } else { 2 };
                let (d, is256) = Self::vec_reg(i, i.op0_register())?;
                let (s1, _) = Self::vec_reg(i, i.op1_register())?;
                let a_lo = self.xmm_val(s1);
                let a_hi = is256.then(|| self.ymm_hi_val(s1));
                let (b_lo, b_hi) = self.read_vec(i, 2, is256, false)?;
                let (r_lo, de_lo) = self.avx_addsub_128(esz, a_lo, b_lo);
                let (r_hi, de_hi) = match (a_hi, b_hi) {
                    (Some(ah), Some(bh)) => {
                        let (rh, dh) = self.avx_addsub_128(esz, ah, bh);
                        (Some(rh), dh)
                    }
                    _ => (None, None),
                };
                let de = self.combine_de(de_lo, de_hi);
                self.check_xm(i, false, de);
                self.write_vec(d, r_lo, r_hi);
            }
            M::Vandps
            | M::Vandpd
            | M::Vandnps
            | M::Vandnpd
            | M::Vorps
            | M::Vorpd
            | M::Vxorps
            | M::Vxorpd
            | M::Vunpcklps
            | M::Vunpcklpd
            | M::Vunpckhps
            | M::Vunpckhpd => {
                let op = match m {
                    M::Vandps | M::Vandpd => VOp::And,
                    M::Vandnps | M::Vandnpd => VOp::AndNot,
                    M::Vorps | M::Vorpd => VOp::Or,
                    M::Vxorps | M::Vxorpd => VOp::Xor,
                    M::Vunpcklps => VOp::UnpackLo(2),
                    M::Vunpcklpd => VOp::UnpackLo(3),
                    M::Vunpckhps => VOp::UnpackHi(2),
                    _ => VOp::UnpackHi(3),
                };
                self.avx_vbin_3op(i, op)?;
            }
            M::Vshufps | M::Vshufpd => {
                let (d, is256) = Self::vec_reg(i, i.op0_register())?;
                let (s1, _) = Self::vec_reg(i, i.op1_register())?;
                let a_lo = self.xmm_val(s1);
                let a_hi = is256.then(|| self.ymm_hi_val(s1));
                let (b_lo, b_hi) = self.read_vec(i, 2, is256, false)?;
                let k = i.immediate8();
                let (esz, sel_lo, sel_hi) = if m == M::Vshufps {
                    let f = |n: u8| (k >> (2 * n)) & 3;
                    let s = [f(0), f(1), 4 + f(2), 4 + f(3), 0, 0, 0, 0];
                    (2, s, s)
                } else {
                    (
                        3,
                        [k & 1, 2 + ((k >> 1) & 1), 0, 0, 0, 0, 0, 0],
                        [(k >> 2) & 1, 2 + ((k >> 3) & 1), 0, 0, 0, 0, 0, 0],
                    )
                };
                let r_lo = self.push(
                    Op::VShuffle {
                        esz,
                        a: a_lo,
                        b: b_lo,
                        sel: sel_lo,
                    },
                    Ty::V128,
                );
                let r_hi = match (a_hi, b_hi) {
                    (Some(ah), Some(bh)) => Some(self.push(
                        Op::VShuffle {
                            esz,
                            a: ah,
                            b: bh,
                            sel: sel_hi,
                        },
                        Ty::V128,
                    )),
                    _ => None,
                };
                self.write_vec(d, r_lo, r_hi);
            }
            M::Vblendps | M::Vblendpd => {
                let (esz, n) = if m == M::Vblendps { (2, 4) } else { (3, 2) };
                let (d, is256) = Self::vec_reg(i, i.op0_register())?;
                let (s1, _) = Self::vec_reg(i, i.op1_register())?;
                let a_lo = self.xmm_val(s1);
                let a_hi = is256.then(|| self.ymm_hi_val(s1));
                let (b_lo, b_hi) = self.read_vec(i, 2, is256, false)?;
                let k = i.immediate8();
                let mk_sel = |bits: u8| -> [u8; 8] {
                    let mut sel = [0u8; 8];
                    for (l, s) in sel.iter_mut().enumerate().take(n) {
                        *s = if bits >> l & 1 != 0 {
                            (n + l) as u8
                        } else {
                            l as u8
                        };
                    }
                    sel
                };
                let r_lo = self.push(
                    Op::VShuffle {
                        esz,
                        a: a_lo,
                        b: b_lo,
                        sel: mk_sel(k),
                    },
                    Ty::V128,
                );
                let r_hi = match (a_hi, b_hi) {
                    (Some(ah), Some(bh)) => Some(self.push(
                        Op::VShuffle {
                            esz,
                            a: ah,
                            b: bh,
                            sel: mk_sel(k >> n),
                        },
                        Ty::V128,
                    )),
                    _ => None,
                };
                self.write_vec(d, r_lo, r_hi);
            }
            M::Vblendvps | M::Vblendvpd => {
                let esz = if m == M::Vblendvps { 2 } else { 3 };
                self.avx_blendv(i, esz)?;
            }
            M::Vtestps | M::Vtestpd => {
                // ZF = sign_bits(a & b) == 0, CF = sign_bits(!a & b) == 0.
                let esz = if m == M::Vtestps { 2 } else { 3 };
                let (s0, is256) = Self::vec_reg(i, i.op0_register())?;
                let a_lo = self.xmm_val(s0);
                let a_hi = is256.then(|| self.ymm_hi_val(s0));
                let (b_lo, b_hi) = self.read_vec(i, 1, is256, false)?;
                let and_lo = self.push(Op::VBin(VOp::And, a_lo, b_lo), Ty::V128);
                let andn_lo = self.push(Op::VBin(VOp::AndNot, a_lo, b_lo), Ty::V128);
                let mut zm = self.push(Op::VMovMask { esz, a: and_lo }, Ty::I32);
                let mut cm = self.push(Op::VMovMask { esz, a: andn_lo }, Ty::I32);
                if let (Some(ah), Some(bh)) = (a_hi, b_hi) {
                    let and_hi = self.push(Op::VBin(VOp::And, ah, bh), Ty::V128);
                    let andn_hi = self.push(Op::VBin(VOp::AndNot, ah, bh), Ty::V128);
                    let zm_h = self.push(Op::VMovMask { esz, a: and_hi }, Ty::I32);
                    let cm_h = self.push(Op::VMovMask { esz, a: andn_hi }, Ty::I32);
                    zm = self.bin(BinOp::Or, zm, zm_h);
                    cm = self.bin(BinOp::Or, cm, cm_h);
                }
                let zero = self.konst(Ty::I32, 0);
                let zf = self.push(Op::Icmp(IntCc::Eq, zm, zero), Ty::B1);
                let cf = self.push(Op::Icmp(IntCc::Eq, cm, zero), Ty::B1);
                let zf = self.cast(Cast::Zext, zf, Ty::I64);
                let cf = self.cast(Cast::Zext, cf, Ty::I64);
                let six = self.konst(Ty::I64, 6);
                let zf = self.bin(BinOp::Shl, zf, six);
                let bits = self.bin(BinOp::Or, zf, cf);
                self.flags = Some(self.flags_op(FlagOp::Raw, bits, bits, bits));
            }
            _ => return Ok(false),
        }
        Ok(true)
    }

    pub(super) fn avx_dot_128(
        &mut self,
        i: &Instruction,
        esz: u8,
        a: Value,
        b: Value,
        imm: u8,
    ) -> Value {
        let n = 16u8 >> esz;
        let all_mask = (1u8 << n) - 1;
        let in_mask = (imm >> 4) & all_mask;
        let out_mask = imm & all_mask;
        let shuf = |t: &mut Self, x: Value, y: Value, sel: [u8; 8]| {
            t.push(
                Op::VShuffle {
                    esz,
                    a: x,
                    b: y,
                    sel,
                },
                Ty::V128,
            )
        };
        let pick = |bits: u8| -> [u8; 8] {
            let mut sel = [0u8; 8];
            for (k, s) in sel.iter_mut().enumerate().take(n as usize) {
                *s = if bits >> k & 1 == 1 { k as u8 } else { n };
            }
            sel
        };
        let zero = if in_mask != all_mask || out_mask != all_mask {
            Some(self.vzero())
        } else {
            None
        };
        let (am, bm) = if in_mask == all_mask {
            (a, b)
        } else {
            let z = zero.unwrap();
            let sel_in = pick(in_mask);
            let am = shuf(self, a, z, sel_in);
            let bm = if a == b { am } else { shuf(self, b, z, sel_in) };
            (am, bm)
        };
        let fbin = |t: &mut Self, op: FOp, scalar: bool, x: Value, y: Value| {
            let de = if op == FOp::Addp {
                t.denorm_addp(esz, x, y)
            } else {
                t.denorm(Denorm::Two, esz, scalar, x, y)
            };
            let r = t.push(
                Op::FBin {
                    op,
                    esz,
                    scalar,
                    a: x,
                    b: y,
                },
                Ty::V128,
            );
            t.check_xm(i, scalar, de);
            r
        };
        let p = fbin(self, FOp::Mul, false, am, bm);
        if esz == 2 {
            if out_mask == all_mask {
                // `faddp(p, p)` -> [p0+p1, p2+p3, p0+p1, p2+p3]; second `faddp` broadcasts
                // `(p0+p1)+(p2+p3)` to all 4 lanes in exact SDM order (no output shuffle).
                let p1 = fbin(self, FOp::Addp, false, p, p);
                return fbin(self, FOp::Addp, false, p1, p1);
            }
            let z = zero.unwrap();
            let p1 = fbin(self, FOp::Addp, false, p, z);
            if out_mask == 1 {
                // Lane 0 is `(p0+p1)+(p2+p3)`; lanes 1..3 are `+0.0 + +0.0 = +0.0`.
                return fbin(self, FOp::Addp, false, p1, z);
            }
            let s = fbin(self, FOp::Addp, false, p1, z);
            let mut sel_out = [0u8; 8];
            for (k, o) in sel_out.iter_mut().enumerate().take(4) {
                *o = if out_mask >> k & 1 == 1 { 0 } else { 4 };
            }
            shuf(self, s, z, sel_out)
        } else {
            if out_mask == all_mask {
                return fbin(self, FOp::Addp, false, p, p);
            }
            let z = zero.unwrap();
            if out_mask == 1 {
                return fbin(self, FOp::Addp, false, p, z);
            }
            let s = fbin(self, FOp::Addp, false, p, z);
            let mut sel_out = [0u8; 8];
            for (k, o) in sel_out.iter_mut().enumerate().take(2) {
                *o = if out_mask >> k & 1 == 1 { 0 } else { 2 };
            }
            shuf(self, s, z, sel_out)
        }
    }

    pub(super) fn denorm_addp(&mut self, esz: u8, a: Value, b: Value) -> Option<Value> {
        if !self.denormal_flag {
            return None;
        }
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
        self.denorm(Denorm::Two, esz, false, x, y)
    }

    fn avx_haddsub_128(&mut self, op: FOp, esz: u8, a: Value, b: Value) -> (Value, Option<Value>) {
        if op == FOp::Add {
            let de = self.denorm_addp(esz, a, b);
            let v = self.push(
                Op::FBin {
                    op: FOp::Addp,
                    esz,
                    scalar: false,
                    a,
                    b,
                },
                Ty::V128,
            );
            return (v, de);
        }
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
        let r = self.push(
            Op::FBin {
                op,
                esz,
                scalar: false,
                a: x,
                b: y,
            },
            Ty::V128,
        );
        (r, de)
    }

    /// VADDSUBPS/PD on one 128-bit lane: even lanes `a - b`, odd lanes `a + b`,
    /// preserving exact NaN sign bits and FP flags. Using `(x, x)` with `Uzp1`/`Uzp2`
    /// duplicates the active lanes into the discarded upper half (identical sticky FP
    /// exceptions), replacing 4 `tbl`/`ins` shuffles with 4 single-cycle `uzp1`/`uzp2`.
    pub(super) fn avx_addsub_128(&mut self, esz: u8, a: Value, b: Value) -> (Value, Option<Value>) {
        let (ev_sel, od_sel) = if esz == 2 {
            ([0, 2, 4, 6, 0, 0, 0, 0], [1, 3, 5, 7, 0, 0, 0, 0])
        } else {
            ([0, 2, 0, 0, 0, 0, 0, 0], [1, 3, 0, 0, 0, 0, 0, 0])
        };
        let a_ev = self.push(
            Op::VShuffle {
                esz,
                a,
                b: a,
                sel: ev_sel,
            },
            Ty::V128,
        );
        let b_ev = self.push(
            Op::VShuffle {
                esz,
                a: b,
                b,
                sel: ev_sel,
            },
            Ty::V128,
        );
        let a_od = self.push(
            Op::VShuffle {
                esz,
                a,
                b: a,
                sel: od_sel,
            },
            Ty::V128,
        );
        let b_od = self.push(
            Op::VShuffle {
                esz,
                a: b,
                b,
                sel: od_sel,
            },
            Ty::V128,
        );
        let de = self.denorm(Denorm::Two, esz, false, a, b);
        let sub_ev = self.push(
            Op::FBin {
                op: FOp::Sub,
                esz,
                scalar: false,
                a: a_ev,
                b: b_ev,
            },
            Ty::V128,
        );
        let add_od = self.push(
            Op::FBin {
                op: FOp::Add,
                esz,
                scalar: false,
                a: a_od,
                b: b_od,
            },
            Ty::V128,
        );
        let r = self.push(Op::VBin(VOp::UnpackLo(esz), sub_ev, add_od), Ty::V128);
        (r, de)
    }

    /// All 54 FMA3 mnemonics (`{132, 213, 231}` × `{fmadd, fmsub, fnmadd, fnmsub}`
    /// × `{ps, pd, ss, sd}` + `{fmaddsub, fmsubadd}` × `{ps, pd}`).
    fn avx_fma(&mut self, i: &Instruction, m: M) -> Result<bool, Error> {
        // Order: 0 = 132 (op0*op2 ± op1), 1 = 213 (op1*op0 ± op2), 2 = 231 (op1*op2 ± op0).
        let (op, order, esz, scalar) = match m {
            M::Vfmadd132ps => (FmaOp::Madd, 0, 2, false),
            M::Vfmadd213ps => (FmaOp::Madd, 1, 2, false),
            M::Vfmadd231ps => (FmaOp::Madd, 2, 2, false),
            M::Vfmadd132pd => (FmaOp::Madd, 0, 3, false),
            M::Vfmadd213pd => (FmaOp::Madd, 1, 3, false),
            M::Vfmadd231pd => (FmaOp::Madd, 2, 3, false),
            M::Vfmadd132ss => (FmaOp::Madd, 0, 2, true),
            M::Vfmadd213ss => (FmaOp::Madd, 1, 2, true),
            M::Vfmadd231ss => (FmaOp::Madd, 2, 2, true),
            M::Vfmadd132sd => (FmaOp::Madd, 0, 3, true),
            M::Vfmadd213sd => (FmaOp::Madd, 1, 3, true),
            M::Vfmadd231sd => (FmaOp::Madd, 2, 3, true),

            M::Vfmsub132ps => (FmaOp::Msub, 0, 2, false),
            M::Vfmsub213ps => (FmaOp::Msub, 1, 2, false),
            M::Vfmsub231ps => (FmaOp::Msub, 2, 2, false),
            M::Vfmsub132pd => (FmaOp::Msub, 0, 3, false),
            M::Vfmsub213pd => (FmaOp::Msub, 1, 3, false),
            M::Vfmsub231pd => (FmaOp::Msub, 2, 3, false),
            M::Vfmsub132ss => (FmaOp::Msub, 0, 2, true),
            M::Vfmsub213ss => (FmaOp::Msub, 1, 2, true),
            M::Vfmsub231ss => (FmaOp::Msub, 2, 2, true),
            M::Vfmsub132sd => (FmaOp::Msub, 0, 3, true),
            M::Vfmsub213sd => (FmaOp::Msub, 1, 3, true),
            M::Vfmsub231sd => (FmaOp::Msub, 2, 3, true),

            M::Vfnmadd132ps => (FmaOp::Nmadd, 0, 2, false),
            M::Vfnmadd213ps => (FmaOp::Nmadd, 1, 2, false),
            M::Vfnmadd231ps => (FmaOp::Nmadd, 2, 2, false),
            M::Vfnmadd132pd => (FmaOp::Nmadd, 0, 3, false),
            M::Vfnmadd213pd => (FmaOp::Nmadd, 1, 3, false),
            M::Vfnmadd231pd => (FmaOp::Nmadd, 2, 3, false),
            M::Vfnmadd132ss => (FmaOp::Nmadd, 0, 2, true),
            M::Vfnmadd213ss => (FmaOp::Nmadd, 1, 2, true),
            M::Vfnmadd231ss => (FmaOp::Nmadd, 2, 2, true),
            M::Vfnmadd132sd => (FmaOp::Nmadd, 0, 3, true),
            M::Vfnmadd213sd => (FmaOp::Nmadd, 1, 3, true),
            M::Vfnmadd231sd => (FmaOp::Nmadd, 2, 3, true),

            M::Vfnmsub132ps => (FmaOp::Nmsub, 0, 2, false),
            M::Vfnmsub213ps => (FmaOp::Nmsub, 1, 2, false),
            M::Vfnmsub231ps => (FmaOp::Nmsub, 2, 2, false),
            M::Vfnmsub132pd => (FmaOp::Nmsub, 0, 3, false),
            M::Vfnmsub213pd => (FmaOp::Nmsub, 1, 3, false),
            M::Vfnmsub231pd => (FmaOp::Nmsub, 2, 3, false),
            M::Vfnmsub132ss => (FmaOp::Nmsub, 0, 2, true),
            M::Vfnmsub213ss => (FmaOp::Nmsub, 1, 2, true),
            M::Vfnmsub231ss => (FmaOp::Nmsub, 2, 2, true),
            M::Vfnmsub132sd => (FmaOp::Nmsub, 0, 3, true),
            M::Vfnmsub213sd => (FmaOp::Nmsub, 1, 3, true),
            M::Vfnmsub231sd => (FmaOp::Nmsub, 2, 3, true),

            M::Vfmaddsub132ps => (FmaOp::MaddSub, 0, 2, false),
            M::Vfmaddsub213ps => (FmaOp::MaddSub, 1, 2, false),
            M::Vfmaddsub231ps => (FmaOp::MaddSub, 2, 2, false),
            M::Vfmaddsub132pd => (FmaOp::MaddSub, 0, 3, false),
            M::Vfmaddsub213pd => (FmaOp::MaddSub, 1, 3, false),
            M::Vfmaddsub231pd => (FmaOp::MaddSub, 2, 3, false),

            M::Vfmsubadd132ps => (FmaOp::MsubAdd, 0, 2, false),
            M::Vfmsubadd213ps => (FmaOp::MsubAdd, 1, 2, false),
            M::Vfmsubadd231ps => (FmaOp::MsubAdd, 2, 2, false),
            M::Vfmsubadd132pd => (FmaOp::MsubAdd, 0, 3, false),
            M::Vfmsubadd213pd => (FmaOp::MsubAdd, 1, 3, false),
            M::Vfmsubadd231pd => (FmaOp::MsubAdd, 2, 3, false),
            _ => return Ok(false),
        };
        let pick_xyz = |a: Value, b: Value, c: Value| match order {
            0 => (a, c, b), // 132: op0 * op2 ± op1
            1 => (b, a, c), // 213: op1 * op0 ± op2
            _ => (b, c, a), // 231: op1 * op2 ± op0
        };
        if scalar {
            let (d, _) = Self::vec_reg(i, i.op0_register())?;
            let (s1, _) = Self::vec_reg(i, i.op1_register())?;
            let a = self.xmm_val(d);
            let b = self.xmm_val(s1);
            let c = self.read_scalar(i, 2, esz)?;
            let (x, y, z) = pick_xyz(a, b, c);
            let de = self.denorm3(op, esz, true, x, y, z);
            let r = self.push(
                Op::FFma {
                    op,
                    esz,
                    scalar: true,
                    base: a,
                    x,
                    y,
                    z,
                },
                Ty::V128,
            );
            self.check_xm(i, true, de);
            self.set_vex_xmm(d, r);
        } else {
            let (d, is256) = Self::vec_reg(i, i.op0_register())?;
            let (s1, _) = Self::vec_reg(i, i.op1_register())?;
            let a_lo = self.xmm_val(d);
            let a_hi = is256.then(|| self.ymm_hi_val(d));
            let b_lo = self.xmm_val(s1);
            let b_hi = is256.then(|| self.ymm_hi_val(s1));
            let (c_lo, c_hi) = self.read_vec(i, 2, is256, false)?;
            let (x_lo, y_lo, z_lo) = pick_xyz(a_lo, b_lo, c_lo);
            let de_lo = self.denorm3(op, esz, false, x_lo, y_lo, z_lo);
            let r_lo = self.push(
                Op::FFma {
                    op,
                    esz,
                    scalar: false,
                    base: a_lo,
                    x: x_lo,
                    y: y_lo,
                    z: z_lo,
                },
                Ty::V128,
            );
            let (r_hi, de_hi) = match (a_hi, b_hi, c_hi) {
                (Some(ah), Some(bh), Some(ch)) => {
                    let (xh, yh, zh) = pick_xyz(ah, bh, ch);
                    let dh = self.denorm3(op, esz, false, xh, yh, zh);
                    let rh = self.push(
                        Op::FFma {
                            op,
                            esz,
                            scalar: false,
                            base: ah,
                            x: xh,
                            y: yh,
                            z: zh,
                        },
                        Ty::V128,
                    );
                    (Some(rh), dh)
                }
                _ => (None, None),
            };
            let de = self.combine_de(de_lo, de_hi);
            self.check_xm(i, false, de);
            self.write_vec(d, r_lo, r_hi);
        }
        Ok(true)
    }

    /// F16C: `vcvtph2ps` and `vcvtps2ph` (128 & 256).
    fn avx_f16c(&mut self, i: &Instruction, m: M) -> Result<bool, Error> {
        match m {
            M::Vcvtph2ps => {
                let (d, is256) = Self::vec_reg(i, i.op0_register())?;
                if !is256 {
                    let src = self.read_low(i, 1)?;
                    let r = self.push(
                        Op::FCvtV {
                            kind: CvtV::PhToPsLo,
                            a: src,
                        },
                        Ty::V128,
                    );
                    self.check_xm(i, false, None);
                    self.set_vex_xmm(d, r);
                } else {
                    let src = self.read_x(i, 1, false)?;
                    let r_lo = self.push(
                        Op::FCvtV {
                            kind: CvtV::PhToPsLo,
                            a: src,
                        },
                        Ty::V128,
                    );
                    let r_hi = self.push(
                        Op::FCvtV {
                            kind: CvtV::PhToPsHi,
                            a: src,
                        },
                        Ty::V128,
                    );
                    self.check_xm(i, false, None);
                    self.set_ymm(d, r_lo, r_hi);
                }
            }
            M::Vcvtps2ph => {
                let (s, is256) = Self::vec_reg(i, i.op1_register())?;
                let lo = self.xmm_val(s);
                let hi = is256.then(|| self.ymm_hi_val(s));
                let imm = i.immediate8();
                let de_lo = self.denorm(Denorm::One, 2, false, lo, lo);
                let de_hi = hi.and_then(|h| self.denorm(Denorm::One, 2, false, h, h));
                let de = self.combine_de(de_lo, de_hi);
                let r = self.push(Op::FCvtPsToPh { imm, lo, hi }, Ty::V128);
                self.check_xm(i, false, de);
                if i.op0_kind() == OpKind::Register {
                    let (d, _) = Self::vec_reg(i, i.op0_register())?;
                    self.set_vex_xmm(d, r);
                } else {
                    let a = self.addr(i)?;
                    if !is256 {
                        let v64 = self.push(Op::VToInt(r), Ty::I64);
                        self.store_fp(a, v64);
                    } else {
                        self.store(a, r);
                    }
                }
            }
            _ => return Ok(false),
        }
        Ok(true)
    }

    /// 3-operand VEX vector binary op (`op0 = op1 op op2`, 128 or 256, unaligned memory).
    fn avx_vbin_3op(&mut self, i: &Instruction, op: VOp) -> Result<(), Error> {
        let (d, is256) = Self::vec_reg(i, i.op0_register())?;
        let (s1, _) = Self::vec_reg(i, i.op1_register())?;
        // Short-circuit `vxorps/vpxor/vpandn/vpsub* reg, reg, reg` before reading
        // `xmm_val`/`ymm_hi_val` so 256-bit zero idioms don't trigger dead `GetYmmHi` loads.
        if i.op2_kind() == OpKind::Register
            && let Ok((s2, _)) = Self::vec_reg(i, i.op2_register())
            && s1 == s2
        {
            if matches!(
                op,
                VOp::Xor | VOp::AndNot | VOp::Sub(_) | VOp::SubSat { .. }
            ) {
                let z = self.vzero();
                self.write_vec(d, z, is256.then_some(z));
                return Ok(());
            }
            if matches!(op, VOp::And | VOp::Or) {
                let lo = self.xmm_val(s1);
                let hi = is256.then(|| self.ymm_hi_val(s1));
                self.write_vec(d, lo, hi);
                return Ok(());
            }
        }
        let a_lo = self.xmm_val(s1);
        let a_hi = is256.then(|| self.ymm_hi_val(s1));
        let (b_lo, b_hi) = self.read_vec(i, 2, is256, false)?;
        let r_lo = self.push(Op::VBin(op, a_lo, b_lo), Ty::V128);
        let r_hi = match (a_hi, b_hi) {
            (Some(ah), Some(bh)) => Some(self.push(Op::VBin(op, ah, bh), Ty::V128)),
            _ => None,
        };
        self.write_vec(d, r_lo, r_hi);
        Ok(())
    }

    /// 4-operand variable blend (`vblendvps`/`vblendvpd`/`vpblendvb`, 128 & 256).
    fn avx_blendv(&mut self, i: &Instruction, esz: u8) -> Result<(), Error> {
        let (d, is256) = Self::vec_reg(i, i.op0_register())?;
        let (s1, _) = Self::vec_reg(i, i.op1_register())?;
        let (ms, _) = Self::vec_reg(i, i.op3_register())?;
        let a_lo = self.xmm_val(s1);
        let a_hi = is256.then(|| self.ymm_hi_val(s1));
        let (b_lo, b_hi) = self.read_vec(i, 2, is256, false)?;
        let m_lo = self.xmm_val(ms);
        let m_hi = is256.then(|| self.ymm_hi_val(ms));
        let blend_128 = |t: &mut Self, a: Value, b: Value, m: Value| {
            let mask = t.push(
                Op::VShiftImm {
                    kind: VShift::Ashr,
                    esz,
                    a: m,
                    amt: (8 << esz) - 1,
                },
                Ty::V128,
            );
            let keep = t.push(Op::VBin(VOp::AndNot, mask, a), Ty::V128);
            let take = t.push(Op::VBin(VOp::And, mask, b), Ty::V128);
            t.push(Op::VBin(VOp::Or, keep, take), Ty::V128)
        };
        let r_lo = blend_128(self, a_lo, b_lo, m_lo);
        let r_hi = match (a_hi, b_hi, m_hi) {
            (Some(ah), Some(bh), Some(mh)) => Some(blend_128(self, ah, bh, mh)),
            _ => None,
        };
        self.write_vec(d, r_lo, r_hi);
        Ok(())
    }

    /// AVX 128-bit and AVX2 256-bit packed integer instructions.
    fn avx_int(&mut self, i: &Instruction, m: M) -> Result<bool, Error> {
        let min_max = |signed: bool, esz: u8, max: bool| {
            if max {
                VOp::Max { signed, esz }
            } else {
                VOp::Min { signed, esz }
            }
        };
        let vop = match m {
            M::Vpand => Some(VOp::And),
            M::Vpandn => Some(VOp::AndNot),
            M::Vpor => Some(VOp::Or),
            M::Vpxor => Some(VOp::Xor),
            M::Vpaddb => Some(VOp::Add(0)),
            M::Vpaddw => Some(VOp::Add(1)),
            M::Vpaddd => Some(VOp::Add(2)),
            M::Vpaddq => Some(VOp::Add(3)),
            M::Vpsubb => Some(VOp::Sub(0)),
            M::Vpsubw => Some(VOp::Sub(1)),
            M::Vpsubd => Some(VOp::Sub(2)),
            M::Vpsubq => Some(VOp::Sub(3)),
            M::Vpaddsb | M::Vpaddsw | M::Vpaddusb | M::Vpaddusw => Some(VOp::AddSat {
                signed: matches!(m, M::Vpaddsb | M::Vpaddsw),
                esz: matches!(m, M::Vpaddsw | M::Vpaddusw) as u8,
            }),
            M::Vpsubsb | M::Vpsubsw | M::Vpsubusb | M::Vpsubusw => Some(VOp::SubSat {
                signed: matches!(m, M::Vpsubsb | M::Vpsubsw),
                esz: matches!(m, M::Vpsubsw | M::Vpsubusw) as u8,
            }),
            M::Vpcmpeqb => Some(VOp::CmpEq(0)),
            M::Vpcmpeqw => Some(VOp::CmpEq(1)),
            M::Vpcmpeqd => Some(VOp::CmpEq(2)),
            M::Vpcmpeqq => Some(VOp::CmpEq(3)),
            M::Vpcmpgtb => Some(VOp::CmpGt(0)),
            M::Vpcmpgtw => Some(VOp::CmpGt(1)),
            M::Vpcmpgtd => Some(VOp::CmpGt(2)),
            M::Vpcmpgtq => Some(VOp::CmpGt(3)),
            M::Vpmullw => Some(VOp::MulLo(1)),
            M::Vpmulld => Some(VOp::MulLo(2)),
            M::Vpmulhw => Some(VOp::MulHi { signed: true }),
            M::Vpmulhuw => Some(VOp::MulHi { signed: false }),
            M::Vpmuludq => Some(VOp::MulUDq),
            M::Vpmuldq => Some(VOp::MulSDq),
            M::Vpmulhrsw => Some(VOp::MulHrsw),
            M::Vpmaddwd => Some(VOp::MAddWd),
            M::Vpmaddubsw => Some(VOp::MAddUbsw),
            M::Vpsadbw => Some(VOp::SadBw),
            M::Vpavgb => Some(VOp::Avg(0)),
            M::Vpavgw => Some(VOp::Avg(1)),
            M::Vpminsb => Some(min_max(true, 0, false)),
            M::Vpminsw => Some(min_max(true, 1, false)),
            M::Vpminsd => Some(min_max(true, 2, false)),
            M::Vpminub => Some(min_max(false, 0, false)),
            M::Vpminuw => Some(min_max(false, 1, false)),
            M::Vpminud => Some(min_max(false, 2, false)),
            M::Vpmaxsb => Some(min_max(true, 0, true)),
            M::Vpmaxsw => Some(min_max(true, 1, true)),
            M::Vpmaxsd => Some(min_max(true, 2, true)),
            M::Vpmaxub => Some(min_max(false, 0, true)),
            M::Vpmaxuw => Some(min_max(false, 1, true)),
            M::Vpmaxud => Some(min_max(false, 2, true)),
            M::Vpunpcklbw => Some(VOp::UnpackLo(0)),
            M::Vpunpcklwd => Some(VOp::UnpackLo(1)),
            M::Vpunpckldq => Some(VOp::UnpackLo(2)),
            M::Vpunpcklqdq => Some(VOp::UnpackLo(3)),
            M::Vpunpckhbw => Some(VOp::UnpackHi(0)),
            M::Vpunpckhwd => Some(VOp::UnpackHi(1)),
            M::Vpunpckhdq => Some(VOp::UnpackHi(2)),
            M::Vpunpckhqdq => Some(VOp::UnpackHi(3)),
            M::Vpacksswb => Some(VOp::PackSs(1)),
            M::Vpackssdw => Some(VOp::PackSs(2)),
            M::Vpackuswb => Some(VOp::PackUs(1)),
            M::Vpackusdw => Some(VOp::PackUs(2)),
            M::Vpshufb => Some(VOp::Shufb),
            M::Vphaddw => Some(VOp::HAdd(1)),
            M::Vphaddd => Some(VOp::HAdd(2)),
            M::Vphaddsw => Some(VOp::HAddSw),
            M::Vphsubw => Some(VOp::HSub(1)),
            M::Vphsubd => Some(VOp::HSub(2)),
            M::Vphsubsw => Some(VOp::HSubSw),
            M::Vpsignb => Some(VOp::Sign(0)),
            M::Vpsignw => Some(VOp::Sign(1)),
            M::Vpsignd => Some(VOp::Sign(2)),
            M::Vpsllvd => Some(VOp::ShiftVar(VShift::Shl, 2)),
            M::Vpsllvq => Some(VOp::ShiftVar(VShift::Shl, 3)),
            M::Vpsrlvd => Some(VOp::ShiftVar(VShift::Lshr, 2)),
            M::Vpsrlvq => Some(VOp::ShiftVar(VShift::Lshr, 3)),
            M::Vpsravd => Some(VOp::ShiftVar(VShift::Ashr, 2)),
            _ => None,
        };
        if let Some(op) = vop {
            self.avx_vbin_3op(i, op)?;
            return Ok(true);
        }

        // Shifts by immediate or `xmm/m128` count (128 & 256).
        let shift = match m {
            M::Vpsllw => Some((VShift::Shl, 1)),
            M::Vpslld => Some((VShift::Shl, 2)),
            M::Vpsllq => Some((VShift::Shl, 3)),
            M::Vpsrlw => Some((VShift::Lshr, 1)),
            M::Vpsrld => Some((VShift::Lshr, 2)),
            M::Vpsrlq => Some((VShift::Lshr, 3)),
            M::Vpsraw => Some((VShift::Ashr, 1)),
            M::Vpsrad => Some((VShift::Ashr, 2)),
            _ => None,
        };
        if let Some((kind, esz)) = shift {
            let (d, is256) = Self::vec_reg(i, i.op0_register())?;
            let (s1, _) = Self::vec_reg(i, i.op1_register())?;
            let a_lo = self.xmm_val(s1);
            let a_hi = is256.then(|| self.ymm_hi_val(s1));
            let (r_lo, r_hi) = if i.op2_kind() == OpKind::Immediate8 {
                let amt = i.immediate8();
                let rl = self.push(
                    Op::VShiftImm {
                        kind,
                        esz,
                        a: a_lo,
                        amt,
                    },
                    Ty::V128,
                );
                let rh = a_hi.map(|ah| {
                    self.push(
                        Op::VShiftImm {
                            kind,
                            esz,
                            a: ah,
                            amt,
                        },
                        Ty::V128,
                    )
                });
                (rl, rh)
            } else {
                // Count operand is ALWAYS 128-bit (`xmm/m128`), applied to both halves.
                let cnt = self.read_x(i, 2, false)?;
                let op = VOp::Shift(kind, esz);
                let rl = self.push(Op::VBin(op, a_lo, cnt), Ty::V128);
                let rh = a_hi.map(|ah| self.push(Op::VBin(op, ah, cnt), Ty::V128));
                (rl, rh)
            };
            self.write_vec(d, r_lo, r_hi);
            return Ok(true);
        }

        match m {
            M::Vpslldq | M::Vpsrldq => {
                let left = m == M::Vpslldq;
                let amt = i.immediate8();
                let (d, is256) = Self::vec_reg(i, i.op0_register())?;
                let (s1, _) = Self::vec_reg(i, i.op1_register())?;
                let a_lo = self.xmm_val(s1);
                let a_hi = is256.then(|| self.ymm_hi_val(s1));
                let r_lo = self.push(Op::VByteShift { left, a: a_lo, amt }, Ty::V128);
                let r_hi = a_hi.map(|ah| self.push(Op::VByteShift { left, a: ah, amt }, Ty::V128));
                self.write_vec(d, r_lo, r_hi);
            }
            M::Vpabsb | M::Vpabsw | M::Vpabsd => {
                let esz = match m {
                    M::Vpabsb => 0,
                    M::Vpabsw => 1,
                    _ => 2,
                };
                let (d, is256) = Self::vec_reg(i, i.op0_register())?;
                let (s_lo, s_hi) = self.read_vec(i, 1, is256, false)?;
                let r_lo = self.push(Op::VBin(VOp::Abs(esz), s_lo, s_lo), Ty::V128);
                let r_hi = s_hi.map(|sh| self.push(Op::VBin(VOp::Abs(esz), sh, sh), Ty::V128));
                self.write_vec(d, r_lo, r_hi);
            }
            M::Vpshufd | M::Vpshuflw | M::Vpshufhw => {
                let (d, is256) = Self::vec_reg(i, i.op0_register())?;
                let (s_lo, s_hi) = self.read_vec(i, 1, is256, false)?;
                let k = i.immediate8();
                let f = |n: u8| (k >> (2 * n)) & 3;
                let (esz, sel) = match m {
                    M::Vpshufd => (2, [f(0), f(1), f(2), f(3), 0, 0, 0, 0]),
                    M::Vpshuflw => (1, [f(0), f(1), f(2), f(3), 4, 5, 6, 7]),
                    _ => (1, [0, 1, 2, 3, 4 + f(0), 4 + f(1), 4 + f(2), 4 + f(3)]),
                };
                let r_lo = self.push(
                    Op::VShuffle {
                        esz,
                        a: s_lo,
                        b: s_lo,
                        sel,
                    },
                    Ty::V128,
                );
                let r_hi = s_hi.map(|sh| {
                    self.push(
                        Op::VShuffle {
                            esz,
                            a: sh,
                            b: sh,
                            sel,
                        },
                        Ty::V128,
                    )
                });
                self.write_vec(d, r_lo, r_hi);
            }
            M::Vphminposuw => {
                let (d, is256) = Self::vec_reg(i, i.op0_register())?;
                if is256 {
                    return Err(unsupported(i, "vphminposuw ymm"));
                }
                let (s, _) = self.read_vec(i, 1, false, false)?;
                let r = self.phminposuw_value(s);
                self.write_vec(d, r, None);
            }
            M::Vmpsadbw => {
                let imm = i.immediate8();
                let (d, is256) = Self::vec_reg(i, i.op0_register())?;
                let (s1, _) = Self::vec_reg(i, i.op1_register())?;
                let a_lo = self.xmm_val(s1);
                let a_hi = is256.then(|| self.ymm_hi_val(s1));
                let (b_lo, b_hi) = self.read_vec(i, 2, is256, false)?;
                let r_lo = self.mpsadbw_value(a_lo, b_lo, imm);
                // The upper 128-bit lane takes its offsets from imm8[5:3].
                let r_hi = match (a_hi, b_hi) {
                    (Some(ah), Some(bh)) => Some(self.mpsadbw_value(ah, bh, (imm >> 3) & 7)),
                    _ => None,
                };
                self.write_vec(d, r_lo, r_hi);
            }
            M::Vmaskmovdqu => self.maskmovdqu(i)?,
            M::Vpcmpistri
            | M::Vpcmpestri
            | M::Vpcmpestri64
            | M::Vpcmpistrm
            | M::Vpcmpestrm
            | M::Vpcmpestrm64 => self.pcmpstr(i, m)?,
            M::Vpalignr => {
                let amt = i.immediate8();
                let (d, is256) = Self::vec_reg(i, i.op0_register())?;
                let (s1, _) = Self::vec_reg(i, i.op1_register())?;
                let h_lo = self.xmm_val(s1);
                let h_hi = is256.then(|| self.ymm_hi_val(s1));
                let (l_lo, l_hi) = self.read_vec(i, 2, is256, false)?;
                let r_lo = self.push(
                    Op::VAlign {
                        hi: h_lo,
                        lo: l_lo,
                        amt,
                    },
                    Ty::V128,
                );
                let r_hi = match (h_hi, l_hi) {
                    (Some(hh), Some(lh)) => Some(self.push(
                        Op::VAlign {
                            hi: hh,
                            lo: lh,
                            amt,
                        },
                        Ty::V128,
                    )),
                    _ => None,
                };
                self.write_vec(d, r_lo, r_hi);
            }
            M::Vpblendw | M::Vpblendd => {
                let (esz, n, hi_shift) = if m == M::Vpblendw {
                    (1, 8, 0) // Both 128-bit lanes use the same imm8[7:0]!
                } else {
                    (2, 4, 4) // lo uses imm8[3:0], hi uses imm8[7:4]!
                };
                let (d, is256) = Self::vec_reg(i, i.op0_register())?;
                let (s1, _) = Self::vec_reg(i, i.op1_register())?;
                let a_lo = self.xmm_val(s1);
                let a_hi = is256.then(|| self.ymm_hi_val(s1));
                let (b_lo, b_hi) = self.read_vec(i, 2, is256, false)?;
                let k = i.immediate8();
                let mk_sel = |bits: u8| -> [u8; 8] {
                    let mut sel = [0u8; 8];
                    for (l, s) in sel.iter_mut().enumerate().take(n) {
                        *s = if bits >> l & 1 != 0 {
                            (n + l) as u8
                        } else {
                            l as u8
                        };
                    }
                    sel
                };
                let r_lo = self.push(
                    Op::VShuffle {
                        esz,
                        a: a_lo,
                        b: b_lo,
                        sel: mk_sel(k),
                    },
                    Ty::V128,
                );
                let r_hi = match (a_hi, b_hi) {
                    (Some(ah), Some(bh)) => Some(self.push(
                        Op::VShuffle {
                            esz,
                            a: ah,
                            b: bh,
                            sel: mk_sel(k >> hi_shift),
                        },
                        Ty::V128,
                    )),
                    _ => None,
                };
                self.write_vec(d, r_lo, r_hi);
            }
            M::Vpblendvb => self.avx_blendv(i, 0)?,
            M::Vpmovsxbw
            | M::Vpmovsxbd
            | M::Vpmovsxbq
            | M::Vpmovsxwd
            | M::Vpmovsxwq
            | M::Vpmovsxdq
            | M::Vpmovzxbw
            | M::Vpmovzxbd
            | M::Vpmovzxbq
            | M::Vpmovzxwd
            | M::Vpmovzxwq
            | M::Vpmovzxdq => {
                let (signed, from, to) = match m {
                    M::Vpmovsxbw => (true, 0, 1),
                    M::Vpmovsxbd => (true, 0, 2),
                    M::Vpmovsxbq => (true, 0, 3),
                    M::Vpmovsxwd => (true, 1, 2),
                    M::Vpmovsxwq => (true, 1, 3),
                    M::Vpmovsxdq => (true, 2, 3),
                    M::Vpmovzxbw => (false, 0, 1),
                    M::Vpmovzxbd => (false, 0, 2),
                    M::Vpmovzxbq => (false, 0, 3),
                    M::Vpmovzxwd => (false, 1, 2),
                    M::Vpmovzxwq => (false, 1, 3),
                    _ => (false, 2, 3),
                };
                let (d, is256) = Self::vec_reg(i, i.op0_register())?;
                if !is256 {
                    let src = self.read_low(i, 1)?;
                    let v = self.push(
                        Op::VExtend {
                            signed,
                            from,
                            to,
                            a: src,
                        },
                        Ty::V128,
                    );
                    self.set_vex_xmm(d, v);
                } else {
                    let in_bytes = 32u8 >> (to - from);
                    let src = if i.op1_kind() == OpKind::Memory && in_bytes == 16 {
                        self.read_x(i, 1, false)?
                    } else {
                        self.read_low(i, 1)?
                    };
                    let hi_in = self.push(
                        Op::VByteShift {
                            left: false,
                            a: src,
                            amt: in_bytes / 2,
                        },
                        Ty::V128,
                    );
                    let r_lo = self.push(
                        Op::VExtend {
                            signed,
                            from,
                            to,
                            a: src,
                        },
                        Ty::V128,
                    );
                    let r_hi = self.push(
                        Op::VExtend {
                            signed,
                            from,
                            to,
                            a: hi_in,
                        },
                        Ty::V128,
                    );
                    self.set_ymm(d, r_lo, r_hi);
                }
            }
            M::Vpinsrb | M::Vpinsrw | M::Vpinsrd | M::Vpinsrq => {
                let esz = match m {
                    M::Vpinsrb => 0,
                    M::Vpinsrw => 1,
                    M::Vpinsrd => 2,
                    _ => 3,
                };
                let (d, _) = Self::vec_reg(i, i.op0_register())?;
                let (s1, _) = Self::vec_reg(i, i.op1_register())?;
                let ty = if esz == 3 { Ty::I64 } else { Ty::I32 };
                let x = match i.op2_kind() {
                    OpKind::Register => {
                        let v = self.read_reg(i, i.op2_register())?;
                        self.cast(Cast::Trunc, v, ty)
                    }
                    _ => {
                        let a = self.addr(i)?;
                        let t = Ty::from_bytes(1 << esz).unwrap_or(ty);
                        let v = self.load_fp(a, t);
                        self.cast(Cast::Zext, v, ty)
                    }
                };
                let base = self.xmm_val(s1);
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
                self.set_vex_xmm(d, v);
            }
            M::Vpextrb | M::Vpextrw | M::Vpextrd | M::Vpextrq | M::Vextractps => {
                let esz = match m {
                    M::Vpextrb => 0,
                    M::Vpextrw => 1,
                    M::Vpextrd | M::Vextractps => 2,
                    _ => 3,
                };
                let (s, _) = Self::vec_reg(i, i.op1_register())?;
                let a = self.xmm_val(s);
                let lane = i.immediate8() & ((16 >> esz) - 1);
                let ty = if esz == 3 { Ty::I64 } else { Ty::I32 };
                let x = self.push(Op::VGetLane { a, esz, lane }, ty);
                match self.loc(i, 0)? {
                    super::Loc::Reg(r) => {
                        let x = self.cast(Cast::Zext, x, Ty::from_bytes(r.size()).unwrap_or(ty));
                        self.write_reg(i, r, x)?;
                    }
                    super::Loc::Mem(addr, _) => {
                        let t = Ty::from_bytes(1 << esz).unwrap_or(ty);
                        let x = self.cast(Cast::Trunc, x, t);
                        self.store_fp(addr, x);
                    }
                }
            }
            M::Vinsertps => {
                let (d, _) = Self::vec_reg(i, i.op0_register())?;
                let (s1, _) = Self::vec_reg(i, i.op1_register())?;
                let k = i.immediate8();
                let (src, si) = match i.op2_kind() {
                    OpKind::Register => {
                        let (s2, _) = Self::vec_reg(i, i.op2_register())?;
                        (self.xmm_val(s2), k >> 6)
                    }
                    _ => (self.read_low(i, 2)?, 0),
                };
                let base = self.xmm_val(s1);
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
                    let zero = self.vzero();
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
                self.set_vex_xmm(d, v);
            }
            M::Vptest => {
                let (s0, is256) = Self::vec_reg(i, i.op0_register())?;
                let a_lo = self.xmm_val(s0);
                let a_hi = is256.then(|| self.ymm_hi_val(s0));
                let (b_lo, b_hi) = self.read_vec(i, 1, is256, false)?;
                let (mut and, mut andn) = if a_lo == b_lo {
                    let z = self.push(Op::VBin(VOp::Xor, a_lo, a_lo), Ty::V128);
                    (a_lo, z)
                } else {
                    (
                        self.push(Op::VBin(VOp::And, a_lo, b_lo), Ty::V128),
                        self.push(Op::VBin(VOp::AndNot, a_lo, b_lo), Ty::V128),
                    )
                };
                if let (Some(ah), Some(bh)) = (a_hi, b_hi) {
                    if ah == bh {
                        and = self.push(Op::VBin(VOp::Or, and, ah), Ty::V128);
                    } else {
                        let and_h = self.push(Op::VBin(VOp::And, ah, bh), Ty::V128);
                        let andn_h = self.push(Op::VBin(VOp::AndNot, ah, bh), Ty::V128);
                        and = self.push(Op::VBin(VOp::Or, and, and_h), Ty::V128);
                        andn = self.push(Op::VBin(VOp::Or, andn, andn_h), Ty::V128);
                    }
                }
                self.flags = Some(self.flags_op(FlagOp::PTest, and, andn, and));
            }
            _ => return Ok(false),
        }
        Ok(true)
    }

    /// Broadcasts, 128-bit lane insert/extract/perm2, in-lane `vpermil*`,
    /// and AVX2 cross-lane `vpermps`/`vpermpd`/`vpermd`/`vpermq`.
    fn avx_cross_lane(&mut self, i: &Instruction, m: M) -> Result<bool, Error> {
        match m {
            M::Vbroadcastss
            | M::Vbroadcastsd
            | M::Vpbroadcastb
            | M::Vpbroadcastw
            | M::Vpbroadcastd
            | M::Vpbroadcastq => {
                let esz = match m {
                    M::Vpbroadcastb => 0,
                    M::Vpbroadcastw => 1,
                    M::Vbroadcastss | M::Vpbroadcastd => 2,
                    _ => 3,
                };
                let (d, is256) = Self::vec_reg(i, i.op0_register())?;
                let src = self.read_low(i, 1)?;
                let v = self.push(Op::VBroadcast { esz, a: src }, Ty::V128);
                self.write_vec(d, v, is256.then_some(v));
            }
            M::Vbroadcastf128 | M::Vbroadcasti128 => {
                let (d, _) = Self::vec_reg(i, i.op0_register())?;
                let v = self.read_x(i, 1, false)?;
                self.set_ymm(d, v, v);
            }
            M::Vinsertf128 | M::Vinserti128 => {
                let (d, _) = Self::vec_reg(i, i.op0_register())?;
                let (s1, _) = Self::vec_reg(i, i.op1_register())?;
                let ins = self.read_x(i, 2, false)?;
                if i.immediate8() & 1 == 0 {
                    let hi = self.ymm_hi_val(s1);
                    self.set_ymm(d, ins, hi);
                } else {
                    let lo = self.xmm_val(s1);
                    self.set_ymm(d, lo, ins);
                }
            }
            M::Vextractf128 | M::Vextracti128 => {
                let (s, _) = Self::vec_reg(i, i.op1_register())?;
                let half = if i.immediate8() & 1 == 0 {
                    self.xmm_val(s)
                } else {
                    self.ymm_hi_val(s)
                };
                if i.op0_kind() == OpKind::Register {
                    let (d, _) = Self::vec_reg(i, i.op0_register())?;
                    self.set_vex_xmm(d, half);
                } else {
                    let a = self.m128(i, false)?;
                    self.store(a, half);
                }
            }
            M::Vperm2f128 | M::Vperm2i128 => {
                let (d, _) = Self::vec_reg(i, i.op0_register())?;
                let (s1, _) = Self::vec_reg(i, i.op1_register())?;
                let a_lo = self.xmm_val(s1);
                let a_hi = self.ymm_hi_val(s1);
                let (b_lo, Some(b_hi)) = self.read_vec(i, 2, true, false)? else {
                    return Err(unsupported(i, "VPERM2* width"));
                };
                let imm = i.immediate8();
                let mut pick = |ctrl: u8| {
                    if ctrl & 8 != 0 {
                        self.vzero()
                    } else {
                        match ctrl & 3 {
                            0 => a_lo,
                            1 => a_hi,
                            2 => b_lo,
                            _ => b_hi,
                        }
                    }
                };
                let r_lo = pick(imm & 0xf);
                let r_hi = pick(imm >> 4);
                self.set_ymm(d, r_lo, r_hi);
            }
            M::Vpermilps | M::Vpermilpd => {
                if i.op2_kind() == OpKind::Immediate8 {
                    let (d, is256) = Self::vec_reg(i, i.op0_register())?;
                    let (s_lo, s_hi) = self.read_vec(i, 1, is256, false)?;
                    let k = i.immediate8();
                    let (esz, sel_lo, sel_hi) = if m == M::Vpermilps {
                        let f = |n: u8| (k >> (2 * n)) & 3;
                        let s = [f(0), f(1), f(2), f(3), 0, 0, 0, 0];
                        (2, s, s)
                    } else {
                        (
                            3,
                            [k & 1, (k >> 1) & 1, 0, 0, 0, 0, 0, 0],
                            [(k >> 2) & 1, (k >> 3) & 1, 0, 0, 0, 0, 0, 0],
                        )
                    };
                    let r_lo = self.push(
                        Op::VShuffle {
                            esz,
                            a: s_lo,
                            b: s_lo,
                            sel: sel_lo,
                        },
                        Ty::V128,
                    );
                    let r_hi = s_hi.map(|sh| {
                        self.push(
                            Op::VShuffle {
                                esz,
                                a: sh,
                                b: sh,
                                sel: sel_hi,
                            },
                            Ty::V128,
                        )
                    });
                    self.write_vec(d, r_lo, r_hi);
                } else {
                    let op = if m == M::Vpermilps {
                        VOp::PermilPs
                    } else {
                        VOp::PermilPd
                    };
                    self.avx_vbin_3op(i, op)?;
                }
            }
            M::Vpermq | M::Vpermpd => {
                let (d, _) = Self::vec_reg(i, i.op0_register())?;
                let (s_lo, Some(s_hi)) = self.read_vec(i, 1, true, false)? else {
                    return Err(unsupported(i, "VPERMQ/PD width"));
                };
                let k = i.immediate8();
                let f = |n: u8| (k >> (2 * n)) & 3;
                let r_lo = self.push(
                    Op::VShuffle {
                        esz: 3,
                        a: s_lo,
                        b: s_hi,
                        sel: [f(0), f(1), 0, 0, 0, 0, 0, 0],
                    },
                    Ty::V128,
                );
                let r_hi = self.push(
                    Op::VShuffle {
                        esz: 3,
                        a: s_lo,
                        b: s_hi,
                        sel: [f(2), f(3), 0, 0, 0, 0, 0, 0],
                    },
                    Ty::V128,
                );
                self.set_ymm(d, r_lo, r_hi);
            }
            M::Vpermps | M::Vpermd => {
                // Note: op1 is indices, op2 is source data!
                let (d, _) = Self::vec_reg(i, i.op0_register())?;
                let (idx_reg, _) = Self::vec_reg(i, i.op1_register())?;
                let idx_lo = self.xmm_val(idx_reg);
                let idx_hi = self.ymm_hi_val(idx_reg);
                let (src_lo, Some(src_hi)) = self.read_vec(i, 2, true, false)? else {
                    return Err(unsupported(i, "VPERMPS/D width"));
                };
                let r_lo = self.push(
                    Op::VPerm256D {
                        lo: src_lo,
                        hi: src_hi,
                        idx: idx_lo,
                    },
                    Ty::V128,
                );
                let r_hi = self.push(
                    Op::VPerm256D {
                        lo: src_lo,
                        hi: src_hi,
                        idx: idx_hi,
                    },
                    Ty::V128,
                );
                self.set_ymm(d, r_lo, r_hi);
            }
            _ => return Ok(false),
        }
        Ok(true)
    }

    /// AVX2 VSIB gathers (`vpgatherdd/dq/qd/qq`, `vgatherdps/dpd/qps/qpd`):
    /// checks register aliasing `#UD`, evaluates active lanes via `CondLoad`
    /// (`I3` atomic on fault), zeros the entire mask register on completion.
    fn avx_gather(&mut self, i: &Instruction, m: M) -> Result<Flow, Error> {
        let (d_num, d_256) = Self::vec_reg(i, i.op0_register())?;
        let (idx_num, idx_256) = Self::vec_reg(i, i.memory_index())?;
        let (m_num, m_256) = Self::vec_reg(i, i.op2_register())?;
        // SDM: #UD if any two of dest, index, and mask share a register number.
        if d_num == idx_num || d_num == m_num || idx_num == m_num {
            self.exit(ExitKind::Trap {
                kind: TrapKind::InvalidOpcode,
                pc: i.ip(),
            });
            return Ok(Flow::End);
        }
        let (idx_esz, dat_esz) = match m {
            M::Vpgatherdd | M::Vgatherdps => (2u8, 2u8),
            M::Vpgatherdq | M::Vgatherdpd => (2, 3),
            M::Vpgatherqd | M::Vgatherqps => (3, 2),
            M::Vpgatherqq | M::Vgatherqpd => (3, 3),
            _ => return Err(unsupported(i, "gather")),
        };
        let count: u8 = match (idx_esz, dat_esz, idx_256, d_256) {
            (2, 2, false, false) => 4,
            (2, 2, true, true) => 8,
            (2, 3, false, false) => 2,
            (2, 3, false, true) => 4,
            (3, 2, false, false) => 2,
            (3, 2, true, false) => 4,
            (3, 3, false, false) => 2,
            (3, 3, true, true) => 4,
            _ => return Err(unsupported(i, "gather width combination")),
        };

        let base_reg = i.memory_base();
        let addr32 = base_reg.size() == 4;
        let disp = i.memory_displacement64();
        let base_ea = if base_reg != Register::None {
            let b = self.read_reg(i, base_reg)?;
            let b = self.cast(Cast::Zext, b, Ty::I64);
            if disp != 0 {
                let d = self.konst(Ty::I64, disp);
                self.bin(BinOp::Add, b, d)
            } else {
                b
            }
        } else {
            self.konst(Ty::I64, disp)
        };
        let seg_base = match i.memory_segment() {
            Register::FS => Some(self.push(Op::ReadHost(HostReg::FsBase), Ty::I64)),
            Register::GS => Some(self.push(Op::ReadHost(HostReg::GsBase), Ty::I64)),
            _ => None,
        };
        let scale_sh = i.memory_index_scale().trailing_zeros() as u64;

        let idx_lo = self.xmm_val(idx_num);
        let idx_hi = idx_256.then(|| self.ymm_hi_val(idx_num));
        let mask_lo = self.xmm_val(m_num);
        let mask_hi = m_256.then(|| self.ymm_hi_val(m_num));
        let old_lo = self.xmm_val(d_num);
        let old_hi = d_256.then(|| self.ymm_hi_val(d_num));

        let idx_per_128 = 16u8 >> idx_esz;
        let dat_per_128 = 16u8 >> dat_esz;
        let dat_ty = if dat_esz == 2 { Ty::I32 } else { Ty::I64 };
        let idx_ty = if idx_esz == 2 { Ty::I32 } else { Ty::I64 };
        let dat_zero = self.konst(dat_ty, 0);
        let sign_shift = self.konst(dat_ty, dat_ty.bits() as u64 - 1);

        // For 128-bit `vpgatherqd`/`vgatherqps`, upper 64 bits of `xmm[dest]` are zeroed.
        let mut new_lo = if count < dat_per_128 {
            self.vzero()
        } else {
            old_lo
        };
        let mut new_hi = old_hi;

        for k in 0..count {
            let (iv, ilane) = if k < idx_per_128 {
                (idx_lo, k)
            } else {
                (idx_hi.unwrap(), k - idx_per_128)
            };
            let raw_idx = self.push(
                Op::VGetLane {
                    a: iv,
                    esz: idx_esz,
                    lane: ilane,
                },
                idx_ty,
            );
            // SDM: 32-bit VSIB indices are sign-extended to 64 bits.
            let mut idx64 = self.cast(Cast::Sext, raw_idx, Ty::I64);
            if scale_sh > 0 {
                let sh = self.konst(Ty::I64, scale_sh);
                idx64 = self.bin(BinOp::Shl, idx64, sh);
            }
            let mut ea = self.bin(BinOp::Add, base_ea, idx64);
            if addr32 {
                let t = self.cast(Cast::Trunc, ea, Ty::I32);
                ea = self.cast(Cast::Zext, t, Ty::I64);
            }
            if let Some(sb) = seg_base {
                ea = self.bin(BinOp::Add, ea, sb);
            }
            if self.x86 {
                ea = self.zext32(ea);
                ea = self.lin(ea);
            }

            let in_hi = k >= dat_per_128;
            let dlane = if in_hi { k - dat_per_128 } else { k };
            let mv = if in_hi { mask_hi.unwrap() } else { mask_lo };
            let ml = self.push(
                Op::VGetLane {
                    a: mv,
                    esz: dat_esz,
                    lane: dlane,
                },
                dat_ty,
            );
            let sbit = self.bin(BinOp::Lshr, ml, sign_shift);
            let cond = self.push(Op::Icmp(IntCc::Ne, sbit, dat_zero), Ty::B1);
            let old_v = if in_hi { old_hi.unwrap() } else { old_lo };
            let fb = self.push(
                Op::VGetLane {
                    a: old_v,
                    esz: dat_esz,
                    lane: dlane,
                },
                dat_ty,
            );
            let val = self.push(
                Op::CondLoad {
                    cond,
                    addr: ea,
                    fallback: fb,
                    ord: Ordering::Tso,
                },
                dat_ty,
            );
            if in_hi {
                new_hi = Some(self.push(
                    Op::VSetLane {
                        base: new_hi.unwrap(),
                        v: val,
                        esz: dat_esz,
                        lane: dlane,
                    },
                    Ty::V128,
                ));
            } else {
                new_lo = self.push(
                    Op::VSetLane {
                        base: new_lo,
                        v: val,
                        esz: dat_esz,
                        lane: dlane,
                    },
                    Ty::V128,
                );
            }
        }

        // Commit destination and zero the entire 256-bit mask register on completion.
        self.write_vec(d_num, new_lo, new_hi);
        let z = self.vzero();
        self.set_vex_xmm(m_num, z);
        Ok(Flow::Next)
    }

    /// VEX AES-NI / VAES (`VAES*`, 128/256-bit) and `VPCLMULQDQ` (128/256-bit;
    /// unaligned memory allowed; 128-bit forms zero `ymm_hi[dst]`).
    fn avx_crypto(&mut self, i: &Instruction, m: M) -> Result<bool, Error> {
        match m {
            M::Vaesenc | M::Vaesenclast | M::Vaesdec | M::Vaesdeclast => {
                if !self.aes {
                    return Err(unsupported(i, "AES-NI requires Features.aes"));
                }
                let (d, is256) = Self::vec_reg(i, i.op0_register())?;
                let (s1, w1) = Self::vec_reg(i, i.op1_register())?;
                if w1 != is256 {
                    return Err(unsupported(i, "vector width mismatch"));
                }
                let a_lo = self.xmm_val(s1);
                let a_hi = is256.then(|| self.ymm_hi_val(s1));
                let (b_lo, b_hi) = self.read_vec(i, 2, is256, false)?;
                let op = match m {
                    M::Vaesenc => VOp::AesEnc,
                    M::Vaesenclast => VOp::AesEncLast,
                    M::Vaesdec => VOp::AesDec,
                    _ => VOp::AesDecLast,
                };
                let r_lo = self.push(Op::VBin(op, a_lo, b_lo), Ty::V128);
                let r_hi = match (a_hi, b_hi) {
                    (Some(ah), Some(bh)) => Some(self.push(Op::VBin(op, ah, bh), Ty::V128)),
                    _ => None,
                };
                self.write_vec(d, r_lo, r_hi);
            }
            M::Vaesimc => {
                if !self.aes {
                    return Err(unsupported(i, "AES-NI requires Features.aes"));
                }
                let d = Self::xmm_reg(i, i.op0_register())?;
                let s = self.read_x(i, 1, false)?;
                let v = self.push(Op::VBin(VOp::AesImc, s, s), Ty::V128);
                self.set_vex_xmm(d, v);
            }
            M::Vaeskeygenassist => {
                if !self.aes {
                    return Err(unsupported(i, "AES-NI requires Features.aes"));
                }
                let d = Self::xmm_reg(i, i.op0_register())?;
                let s = self.read_x(i, 1, false)?;
                let imm = i.immediate8();
                let v = self.push(Op::VBin(VOp::AesKeyGenAssist(imm), s, s), Ty::V128);
                self.set_vex_xmm(d, v);
            }
            M::Vpclmulqdq => {
                if !self.pmull {
                    return Err(unsupported(i, "PCLMULQDQ requires Features.pmull"));
                }
                let (d, is256) = Self::vec_reg(i, i.op0_register())?;
                let (s1, w1) = Self::vec_reg(i, i.op1_register())?;
                if w1 != is256 {
                    return Err(unsupported(i, "vector width mismatch"));
                }
                let a_lo = self.xmm_val(s1);
                let a_hi = is256.then(|| self.ymm_hi_val(s1));
                let (b_lo, b_hi) = self.read_vec(i, 2, is256, false)?;
                let sel = i.immediate8() & 0x11;
                let r_lo = self.push(Op::VBin(VOp::Pclmul(sel), a_lo, b_lo), Ty::V128);
                let r_hi = match (a_hi, b_hi) {
                    (Some(ah), Some(bh)) => {
                        Some(self.push(Op::VBin(VOp::Pclmul(sel), ah, bh), Ty::V128))
                    }
                    _ => None,
                };
                self.write_vec(d, r_lo, r_hi);
            }
            _ => return Ok(false),
        }
        Ok(true)
    }
}
