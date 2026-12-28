//! Hand-written ARM64 encoder (ARMv8.4 + FlagM + LRCPC2 + LSE). One typed
//! [`Inst`] per machine instruction, generic over the register type so the
//! lowering can emit virtual registers and the allocator rewrites them.
//! Every form is checked against `llvm-mc` in the tests below.

use alloc::vec::Vec;

/// A physical register: `x0`–`x30`, [`PReg::ZR`] or [`PReg::SP`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct PReg(pub u8);

impl PReg {
    pub const ZR: PReg = PReg(31);
    pub const SP: PReg = PReg(32);
    pub const LR: PReg = PReg(30);

    pub fn x(n: u8) -> PReg {
        debug_assert!(n <= 30);
        PReg(n)
    }

    /// SIMD&FP register `v<n>` (numbered 64–95).
    pub fn v(n: u8) -> PReg {
        debug_assert!(n <= 31);
        PReg(64 + n)
    }

    pub fn is_vec(self) -> bool {
        self.0 >= 64
    }
}

/// SIMD bitwise ops on 16 bytes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VLog {
    And,
    /// `vn & !vm`
    Bic,
    Orr,
    Eor,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Sz {
    W,
    X,
}

impl Sz {
    fn sf(self) -> u32 {
        match self {
            Sz::W => 0,
            Sz::X => 1,
        }
    }

    fn bits(self) -> u32 {
        match self {
            Sz::W => 32,
            Sz::X => 64,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Shift {
    Lsl,
    Lsr,
    Asr,
    Ror,
}

/// Shifted-register data processing.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AluOp {
    Add,
    Adds,
    Sub,
    Subs,
    And,
    Ands,
    Orr,
    Orn,
    Eor,
    Eon,
    Bic,
    Bics,
}

impl AluOp {
    pub fn sets_flags(self) -> bool {
        matches!(self, AluOp::Adds | AluOp::Subs | AluOp::Ands | AluOp::Bics)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AddOp {
    Add,
    Adds,
    Sub,
    Subs,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LogOp {
    And,
    Orr,
    Eor,
    Ands,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MovOp {
    Z,
    N,
    K,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BfOp {
    Sbfm,
    Bfm,
    Ubfm,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CsOp {
    Csel,
    Csinc,
    Csinv,
    Csneg,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CarryOp {
    Adc,
    Adcs,
    Sbc,
    Sbcs,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Un1 {
    Rbit,
    Rev16,
    /// `rev32` (X only).
    Rev32,
    /// `rev` of the whole register.
    Rev,
    Clz,
}

/// Index register extend/shift for register-offset loads and stores.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MemExt {
    /// 32-bit zero-extended index (`uxtw`).
    Uxtw = 0b010,
    /// 64-bit index (`lsl`).
    Lsl = 0b011,
    /// 32-bit sign-extended index (`sxtw`).
    Sxtw = 0b110,
}

/// Memory access size.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MSz {
    B,
    H,
    W,
    X,
}

impl MSz {
    fn size(self) -> u32 {
        self as u32
    }

    pub fn bytes(self) -> i32 {
        1 << (self as u32)
    }
}

/// LSE atomic memory operations (all with acquire + release: `<op>al`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AtOp {
    Add,
    Clr,
    Eor,
    Set,
    Swp,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Barrier {
    Ish,
    IshLd,
    IshSt,
}

/// ARM condition codes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Cond {
    Eq = 0,
    Ne,
    Hs,
    Lo,
    Mi,
    Pl,
    Vs,
    Vc,
    Hi,
    Ls,
    Ge,
    Lt,
    Gt,
    Le,
    Al,
}

impl Cond {
    pub fn invert(self) -> Cond {
        const ALL: [Cond; 14] = [
            Cond::Eq,
            Cond::Ne,
            Cond::Hs,
            Cond::Lo,
            Cond::Mi,
            Cond::Pl,
            Cond::Vs,
            Cond::Vc,
            Cond::Hi,
            Cond::Ls,
            Cond::Ge,
            Cond::Lt,
            Cond::Gt,
            Cond::Le,
        ];
        match self {
            Cond::Al => Cond::Al,
            c => ALL[c as usize ^ 1],
        }
    }
}

/// Three-register SIMD&FP operations on 128-bit vectors (`op vd.T, vn.T,
/// vm.T`). `esz` is log2 of the element bytes (float: 2 = s, 3 = d).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum V3Op {
    Fadd,
    Fsub,
    Fmul,
    Fdiv,
    Fmax,
    Fmin,
    Fcmeq,
    Fcmge,
    Fcmgt,
    Add,
    Sub,
    Cmeq,
    Cmtst,
    Cmgt,
    Cmge,
    Cmhi,
    Cmhs,
    Smax,
    Smin,
    Umax,
    Umin,
    Sqadd,
    Uqadd,
    Sqsub,
    Uqsub,
    Mul,
    Urhadd,
    Uabd,
    Sshl,
    Ushl,
    Addp,
    Faddp,
    Uzp1,
    Uzp2,
    Zip1,
    Zip2,
    Trn1,
    Trn2,
}

impl V3Op {
    /// Encoding without registers; `None` for an element size the form lacks.
    fn base(self, esz: u8) -> Option<u32> {
        use V3Op::*;
        let sz = esz as u32;
        let int = |u: u32, opc: u32, max: u32| {
            (sz <= max).then_some(0x4E20_0400 | u << 29 | sz << 22 | opc << 11)
        };
        let fp = |u: u32, a: u32, opc: u32| {
            matches!(esz, 2 | 3)
                .then_some(0x4E20_0400 | u << 29 | a << 23 | (sz - 2) << 22 | opc << 11)
        };
        let perm = |opc: u32| (sz <= 3).then_some(0x4E00_0800 | sz << 22 | opc << 12);
        match self {
            Fadd => fp(0, 0, 0b11010),
            Fsub => fp(0, 1, 0b11010),
            Fmul => fp(1, 0, 0b11011),
            Fdiv => fp(1, 0, 0b11111),
            Fmax => fp(0, 0, 0b11110),
            Fmin => fp(0, 1, 0b11110),
            Fcmeq => fp(0, 0, 0b11100),
            Fcmge => fp(1, 0, 0b11100),
            Fcmgt => fp(1, 1, 0b11100),
            Add => int(0, 0b10000, 3),
            Sub => int(1, 0b10000, 3),
            Cmtst => int(0, 0b10001, 3),
            Cmeq => int(1, 0b10001, 3),
            Cmgt => int(0, 0b00110, 3),
            Cmhi => int(1, 0b00110, 3),
            Cmge => int(0, 0b00111, 3),
            Cmhs => int(1, 0b00111, 3),
            Smax => int(0, 0b01100, 2),
            Umax => int(1, 0b01100, 2),
            Smin => int(0, 0b01101, 2),
            Umin => int(1, 0b01101, 2),
            Sqadd => int(0, 0b00001, 3),
            Uqadd => int(1, 0b00001, 3),
            Sqsub => int(0, 0b00101, 3),
            Uqsub => int(1, 0b00101, 3),
            Mul => int(0, 0b10011, 2),
            Urhadd => int(1, 0b00010, 2),
            Uabd => int(1, 0b01110, 2),
            Sshl => int(0, 0b01000, 3),
            Ushl => int(1, 0b01000, 3),
            Addp => int(0, 0b10111, 3),
            Faddp => fp(1, 0, 0b11010),
            Uzp1 => perm(0b001),
            Trn1 => perm(0b010),
            Zip1 => perm(0b011),
            Uzp2 => perm(0b101),
            Trn2 => perm(0b110),
            Zip2 => perm(0b111),
        }
    }

    /// Raises floating-point exceptions (never removed when unused).
    pub fn is_fp(self) -> bool {
        use V3Op::*;
        matches!(
            self,
            Fadd | Fsub | Fmul | Fdiv | Fmax | Fmin | Fcmeq | Fcmge | Fcmgt | Faddp
        )
    }
}

/// Two-register SIMD&FP operations (`op vd.T, vn.T`). `q`: 128-bit (else
/// 64-bit, upper half cleared). Narrowing ops (`Xtn`, `Sqxtn`, `Sqxtun`,
/// `Fcvtn`) name the destination element size and with `q` write the upper
/// half, keeping the lower (the `…2` forms). `Fcvtl`/`Uaddlp` name the
/// destination/source element size as noted. `Umaxv` reduces across lanes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum V2Op {
    Not,
    Abs,
    Neg,
    Fneg,
    Rev64,
    Rev32,
    Cmeq0,
    Cmgt0,
    Cmlt0,
    Fsqrt,
    Scvtf,
    Fcvtzs,
    Frint32x,
    Frint32z,
    /// `fcvtl vd.2d, vn.2s` (`esz` 3).
    Fcvtl,
    Fcvtn,
    Xtn,
    Sqxtn,
    Sqxtun,
    Uqxtn,
    /// Unsigned add long pairwise; `esz` = source element size.
    Uaddlp,
    Umaxv,
    Uminv,
    Cnt,
    Addv,
    Frintn,
    Frintm,
    Frintp,
    Frintz,
    Frintx,
    Frinti,
    /// `frecpe`: reciprocal estimate (12-bit for `.s` with RPRES + `FPCR.AH`).
    Frecpe,
    /// `frsqrte`: reciprocal square root estimate.
    Frsqrte,
}

impl V2Op {
    fn base(self, esz: u8, q: bool) -> Option<u32> {
        use V2Op::*;
        let sz = esz as u32;
        let q = (q as u32) << 30;
        let int = |u: u32, opc: u32, ok: bool| {
            ok.then_some(0x0E20_0800 | q | u << 29 | sz << 22 | opc << 12)
        };
        let fp = |u: u32, a: u32, opc: u32| {
            matches!(esz, 2 | 3)
                .then_some(0x0E20_0800 | q | u << 29 | a << 23 | (sz - 2) << 22 | opc << 12)
        };
        match self {
            Not => (esz == 0).then_some(0x2E20_5800 | q),
            Abs => int(0, 0b01011, true),
            Neg => int(1, 0b01011, true),
            Fneg => fp(1, 1, 0b01111),
            Rev64 => int(0, 0b00000, esz < 3),
            Rev32 => int(1, 0b00000, esz < 2),
            Cmeq0 => int(0, 0b01001, true),
            Cmgt0 => int(0, 0b01000, true),
            Cmlt0 => int(0, 0b01010, true),
            Fsqrt => fp(1, 1, 0b11111),
            Scvtf => fp(0, 0, 0b11101),
            Fcvtzs => fp(0, 1, 0b11011),
            Frint32x => fp(1, 0, 0b11110),
            Frint32z => fp(0, 0, 0b11110),
            Frintn => fp(0, 0, 0b11000),
            Frintm => fp(0, 0, 0b11001),
            Frintp => fp(0, 1, 0b11000),
            Frintz => fp(0, 1, 0b11001),
            Frintx => fp(1, 0, 0b11001),
            Frinti => fp(1, 1, 0b11001),
            Frecpe => fp(0, 1, 0b11101),
            Frsqrte => fp(1, 1, 0b11101),
            Fcvtl => matches!(esz, 2 | 3).then_some(0x0E21_7800 | q | (sz - 2) << 22),
            Fcvtn => matches!(esz, 1 | 2).then_some(0x0E21_6800 | q | (sz - 1) << 22),
            Xtn => int(0, 0b10010, esz < 3),
            Sqxtn => int(0, 0b10100, esz < 3),
            Sqxtun => int(1, 0b10010, esz < 3),
            Uqxtn => int(1, 0b10100, esz < 3),
            Uaddlp => int(1, 0b00010, esz < 3),
            Umaxv => {
                (esz < 3 && (q != 0 || esz < 2)).then_some(0x0E30_A800 | q | 1 << 29 | sz << 22)
            }
            Uminv => {
                (esz < 3 && (q != 0 || esz < 2)).then_some(0x0E31_A800 | q | 1 << 29 | sz << 22)
            }
            Cnt => int(0, 0b00101, esz == 0),
            Addv => (esz < 3 && (q != 0 || esz < 2)).then_some(0x0E31_B800 | q | sz << 22),
        }
    }

    /// The `…2` narrowing forms read the destination's lower half.
    fn merges(self, q: bool) -> bool {
        q && matches!(
            self,
            V2Op::Xtn | V2Op::Sqxtn | V2Op::Sqxtun | V2Op::Uqxtn | V2Op::Fcvtn
        )
    }

    pub fn is_fp(self) -> bool {
        use V2Op::*;
        matches!(
            self,
            Fsqrt
                | Frecpe
                | Frsqrte
                | Scvtf
                | Fcvtzs
                | Frint32x
                | Frint32z
                | Fcvtl
                | Fcvtn
                | Frintn
                | Frintm
                | Frintp
                | Frintz
                | Frintx
                | Frinti
        )
    }
}

/// Shift by immediate. `esz` is the (source) element size; for `Shrn` the
/// destination's.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VSh {
    Shl,
    Ushr,
    Sshr,
    /// Unsigned shift right and accumulate into `rd`.
    Usra,
    /// Signed/unsigned shift left long (`sxtl`/`uxtl` with 0) from the lower half.
    Sshll,
    Ushll,
    /// Rounding shift right narrow (`rshrn`/`rshrn2`); `esz` is the destination size.
    Rshrn,
}

/// Scalar FP data-processing, two sources (`f<op> s/d`). With FPCR.NEP the
/// other lanes of `rd` come from `rn`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FS2 {
    Mul,
    Div,
    Add,
    Sub,
    Max,
    Min,
}

/// Scalar FP 3-source fused multiply-add (`f<op> s/d d, n, m, a`).
/// With FPCR.NEP the upper lanes of `rd` come from `ra`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FMulAddOp {
    /// `a + n * m` (x86 `vfmadd`)
    Fmadd,
    /// `a - n * m` (x86 `vfnmadd`)
    Fmsub,
    /// `-a - n * m` (x86 `vfnmsub`)
    Fnmadd,
    /// `-a + n * m` (x86 `vfmsub`)
    Fnmsub,
}

/// Scalar FP data-processing, one source. `esz` names the source type.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FS1 {
    Abs,
    Neg,
    Sqrt,
    /// `fcvt` to the other size.
    Cvt,
    Frint32z,
    Frint32x,
    Frint64z,
    Frint64x,
    /// Round to integral: nearest even, toward +inf, -inf, zero; FPCR mode
    /// raising inexact (X) or not (I).
    Frintn,
    Frintp,
    Frintm,
    Frintz,
    Frintx,
    Frinti,
    /// Scalar `frecpe sd, sn` (`esz == 2`, 12-bit with RPRES + `FPCR.AH`).
    Frecpe,
    /// Scalar `frsqrte sd, sn` (`esz == 2`, 12-bit with RPRES + `FPCR.AH`).
    Frsqrte,
}

/// FP control/status registers.
/// EL0-readable system registers.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SysReg {
    /// `cntvct_el0`: the virtual counter.
    Cntvct,
    /// `cntfrq_el0`: its frequency in Hz.
    Cntfrq,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FpReg {
    Fpcr,
    Fpsr,
}

/// A branch target inside one assembly unit.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Label(pub u32);

/// How an instruction touches a register operand.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    Use,
    Def,
    /// Read and written (MOVK, BFM, SWP's loaded value is a plain def).
    UseDef,
}

/// One ARM64 instruction over registers of type `R`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Inst<R> {
    Alu {
        op: AluOp,
        sz: Sz,
        rd: R,
        rn: R,
        rm: R,
        shift: Shift,
        amt: u8,
    },
    AddImm {
        op: AddOp,
        sz: Sz,
        rd: R,
        rn: R,
        imm12: u16,
        lsl12: bool,
    },
    /// The immediate must be a valid bitmask ([`bitmask`]).
    LogImm {
        op: LogOp,
        sz: Sz,
        rd: R,
        rn: R,
        imm: u64,
    },
    MovWide {
        op: MovOp,
        sz: Sz,
        rd: R,
        imm16: u16,
        hw: u8,
    },
    Bitfield {
        op: BfOp,
        sz: Sz,
        rd: R,
        rn: R,
        immr: u8,
        imms: u8,
    },
    Extr {
        sz: Sz,
        rd: R,
        rn: R,
        rm: R,
        lsb: u8,
    },
    /// `lslv/lsrv/asrv/rorv`.
    ShiftV {
        op: Shift,
        sz: Sz,
        rd: R,
        rn: R,
        rm: R,
    },
    MulAdd {
        sub: bool,
        sz: Sz,
        rd: R,
        rn: R,
        rm: R,
        ra: R,
    },
    MulHi {
        signed: bool,
        rd: R,
        rn: R,
        rm: R,
    },
    Div {
        signed: bool,
        sz: Sz,
        rd: R,
        rn: R,
        rm: R,
    },
    /// `crc32c{b,h,w,x} wd, wn, wm|xm` (Castagnoli CRC32 of the low `1 << size` bytes of `rm`
    /// folded into the 32-bit accumulator `rn`; `size` 0..=3; FEAT_CRC32, ARMv8.1).
    Crc32c {
        size: u8,
        rd: R,
        rn: R,
        rm: R,
    },
    Csel {
        op: CsOp,
        sz: Sz,
        rd: R,
        rn: R,
        rm: R,
        cond: Cond,
    },
    /// `ccmp rn, #imm5, #nzcv, cond` (if `cond`, compare `rn` with `imm5`; else set NZCV = `nzcv`).
    CcmpImm {
        sz: Sz,
        rn: R,
        imm5: u8,
        nzcv: u8,
        cond: Cond,
    },
    Carry {
        op: CarryOp,
        sz: Sz,
        rd: R,
        rn: R,
        rm: R,
    },
    Unary {
        op: Un1,
        sz: Sz,
        rd: R,
        rn: R,
    },
    Cfinv,
    /// Insert bits of `rn` rotated right by `rot` into NZCV where `mask` (NZCV order) is set.
    Rmif {
        rn: R,
        rot: u8,
        mask: u8,
    },
    MrsNzcv {
        rd: R,
    },
    /// Read a system register (the generic timer).
    MrsSys {
        rd: R,
        reg: SysReg,
    },
    MsrNzcv {
        rn: R,
    },
    /// `tbl rd.16b, {rn.16b}, rm.16b`.
    Tbl {
        rd: R,
        rn: R,
        rm: R,
    },
    /// `ldr`/`ldur`, or `ldapur` when `acq`. Zero-extends.
    Ld {
        sz: MSz,
        rt: R,
        rn: R,
        off: i32,
        acq: bool,
    },
    /// Sign-extending load: `ldrsb`/`ldrsh`/`ldrsw` (`ldurs*`), or `ldapurs*` when `acq`.
    LdSigned {
        sz: MSz,
        wide: Sz,
        rt: R,
        rn: R,
        off: i32,
        acq: bool,
    },
    /// Register-offset scalar load: `ldr[b/h/sb/sh/sw] rt, [rn, rm, <ext> #s]`.
    LdReg {
        sz: MSz,
        signed: Option<Sz>,
        rt: R,
        rn: R,
        rm: R,
        ext: MemExt,
        scaled: bool,
    },
    /// `str`/`stur`, or `stlur` when `rel`.
    St {
        sz: MSz,
        rt: R,
        rn: R,
        off: i32,
        rel: bool,
    },
    /// Register-offset scalar store: `str[b/h] rt, [rn, rm, <ext> #s]`.
    StReg {
        sz: MSz,
        rt: R,
        rn: R,
        rm: R,
        ext: MemExt,
        scaled: bool,
    },
    LdpW {
        rt: R,
        rt2: R,
        rn: R,
        off: i16,
    },
    LdpX {
        rt: R,
        rt2: R,
        rn: R,
        off: i16,
    },
    StpX {
        rt: R,
        rt2: R,
        rn: R,
        off: i16,
    },
    /// Post-indexed 64-bit pair store: `stp rt, rt2, [rn], #off`.
    StpXPost {
        rt: R,
        rt2: R,
        rn: R,
        off: i16,
    },
    /// Pair of 64-bit FP registers `d<d1>`, `d<d2>` (callee-saved spills).
    LdpD {
        d1: u8,
        d2: u8,
        rn: R,
        off: i16,
    },
    StpD {
        d1: u8,
        d2: u8,
        rn: R,
        off: i16,
    },
    /// Pair of 128-bit SIMD registers `q<rt>`, `q<rt2>` (signed 16-byte scaled offset `-1024..=1008`).
    LdpQ {
        rt: R,
        rt2: R,
        rn: R,
        off: i16,
    },
    StpQ {
        rt: R,
        rt2: R,
        rn: R,
        off: i16,
    },
    /// `ld<op>al`/`swpal rs, rt, [rn]`: memory = `old <op> rs`; `rt` = old.
    /// `rt` must not be ZR (the acquire would be dropped).
    Atomic {
        op: AtOp,
        sz: MSz,
        rs: R,
        rt: R,
        rn: R,
    },
    /// `casal rs, rt, [rn]`: store `rt` if memory equals `rs`; `rs` = old.
    Casal {
        sz: MSz,
        rs: R,
        rt: R,
        rn: R,
    },
    /// `ldapr` (LRCPC) when `rcpc`, else `ldar`: an acquire load with no
    /// offset, for hosts without LRCPC2's `ldapur`. Zero-extends.
    LdAcq {
        sz: MSz,
        rt: R,
        rn: R,
        rcpc: bool,
    },
    /// `stlr rt, [rn]`: a release store with no offset (no LRCPC2).
    StRel {
        sz: MSz,
        rt: R,
        rn: R,
    },
    /// `ldaxp rt, rt2, [rn]` (X).
    Ldaxp {
        rt: R,
        rt2: R,
        rn: R,
    },
    /// `stlxp ws, rt, rt2, [rn]` (X data); `rs` gets 0 on success.
    Stlxp {
        rs: R,
        rt: R,
        rt2: R,
        rn: R,
    },
    Dmb(Barrier),
    /// `isb` (PAUSE's spin-wait hint).
    Isb,
    B(Label),
    Bl(Label),
    Bcond(Cond, Label),
    Cbz {
        nz: bool,
        sz: Sz,
        rt: R,
        target: Label,
    },
    /// `tbz`/`tbnz rt, #bit, target` (±32 KiB).
    Tbz {
        nz: bool,
        rt: R,
        bit: u8,
        target: Label,
    },
    Br(R),
    Blr(R),
    Ret(R),
    Adr {
        rd: R,
        target: Label,
    },
    /// `ldr xd, label` (PC-relative 64-bit literal load, ±1 MiB).
    LdrLit {
        rd: R,
        target: Label,
    },
    Brk(u16),
    Nop,
    /// `ldr/ldur q` (no ordering; the lowering adds barriers).
    LdQ {
        rt: R,
        rn: R,
        off: i32,
    },
    /// Register-offset 128-bit load: `ldr qt, [rn, rm, <ext> #s]`.
    LdRegQ {
        rt: R,
        rn: R,
        rm: R,
        ext: MemExt,
        scaled: bool,
    },
    StQ {
        rt: R,
        rn: R,
        off: i32,
    },
    /// Register-offset 128-bit store: `str qt, [rn, rm, <ext> #s]`.
    StRegQ {
        rt: R,
        rn: R,
        rm: R,
        ext: MemExt,
        scaled: bool,
    },
    /// `ldr/ldur d` (64-bit FP load/store, used for `CpuState.x87_st`).
    LdD {
        rt: R,
        rn: R,
        off: i32,
    },
    /// Register-offset 64-bit FP load: `ldr dt, [rn, rm, <ext> #s]`.
    LdRegD {
        rt: R,
        rn: R,
        rm: R,
        ext: MemExt,
        scaled: bool,
    },
    StD {
        rt: R,
        rn: R,
        off: i32,
    },
    /// Register-offset 64-bit FP store: `str dt, [rn, rm, <ext> #s]`.
    StRegD {
        rt: R,
        rn: R,
        rm: R,
        ext: MemExt,
        scaled: bool,
    },
    /// `ldr/ldur s` (32-bit FP load/store, for relaxed scalar FP guest data).
    LdS {
        rt: R,
        rn: R,
        off: i32,
    },
    /// Register-offset 32-bit FP load: `ldr st, [rn, rm, <ext> #s]`.
    LdRegS {
        rt: R,
        rn: R,
        rm: R,
        ext: MemExt,
        scaled: bool,
    },
    StS {
        rt: R,
        rn: R,
        off: i32,
    },
    /// Register-offset 32-bit FP store: `str st, [rn, rm, <ext> #s]`.
    StRegS {
        rt: R,
        rn: R,
        rm: R,
        ext: MemExt,
        scaled: bool,
    },
    VLogic {
        op: VLog,
        rd: R,
        rn: R,
        rm: R,
    },
    /// `bsl vd.16b, vn.16b, vm.16b`: `vd = (vd & vn) | (!vd & vm)`.
    Bsl {
        rd: R,
        rn: R,
        rm: R,
    },
    /// `bit vd.16b, vn.16b, vm.16b`: `vd = (vd & !vm) | (vn & vm)`.
    Bit {
        rd: R,
        rn: R,
        rm: R,
    },
    /// `bif vd.16b, vn.16b, vm.16b`: `vd = (vd & vm) | (vn & !vm)`.
    Bif {
        rd: R,
        rn: R,
        rm: R,
    },
    /// `add/sub vd.T, vn.T, vm.T`, element size 1 << `esz` bytes.
    VAdd {
        sub: bool,
        esz: u8,
        rd: R,
        rn: R,
        rm: R,
    },
    /// `fmov s/d, w/x`: GPR into lane 0, upper lanes cleared.
    FmovToV {
        sz: Sz,
        rd: R,
        rn: R,
    },
    /// `fmov w/x, s/d`: lane 0 into a GPR.
    FmovFromV {
        sz: Sz,
        rd: R,
        rn: R,
    },
    /// `fmov dd, dn`: low 64 bits, upper cleared.
    FmovD {
        rd: R,
        rn: R,
    },
    /// `mov vd.T[0], vn.T[0]` (T = S when `esz` = 2, D when 3); other lanes kept.
    InsLane0 {
        esz: u8,
        rd: R,
        rn: R,
    },
    /// Three-register vector op (128-bit).
    V3 {
        op: V3Op,
        esz: u8,
        rd: R,
        rn: R,
        rm: R,
    },
    /// Scalar `fcmeq/fcmge/fcmgt s/d` (lane 0; with FPCR.NEP the other
    /// lanes of `rd` come from `rm`).
    FcmScalar {
        op: V3Op,
        esz: u8,
        rd: R,
        rn: R,
        rm: R,
    },
    /// Two-register vector op.
    V2 {
        op: V2Op,
        esz: u8,
        q: bool,
        rd: R,
        rn: R,
    },
    /// Vector shift by immediate.
    VShift {
        op: VSh,
        esz: u8,
        q: bool,
        rd: R,
        rn: R,
        amt: u8,
    },
    /// `smull`/`umull` (`q`: the `…2` form on the upper halves); `esz` = source element size.
    MulL {
        signed: bool,
        esz: u8,
        q: bool,
        rd: R,
        rn: R,
        rm: R,
    },
    /// `movi` with a 64-bit byte mask (each byte 0x00 or 0xff): `d` (upper
    /// half cleared) or, with `q`, both halves of `v.2d`.
    Movi {
        rd: R,
        imm: u64,
        q: bool,
    },
    /// `movi vd.4s, #imm` (four 32-bit lanes, each `imm`).
    Movi32 {
        rd: R,
        imm: u8,
    },
    /// `movi vd.16b, #imm` (sixteen 8-bit lanes, each `imm`).
    Movi8 {
        rd: R,
        imm: u8,
    },
    /// `mov vd.T[di], vn.T[si]`; other lanes kept.
    InsElem {
        esz: u8,
        rd: R,
        di: u8,
        rn: R,
        si: u8,
    },
    /// `mov vd.T[di], w/x n`; other lanes kept.
    InsGpr {
        esz: u8,
        rd: R,
        di: u8,
        rn: R,
    },
    /// `umov w/x d, vn.T[si]`.
    Umov {
        esz: u8,
        rd: R,
        rn: R,
        si: u8,
    },
    /// `dup vd.T, w/x n`.
    DupGpr {
        esz: u8,
        rd: R,
        rn: R,
    },
    /// `dup vd.T, vn.T[si]`.
    DupElem {
        esz: u8,
        rd: R,
        rn: R,
        si: u8,
    },
    /// `fmul vd.4s, vn.4s, vm.s[lane]` (`esz == 2`) or `fmul vd.2d, vn.2d, vm.d[lane]` (`esz == 3`).
    FMulElem {
        esz: u8,
        rd: R,
        rn: R,
        rm: R,
        lane: u8,
    },
    /// `ext vd.16b, vn.16b, vm.16b, #idx`.
    Ext {
        rd: R,
        rn: R,
        rm: R,
        idx: u8,
    },
    /// `aese vd.16b, vn.16b`: `vd = SubBytes(ShiftRows(vd XOR vn))` (`rd` is `UseDef`).
    Aese {
        rd: R,
        rn: R,
    },
    /// `aesmc vd.16b, vn.16b`: `vd = MixColumns(vn)`.
    Aesmc {
        rd: R,
        rn: R,
    },
    /// `aesd vd.16b, vn.16b`: `vd = InvSubBytes(InvShiftRows(vd XOR vn))` (`rd` is `UseDef`).
    Aesd {
        rd: R,
        rn: R,
    },
    /// `aesimc vd.16b, vn.16b`: `vd = InvMixColumns(vn)`.
    Aesimc {
        rd: R,
        rn: R,
    },
    /// `pmull vd.1q, vn.1d, vm.1d`: 64×64→128 polynomial multiply of low 64-bit lanes.
    Pmull {
        rd: R,
        rn: R,
        rm: R,
    },
    /// `pmull2 vd.1q, vn.2d, vm.2d`: 64×64→128 polynomial multiply of high 64-bit lanes.
    Pmull2 {
        rd: R,
        rn: R,
        rm: R,
    },
    /// `sha1c qd, sn, vm.4s`: SHA1 hash update (choose), `rd` is `UseDef`.
    Sha1c {
        rd: R,
        rn: R,
        rm: R,
    },
    /// `sha1p qd, sn, vm.4s`: SHA1 hash update (parity), `rd` is `UseDef`.
    Sha1p {
        rd: R,
        rn: R,
        rm: R,
    },
    /// `sha1m qd, sn, vm.4s`: SHA1 hash update (majority), `rd` is `UseDef`.
    Sha1m {
        rd: R,
        rn: R,
        rm: R,
    },
    /// `sha1h sd, sn`: SHA1 fixed rotate (`ROL32(sn, 30)`, upper 96 bits zeroed).
    Sha1h {
        rd: R,
        rn: R,
    },
    /// `sha1su0 vd.4s, vn.4s, vm.4s`: SHA1 schedule update 0 (`rd` is `UseDef`).
    Sha1su0 {
        rd: R,
        rn: R,
        rm: R,
    },
    /// `sha1su1 vd.4s, vn.4s`: SHA1 schedule update 1 (`rd` is `UseDef`).
    Sha1su1 {
        rd: R,
        rn: R,
    },
    /// `sha256h qd, qn, vm.4s`: SHA256 hash update part 1 (`rd` is `UseDef`).
    Sha256h {
        rd: R,
        rn: R,
        rm: R,
    },
    /// `sha256h2 qd, qn, vm.4s`: SHA256 hash update part 2 (`rd` is `UseDef`).
    Sha256h2 {
        rd: R,
        rn: R,
        rm: R,
    },
    /// `sha256su0 vd.4s, vn.4s`: SHA256 schedule update 0 (`rd` is `UseDef`).
    Sha256su0 {
        rd: R,
        rn: R,
    },
    /// `sha256su1 vd.4s, vn.4s, vm.4s`: SHA256 schedule update 1 (`rd` is `UseDef`).
    Sha256su1 {
        rd: R,
        rn: R,
        rm: R,
    },
    /// Scalar `f<op> s/d d, n, m`.
    FScalar2 {
        op: FS2,
        esz: u8,
        rd: R,
        rn: R,
        rm: R,
    },
    /// Scalar fused multiply-add (`fmadd`/`fmsub`/`fnmadd`/`fnmsub` `s`/`d`).
    FMulAdd {
        op: FMulAddOp,
        esz: u8,
        rd: R,
        rn: R,
        rm: R,
        ra: R,
    },
    /// Packed fused multiply-add/sub (`fmla`/`fmls` `vd.4s/2d, vn, vm`):
    /// `vd = vd +/- vn * vm` (`rd` is `UseDef`).
    VFmla {
        sub: bool,
        esz: u8,
        rd: R,
        rn: R,
        rm: R,
    },
    /// Packed fused multiply-add/sub by element (`fmla`/`fmls` `vd.4s/2d, vn.4s/2d, vm.{s,d}[lane]`):
    /// `vd = vd +/- vn * vm[lane]` (`rd` is `UseDef`).
    VFmlaElem {
        sub: bool,
        esz: u8,
        rd: R,
        rn: R,
        rm: R,
        lane: u8,
    },
    /// Scalar one-source FP op. `merge`: FPCR.NEP keeps `rd`'s other lanes,
    /// so `rd` is read too.
    FScalar1 {
        op: FS1,
        esz: u8,
        merge: bool,
        rd: R,
        rn: R,
    },
    /// `scvtf s/d, w/x` (`merge` as for [`Inst::FScalar1`]).
    Scvtf {
        esz: u8,
        sz: Sz,
        merge: bool,
        rd: R,
        rn: R,
    },
    /// `fcvtzs w/x, s/d`.
    Fcvtzs {
        esz: u8,
        sz: Sz,
        rd: R,
        rn: R,
    },
    /// `fcmp`/`fcmpe` (`signal`) of lane 0: sets NZCV.
    Fcmp {
        esz: u8,
        signal: bool,
        rn: R,
        rm: R,
    },
    /// `fcsel s/d d, n, m, cond` (scalar select by NZCV; without AFP clears upper lanes).
    Fcsel {
        esz: u8,
        rd: R,
        rn: R,
        rm: R,
        cond: Cond,
    },
    /// FlagM2 `axflag`: NZCV from an FCMP into Z = Z|V, C = C&!V, N = V = 0.
    Axflag,
    MrsFp {
        reg: FpReg,
        rd: R,
    },
    MsrFp {
        reg: FpReg,
        rn: R,
    },
}

impl<R: Copy> Inst<R> {
    /// Rebuild with every register mapped. `f` sees uses before defs.
    pub fn map<S>(self, f: &mut impl FnMut(R, Kind) -> S) -> Inst<S> {
        use Inst::*;
        use Kind::*;
        match self {
            Alu {
                op,
                sz,
                rd,
                rn,
                rm,
                shift,
                amt,
            } => {
                let (rn, rm) = (f(rn, Use), f(rm, Use));
                Alu {
                    op,
                    sz,
                    rd: f(rd, Def),
                    rn,
                    rm,
                    shift,
                    amt,
                }
            }
            AddImm {
                op,
                sz,
                rd,
                rn,
                imm12,
                lsl12,
            } => {
                let rn = f(rn, Use);
                AddImm {
                    op,
                    sz,
                    rd: f(rd, Def),
                    rn,
                    imm12,
                    lsl12,
                }
            }
            LogImm {
                op,
                sz,
                rd,
                rn,
                imm,
            } => {
                let rn = f(rn, Use);
                LogImm {
                    op,
                    sz,
                    rd: f(rd, Def),
                    rn,
                    imm,
                }
            }
            MovWide {
                op,
                sz,
                rd,
                imm16,
                hw,
            } => MovWide {
                op,
                sz,
                rd: f(rd, if op == MovOp::K { UseDef } else { Def }),
                imm16,
                hw,
            },
            Bitfield {
                op,
                sz,
                rd,
                rn,
                immr,
                imms,
            } => {
                let rn = f(rn, Use);
                Bitfield {
                    op,
                    sz,
                    rd: f(rd, if op == BfOp::Bfm { UseDef } else { Def }),
                    rn,
                    immr,
                    imms,
                }
            }
            Extr {
                sz,
                rd,
                rn,
                rm,
                lsb,
            } => {
                let (rn, rm) = (f(rn, Use), f(rm, Use));
                Extr {
                    sz,
                    rd: f(rd, Def),
                    rn,
                    rm,
                    lsb,
                }
            }
            ShiftV { op, sz, rd, rn, rm } => {
                let (rn, rm) = (f(rn, Use), f(rm, Use));
                ShiftV {
                    op,
                    sz,
                    rd: f(rd, Def),
                    rn,
                    rm,
                }
            }
            MulAdd {
                sub,
                sz,
                rd,
                rn,
                rm,
                ra,
            } => {
                let (rn, rm, ra) = (f(rn, Use), f(rm, Use), f(ra, Use));
                MulAdd {
                    sub,
                    sz,
                    rd: f(rd, Def),
                    rn,
                    rm,
                    ra,
                }
            }
            MulHi { signed, rd, rn, rm } => {
                let (rn, rm) = (f(rn, Use), f(rm, Use));
                MulHi {
                    signed,
                    rd: f(rd, Def),
                    rn,
                    rm,
                }
            }
            Div {
                signed,
                sz,
                rd,
                rn,
                rm,
            } => {
                let (rn, rm) = (f(rn, Use), f(rm, Use));
                Div {
                    signed,
                    sz,
                    rd: f(rd, Def),
                    rn,
                    rm,
                }
            }
            Crc32c { size, rd, rn, rm } => {
                let (rn, rm) = (f(rn, Use), f(rm, Use));
                Crc32c {
                    size,
                    rd: f(rd, Def),
                    rn,
                    rm,
                }
            }
            Csel {
                op,
                sz,
                rd,
                rn,
                rm,
                cond,
            } => {
                let (rn, rm) = (f(rn, Use), f(rm, Use));
                Csel {
                    op,
                    sz,
                    rd: f(rd, Def),
                    rn,
                    rm,
                    cond,
                }
            }
            CcmpImm {
                sz,
                rn,
                imm5,
                nzcv,
                cond,
            } => CcmpImm {
                sz,
                rn: f(rn, Use),
                imm5,
                nzcv,
                cond,
            },
            Carry { op, sz, rd, rn, rm } => {
                let (rn, rm) = (f(rn, Use), f(rm, Use));
                Carry {
                    op,
                    sz,
                    rd: f(rd, Def),
                    rn,
                    rm,
                }
            }
            Unary { op, sz, rd, rn } => {
                let rn = f(rn, Use);
                Unary {
                    op,
                    sz,
                    rd: f(rd, Def),
                    rn,
                }
            }
            Cfinv => Cfinv,
            Rmif { rn, rot, mask } => Rmif {
                rn: f(rn, Use),
                rot,
                mask,
            },
            MrsNzcv { rd } => MrsNzcv { rd: f(rd, Def) },
            MrsSys { rd, reg } => MrsSys {
                rd: f(rd, Def),
                reg,
            },
            MsrNzcv { rn } => MsrNzcv { rn: f(rn, Use) },
            Tbl { rd, rn, rm } => {
                let (rn, rm) = (f(rn, Use), f(rm, Use));
                Tbl {
                    rd: f(rd, Def),
                    rn,
                    rm,
                }
            }
            Ld {
                sz,
                rt,
                rn,
                off,
                acq,
            } => {
                let rn = f(rn, Use);
                Ld {
                    sz,
                    rt: f(rt, Def),
                    rn,
                    off,
                    acq,
                }
            }
            LdSigned {
                sz,
                wide,
                rt,
                rn,
                off,
                acq,
            } => {
                let rn = f(rn, Use);
                LdSigned {
                    sz,
                    wide,
                    rt: f(rt, Def),
                    rn,
                    off,
                    acq,
                }
            }
            LdReg {
                sz,
                signed,
                rt,
                rn,
                rm,
                ext,
                scaled,
            } => {
                let (rn, rm) = (f(rn, Use), f(rm, Use));
                LdReg {
                    sz,
                    signed,
                    rt: f(rt, Def),
                    rn,
                    rm,
                    ext,
                    scaled,
                }
            }
            St {
                sz,
                rt,
                rn,
                off,
                rel,
            } => St {
                sz,
                rt: f(rt, Use),
                rn: f(rn, Use),
                off,
                rel,
            },
            StReg {
                sz,
                rt,
                rn,
                rm,
                ext,
                scaled,
            } => StReg {
                sz,
                rt: f(rt, Use),
                rn: f(rn, Use),
                rm: f(rm, Use),
                ext,
                scaled,
            },
            LdpW { rt, rt2, rn, off } => {
                let rn = f(rn, Use);
                LdpW {
                    rt: f(rt, Def),
                    rt2: f(rt2, Def),
                    rn,
                    off,
                }
            }
            LdpX { rt, rt2, rn, off } => {
                let rn = f(rn, Use);
                LdpX {
                    rt: f(rt, Def),
                    rt2: f(rt2, Def),
                    rn,
                    off,
                }
            }
            StpX { rt, rt2, rn, off } => StpX {
                rt: f(rt, Use),
                rt2: f(rt2, Use),
                rn: f(rn, Use),
                off,
            },
            StpXPost { rt, rt2, rn, off } => StpXPost {
                rt: f(rt, Use),
                rt2: f(rt2, Use),
                rn: f(rn, UseDef),
                off,
            },
            LdpD { d1, d2, rn, off } => LdpD {
                d1,
                d2,
                rn: f(rn, Use),
                off,
            },
            StpD { d1, d2, rn, off } => StpD {
                d1,
                d2,
                rn: f(rn, Use),
                off,
            },
            LdpQ { rt, rt2, rn, off } => {
                let rn = f(rn, Use);
                LdpQ {
                    rt: f(rt, Def),
                    rt2: f(rt2, Def),
                    rn,
                    off,
                }
            }
            StpQ { rt, rt2, rn, off } => StpQ {
                rt: f(rt, Use),
                rt2: f(rt2, Use),
                rn: f(rn, Use),
                off,
            },
            Atomic { op, sz, rs, rt, rn } => {
                let (rs, rn) = (f(rs, Use), f(rn, Use));
                Atomic {
                    op,
                    sz,
                    rs,
                    rt: f(rt, Def),
                    rn,
                }
            }
            Casal { sz, rs, rt, rn } => {
                let (rt, rn) = (f(rt, Use), f(rn, Use));
                Casal {
                    sz,
                    rs: f(rs, UseDef),
                    rt,
                    rn,
                }
            }
            LdAcq { sz, rt, rn, rcpc } => {
                let rn = f(rn, Use);
                LdAcq {
                    sz,
                    rt: f(rt, Def),
                    rn,
                    rcpc,
                }
            }
            StRel { sz, rt, rn } => {
                let (rt, rn) = (f(rt, Use), f(rn, Use));
                StRel { sz, rt, rn }
            }
            Ldaxp { rt, rt2, rn } => {
                let rn = f(rn, Use);
                Ldaxp {
                    rt: f(rt, Def),
                    rt2: f(rt2, Def),
                    rn,
                }
            }
            Stlxp { rs, rt, rt2, rn } => {
                let (rt, rt2, rn) = (f(rt, Use), f(rt2, Use), f(rn, Use));
                Stlxp {
                    rs: f(rs, UseDef),
                    rt,
                    rt2,
                    rn,
                }
            }
            Dmb(b) => Dmb(b),
            Isb => Isb,
            B(l) => B(l),
            Bl(l) => Bl(l),
            Bcond(c, l) => Bcond(c, l),
            Cbz { nz, sz, rt, target } => Cbz {
                nz,
                sz,
                rt: f(rt, Use),
                target,
            },
            Tbz {
                nz,
                rt,
                bit,
                target,
            } => Tbz {
                nz,
                rt: f(rt, Use),
                bit,
                target,
            },
            Br(r) => Br(f(r, Use)),
            Blr(r) => Blr(f(r, Use)),
            Ret(r) => Ret(f(r, Use)),
            Adr { rd, target } => Adr {
                rd: f(rd, Def),
                target,
            },
            LdrLit { rd, target } => LdrLit {
                rd: f(rd, Def),
                target,
            },
            Brk(i) => Brk(i),
            Nop => Nop,
            LdQ { rt, rn, off } => {
                let rn = f(rn, Use);
                LdQ {
                    rt: f(rt, Def),
                    rn,
                    off,
                }
            }
            LdRegQ {
                rt,
                rn,
                rm,
                ext,
                scaled,
            } => {
                let (rn, rm) = (f(rn, Use), f(rm, Use));
                LdRegQ {
                    rt: f(rt, Def),
                    rn,
                    rm,
                    ext,
                    scaled,
                }
            }
            StQ { rt, rn, off } => StQ {
                rt: f(rt, Use),
                rn: f(rn, Use),
                off,
            },
            StRegQ {
                rt,
                rn,
                rm,
                ext,
                scaled,
            } => StRegQ {
                rt: f(rt, Use),
                rn: f(rn, Use),
                rm: f(rm, Use),
                ext,
                scaled,
            },
            LdD { rt, rn, off } => {
                let rn = f(rn, Use);
                LdD {
                    rt: f(rt, Def),
                    rn,
                    off,
                }
            }
            LdRegD {
                rt,
                rn,
                rm,
                ext,
                scaled,
            } => {
                let (rn, rm) = (f(rn, Use), f(rm, Use));
                LdRegD {
                    rt: f(rt, Def),
                    rn,
                    rm,
                    ext,
                    scaled,
                }
            }
            StD { rt, rn, off } => StD {
                rt: f(rt, Use),
                rn: f(rn, Use),
                off,
            },
            StRegD {
                rt,
                rn,
                rm,
                ext,
                scaled,
            } => StRegD {
                rt: f(rt, Use),
                rn: f(rn, Use),
                rm: f(rm, Use),
                ext,
                scaled,
            },
            LdS { rt, rn, off } => {
                let rn = f(rn, Use);
                LdS {
                    rt: f(rt, Def),
                    rn,
                    off,
                }
            }
            LdRegS {
                rt,
                rn,
                rm,
                ext,
                scaled,
            } => {
                let (rn, rm) = (f(rn, Use), f(rm, Use));
                LdRegS {
                    rt: f(rt, Def),
                    rn,
                    rm,
                    ext,
                    scaled,
                }
            }
            StS { rt, rn, off } => StS {
                rt: f(rt, Use),
                rn: f(rn, Use),
                off,
            },
            StRegS {
                rt,
                rn,
                rm,
                ext,
                scaled,
            } => StRegS {
                rt: f(rt, Use),
                rn: f(rn, Use),
                rm: f(rm, Use),
                ext,
                scaled,
            },
            VLogic { op, rd, rn, rm } => {
                let (rn, rm) = (f(rn, Use), f(rm, Use));
                VLogic {
                    op,
                    rd: f(rd, Def),
                    rn,
                    rm,
                }
            }
            Bsl { rd, rn, rm } => {
                let (rn, rm) = (f(rn, Use), f(rm, Use));
                Bsl {
                    rd: f(rd, UseDef),
                    rn,
                    rm,
                }
            }
            Bit { rd, rn, rm } => {
                let (rn, rm) = (f(rn, Use), f(rm, Use));
                Bit {
                    rd: f(rd, UseDef),
                    rn,
                    rm,
                }
            }
            Bif { rd, rn, rm } => {
                let (rn, rm) = (f(rn, Use), f(rm, Use));
                Bif {
                    rd: f(rd, UseDef),
                    rn,
                    rm,
                }
            }
            VAdd {
                sub,
                esz,
                rd,
                rn,
                rm,
            } => {
                let (rn, rm) = (f(rn, Use), f(rm, Use));
                VAdd {
                    sub,
                    esz,
                    rd: f(rd, Def),
                    rn,
                    rm,
                }
            }
            FmovToV { sz, rd, rn } => {
                let rn = f(rn, Use);
                FmovToV {
                    sz,
                    rd: f(rd, Def),
                    rn,
                }
            }
            FmovFromV { sz, rd, rn } => {
                let rn = f(rn, Use);
                FmovFromV {
                    sz,
                    rd: f(rd, Def),
                    rn,
                }
            }
            FmovD { rd, rn } => {
                let rn = f(rn, Use);
                FmovD { rd: f(rd, Def), rn }
            }
            InsLane0 { esz, rd, rn } => {
                let rn = f(rn, Use);
                InsLane0 {
                    esz,
                    rd: f(rd, UseDef),
                    rn,
                }
            }
            V3 {
                op,
                esz,
                rd,
                rn,
                rm,
            } => {
                let (rn, rm) = (f(rn, Use), f(rm, Use));
                V3 {
                    op,
                    esz,
                    rd: f(rd, Def),
                    rn,
                    rm,
                }
            }
            FcmScalar {
                op,
                esz,
                rd,
                rn,
                rm,
            } => {
                let (rn, rm) = (f(rn, Use), f(rm, Use));
                FcmScalar {
                    op,
                    esz,
                    rd: f(rd, Def),
                    rn,
                    rm,
                }
            }
            V2 { op, esz, q, rd, rn } => {
                let rn = f(rn, Use);
                V2 {
                    op,
                    esz,
                    q,
                    rd: f(rd, if op.merges(q) { UseDef } else { Def }),
                    rn,
                }
            }
            VShift {
                op,
                esz,
                q,
                rd,
                rn,
                amt,
            } => {
                let rn = f(rn, Use);
                let merges = op == VSh::Usra || (op == VSh::Rshrn && q);
                VShift {
                    op,
                    esz,
                    q,
                    rd: f(rd, if merges { UseDef } else { Def }),
                    rn,
                    amt,
                }
            }
            MulL {
                signed,
                esz,
                q,
                rd,
                rn,
                rm,
            } => {
                let (rn, rm) = (f(rn, Use), f(rm, Use));
                MulL {
                    signed,
                    esz,
                    q,
                    rd: f(rd, Def),
                    rn,
                    rm,
                }
            }
            Movi { rd, imm, q } => Movi {
                rd: f(rd, Def),
                imm,
                q,
            },
            Movi32 { rd, imm } => Movi32 {
                rd: f(rd, Def),
                imm,
            },
            Movi8 { rd, imm } => Movi8 {
                rd: f(rd, Def),
                imm,
            },
            InsElem {
                esz,
                rd,
                di,
                rn,
                si,
            } => {
                let rn = f(rn, Use);
                InsElem {
                    esz,
                    rd: f(rd, UseDef),
                    di,
                    rn,
                    si,
                }
            }
            InsGpr { esz, rd, di, rn } => {
                let rn = f(rn, Use);
                InsGpr {
                    esz,
                    rd: f(rd, UseDef),
                    di,
                    rn,
                }
            }
            Umov { esz, rd, rn, si } => {
                let rn = f(rn, Use);
                Umov {
                    esz,
                    rd: f(rd, Def),
                    rn,
                    si,
                }
            }
            DupGpr { esz, rd, rn } => {
                let rn = f(rn, Use);
                DupGpr {
                    esz,
                    rd: f(rd, Def),
                    rn,
                }
            }
            DupElem { esz, rd, rn, si } => {
                let rn = f(rn, Use);
                DupElem {
                    esz,
                    rd: f(rd, Def),
                    rn,
                    si,
                }
            }
            FMulElem {
                esz,
                rd,
                rn,
                rm,
                lane,
            } => {
                let (rn, rm) = (f(rn, Use), f(rm, Use));
                FMulElem {
                    esz,
                    rd: f(rd, Def),
                    rn,
                    rm,
                    lane,
                }
            }
            Ext { rd, rn, rm, idx } => {
                let (rn, rm) = (f(rn, Use), f(rm, Use));
                Ext {
                    rd: f(rd, Def),
                    rn,
                    rm,
                    idx,
                }
            }
            Aese { rd, rn } => {
                let rn = f(rn, Use);
                Aese {
                    rd: f(rd, UseDef),
                    rn,
                }
            }
            Aesmc { rd, rn } => {
                let rn = f(rn, Use);
                Aesmc { rd: f(rd, Def), rn }
            }
            Aesd { rd, rn } => {
                let rn = f(rn, Use);
                Aesd {
                    rd: f(rd, UseDef),
                    rn,
                }
            }
            Aesimc { rd, rn } => {
                let rn = f(rn, Use);
                Aesimc { rd: f(rd, Def), rn }
            }
            Pmull { rd, rn, rm } => {
                let (rn, rm) = (f(rn, Use), f(rm, Use));
                Pmull {
                    rd: f(rd, Def),
                    rn,
                    rm,
                }
            }
            Pmull2 { rd, rn, rm } => {
                let (rn, rm) = (f(rn, Use), f(rm, Use));
                Pmull2 {
                    rd: f(rd, Def),
                    rn,
                    rm,
                }
            }
            Sha1c { rd, rn, rm } => {
                let (rn, rm) = (f(rn, Use), f(rm, Use));
                Sha1c {
                    rd: f(rd, UseDef),
                    rn,
                    rm,
                }
            }
            Sha1p { rd, rn, rm } => {
                let (rn, rm) = (f(rn, Use), f(rm, Use));
                Sha1p {
                    rd: f(rd, UseDef),
                    rn,
                    rm,
                }
            }
            Sha1m { rd, rn, rm } => {
                let (rn, rm) = (f(rn, Use), f(rm, Use));
                Sha1m {
                    rd: f(rd, UseDef),
                    rn,
                    rm,
                }
            }
            Sha1h { rd, rn } => {
                let rn = f(rn, Use);
                Sha1h { rd: f(rd, Def), rn }
            }
            Sha1su0 { rd, rn, rm } => {
                let (rn, rm) = (f(rn, Use), f(rm, Use));
                Sha1su0 {
                    rd: f(rd, UseDef),
                    rn,
                    rm,
                }
            }
            Sha1su1 { rd, rn } => {
                let rn = f(rn, Use);
                Sha1su1 {
                    rd: f(rd, UseDef),
                    rn,
                }
            }
            Sha256h { rd, rn, rm } => {
                let (rn, rm) = (f(rn, Use), f(rm, Use));
                Sha256h {
                    rd: f(rd, UseDef),
                    rn,
                    rm,
                }
            }
            Sha256h2 { rd, rn, rm } => {
                let (rn, rm) = (f(rn, Use), f(rm, Use));
                Sha256h2 {
                    rd: f(rd, UseDef),
                    rn,
                    rm,
                }
            }
            Sha256su0 { rd, rn } => {
                let rn = f(rn, Use);
                Sha256su0 {
                    rd: f(rd, UseDef),
                    rn,
                }
            }
            Sha256su1 { rd, rn, rm } => {
                let (rn, rm) = (f(rn, Use), f(rm, Use));
                Sha256su1 {
                    rd: f(rd, UseDef),
                    rn,
                    rm,
                }
            }
            FScalar2 {
                op,
                esz,
                rd,
                rn,
                rm,
            } => {
                let (rn, rm) = (f(rn, Use), f(rm, Use));
                FScalar2 {
                    op,
                    esz,
                    rd: f(rd, Def),
                    rn,
                    rm,
                }
            }
            FMulAdd {
                op,
                esz,
                rd,
                rn,
                rm,
                ra,
            } => {
                let (rn, rm, ra) = (f(rn, Use), f(rm, Use), f(ra, Use));
                FMulAdd {
                    op,
                    esz,
                    rd: f(rd, Def),
                    rn,
                    rm,
                    ra,
                }
            }
            VFmla {
                sub,
                esz,
                rd,
                rn,
                rm,
            } => {
                let (rn, rm) = (f(rn, Use), f(rm, Use));
                VFmla {
                    sub,
                    esz,
                    rd: f(rd, UseDef),
                    rn,
                    rm,
                }
            }
            VFmlaElem {
                sub,
                esz,
                rd,
                rn,
                rm,
                lane,
            } => {
                let (rn, rm) = (f(rn, Use), f(rm, Use));
                VFmlaElem {
                    sub,
                    esz,
                    rd: f(rd, UseDef),
                    rn,
                    rm,
                    lane,
                }
            }
            FScalar1 {
                op,
                esz,
                merge,
                rd,
                rn,
            } => {
                let rn = f(rn, Use);
                FScalar1 {
                    op,
                    esz,
                    merge,
                    rd: f(rd, if merge { UseDef } else { Def }),
                    rn,
                }
            }
            Scvtf {
                esz,
                sz,
                merge,
                rd,
                rn,
            } => {
                let rn = f(rn, Use);
                Scvtf {
                    esz,
                    sz,
                    merge,
                    rd: f(rd, if merge { UseDef } else { Def }),
                    rn,
                }
            }
            Fcvtzs { esz, sz, rd, rn } => {
                let rn = f(rn, Use);
                Fcvtzs {
                    esz,
                    sz,
                    rd: f(rd, Def),
                    rn,
                }
            }
            Fcmp {
                esz,
                signal,
                rn,
                rm,
            } => Fcmp {
                esz,
                signal,
                rn: f(rn, Use),
                rm: f(rm, Use),
            },
            Fcsel {
                esz,
                rd,
                rn,
                rm,
                cond,
            } => {
                let (rn, rm) = (f(rn, Use), f(rm, Use));
                Fcsel {
                    esz,
                    rd: f(rd, Def),
                    rn,
                    rm,
                    cond,
                }
            }
            Axflag => Axflag,
            MrsFp { reg, rd } => MrsFp {
                reg,
                rd: f(rd, Def),
            },
            MsrFp { reg, rn } => MsrFp {
                reg,
                rn: f(rn, Use),
            },
        }
    }

    /// Visit every register in `self` without rebuilding the instruction.
    /// `f` sees uses before defs in the exact same order as [`Inst::map`].
    #[inline]
    pub fn visit_regs(&self, f: &mut impl FnMut(R, Kind)) {
        use Inst::*;
        use Kind::*;
        match *self {
            Alu { rd, rn, rm, .. }
            | Extr { rd, rn, rm, .. }
            | ShiftV { rd, rn, rm, .. }
            | MulHi { rd, rn, rm, .. }
            | Div { rd, rn, rm, .. }
            | Crc32c { rd, rn, rm, .. }
            | Csel { rd, rn, rm, .. }
            | Carry { rd, rn, rm, .. }
            | Tbl { rd, rn, rm }
            | LdReg { rt: rd, rn, rm, .. }
            | LdRegQ { rt: rd, rn, rm, .. }
            | LdRegD { rt: rd, rn, rm, .. }
            | LdRegS { rt: rd, rn, rm, .. }
            | VLogic { rd, rn, rm, .. }
            | VAdd { rd, rn, rm, .. }
            | V3 { rd, rn, rm, .. }
            | FMulElem { rd, rn, rm, .. }
            | FcmScalar { rd, rn, rm, .. }
            | MulL { rd, rn, rm, .. }
            | Ext { rd, rn, rm, .. }
            | Pmull { rd, rn, rm }
            | Pmull2 { rd, rn, rm }
            | FScalar2 { rd, rn, rm, .. }
            | Fcsel { rd, rn, rm, .. } => {
                f(rn, Use);
                f(rm, Use);
                f(rd, Def);
            }
            Atomic { rs, rt, rn, .. } => {
                f(rs, Use);
                f(rn, Use);
                f(rt, Def);
            }
            MulAdd { rd, rn, rm, ra, .. } | FMulAdd { rd, rn, rm, ra, .. } => {
                f(rn, Use);
                f(rm, Use);
                f(ra, Use);
                f(rd, Def);
            }
            AddImm { rd, rn, .. }
            | LogImm { rd, rn, .. }
            | Unary { rd, rn, .. }
            | Ld { rt: rd, rn, .. }
            | LdSigned { rt: rd, rn, .. }
            | LdAcq { rt: rd, rn, .. }
            | LdQ { rt: rd, rn, .. }
            | LdD { rt: rd, rn, .. }
            | LdS { rt: rd, rn, .. }
            | FmovToV { rd, rn, .. }
            | FmovFromV { rd, rn, .. }
            | FmovD { rd, rn }
            | Umov { rd, rn, .. }
            | DupGpr { rd, rn, .. }
            | DupElem { rd, rn, .. }
            | Aesmc { rd, rn }
            | Aesimc { rd, rn }
            | Sha1h { rd, rn }
            | Fcvtzs { rd, rn, .. } => {
                f(rn, Use);
                f(rd, Def);
            }
            MovWide { op, rd, .. } => f(rd, if op == MovOp::K { UseDef } else { Def }),
            Bitfield { op, rd, rn, .. } => {
                f(rn, Use);
                f(rd, if op == BfOp::Bfm { UseDef } else { Def });
            }
            Bsl { rd, rn, rm }
            | Bit { rd, rn, rm }
            | Bif { rd, rn, rm }
            | Sha1c { rd, rn, rm }
            | Sha1p { rd, rn, rm }
            | Sha1m { rd, rn, rm }
            | Sha1su0 { rd, rn, rm }
            | Sha256h { rd, rn, rm }
            | Sha256h2 { rd, rn, rm }
            | Sha256su1 { rd, rn, rm }
            | VFmla { rd, rn, rm, .. }
            | VFmlaElem { rd, rn, rm, .. } => {
                f(rn, Use);
                f(rm, Use);
                f(rd, UseDef);
            }
            Casal { rs, rt, rn, .. } => {
                f(rt, Use);
                f(rn, Use);
                f(rs, UseDef);
            }
            InsLane0 { rd, rn, .. }
            | InsElem { rd, rn, .. }
            | InsGpr { rd, rn, .. }
            | Aese { rd, rn }
            | Aesd { rd, rn }
            | Sha1su1 { rd, rn }
            | Sha256su0 { rd, rn } => {
                f(rn, Use);
                f(rd, UseDef);
            }
            V2 { op, q, rd, rn, .. } => {
                f(rn, Use);
                f(rd, if op.merges(q) { UseDef } else { Def });
            }
            VShift { op, q, rd, rn, .. } => {
                f(rn, Use);
                let merges = op == VSh::Usra || (op == VSh::Rshrn && q);
                f(rd, if merges { UseDef } else { Def });
            }
            FScalar1 { merge, rd, rn, .. } | Scvtf { merge, rd, rn, .. } => {
                f(rn, Use);
                f(rd, if merge { UseDef } else { Def });
            }
            LdpW { rt, rt2, rn, .. }
            | LdpX { rt, rt2, rn, .. }
            | LdpQ { rt, rt2, rn, .. }
            | Ldaxp { rt, rt2, rn } => {
                f(rn, Use);
                f(rt, Def);
                f(rt2, Def);
            }
            St { rt, rn, .. }
            | StRel { rt, rn, .. }
            | StQ { rt, rn, .. }
            | StD { rt, rn, .. }
            | StS { rt, rn, .. } => {
                f(rt, Use);
                f(rn, Use);
            }
            StReg { rt, rn, rm, .. }
            | StRegQ { rt, rn, rm, .. }
            | StRegD { rt, rn, rm, .. }
            | StRegS { rt, rn, rm, .. } => {
                f(rt, Use);
                f(rn, Use);
                f(rm, Use);
            }
            StpX { rt, rt2, rn, .. } | StpQ { rt, rt2, rn, .. } => {
                f(rt, Use);
                f(rt2, Use);
                f(rn, Use);
            }
            StpXPost { rt, rt2, rn, .. } => {
                f(rt, Use);
                f(rt2, Use);
                f(rn, UseDef);
            }
            Stlxp { rs, rt, rt2, rn } => {
                f(rt, Use);
                f(rt2, Use);
                f(rn, Use);
                f(rs, UseDef);
            }
            Fcmp { rn, rm, .. } => {
                f(rn, Use);
                f(rm, Use);
            }
            CcmpImm { rn, .. }
            | Rmif { rn, .. }
            | MsrNzcv { rn }
            | MsrFp { rn, .. }
            | LdpD { rn, .. }
            | StpD { rn, .. }
            | Cbz { rt: rn, .. }
            | Tbz { rt: rn, .. }
            | Br(rn)
            | Blr(rn)
            | Ret(rn) => f(rn, Use),
            MrsNzcv { rd }
            | MrsSys { rd, .. }
            | MrsFp { rd, .. }
            | Adr { rd, .. }
            | LdrLit { rd, .. }
            | Movi { rd, .. }
            | Movi32 { rd, .. }
            | Movi8 { rd, .. } => f(rd, Def),
            Cfinv | Dmb(_) | Isb | B(_) | Bl(_) | Bcond(_, _) | Brk(_) | Nop | Axflag => {}
        }
    }

    /// No effect besides its register results: removable when they are unused.
    pub fn is_pure(&self) -> bool {
        use Inst::*;
        match self {
            Alu { op, .. } => !op.sets_flags(),
            AddImm { op, .. } => matches!(op, AddOp::Add | AddOp::Sub),
            LogImm { op, .. } => *op != LogOp::Ands,
            MovWide { .. }
            | Bitfield { .. }
            | Extr { .. }
            | ShiftV { .. }
            | MulAdd { .. }
            | MulHi { .. }
            | Div { .. }
            | Crc32c { .. }
            | Csel { .. }
            | Unary { .. }
            | MrsNzcv { .. }
            | Adr { .. }
            | VLogic { .. }
            | Bsl { .. }
            | Bit { .. }
            | Bif { .. }
            | Fcsel { .. }
            | VAdd { .. }
            | FmovToV { .. }
            | FmovFromV { .. }
            | FmovD { .. }
            | InsLane0 { .. }
            | VShift { .. }
            | MulL { .. }
            | Movi { .. }
            | Movi32 { .. }
            | Movi8 { .. }
            | InsElem { .. }
            | InsGpr { .. }
            | Umov { .. }
            | DupGpr { .. }
            | DupElem { .. }
            | Ext { .. }
            | Aese { .. }
            | Aesmc { .. }
            | Aesd { .. }
            | Aesimc { .. }
            | Pmull { .. }
            | Pmull2 { .. }
            | Sha1c { .. }
            | Sha1p { .. }
            | Sha1m { .. }
            | Sha1h { .. }
            | Sha1su0 { .. }
            | Sha1su1 { .. }
            | Sha256h { .. }
            | Sha256h2 { .. }
            | Sha256su0 { .. }
            | Sha256su1 { .. }
            | Tbl { .. } => true,
            V3 { op, .. } => !op.is_fp(),
            V2 { op, .. } => !op.is_fp(),
            FScalar1 { op, .. } => matches!(op, FS1::Abs | FS1::Neg),
            Carry { op, .. } => matches!(op, CarryOp::Adc | CarryOp::Sbc),
            _ => false,
        }
    }

    /// Writes NZCV.
    pub fn sets_nzcv(&self) -> bool {
        use Inst::*;
        match self {
            Alu { op, .. } => op.sets_flags(),
            AddImm { op, .. } => matches!(op, AddOp::Adds | AddOp::Subs),
            LogImm { op, .. } => *op == LogOp::Ands,
            Carry { op, .. } => matches!(op, CarryOp::Adcs | CarryOp::Sbcs),
            Cfinv | CcmpImm { .. } | Rmif { .. } | MsrNzcv { .. } | Fcmp { .. } | Axflag => true,
            _ => false,
        }
    }
}

/// Encoding failure: a register or immediate the form can't hold. An Armor bug.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct EncodeError;

type R = Result<u32, EncodeError>;

/// Register number where 31 means ZR.
fn z(r: PReg) -> R {
    if r.0 <= 31 {
        Ok(r.0 as u32)
    } else {
        Err(EncodeError)
    }
}

/// SIMD&FP register number.
fn q(r: PReg) -> R {
    if (64..96).contains(&r.0) {
        Ok((r.0 - 64) as u32)
    } else {
        Err(EncodeError)
    }
}

/// Register number where 31 means SP.
fn s(r: PReg) -> R {
    match r.0 {
        0..=30 => Ok(r.0 as u32),
        32 => Ok(31),
        _ => Err(EncodeError),
    }
}

fn check(ok: bool) -> Result<(), EncodeError> {
    if ok { Ok(()) } else { Err(EncodeError) }
}

/// Encode a logical immediate as `(N, immr, imms)`, if it is one.
pub fn bitmask(imm: u64, sz: Sz) -> Option<(u32, u32, u32)> {
    let imm = match sz {
        Sz::W => {
            if imm >> 32 != 0 {
                return None;
            }
            imm | (imm << 32)
        }
        Sz::X => imm,
    };
    if imm == 0 || imm == u64::MAX {
        return None;
    }
    let mut size = 64u32;
    while size > 2 {
        let half = size / 2;
        let mask = (1u64 << half) - 1;
        if imm & mask != (imm >> half) & mask {
            break;
        }
        size = half;
    }
    let emask = if size == 64 {
        u64::MAX
    } else {
        (1u64 << size) - 1
    };
    let elem = imm & emask;
    let ones = elem.count_ones();
    let run = if ones == 64 {
        u64::MAX
    } else {
        (1u64 << ones) - 1
    };
    // Find r with ROL(elem, r) == run; then elem == ROR(run, r).
    for r in 0..size {
        let rol = if r == 0 {
            elem
        } else {
            ((elem << r) | (elem >> (size - r))) & emask
        };
        if rol == run {
            let n = (size == 64) as u32;
            let imms = ((!(size - 1) << 1) | (ones - 1)) & 0x3f;
            return Some((n, r, imms));
        }
    }
    None
}

impl Inst<PReg> {
    /// Encode at byte offset `at`; `label` gives each label's byte offset.
    pub fn encode(&self, at: u32, label: &dyn Fn(Label) -> u32) -> R {
        use Inst::*;
        let rel = |l: Label, bits: u32, scale: i64| -> R {
            let d = label(l) as i64 - at as i64;
            check(d % scale == 0)?;
            let d = d / scale;
            let lim = 1i64 << (bits - 1);
            check((-lim..lim).contains(&d))?;
            Ok((d as u32) & ((1u32 << bits) - 1))
        };
        Ok(match *self {
            Alu {
                op,
                sz,
                rd,
                rn,
                rm,
                shift,
                amt,
            } => {
                check((amt as u32) < sz.bits())?;
                let base = match op {
                    AluOp::Add => 0x0B00_0000,
                    AluOp::Adds => 0x2B00_0000,
                    AluOp::Sub => 0x4B00_0000,
                    AluOp::Subs => 0x6B00_0000,
                    AluOp::And => 0x0A00_0000,
                    AluOp::Bic => 0x0A20_0000,
                    AluOp::Orr => 0x2A00_0000,
                    AluOp::Orn => 0x2A20_0000,
                    AluOp::Eor => 0x4A00_0000,
                    AluOp::Eon => 0x4A20_0000,
                    AluOp::Ands => 0x6A00_0000,
                    AluOp::Bics => 0x6A20_0000,
                };
                let arith = matches!(op, AluOp::Add | AluOp::Adds | AluOp::Sub | AluOp::Subs);
                check(!(arith && shift == Shift::Ror))?;
                base | sz.sf() << 31
                    | (shift as u32) << 22
                    | z(rm)? << 16
                    | (amt as u32) << 10
                    | z(rn)? << 5
                    | z(rd)?
            }
            AddImm {
                op,
                sz,
                rd,
                rn,
                imm12,
                lsl12,
            } => {
                check(imm12 < 4096)?;
                let (base, rd) = match op {
                    AddOp::Add => (0x1100_0000, s(rd)?),
                    AddOp::Adds => (0x3100_0000, z(rd)?),
                    AddOp::Sub => (0x5100_0000, s(rd)?),
                    AddOp::Subs => (0x7100_0000, z(rd)?),
                };
                base | sz.sf() << 31
                    | (lsl12 as u32) << 22
                    | (imm12 as u32) << 10
                    | s(rn)? << 5
                    | rd
            }
            LogImm {
                op,
                sz,
                rd,
                rn,
                imm,
            } => {
                let (n, immr, imms) = bitmask(imm, sz).ok_or(EncodeError)?;
                let (base, rd) = match op {
                    LogOp::And => (0x1200_0000, s(rd)?),
                    LogOp::Orr => (0x3200_0000, s(rd)?),
                    LogOp::Eor => (0x5200_0000, s(rd)?),
                    LogOp::Ands => (0x7200_0000, z(rd)?),
                };
                base | sz.sf() << 31 | n << 22 | immr << 16 | imms << 10 | z(rn)? << 5 | rd
            }
            MovWide {
                op,
                sz,
                rd,
                imm16,
                hw,
            } => {
                check((hw as u32) < sz.bits() / 16)?;
                let base = match op {
                    MovOp::N => 0x1280_0000,
                    MovOp::Z => 0x5280_0000,
                    MovOp::K => 0x7280_0000,
                };
                base | sz.sf() << 31 | (hw as u32) << 21 | (imm16 as u32) << 5 | z(rd)?
            }
            Bitfield {
                op,
                sz,
                rd,
                rn,
                immr,
                imms,
            } => {
                check((immr as u32) < sz.bits() && (imms as u32) < sz.bits())?;
                let base = match op {
                    BfOp::Sbfm => 0x1300_0000,
                    BfOp::Bfm => 0x3300_0000,
                    BfOp::Ubfm => 0x5300_0000,
                };
                base | sz.sf() << 31
                    | sz.sf() << 22
                    | (immr as u32) << 16
                    | (imms as u32) << 10
                    | z(rn)? << 5
                    | z(rd)?
            }
            Extr {
                sz,
                rd,
                rn,
                rm,
                lsb,
            } => {
                check((lsb as u32) < sz.bits())?;
                0x1380_0000
                    | sz.sf() << 31
                    | sz.sf() << 22
                    | z(rm)? << 16
                    | (lsb as u32) << 10
                    | z(rn)? << 5
                    | z(rd)?
            }
            ShiftV { op, sz, rd, rn, rm } => {
                0x1AC0_2000
                    | sz.sf() << 31
                    | z(rm)? << 16
                    | (op as u32) << 10
                    | z(rn)? << 5
                    | z(rd)?
            }
            MulAdd {
                sub,
                sz,
                rd,
                rn,
                rm,
                ra,
            } => {
                0x1B00_0000
                    | sz.sf() << 31
                    | z(rm)? << 16
                    | (sub as u32) << 15
                    | z(ra)? << 10
                    | z(rn)? << 5
                    | z(rd)?
            }
            MulHi { signed, rd, rn, rm } => {
                let base = if signed { 0x9B40_0000 } else { 0x9BC0_0000 };
                base | z(rm)? << 16 | 31 << 10 | z(rn)? << 5 | z(rd)?
            }
            Div {
                signed,
                sz,
                rd,
                rn,
                rm,
            } => {
                0x1AC0_0800
                    | sz.sf() << 31
                    | z(rm)? << 16
                    | (signed as u32) << 10
                    | z(rn)? << 5
                    | z(rd)?
            }
            Crc32c { size, rd, rn, rm } => {
                check(size < 4)?;
                // sf is set only for the 64-bit source (`crc32cx`).
                0x1AC0_5000
                    | ((size == 3) as u32) << 31
                    | z(rm)? << 16
                    | (size as u32) << 10
                    | z(rn)? << 5
                    | z(rd)?
            }
            Csel {
                op,
                sz,
                rd,
                rn,
                rm,
                cond,
            } => {
                let base = match op {
                    CsOp::Csel => 0x1A80_0000,
                    CsOp::Csinc => 0x1A80_0400,
                    CsOp::Csinv => 0x5A80_0000,
                    CsOp::Csneg => 0x5A80_0400,
                };
                base | sz.sf() << 31 | z(rm)? << 16 | (cond as u32) << 12 | z(rn)? << 5 | z(rd)?
            }
            CcmpImm {
                sz,
                rn,
                imm5,
                nzcv,
                cond,
            } => {
                check(imm5 < 32 && nzcv < 16)?;
                0x7A40_0800
                    | sz.sf() << 31
                    | (imm5 as u32) << 16
                    | (cond as u32) << 12
                    | z(rn)? << 5
                    | nzcv as u32
            }
            Carry { op, sz, rd, rn, rm } => {
                let base = match op {
                    CarryOp::Adc => 0x1A00_0000,
                    CarryOp::Adcs => 0x3A00_0000,
                    CarryOp::Sbc => 0x5A00_0000,
                    CarryOp::Sbcs => 0x7A00_0000,
                };
                base | sz.sf() << 31 | z(rm)? << 16 | z(rn)? << 5 | z(rd)?
            }
            Unary { op, sz, rd, rn } => {
                let opc = match (op, sz) {
                    (Un1::Rbit, _) => 0,
                    (Un1::Rev16, _) => 1,
                    (Un1::Rev32, Sz::X) => 2,
                    (Un1::Rev32, Sz::W) => return Err(EncodeError),
                    (Un1::Rev, Sz::W) => 2,
                    (Un1::Rev, Sz::X) => 3,
                    (Un1::Clz, _) => 4,
                };
                0x5AC0_0000 | sz.sf() << 31 | opc << 10 | z(rn)? << 5 | z(rd)?
            }
            Cfinv => 0xD500_401F,
            Rmif { rn, rot, mask } => {
                check(rot < 64 && mask < 16)?;
                0xBA00_0400 | (rot as u32) << 15 | z(rn)? << 5 | mask as u32
            }
            MrsNzcv { rd } => 0xD53B_4200 | z(rd)?,
            MrsSys { rd, reg } => {
                (match reg {
                    SysReg::Cntvct => 0xD53B_E040,
                    SysReg::Cntfrq => 0xD53B_E000,
                }) | z(rd)?
            }
            MsrNzcv { rn } => 0xD51B_4200 | z(rn)?,
            Ld {
                sz,
                rt,
                rn,
                off,
                acq,
            } => {
                let size = sz.size() << 30;
                if acq {
                    check((-256..256).contains(&off))?;
                    0x1940_0000 | size | ((off as u32) & 0x1ff) << 12 | s(rn)? << 5 | z(rt)?
                } else {
                    mem_plain(0x3940_0000, 0x3840_0000, sz, off)? | s(rn)? << 5 | z(rt)?
                }
            }
            LdSigned {
                sz,
                wide,
                rt,
                rn,
                off,
                acq,
            } => {
                let opc = match (sz, wide) {
                    (MSz::B | MSz::H | MSz::W, Sz::X) => 2u32,
                    (MSz::B | MSz::H, Sz::W) => 3u32,
                    _ => return Err(EncodeError),
                };
                if acq {
                    check((-256..256).contains(&off))?;
                    0x1900_0000
                        | sz.size() << 30
                        | opc << 22
                        | ((off as u32) & 0x1ff) << 12
                        | s(rn)? << 5
                        | z(rt)?
                } else {
                    mem_plain(
                        0x3900_0000 | (opc << 22),
                        0x3800_0000 | (opc << 22),
                        sz,
                        off,
                    )? | s(rn)? << 5
                        | z(rt)?
                }
            }
            LdReg {
                sz,
                signed,
                rt,
                rn,
                rm,
                ext,
                scaled,
            } => {
                check(!scaled || sz != MSz::B)?;
                let opc = match (sz, signed) {
                    (_, None) => 1u32,
                    (MSz::B | MSz::H | MSz::W, Some(Sz::X)) => 2u32,
                    (MSz::B | MSz::H, Some(Sz::W)) => 3u32,
                    _ => return Err(EncodeError),
                };
                0x3820_0800
                    | sz.size() << 30
                    | opc << 22
                    | z(rm)? << 16
                    | (ext as u32) << 13
                    | (scaled as u32) << 12
                    | s(rn)? << 5
                    | z(rt)?
            }
            St {
                sz,
                rt,
                rn,
                off,
                rel,
            } => {
                let size = sz.size() << 30;
                if rel {
                    check((-256..256).contains(&off))?;
                    0x1900_0000 | size | ((off as u32) & 0x1ff) << 12 | s(rn)? << 5 | z(rt)?
                } else {
                    mem_plain(0x3900_0000, 0x3800_0000, sz, off)? | s(rn)? << 5 | z(rt)?
                }
            }
            StReg {
                sz,
                rt,
                rn,
                rm,
                ext,
                scaled,
            } => {
                check(!scaled || sz != MSz::B)?;
                0x3820_0800
                    | sz.size() << 30
                    | z(rm)? << 16
                    | (ext as u32) << 13
                    | (scaled as u32) << 12
                    | s(rn)? << 5
                    | z(rt)?
            }
            LdpW { rt, rt2, rn, off } => {
                pair(0x2940_0000, off, 4)? | z(rt2)? << 10 | s(rn)? << 5 | z(rt)?
            }
            LdpX { rt, rt2, rn, off } => {
                pair(0xA940_0000, off, 8)? | z(rt2)? << 10 | s(rn)? << 5 | z(rt)?
            }
            StpX { rt, rt2, rn, off } => {
                pair(0xA900_0000, off, 8)? | z(rt2)? << 10 | s(rn)? << 5 | z(rt)?
            }
            StpXPost { rt, rt2, rn, off } => {
                pair(0xA880_0000, off, 8)? | z(rt2)? << 10 | s(rn)? << 5 | z(rt)?
            }
            LdpD { d1, d2, rn, off } => {
                check(d1 < 32 && d2 < 32)?;
                pair(0x6D40_0000, off, 8)? | (d2 as u32) << 10 | s(rn)? << 5 | d1 as u32
            }
            StpD { d1, d2, rn, off } => {
                check(d1 < 32 && d2 < 32)?;
                pair(0x6D00_0000, off, 8)? | (d2 as u32) << 10 | s(rn)? << 5 | d1 as u32
            }
            LdpQ { rt, rt2, rn, off } => {
                pair(0xAD40_0000, off, 16)? | q(rt2)? << 10 | s(rn)? << 5 | q(rt)?
            }
            StpQ { rt, rt2, rn, off } => {
                pair(0xAD00_0000, off, 16)? | q(rt2)? << 10 | s(rn)? << 5 | q(rt)?
            }
            Atomic { op, sz, rs, rt, rn } => {
                check(rt != PReg::ZR)?;
                let o = match op {
                    AtOp::Add => 0x0000,
                    AtOp::Clr => 0x1000,
                    AtOp::Eor => 0x2000,
                    AtOp::Set => 0x3000,
                    AtOp::Swp => 0x8000,
                };
                0x38E0_0000 | o | sz.size() << 30 | z(rs)? << 16 | s(rn)? << 5 | z(rt)?
            }
            Casal { sz, rs, rt, rn } => {
                0x08E0_FC00 | sz.size() << 30 | z(rs)? << 16 | s(rn)? << 5 | z(rt)?
            }
            LdAcq { sz, rt, rn, rcpc } => {
                let base = if rcpc { 0x38BF_C000 } else { 0x08DF_FC00 };
                base | sz.size() << 30 | s(rn)? << 5 | z(rt)?
            }
            StRel { sz, rt, rn } => 0x089F_FC00 | sz.size() << 30 | s(rn)? << 5 | z(rt)?,
            Ldaxp { rt, rt2, rn } => 0xC87F_8000 | z(rt2)? << 10 | s(rn)? << 5 | z(rt)?,
            Stlxp { rs, rt, rt2, rn } => {
                0xC820_8000 | z(rs)? << 16 | z(rt2)? << 10 | s(rn)? << 5 | z(rt)?
            }
            Dmb(b) => {
                let crm = match b {
                    Barrier::Ish => 0xB,
                    Barrier::IshLd => 0x9,
                    Barrier::IshSt => 0xA,
                };
                0xD503_30BF | crm << 8
            }
            Isb => 0xD503_3FDF,
            B(l) => 0x1400_0000 | rel(l, 26, 4)?,
            Bl(l) => 0x9400_0000 | rel(l, 26, 4)?,
            Bcond(c, l) => {
                check(c != Cond::Al)?;
                0x5400_0000 | rel(l, 19, 4)? << 5 | c as u32
            }
            Cbz { nz, sz, rt, target } => {
                0x3400_0000 | sz.sf() << 31 | (nz as u32) << 24 | rel(target, 19, 4)? << 5 | z(rt)?
            }
            Tbz {
                nz,
                rt,
                bit,
                target,
            } => {
                check(bit < 64)?;
                0x3600_0000
                    | ((bit as u32) >> 5) << 31
                    | (nz as u32) << 24
                    | ((bit as u32) & 31) << 19
                    | rel(target, 14, 4)? << 5
                    | z(rt)?
            }
            Br(r) => 0xD61F_0000 | z(r)? << 5,
            Blr(r) => 0xD63F_0000 | z(r)? << 5,
            Ret(r) => 0xD65F_0000 | z(r)? << 5,
            Adr { rd, target } => {
                let d = rel(target, 21, 1)?;
                0x1000_0000 | (d & 3) << 29 | (d >> 2) << 5 | z(rd)?
            }
            LdrLit { rd, target } => 0x5800_0000 | rel(target, 19, 4)? << 5 | z(rd)?,
            Brk(i) => 0xD420_0000 | (i as u32) << 5,
            Nop => 0xD503_201F,
            LdQ { rt, rn, off } => qmem(0x3DC0_0000, 0x3CC0_0000, off)? | s(rn)? << 5 | q(rt)?,
            LdRegQ {
                rt,
                rn,
                rm,
                ext,
                scaled,
            } => {
                0x3CE0_0800
                    | z(rm)? << 16
                    | (ext as u32) << 13
                    | (scaled as u32) << 12
                    | s(rn)? << 5
                    | q(rt)?
            }
            StQ { rt, rn, off } => qmem(0x3D80_0000, 0x3C80_0000, off)? | s(rn)? << 5 | q(rt)?,
            StRegQ {
                rt,
                rn,
                rm,
                ext,
                scaled,
            } => {
                0x3CA0_0800
                    | z(rm)? << 16
                    | (ext as u32) << 13
                    | (scaled as u32) << 12
                    | s(rn)? << 5
                    | q(rt)?
            }
            LdD { rt, rn, off } => dmem(0xFD40_0000, 0xFC40_0000, off)? | s(rn)? << 5 | q(rt)?,
            LdRegD {
                rt,
                rn,
                rm,
                ext,
                scaled,
            } => {
                0xFC60_0800
                    | z(rm)? << 16
                    | (ext as u32) << 13
                    | (scaled as u32) << 12
                    | s(rn)? << 5
                    | q(rt)?
            }
            StD { rt, rn, off } => dmem(0xFD00_0000, 0xFC00_0000, off)? | s(rn)? << 5 | q(rt)?,
            StRegD {
                rt,
                rn,
                rm,
                ext,
                scaled,
            } => {
                0xFC20_0800
                    | z(rm)? << 16
                    | (ext as u32) << 13
                    | (scaled as u32) << 12
                    | s(rn)? << 5
                    | q(rt)?
            }
            LdS { rt, rn, off } => smem(0xBD40_0000, 0xBC40_0000, off)? | s(rn)? << 5 | q(rt)?,
            LdRegS {
                rt,
                rn,
                rm,
                ext,
                scaled,
            } => {
                0xBC60_0800
                    | z(rm)? << 16
                    | (ext as u32) << 13
                    | (scaled as u32) << 12
                    | s(rn)? << 5
                    | q(rt)?
            }
            StS { rt, rn, off } => smem(0xBD00_0000, 0xBC00_0000, off)? | s(rn)? << 5 | q(rt)?,
            StRegS {
                rt,
                rn,
                rm,
                ext,
                scaled,
            } => {
                0xBC20_0800
                    | z(rm)? << 16
                    | (ext as u32) << 13
                    | (scaled as u32) << 12
                    | s(rn)? << 5
                    | q(rt)?
            }
            VLogic { op, rd, rn, rm } => {
                let base = match op {
                    VLog::And => 0x4E20_1C00,
                    VLog::Bic => 0x4E60_1C00,
                    VLog::Orr => 0x4EA0_1C00,
                    VLog::Eor => 0x6E20_1C00,
                };
                base | q(rm)? << 16 | q(rn)? << 5 | q(rd)?
            }
            Bsl { rd, rn, rm } => 0x6E60_1C00 | q(rm)? << 16 | q(rn)? << 5 | q(rd)?,
            Bit { rd, rn, rm } => 0x6EA0_1C00 | q(rm)? << 16 | q(rn)? << 5 | q(rd)?,
            Bif { rd, rn, rm } => 0x6EE0_1C00 | q(rm)? << 16 | q(rn)? << 5 | q(rd)?,
            VAdd {
                sub,
                esz,
                rd,
                rn,
                rm,
            } => {
                check(esz < 4)?;
                let base = if sub { 0x6E20_8400 } else { 0x4E20_8400 };
                base | (esz as u32) << 22 | q(rm)? << 16 | q(rn)? << 5 | q(rd)?
            }
            FmovToV { sz, rd, rn } => {
                let base = if sz == Sz::X {
                    0x9E67_0000
                } else {
                    0x1E27_0000
                };
                base | z(rn)? << 5 | q(rd)?
            }
            FmovFromV { sz, rd, rn } => {
                let base = if sz == Sz::X {
                    0x9E66_0000
                } else {
                    0x1E26_0000
                };
                base | q(rn)? << 5 | z(rd)?
            }
            FmovD { rd, rn } => 0x1E60_4000 | q(rn)? << 5 | q(rd)?,
            InsLane0 { esz, rd, rn } => {
                let imm5 = match esz {
                    2 => 0b00100,
                    3 => 0b01000,
                    _ => return Err(EncodeError),
                };
                0x6E00_0400 | imm5 << 16 | q(rn)? << 5 | q(rd)?
            }
            V3 {
                op,
                esz,
                rd,
                rn,
                rm,
            } => op.base(esz).ok_or(EncodeError)? | q(rm)? << 16 | q(rn)? << 5 | q(rd)?,
            FcmScalar {
                op,
                esz,
                rd,
                rn,
                rm,
            } => {
                check(matches!(op, V3Op::Fcmeq | V3Op::Fcmge | V3Op::Fcmgt))?;
                op.base(esz).ok_or(EncodeError)? | 0x1000_0000 | q(rm)? << 16 | q(rn)? << 5 | q(rd)?
            }
            V2 {
                op,
                esz,
                q: wide,
                rd,
                rn,
            } => op.base(esz, wide).ok_or(EncodeError)? | q(rn)? << 5 | q(rd)?,
            VShift {
                op,
                esz,
                q: wide,
                rd,
                rn,
                amt,
            } => {
                check(esz < 4)?;
                let bits = 8u32 << esz;
                let amt = amt as u32;
                let (u, opc, immhb) = match op {
                    VSh::Shl => (0, 0b01010, bits + amt),
                    VSh::Sshll => (0, 0b10100, bits + amt),
                    VSh::Ushll => (1, 0b10100, bits + amt),
                    VSh::Ushr => (1, 0b00000, 2 * bits - amt),
                    VSh::Sshr => (0, 0b00000, 2 * bits - amt),
                    VSh::Usra => (1, 0b00010, 2 * bits - amt),
                    VSh::Rshrn => (0, 0b10001, 2 * bits - amt),
                };
                let left = matches!(op, VSh::Shl | VSh::Sshll | VSh::Ushll);
                check(if left {
                    amt < bits
                } else {
                    (1..=bits).contains(&amt)
                })?;
                check(!matches!(op, VSh::Sshll | VSh::Ushll | VSh::Rshrn) || esz < 3)?;
                0x0F00_0400
                    | (wide as u32) << 30
                    | u << 29
                    | immhb << 16
                    | opc << 11
                    | q(rn)? << 5
                    | q(rd)?
            }
            MulL {
                signed,
                esz,
                q: wide,
                rd,
                rn,
                rm,
            } => {
                check(esz < 3)?;
                0x0E20_C000
                    | (wide as u32) << 30
                    | (!signed as u32) << 29
                    | (esz as u32) << 22
                    | q(rm)? << 16
                    | q(rn)? << 5
                    | q(rd)?
            }
            Movi { rd, imm, q: wide } => {
                let mut abc = 0u32;
                for i in 0..8 {
                    match (imm >> (8 * i)) & 0xff {
                        0 => {}
                        0xff => abc |= 1 << i,
                        _ => return Err(EncodeError),
                    }
                }
                0x2F00_E400 | (wide as u32) << 30 | (abc >> 5) << 16 | (abc & 31) << 5 | q(rd)?
            }
            Movi32 { rd, imm } => {
                let imm = imm as u32;
                0x4F00_0400 | (imm >> 5) << 16 | (imm & 31) << 5 | q(rd)?
            }
            Movi8 { rd, imm } => {
                let imm = imm as u32;
                0x4F00_E400 | (imm >> 5) << 16 | (imm & 31) << 5 | q(rd)?
            }
            InsElem {
                esz,
                rd,
                di,
                rn,
                si,
            } => {
                check(esz < 4 && (di as u32) < 16 >> esz && (si as u32) < 16 >> esz)?;
                let imm5 = ((di as u32) << (esz + 1)) | 1 << esz;
                0x6E00_0400 | imm5 << 16 | ((si as u32) << esz) << 11 | q(rn)? << 5 | q(rd)?
            }
            InsGpr { esz, rd, di, rn } => {
                check(esz < 4 && (di as u32) < 16 >> esz)?;
                let imm5 = ((di as u32) << (esz + 1)) | 1 << esz;
                0x4E00_1C00 | imm5 << 16 | z(rn)? << 5 | q(rd)?
            }
            Umov { esz, rd, rn, si } => {
                check(esz < 4 && (si as u32) < 16 >> esz)?;
                let imm5 = ((si as u32) << (esz + 1)) | 1 << esz;
                0x0E00_3C00 | ((esz == 3) as u32) << 30 | imm5 << 16 | q(rn)? << 5 | z(rd)?
            }
            DupGpr { esz, rd, rn } => {
                check(esz < 4)?;
                0x4E00_0C00 | (1u32 << esz) << 16 | z(rn)? << 5 | q(rd)?
            }
            DupElem { esz, rd, rn, si } => {
                check(esz < 4 && (si as u32) < 16 >> esz)?;
                let imm5 = ((si as u32) << (esz + 1)) | 1 << esz;
                0x4E00_0400 | imm5 << 16 | q(rn)? << 5 | q(rd)?
            }
            FMulElem {
                esz,
                rd,
                rn,
                rm,
                lane,
            } => match esz {
                2 => {
                    check(lane < 4)?;
                    let (h, l) = ((lane >> 1) as u32, (lane & 1) as u32);
                    0x4F80_9000 | (l << 21) | (q(rm)? << 16) | (h << 11) | (q(rn)? << 5) | q(rd)?
                }
                3 => {
                    check(lane < 2)?;
                    0x4FC0_9000 | (q(rm)? << 16) | ((lane as u32) << 11) | (q(rn)? << 5) | q(rd)?
                }
                _ => return Err(EncodeError),
            },
            Tbl { rd, rn, rm } => 0x4E00_0000 | q(rm)? << 16 | q(rn)? << 5 | q(rd)?,
            Ext { rd, rn, rm, idx } => {
                check(idx < 16)?;
                0x6E00_0000 | q(rm)? << 16 | (idx as u32) << 11 | q(rn)? << 5 | q(rd)?
            }
            Aese { rd, rn } => 0x4E28_4800 | q(rn)? << 5 | q(rd)?,
            Aesd { rd, rn } => 0x4E28_5800 | q(rn)? << 5 | q(rd)?,
            Aesmc { rd, rn } => 0x4E28_6800 | q(rn)? << 5 | q(rd)?,
            Aesimc { rd, rn } => 0x4E28_7800 | q(rn)? << 5 | q(rd)?,
            Pmull { rd, rn, rm } => 0x0EE0_E000 | q(rm)? << 16 | q(rn)? << 5 | q(rd)?,
            Pmull2 { rd, rn, rm } => 0x4EE0_E000 | q(rm)? << 16 | q(rn)? << 5 | q(rd)?,
            Sha1c { rd, rn, rm } => 0x5E00_0000 | q(rm)? << 16 | q(rn)? << 5 | q(rd)?,
            Sha1p { rd, rn, rm } => 0x5E00_1000 | q(rm)? << 16 | q(rn)? << 5 | q(rd)?,
            Sha1m { rd, rn, rm } => 0x5E00_2000 | q(rm)? << 16 | q(rn)? << 5 | q(rd)?,
            Sha1su0 { rd, rn, rm } => 0x5E00_3000 | q(rm)? << 16 | q(rn)? << 5 | q(rd)?,
            Sha256h { rd, rn, rm } => 0x5E00_4000 | q(rm)? << 16 | q(rn)? << 5 | q(rd)?,
            Sha256h2 { rd, rn, rm } => 0x5E00_5000 | q(rm)? << 16 | q(rn)? << 5 | q(rd)?,
            Sha256su1 { rd, rn, rm } => 0x5E00_6000 | q(rm)? << 16 | q(rn)? << 5 | q(rd)?,
            Sha1h { rd, rn } => 0x5E28_0800 | q(rn)? << 5 | q(rd)?,
            Sha1su1 { rd, rn } => 0x5E28_1800 | q(rn)? << 5 | q(rd)?,
            Sha256su0 { rd, rn } => 0x5E28_2800 | q(rn)? << 5 | q(rd)?,
            FScalar2 {
                op,
                esz,
                rd,
                rn,
                rm,
            } => {
                check(matches!(esz, 2 | 3))?;
                let opc = match op {
                    FS2::Mul => 0,
                    FS2::Div => 1,
                    FS2::Add => 2,
                    FS2::Sub => 3,
                    FS2::Max => 4,
                    FS2::Min => 5,
                };
                0x1E20_0800
                    | (esz as u32 - 2) << 22
                    | q(rm)? << 16
                    | opc << 12
                    | q(rn)? << 5
                    | q(rd)?
            }
            FMulAdd {
                op,
                esz,
                rd,
                rn,
                rm,
                ra,
            } => {
                check(matches!(esz, 2 | 3))?;
                let (o1, o0) = match op {
                    FMulAddOp::Fmadd => (0u32, 0u32),
                    FMulAddOp::Fmsub => (0, 1),
                    FMulAddOp::Fnmadd => (1, 0),
                    FMulAddOp::Fnmsub => (1, 1),
                };
                0x1F00_0000
                    | (esz as u32 - 2) << 22
                    | o1 << 21
                    | q(rm)? << 16
                    | o0 << 15
                    | q(ra)? << 10
                    | q(rn)? << 5
                    | q(rd)?
            }
            VFmla {
                sub,
                esz,
                rd,
                rn,
                rm,
            } => {
                check(matches!(esz, 2 | 3))?;
                0x4E20_CC00
                    | (sub as u32) << 23
                    | (esz as u32 - 2) << 22
                    | q(rm)? << 16
                    | q(rn)? << 5
                    | q(rd)?
            }
            VFmlaElem {
                sub,
                esz,
                rd,
                rn,
                rm,
                lane,
            } => {
                let opc = if sub { 0x5000u32 } else { 0x1000u32 };
                match esz {
                    2 => {
                        check(lane < 4)?;
                        let (h, l) = ((lane >> 1) as u32, (lane & 1) as u32);
                        0x4F80_0000
                            | opc
                            | (l << 21)
                            | (q(rm)? << 16)
                            | (h << 11)
                            | (q(rn)? << 5)
                            | q(rd)?
                    }
                    3 => {
                        check(lane < 2)?;
                        0x4FC0_0000
                            | opc
                            | (q(rm)? << 16)
                            | ((lane as u32) << 11)
                            | (q(rn)? << 5)
                            | q(rd)?
                    }
                    _ => return Err(EncodeError),
                }
            }
            FScalar1 {
                op, esz, rd, rn, ..
            } => {
                check(matches!(esz, 2 | 3))?;
                if matches!(op, FS1::Frecpe | FS1::Frsqrte) {
                    let base = if matches!(op, FS1::Frecpe) {
                        0x5EA1_D800
                    } else {
                        0x7EA1_D800
                    };
                    return Ok(base | (esz as u32 - 2) << 22 | q(rn)? << 5 | q(rd)?);
                }
                let opc = match op {
                    FS1::Abs => 0b000001,
                    FS1::Neg => 0b000010,
                    FS1::Sqrt => 0b000011,
                    FS1::Cvt if esz == 2 => 0b000101,
                    FS1::Cvt => 0b000100,
                    FS1::Frint32z => 0b010000,
                    FS1::Frint32x => 0b010001,
                    FS1::Frint64z => 0b010010,
                    FS1::Frint64x => 0b010011,
                    FS1::Frintn => 0b001000,
                    FS1::Frintp => 0b001001,
                    FS1::Frintm => 0b001010,
                    FS1::Frintz => 0b001011,
                    FS1::Frintx => 0b001110,
                    FS1::Frinti => 0b001111,
                    FS1::Frecpe | FS1::Frsqrte => unreachable!(),
                };
                0x1E20_4000 | (esz as u32 - 2) << 22 | opc << 15 | q(rn)? << 5 | q(rd)?
            }
            Scvtf {
                esz, sz, rd, rn, ..
            } => {
                check(matches!(esz, 2 | 3))?;
                0x1E22_0000 | sz.sf() << 31 | (esz as u32 - 2) << 22 | z(rn)? << 5 | q(rd)?
            }
            Fcvtzs { esz, sz, rd, rn } => {
                check(matches!(esz, 2 | 3))?;
                0x1E38_0000 | sz.sf() << 31 | (esz as u32 - 2) << 22 | q(rn)? << 5 | z(rd)?
            }
            Fcmp {
                esz,
                signal,
                rn,
                rm,
            } => {
                check(matches!(esz, 2 | 3))?;
                0x1E20_2000
                    | (esz as u32 - 2) << 22
                    | q(rm)? << 16
                    | q(rn)? << 5
                    | (signal as u32) << 4
            }
            Fcsel {
                esz,
                rd,
                rn,
                rm,
                cond,
            } => {
                check(matches!(esz, 2 | 3))?;
                0x1E20_0C00
                    | (esz as u32 - 2) << 22
                    | q(rm)? << 16
                    | (cond as u32) << 12
                    | q(rn)? << 5
                    | q(rd)?
            }
            Axflag => 0xD500_405F,
            MrsFp { reg, rd } => 0xD53B_4400 | ((reg == FpReg::Fpsr) as u32) << 5 | z(rd)?,
            MsrFp { reg, rn } => 0xD51B_4400 | ((reg == FpReg::Fpsr) as u32) << 5 | z(rn)?,
        })
    }
}

/// `ldr/str` with a scaled unsigned offset, else `ldur/stur`.
fn mem_plain(scaled: u32, unscaled: u32, sz: MSz, off: i32) -> R {
    let size = sz.size() << 30;
    let b = sz.bytes();
    if off >= 0 && off % b == 0 && off / b < 4096 {
        Ok(scaled | size | ((off / b) as u32) << 10)
    } else if (-256..256).contains(&off) {
        Ok(unscaled | size | ((off as u32) & 0x1ff) << 12)
    } else {
        Err(EncodeError)
    }
}

/// `ldr/str q` with a scaled offset, else `ldur/stur q`.
fn dmem(scaled: u32, unscaled: u32, off: i32) -> R {
    if off >= 0 && off % 8 == 0 && off / 8 < 4096 {
        Ok(scaled | ((off / 8) as u32) << 10)
    } else if (-256..256).contains(&off) {
        Ok(unscaled | ((off as u32) & 0x1ff) << 12)
    } else {
        Err(EncodeError)
    }
}

fn smem(scaled: u32, unscaled: u32, off: i32) -> R {
    if off >= 0 && off % 4 == 0 && off / 4 < 4096 {
        Ok(scaled | ((off / 4) as u32) << 10)
    } else if (-256..256).contains(&off) {
        Ok(unscaled | ((off as u32) & 0x1ff) << 12)
    } else {
        Err(EncodeError)
    }
}

fn qmem(scaled: u32, unscaled: u32, off: i32) -> R {
    if off >= 0 && off % 16 == 0 && off / 16 < 4096 {
        Ok(scaled | ((off / 16) as u32) << 10)
    } else if (-256..256).contains(&off) {
        Ok(unscaled | ((off as u32) & 0x1ff) << 12)
    } else {
        Err(EncodeError)
    }
}

fn pair(base: u32, off: i16, scale: i16) -> R {
    check(off % scale == 0)?;
    let i = off / scale;
    check((-64..64).contains(&i))?;
    Ok(base | ((i as u32) & 0x7f) << 15)
}

/// Instructions that load the constant `v` into `rd` (1–4 instructions).
/// `zr` is the zero register in the caller's register type.
/// Up to 4 instructions, inline (what [`mov_imm`] returns).
#[derive(Clone, Copy, Debug)]
pub struct ImmSeq<R> {
    a: [Inst<R>; 4],
    n: usize,
}

impl<R: Copy> ImmSeq<R> {
    fn one(i: Inst<R>) -> Self {
        ImmSeq { a: [i; 4], n: 1 }
    }
}

impl<R> core::ops::Deref for ImmSeq<R> {
    type Target = [Inst<R>];
    fn deref(&self) -> &[Inst<R>] {
        &self.a[..self.n]
    }
}

impl<R> IntoIterator for ImmSeq<R> {
    type Item = Inst<R>;
    type IntoIter = core::iter::Take<core::array::IntoIter<Inst<R>, 4>>;
    fn into_iter(self) -> Self::IntoIter {
        self.a.into_iter().take(self.n)
    }
}

/// Build constant `v` in `rd` (one to four instructions).
pub fn mov_imm<R: Copy>(rd: R, zr: R, v: u64, sz: Sz) -> Vec<Inst<R>> {
    mov_imm_seq(rd, zr, v, sz).to_vec()
}

/// [`mov_imm`] without a heap allocation (what lowering uses).
pub fn mov_imm_seq<R: Copy>(rd: R, zr: R, v: u64, sz: Sz) -> ImmSeq<R> {
    let v = if sz == Sz::W { v & 0xffff_ffff } else { v };
    let n = (sz.bits() / 16) as u8;
    let chunk = |i: u8| ((v >> (16 * i as u32)) & 0xffff) as u16;
    let zeros = (0..n).filter(|&i| chunk(i) == 0).count();
    let ones = (0..n).filter(|&i| chunk(i) == 0xffff).count();
    let wide = |op, imm16, hw| Inst::MovWide {
        op,
        sz,
        rd,
        imm16,
        hw,
    };
    if zeros == n as usize {
        return ImmSeq::one(wide(MovOp::Z, 0, 0));
    }
    if ones == n as usize {
        return ImmSeq::one(wide(MovOp::N, 0, 0));
    }
    if zeros < n as usize - 1 && ones < n as usize - 1 && bitmask(v, sz).is_some() {
        return ImmSeq::one(Inst::LogImm {
            op: LogOp::Orr,
            sz,
            rd,
            rn: zr,
            imm: v,
        });
    }
    let inverted = ones > zeros;
    let skip = if inverted { 0xffff } else { 0 };
    let mut out = ImmSeq::one(wide(MovOp::Z, 0, 0));
    out.n = 0;
    for i in 0..n {
        let c = chunk(i);
        if c == skip {
            continue;
        }
        out.a[out.n] = match (out.n == 0, inverted) {
            (true, true) => wide(MovOp::N, !c, i),
            (true, false) => wide(MovOp::Z, c, i),
            (false, _) => wide(MovOp::K, c, i),
        };
        out.n += 1;
    }
    out
}

#[derive(Clone, Copy, Debug)]
enum AsmItem {
    Inst(Inst<PReg>),
    Word(u32),
}

/// A tiny assembler: instructions, labels and 64-bit literal pool entries to bytes.
#[derive(Debug, Default)]
pub struct Asm {
    items: Vec<AsmItem>,
    labels: Vec<Option<u32>>,
}

impl Asm {
    pub fn new() -> Asm {
        Asm::default()
    }

    pub fn label(&mut self) -> Label {
        self.labels.push(None);
        Label(self.labels.len() as u32 - 1)
    }

    pub fn bind(&mut self, l: Label) {
        self.labels[l.0 as usize] = Some(self.offset());
    }

    pub fn push(&mut self, i: Inst<PReg>) {
        self.items.push(AsmItem::Inst(i));
    }

    /// Pad with one `nop` if needed so the next offset is 8-byte aligned.
    pub fn align8(&mut self) {
        if !self.offset().is_multiple_of(8) {
            self.push(Inst::Nop);
        }
    }

    /// Append a raw 64-bit little-endian literal (caller must ensure 8-byte alignment).
    pub fn push_u64(&mut self, v: u64) {
        debug_assert!(self.offset().is_multiple_of(8));
        self.items.push(AsmItem::Word(v as u32));
        self.items.push(AsmItem::Word((v >> 32) as u32));
    }

    /// Byte offset of a bound label.
    pub fn label_offset(&self, l: Label) -> Option<u32> {
        self.labels.get(l.0 as usize).copied().flatten()
    }

    /// Byte offset of the next instruction.
    pub fn offset(&self) -> u32 {
        self.items.len() as u32 * 4
    }

    /// Forget all instructions and labels, keeping the buffers.
    pub fn clear(&mut self) {
        self.items.clear();
        self.labels.clear();
    }

    pub fn finish(self) -> Result<Vec<u8>, EncodeError> {
        self.encode()
    }

    /// Byte offsets of the PC-relative instructions whose target label lies
    /// on the other side of `split` (one at `< split`, the other at `>= split`),
    /// ascending: what moving the code from `split` on needs patched ([`retarget`]).
    pub fn cross_refs(&self, split: u32, out: &mut Vec<u32>) {
        for (k, item) in self.items.iter().enumerate() {
            let AsmItem::Inst(ref i) = *item else {
                continue;
            };
            let at = k as u32 * 4;
            if let Some(t) = branch_label(i).and_then(|l| self.label_offset(l))
                && (at < split) != (t < split)
            {
                out.push(at);
            }
        }
    }

    /// The encoded bytes (like [`Asm::finish`], keeping `self`).
    pub fn encode(&self) -> Result<Vec<u8>, EncodeError> {
        let labels = &self.labels;
        let lookup = |l: Label| {
            labels
                .get(l.0 as usize)
                .copied()
                .flatten()
                .unwrap_or(u32::MAX / 2)
        };
        let mut out = Vec::with_capacity(self.items.len() * 4);
        for (k, item) in self.items.iter().enumerate() {
            let w = match *item {
                AsmItem::Inst(ref i) => {
                    if let Some(l) = branch_label(i)
                        && labels.get(l.0 as usize).copied().flatten().is_none()
                    {
                        return Err(EncodeError);
                    }
                    i.encode(k as u32 * 4, &lookup)?
                }
                AsmItem::Word(w) => w,
            };
            out.extend_from_slice(&w.to_le_bytes());
        }
        Ok(out)
    }
}

/// `word`, a PC-relative `b`/`bl`, `b.cond`, `cbz`/`cbnz`, `adr` or `ldr`
/// literal, with its target moved `delta` bytes, if that is still encodable.
/// `None` for any other instruction or an out-of-range target.
pub fn retarget(word: u32, delta: i64) -> Option<u32> {
    // (field shift, field bits, byte scale) of the displacement.
    let (shift, bits, scale) = if word & 0x7c00_0000 == 0x1400_0000 {
        (0, 26, 4) // b / bl
    } else if [
        (0xff00_0010, 0x5400_0000),
        (0x7e00_0000, 0x3400_0000),
        (0x3b00_0000, 0x1800_0000),
    ]
    .iter()
    .any(|&(mask, op)| word & mask == op)
    {
        (5, 19, 4) // b.cond, cbz / cbnz, load (literal) GPR and SIMD&FP
    } else if word & 0x7e00_0000 == 0x3600_0000 {
        (5, 14, 4) // tbz / tbnz
    } else if word & 0x9f00_0000 == 0x1000_0000 {
        // adr: immhi:immlo, byte-scaled.
        let imm = (((word >> 5) & 0x7_ffff) << 2) | ((word >> 29) & 3);
        let d = ((imm << 11) as i32 >> 11) as i64 + delta;
        if !(-(1 << 20)..(1 << 20)).contains(&d) {
            return None;
        }
        let d = d as u32 & 0x1f_ffff;
        return Some((word & !0x60ff_ffe0) | ((d & 3) << 29) | ((d >> 2) << 5));
    } else {
        return None;
    };
    if delta % scale != 0 {
        return None;
    }
    let mask = (1u32 << bits) - 1;
    let field = (word >> shift) & mask;
    let old = ((field << (32 - bits)) as i32 >> (32 - bits)) as i64;
    let d = old + delta / scale;
    let lim = 1i64 << (bits - 1);
    (-lim..lim)
        .contains(&d)
        .then(|| (word & !(mask << shift)) | ((d as u32 & mask) << shift))
}

fn branch_label<T>(i: &Inst<T>) -> Option<Label> {
    match i {
        Inst::B(l) | Inst::Bl(l) | Inst::Bcond(_, l) => Some(*l),
        Inst::Cbz { target, .. }
        | Inst::Tbz { target, .. }
        | Inst::Adr { target, .. }
        | Inst::LdrLit { target, .. } => Some(*target),
        _ => None,
    }
}

#[cfg(test)]
pub(crate) mod tests;
