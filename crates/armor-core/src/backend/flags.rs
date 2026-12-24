//! Lazy flags: conditions, single flag bits and the exit edge format (NZCV
//! with x86 CF in C; PF/AF as bytes in the `CpuState`), computed from a
//! flags value's producer only where something reads them.

use super::a64::{AddOp, AluOp, Cond, CsOp, Inst, LogOp, MSz, Shift, Sz};
use super::lower::{Form, Lower, imm12, sz_of};
use super::{MInst, Reg, STATE, ZR};
use crate::Error;
use crate::ir::{BinOp, Cc, Flag, FlagOp, FlagSet, Gpr, Op, Ty, Value};
use crate::state;

fn internal(what: &str) -> Error {
    Error::Internal(alloc::format!("flags: {what}"))
}

impl Lower<'_> {
    /// The flags value that supplies `flag` for `f` (looking through merges).
    /// A shift by CL keeps the old flag when the new one is the same value
    /// (rotates' SF/ZF/PF/AF) or undefined (every shift's AF).
    pub(super) fn src(&self, mut f: Value, flag: Flag) -> Value {
        loop {
            match self.f.op(f) {
                Op::FlagsMerge { mask, new, old } => f = if mask.has(flag) { new } else { old },
                Op::FlagsSel { new, old, .. }
                    if (flag == Flag::Af && self.af_undefined(new))
                        || self.src(new, flag) == self.src(old, flag) =>
                {
                    f = old
                }
                _ => return f,
            }
        }
    }

    /// The producer leaves AF undefined (SDM): logic ops and shifts.
    fn af_undefined(&self, f: Value) -> bool {
        matches!(
            self.f.op(self.src(f, Flag::Af)),
            Op::Flags {
                op: FlagOp::Logic | FlagOp::Shl | FlagOp::Shr | FlagOp::Sar | FlagOp::Shrd,
                ..
            }
        )
    }

    /// One flag-setting instruction puts this producer's SF/ZF/CF/OF in NZCV.
    /// ADC/SBB lowered to ADCS/SBCS count only while NZCV still holds them
    /// (their carry-in may be gone).
    pub(super) fn direct(&self, f: Value) -> bool {
        match self.f.op(f) {
            Op::GetFlags
            | Op::Param(..)
            | Op::Flags {
                op:
                    FlagOp::Add
                    | FlagOp::Sub
                    | FlagOp::Logic
                    | FlagOp::FCmp { .. }
                    | FlagOp::FCmpCold { .. },
                ..
            } => true,
            Op::Flags {
                op: FlagOp::Adc | FlagOp::Sbb,
                ..
            } => self.held(f).is_some(),
            _ => false,
        }
    }

    /// ADCS/SBCS flags: direct only while held.
    fn held_only(&self, f: Value) -> bool {
        matches!(
            self.f.op(f),
            Op::Flags {
                op: FlagOp::Adc | FlagOp::Sbb,
                ..
            }
        )
    }

    /// NZCV's form when it holds `f`.
    pub(super) fn held(&self, f: Value) -> Option<Form> {
        self.nzcv.filter(|&(x, _)| x == f).map(|(_, form)| form)
    }

    /// Make NZCV hold the raw `fcmp(e)` result of the float compare `f`.
    /// Running the compare again only sets the same sticky status bits.
    pub(super) fn fcmp(&mut self, f: Value) -> Result<(), Error> {
        if self.nzcv == Some((f, Form::Fcmp)) {
            return Ok(());
        }
        self.leave_x87_fp();
        let (esz, signal, cold, a, b) = match self.f.op(f) {
            Op::Flags {
                op: FlagOp::FCmp { esz, signal },
                a,
                b,
                ..
            } => (esz, signal, false, a, b),
            Op::Flags {
                op: FlagOp::FCmpCold { esz },
                a,
                b,
                ..
            } => (esz, false, true, a, b),
            _ => return Err(internal("not a float compare")),
        };
        let (rn, rm) = (self.val(a)?, self.val(b)?);
        let saved_fpsr = if cold {
            // Cold speculative rebuild behind `FlagsSel`: preserve `FPSR` so an
            // untaken arm's `sNaN` operand never sets `FPSR.IOC` (`MXCSR.IE`).
            let s = self.new_v();
            self.emit(Inst::MrsFp {
                rd: s,
                reg: super::a64::FpReg::Fpsr,
            });
            Some(s)
        } else {
            None
        };
        self.emit(Inst::Fcmp {
            esz,
            signal,
            rn,
            rm,
        });
        if let Some(s) = saved_fpsr {
            self.emit(Inst::MsrFp {
                reg: super::a64::FpReg::Fpsr,
                rn: s,
            });
        }
        self.nzcv = Some((f, Form::Fcmp));
        Ok(())
    }

    /// Emit the NZCV transform turning raw `fcmp` flags into `Form::Sub`
    /// (`Z = ZF`, `C = !CF`, `N = V = 0`). Uses `axflag` on FlagM2, or a
    /// zero-GPR 3-instruction `b.vc; ccmp; rmif` sequence without `mrs`/`msr`.
    pub(super) fn emit_fcmp_axflag_seq(&mut self) {
        if self.feat().flagm2 {
            self.emit(Inst::Axflag);
        } else {
            // `fcmp` outputs: == (0110), > (0010), < (1000), unord (0011).
            // If ordered (`vc`), skip `ccmp`; if unordered (`vs`), `ccmp ..., vc`
            // forces `NZCV = #4` (`0100`). Then `rmif xzr, #0, #9` clears N and V
            // (`==` -> 0110, `>` -> 0010, `<` -> 0000, `unord` -> 0100).
            let ordered = self.label();
            self.emit(Inst::Bcond(Cond::Vc, ordered));
            self.emit(Inst::CcmpImm {
                sz: Sz::W,
                rn: ZR,
                imm5: 0,
                nzcv: 4,
                cond: Cond::Vc,
            });
            self.out.push(MInst::Label(ordered));
            self.emit(Inst::Rmif {
                rn: ZR,
                rot: 0,
                mask: 9,
            });
        }
    }

    /// NZCV in `Sub` form for a float compare: AXFLAG makes Z = ZF
    /// (equal or unordered), C = !CF, N = V = 0 (SF = OF = 0).
    pub(super) fn fcmp_axflag(&mut self, f: Value) -> Result<Form, Error> {
        self.fcmp(f)?;
        self.emit_fcmp_axflag_seq();
        self.nzcv = Some((f, Form::Sub));
        Ok(Form::Sub)
    }

    /// Make NZCV hold the direct producer `f`.
    pub(super) fn ensure_nzcv(&mut self, f: Value) -> Result<Form, Error> {
        if let Some((x, form)) = self.nzcv
            && x == f
        {
            return Ok(form);
        }
        if let Some((x, form, _)) = self.const_zero_flags
            && x == f
        {
            self.alu_to(AluOp::Subs, Sz::X, ZR, ZR, ZR, Shift::Lsl, 0);
            self.nzcv = Some((f, form));
            return Ok(form);
        }
        let form = match self.f.op(f) {
            Op::GetFlags | Op::Param(..) => {
                let e = self.ensure_saved_nzcv(f)?;
                self.emit(Inst::MsrNzcv { rn: e });
                Form::Add
            }
            Op::Flags {
                op: FlagOp::Add,
                a,
                b,
                r,
            } => {
                self.flag_arith(false, a, b, r)?;
                Form::Add
            }
            Op::Flags {
                op: FlagOp::Sub,
                a,
                b,
                r,
            } => {
                self.flag_arith(true, a, b, r)?;
                Form::Sub
            }
            Op::Flags {
                op: FlagOp::FCmp { .. } | FlagOp::FCmpCold { .. },
                ..
            } => {
                self.fcmp(f)?;
                Form::Fcmp
            }
            Op::Flags {
                op: FlagOp::Logic,
                r,
                ..
            } => {
                let ty = self.f.ty(r);
                let rr = self.val(r)?;
                if ty.bits() >= 32 {
                    self.alu_to(AluOp::Ands, sz_of(ty), ZR, rr, rr, Shift::Lsl, 0);
                } else {
                    // `0 + (r << (32 - bits))`: sets N = sign, Z = low-bits-zero, C = V = 0.
                    self.alu_to(
                        AluOp::Adds,
                        Sz::W,
                        ZR,
                        ZR,
                        rr,
                        Shift::Lsl,
                        (32 - ty.bits()) as u8,
                    );
                }
                Form::Add
            }
            _ => return Err(internal("not a direct producer")),
        };
        self.nzcv = Some((f, form));
        Ok(form)
    }

    /// Inside a cold loop exit/yield/fault stub, recover `a = r - b` (Add) or
    /// `a = r + b` (Sub) when `a` is an overwritten entry guest home so `r = a +/- b`
    /// can reuse `a`'s home in place on the hot path instead of extending `a`'s live
    /// range solely for cold flag reconstruction.
    fn cold_arith_lhs(&mut self, sub: bool, a: Value, b: Value, r: Value) -> Result<Reg, Error> {
        let want_bin = if sub { BinOp::Sub } else { BinOp::Add };
        if self.in_loop_cold_exit
            && a != b
            && matches!(self.f.ty(a), Ty::I32 | Ty::I64)
            && matches!(self.f.op(a), Op::GetReg(g) if g != Gpr::RSP)
            && matches!(self.f.op(r), Op::Bin(op, x, y) if op == want_bin && x == a && y == b)
            && self.vreg[r.0 as usize].is_some()
            && (self.vreg[b.0 as usize].is_some() || self.konst(b).is_some())
        {
            let sz = sz_of(self.f.ty(a));
            let rr = self.val(r)?;
            if let Some((i, lsl12)) = self.konst(b).and_then(imm12) {
                let d = self.new_v();
                self.emit(Inst::AddImm {
                    op: if sub { AddOp::Add } else { AddOp::Sub },
                    sz,
                    rd: d,
                    rn: rr,
                    imm12: i,
                    lsl12,
                });
                return Ok(d);
            }
            let rb = self.val(b)?;
            return Ok(self.alu(if sub { AluOp::Add } else { AluOp::Sub }, sz, rr, rb));
        }
        self.val(a)
    }

    /// `adds/subs zr, a, b` at the operation width (narrow: shifted to the top).
    fn flag_arith(&mut self, sub: bool, a: Value, b: Value, r: Value) -> Result<(), Error> {
        let ty = self.f.ty(a);
        let bits = ty.bits();
        let ra = self.cold_arith_lhs(sub, a, b, r)?;
        let op = if sub { AluOp::Subs } else { AluOp::Adds };
        if bits >= 32 {
            let sz = sz_of(ty);
            let sp_rn =
                (sz == Sz::X && self.cur_sp_matches(a)).then_some(Reg::P(super::a64::PReg::SP));
            let rn_imm = sp_rn.unwrap_or(ra);
            let k_eff = self.konst(b).map(|c| c & ty.mask());
            if let Some((i, lsl12)) = k_eff.and_then(imm12).filter(|_| rn_imm != ZR) {
                self.emit(Inst::AddImm {
                    op: if sub { AddOp::Subs } else { AddOp::Adds },
                    sz,
                    rd: ZR,
                    rn: rn_imm,
                    imm12: i,
                    lsl12,
                });
            } else if let Some(c) = k_eff.filter(|&c| c != 0 && rn_imm != ZR)
                && let Some((i, lsl12)) = imm12(c.wrapping_neg() & ty.mask())
            {
                // `adds zr, ra, -k` == `subs zr, ra, #k` (Form::Add) and
                // `subs zr, ra, -k` == `adds zr, ra, #k` (Form::Sub): exact N/Z/C/V
                // for all `1 <= k <= 0xfff000 < 2^(bits-1)`.
                self.emit(Inst::AddImm {
                    op: if sub { AddOp::Adds } else { AddOp::Subs },
                    sz,
                    rd: ZR,
                    rn: rn_imm,
                    imm12: i,
                    lsl12,
                });
            } else {
                let rb = self.val(b)?;
                self.alu_to(op, sz, ZR, ra, rb, Shift::Lsl, 0);
            }
        } else {
            let s = 32 - bits;
            // `cmp ax, 3`: `cmp (a << 16), #0x30, lsl #12` when `b << s` encodes.
            let kimm = self
                .konst(b)
                .and_then(|c| imm12((c & ty.mask()) << s))
                .filter(|_| ra != ZR);
            if let Some((i, lsl12)) = kimm {
                let t = self.lsl_w(ra, s);
                self.emit(Inst::AddImm {
                    op: if sub { AddOp::Subs } else { AddOp::Adds },
                    sz: Sz::W,
                    rd: ZR,
                    rn: t,
                    imm12: i,
                    lsl12,
                });
                return Ok(());
            }
            let rb = self.val(b)?;
            let t = self.lsl_w(ra, s);
            self.alu_to(op, Sz::W, ZR, t, rb, Shift::Lsl, s as u8);
        }
        Ok(())
    }

    /// ARM condition that is true when x86 `cc` holds for flags `f`.
    pub(super) fn cond_flags(&mut self, f: Value, cc: Cc) -> Result<Cond, Error> {
        let (pos, neg) = cc.positive();
        let fin = |c: Cond| if neg { c.invert() } else { c };
        if pos == Cc::P {
            let s = self.src(f, Flag::Pf);
            // PF = unordered = ARM V straight after the compare.
            if let Op::Flags {
                op: FlagOp::FCmp { .. } | FlagOp::FCmpCold { .. },
                ..
            } = self.f.op(s)
            {
                self.fcmp(s)?;
                return Ok(fin(Cond::Vs));
            }
            if let Op::Flags { op, r, .. } = self.f.op(s)
                && !matches!(op, FlagOp::Raw | FlagOp::Mul | FlagOp::PTest)
            {
                let rr = self.val(r)?;
                let t = self.parity_odd(rr);
                if t == ZR {
                    return self.const_cond(true, neg);
                }
                self.emit(Inst::LogImm {
                    op: LogOp::Ands,
                    sz: Sz::W,
                    rd: ZR,
                    rn: t,
                    imm: 1,
                });
                return Ok(fin(Cond::Eq));
            }
            let b = self.bit(f, Flag::Pf)?;
            return self.test_bit(b, neg);
        }
        // Fast path for `FlagOp::PTest` on `E`/`Ne` (ZF) or `B`/`Ae` (CF): evaluate ONLY the
        // queried vector via `umaxv.4s; fmov w; cmp w, #0` (3 insns; other vector is DCE'd!).
        if matches!(pos, Cc::E | Cc::B) {
            let fl_kind = if pos == Cc::E { Flag::Zf } else { Flag::Cf };
            let s = self.src(f, fl_kind);
            if let Op::Flags {
                op: FlagOp::PTest,
                a,
                b,
                ..
            } = self.f.op(s)
            {
                let vec = if pos == Cc::E { a } else { b };
                if self.is_zero_v128(vec) {
                    return self.const_cond(true, neg);
                }
                let rv = self.val(vec)?;
                let red = self.v2(super::a64::V2Op::Umaxv, 2, true, rv);
                let w = self.new_v();
                self.emit(Inst::FmovFromV {
                    sz: Sz::W,
                    rd: w,
                    rn: red,
                });
                self.emit(Inst::AddImm {
                    op: AddOp::Subs,
                    sz: Sz::W,
                    rd: ZR,
                    rn: w,
                    imm12: 0,
                    lsl12: false,
                });
                self.nzcv = None;
                return Ok(fin(Cond::Eq));
            }
        }
        let need = pos.reads();
        let mut first: Option<Value> = None;
        let mut all_same = true;
        for &fl in &Flag::ALL {
            if need.has(fl) {
                let src = self.src(f, fl);
                match first {
                    None => first = Some(src),
                    Some(prev) if prev == src => {}
                    Some(_) => {
                        all_same = false;
                        break;
                    }
                }
            }
        }
        if let Some(s) = first
            && all_same
            && self.direct(s)
        {
            // Fast path for narrow (`I8`/`I16`) unsigned/equality compares (`je/jne/jb/jae/jbe/ja`)
            // when both operands are zero-extended or fit `imm12`: single `cmp wa, #imm/wb`
            // without shifting to bit 31 (sets `self.nzcv = None` so `SF`/`OF` aren't misread).
            if matches!(pos, Cc::E | Cc::B | Cc::Be)
                && self.nzcv.map(|(x, _)| x) != Some(s)
                && let Op::Flags {
                    op: FlagOp::Sub,
                    a,
                    b,
                    ..
                } = self.f.op(s)
                && self.f.ty(a).bits() < 32
            {
                let ty = self.f.ty(a);
                let mask = ty.mask();
                let a_zx = self.zx[a.0 as usize] || self.konst(a).is_some_and(|c| c <= mask);
                if a_zx {
                    if let Some(kb) = self.konst(b).map(|c| c & mask)
                        && let Some((i, lsl12)) = imm12(kb)
                    {
                        let ra = self.val(a)?;
                        if ra != ZR {
                            self.emit(Inst::AddImm {
                                op: AddOp::Subs,
                                sz: Sz::W,
                                rd: ZR,
                                rn: ra,
                                imm12: i,
                                lsl12,
                            });
                            self.nzcv = None;
                            let c = match pos {
                                Cc::E => Cond::Eq,
                                Cc::B => Cond::Lo,
                                _ => Cond::Ls,
                            };
                            return Ok(fin(c));
                        }
                    } else if self.zx[b.0 as usize] || self.konst(b).is_some_and(|c| c <= mask) {
                        let (ra, rb) = (self.val(a)?, self.val(b)?);
                        self.alu_to(AluOp::Subs, Sz::W, ZR, ra, rb, Shift::Lsl, 0);
                        self.nzcv = None;
                        let c = match pos {
                            Cc::E => Cond::Eq,
                            Cc::B => Cond::Lo,
                            _ => Cond::Ls,
                        };
                        return Ok(fin(c));
                    }
                }
            }
            let mut form = self.ensure_nzcv(s)?;
            if form == Form::Fcmp {
                // CF = less or unordered (N != V); CF|ZF adds equal; SF = OF = 0 always.
                match pos {
                    Cc::B => return Ok(fin(Cond::Lt)),
                    Cc::Be => return Ok(fin(Cond::Le)),
                    Cc::O | Cc::S | Cc::L => return self.const_cond(false, neg),
                    _ => form = self.fcmp_axflag(s)?,
                }
            }
            if pos == Cc::Be && form == Form::Add {
                self.emit(Inst::Cfinv);
                form = Form::Sub;
                self.nzcv = Some((s, form));
            }
            let c = match (pos, form) {
                (Cc::O, _) => Cond::Vs,
                (Cc::E, _) => Cond::Eq,
                (Cc::S, _) => Cond::Mi,
                (Cc::L, _) => Cond::Lt,
                (Cc::Le, _) => Cond::Le,
                (Cc::B, Form::Add) => Cond::Hs,
                (Cc::B, Form::Sub) => Cond::Lo,
                (Cc::Be, Form::Sub) => Cond::Ls,
                _ => return Err(internal("condition mapping")),
            };
            return Ok(fin(c));
        }
        let v = match pos {
            Cc::O => self.bit(f, Flag::Of)?,
            Cc::B => self.bit(f, Flag::Cf)?,
            Cc::E => self.bit(f, Flag::Zf)?,
            Cc::S => self.bit(f, Flag::Sf)?,
            Cc::Be => {
                let c = self.bit(f, Flag::Cf)?;
                let z = self.bit(f, Flag::Zf)?;
                self.alu(AluOp::Orr, Sz::W, c, z)
            }
            Cc::L => {
                let s = self.bit(f, Flag::Sf)?;
                let o = self.bit(f, Flag::Of)?;
                self.alu(AluOp::Eor, Sz::W, s, o)
            }
            _ => {
                let z = self.bit(f, Flag::Zf)?;
                let s = self.bit(f, Flag::Sf)?;
                let o = self.bit(f, Flag::Of)?;
                let l = self.alu(AluOp::Eor, Sz::W, s, o);
                self.alu(AluOp::Orr, Sz::W, z, l)
            }
        };
        self.test_bit(v, neg)
    }

    /// Condition for "the 0/1 register `b` is 1" (negated when `neg`).
    fn test_bit(&mut self, b: Reg, neg: bool) -> Result<Cond, Error> {
        if b == ZR {
            return self.const_cond(false, neg);
        }
        self.emit(Inst::AddImm {
            op: AddOp::Subs,
            sz: Sz::W,
            rd: ZR,
            rn: b,
            imm12: 0,
            lsl12: false,
        });
        Ok(if neg { Cond::Eq } else { Cond::Ne })
    }

    /// A condition with a known value: compare ZR with itself.
    fn const_cond(&mut self, value: bool, neg: bool) -> Result<Cond, Error> {
        self.alu_to(AluOp::Subs, Sz::W, ZR, ZR, ZR, Shift::Lsl, 0);
        Ok(if value != neg { Cond::Eq } else { Cond::Ne })
    }

    /// Bit 0 = XOR of the low 8 bits of `r` (x86 PF is its inverse).
    fn parity_odd(&mut self, r: Reg) -> Reg {
        if r == ZR {
            return ZR;
        }
        let mut t = r;
        for sh in [4u8, 2, 1] {
            let d = self.new_v();
            self.alu_to(AluOp::Eor, Sz::W, d, t, t, Shift::Lsr, sh);
            t = d;
        }
        t
    }

    fn parity_even(&mut self, r: Reg) -> Reg {
        let o = self.parity_odd(r);
        if o == ZR {
            return self.mov_const(1, Sz::W);
        }
        let t = self.logimm(LogOp::Eor, Sz::W, o, 1);
        self.logimm(LogOp::And, Sz::W, t, 1)
    }

    fn msb(&mut self, r: Reg, bits: u32) -> Reg {
        let sz = if bits == 64 { Sz::X } else { Sz::W };
        self.ubfx(sz, r, bits - 1, 1)
    }

    /// One flag of `f` as 0/1 in a register (ZR for a constant 0).
    pub(super) fn bit(&mut self, f: Value, flag: Flag) -> Result<Reg, Error> {
        let s = self.src(f, flag);
        if let Some(r) = self.bits_get((s.0, flag as u8)) {
            return Ok(r);
        }
        let r = self.bit_of(s, flag)?;
        self.bits_insert((s.0, flag as u8), r);
        Ok(r)
    }

    fn bit_of(&mut self, s: Value, flag: Flag) -> Result<Reg, Error> {
        if let Some((x, form, af_nonzero)) = self.const_zero_flags
            && x == s
        {
            let one = match flag {
                Flag::Zf | Flag::Pf => true,
                Flag::Sf | Flag::Of => false,
                Flag::Cf => form == Form::Add,
                Flag::Af => af_nonzero,
            };
            return Ok(if one { self.mov_const(1, Sz::W) } else { ZR });
        }
        match self.f.op(s) {
            Op::FlagsSel { count, new, old } => {
                let n = self.bit(new, flag)?;
                let o = self.bit(old, flag)?;
                let rc = self.val(count)?;
                if rc == ZR {
                    return Ok(o);
                }
                self.cmp0(count, rc);
                let d = self.new_v();
                self.emit(Inst::Csel {
                    op: CsOp::Csel,
                    sz: Sz::W,
                    rd: d,
                    rn: n,
                    rm: o,
                    cond: Cond::Ne,
                });
                Ok(d)
            }
            Op::GetFlags | Op::Param(..) => {
                let e = self.ensure_saved_nzcv(s)?;
                Ok(match flag {
                    Flag::Cf => self.ubfx(Sz::X, e, 29, 1),
                    Flag::Zf => self.ubfx(Sz::X, e, 30, 1),
                    Flag::Sf => self.ubfx(Sz::X, e, 31, 1),
                    Flag::Of => self.ubfx(Sz::X, e, 28, 1),
                    Flag::Pf => {
                        let b = self.load_byte(state::PF);
                        self.parity_even(b)
                    }
                    Flag::Af => {
                        let b = self.load_byte(state::AF);
                        self.ubfx(Sz::W, b, 4, 1)
                    }
                })
            }
            Op::Flags { op, a, b, r } => self.producer_bit(s, op, a, b, r, flag),
            _ => Err(internal("not a flags value")),
        }
    }

    fn load_byte(&mut self, off: u32) -> Reg {
        let d = self.new_v();
        self.emit(Inst::Ld {
            sz: MSz::B,
            rt: d,
            rn: Reg::P(STATE),
            off: off as i32,
            acq: false,
        });
        d
    }

    fn producer_bit(
        &mut self,
        s: Value,
        op: FlagOp,
        a: Value,
        b: Value,
        r: Value,
        flag: Flag,
    ) -> Result<Reg, Error> {
        let ty = self.f.ty(a);
        let bits = ty.bits();
        let sz = sz_of(ty);
        use Flag::*;
        use FlagOp as F;
        Ok(match (op, flag) {
            (F::Raw, fl) => {
                if fl.pos() >= bits {
                    ZR
                } else {
                    let ra = self.val(a)?;
                    self.ubfx(sz, ra, fl.pos(), 1)
                }
            }
            (F::Mul, Cf | Of) => self.val(a)?,
            (F::Mul, _) => ZR,
            (F::PTest, Zf | Cf) => {
                let vec = if flag == Zf { a } else { b };
                if self.is_zero_v128(vec) {
                    self.mov_const(1, Sz::W)
                } else {
                    let rv = self.val(vec)?;
                    let red = self.v2(super::a64::V2Op::Umaxv, 2, true, rv);
                    let w = self.new_v();
                    self.emit(Inst::FmovFromV {
                        sz: Sz::W,
                        rd: w,
                        rn: red,
                    });
                    self.emit(Inst::AddImm {
                        op: AddOp::Subs,
                        sz: Sz::W,
                        rd: ZR,
                        rn: w,
                        imm12: 0,
                        lsl12: false,
                    });
                    self.cset(Cond::Eq)
                }
            }
            (F::PTest, _) => ZR,
            (F::Adc | F::Sbb, Zf | Sf | Cf | Of) if self.held(s).is_some() => {
                let form = self.held(s).unwrap_or(Form::Add);
                self.cset(match (flag, form) {
                    (Zf, _) => Cond::Eq,
                    (Sf, _) => Cond::Mi,
                    (Of, _) => Cond::Vs,
                    (_, Form::Sub) => Cond::Lo,
                    _ => Cond::Hs,
                })
            }
            (F::FCmp { .. } | F::FCmpCold { .. }, Pf) => {
                self.fcmp(s)?;
                self.cset(Cond::Vs)
            }
            (F::FCmp { .. } | F::FCmpCold { .. }, Sf | Of) => ZR,
            (F::FCmp { .. } | F::FCmpCold { .. }, Cf) => {
                self.fcmp(s)?;
                self.cset(Cond::Lt)
            }
            (F::FCmp { .. } | F::FCmpCold { .. }, Zf) => {
                self.fcmp_axflag(s)?;
                self.cset(Cond::Eq)
            }
            (_, Pf) => {
                let rr = self.val(r)?;
                self.parity_even(rr)
            }
            (F::Add | F::Sub | F::Adc | F::Sbb, Af) => {
                // Exact constant-AF identities:
                // - Add/Sub with `(c & 0xf) == 0`: zero carry/borrow across bit 3 -> AF = 0.
                // - Add/Sub with `(c & 0xf) == 8`: carry/borrow across bit 3 == !r[3] (Add) / r[3] (Sub).
                // - Any Add/Sub/Adc/Sbb with const `c`: bit 4 only depends on `c & 0x10`.
                if matches!(op, F::Add | F::Sub) && self.konst(b).is_some_and(|c| (c & 0xf) == 0) {
                    ZR
                } else if matches!(op, F::Add | F::Sub)
                    && self.konst(b).is_some_and(|c| (c & 0xf) == 8)
                {
                    let rr = self.val(r)?;
                    if op == F::Add {
                        if rr == ZR {
                            self.mov_const(1, Sz::W)
                        } else {
                            let b3 = self.ubfx(Sz::W, rr, 3, 1);
                            self.logimm(LogOp::Eor, Sz::W, b3, 1)
                        }
                    } else if rr == ZR {
                        ZR
                    } else {
                        self.ubfx(Sz::W, rr, 3, 1)
                    }
                } else {
                    let ra = self.val(a)?;
                    let t = match self.konst(b) {
                        Some(c) if (c & 0x10) == 0 => ra,
                        Some(_) => self.logimm(LogOp::Eor, Sz::X, ra, 0x10),
                        None => self.eor_val(ra, b)?,
                    };
                    let rr = self.val(r)?;
                    let t = if t == rr {
                        ZR
                    } else if t == ZR {
                        rr
                    } else {
                        self.alu(AluOp::Eor, Sz::X, t, rr)
                    };
                    if t == ZR {
                        ZR
                    } else {
                        self.ubfx(Sz::W, t, 4, 1)
                    }
                }
            }
            (_, Af) => ZR,
            (F::Logic, Cf | Of) => ZR,
            (F::Add | F::Sub | F::Logic, _) => {
                let form = self.ensure_nzcv(s)?;
                let c = match (flag, form) {
                    (Zf, _) => Cond::Eq,
                    (Sf, _) => Cond::Mi,
                    (Of, _) => Cond::Vs,
                    (_, Form::Add) => Cond::Hs,
                    (_, Form::Sub) => Cond::Lo,
                    (_, Form::Fcmp) => return Err(internal("float compare form")),
                };
                self.cset(c)
            }
            (_, Zf) => {
                let rr = self.val(r)?;
                if bits >= 32 {
                    self.alu_to(AluOp::Ands, sz, ZR, rr, rr, Shift::Lsl, 0);
                } else {
                    let rn = self.not_zr(rr);
                    self.emit(Inst::LogImm {
                        op: LogOp::Ands,
                        sz: Sz::W,
                        rd: ZR,
                        rn,
                        imm: ty.mask(),
                    });
                }
                self.cset(Cond::Eq)
            }
            (_, Sf) => {
                let rr = self.val(r)?;
                self.msb(rr, bits)
            }
            (F::Adc, Cf) => {
                let (ra, rb, rr) = (self.val(a)?, self.val(b)?, self.val(r)?);
                let t1 = self.alu(AluOp::And, sz, ra, rb);
                let t2 = self.alu(AluOp::Orr, sz, ra, rb);
                let t2 = self.alu(AluOp::Bic, sz, t2, rr);
                let t = self.alu(AluOp::Orr, sz, t1, t2);
                self.msb(t, bits)
            }
            (F::Adc, Of) => {
                let (ra, rb, rr) = (self.val(a)?, self.val(b)?, self.val(r)?);
                let t1 = self.alu(AluOp::Eor, sz, ra, rr);
                let t2 = self.alu(AluOp::Eor, sz, rb, rr);
                let t = self.alu(AluOp::And, sz, t1, t2);
                self.msb(t, bits)
            }
            (F::Sbb, Cf) => {
                let (ra, rb, rr) = (self.val(a)?, self.val(b)?, self.val(r)?);
                let t1 = self.alu(AluOp::Bic, sz, rb, ra);
                let t2 = self.alu(AluOp::Orn, sz, rb, ra);
                let t2 = self.alu(AluOp::And, sz, t2, rr);
                let t = self.alu(AluOp::Orr, sz, t1, t2);
                self.msb(t, bits)
            }
            (F::Sbb, Of) => {
                let (ra, rb, rr) = (self.val(a)?, self.val(b)?, self.val(r)?);
                let t1 = self.alu(AluOp::Eor, sz, ra, rb);
                let t2 = self.alu(AluOp::Eor, sz, ra, rr);
                let t = self.alu(AluOp::And, sz, t1, t2);
                self.msb(t, bits)
            }
            (F::Shl, Cf) => match self.konst(b) {
                Some(n) => {
                    let n = n as u32;
                    if n == 0 || n > bits {
                        ZR
                    } else {
                        let ra = self.val(a)?;
                        self.ubfx(sz, ra, bits - n, 1)
                    }
                }
                None => {
                    let rb = self.val(b)?;
                    if bits < 64 {
                        let za = self.zext64(a)?;
                        let d = self.new_v();
                        self.emit(Inst::ShiftV {
                            op: Shift::Lsl,
                            sz: Sz::X,
                            rd: d,
                            rn: za,
                            rm: rb,
                        });
                        self.ubfx(Sz::X, d, bits, 1)
                    } else {
                        // LSRV takes the count mod 64: -n is 64 - n for n in 1..=63.
                        let ra = self.val(a)?;
                        let t = self.alu(AluOp::Sub, Sz::W, ZR, rb);
                        let d = self.new_v();
                        self.emit(Inst::ShiftV {
                            op: Shift::Lsr,
                            sz: Sz::X,
                            rd: d,
                            rn: ra,
                            rm: t,
                        });
                        self.ubfx(Sz::X, d, 0, 1)
                    }
                }
            },
            (F::Shl, Of) => {
                let rr = self.val(r)?;
                let m = self.msb(rr, bits);
                let c = self.bit(s, Cf)?;
                self.alu(AluOp::Eor, Sz::W, m, c)
            }
            (F::Shr | F::Sar | F::Shrd, Cf) => {
                let signed = op == F::Sar;
                match self.konst(b) {
                    Some(n) => {
                        let n = n as u32;
                        if n == 0 || (n > bits && !signed) {
                            ZR
                        } else {
                            let ra = self.val(a)?;
                            self.ubfx(sz, ra, (n - 1).min(bits - 1), 1)
                        }
                    }
                    None => {
                        let rb = self.val(b)?;
                        let x = if signed {
                            self.sext64(a)?
                        } else {
                            self.zext64(a)?
                        };
                        let t = self.new_v();
                        let rn = self.not_zr(rb);
                        self.emit(Inst::AddImm {
                            op: AddOp::Sub,
                            sz: Sz::W,
                            rd: t,
                            rn,
                            imm12: 1,
                            lsl12: false,
                        });
                        let d = self.new_v();
                        self.emit(Inst::ShiftV {
                            op: if signed { Shift::Asr } else { Shift::Lsr },
                            sz: Sz::X,
                            rd: d,
                            rn: x,
                            rm: t,
                        });
                        self.ubfx(Sz::X, d, 0, 1)
                    }
                }
            }
            (F::Shr, Of) => {
                let ra = self.val(a)?;
                self.msb(ra, bits)
            }
            (F::Sar, Of) => ZR,
            (F::Shrd, Of) => {
                let (ra, rr) = (self.val(a)?, self.val(r)?);
                let m = self.msb(rr, bits);
                let n = self.msb(ra, bits);
                self.alu(AluOp::Eor, Sz::W, m, n)
            }
            (F::Rol, Cf) => {
                let rr = self.val(r)?;
                self.ubfx(sz, rr, 0, 1)
            }
            (F::Rol, Of) => {
                let rr = self.val(r)?;
                let m = self.msb(rr, bits);
                let l = self.bit(s, Cf)?;
                self.alu(AluOp::Eor, Sz::W, m, l)
            }
            (F::Ror, Cf) => {
                let rr = self.val(r)?;
                self.msb(rr, bits)
            }
            (F::Ror, Of) => {
                let rr = self.val(r)?;
                let m = self.bit(s, Cf)?;
                let n = self.ubfx(sz, rr, bits - 2, 1);
                self.alu(AluOp::Eor, Sz::W, m, n)
            }
        })
    }

    /// PF byte for a float compare: 0 (PF = 1) when unordered, else 1.
    pub(super) fn store_fcmp_pf(&mut self, f: Value) -> Result<(), Error> {
        self.fcmp(f)?;
        let t = self.cset(Cond::Vc);
        self.store_byte(t, state::PF);
        Ok(())
    }

    /// PF and AF bytes for a float compare in one halfword store: PF (200) gets
    /// `vc` (0 if unordered, else 1) and AF (201) gets 0 from the upper byte of `cset`.
    pub(super) fn store_fcmp_pf_af(&mut self, f: Value) -> Result<(), Error> {
        self.fcmp(f)?;
        let t = self.cset(Cond::Vc);
        self.emit(Inst::St {
            sz: MSz::H,
            rt: t,
            rn: Reg::P(STATE),
            off: state::PF as i32,
            rel: false,
        });
        Ok(())
    }

    /// LAHF/PUSHF: the six flags in RFLAGS layout.
    pub(super) fn flags_bits(&mut self, f: Value) -> Result<Reg, Error> {
        let mut acc = ZR;
        for fl in Flag::ALL {
            let b = self.bit(f, fl)?;
            if b == ZR {
                continue;
            }
            let d = self.new_v();
            self.alu_to(AluOp::Orr, Sz::X, d, acc, b, Shift::Lsl, fl.pos() as u8);
            acc = d;
        }
        Ok(acc)
    }

    /// Store whichever of PF/AF `demand` requires for flags `f`.
    pub(super) fn flags_pf_af_for_demand(
        &mut self,
        f: Value,
        demand: FlagSet,
    ) -> Result<(), Error> {
        let want_pf = demand.has(Flag::Pf);
        let want_af = demand.has(Flag::Af);
        let ps = self.src(f, Flag::Pf);
        let afs = self.src(f, Flag::Af);
        if want_pf
            && want_af
            && ps == afs
            && !self.stored[ps.0 as usize]
            && matches!(
                self.f.op(ps),
                Op::Flags {
                    op: FlagOp::FCmp { .. } | FlagOp::FCmpCold { .. },
                    ..
                }
            )
        {
            return self.store_fcmp_pf_af(ps);
        }
        if want_pf && !self.stored[ps.0 as usize] {
            self.store_pf_src(ps)?;
        }
        if want_af && !self.stored[afs.0 as usize] {
            self.store_af_src(afs)?;
        }
        Ok(())
    }

    /// PF byte: any byte with the right parity; the result's low byte when there is one.
    fn store_pf_src(&mut self, ps: Value) -> Result<(), Error> {
        match self.f.op(ps) {
            Op::Flags {
                op: FlagOp::FCmp { .. } | FlagOp::FCmpCold { .. },
                ..
            } => self.store_fcmp_pf(ps)?,
            Op::GetFlags
            | Op::Param(..)
            | Op::Flags {
                op: FlagOp::Mul, ..
            } => {}
            Op::Flags {
                op: FlagOp::Raw, ..
            } => {
                let b = self.bit(ps, Flag::Pf)?;
                let t = if b == ZR {
                    self.mov_const(1, Sz::W)
                } else {
                    self.logimm(LogOp::Eor, Sz::W, b, 1)
                };
                self.store_byte(t, state::PF);
            }
            Op::Flags {
                op: FlagOp::PTest, ..
            } => {
                // PTEST clears PF -> store odd-parity byte 1.
                let one = self.mov_const(1, Sz::W);
                self.store_byte(one, state::PF);
            }
            Op::Flags { r, .. } => {
                let rr = self.val(r)?;
                self.store_byte(rr, state::PF);
            }
            Op::FlagsSel { .. } => {
                let b = self.pf_byte(ps)?;
                self.store_byte(b, state::PF);
            }
            _ => return Err(internal("PF source")),
        }
        Ok(())
    }

    /// AF byte: bit 4 is AF. Undefined AF (logic, shifts) keeps the old byte.
    fn store_af_src(&mut self, afs: Value) -> Result<(), Error> {
        if let Some((x, _, af_nonzero)) = self.const_zero_flags
            && x == afs
        {
            if af_nonzero {
                let t = self.mov_const(0x10, Sz::W);
                self.store_byte(t, state::AF);
            } else {
                self.store_byte(ZR, state::AF);
            }
            return Ok(());
        }
        match self.f.op(afs) {
            Op::Flags {
                op: op @ (FlagOp::Add | FlagOp::Sub | FlagOp::Adc | FlagOp::Sbb),
                a,
                b,
                r,
            } => {
                // Exact constant-AF identities on Add/Sub:
                // - `(c & 0xf) == 0`: no carry/borrow crosses bit 3 -> AF = 0.
                // - `(c & 0xf) == 8`: AF = !r[3] (`Add`, `orn wTmp, wzr, wR, lsl #1`)
                //   or `r[3]` (`Sub`, `lsl wTmp, wR, #1`) with zero reads of `a`.
                if matches!(op, FlagOp::Add | FlagOp::Sub)
                    && let Some(c) = self.konst(b)
                {
                    if (c & 0xf) == 0 {
                        self.store_byte(ZR, state::AF);
                        return Ok(());
                    }
                    if (c & 0xf) == 8 {
                        let rr = self.val(r)?;
                        let t = if op == FlagOp::Add {
                            let d = self.new_v();
                            self.alu_to(AluOp::Orn, Sz::W, d, ZR, rr, Shift::Lsl, 1);
                            d
                        } else if rr == ZR {
                            ZR
                        } else {
                            self.lsl_w(rr, 1)
                        };
                        self.store_byte(t, state::AF);
                        return Ok(());
                    }
                }
                // Unwrap unmaterialized `a = Add/Sub(x, k)` with `(k & 0xf) == 0`
                // into an already-live `x`: no carry/borrow enters bit 4, so
                // `a[4] == x[4] ^ ((k >> 4) & 1)`.
                let mut a_eff = a;
                let mut flip_b4 = false;
                while self.vreg[a_eff.0 as usize].is_none()
                    && let Op::Bin(BinOp::Add | BinOp::Sub, x, kv) = self.f.op(a_eff)
                    && let Some(k) = self.konst(kv)
                    && (k & 0xf) == 0
                    && self.vreg[x.0 as usize].is_some()
                {
                    flip_b4 ^= ((k >> 4) & 1) != 0;
                    a_eff = x;
                }
                let ra = if a_eff != a {
                    self.val(a_eff)?
                } else {
                    match op {
                        FlagOp::Add => self.cold_arith_lhs(false, a, b, r)?,
                        FlagOp::Sub => self.cold_arith_lhs(true, a, b, r)?,
                        _ => self.val(a)?,
                    }
                };
                // Only bit 4 of `CpuState.af` is read: for any constant `c`,
                // `(a ^ c ^ r)[4]` reduces to `(a ^ r)[4]` or `(a ^ 0x10 ^ r)[4]`,
                // never materialising `c`.
                let t = match self.konst(b) {
                    Some(c) => {
                        if (((c >> 4) & 1) != 0) ^ flip_b4 {
                            self.logimm(LogOp::Eor, Sz::X, ra, 0x10)
                        } else {
                            ra
                        }
                    }
                    None => {
                        let base = if flip_b4 {
                            self.logimm(LogOp::Eor, Sz::X, ra, 0x10)
                        } else {
                            ra
                        };
                        self.eor_val(base, b)?
                    }
                };
                let rr = self.val(r)?;
                let t = if t == rr {
                    ZR
                } else if t == ZR {
                    rr
                } else {
                    self.alu(AluOp::Eor, Sz::X, t, rr)
                };
                self.store_byte(t, state::AF);
            }
            Op::Flags {
                op: FlagOp::Raw, a, ..
            } => {
                let ra = self.val(a)?;
                self.store_byte(ra, state::AF);
            }
            Op::FlagsSel { .. } => {
                let b = self.bit(afs, Flag::Af)?;
                let t = self.lsl_w(b, 4);
                self.store_byte(t, state::AF);
            }
            Op::Flags {
                op: FlagOp::FCmp { .. } | FlagOp::FCmpCold { .. } | FlagOp::PTest,
                ..
            } => self.store_byte(ZR, state::AF),
            _ => {}
        }
        Ok(())
    }

    /// Write flags `f` in the edge format before an exit.
    pub(super) fn flags_edge(&mut self, f: Value) -> Result<(), Error> {
        self.flags_edge_for_demand(f, FlagSet::ALL)
    }

    /// Write whichever bits of flags `f` `demand` requires into the edge format
    /// (NZCV with x86 CF in C, plus `CpuState.pf`/`.af` when demanded).
    pub(super) fn flags_edge_for_demand(&mut self, f: Value, demand: FlagSet) -> Result<(), Error> {
        if demand.0 == 0 {
            return Ok(());
        }
        let need_nzcv =
            (demand.0 & (FlagSet::CF.0 | FlagSet::ZF.0 | FlagSet::SF.0 | FlagSet::OF.0)) != 0;
        if matches!(self.f.op(f), Op::GetFlags | Op::Param(..)) {
            if need_nzcv {
                match self.nzcv {
                    Some((x, Form::Add)) if x == f => {}
                    Some((x, Form::Sub)) if x == f => {
                        if demand.has(Flag::Cf) {
                            self.emit(Inst::Cfinv);
                            self.nzcv = Some((f, Form::Add));
                        }
                    }
                    _ => {
                        self.ensure_nzcv(f)?;
                    }
                }
            }
            return Ok(());
        }
        if let Op::FlagsSel { count, new, old } = self.f.op(f) {
            return self.flags_edge_sel(f, count, new, old, demand);
        }
        self.flags_pf_af_for_demand(f, demand)?;
        if need_nzcv {
            let form = self.edge_nzcv(f, demand)?;
            self.nzcv = (demand == FlagSet::ALL).then_some((f, form));
        }
        Ok(())
    }

    /// Shift/rotate by CL at an exit or merge: establish `old` in PF/AF/NZCV,
    /// then branch over the update with `cbz count, skip` (no `mrs`/`msr`/`csel`
    /// and no duplicate `cmp count, #0`).
    fn flags_edge_sel(
        &mut self,
        f: Value,
        count: Value,
        new: Value,
        old: Value,
        demand: FlagSet,
    ) -> Result<(), Error> {
        let rc = if self.f.ty(count).bits() < 32 {
            self.widen32(count, false)?
        } else {
            self.val(count)?
        };
        if rc == ZR {
            return self.flags_edge_for_demand(old, demand);
        }
        let need_nzcv =
            (demand.0 & (FlagSet::CF.0 | FlagSet::ZF.0 | FlagSet::SF.0 | FlagSet::OF.0)) != 0;
        // `new`'s PF/AF may be the `CpuState` bytes themselves (entry flags or
        // a flags param, e.g. a deferred join's select): `old`'s stores below
        // overwrite them, so read them first and put them back for `new`.
        let in_state = |l: &Self, s: Value| matches!(l.f.op(s), Op::GetFlags | Op::Param(..));
        let pf_new = self.src(new, Flag::Pf);
        let keep_pf =
            (demand.has(Flag::Pf) && pf_new != self.src(old, Flag::Pf) && in_state(self, pf_new))
                .then(|| self.load_byte(state::PF));
        let af_new = self.src(new, Flag::Af);
        let keep_af = (demand.has(Flag::Af)
            && af_new != self.src(old, Flag::Af)
            && !self.af_undefined(new)
            && in_state(self, af_new))
        .then(|| self.load_byte(state::AF));
        self.flags_edge_for_demand(old, demand)?;
        // Save live NZCV before `SkipBegin` so it dominates `skip` and is not
        // lost when `saved` restores `saved_nzcv` after `SkipEnd`.
        self.save_live_nzcv();
        let skip = self.label();
        self.emit(Inst::Cbz {
            nz: false,
            sz: sz_of(self.f.ty(count)),
            rt: rc,
            target: skip,
        });
        let mark = self.undo_begin();
        self.out.push(MInst::SkipBegin);
        if let Some(b) = keep_pf {
            self.store_byte(b, state::PF);
        } else if demand.has(Flag::Pf)
            && pf_new != self.src(old, Flag::Pf)
            && !self.stored[pf_new.0 as usize]
        {
            self.store_pf_src(pf_new)?;
        }
        if let Some(b) = keep_af {
            self.store_byte(b, state::AF);
        } else if demand.has(Flag::Af)
            && af_new != self.src(old, Flag::Af)
            && !self.af_undefined(new)
            && !self.stored[af_new.0 as usize]
        {
            self.store_af_src(af_new)?;
        }
        if need_nzcv {
            let order = [Flag::Zf, Flag::Sf, Flag::Cf, Flag::Of];
            let kept = order.map(|fl| self.src(new, fl) == self.src(old, fl));
            if kept.iter().all(|&k| k) {
                // All four NZCV bits already match `old`.
            } else if kept.iter().any(|&k| k) {
                let mut patches = [(ZR, 0u8, 0u8); 4];
                let mut n_patches = 0usize;
                for (i, &fl) in order.iter().enumerate() {
                    if !kept[i] {
                        patches[n_patches] = self.rmif_patch(new, fl)?;
                        n_patches += 1;
                    }
                }
                if self.nzcv == Some((old, Form::Add)) {
                    for &(rn, rot, mask) in &patches[..n_patches] {
                        self.emit(Inst::Rmif { rn, rot, mask });
                    }
                } else {
                    self.edge_nzcv(new, demand)?;
                }
            } else {
                self.edge_nzcv(new, demand)?;
            }
        }
        self.out.push(MInst::SkipEnd);
        self.out.push(MInst::Label(skip));
        self.undo_restore(mark);
        if need_nzcv {
            self.nzcv = Some((f, Form::Add));
        }
        self.cmp0 = None;
        Ok(())
    }

    /// A register whose low byte has PF's parity for flags `f`.
    fn pf_byte(&mut self, f: Value) -> Result<Reg, Error> {
        let s = self.src(f, Flag::Pf);
        if let Some((x, _, _)) = self.const_zero_flags
            && x == s
        {
            return Ok(ZR);
        }
        Ok(match self.f.op(s) {
            Op::GetFlags | Op::Param(..) => self.load_byte(state::PF),
            Op::Flags { op, r, .. }
                if !matches!(
                    op,
                    FlagOp::Raw
                        | FlagOp::Mul
                        | FlagOp::FCmp { .. }
                        | FlagOp::FCmpCold { .. }
                        | FlagOp::PTest
                ) =>
            {
                self.val(r)?
            }
            Op::FlagsSel { count, new, old } => {
                let n = self.pf_byte(new)?;
                let o = self.pf_byte(old)?;
                let rc = self.val(count)?;
                if rc == ZR {
                    return Ok(o);
                }
                self.cmp0(count, rc);
                let d = self.new_v();
                self.emit(Inst::Csel {
                    op: CsOp::Csel,
                    sz: Sz::W,
                    rd: d,
                    rn: n,
                    rm: o,
                    cond: Cond::Ne,
                });
                d
            }
            _ => {
                let b = self.bit(s, Flag::Pf)?;
                if b == ZR {
                    self.mov_const(1, Sz::W)
                } else {
                    self.logimm(LogOp::Eor, Sz::W, b, 1)
                }
            }
        })
    }

    /// `cmp count, #0` at the count's width (skipped if NZCV already holds it).
    fn cmp0(&mut self, count: Value, rc: Reg) {
        if self.cmp0 == Some(count) {
            return;
        }
        self.emit(Inst::AddImm {
            op: AddOp::Subs,
            sz: sz_of(self.f.ty(count)),
            rd: ZR,
            rn: rc,
            imm12: 0,
            lsl12: false,
        });
        self.cmp0 = Some(count);
    }

    /// Direct-rotated `(rn, rot, mask)` for `Rmif` patching flag `fl` of `f`
    /// without an intermediate `ubfx` whenever the bit sits directly in a
    /// source/result GPR.
    fn rmif_patch(&mut self, f: Value, fl: Flag) -> Result<(Reg, u8, u8), Error> {
        let (base_rot, mask) = match fl {
            Flag::Sf => (61u8, 8u8),
            Flag::Zf => (62u8, 4u8),
            Flag::Cf => (63u8, 2u8),
            _ => (0u8, 1u8),
        };
        let rot_of = |bit: u32| ((bit as u8).wrapping_add(base_rot)) & 63;
        let s = self.src(f, fl);
        // Only try direct-bit extraction when `bit()` wasn't already cached.
        if self.bits_get((s.0, fl as u8)).is_none()
            && let Op::Flags { op, a, b, r } = self.f.op(s)
        {
            let bits = self.f.ty(a).bits();
            use Flag::*;
            use FlagOp as F;
            let direct_bit: Option<(Value, u32)> = match (op, fl) {
                (F::Raw, _) if fl.pos() < bits => Some((a, fl.pos())),
                (F::Raw, _) => return Ok((ZR, 0, mask)),
                (F::Shl, Cf) => match self.konst(b) {
                    Some(n) => {
                        let n = n as u32;
                        if n == 0 || n > bits {
                            return Ok((ZR, 0, mask));
                        }
                        Some((a, bits - n))
                    }
                    None => None,
                },
                (F::Shr | F::Sar | F::Shrd, Cf) => match self.konst(b) {
                    Some(n) => {
                        let n = n as u32;
                        if n == 0 || (n > bits && op != F::Sar) {
                            return Ok((ZR, 0, mask));
                        }
                        Some((a, (n - 1).min(bits - 1)))
                    }
                    None => None,
                },
                (F::Shr, Of) => Some((a, bits - 1)),
                (F::Sar, Of)
                | (F::Logic, Cf | Of)
                | (F::FCmp { .. } | F::FCmpCold { .. }, Sf | Of) => {
                    return Ok((ZR, 0, mask));
                }
                (F::Rol, Cf) => Some((r, 0)),
                (F::Ror, Cf) => Some((r, bits - 1)),
                (F::Shl | F::Shr | F::Sar | F::Shrd | F::Rol | F::Ror | F::Adc | F::Sbb, Sf)
                    if self.held(s).is_none() =>
                {
                    Some((r, bits - 1))
                }
                _ => None,
            };
            if let Some((val, pos)) = direct_bit {
                if let Some(c) = self.konst(val) {
                    if ((c >> pos) & 1) == 0 {
                        return Ok((ZR, 0, mask));
                    }
                } else {
                    let rn = self.val(val)?;
                    return Ok((rn, rot_of(pos), mask));
                }
            }
        }
        let r = self.bit(f, fl)?;
        Ok((r, base_rot, mask))
    }

    /// NZCV in the edge format (C = x86 CF when `CF` is demanded) for flags `f`.
    fn edge_nzcv(&mut self, f: Value, demand: FlagSet) -> Result<Form, Error> {
        let order = [Flag::Zf, Flag::Sf, Flag::Cf, Flag::Of];
        let srcs = order.map(|fl| self.src(f, fl));
        let need_cf = demand.has(Flag::Cf);
        // A shift by CL: the new flags, then one CSEL of all of NZCV
        // against the old ones when the count is 0.
        if srcs.iter().all(|&x| x == srcs[0])
            && let Op::FlagsSel { count, new, old } = self.f.op(srcs[0])
        {
            let rc = self.val(count)?;
            if rc == ZR {
                return self.edge_nzcv(old, demand);
            }
            let old_r = match self.f.op(old) {
                Op::GetFlags | Op::Param(..) => self.ensure_saved_nzcv(old)?,
                _ => {
                    self.edge_nzcv(old, FlagSet::ALL)?;
                    let d = self.new_v();
                    self.emit(Inst::MrsNzcv { rd: d });
                    d
                }
            };
            self.edge_nzcv(new, FlagSet::ALL)?;
            let new_r = self.new_v();
            self.emit(Inst::MrsNzcv { rd: new_r });
            self.cmp0(count, rc);
            let d = self.new_v();
            self.emit(Inst::Csel {
                op: CsOp::Csel,
                sz: Sz::X,
                rd: d,
                rn: new_r,
                rm: old_r,
                cond: Cond::Ne,
            });
            self.emit(Inst::MsrNzcv { rn: d });
            self.nzcv = None;
            return Ok(Form::Add);
        }
        // NZCV: one producer when possible, else patch single flags in with RMIF.
        // Pick the base from the first demanded flag in `order`.
        let first_dem = order
            .iter()
            .enumerate()
            .find(|&(_, &fl)| demand.has(fl))
            .map(|(i, _)| srcs[i])
            .unwrap_or(srcs[0]);
        let base = Some(first_dem).filter(|&s| {
            self.direct(s)
                && (!self.held_only(s)
                    || order.iter().enumerate().all(|(i, &fl)| {
                        !demand.has(fl)
                            || srcs[i] == s
                            || matches!(self.f.op(srcs[i]), Op::GetFlags | Op::Param(..))
                    }))
        });
        // A shift's SF/ZF come from its result: TST it, patch CF/OF.
        let tst = match (base, self.f.op(srcs[0])) {
            (
                None,
                Op::Flags {
                    op: FlagOp::Shl | FlagOp::Shr | FlagOp::Sar | FlagOp::Shrd,
                    r,
                    ..
                },
            ) if (demand.has(Flag::Zf) || demand.has(Flag::Sf)) && srcs[1] == srcs[0] => Some(r),
            _ => None,
        };
        let mut patches = [(ZR, 0u8, 0u8); 4];
        let mut npatches = 0usize;
        // Flags kept from region entry or a Flags block param: one RMIF per source.
        let mut saved_masks = [(Value(0), 0u8); 4];
        let mut nsaved = 0usize;
        // `FlagOp::Raw` (SAHF/POPF) holds ZF at bit 6 and SF at bit 7, matching
        // ARM64 NZCV Z (bit 2) and N (bit 3): merge both into one `rmif ra, #4, #12`.
        let raw_sf_zf = demand.has(Flag::Zf)
            && demand.has(Flag::Sf)
            && tst.is_none()
            && srcs[0] == srcs[1]
            && Some(srcs[0]) != base
            && matches!(self.f.op(srcs[0]), Op::Flags { op: FlagOp::Raw, a, .. } if self.f.ty(a).bits() > 7);
        if raw_sf_zf && let Op::Flags { a, .. } = self.f.op(srcs[0]) {
            let rn = self.val(a)?;
            patches[npatches] = (rn, 4, 12);
            npatches += 1;
        }
        for (i, &fl) in order.iter().enumerate() {
            if !demand.has(fl)
                || Some(srcs[i]) == base
                || (tst.is_some() && i < 2)
                || (raw_sf_zf && i < 2)
            {
                continue;
            }
            if matches!(self.f.op(srcs[i]), Op::GetFlags | Op::Param(..)) {
                let bit = match fl {
                    Flag::Sf => 8,
                    Flag::Zf => 4,
                    Flag::Cf => 2,
                    _ => 1,
                };
                if let Some((_, m)) = saved_masks[..nsaved]
                    .iter_mut()
                    .find(|(v, _)| *v == srcs[i])
                {
                    *m |= bit;
                } else {
                    saved_masks[nsaved] = (srcs[i], bit);
                    nsaved += 1;
                }
            } else {
                patches[npatches] = self.rmif_patch(f, fl)?;
                npatches += 1;
            }
        }
        let mut out_form = Form::Add;
        if let Some(b) = base {
            match self.ensure_nzcv(b)? {
                Form::Add => {}
                Form::Sub => {
                    if need_cf {
                        self.emit(Inst::Cfinv);
                    } else {
                        out_form = Form::Sub;
                    }
                }
                Form::Fcmp => {
                    self.fcmp_axflag(b)?;
                    if need_cf {
                        self.emit(Inst::Cfinv);
                    } else {
                        out_form = Form::Sub;
                    }
                }
            }
        }
        if let Some(r) = tst {
            let ty = self.f.ty(r);
            let rr = self.val(r)?;
            if ty.bits() >= 32 {
                self.alu_to(AluOp::Ands, sz_of(ty), ZR, rr, rr, Shift::Lsl, 0);
            } else {
                self.alu_to(
                    AluOp::Adds,
                    Sz::W,
                    ZR,
                    ZR,
                    rr,
                    Shift::Lsl,
                    (32 - ty.bits()) as u8,
                );
            }
        }
        for &(sv, mask) in &saved_masks[..nsaved] {
            let e = self.ensure_saved_nzcv(sv)?;
            self.emit(Inst::Rmif {
                rn: e,
                rot: 28,
                mask,
            });
        }
        for &(rn, rot, mask) in &patches[..npatches] {
            self.emit(Inst::Rmif { rn, rot, mask });
        }
        Ok(out_form)
    }
}
