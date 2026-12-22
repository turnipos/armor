//! INT3/INT n, non-temporal stores, CPUID (the table in
//! [`crate::cpuid`]), RDTSC/RDTSCP and XGETBV. PAUSE and PREFETCH* are
//! hints with no architectural effect and translate to nothing.

use super::{Flow, Tr};
use crate::Error;
use crate::cpuid::{XCR0, XCR0_AVX};
use crate::ir::{
    BinOp, Cast, ExitKind, FlagOp, HostReg, IntCc, Op, Ordering, Term, TrapKind, Ty, Value, X87Ctrl,
};
use alloc::vec;
use alloc::vec::Vec;
use iced_x86::{Instruction, Mnemonic as M, Register};

impl Tr {
    /// INT3 and INT 3 are a #BP trap after the instruction, INT1 (`F1`,
    /// ICEBP) a #DB trap after it (Windows: `EXCEPTION_SINGLE_STEP`). Any
    /// other vector is a #GP at the instruction in user mode; the runtime
    /// reads the bytes for Windows' INT 29h (fast fail) and INT 2Ch/2Dh, as
    /// Wine does.
    pub(super) fn interrupt(&mut self, i: &Instruction) -> Result<Flow, Error> {
        let (kind, pc) = if i.mnemonic() == M::Int1 {
            (TrapKind::SingleStep, i.next_ip())
        } else if i.mnemonic() == M::Int3 || i.immediate8() == 3 {
            (TrapKind::Breakpoint, i.next_ip())
        } else {
            (TrapKind::Protection, i.ip())
        };
        self.exit(ExitKind::Trap { kind, pc });
        Ok(Flow::End)
    }

    /// MOVNTI/MOVNTPS/MOVNTPD/MOVNTDQ: weakly-ordered WC stores on x86
    /// (Intel SDM Vol. 3A §12.10.2), relaxed under `Policy::Proven` via
    /// `PROOF_NONTEMPORAL`. The 16-byte forms need alignment.
    pub(super) fn movnt(&mut self, i: &Instruction, m: M) -> Result<(), Error> {
        if m == M::Movnti {
            let v = self.read_src(i, 1)?;
            let a = self.addr(i)?;
            let s = self.store(a, v);
            self.mark_nontemporal(s);
            return Ok(());
        }
        let s = Self::xmm_reg(i, i.op1_register())?;
        let a = self.m128(i, true)?;
        let v = self.xmm_val(s);
        let st = self.store(a, v);
        self.mark_nontemporal(st);
        Ok(())
    }

    /// CPUID from [`crate::cpuid`]: a select chain on EAX (and ECX for
    /// leaves with subleaves), folded when EAX/ECX are known.
    pub(super) fn cpuid(&mut self) -> Result<(), Error> {
        let i = &Instruction::default();
        let eax = self.read_reg(i, Register::EAX)?;
        let ecx = self.read_reg(i, Register::ECX)?;
        let known = |t: &Tr, v: Value| match t.f.op(v) {
            Op::Const(c) => Some(c as u32),
            _ => None,
        };
        let tbl = crate::cpuid::table(self.avx);
        let crypto_ecx1 = crate::cpuid::leaf1_ecx_crypto(self.aes, self.pmull);
        let crypto_ebx7 = crate::cpuid::leaf7_ebx_crypto(self.sha);
        let ncpu = self.cpu_count.max(1);
        let out: [Value; 4] = match (known(self, eax), known(self, ecx)) {
            (Some(leaf), sub)
                if (leaf != 4
                    && leaf != 0x0b
                    && tbl.iter().all(|e| e.0 != leaf || e.1.is_none()))
                    || sub.is_some() =>
            {
                let r = crate::cpuid::query_full(
                    leaf,
                    sub.unwrap_or(0),
                    self.avx,
                    self.aes,
                    self.pmull,
                    self.sha,
                    ncpu,
                );
                r.map(|x| self.konst(Ty::I32, x as u64))
            }
            _ => {
                let e64 = self.cast(Cast::Zext, eax, Ty::I64);
                let c64 = self.cast(Cast::Zext, ecx, Ty::I64);
                let k32 = self.konst(Ty::I64, 32);
                let hi = self.bin(BinOp::Shl, e64, k32);
                let key = self.bin(BinOp::Or, hi, c64);
                let zero = self.konst(Ty::I32, 0);
                let mut out = [zero; 4];
                let topo_entries = [
                    (4u32, Some(0u32), crate::cpuid::leaf4(0, ncpu)),
                    (4, Some(1), crate::cpuid::leaf4(1, ncpu)),
                    (4, Some(2), crate::cpuid::leaf4(2, ncpu)),
                    (4, Some(3), crate::cpuid::leaf4(3, ncpu)),
                    (0x0b, Some(0), crate::cpuid::leaf0b(0, ncpu)),
                    (0x0b, Some(1), crate::cpuid::leaf0b(1, ncpu)),
                ];
                let mut emit_entry = |t: &mut Self, leaf: u32, sub: Option<u32>, vals: [u32; 4]| {
                    let c = match sub {
                        Some(s) => {
                            let k = t.konst(Ty::I64, (leaf as u64) << 32 | s as u64);
                            t.push(Op::Icmp(IntCc::Eq, key, k), Ty::B1)
                        }
                        None => {
                            let k = t.konst(Ty::I32, leaf as u64);
                            t.push(Op::Icmp(IntCc::Eq, eax, k), Ty::B1)
                        }
                    };
                    for (o, v) in out.iter_mut().zip(vals) {
                        if v != 0 {
                            let k = t.konst(Ty::I32, v as u64);
                            *o = t.push(Op::Select(c, k, *o), Ty::I32);
                        }
                    }
                };
                for &(leaf, sub, mut vals) in tbl {
                    if leaf == 1 {
                        vals[1] = (vals[1] & !0x00ff_0000) | ((ncpu as u32) << 16);
                        vals[2] |= crypto_ecx1;
                        if ncpu > 1 {
                            vals[3] |= crate::cpuid::edx1::HTT;
                        }
                    } else if leaf == 7 && sub == Some(0) {
                        vals[1] |= crypto_ebx7;
                    } else if leaf == 0x8000_0008 {
                        vals[2] = (ncpu as u32 - 1) & 0xff;
                    }
                    emit_entry(self, leaf, sub, vals);
                }
                for (leaf, sub, vals) in topo_entries {
                    emit_entry(self, leaf, sub, vals);
                }
                out
            }
        };
        for (r, v) in [Register::EAX, Register::EBX, Register::ECX, Register::EDX]
            .into_iter()
            .zip(out)
        {
            self.write_reg(i, r, v)?;
        }
        Ok(())
    }

    /// LDMXCSR: reserved bits (31:16) raise #GP; else MXCSR and FPCR change.
    /// Ends the region so any exception-mask change takes effect on the next
    /// region (for `#XM` checks).
    pub(super) fn ldmxcsr(&mut self, i: &Instruction) -> Result<Flow, Error> {
        let a = self.addr(i)?;
        let v = self.load(a, Ty::I32);
        let k = self.konst(Ty::I32, 0xffff_0000);
        let r = self.bin(BinOp::And, v, k);
        let z = self.konst(Ty::I32, 0);
        let bad = self.push(Op::Icmp(IntCc::Ne, r, z), Ty::B1);
        self.side_exit(
            bad,
            ExitKind::Trap {
                kind: TrapKind::Protection,
                pc: i.ip(),
            },
        );
        // Pin the flags first: a float compare's flags are rebuilt lazily by
        // re-running it, which after this would see the new DAZ/FTZ and
        // raise its status flags into the new MXCSR.
        let f = self.cur_flags();
        let bits = self.push(Op::FlagsBits(f), Ty::I64);
        self.flags = Some(self.flags_op(FlagOp::Raw, bits, bits, bits));
        self.push(Op::SetMxcsr(v), Ty::Unit);
        self.exit(ExitKind::Direct {
            target: i.next_ip(),
            backedge: false,
        });
        Ok(Flow::End)
    }

    /// STMXCSR: MXCSR with the status flags raised so far.
    pub(super) fn stmxcsr(&mut self, i: &Instruction) -> Result<(), Error> {
        let a = self.addr(i)?;
        let v = self.push(Op::GetMxcsr, Ty::I32);
        self.store(a, v);
        Ok(())
    }

    /// Add a constant byte offset `d` to `base` (no-op when `d == 0`).
    fn add_off(&mut self, base: Value, d: u64) -> Value {
        if d == 0 {
            base
        } else {
            let k = self.konst(Ty::I64, d);
            self.bin(BinOp::Add, base, k)
        }
    }

    /// Memory operand address with a `#GP` alignment check (`(addr & align_mask) != 0`).
    fn aligned_mem(&mut self, i: &Instruction, align_mask: u64) -> Result<Value, Error> {
        let a = self.addr(i)?;
        let m = self.konst(Ty::I64, align_mask);
        let t = self.bin(BinOp::And, a, m);
        let z = self.konst(Ty::I64, 0);
        let bad = self.push(Op::Icmp(IntCc::Ne, t, z), Ty::B1);
        self.side_exit(
            bad,
            ExitKind::Trap {
                kind: TrapKind::Protection,
                pc: i.ip(),
            },
        );
        Ok(a)
    }

    /// `(val & mask) != 0` as `Ty::B1`.
    fn bit_nonzero(&mut self, val: Value, mask: u64) -> Value {
        let m = self.konst(Ty::I64, mask);
        let t = self.bin(BinOp::And, val, m);
        let z = self.konst(Ty::I64, 0);
        self.push(Op::Icmp(IntCc::Ne, t, z), Ty::B1)
    }

    /// Emit `if cond { then_fn(self) }` as a diamond with strict topological block order.
    fn if_branch(&mut self, cond: Value, then_fn: impl FnOnce(&mut Self)) {
        let src = self.cur;
        let b_then = self.f.new_block();
        let b_skip = self.f.new_block();
        self.f.blocks[src.0 as usize].term = Some(Term::BrIf {
            cond,
            then: b_then,
            els: b_skip,
        });
        self.cur = b_then;
        then_fn(self);
        let end_then = self.cur;
        let b_merge = self.f.new_block();
        self.f.blocks[end_then.0 as usize].term = Some(Term::Br(b_merge, Vec::new()));
        self.f.blocks[b_skip.0 as usize].term = Some(Term::Br(b_merge, Vec::new()));
        self.cur = b_merge;
    }

    /// Store the x87 legacy save area (`FCW`, `FSW`, abridged `FTW`, `FIP`, zeroed `FOP`/`FDP`
    /// at `+0..+24`, and `ST0..ST7` binary80 at `+32..+160`), leaving `+24..+32` untouched.
    fn save_x87_legacy(&mut self, a: Value, is64: bool) {
        // Ensures lazy x87 FP mode flushes pending `FPSR.IOC` before reading `X87_FSW`.
        self.push(Op::X87LeaveFp, Ty::Unit);
        let fcw = self.push(Op::GetX87Ctrl(X87Ctrl::Fcw), Ty::I16);
        let fsw = self.push(Op::GetX87Ctrl(X87Ctrl::Fsw), Ty::I16);
        let ftw = self.push(Op::GetX87Ctrl(X87Ctrl::Ftw), Ty::I16);
        let fip = self.push(Op::GetX87Ctrl(X87Ctrl::Fip), Ty::I64);
        let mmx_mask = self.push(Op::GetX87Ctrl(X87Ctrl::MmxMask), Ty::I16);
        let fcw64 = self.cast(Cast::Zext, fcw, Ty::I64);
        let fsw64 = self.cast(Cast::Zext, fsw, Ty::I64);
        let ftw64 = self.cast(Cast::Zext, ftw, Ty::I64);
        let mmx64 = self.cast(Cast::Zext, mmx_mask, Ty::I64);
        let k1 = self.konst(Ty::I64, 1);
        let k2 = self.konst(Ty::I64, 2);
        let k4 = self.konst(Ty::I64, 4);
        let k16 = self.konst(Ty::I64, 16);
        let k32 = self.konst(Ty::I64, 32);
        let ftw_sh1 = self.bin(BinOp::Lshr, ftw64, k1);
        let both = self.bin(BinOp::And, ftw64, ftw_sh1);
        let k5555 = self.konst(Ty::I64, 0x5555);
        // Bit 2*p is 1 iff physical slot p is non-empty (tag != 0b11).
        let not_emp = self.bin(BinOp::Xor, both, k5555);
        let not_emp = self.bin(BinOp::And, not_emp, k5555);
        let s1 = self.bin(BinOp::Lshr, not_emp, k1);
        let x1 = self.bin(BinOp::Or, not_emp, s1);
        let k3333 = self.konst(Ty::I64, 0x3333);
        let x1 = self.bin(BinOp::And, x1, k3333);
        let s2 = self.bin(BinOp::Lshr, x1, k2);
        let x2 = self.bin(BinOp::Or, x1, s2);
        let k0f0f = self.konst(Ty::I64, 0x0f0f);
        let x2 = self.bin(BinOp::And, x2, k0f0f);
        let s4 = self.bin(BinOp::Lshr, x2, k4);
        let x3 = self.bin(BinOp::Or, x2, s4);
        let k00ff = self.konst(Ty::I64, 0x00ff);
        let abridged = self.bin(BinOp::And, x3, k00ff);

        let fsw_sh = self.bin(BinOp::Shl, fsw64, k16);
        let abr_sh = self.bin(BinOp::Shl, abridged, k32);
        let hdr = self.bin(BinOp::Or, fcw64, fsw_sh);
        let hdr = self.bin(BinOp::Or, hdr, abr_sh);
        let z64 = self.konst(Ty::I64, 0);
        let fip_out = if is64 {
            fip
        } else {
            let fip32 = self.cast(Cast::Trunc, fip, Ty::I32);
            self.cast(Cast::Zext, fip32, Ty::I64)
        };
        self.store(a, hdr);
        let p8 = self.add_off(a, 8);
        self.store(p8, fip_out);
        let p16 = self.add_off(a, 16);
        self.store(p16, z64);

        // ST0..ST7 (32..160): 8 × 16 bytes in logical stack order (TOP + k) & 7.
        let k11 = self.konst(Ty::I64, 11);
        let k7 = self.konst(Ty::I64, 7);
        let kffff = self.konst(Ty::I16, 0xffff);
        let fsw_top = self.bin(BinOp::Lshr, fsw64, k11);
        let top = self.bin(BinOp::And, fsw_top, k7);
        for k in 0..8u64 {
            let bits = self.x87_st_read_top_rel(top, k);
            let (f80_lo, f80_hi16) = self.x87_f64_to_f80_ir(bits);
            let p_idx = if k == 0 {
                top
            } else {
                let kk = self.konst(Ty::I64, k);
                let s = self.bin(BinOp::Add, top, kk);
                self.bin(BinOp::And, s, k7)
            };
            let mmx_sh = self.bin(BinOp::Lshr, mmx64, p_idx);
            let mmx_bit = self.bin(BinOp::And, mmx_sh, k1);
            let is_mmx = self.push(Op::Icmp(IntCc::Ne, mmx_bit, z64), Ty::B1);
            let lo = self.push(Op::Select(is_mmx, bits, f80_lo), Ty::I64);
            let hi16 = self.push(Op::Select(is_mmx, kffff, f80_hi16), Ty::I16);
            let hi64 = self.cast(Cast::Zext, hi16, Ty::I64);
            let p_lo = self.add_off(a, 32 + 16 * k);
            let p_hi = self.add_off(a, 40 + 16 * k);
            self.store(p_lo, lo);
            self.store(p_hi, hi64);
        }
    }

    /// Load the x87 legacy save header (`+0`), `FIP` (`+8`), and 8 binary80 ST slots (`+32..+160`).
    fn load_x87_legacy(
        &mut self,
        a: Value,
        is64: bool,
    ) -> (Value, Value, [Value; 8], Value, Value) {
        let hdr = self.load(a, Ty::I64);
        let p8 = self.add_off(a, 8);
        let fip = if is64 {
            self.load(p8, Ty::I64)
        } else {
            let fip32 = self.load(p8, Ty::I32);
            self.cast(Cast::Zext, fip32, Ty::I64)
        };
        let mut st_lo = [Value(0); 8];
        let mut hi_pack0 = self.konst(Ty::I64, 0);
        let mut hi_pack1 = self.konst(Ty::I64, 0);
        for (k, slot) in st_lo.iter_mut().enumerate() {
            let p_lo = self.add_off(a, 32 + 16 * k as u64);
            let p_hi = self.add_off(a, 40 + 16 * k as u64);
            *slot = self.load(p_lo, Ty::I64);
            let hi16 = self.load(p_hi, Ty::I16);
            let hi64 = self.cast(Cast::Zext, hi16, Ty::I64);
            let sh = ((k & 3) * 16) as u64;
            let shifted = if sh == 0 {
                hi64
            } else {
                let ks = self.konst(Ty::I64, sh);
                self.bin(BinOp::Shl, hi64, ks)
            };
            if k < 4 {
                hi_pack0 = self.bin(BinOp::Or, hi_pack0, shifted);
            } else {
                hi_pack1 = self.bin(BinOp::Or, hi_pack1, shifted);
            }
        }
        (hdr, fip, st_lo, hi_pack0, hi_pack1)
    }

    /// Commit loaded x87 legacy header/ST slots into `CpuState` and arm `FXRSTOR_ST`.
    fn commit_x87_legacy(
        &mut self,
        hdr: Value,
        fip: Value,
        st_lo: [Value; 8],
        hi_pack0: Value,
        hi_pack1: Value,
    ) {
        let fcw = self.cast(Cast::Trunc, hdr, Ty::I16);
        let k16 = self.konst(Ty::I64, 16);
        let fsw64 = self.bin(BinOp::Lshr, hdr, k16);
        let fsw = self.cast(Cast::Trunc, fsw64, Ty::I16);
        let k32 = self.konst(Ty::I64, 32);
        let abr_raw = self.bin(BinOp::Lshr, hdr, k32);
        let k00ff = self.konst(Ty::I64, 0x00ff);
        let abr = self.bin(BinOp::And, abr_raw, k00ff);
        let emp = self.bin(BinOp::Xor, abr, k00ff);
        let k4 = self.konst(Ty::I64, 4);
        let k2 = self.konst(Ty::I64, 2);
        let k1 = self.konst(Ty::I64, 1);
        let k0f0f = self.konst(Ty::I64, 0x0f0f);
        let k3333 = self.konst(Ty::I64, 0x3333);
        let k5555 = self.konst(Ty::I64, 0x5555);
        let s4 = self.bin(BinOp::Shl, emp, k4);
        let y1 = self.bin(BinOp::Or, emp, s4);
        let y1 = self.bin(BinOp::And, y1, k0f0f);
        let s2 = self.bin(BinOp::Shl, y1, k2);
        let y2 = self.bin(BinOp::Or, y1, s2);
        let y2 = self.bin(BinOp::And, y2, k3333);
        let s1 = self.bin(BinOp::Shl, y2, k1);
        let y3 = self.bin(BinOp::Or, y2, s1);
        let y3 = self.bin(BinOp::And, y3, k5555);
        let y3_sh = self.bin(BinOp::Shl, y3, k1);
        let ftw64 = self.bin(BinOp::Or, y3, y3_sh);
        let ftw = self.cast(Cast::Trunc, ftw64, Ty::I16);
        self.x87_invalidate();
        self.push(Op::SetX87Ctrl(X87Ctrl::Fcw, fcw), Ty::Unit);
        self.push(Op::SetX87Ctrl(X87Ctrl::Fsw, fsw), Ty::Unit);
        self.push(Op::SetX87Ctrl(X87Ctrl::Ftw, ftw), Ty::Unit);
        self.push(Op::SetX87Ctrl(X87Ctrl::Fip, fip), Ty::Unit);
        let z16 = self.konst(Ty::I16, 0);
        self.push(Op::SetX87Ctrl(X87Ctrl::MmxMask, z16), Ty::Unit);
        for (k, lo) in st_lo.into_iter().enumerate() {
            self.x87_st_write_phys(k, lo);
        }
        self.push(
            Op::SetX87Assist {
                op: crate::x87::assist_op::FXRSTOR_ST,
                arg1: hi_pack0,
                arg2: hi_pack1,
            },
            Ty::Unit,
        );
    }

    /// FXSAVE / FXSAVE64: save x87 state (FCW, FSW, abridged FTW, ST0–7 in
    /// binary80), MXCSR, MXCSR_MASK (0xffff), and XMM0–15 at SDM offsets into a
    /// 16-byte-aligned 512-byte area (bytes 416..512 untouched).
    pub(super) fn fxsave(&mut self, i: &Instruction) -> Result<(), Error> {
        let a = self.m128(i, true)?;
        self.x87_flush_and_sync_ie();
        let is64 = i.mnemonic() == iced_x86::Mnemonic::Fxsave64;
        self.save_x87_legacy(a, is64);
        let mx = self.push(Op::GetMxcsr, Ty::I32);
        let p24 = self.add_off(a, 24);
        self.store(p24, mx);
        let mx_mask = self.konst(Ty::I32, 0xffff);
        let p28 = self.add_off(a, 28);
        self.store(p28, mx_mask);
        // XMM0..XMM15 (160..416): 16 × 16 bytes (32-bit mode: XMM0..7 only;
        // 288..416 are reserved and left alone).
        let hi = self.add_off(a, 256);
        let nxmm = if self.x86 { 8 } else { 16 };
        for k in 0..nxmm {
            let d = 160 + 16 * k as u64;
            let p = if d < 256 {
                self.add_off(a, d)
            } else {
                self.add_off(hi, d - 256)
            };
            let v = self.xmm_val(k);
            self.store(p, v);
        }
        Ok(())
    }

    /// FXRSTOR / FXRSTOR64: 16-byte alignment check (#GP), load header, ST0–7,
    /// MXCSR, and XMM0–15 (all fault points before any state mutation), check
    /// MXCSR reserved bits (#GP), then restore MXCSR, x87 control/tags, XMM0–15,
    /// and exit via `X87Assist(FXRSTOR_ST)` to decode the 8 binary80 ST slots.
    pub(super) fn fxrstor(&mut self, i: &Instruction) -> Result<Flow, Error> {
        let a = self.m128(i, true)?;
        let is64 = i.mnemonic() == iced_x86::Mnemonic::Fxrstor64;
        let hi = self.add_off(a, 256);
        let (hdr, fip, st_lo, hi_pack0, hi_pack1) = self.load_x87_legacy(a, is64);
        let p24 = self.add_off(a, 24);
        let mx = self.load(p24, Ty::I32);
        let mut xmms = [Value(0); 16];
        let nxmm = if self.x86 { 8 } else { 16 };
        for (k, slot) in xmms.iter_mut().enumerate().take(nxmm) {
            let d = 160 + 16 * k as u64;
            let p = if d < 256 {
                self.add_off(a, d)
            } else {
                self.add_off(hi, d - 256)
            };
            *slot = self.load(p, Ty::V128);
        }
        // Reserved MXCSR bits (31:16) raise #GP before modifying MXCSR, x87, or XMMs.
        let mask = self.konst(Ty::I32, 0xffff_0000);
        let res = self.bin(BinOp::And, mx, mask);
        let z = self.konst(Ty::I32, 0);
        let bad = self.push(Op::Icmp(IntCc::Ne, res, z), Ty::B1);
        self.side_exit(
            bad,
            ExitKind::Trap {
                kind: TrapKind::Protection,
                pc: i.ip(),
            },
        );
        // Pin flags before SetMxcsr (same reason as LDMXCSR).
        let f = self.cur_flags();
        let bits = self.push(Op::FlagsBits(f), Ty::I64);
        self.flags = Some(self.flags_op(FlagOp::Raw, bits, bits, bits));
        self.push(Op::SetMxcsr(mx), Ty::Unit);
        self.commit_x87_legacy(hdr, fip, st_lo, hi_pack0, hi_pack1);
        for (k, v) in xmms.into_iter().enumerate().take(nxmm) {
            self.xmm[k] = Some(v);
        }
        self.exit(ExitKind::Trap {
            kind: TrapKind::X87Assist,
            pc: i.next_ip(),
        });
        Ok(Flow::End)
    }

    /// XSAVE / XSAVE64 / XSAVEOPT / XSAVEOPT64 (standard format): 64-byte alignment
    /// check (#GP), `mask = (EDX:EAX) & XCR0`, update `XSTATE_BV` at `+512` (leaving
    /// unrequested bits and `XCOMP_BV` at `+520` untouched), and save only the
    /// requested state components (bit 0: x87 legacy, bit 1: XMM0..15/7, bit 1|2:
    /// MXCSR + MXCSR_MASK, bit 2 when `opts.avx`: YMM_Hi128 at `+576..+832`).
    pub(super) fn xsave(&mut self, i: &Instruction) -> Result<Flow, Error> {
        let a = self.aligned_mem(i, 63)?;
        self.x87_flush_and_sync_ie();
        let is64 = matches!(
            i.mnemonic(),
            iced_x86::Mnemonic::Xsave64 | iced_x86::Mnemonic::Xsaveopt64
        );
        let xcr0 = if self.avx { XCR0_AVX } else { XCR0 };
        // XCR0 only has bits 0..=2 set, so EDX (bits 63:32 of RFBM) is masked out.
        let eax = self.read_reg(i, Register::EAX)?;
        let eax64 = self.cast(Cast::Zext, eax, Ty::I64);
        let kxcr0 = self.konst(Ty::I64, xcr0);
        let mask = self.bin(BinOp::And, eax64, kxcr0);

        // Read and update XSTATE_BV (+512); XCOMP_BV (+520) and reserved (+528..+576) untouched.
        let p512 = self.add_off(a, 512);
        let old_bv = self.load(p512, Ty::I64);
        let new_bv = self.bin(BinOp::Or, old_bv, mask);
        self.store(p512, new_bv);

        // Component 0 (x87): +0..+24 and +32..+160.
        let save_x87 = self.bit_nonzero(mask, 1);
        self.if_branch(save_x87, |t| t.save_x87_legacy(a, is64));

        // SDM Vol. 2: MXCSR (+24) and MXCSR_MASK (+28) are saved if RFBM[1] = 1 or RFBM[2] = 1.
        let save_mx = self.bit_nonzero(mask, 6);
        self.if_branch(save_mx, |t| {
            let mx = t.push(Op::GetMxcsr, Ty::I32);
            let p24 = t.add_off(a, 24);
            t.store(p24, mx);
            let mx_mask = t.konst(Ty::I32, 0xffff);
            let p28 = t.add_off(a, 28);
            t.store(p28, mx_mask);
        });

        // Component 1 (SSE): XMM0..15 (x64) or XMM0..7 (x86) at +160..+416/+288.
        let nxmm = if self.x86 { 8 } else { 16 };
        let xmms: Vec<Value> = (0..nxmm).map(|k| self.xmm_val(k)).collect();
        let save_sse = self.bit_nonzero(mask, 2);
        self.if_branch(save_sse, |t| {
            let sse_base = t.add_off(a, 160);
            for (k, &v) in xmms.iter().enumerate() {
                let p = t.add_off(sse_base, 16 * k as u64);
                t.store(p, v);
            }
        });

        // Component 2 (AVX): YMM_Hi128 for YMM0..15 (x64) or YMM0..7 (x86) at +576..+832/+704.
        if self.avx {
            let ymms: Vec<Value> = (0..nxmm).map(|k| self.ymm_hi_val(k)).collect();
            let save_avx = self.bit_nonzero(mask, 4);
            self.if_branch(save_avx, |t| {
                let avx_base = t.add_off(a, 576);
                for (k, &v) in ymms.iter().enumerate() {
                    let p = t.add_off(avx_base, 16 * k as u64);
                    t.store(p, v);
                }
            });
        }

        self.exit(ExitKind::Direct {
            target: i.next_ip(),
            backedge: false,
        });
        Ok(Flow::End)
    }

    /// XRSTOR / XRSTOR64 (standard format): 64-byte alignment check (#GP), header
    /// validation (`xcomp_bv == 0`, `(xstate_bv & !XCR0) == 0`, reserved `+528..+576 == 0`),
    /// conditional MXCSR load & reserved-bit check (`RFBM[1] | RFBM[2]`), and page probes
    /// for every component to be loaded — all before modifying any architectural state (I3).
    /// Requested components with `xstate_bv[k] == 1` are restored from memory; requested
    /// components with `xstate_bv[k] == 0` are initialized to SDM defaults.
    pub(super) fn xrstor(&mut self, i: &Instruction) -> Result<Flow, Error> {
        let a = self.aligned_mem(i, 63)?;
        self.x87_flush_and_sync_ie();
        let xcr0 = if self.avx { XCR0_AVX } else { XCR0 };
        let eax = self.read_reg(i, Register::EAX)?;
        let eax64 = self.cast(Cast::Zext, eax, Ty::I64);
        let kxcr0 = self.konst(Ty::I64, xcr0);
        let mask = self.bin(BinOp::And, eax64, kxcr0);

        // Phase 1: Validate XSAVE header (+512..+576) before any state mutation.
        let hdr_base = self.add_off(a, 512);
        let xstate_bv = self.load(hdr_base, Ty::I64);
        let p_xcomp = self.add_off(hdr_base, 8);
        let xcomp_bv = self.load(p_xcomp, Ty::I64);
        let inv_xcr0 = self.konst(Ty::I64, !xcr0);
        let mut bad_hdr = self.bin(BinOp::And, xstate_bv, inv_xcr0);
        bad_hdr = self.bin(BinOp::Or, bad_hdr, xcomp_bv);
        for off in [16u64, 24, 32, 40, 48, 56] {
            let p = self.add_off(hdr_base, off);
            let r = self.load(p, Ty::I64);
            bad_hdr = self.bin(BinOp::Or, bad_hdr, r);
        }
        let z64 = self.konst(Ty::I64, 0);
        let hdr_err = self.push(Op::Icmp(IntCc::Ne, bad_hdr, z64), Ty::B1);
        self.side_exit(
            hdr_err,
            ExitKind::Trap {
                kind: TrapKind::Protection,
                pc: i.ip(),
            },
        );

        // SDM Vol. 2 (standard form): MXCSR (+24) is loaded whenever RFBM[1] = 1 or RFBM[2] = 1,
        // regardless of XSTATE_BV[1..=2], and reserved bits (31:16) raise #GP.
        let load_mxcsr = self.bit_nonzero(mask, 6);
        let p24 = self.add_off(a, 24);
        let mx_default = self.konst(Ty::I32, 0x1f80);
        let mx = self.push(
            Op::CondLoad {
                cond: load_mxcsr,
                addr: p24,
                fallback: mx_default,
                ord: Ordering::Tso,
            },
            Ty::I32,
        );
        let mx_res_mask = self.konst(Ty::I32, 0xffff_0000);
        let mx_res = self.bin(BinOp::And, mx, mx_res_mask);
        let z32 = self.konst(Ty::I32, 0);
        let bad_mx = self.push(Op::Icmp(IntCc::Ne, mx_res, z32), Ty::B1);
        self.side_exit(
            bad_mx,
            ExitKind::Trap {
                kind: TrapKind::Protection,
                pc: i.ip(),
            },
        );

        // Probe first and last qword of each component that will be read from memory so any
        // unmapped/guarded page traps here with zero architectural state modified (I3).
        let active = self.bin(BinOp::And, mask, xstate_bv);
        let load_x87 = self.bit_nonzero(active, 1);
        let load_sse = self.bit_nonzero(active, 2);
        let nxmm = if self.x86 { 8 } else { 16 };
        let sse_base = self.add_off(a, 160);
        let probe = |t: &mut Self, cond: Value, addr: Value| {
            t.push(
                Op::CondLoad {
                    cond,
                    addr,
                    fallback: z64,
                    ord: Ordering::Tso,
                },
                Ty::I64,
            );
        };
        probe(self, load_x87, a);
        let p_x87_end = self.add_off(a, 152);
        probe(self, load_x87, p_x87_end);
        probe(self, load_sse, sse_base);
        let p_sse_end = self.add_off(sse_base, 16 * nxmm as u64 - 8);
        probe(self, load_sse, p_sse_end);
        let avx_base = if self.avx {
            let load_avx = self.bit_nonzero(active, 4);
            let base = self.add_off(a, 576);
            probe(self, load_avx, base);
            let p_avx_end = self.add_off(base, 16 * nxmm as u64 - 8);
            probe(self, load_avx, p_avx_end);
            Some(base)
        } else {
            None
        };

        // Phase 2: Commit MXCSR (pin flags first, same reason as LDMXCSR / FXRSTOR).
        let f = self.cur_flags();
        let bits = self.push(Op::FlagsBits(f), Ty::I64);
        self.flags = Some(self.flags_op(FlagOp::Raw, bits, bits, bits));
        self.if_branch(load_mxcsr, |t| {
            t.push(Op::SetMxcsr(mx), Ty::Unit);
        });

        // Component 1 (SSE): keep / load / zero XMM0..nxmm.
        let req_sse = self.bit_nonzero(mask, 2);
        let bv_sse = self.bit_nonzero(xstate_bv, 2);
        let old_xmm: Vec<Value> = (0..nxmm).map(|k| self.xmm_val(k)).collect();
        let src = self.cur;
        let b_req = self.f.new_block();
        let b_keep = self.f.new_block();
        self.f.blocks[src.0 as usize].term = Some(Term::BrIf {
            cond: req_sse,
            then: b_req,
            els: b_keep,
        });
        let b_load = self.f.new_block();
        let b_init = self.f.new_block();
        self.f.blocks[b_req.0 as usize].term = Some(Term::BrIf {
            cond: bv_sse,
            then: b_load,
            els: b_init,
        });
        self.cur = b_load;
        let mut loaded_xmm = Vec::with_capacity(nxmm);
        for k in 0..nxmm {
            let p = self.add_off(sse_base, 16 * k as u64);
            loaded_xmm.push(self.load(p, Ty::V128));
        }
        self.cur = b_init;
        let z128 = self.vzero();
        let inited_xmm = vec![z128; nxmm];
        let b_merge = self.f.new_block();
        for k in 0..nxmm {
            let p = self.f.add_param(b_merge, Ty::V128);
            self.xmm[k] = Some(p);
        }
        self.f.blocks[b_keep.0 as usize].term = Some(Term::Br(b_merge, old_xmm));
        self.f.blocks[b_load.0 as usize].term = Some(Term::Br(b_merge, loaded_xmm));
        self.f.blocks[b_init.0 as usize].term = Some(Term::Br(b_merge, inited_xmm));
        self.cur = b_merge;

        // Component 2 (AVX): write YMM_Hi directly to CpuState.ymm_hi via SetYmmHi so we
        // never hold 32 live V128 registers across blocks.
        if let Some(avx_base) = avx_base {
            let req_avx = self.bit_nonzero(mask, 4);
            let bv_avx = self.bit_nonzero(xstate_bv, 4);
            let saved_ymm_hi = self.ymm_hi;
            let src = self.cur;
            let b_req = self.f.new_block();
            let b_keep = self.f.new_block();
            self.f.blocks[src.0 as usize].term = Some(Term::BrIf {
                cond: req_avx,
                then: b_req,
                els: b_keep,
            });
            let b_load = self.f.new_block();
            let b_init = self.f.new_block();
            self.f.blocks[b_req.0 as usize].term = Some(Term::BrIf {
                cond: bv_avx,
                then: b_load,
                els: b_init,
            });
            self.cur = b_keep;
            for (k, &ov) in saved_ymm_hi.iter().enumerate() {
                if let Some(v) = ov
                    && self.f.op(v) != Op::GetYmmHi(k as u8)
                {
                    self.push(Op::SetYmmHi(k as u8, v), Ty::Unit);
                }
            }
            self.cur = b_load;
            for k in 0..nxmm {
                let p = self.add_off(avx_base, 16 * k as u64);
                let v = self.load(p, Ty::V128);
                self.push(Op::SetYmmHi(k as u8, v), Ty::Unit);
            }
            for (k, &ov) in saved_ymm_hi.iter().enumerate().skip(nxmm) {
                if let Some(v) = ov
                    && self.f.op(v) != Op::GetYmmHi(k as u8)
                {
                    self.push(Op::SetYmmHi(k as u8, v), Ty::Unit);
                }
            }
            self.cur = b_init;
            let z128 = self.vzero();
            for k in 0..nxmm {
                self.push(Op::SetYmmHi(k as u8, z128), Ty::Unit);
            }
            for (k, &ov) in saved_ymm_hi.iter().enumerate().skip(nxmm) {
                if let Some(v) = ov
                    && self.f.op(v) != Op::GetYmmHi(k as u8)
                {
                    self.push(Op::SetYmmHi(k as u8, v), Ty::Unit);
                }
            }
            let b_merge = self.f.new_block();
            self.f.blocks[b_keep.0 as usize].term = Some(Term::Br(b_merge, Vec::new()));
            self.f.blocks[b_load.0 as usize].term = Some(Term::Br(b_merge, Vec::new()));
            self.f.blocks[b_init.0 as usize].term = Some(Term::Br(b_merge, Vec::new()));
            self.cur = b_merge;
            self.ymm_hi = [None; 16];
        }

        // Component 0 (x87) + region exit: keep / restore (via FXRSTOR_ST assist) / init.
        let req_x87 = self.bit_nonzero(mask, 1);
        let bv_x87 = self.bit_nonzero(xstate_bv, 1);
        let src = self.cur;
        let b_req = self.f.new_block();
        let b_keep = self.f.new_block();
        self.f.blocks[src.0 as usize].term = Some(Term::BrIf {
            cond: req_x87,
            then: b_req,
            els: b_keep,
        });
        let b_load = self.f.new_block();
        let b_init = self.f.new_block();
        self.f.blocks[b_req.0 as usize].term = Some(Term::BrIf {
            cond: bv_x87,
            then: b_load,
            els: b_init,
        });
        self.cur = b_keep;
        self.exit(ExitKind::Direct {
            target: i.next_ip(),
            backedge: false,
        });
        self.cur = b_load;
        let is64 = i.mnemonic() == iced_x86::Mnemonic::Xrstor64;
        let (hdr, fip, st_lo, hi_pack0, hi_pack1) = self.load_x87_legacy(a, is64);
        self.commit_x87_legacy(hdr, fip, st_lo, hi_pack0, hi_pack1);
        self.exit(ExitKind::Trap {
            kind: TrapKind::X87Assist,
            pc: i.next_ip(),
        });
        self.cur = b_init;
        let fcw = self.konst(Ty::I16, crate::state::X87_FCW_DEFAULT as u64);
        let fsw = self.konst(Ty::I16, 0);
        let ftw = self.konst(Ty::I16, crate::state::X87_FTW_EMPTY as u64);
        let z64 = self.konst(Ty::I64, 0);
        let z16 = self.konst(Ty::I16, 0);
        self.push(Op::SetX87Ctrl(X87Ctrl::Fcw, fcw), Ty::Unit);
        self.push(Op::SetX87Ctrl(X87Ctrl::Fsw, fsw), Ty::Unit);
        self.push(Op::SetX87Ctrl(X87Ctrl::Ftw, ftw), Ty::Unit);
        self.push(Op::SetX87Ctrl(X87Ctrl::Fip, z64), Ty::Unit);
        self.push(Op::SetX87Ctrl(X87Ctrl::MmxMask, z16), Ty::Unit);
        for k in 0..8 {
            self.x87_st_write_phys(k, z64);
        }
        self.exit(ExitKind::Direct {
            target: i.next_ip(),
            backedge: false,
        });
        Ok(Flow::End)
    }

    /// RDTSC/RDTSCP: the host counter scaled to 1 GHz (`cpuid::TSC_HZ`); TSC_AUX = 0.
    pub(super) fn rdtsc(&mut self, i: &Instruction, aux: bool) -> Result<(), Error> {
        let cnt = self.push(Op::ReadHost(HostReg::Counter), Ty::I64);
        let freq = self.push(Op::ReadHost(HostReg::CounterFreq), Ty::I64);
        let tsc = self.push(Op::ScaleTsc { cnt, freq }, Ty::I64);
        let lo = self.cast(Cast::Trunc, tsc, Ty::I32);
        let k32 = self.konst(Ty::I64, 32);
        let hi = self.bin(BinOp::Lshr, tsc, k32);
        let hi = self.cast(Cast::Trunc, hi, Ty::I32);
        self.write_reg(i, Register::EAX, lo)?;
        self.write_reg(i, Register::EDX, hi)?;
        if aux {
            let z = self.konst(Ty::I32, 0);
            self.write_reg(i, Register::ECX, z)?;
        }
        Ok(())
    }

    /// XGETBV: ECX = 0 reads XCR0; any other ECX is a #GP (no XGETBV1).
    pub(super) fn xgetbv(&mut self, i: &Instruction) -> Result<Flow, Error> {
        let ecx = self.read_reg(i, Register::ECX)?;
        let z = self.konst(Ty::I32, 0);
        let bad = self.push(Op::Icmp(IntCc::Ne, ecx, z), Ty::B1);
        self.side_exit(
            bad,
            ExitKind::Trap {
                kind: TrapKind::Protection,
                pc: i.ip(),
            },
        );
        let xcr0 = if self.avx { XCR0_AVX } else { XCR0 };
        let lo = self.konst(Ty::I32, xcr0 & 0xffff_ffff);
        let hi = self.konst(Ty::I32, xcr0 >> 32);
        self.write_reg(i, Register::EAX, lo)?;
        self.write_reg(i, Register::EDX, hi)?;
        Ok(Flow::Next)
    }
}
