//! Integer instruction semantics (Intel SDM Vol. 2). Each instruction reads
//! its operands, builds values, writes results and sets the lazy flags.

use super::{Flow, Loc, Tr, cc_of, unsupported};
use crate::Error;
use crate::ir::{
    BinOp, Cast, Cc, ExitKind, Fence, FlagOp, FlagSet, IntCc, Op, RmwOp, TrapKind, Ty, UnOp, Value,
};
use iced_x86::{Code, Instruction, Mnemonic as M, OpKind, Register};

impl Tr {
    #[inline(never)]
    pub(super) fn inst(&mut self, i: &Instruction) -> Result<Flow, Error> {
        let m = i.mnemonic();
        self.stack_ea = None;
        self.ebp_ea = None;
        if i.has_lock_prefix() {
            return self.locked(i, m);
        }
        if self.x86
            && let Some(flow) = self.try_i386(i, m)?
        {
            return Ok(flow);
        }
        if matches!(
            m,
            M::Loop | M::Loope | M::Loopne | M::Jrcxz | M::Jecxz | M::Jcxz
        ) {
            return self.loop_op(i, m);
        }
        if let Some(cc) = cc_of(i.condition_code()) {
            return self.conditional(i, m, cc);
        }
        match m {
            // Architectural NOPs: plain NOP, multi-byte hintable NOPs (`0F 0D/18..1F`),
            // CLDEMOTE (`0F 1C /0`), CET hints when CET is disabled, and MPX ops
            // (`0F 1A/1B`) which execute as NOPs when MPX is not enabled in CPUID.
            M::Nop
            | M::Reservednop
            | M::Cldemote
            | M::Endbr64
            | M::Endbr32
            | M::Rdsspq
            | M::Rdsspd
            | M::Bndldx
            | M::Bndstx
            | M::Bndmov
            | M::Bndcl
            | M::Bndcu
            | M::Bndcn
            | M::Bndmk => {}
            M::Mov => {
                // `mov crN, r` / `mov r, crN` / `mov drN, r` / `mov r, drN` are ring-0 privileged.
                let is_priv_reg = |k: u32| {
                    i.op_kind(k) == OpKind::Register
                        && (i.op_register(k).is_cr() || i.op_register(k).is_dr())
                };
                if is_priv_reg(0) || is_priv_reg(1) {
                    self.exit(ExitKind::Trap {
                        kind: TrapKind::Privileged,
                        pc: i.ip(),
                    });
                    return Ok(Flow::End);
                }
                if self.try_mov_sreg(i)? {
                    return Ok(Flow::Next);
                }
                let d = self.loc(i, 0)?;
                let v = self.read(i, 1, d.ty())?;
                self.put(i, d, v)?;
            }
            M::Movzx | M::Movsx | M::Movsxd => {
                let d = self.loc(i, 0)?;
                let s = self.read_src(i, 1)?;
                let c = if m == M::Movzx {
                    Cast::Zext
                } else {
                    Cast::Sext
                };
                // MOVSXD without REX.W is a plain move (SDM; Rosetta differs).
                let v = self.cast(c, s, d.ty());
                self.put(i, d, v)?;
            }
            M::Lea => {
                let d = self.loc(i, 0)?;
                let a = self.ea(i)?;
                let v = self.cast(Cast::Trunc, a, d.ty());
                self.put(i, d, v)?;
            }
            M::Add | M::Adc | M::Sub | M::Sbb | M::Cmp | M::And | M::Or | M::Xor | M::Test => {
                self.alu(i, m)?
            }
            M::Adcx | M::Adox => self.adx(i, m)?,
            M::Inc | M::Dec => {
                let d = self.loc(i, 0)?;
                let a = self.get(i, d)?;
                let one = self.konst(d.ty(), 1);
                let (bop, fop) = if m == M::Inc {
                    (BinOp::Add, FlagOp::Add)
                } else {
                    (BinOp::Sub, FlagOp::Sub)
                };
                let r = self.bin(bop, a, one);
                let f = self.flags_op(fop, a, one, r);
                self.merge(FlagSet::ALL.minus(FlagSet::CF), f);
                self.put(i, d, r)?;
            }
            M::Neg => {
                let d = self.loc(i, 0)?;
                let a = self.get(i, d)?;
                let zero = self.konst(d.ty(), 0);
                let r = self.bin(BinOp::Sub, zero, a);
                self.flags = Some(self.flags_op(FlagOp::Sub, zero, a, r));
                self.put(i, d, r)?;
            }
            M::Not => {
                let d = self.loc(i, 0)?;
                let a = self.get(i, d)?;
                let r = self.push(Op::Un(UnOp::Not, a), d.ty());
                self.put(i, d, r)?;
            }
            M::Shl | M::Sal | M::Shr | M::Sar | M::Rol | M::Ror => self.shift(i, m)?,
            M::Rcl | M::Rcr => self.rotate_carry(i, m)?,
            M::Shld | M::Shrd => self.double_shift(i, m)?,
            M::Mul | M::Imul => self.mul(i, m)?,
            M::Div | M::Idiv => self.div(i, m)?,
            M::Bt | M::Bts | M::Btr | M::Btc => self.bt(i, m)?,
            M::Jmp => return self.jmp(i),
            M::Call => return self.call(i),
            M::Ret | M::Retf => return self.ret(i),
            M::Iretq if !self.x86 && i.code() == Code::Iretq => {
                return self.iretq();
            }
            M::Ud0
            | M::Ud1
            | M::Ud2
            | M::Vmcall
            | M::Vmmcall
            | M::Vmlaunch
            | M::Vmresume
            | M::Vmxon
            | M::Vmxoff
            | M::Vmread
            | M::Vmwrite
            | M::Vmptrld
            | M::Vmclear
            | M::Invept
            | M::Invvpid
            | M::Vmrun
            | M::Vmload
            | M::Vmsave
            | M::Stgi
            | M::Clgi
            | M::Skinit
            | M::Invlpga => {
                // Undefined / VMX / SVM opcodes raise #UD in user mode.
                self.exit(ExitKind::Trap {
                    kind: TrapKind::InvalidOpcode,
                    pc: i.ip(),
                });
                return Ok(Flow::End);
            }
            M::Hlt
            | M::Rdmsr
            | M::Wrmsr
            | M::Invd
            | M::Wbinvd
            | M::Xsetbv
            | M::Swapgs
            | M::In
            | M::Out
            | M::Insb
            | M::Insw
            | M::Insd
            | M::Outsb
            | M::Outsw
            | M::Outsd
            | M::Cli
            | M::Sti
            | M::Rdpmc
            | M::Invlpg
            | M::Lgdt
            | M::Lidt
            | M::Lldt
            | M::Ltr
            | M::Lmsw
            | M::Clts
            | M::Sysret
            | M::Sysexit
            | M::Monitor
            | M::Mwait => {
                // Ring-0 privileged instructions raise #GP / STATUS_PRIVILEGED_INSTRUCTION.
                self.exit(ExitKind::Trap {
                    kind: TrapKind::Privileged,
                    pc: i.ip(),
                });
                return Ok(Flow::End);
            }
            M::Mfence | M::Lfence | M::Sfence => {
                let k = match m {
                    M::Mfence => Fence::Full,
                    M::Lfence => Fence::Load,
                    _ => Fence::Store,
                };
                self.push(Op::Fence(k), Ty::Unit);
            }
            M::Push => self.push_op(i)?,
            M::Enter => self.enter64(i)?,
            M::Leave if matches!(i.code(), Code::Leaveq | Code::Leavew) => {
                // StackAddressSize = 64: RSP := RBP; then RBP/BP := Pop().
                // Load first so a fault leaves RSP and RBP untouched (I3).
                let rbp = self.reg64(5);
                if i.code() == Code::Leaveq {
                    let v = self.load_stack(rbp, Ty::I64);
                    let k = self.konst(Ty::I64, 8);
                    let rsp = self.bin(BinOp::Add, rbp, k);
                    self.regs[4] = Some(rsp);
                    self.regs[5] = Some(v);
                } else {
                    let v = self.load_stack(rbp, Ty::I16);
                    let k = self.konst(Ty::I64, 2);
                    let rsp = self.bin(BinOp::Add, rbp, k);
                    self.regs[4] = Some(rsp);
                    self.write_reg(i, Register::BP, v)?;
                }
            }
            M::Pop => self.pop_op(i)?,
            M::Xchg => self.xchg(i)?,
            M::Xadd => self.xadd(i)?,
            M::Cmpxchg => self.cmpxchg(i)?,
            M::Cmpxchg16b => self.cmpxchg16b(i)?,
            M::Cmpxchg8b => self.cmpxchg8b(i)?,
            M::Xlatb => {
                // AL = [seg:rBX + zext(AL)].
                let a = self.addr(i)?;
                let v = self.load(a, Ty::I8);
                self.write_reg(i, Register::AL, v)?;
            }
            M::Bswap => {
                let d = self.loc(i, 0)?;
                if d.ty() == Ty::I16 {
                    // SDM: undefined. Intel, Rosetta and Unicorn all clear the low word.
                    let z = self.konst(Ty::I16, 0);
                    self.put(i, d, z)?;
                    return Ok(Flow::Next);
                }
                let a = self.get(i, d)?;
                let r = self.push(Op::Un(UnOp::Bswap, a), d.ty());
                self.put(i, d, r)?;
            }
            M::Cbw | M::Cwde | M::Cdqe => {
                let (src, dst, ty) = match m {
                    M::Cbw => (Register::AL, Register::AX, Ty::I16),
                    M::Cwde => (Register::AX, Register::EAX, Ty::I32),
                    _ => (Register::EAX, Register::RAX, Ty::I64),
                };
                let s = self.read_reg(i, src)?;
                let v = self.cast(Cast::Sext, s, ty);
                self.write_reg(i, dst, v)?;
            }
            M::Cwd | M::Cdq | M::Cqo => {
                let (src, dst) = match m {
                    M::Cwd => (Register::AX, Register::DX),
                    M::Cdq => (Register::EAX, Register::EDX),
                    _ => (Register::RAX, Register::RDX),
                };
                let s = self.read_reg(i, src)?;
                let ty = self.f.ty(s);
                let sh = self.konst(ty, ty.bits() as u64 - 1);
                let v = self.bin(BinOp::Ashr, s, sh);
                self.write_reg(i, dst, v)?;
            }
            M::Pushfq => self.pushfq(),
            M::Popfq => self.popfq(i),
            M::Pushf | M::Popf => self.pushf_popf16(i, m)?,
            M::Lahf => {
                let f = self.cur_flags();
                let bits = self.push(Op::FlagsBits(f), Ty::I64);
                let b = self.cast(Cast::Trunc, bits, Ty::I8);
                let mask = self.konst(Ty::I8, 0xd5);
                let b = self.bin(BinOp::And, b, mask);
                let one = self.konst(Ty::I8, 2);
                let b = self.bin(BinOp::Or, b, one);
                self.write_reg(i, Register::AH, b)?;
            }
            M::Sahf => {
                let ah = self.read_reg(i, Register::AH)?;
                let raw = self.flags_op(FlagOp::Raw, ah, ah, ah);
                self.merge(FlagSet::ALL.minus(FlagSet::OF), raw);
                self.x87_note_flags(None);
            }
            M::Clc | M::Stc | M::Cmc => {
                let bit = match m {
                    M::Clc => self.konst(Ty::I8, 0),
                    M::Stc => self.konst(Ty::I8, 1),
                    _ => {
                        let c = self.cond(Cc::B);
                        let c = self.cast(Cast::Zext, c, Ty::I8);
                        let one = self.konst(Ty::I8, 1);
                        self.bin(BinOp::Xor, c, one)
                    }
                };
                let raw = self.flags_op(FlagOp::Raw, bit, bit, bit);
                self.merge(FlagSet::CF, raw);
            }
            M::Bsf | M::Bsr | M::Tzcnt | M::Lzcnt | M::Popcnt => self.bit_count(i, m)?,
            M::Andn
            | M::Bextr
            | M::Blsi
            | M::Blsmsk
            | M::Blsr
            | M::Bzhi
            | M::Mulx
            | M::Pdep
            | M::Pext
            | M::Rorx
            | M::Sarx
            | M::Shlx
            | M::Shrx => self.bmi(i, m)?,
            M::Movbe => self.movbe(i)?,
            M::Verr | M::Verw | M::Lar | M::Lsl => self.seg_query(i, m)?,
            M::Int3 | M::Int | M::Int1 => return self.interrupt(i),
            M::Syscall if !self.x86 => {
                // Architectural x86-64 SYSCALL: RCX = next_rip, R11 = RFLAGS,
                // then trap to dispatcher with rip = next_rip.
                let next_rip = self.konst(Ty::I64, i.next_ip());
                let rflags = self.eflags_image();
                self.regs[1] = Some(next_rip);
                self.regs[11] = Some(rflags);
                self.exit(ExitKind::Trap {
                    kind: TrapKind::Syscall,
                    pc: i.next_ip(),
                });
                return Ok(Flow::End);
            }
            // CLFLUSH/CLFLUSHOPT/CLWB fault like a read of their byte; no cache to flush.
            M::Clflush | M::Clflushopt | M::Clwb => {
                let a = self.addr(i)?;
                self.push(
                    Op::Load {
                        addr: a,
                        ord: crate::ir::Ordering::Plain,
                        fp: false,
                    },
                    Ty::I8,
                );
            }
            // CLZERO (AMD APM): zero the 64-byte cache line containing `[seg:rAX]`.
            M::Clzero => {
                let reg = match i.code() {
                    Code::Clzerow => Register::AX,
                    Code::Clzerod => Register::EAX,
                    _ => Register::RAX,
                };
                let raw = self.read_reg(i, reg)?;
                let mut a = self.cast(Cast::Zext, raw, Ty::I64);
                match i.segment_prefix() {
                    Register::FS => {
                        let base = self.push(Op::ReadHost(crate::ir::HostReg::FsBase), Ty::I64);
                        a = self.bin(BinOp::Add, a, base);
                    }
                    Register::GS => {
                        let base = self.push(Op::ReadHost(crate::ir::HostReg::GsBase), Ty::I64);
                        a = self.bin(BinOp::Add, a, base);
                    }
                    _ => {}
                }
                if self.x86 {
                    let t = self.cast(Cast::Trunc, a, Ty::I32);
                    a = self.cast(Cast::Zext, t, Ty::I64);
                }
                let mask = self.konst(Ty::I64, !63u64);
                let mut line = self.bin(BinOp::And, a, mask);
                if self.x86 && self.guest_base != 0 {
                    let gb = self.konst(Ty::I64, self.guest_base);
                    line = self.bin(BinOp::Add, line, gb);
                }
                let zero = self.vzero();
                for off in [0u64, 16, 32, 48] {
                    let dst = if off == 0 {
                        line
                    } else {
                        let k = self.konst(Ty::I64, off);
                        self.bin(BinOp::Add, line, k)
                    };
                    self.store(dst, zero);
                }
            }
            // SERIALIZE (Intel SDM): architectural serialization without flag effects.
            M::Serialize => {
                self.push(Op::Fence(Fence::Full), Ty::Unit);
                self.push(Op::Fence(Fence::Spin), Ty::Unit);
            }
            // RDPID (Intel SDM): read `IA32_TSC_AUX` (0, matching `RDTSCP`).
            M::Rdpid => {
                let r = i.op0_register();
                let ty = Ty::from_bytes(r.size())
                    .filter(|t| matches!(t, Ty::I32 | Ty::I64))
                    .ok_or_else(|| unsupported(i, "rdpid operand size"))?;
                let z = self.konst(ty, 0);
                self.write_reg(i, r, z)?;
            }
            // FSGSBASE (Intel SDM, 64-bit mode only): read/write `CpuState::seg_base[0..2]`.
            M::Rdfsbase | M::Rdgsbase => {
                if self.x86 {
                    return Err(unsupported(i, "FSGSBASE in 32-bit mode"));
                }
                let r = i.op0_register();
                let ty = Ty::from_bytes(r.size())
                    .filter(|t| matches!(t, Ty::I32 | Ty::I64))
                    .ok_or_else(|| unsupported(i, "rdfsbase/rdgsbase operand size"))?;
                let hr = if m == M::Rdfsbase {
                    crate::ir::HostReg::FsBase
                } else {
                    crate::ir::HostReg::GsBase
                };
                let base = self.push(Op::ReadHost(hr), Ty::I64);
                let v = if ty == Ty::I64 {
                    base
                } else {
                    self.cast(Cast::Trunc, base, ty)
                };
                self.write_reg(i, r, v)?;
            }
            M::Wrfsbase | M::Wrgsbase => {
                if self.x86 {
                    return Err(unsupported(i, "FSGSBASE in 32-bit mode"));
                }
                let r = i.op0_register();
                let ty = Ty::from_bytes(r.size())
                    .filter(|t| matches!(t, Ty::I32 | Ty::I64))
                    .ok_or_else(|| unsupported(i, "wrfsbase/wrgsbase operand size"))?;
                let raw = self.read_reg(i, r)?;
                let v = if ty == Ty::I64 {
                    // Intel SDM: non-canonical 64-bit base raises #GP(0).
                    let sh = self.konst(Ty::I64, 16);
                    let shifted = self.bin(BinOp::Shl, raw, sh);
                    let canon = self.bin(BinOp::Ashr, shifted, sh);
                    let bad = self.push(Op::Icmp(IntCc::Ne, canon, raw), Ty::B1);
                    self.side_exit(
                        bad,
                        ExitKind::Trap {
                            kind: TrapKind::Protection,
                            pc: i.ip(),
                        },
                    );
                    raw
                } else {
                    self.cast(Cast::Zext, raw, Ty::I64)
                };
                self.push(Op::SetSegBase(u8::from(m == M::Wrgsbase), v), Ty::Unit);
                // End the region so subsequent `fs:`/`gs:` accesses observe the
                // updated base without GVN/CSE or loop-preheader hoisting.
                self.exit(ExitKind::Direct {
                    target: i.next_ip(),
                    backedge: false,
                });
                return Ok(Flow::End);
            }
            M::Pause => {
                self.push(Op::Fence(Fence::Spin), Ty::Unit);
            }
            M::Prefetch
            | M::Prefetchw
            | M::Prefetchwt1
            | M::Prefetchnta
            | M::Prefetcht0
            | M::Prefetcht1
            | M::Prefetcht2
            | M::Prefetchit0
            | M::Prefetchit1 => {}
            M::Movntps | M::Movntpd | M::Movntdq | M::Movnti => self.movnt(i, m)?,
            M::Cpuid => self.cpuid()?,
            M::Rdtsc | M::Rdtscp => self.rdtsc(i, m == M::Rdtscp)?,
            M::Xgetbv => return self.xgetbv(i),
            M::Ldmxcsr => return self.ldmxcsr(i),
            M::Stmxcsr => self.stmxcsr(i)?,
            M::Vldmxcsr => {
                if !self.avx {
                    return Err(unsupported(i, "AVX requires Options.avx"));
                }
                return self.ldmxcsr(i);
            }
            M::Vstmxcsr => {
                if !self.avx {
                    return Err(unsupported(i, "AVX requires Options.avx"));
                }
                self.stmxcsr(i)?;
            }
            M::Fxsave | M::Fxsave64 => self.fxsave(i)?,
            M::Fxrstor | M::Fxrstor64 => return self.fxrstor(i),
            M::Xsave | M::Xsave64 | M::Xsaveopt | M::Xsaveopt64 => return self.xsave(i),
            M::Xrstor | M::Xrstor64 => return self.xrstor(i),
            M::Cld | M::Std => {
                let v = self.konst(Ty::I64, (m == M::Std) as u64);
                self.push(Op::SetDf(v), Ty::Unit);
            }
            M::Sgdt | M::Sidt => self.sgdt_sidt(i, m)?,
            M::Sldt | M::Smsw | M::Str => self.sldt_smsw(i, m)?,
            _ if i.is_string_instruction() => return self.string(i, m),
            _ if Self::is_mmx(i, m) => self.mmx(i, m)?,
            _ => {
                if let Some(flow) = self.try_x87(i, m)? {
                    return Ok(flow);
                }
                if let Some(flow) = self.try_avx(i, m)? {
                    return Ok(flow);
                }
                self.sse(i, m)?;
            }
        }
        Ok(Flow::Next)
    }

    /// A source operand at its own size.
    pub(super) fn read_src(&mut self, i: &Instruction, n: u32) -> Result<Value, Error> {
        let l = self.loc(i, n)?;
        self.get(i, l)
    }

    /// LOOP/LOOPE/LOOPNE (rCX -= 1, no flags; branch while rCX != 0 and
    /// the ZF condition) and JRCXZ/JECXZ/JCXZ. Handles 67h address-size
    /// overrides in both 64-bit mode (ECX) and 32-bit mode (CX).
    fn loop_op(&mut self, i: &Instruction, m: M) -> Result<Flow, Error> {
        let cx = self.x86
            && matches!(
                i.code(),
                Code::Loop_rel8_32_CX
                    | Code::Loope_rel8_32_CX
                    | Code::Loopne_rel8_32_CX
                    | Code::Jcxz_rel8_32
            );
        let ecx = if self.x86 {
            !cx && matches!(
                i.code(),
                Code::Loop_rel8_32_ECX
                    | Code::Loope_rel8_32_ECX
                    | Code::Loopne_rel8_32_ECX
                    | Code::Jecxz_rel8_32
            )
        } else {
            i.op0_kind() == OpKind::NearBranch64
                && matches!(
                    i.code(),
                    Code::Loop_rel8_64_ECX
                        | Code::Loope_rel8_64_ECX
                        | Code::Loopne_rel8_64_ECX
                        | Code::Jecxz_rel8_64
                )
        };
        if self.x86 && !cx && !ecx {
            return Err(unsupported(i, "16-bit operand-size LOOP form"));
        }
        let target = i.near_branch_target();
        let (cnt, ty) = if cx {
            // 67h in 32-bit mode: the 16-bit counter (preserves upper 16 bits of ECX).
            (self.read_reg(i, Register::CX)?, Ty::I16)
        } else if ecx {
            (self.read_reg(i, Register::ECX)?, Ty::I32)
        } else {
            (self.reg64(1), Ty::I64)
        };
        let z = self.konst(ty, 0);
        let take = if matches!(m, M::Jrcxz | M::Jecxz | M::Jcxz) {
            self.push(Op::Icmp(crate::ir::IntCc::Eq, cnt, z), Ty::B1)
        } else {
            let one = self.konst(ty, 1);
            let n = self.bin(BinOp::Sub, cnt, one);
            if cx {
                self.write_reg(i, Register::CX, n)?;
            } else if ecx {
                self.write_reg(i, Register::ECX, n)?;
            } else {
                self.regs[1] = Some(n);
            }
            let more = self.push(Op::Icmp(crate::ir::IntCc::Ne, n, z), Ty::B1);
            match m {
                M::Loope | M::Loopne => {
                    let zf = self.cond(if m == M::Loope { Cc::E } else { Cc::Ne });
                    let a = self.cast(Cast::Zext, more, Ty::I64);
                    let b = self.cast(Cast::Zext, zf, Ty::I64);
                    let both = self.bin(BinOp::And, a, b);
                    let z64 = self.konst(Ty::I64, 0);
                    self.push(Op::Icmp(crate::ir::IntCc::Ne, both, z64), Ty::B1)
                }
                _ => more,
            }
        };
        self.side_exit(
            take,
            ExitKind::Direct {
                target,
                backedge: target <= i.ip(),
            },
        );
        Ok(Flow::Next)
    }

    fn conditional(&mut self, i: &Instruction, m: M, cc: Cc) -> Result<Flow, Error> {
        if i.is_jcc_short_or_near() {
            let target = i.near_branch_target();
            let c = self.cond(cc);
            if self.has_internal_branch(i.next_ip(), target) {
                return Ok(Flow::Branch { cond: c, target });
            }
            if self.is_skipped_cold_branch(i.next_ip(), target) {
                let inv = self.cond(cc.negate());
                self.side_exit(
                    inv,
                    ExitKind::Direct {
                        target: i.next_ip(),
                        backedge: false,
                    },
                );
                return Ok(Flow::Jump { target });
            }
            self.side_exit(
                c,
                ExitKind::Direct {
                    target,
                    backedge: target <= i.ip(),
                },
            );
            return Ok(Flow::Next);
        }
        match m {
            M::Seto
            | M::Setno
            | M::Setb
            | M::Setae
            | M::Sete
            | M::Setne
            | M::Setbe
            | M::Seta
            | M::Sets
            | M::Setns
            | M::Setp
            | M::Setnp
            | M::Setl
            | M::Setge
            | M::Setle
            | M::Setg => {
                let d = self.loc(i, 0)?;
                let c = self.cond(cc);
                let v = self.cast(Cast::Zext, c, Ty::I8);
                self.put(i, d, v)?;
            }
            M::Cmovo
            | M::Cmovno
            | M::Cmovb
            | M::Cmovae
            | M::Cmove
            | M::Cmovne
            | M::Cmovbe
            | M::Cmova
            | M::Cmovs
            | M::Cmovns
            | M::Cmovp
            | M::Cmovnp
            | M::Cmovl
            | M::Cmovge
            | M::Cmovle
            | M::Cmovg => {
                let d = self.loc(i, 0)?;
                // The source is read (and may fault) even when the condition is false.
                let src = self.read(i, 1, d.ty())?;
                let old = self.get(i, d)?;
                let c = self.cond(cc);
                let v = self.push(Op::Select(c, src, old), d.ty());
                // 32-bit CMOV zero-extends even when it doesn't move.
                self.put(i, d, v)?;
            }
            _ => return Err(unsupported(i, "conditional instruction")),
        }
        Ok(Flow::Next)
    }

    fn alu(&mut self, i: &Instruction, m: M) -> Result<(), Error> {
        let d = self.loc(i, 0)?;
        let ty = d.ty();
        let a = self.get(i, d)?;
        let b = self.read(i, 1, ty)?;
        let (r, f) = match m {
            M::Add => {
                let r = self.bin(BinOp::Add, a, b);
                (r, self.flags_op(FlagOp::Add, a, b, r))
            }
            M::Sub | M::Cmp => {
                let r = self.bin(BinOp::Sub, a, b);
                (r, self.flags_op(FlagOp::Sub, a, b, r))
            }
            M::Adc | M::Sbb => {
                let c = self.cond(Cc::B);
                let cf = self.cast(Cast::Zext, c, ty);
                let (op, fop) = if m == M::Adc {
                    (BinOp::Add, FlagOp::Adc)
                } else {
                    (BinOp::Sub, FlagOp::Sbb)
                };
                let t = self.bin(op, a, b);
                let r = self.bin(op, t, cf);
                (r, self.flags_op(fop, a, b, r))
            }
            _ => {
                let op = match m {
                    M::And | M::Test => BinOp::And,
                    M::Or => BinOp::Or,
                    _ => BinOp::Xor,
                };
                let r = self.bin(op, a, b);
                (r, self.flags_op(FlagOp::Logic, r, r, r))
            }
        };
        self.flags = Some(f);
        if !matches!(m, M::Cmp | M::Test) {
            self.put(i, d, r)?;
        } else if m == M::Test
            && i.op_count() == 2
            && i.op0_kind() == OpKind::Register
            && i.op0_register() == Register::AH
            && i.op1_kind() == OpKind::Immediate8
        {
            self.x87_note_flags(Some(i.immediate8()));
        }
        Ok(())
    }

    fn shift(&mut self, i: &Instruction, m: M) -> Result<(), Error> {
        let d = self.loc(i, 0)?;
        let ty = d.ty();
        let a = self.get(i, d)?;
        let mask = if ty == Ty::I64 { 63 } else { 31 };
        let (fop, bop) = match m {
            M::Shl | M::Sal => (FlagOp::Shl, BinOp::Shl),
            M::Shr => (FlagOp::Shr, BinOp::Lshr),
            M::Sar => (FlagOp::Sar, BinOp::Ashr),
            M::Rol => (FlagOp::Rol, BinOp::Rotl),
            _ => (FlagOp::Ror, BinOp::Rotr),
        };
        let rot = matches!(m, M::Rol | M::Ror);
        let rot_flags = FlagSet::CF.union(FlagSet::OF);
        match i.op_kind(1) {
            OpKind::Immediate8 => {
                let n = i.immediate(1) & mask;
                if n == 0 {
                    // No flags change; a register destination is still written.
                    if let Loc::Reg(_) = d {
                        self.put(i, d, a)?;
                    }
                    return Ok(());
                }
                let k = if rot { n % ty.bits() as u64 } else { n };
                let r = if k == 0 {
                    a
                } else {
                    let c = self.konst(ty, k);
                    self.bin(bop, a, c)
                };
                if rot {
                    let f = self.flags_op(fop, r, r, r);
                    self.merge(rot_flags, f);
                } else {
                    let c = self.konst(ty, n);
                    self.flags = Some(self.flags_op(fop, a, c, r));
                }
                self.put(i, d, r)
            }
            OpKind::Register if i.op1_register() == Register::CL => {
                let cl = self.read_reg(i, Register::CL)?;
                let c = self.cast(Cast::Zext, cl, ty);
                let mk = self.konst(ty, mask);
                let cnt = self.bin(BinOp::And, c, mk);
                let r = self.bin(bop, a, cnt);
                let new = if rot {
                    let f = self.flags_op(fop, r, r, r);
                    let old = self.cur_flags();
                    self.push(
                        Op::FlagsMerge {
                            mask: rot_flags,
                            new: f,
                            old,
                        },
                        Ty::Flags,
                    )
                } else {
                    self.flags_op(fop, a, cnt, r)
                };
                self.count_flags(cnt, new);
                self.put(i, d, r)
            }
            _ => Err(unsupported(i, "shift count operand")),
        }
    }

    /// Masked shift/rotate count as I64: `imm & mask` or `cl & mask`.
    fn count64(&mut self, i: &Instruction, n: u32, mask: u64) -> Result<Value, Error> {
        match i.op_kind(n) {
            OpKind::Immediate8 => Ok(self.konst(Ty::I64, i.immediate(n) & mask)),
            OpKind::Register if i.op_register(n) == Register::CL => {
                let cl = self.read_reg(i, Register::CL)?;
                let c = self.cast(Cast::Zext, cl, Ty::I64);
                let m = self.konst(Ty::I64, mask);
                Ok(self.bin(BinOp::And, c, m))
            }
            _ => Err(unsupported(i, "count operand")),
        }
    }

    /// Flags for a shift-like op whose count may be zero (CL): no change then.
    fn count_flags(&mut self, cnt: Value, new: Value) {
        let old = self.cur_flags();
        if let Op::Const(c) = self.f.op(cnt) {
            if c != 0 {
                self.flags = Some(new);
            }
            return;
        }
        let v = self.push(
            Op::FlagsSel {
                count: cnt,
                new,
                old,
            },
            Ty::Flags,
        );
        self.flags = Some(v);
    }

    /// RCL/RCR: rotate through CF. Count masked, then mod (width + 1) for 8/16 bits.
    fn rotate_carry(&mut self, i: &Instruction, m: M) -> Result<(), Error> {
        let d = self.loc(i, 0)?;
        let ty = d.ty();
        let bits = ty.bits() as u64;
        let a = self.get(i, d)?;
        let cnt = self.count64(i, 1, if ty == Ty::I64 { 63 } else { 31 })?;
        if let Op::Const(0) = self.f.op(cnt) {
            if let Loc::Reg(_) = d {
                self.put(i, d, a)?;
            }
            return Ok(());
        }
        // Rosetta (and the SDM loop) change nothing when the count mod (width + 1) is 0.
        let n = match self.f.op(cnt) {
            Op::Const(c) if bits <= 16 => self.konst(Ty::I64, c % (bits + 1)),
            _ if bits <= 16 => {
                let k = self.konst(Ty::I64, bits + 1);
                self.bin(BinOp::Urem, cnt, k)
            }
            _ => cnt,
        };
        if let Op::Const(0) = self.f.op(n) {
            if let Loc::Reg(_) = d {
                self.put(i, d, a)?;
            }
            return Ok(());
        }
        let c = self.cond(Cc::B);
        let cf = self.cast(Cast::Zext, c, Ty::I64);
        let left = m == M::Rcl;
        let k = |t: &mut Tr, v: u64| t.konst(Ty::I64, v);
        let one = k(self, 1);
        let (r, cf_new) = if bits < 64 {
            // (CF:dst) as a (bits+1)-bit value in 64 bits.
            let za = self.cast(Cast::Zext, a, Ty::I64);
            let kb = k(self, bits);
            let c_hi = self.bin(BinOp::Shl, cf, kb);
            let t = self.bin(BinOp::Or, za, c_hi);
            let mb = k(self, bits + 1);
            let back = self.bin(BinOp::Sub, mb, n);
            let (p, q) = if left {
                (BinOp::Shl, BinOp::Lshr)
            } else {
                (BinOp::Lshr, BinOp::Shl)
            };
            let x1 = self.bin(p, t, n);
            let x2 = self.bin(q, t, back);
            let x = self.bin(BinOp::Or, x1, x2);
            let c = self.bin(BinOp::Lshr, x, kb);
            let c = self.bin(BinOp::And, c, one);
            (self.cast(Cast::Trunc, x, ty), c)
        } else {
            let k64 = k(self, 64);
            let k63 = k(self, 63);
            let inv = self.bin(BinOp::Sub, k64, n);
            let nm1 = self.bin(BinOp::Sub, n, one);
            let nm1 = self.bin(BinOp::And, nm1, k63);
            let inv_m = self.bin(BinOp::And, inv, k63);
            let (r, c) = if left {
                let x1 = self.bin(BinOp::Shl, a, n);
                let x2 = self.bin(BinOp::Shl, cf, nm1);
                let a1 = self.bin(BinOp::Lshr, a, one);
                let x3 = self.bin(BinOp::Lshr, a1, inv_m);
                let x = self.bin(BinOp::Or, x1, x2);
                let x = self.bin(BinOp::Or, x, x3);
                let c = self.bin(BinOp::Lshr, a, inv_m);
                (x, c)
            } else {
                let x1 = self.bin(BinOp::Lshr, a, n);
                let x2 = self.bin(BinOp::Shl, cf, inv_m);
                let a1 = self.bin(BinOp::Shl, a, one);
                let x3 = self.bin(BinOp::Shl, a1, inv_m);
                let x = self.bin(BinOp::Or, x1, x2);
                let x = self.bin(BinOp::Or, x, x3);
                let c = self.bin(BinOp::Lshr, a, nm1);
                (x, c)
            };
            let c = self.bin(BinOp::And, c, one);
            // A zero count changes nothing.
            let z = k(self, 0);
            let zero = self.push(Op::Icmp(crate::ir::IntCc::Eq, n, z), Ty::B1);
            let r = self.push(Op::Select(zero, a, r), Ty::I64);
            let c = self.push(Op::Select(zero, cf, c), Ty::I64);
            (r, c)
        };
        // OF (count 1): RCL MSB(r) ^ CF', RCR MSB(r) ^ MSB-1(r).
        let r64 = self.cast(Cast::Zext, r, Ty::I64);
        let msb_k = k(self, bits - 1);
        let msb = self.bin(BinOp::Lshr, r64, msb_k);
        let msb = self.bin(BinOp::And, msb, one);
        let other = if left {
            cf_new
        } else {
            let kk = k(self, bits - 2);
            let x = self.bin(BinOp::Lshr, r64, kk);
            self.bin(BinOp::And, x, one)
        };
        let of = self.bin(BinOp::Xor, msb, other);
        let k11 = k(self, 11);
        let of = self.bin(BinOp::Shl, of, k11);
        let raw_bits = self.bin(BinOp::Or, cf_new, of);
        let raw = self.flags_op(FlagOp::Raw, raw_bits, raw_bits, raw_bits);
        let old = self.cur_flags();
        let new = self.push(
            Op::FlagsMerge {
                mask: FlagSet::CF.union(FlagSet::OF),
                new: raw,
                old,
            },
            Ty::Flags,
        );
        self.count_flags(n, new);
        self.put(i, d, r)
    }

    /// SHLD/SHRD dst, src, count: shift dst, filling from src.
    fn double_shift(&mut self, i: &Instruction, m: M) -> Result<(), Error> {
        let d = self.loc(i, 0)?;
        let ty = d.ty();
        let bits = ty.bits() as u64;
        let a = self.get(i, d)?;
        let s = self.read_reg(i, i.op1_register())?;
        let cnt = self.count64(i, 2, if ty == Ty::I64 { 63 } else { 31 })?;
        if let Op::Const(0) = self.f.op(cnt) {
            if let Loc::Reg(_) = d {
                self.put(i, d, a)?;
            }
            return Ok(());
        }
        let left = m == M::Shld;
        let k = |t: &mut Tr, v: u64| t.konst(Ty::I64, v);
        let r = if matches!(ty, Ty::I32 | Ty::I64)
            && let Op::Const(c) = self.f.op(cnt)
            && c > 0
            && c < bits
        {
            let (hi, lo, lsb) = if left {
                (a, s, (bits - c) as u8)
            } else {
                (s, a, c as u8)
            };
            self.push(Op::Extr { hi, lo, lsb }, ty)
        } else if bits < 64 {
            let za = self.cast(Cast::Zext, a, Ty::I64);
            let zs = self.cast(Cast::Zext, s, Ty::I64);
            let kb = k(self, bits);
            let (hi, lo) = if left { (za, zs) } else { (zs, za) };
            let h = self.bin(BinOp::Shl, hi, kb);
            let t = self.bin(BinOp::Or, h, lo);
            let x = if left {
                let x = self.bin(BinOp::Shl, t, cnt);
                self.bin(BinOp::Lshr, x, kb)
            } else {
                self.bin(BinOp::Lshr, t, cnt)
            };
            self.cast(Cast::Trunc, x, ty)
        } else {
            let one = k(self, 1);
            let k63 = k(self, 63);
            let inv = self.bin(BinOp::Sub, k63, cnt);
            if left {
                let x1 = self.bin(BinOp::Shl, a, cnt);
                let s1 = self.bin(BinOp::Lshr, s, one);
                let x2 = self.bin(BinOp::Lshr, s1, inv);
                self.bin(BinOp::Or, x1, x2)
            } else {
                let x1 = self.bin(BinOp::Lshr, a, cnt);
                let s1 = self.bin(BinOp::Shl, s, one);
                let x2 = self.bin(BinOp::Shl, s1, inv);
                self.bin(BinOp::Or, x1, x2)
            }
        };
        let n = self.cast(Cast::Trunc, cnt, ty);
        let f = self.flags_op(if left { FlagOp::Shl } else { FlagOp::Shrd }, a, n, r);
        self.count_flags(n, f);
        self.put(i, d, r)
    }

    fn jmp(&mut self, i: &Instruction) -> Result<Flow, Error> {
        if matches!(
            i.code(),
            Code::Jmp_m1616 | Code::Jmp_m1632 | Code::Jmp_m1664
        ) {
            // Far indirect jump (`FF /5`): AMD64/FEX reads a 32-bit offset + 16-bit CS
            // for both `m16:32` and `m16:64` (16-bit offset + 16-bit CS for `m16:16`).
            let (off_ty, cs_off) = if i.code() == Code::Jmp_m1616 {
                (Ty::I16, 2u64)
            } else {
                (Ty::I32, 4u64)
            };
            let a_off = self.addr(i)?;
            let off = self.load(a_off, off_ty);
            let d_cs = self.konst(Ty::I64, cs_off);
            let a_cs = self.addr_with_delta(i, Some(d_cs))?;
            let _new_cs = self.load(a_cs, Ty::I16);
            let target = self.cast(Cast::Zext, off, Ty::I64);
            self.exit(ExitKind::Indirect(target));
            return Ok(Flow::End);
        }
        match i.op0_kind() {
            OpKind::NearBranch64 => {
                let target = i.near_branch_target();
                if self.is_internal_jump(i.next_ip(), target) {
                    return Ok(Flow::Jump { target });
                }
                self.exit(ExitKind::Direct {
                    target,
                    backedge: target <= i.ip(),
                });
            }
            OpKind::Register | OpKind::Memory if i.op_count() == 1 => {
                let t = self.read(i, 0, Ty::I64)?;
                if self.f.ty(t) != Ty::I64 {
                    return Err(unsupported(i, "non-64-bit indirect jump"));
                }
                self.exit(ExitKind::Indirect(t));
            }
            _ => return Err(unsupported(i, "jump form")),
        }
        Ok(Flow::End)
    }

    /// `call rel32` / `call r/m64` / `call far m16:{16,32,64}`: push the return
    /// RIP (and CS for far calls), then exit.
    fn call(&mut self, i: &Instruction) -> Result<Flow, Error> {
        if matches!(
            i.code(),
            Code::Call_m1616 | Code::Call_m1632 | Code::Call_m1664
        ) {
            // Far indirect call (`FF /3`): AMD64/FEX reads a 32-bit offset + 16-bit CS
            // for both `m16:32` and `m16:64` (16-bit offset + 16-bit CS for `m16:16`),
            // and pushes CS then return RIP at the operand width (2, 4, or 8 bytes).
            let (off_ty, cs_off, push_ty) = match i.code() {
                Code::Call_m1616 => (Ty::I16, 2u64, Ty::I16),
                Code::Call_m1632 => (Ty::I32, 4u64, Ty::I32),
                _ => (Ty::I32, 4u64, Ty::I64),
            };
            let a_off = self.addr(i)?;
            let off = self.load(a_off, off_ty);
            let d_cs = self.konst(Ty::I64, cs_off);
            let a_cs = self.addr_with_delta(i, Some(d_cs))?;
            let _new_cs = self.load(a_cs, Ty::I16);
            let cur_cs = self.read_seg_sel(i, Register::CS)?;
            let cs_push = self.cast(Cast::Zext, cur_cs, push_ty);
            let ret_push = self.konst(push_ty, i.next_ip());
            let slot = u64::from(push_ty.bits() / 8);
            let rsp = self.reg64(4);
            let k_2slot = self.konst(Ty::I64, 2 * slot);
            let nrsp = self.bin(BinOp::Sub, rsp, k_2slot);
            let k_slot = self.konst(Ty::I64, slot);
            let p_cs = self.bin(BinOp::Add, nrsp, k_slot);
            self.push(Op::SyncSp(nrsp), Ty::Unit);
            self.store_stack(p_cs, cs_push);
            self.store_stack(nrsp, ret_push);
            self.regs[4] = Some(nrsp);
            let target = self.cast(Cast::Zext, off, Ty::I64);
            self.exit(ExitKind::Indirect(target));
            return Ok(Flow::End);
        }
        // The target is read first: `call [rsp+8]` and `call rsp` see the old RSP.
        let target = match i.code() {
            Code::Call_rel32_64 => None,
            Code::Call_rm64 => Some(self.read(i, 0, Ty::I64)?),
            _ => return Err(unsupported(i, "call form")),
        };
        let ret = self.konst(Ty::I64, i.next_ip());
        let rsp = self.reg64(4);
        let s = self.konst(Ty::I64, 8);
        let nrsp = self.bin(BinOp::Sub, rsp, s);
        self.push(Op::SyncSp(nrsp), Ty::Unit);
        self.store_stack(nrsp, ret);
        self.regs[4] = Some(nrsp);
        match target {
            None => {
                let target = i.near_branch_target();
                self.exit(ExitKind::CallDirect {
                    target,
                    ret_pc: i.next_ip(),
                    ret,
                    backedge: target <= i.ip(),
                });
            }
            Some(t) => self.exit(ExitKind::CallIndirect {
                target: t,
                ret_pc: i.next_ip(),
                ret,
            }),
        }
        Ok(Flow::End)
    }

    /// `ret` / `ret imm16` / `retf` / `retf imm16`: pop RIP (and CS for far
    /// returns), then release `imm16` more bytes.
    fn ret(&mut self, i: &Instruction) -> Result<Flow, Error> {
        match i.code() {
            Code::Retfw
            | Code::Retfw_imm16
            | Code::Retfd
            | Code::Retfd_imm16
            | Code::Retfq
            | Code::Retfq_imm16 => {
                let (slot_ty, extra) = match i.code() {
                    Code::Retfw => (Ty::I16, 0u64),
                    Code::Retfw_imm16 => (Ty::I16, u64::from(i.immediate16())),
                    Code::Retfd => (Ty::I32, 0u64),
                    Code::Retfd_imm16 => (Ty::I32, u64::from(i.immediate16())),
                    Code::Retfq => (Ty::I64, 0u64),
                    _ => (Ty::I64, u64::from(i.immediate16())),
                };
                let slot = u64::from(slot_ty.bits() / 8);
                let rsp = self.reg64(4);
                let raw_ip = self.load_stack(rsp, slot_ty);
                let k_slot = self.konst(Ty::I64, slot);
                let p_cs = self.bin(BinOp::Add, rsp, k_slot);
                let _new_cs = self.load_stack(p_cs, slot_ty);
                let target = self.cast(Cast::Zext, raw_ip, Ty::I64);
                let k_inc = self.konst(Ty::I64, 2 * slot + extra);
                let nrsp = self.bin(BinOp::Add, rsp, k_inc);
                self.regs[4] = Some(nrsp);
                self.exit(ExitKind::Indirect(target));
                return Ok(Flow::End);
            }
            _ => {}
        }
        let extra = match i.code() {
            Code::Retnq => 0,
            Code::Retnq_imm16 => u64::from(i.immediate16()),
            _ => return Err(unsupported(i, "ret form")),
        };
        let rsp = self.reg64(4);
        let target = self.load_stack(rsp, Ty::I64);
        let s = self.konst(Ty::I64, 8 + extra);
        let nrsp = self.bin(BinOp::Add, rsp, s);
        self.regs[4] = Some(nrsp);
        self.exit(ExitKind::Ret(target));
        Ok(Flow::End)
    }

    fn stack_size(i: &Instruction) -> Result<Ty, Error> {
        Ty::from_bytes(i.stack_pointer_increment().unsigned_abs() as usize)
            .filter(|t| matches!(t, Ty::I16 | Ty::I64))
            .ok_or_else(|| unsupported(i, "stack operand size"))
    }

    fn push_op(&mut self, i: &Instruction) -> Result<(), Error> {
        let ty = Self::stack_size(i)?;
        // Operands (including `push rsp` and RSP-based addresses) use the old RSP.
        let v = self.read(i, 0, ty)?;
        if self.f.ty(v) != ty {
            return Err(unsupported(i, "push operand size"));
        }
        let rsp = self.reg64(4);
        let s = self.konst(Ty::I64, ty.bits() as u64 / 8);
        let nrsp = self.bin(BinOp::Sub, rsp, s);
        self.push(Op::SyncSp(nrsp), Ty::Unit);
        self.store_stack(nrsp, v);
        self.regs[4] = Some(nrsp);
        Ok(())
    }

    /// PUSHFQ: the six status flags, bit 1, IF = 1 (user mode, IOPL 0), DF,
    /// and TF/NT/AC/ID as the last POPFQ left them. RF and VM read as 0.
    fn pushfq(&mut self) {
        let v = self.eflags_image();
        let rsp = self.reg64(4);
        let eight = self.konst(Ty::I64, 8);
        let nrsp = self.bin(BinOp::Sub, rsp, eight);
        self.push(Op::SyncSp(nrsp), Ty::Unit);
        self.store_stack(nrsp, v);
        self.regs[4] = Some(nrsp);
    }

    /// The EFLAGS image PUSHF stores (I64).
    pub(super) fn eflags_image(&mut self) -> Value {
        let f = self.cur_flags();
        let bits = self.push(Op::FlagsBits(f), Ty::I64);
        let fixed = self.konst(Ty::I64, 0x202);
        let v = self.bin(BinOp::Or, bits, fixed);
        let df = self.push(Op::GetDf, Ty::I64);
        let ten = self.konst(Ty::I64, 10);
        let df = self.bin(BinOp::Shl, df, ten);
        let v = self.bin(BinOp::Or, v, df);
        let sys = self.push(Op::GetEflagsSys, Ty::I64);
        self.bin(BinOp::Or, v, sys)
    }

    /// POPFQ at CPL 3, IOPL 0: the status flags, DF, and TF/NT/AC/ID change;
    /// IF and IOPL stay (no fault: POPF just leaves them); RF, VM, VIF, VIP
    /// are not writable. A POPF that sets TF leaves the region
    /// ([`Tr::tf_dispatch`]); the runtime single-steps from there.
    fn popfq(&mut self, i: &Instruction) {
        let rsp = self.reg64(4);
        let v = self.load_stack(rsp, Ty::I64);
        let eight = self.konst(Ty::I64, 8);
        let nrsp = self.bin(BinOp::Add, rsp, eight);
        self.regs[4] = Some(nrsp);
        let sys = self.set_eflags(v);
        self.tf_dispatch(sys, i.next_ip());
    }

    /// After a POPF: if the new TF is set, leave for the runtime at `next`
    /// (`TrapKind::Dispatch`, never linked), which runs every instruction
    /// from there as its own region and raises #DB after each while TF stays
    /// set (Intel SDM Vol. 3 §18.3.1.4: the trap follows the instruction
    /// after the POPF that set TF). `sys` is the new `eflags_sys`.
    pub(super) fn tf_dispatch(&mut self, sys: Value, next: u64) {
        let tf = self.konst(Ty::I64, 1 << 8);
        let set = self.bin(BinOp::And, sys, tf);
        let zero = self.konst(Ty::I64, 0);
        let cond = self.push(Op::Icmp(IntCc::Ne, set, zero), Ty::B1);
        self.side_exit(
            cond,
            ExitKind::Trap {
                kind: TrapKind::Dispatch,
                pc: next,
            },
        );
    }

    /// 64-bit-mode `66 9c` / `66 9d` (PUSHFW / POPFW): RSP moves by 2.
    fn pushf_popf16(&mut self, i: &Instruction, m: M) -> Result<(), Error> {
        if i.code() != Code::Pushfw && i.code() != Code::Popfw {
            return Err(unsupported(i, "PUSHF/POPF form"));
        }
        let rsp = self.reg64(4);
        let two = self.konst(Ty::I64, 2);
        if m == M::Pushf {
            let v = self.eflags_image();
            let v = self.cast(Cast::Trunc, v, Ty::I16);
            let nrsp = self.bin(BinOp::Sub, rsp, two);
            self.push(Op::SyncSp(nrsp), Ty::Unit);
            self.store_stack(nrsp, v);
            self.regs[4] = Some(nrsp);
        } else {
            // The load runs first (I3): a fault leaves RSP and EFLAGS alone.
            let v = self.load_stack(rsp, Ty::I16);
            let nrsp = self.bin(BinOp::Add, rsp, two);
            self.regs[4] = Some(nrsp);
            let sys = self.set_eflags_lo16(v);
            self.tf_dispatch(sys, i.next_ip());
        }
        Ok(())
    }

    /// POPFW: the popped word (I16) replaces EFLAGS[15:0] under the POPF
    /// rules; the upper half (AC, ID) stays.
    pub(super) fn set_eflags_lo16(&mut self, v16: Value) -> Value {
        let lo = self.cast(Cast::Zext, v16, Ty::I64);
        let old = self.eflags_image();
        let hi = self.konst(Ty::I64, 0xffff_0000);
        let old = self.bin(BinOp::And, old, hi);
        let v = self.bin(BinOp::Or, old, lo);
        self.set_eflags(v)
    }

    /// What POPF does with the popped image `v` (I64); returns the new
    /// `eflags_sys` (I64).
    pub(super) fn set_eflags(&mut self, v: Value) -> Value {
        let raw = self.flags_op(FlagOp::Raw, v, v, v);
        self.merge(FlagSet::ALL, raw);
        let ten = self.konst(Ty::I64, 10);
        let df = self.bin(BinOp::Lshr, v, ten);
        let one = self.konst(Ty::I64, 1);
        let df = self.bin(BinOp::And, df, one);
        self.push(Op::SetDf(df), Ty::Unit);
        let mask = self.konst(Ty::I64, crate::state::EFLAGS_SYS_MASK);
        let sys = self.bin(BinOp::And, v, mask);
        self.push(Op::SetEflagsSys(sys), Ty::Unit);
        sys
    }

    /// 64-bit `ENTER imm16, imm8` (`Enterq` and `Enterw`) for nesting levels `0..=31`.
    fn enter64(&mut self, i: &Instruction) -> Result<(), Error> {
        let ty = match i.code() {
            Code::Enterq_imm16_imm8 => Ty::I64,
            Code::Enterw_imm16_imm8 => Ty::I16,
            _ => return Err(unsupported(i, "ENTER form")),
        };
        let elem = u64::from(ty.bits() / 8);
        let alloc = u64::from(i.immediate16());
        let level = usize::from(i.immediate8_2nd() & 31);
        let old_rbp = self.reg64(5);
        let old_bp_val = self.cast(Cast::Trunc, old_rbp, ty);
        // Load all outer display pointers before touching stack or registers (I3).
        let mut frame_ptrs = [Value(0); 31];
        if level > 1 {
            for (idx, slot) in frame_ptrs.iter_mut().enumerate().take(level - 1) {
                let off = self.konst(Ty::I64, ((idx + 1) as u64) * elem);
                let a = self.bin(BinOp::Sub, old_rbp, off);
                *slot = self.load_stack(a, ty);
            }
        }
        let rsp = self.reg64(4);
        let pushed = elem * (level as u64 + 1);
        let k_pushed = self.konst(Ty::I64, pushed);
        let push_end = self.bin(BinOp::Sub, rsp, k_pushed);
        self.push(Op::SyncSp(push_end), Ty::Unit);
        let k_elem = self.konst(Ty::I64, elem);
        let frame_temp = self.bin(BinOp::Sub, rsp, k_elem);
        self.store_stack(frame_temp, old_bp_val);
        if level > 0 {
            for (idx, &fp) in frame_ptrs.iter().enumerate().take(level - 1) {
                let off = self.konst(Ty::I64, ((idx + 2) as u64) * elem);
                let a = self.bin(BinOp::Sub, rsp, off);
                self.store_stack(a, fp);
            }
            let ft_val = self.cast(Cast::Trunc, frame_temp, ty);
            self.store_stack(push_end, ft_val);
        }
        let final_rsp = if alloc == 0 {
            push_end
        } else {
            let k_alloc = self.konst(Ty::I64, alloc);
            self.bin(BinOp::Sub, push_end, k_alloc)
        };
        self.regs[4] = Some(final_rsp);
        if ty == Ty::I64 {
            self.regs[5] = Some(frame_temp);
        } else {
            let bp16 = self.cast(Cast::Trunc, frame_temp, Ty::I16);
            self.write_reg(i, Register::BP, bp16)?;
        }
        Ok(())
    }

    fn pop_op(&mut self, i: &Instruction) -> Result<(), Error> {
        let ty = Self::stack_size(i)?;
        if i.op0_kind() == OpKind::Register && i.op0_register().is_segment_register() {
            let r = i.op0_register();
            if r == Register::CS {
                return Err(unsupported(i, "POP CS"));
            }
            let rsp = self.reg64(4);
            let v = self.load_stack(rsp, ty);
            let s = self.konst(Ty::I64, ty.bits() as u64 / 8);
            let nrsp = self.bin(BinOp::Add, rsp, s);
            self.regs[4] = Some(nrsp);
            let v16 = self.cast(Cast::Trunc, v, Ty::I16);
            return self.write_seg_sel(i, r, v16);
        }
        let rsp = self.reg64(4);
        let v = self.load_stack(rsp, ty);
        let s = self.konst(Ty::I64, ty.bits() as u64 / 8);
        let nrsp = self.bin(BinOp::Add, rsp, s);
        self.regs[4] = Some(nrsp);
        // An RSP-based destination address uses the incremented RSP (SDM).
        let d = self.loc(i, 0)?;
        if d.ty() != ty {
            return Err(unsupported(i, "pop operand size"));
        }
        self.put(i, d, v)
    }

    pub(super) fn xchg(&mut self, i: &Instruction) -> Result<(), Error> {
        let (l0, l1) = (self.loc(i, 0)?, self.loc(i, 1)?);
        match (l0, l1) {
            (Loc::Reg(r0), Loc::Reg(r1)) => {
                let a = self.read_reg(i, r0)?;
                let b = self.read_reg(i, r1)?;
                self.write_reg(i, r0, b)?;
                self.write_reg(i, r1, a)
            }
            (Loc::Mem(addr, ty), Loc::Reg(r)) | (Loc::Reg(r), Loc::Mem(addr, ty)) => {
                let v = self.read_reg(i, r)?;
                let old = self.push(
                    Op::Rmw {
                        op: RmwOp::Swap,
                        addr,
                        v,
                    },
                    ty,
                );
                self.write_reg(i, r, old)
            }
            _ => Err(unsupported(i, "xchg operands")),
        }
    }

    /// ADX (`ADCX` / `ADOX`): unsigned add-with-carry on independent flag chains.
    /// `ADCX` reads/writes only `CF`; `ADOX` reads/writes only `OF`.
    fn adx(&mut self, i: &Instruction, m: M) -> Result<(), Error> {
        if i.op0_kind() != OpKind::Register {
            return Err(unsupported(i, "ADX destination"));
        }
        let dst_reg = i.op0_register();
        let ty = Ty::from_bytes(dst_reg.size())
            .filter(|t| matches!(t, Ty::I32 | Ty::I64))
            .ok_or_else(|| unsupported(i, "ADX operand size"))?;
        // Read operands before touching flags or dst so a memory fault preserves state (I3).
        let a = self.read_reg(i, dst_reg)?;
        let b = self.read(i, 1, ty)?;
        if m == M::Adcx {
            let c = self.cond(Cc::B);
            let cf = self.cast(Cast::Zext, c, ty);
            let t = self.bin(BinOp::Add, a, b);
            let r = self.bin(BinOp::Add, t, cf);
            let f = self.flags_op(FlagOp::Adc, a, b, r);
            self.merge(FlagSet::CF, f);
            self.write_reg(i, dst_reg, r)
        } else {
            let c = self.cond(Cc::O);
            let (r, cout) = if ty == Ty::I32 {
                let a64 = self.cast(Cast::Zext, a, Ty::I64);
                let b64 = self.cast(Cast::Zext, b, Ty::I64);
                let c64 = self.cast(Cast::Zext, c, Ty::I64);
                let t = self.bin(BinOp::Add, a64, b64);
                let sum = self.bin(BinOp::Add, t, c64);
                let r = self.cast(Cast::Trunc, sum, Ty::I32);
                let k32 = self.konst(Ty::I64, 32);
                let cout = self.bin(BinOp::Lshr, sum, k32);
                (r, cout)
            } else {
                let cin = self.cast(Cast::Zext, c, Ty::I64);
                let t = self.bin(BinOp::Add, a, b);
                let r = self.bin(BinOp::Add, t, cin);
                // Unsigned carry-out of a + b + cin = MSB((a & b) | ((a | b) & !r)).
                let ab_and = self.bin(BinOp::And, a, b);
                let ab_or = self.bin(BinOp::Or, a, b);
                let not_r = self.push(Op::Un(UnOp::Not, r), Ty::I64);
                let t2 = self.bin(BinOp::And, ab_or, not_r);
                let cy = self.bin(BinOp::Or, ab_and, t2);
                let k63 = self.konst(Ty::I64, 63);
                let cout = self.bin(BinOp::Lshr, cy, k63);
                (r, cout)
            };
            let k11 = self.konst(Ty::I64, 11);
            let of = self.bin(BinOp::Shl, cout, k11);
            let raw = self.flags_op(FlagOp::Raw, of, of, of);
            self.merge(FlagSet::OF, raw);
            self.write_reg(i, dst_reg, r)
        }
    }

    /// Read a 16-bit segment selector operand (register low word or `m16`).
    fn read_selector(&mut self, i: &Instruction, n: u32) -> Result<Value, Error> {
        match i.op_kind(n) {
            OpKind::Register => {
                let v = self.read_reg(i, i.op_register(n))?;
                Ok(if self.f.ty(v) == Ty::I16 {
                    v
                } else {
                    self.cast(Cast::Trunc, v, Ty::I16)
                })
            }
            OpKind::Memory => {
                if i.memory_size().size() != 2 {
                    return Err(unsupported(i, "selector memory size"));
                }
                let a = self.addr(i)?;
                Ok(self.load(a, Ty::I16))
            }
            _ => Err(unsupported(i, "selector operand")),
        }
    }

    /// `VERR`, `VERW`, `LAR`, `LSL` under flat user-mode Windows/Wine selectors
    /// (GDT, `TI=0`, `RPL=3`):
    /// - `0x23`: 32-bit user code (readable, not writable, AR `0x00CF_FB00`, limit `0xFFFF_FFFF`)
    /// - `0x33`: 64-bit user code (readable, not writable, AR `0x00AF_FB00`, limit `0xFFFF_FFFF`)
    /// - `0x2b`, `0x53`: flat user data / FS TEB (readable & writable, AR `0x00CF_F300`, limit `0xFFFF_FFFF`)
    /// - All other selectors (null, kernel, `RPL < 3`, LDT, unknown): `ZF = 0`, dest unchanged.
    fn seg_query(&mut self, i: &Instruction, m: M) -> Result<(), Error> {
        let has_dst = matches!(m, M::Lar | M::Lsl);
        let dst = if has_dst {
            if i.op0_kind() != OpKind::Register {
                return Err(unsupported(i, "LAR/LSL destination"));
            }
            let r = i.op0_register();
            let idx = self.gpr_index(i, r)?;
            if !matches!(r.size(), 2 | 4 | 8) {
                return Err(unsupported(i, "LAR/LSL destination size"));
            }
            Some((r, idx))
        } else {
            None
        };
        // Load selector first so a memory fault leaves dest and ZF untouched (I3).
        let sel = self.read_selector(i, if has_dst { 1 } else { 0 })?;
        let sel32 = self.cast(Cast::Zext, sel, Ty::I32);
        let is_sel = |t: &mut Tr, v: u16| -> Value {
            let kv = t.konst(Ty::I32, u64::from(v));
            let b = t.push(Op::Icmp(IntCc::Eq, sel32, kv), Ty::B1);
            t.cast(Cast::Zext, b, Ty::I32)
        };
        let is_2b = is_sel(self, 0x2b);
        let is_53 = is_sel(self, 0x53);
        let is_data = self.bin(BinOp::Or, is_2b, is_53);
        let (valid_i, is_23, is_33) = if m == M::Verw {
            (is_data, is_data, is_data)
        } else {
            let is_23 = is_sel(self, 0x23);
            let is_33 = is_sel(self, 0x33);
            let is_code = self.bin(BinOp::Or, is_23, is_33);
            (self.bin(BinOp::Or, is_data, is_code), is_23, is_33)
        };
        if let Some((dst_reg, idx)) = dst {
            let zero = self.konst(Ty::I32, 0);
            let valid = self.push(Op::Icmp(IntCc::Ne, valid_i, zero), Ty::B1);
            let val32 = if m == M::Lsl {
                self.konst(Ty::I32, 0xffff_ffff)
            } else {
                let c_23 = self.push(Op::Icmp(IntCc::Ne, is_23, zero), Ty::B1);
                let c_33 = self.push(Op::Icmp(IntCc::Ne, is_33, zero), Ty::B1);
                let ar_data = self.konst(Ty::I32, 0x00cf_f300);
                let ar_23 = self.konst(Ty::I32, 0x00cf_fb00);
                let ar_33 = self.konst(Ty::I32, 0x00af_fb00);
                let v = self.push(Op::Select(c_23, ar_23, ar_data), Ty::I32);
                self.push(Op::Select(c_33, ar_33, v), Ty::I32)
            };
            if dst_reg.size() == 2 {
                let old16 = self.read_reg(i, dst_reg)?;
                let new16 = self.cast(Cast::Trunc, val32, Ty::I16);
                let res16 = self.push(Op::Select(valid, new16, old16), Ty::I16);
                self.write_reg(i, dst_reg, res16)?;
            } else {
                // 32-bit and 64-bit dests both zero-extend val32 to 64 bits on ZF=1,
                // and leave the entire 64-bit register untouched on ZF=0 (SDM).
                let old64 = self.reg64(idx);
                let new64 = self.cast(Cast::Zext, val32, Ty::I64);
                let res64 = self.push(Op::Select(valid, new64, old64), Ty::I64);
                self.regs[idx] = Some(res64);
            }
        }
        let six = self.konst(Ty::I32, 6);
        let zf = self.bin(BinOp::Shl, valid_i, six);
        let raw = self.flags_op(FlagOp::Raw, zf, zf, zf);
        self.merge(FlagSet::ZF, raw);
        Ok(())
    }

    /// SGDT/SIDT at CPL 3 without UMIP: a 2-byte limit, then the base (8
    /// bytes in 64-bit mode, 4 in 32-bit). User mode can't see the real
    /// tables, so Armor stores the dummy values FEX reports
    /// (`FEXCore/Source/Interface/Core/OpcodeDispatcher.cpp:3084-3121`, as
    /// Linux's UMIP emulation): GDT limit 0 at `0xffff_ffff_fffe_0000`, IDT
    /// limit `0xfff` at `0xffff_fe00_0000_0000`, the low halves in 32-bit
    /// mode. Denuvo (Jurassic World Evolution 2) probes them during start-up.
    /// The base is stored first: a page-crossing operand faults before
    /// anything is written.
    fn sgdt_sidt(&mut self, i: &Instruction, m: M) -> Result<(), Error> {
        if i.op0_kind() != OpKind::Memory {
            return Err(unsupported(i, "SGDT/SIDT register operand"));
        }
        let (limit, base) = if m == M::Sgdt {
            (0, 0xffff_ffff_fffe_0000)
        } else {
            (0xfff, 0xffff_fe00_0000_0000)
        };
        let two = self.konst(Ty::I64, 2);
        let a2 = self.addr_with_delta(i, Some(two))?;
        let b = if self.x86 {
            self.konst(Ty::I32, base & 0xffff_ffff)
        } else {
            self.konst(Ty::I64, base)
        };
        self.store(a2, b);
        let a = self.addr(i)?;
        let l = self.konst(Ty::I16, limit);
        self.store(a, l);
        Ok(())
    }

    /// SLDT/SMSW at CPL 3: the LDT selector (0, no LDT) and CR0's low bits
    /// (`0x8005_0033`: PG, AM, WP, NE, ET, MP, PE), the values FEX reports
    /// (`OpcodeDispatcher.cpp:3123-3197`). A memory destination takes 16 bits
    /// whatever the operand size; a 16-bit register keeps its upper bits, a
    /// 32-bit one in 64-bit mode keeps bits 63:32 (FEX inserts into the low
    /// 32), a 64-bit one gets the value zero-extended.
    fn sldt_smsw(&mut self, i: &Instruction, m: M) -> Result<(), Error> {
        let val: u64 = match m {
            M::Smsw => 0x8005_0033,
            M::Str => 0x40,
            _ => 0,
        };
        match i.op0_kind() {
            OpKind::Memory => {
                let a = self.addr(i)?;
                let v = self.konst(Ty::I16, val & 0xffff);
                self.store(a, v);
            }
            OpKind::Register => {
                let r = i.op0_register();
                match r.size() {
                    2 => {
                        let v = self.konst(Ty::I16, val & 0xffff);
                        self.write_reg(i, r, v)?;
                    }
                    4 if !self.x86 && m != M::Str => {
                        let idx = self.gpr_index(i, r)?;
                        let old = self.reg64(idx);
                        let v = self.konst(Ty::I32, val);
                        let new = self.push(
                            Op::Insert {
                                base: old,
                                v,
                                lsb: 0,
                            },
                            Ty::I64,
                        );
                        self.regs[idx] = Some(new);
                    }
                    4 => {
                        let v = self.konst(Ty::I32, val);
                        self.write_reg(i, r, v)?;
                    }
                    8 => {
                        let v = self.konst(Ty::I64, val);
                        self.write_reg(i, r, v)?;
                    }
                    _ => return Err(unsupported(i, "SLDT/SMSW/STR destination size")),
                }
            }
            _ => return Err(unsupported(i, "SLDT/SMSW/STR destination")),
        }
        Ok(())
    }

    /// `mov r/m, Sreg` (`8C /r`) and `mov Sreg, r/m16` (`8E /r`) in both 64-bit
    /// and 32-bit modes. Returns `Ok(true)` if handled, `Ok(false)` otherwise.
    ///
    /// - `mov Sreg, r/m16`: updates the 16-bit selector in [`Tr::seg_sel`]
    ///   without altering `CpuState.seg_base` (memory sources always load
    ///   strictly 16 bits for exact `#PF` I3 state; `CS` stays `#UD`/unsupported).
    /// - `mov r/m, Sreg`: memory destinations always store 16 bits regardless of
    ///   `66h`/`REX.W` (Intel SDM); 16-bit GPRs insert into the low word and
    ///   32/64-bit GPRs zero-extend to 32/64 bits.
    fn try_mov_sreg(&mut self, i: &Instruction) -> Result<bool, Error> {
        if i.op0_kind() == OpKind::Register && i.op0_register().is_segment_register() {
            let dst = i.op0_register();
            if dst == Register::CS {
                return Err(unsupported(i, "CS selector load"));
            }
            // Linux i386 guests load TLS via `set_thread_area` + `mov gs/fs, r/m16`;
            // let `armor-linux::emulate::try_emulate32` resolve the GDT base.
            if self.x86 && self.linux_syscall && matches!(dst, Register::FS | Register::GS) {
                return Err(unsupported(i, "Linux i386 FS/GS selector load"));
            }
            let v16 = match i.op1_kind() {
                OpKind::Register => {
                    let v = self.read_reg(i, i.op1_register())?;
                    self.cast(Cast::Trunc, v, Ty::I16)
                }
                OpKind::Memory => {
                    let a = self.addr(i)?;
                    self.load(a, Ty::I16)
                }
                _ => return Err(unsupported(i, "segment mov source")),
            };
            self.write_seg_sel(i, dst, v16)?;
            return Ok(true);
        }
        if i.op1_kind() == OpKind::Register && i.op1_register().is_segment_register() {
            let src = i.op1_register();
            if self.x86 && self.linux_syscall && matches!(src, Register::FS | Register::GS) {
                return Err(unsupported(i, "Linux i386 FS/GS selector read"));
            }
            let sel16 = self.read_seg_sel(i, src)?;
            match i.op0_kind() {
                OpKind::Register => {
                    let r = i.op0_register();
                    let ty = Ty::from_bytes(r.size())
                        .filter(|t| matches!(t, Ty::I16 | Ty::I32 | Ty::I64))
                        .ok_or_else(|| unsupported(i, "segment mov destination size"))?;
                    let v = self.cast(Cast::Zext, sel16, ty);
                    self.write_reg(i, r, v)?;
                }
                OpKind::Memory => {
                    let a = self.addr(i)?;
                    self.store(a, sel16);
                }
                _ => return Err(unsupported(i, "segment mov destination")),
            }
            return Ok(true);
        }
        Ok(false)
    }

    /// x86-64 `iretq` (`48 CF`): pop `[RIP, CS, RFLAGS, RSP, SS]` from
    /// `[rsp + 0..40)`, update user-writable RFLAGS and `RSP`, and exit
    /// indirectly to `RIP`. All five loads run before committing `RSP` or flags
    /// so a `#PF` on any qword (including `CS`/`SS`) preserves exact I3 state.
    fn iretq(&mut self) -> Result<Flow, Error> {
        let rsp = self.reg64(4);
        let new_rip = self.load_stack(rsp, Ty::I64);
        let k8 = self.konst(Ty::I64, 8);
        let p8 = self.bin(BinOp::Add, rsp, k8);
        let _cs = self.load_stack(p8, Ty::I64);
        let k16 = self.konst(Ty::I64, 16);
        let p16 = self.bin(BinOp::Add, rsp, k16);
        let new_rflags = self.load_stack(p16, Ty::I64);
        let k24 = self.konst(Ty::I64, 24);
        let p24 = self.bin(BinOp::Add, rsp, k24);
        let new_rsp = self.load_stack(p24, Ty::I64);
        let k32 = self.konst(Ty::I64, 32);
        let p32 = self.bin(BinOp::Add, rsp, k32);
        let _ss = self.load_stack(p32, Ty::I64);
        // TF from IRETQ: no `tf_dispatch` (the target isn't a constant); the
        // runtime steps only once this indirect exit reaches its dispatcher.
        let _ = self.set_eflags(new_rflags);
        self.regs[4] = Some(new_rsp);
        self.exit(ExitKind::Indirect(new_rip));
        Ok(Flow::End)
    }
}
