//! 32-bit x86 (`i386`, WoW64; [`crate::Mode::X86`]) semantics that differ
//! from x86-64: the 32-bit stack, 32-bit control flow, the one-byte legacy
//! instructions 64-bit mode dropped, segment selectors, and the WoW64 bridge
//! traps. Everything else shares the x86-64 code paths, which wrap addresses
//! at 32 bits in this mode (`Tr::ea`, `Tr::addr`).
//!
//! ESP lives in GPR slot [`X86_ESP`] (home `x19`), never in hardware SP:
//! ARM64 SP must be 16-byte aligned when used as a base, x86-32 ESP is
//! routinely 4-byte aligned, and the host keeps SP for its own frames.

use super::{Flow, Tr, unsupported};
use crate::Error;
use crate::ir::{BinOp, Cast, Cc, ExitKind, FlagOp, FlagSet, IntCc, Op, TrapKind, Ty, Value};
use crate::state::X86_ESP;
use iced_x86::{Code, Instruction, Mnemonic as M, OpKind, Register};

impl Tr {
    /// The [`crate::Mode::X86`] forms handled here; `None` falls back to the
    /// shared x86-64 semantics.
    #[inline(never)]
    pub(super) fn try_i386(&mut self, i: &Instruction, m: M) -> Result<Option<Flow>, Error> {
        Ok(Some(match m {
            M::Push => {
                self.x86_push_op(i)?;
                Flow::Next
            }
            M::Pop => {
                self.x86_pop_op(i)?;
                Flow::Next
            }
            M::Call => return self.x86_call(i).map(Some),
            M::Ret | M::Retf => return self.x86_ret(i).map(Some),
            M::Jmp => return self.x86_jmp(i).map(Some),
            M::Leave => {
                let ty = match i.code() {
                    Code::Leaved => Ty::I32,
                    Code::Leavew => Ty::I16,
                    _ => return Err(unsupported(i, "LEAVE form")),
                };
                // StackAddressSize = 32: ESP = EBP; EBP/BP = POP(ty).
                // Load first so a fault leaves ESP and EBP untouched (I3).
                let ebp = self.reg64(5);
                let a = self.lin(ebp);
                let v = self.load_stack(a, ty);
                let e = self.cast(Cast::Trunc, ebp, Ty::I32);
                let inc = self.konst(Ty::I32, u64::from(ty.bits() / 8));
                let ne = self.bin(BinOp::Add, e, inc);
                let ne = self.cast(Cast::Zext, ne, Ty::I64);
                self.regs[X86_ESP] = Some(ne);
                let dst = if ty == Ty::I32 {
                    Register::EBP
                } else {
                    Register::BP
                };
                self.write_reg(i, dst, v)?;
                Flow::Next
            }
            M::Enter => {
                self.x86_enter(i)?;
                Flow::Next
            }
            M::Pushad | M::Pusha => {
                let (ty, step, regs) = match i.code() {
                    Code::Pushad => (
                        Ty::I32,
                        4i64,
                        [
                            Register::EAX,
                            Register::ECX,
                            Register::EDX,
                            Register::EBX,
                            Register::ESP,
                            Register::EBP,
                            Register::ESI,
                            Register::EDI,
                        ],
                    ),
                    Code::Pushaw => (
                        Ty::I16,
                        2i64,
                        [
                            Register::AX,
                            Register::CX,
                            Register::DX,
                            Register::BX,
                            Register::SP,
                            Register::BP,
                            Register::SI,
                            Register::DI,
                        ],
                    ),
                    _ => return Err(unsupported(i, "PUSHA form")),
                };
                let _ = ty;
                let mut vals = [Value(0); 8];
                for (v, &r) in vals.iter_mut().zip(&regs) {
                    *v = self.read_reg(i, r)?;
                }
                for (k, &v) in vals.iter().enumerate() {
                    let p = self.esp_plus(-step * (k as i64 + 1));
                    let a = self.lin(p);
                    self.store_stack(a, v);
                }
                let ne = self.esp_plus(-8 * step);
                self.regs[X86_ESP] = Some(ne);
                Flow::Next
            }
            M::Popad | M::Popa => {
                // (E)DI, (E)SI, (E)BP, ((E)SP skipped), (E)BX, (E)DX, (E)CX, (E)AX from [ESP] up.
                let (ty, step, regs) = match i.code() {
                    Code::Popad => (
                        Ty::I32,
                        4i64,
                        [
                            Some(Register::EDI),
                            Some(Register::ESI),
                            Some(Register::EBP),
                            None,
                            Some(Register::EBX),
                            Some(Register::EDX),
                            Some(Register::ECX),
                            Some(Register::EAX),
                        ],
                    ),
                    Code::Popaw => (
                        Ty::I16,
                        2i64,
                        [
                            Some(Register::DI),
                            Some(Register::SI),
                            Some(Register::BP),
                            None,
                            Some(Register::BX),
                            Some(Register::DX),
                            Some(Register::CX),
                            Some(Register::AX),
                        ],
                    ),
                    _ => return Err(unsupported(i, "POPA form")),
                };
                let mut vals = [None; 8];
                for (k, r) in regs.iter().enumerate() {
                    if r.is_some() {
                        let p = self.esp_plus(step * k as i64);
                        let a = self.lin(p);
                        vals[k] = Some(self.load_stack(a, ty));
                    }
                }
                let ne = self.esp_plus(8 * step);
                for (r, v) in regs.iter().zip(vals) {
                    if let (Some(r), Some(v)) = (r, v) {
                        self.write_reg(i, *r, v)?;
                    }
                }
                self.regs[X86_ESP] = Some(ne);
                Flow::Next
            }
            M::Pushfd => {
                let v = self.eflags_image();
                let v = self.cast(Cast::Trunc, v, Ty::I32);
                self.x86_push(v);
                Flow::Next
            }
            M::Popfd => {
                let v = self.x86_pop(Ty::I32);
                let v = self.cast(Cast::Zext, v, Ty::I64);
                let sys = self.set_eflags(v);
                self.tf_dispatch(sys, i.next_ip());
                Flow::Next
            }
            M::Pushf => {
                // PUSHFW (`66 9c`): the low word of the PUSHFD image, ESP -= 2.
                let v = self.eflags_image();
                let v = self.cast(Cast::Trunc, v, Ty::I16);
                self.x86_push(v);
                Flow::Next
            }
            M::Popf => {
                // POPFW (`66 9d`): EFLAGS[15:0] only; the pop runs first (I3).
                let v = self.x86_pop(Ty::I16);
                let sys = self.set_eflags_lo16(v);
                self.tf_dispatch(sys, i.next_ip());
                Flow::Next
            }
            M::Iretd | M::Iret => return self.x86_iret(i).map(Some),
            M::Int if i.immediate8() == 0x2e || i.immediate8() == 0x2f => {
                let kind = if i.immediate8() == 0x2e {
                    TrapKind::Wow64Syscall
                } else {
                    TrapKind::Wow64UnixCall
                };
                self.exit(ExitKind::Trap {
                    kind,
                    pc: i.next_ip(),
                });
                Flow::End
            }
            M::Int if self.linux_syscall && i.immediate8() == 0x80 => {
                self.exit(ExitKind::Trap {
                    kind: TrapKind::LinuxInt80,
                    pc: i.next_ip(),
                });
                Flow::End
            }
            M::Sysenter if self.linux_syscall => {
                self.exit(ExitKind::Trap {
                    kind: TrapKind::LinuxSysenter,
                    pc: i.next_ip(),
                });
                Flow::End
            }
            M::Into => {
                // #OF when OF: Windows reports STATUS_INTEGER_OVERFLOW.
                let c = self.cond(Cc::O);
                self.side_exit(
                    c,
                    ExitKind::Trap {
                        kind: TrapKind::Overflow,
                        pc: i.next_ip(),
                    },
                );
                Flow::Next
            }
            M::Salc => {
                let c = self.cond(Cc::B);
                let ones = self.konst(Ty::I8, 0xff);
                let z = self.konst(Ty::I8, 0);
                let v = self.push(Op::Select(c, ones, z), Ty::I8);
                self.write_reg(i, Register::AL, v)?;
                Flow::Next
            }
            M::Aam | M::Aad => return self.aam_aad(i, m).map(Some),
            M::Daa | M::Das | M::Aaa | M::Aas => {
                self.bcd_adjust(i, m)?;
                Flow::Next
            }
            M::Arpl => {
                // `63 /r` in 32-bit mode decodes as `Arpl_r32m16_r32` (or
                // `Arpl_rm16_r16` with `66h`), but ALWAYS operates on the low
                // 16 bits only, preserving upper 16 bits of GPR destinations.
                let (dst_mem, dst_reg, dst) = match i.op0_kind() {
                    OpKind::Register => {
                        let r = i.op0_register();
                        let v = self.read_reg(i, r)?;
                        let v16 = self.cast(Cast::Trunc, v, Ty::I16);
                        (None, Some(r), v16)
                    }
                    OpKind::Memory => {
                        let a = self.addr(i)?;
                        let v16 = self.load(a, Ty::I16);
                        (Some(a), None, v16)
                    }
                    _ => return Err(unsupported(i, "ARPL destination")),
                };
                let src = {
                    let v = self.read_reg(i, i.op1_register())?;
                    self.cast(Cast::Trunc, v, Ty::I16)
                };
                let k3 = self.konst(Ty::I16, 3);
                let dst_rpl = self.bin(BinOp::And, dst, k3);
                let src_rpl = self.bin(BinOp::And, src, k3);
                let lt = self.push(Op::Icmp(IntCc::Ult, dst_rpl, src_rpl), Ty::B1);
                let k_hi = self.konst(Ty::I16, 0xfffc);
                let dst_hi = self.bin(BinOp::And, dst, k_hi);
                let adj = self.bin(BinOp::Or, dst_hi, src_rpl);
                let res = self.push(Op::Select(lt, adj, dst), Ty::I16);
                if let Some(a) = dst_mem {
                    self.store(a, res);
                } else if let Some(r) = dst_reg {
                    let idx = self.gpr_index(i, r)?;
                    let old = self.reg64(idx);
                    let new = self.push(
                        Op::Insert {
                            base: old,
                            v: res,
                            lsb: 0,
                        },
                        Ty::I64,
                    );
                    self.regs[idx] = Some(new);
                }
                let lt32 = self.cast(Cast::Zext, lt, Ty::I32);
                let six = self.konst(Ty::I32, 6);
                let zf = self.bin(BinOp::Shl, lt32, six);
                let raw = self.flags_op(FlagOp::Raw, zf, zf, zf);
                self.merge(FlagSet::ZF, raw);
                Flow::Next
            }
            M::Bound | M::Lds | M::Les => {
                return Err(unsupported(i, "legacy i386 instruction"));
            }
            _ => return Ok(None),
        }))
    }

    /// ESP + `delta`, wrapped at 32 bits and zero-extended (I64).
    fn esp_plus(&mut self, delta: i64) -> Value {
        let e = self.reg64(X86_ESP);
        let e = self.cast(Cast::Trunc, e, Ty::I32);
        let (op, k) = if delta < 0 {
            (BinOp::Sub, delta.unsigned_abs())
        } else {
            (BinOp::Add, delta as u64)
        };
        let k = self.konst(Ty::I32, k);
        let n = self.bin(op, e, k);
        self.cast(Cast::Zext, n, Ty::I64)
    }

    /// PUSH `v` (I16/I32): store at ESP - size, then ESP -= size.
    pub(super) fn x86_push(&mut self, v: Value) {
        let n = self.f.ty(v).bits() as i64 / 8;
        let ne = self.esp_plus(-n);
        let a = self.lin(ne);
        self.store_stack(a, v);
        self.regs[X86_ESP] = Some(ne);
    }

    /// POP a `ty` value: load at ESP, then ESP += size.
    pub(super) fn x86_pop(&mut self, ty: Ty) -> Value {
        let e = self.reg64(X86_ESP);
        let a = self.lin(e);
        let v = self.load_stack(a, ty);
        let ne = self.esp_plus(ty.bits() as i64 / 8);
        self.regs[X86_ESP] = Some(ne);
        v
    }

    fn x86_stack_size(i: &Instruction) -> Result<Ty, Error> {
        Ty::from_bytes(i.stack_pointer_increment().unsigned_abs() as usize)
            .filter(|t| matches!(t, Ty::I16 | Ty::I32))
            .ok_or_else(|| unsupported(i, "stack operand size"))
    }

    fn x86_push_op(&mut self, i: &Instruction) -> Result<(), Error> {
        let ty = Self::x86_stack_size(i)?;
        // Operands (`push esp`, ESP-based addresses) see the old ESP.
        let v = self.read(i, 0, ty)?;
        if self.f.ty(v) != ty {
            return Err(unsupported(i, "push operand size"));
        }
        self.x86_push(v);
        Ok(())
    }

    fn x86_pop_op(&mut self, i: &Instruction) -> Result<(), Error> {
        let ty = Self::x86_stack_size(i)?;
        if i.op0_kind() == OpKind::Register && i.op0_register().is_segment_register() {
            let r = i.op0_register();
            if r == Register::CS {
                return Err(unsupported(i, "POP CS"));
            }
            if self.linux_syscall && matches!(r, Register::FS | Register::GS) {
                return Err(unsupported(i, "Linux i386 POP FS/GS"));
            }
            let v = self.x86_pop(ty);
            let v16 = self.cast(Cast::Trunc, v, Ty::I16);
            self.write_seg_sel(i, r, v16)?;
            return Ok(());
        }
        let v = self.x86_pop(ty);
        // An ESP-based destination uses the incremented ESP (SDM).
        let d = self.loc(i, 0)?;
        if d.ty() != ty {
            return Err(unsupported(i, "pop operand size"));
        }
        self.put(i, d, v)
    }

    /// 32-bit `ENTER imm16, imm8` (`Enterd` and `Enterw`) for nesting levels `0..=31`.
    fn x86_enter(&mut self, i: &Instruction) -> Result<(), Error> {
        let ty = match i.code() {
            Code::Enterd_imm16_imm8 => Ty::I32,
            Code::Enterw_imm16_imm8 => Ty::I16,
            _ => return Err(unsupported(i, "ENTER form")),
        };
        let elem = i64::from(ty.bits() / 8);
        let alloc = i64::from(i.immediate16());
        let level = usize::from(i.immediate8_2nd() & 31);
        let old_ebp = self.reg64(5);
        let old_bp_val = self.cast(Cast::Trunc, old_ebp, ty);
        // Load all outer display pointers before any stack store (exact I3 fault state).
        let mut frame_ptrs = [Value(0); 31];
        if level > 1 {
            let ebp32 = self.cast(Cast::Trunc, old_ebp, Ty::I32);
            for (idx, slot) in frame_ptrs.iter_mut().enumerate().take(level - 1) {
                let off = self.konst(Ty::I32, ((idx + 1) as u64) * (elem as u64));
                let p32 = self.bin(BinOp::Sub, ebp32, off);
                let p64 = self.cast(Cast::Zext, p32, Ty::I64);
                let a = self.lin(p64);
                *slot = self.load_stack(a, ty);
            }
        }
        let frame_temp = self.esp_plus(-elem);
        let a0 = self.lin(frame_temp);
        self.store_stack(a0, old_bp_val);
        if level > 0 {
            for (idx, &fp) in frame_ptrs.iter().enumerate().take(level - 1) {
                let p = self.esp_plus(-elem * (idx as i64 + 2));
                let a = self.lin(p);
                self.store_stack(a, fp);
            }
            let p_ft = self.esp_plus(-elem * (level as i64 + 1));
            let a_ft = self.lin(p_ft);
            let ft_val = self.cast(Cast::Trunc, frame_temp, ty);
            self.store_stack(a_ft, ft_val);
        }
        let pushed = elem * (level as i64 + 1);
        let final_esp = self.esp_plus(-(pushed + alloc));
        self.regs[X86_ESP] = Some(final_esp);
        if ty == Ty::I32 {
            self.regs[5] = Some(frame_temp);
        } else {
            let bp16 = self.cast(Cast::Trunc, frame_temp, Ty::I16);
            self.write_reg(i, Register::BP, bp16)?;
        }
        Ok(())
    }

    /// 32-bit `IRETD` (`CF`) / `IRETW` (`66 CF`): pop `[EIP, CS, EFLAGS]` (or
    /// 16-bit `[IP, CS, FLAGS]`), update user-writable EFLAGS and ESP, and exit
    /// indirectly. All three loads run before committing ESP or flags (I3).
    fn x86_iret(&mut self, i: &Instruction) -> Result<Flow, Error> {
        let (ty, step) = match i.code() {
            Code::Iretd => (Ty::I32, 4i64),
            Code::Iretw => (Ty::I16, 2i64),
            _ => return Err(unsupported(i, "IRET form")),
        };
        let p0 = self.reg64(X86_ESP);
        let a0 = self.lin(p0);
        let new_ip = self.load_stack(a0, ty);
        let p1 = self.esp_plus(step);
        let a1 = self.lin(p1);
        let _new_cs = self.load_stack(a1, ty);
        let p2 = self.esp_plus(2 * step);
        let a2 = self.lin(p2);
        let new_flags = self.load_stack(a2, ty);
        if ty == Ty::I32 {
            let f64 = self.cast(Cast::Zext, new_flags, Ty::I64);
            let _ = self.set_eflags(f64);
        } else {
            let _ = self.set_eflags_lo16(new_flags);
        }
        let ne = self.esp_plus(3 * step);
        self.regs[X86_ESP] = Some(ne);
        let target = self.cast(Cast::Zext, new_ip, Ty::I64);
        self.exit(ExitKind::Indirect(target));
        Ok(Flow::End)
    }

    /// `call rel32` / `call r/m32` / `call far m16:{16,32}`.
    fn x86_call(&mut self, i: &Instruction) -> Result<Flow, Error> {
        if matches!(i.code(), Code::Call_m1616 | Code::Call_m1632) {
            let (ty, cs_off) = if i.code() == Code::Call_m1616 {
                (Ty::I16, 2u64)
            } else {
                (Ty::I32, 4u64)
            };
            let a_off = self.addr(i)?;
            let off = self.load(a_off, ty);
            let d_cs = self.konst(Ty::I64, cs_off);
            let a_cs = self.addr_with_delta(i, Some(d_cs))?;
            let _new_cs = self.load(a_cs, Ty::I16);
            let cur_cs = self.read_seg_sel(i, Register::CS)?;
            let cs_val = self.cast(Cast::Zext, cur_cs, ty);
            let ret_val = self.konst(ty, u64::from(i.next_ip() as u32));
            let step = i64::from(ty.bits() / 8);
            let p_cs = self.esp_plus(-step);
            let a_pcs = self.lin(p_cs);
            let p_ip = self.esp_plus(-2 * step);
            let a_pip = self.lin(p_ip);
            self.store_stack(a_pcs, cs_val);
            self.store_stack(a_pip, ret_val);
            self.regs[X86_ESP] = Some(p_ip);
            let target = self.cast(Cast::Zext, off, Ty::I64);
            self.exit(ExitKind::Indirect(target));
            return Ok(Flow::End);
        }
        // The target is read first: `call [esp+4]` sees the old ESP.
        let target = match i.code() {
            Code::Call_rel32_32 => None,
            Code::Call_rm32 => {
                let t = self.read(i, 0, Ty::I32)?;
                Some(self.cast(Cast::Zext, t, Ty::I64))
            }
            _ => return Err(unsupported(i, "call form")),
        };
        let ret_pc = u64::from(i.next_ip() as u32);
        let ret32 = self.konst(Ty::I32, ret_pc);
        self.x86_push(ret32);
        let ret = self.konst(Ty::I64, ret_pc);
        match target {
            None => {
                let target = i.near_branch_target();
                self.exit(ExitKind::CallDirect {
                    target,
                    ret_pc,
                    ret,
                    backedge: target <= i.ip(),
                });
            }
            Some(t) => self.exit(ExitKind::CallIndirect {
                target: t,
                ret_pc,
                ret,
            }),
        }
        Ok(Flow::End)
    }

    /// `ret` / `ret imm16` / `retf` / `retf imm16`.
    fn x86_ret(&mut self, i: &Instruction) -> Result<Flow, Error> {
        match i.code() {
            Code::Retfw | Code::Retfw_imm16 | Code::Retfd | Code::Retfd_imm16 => {
                let (ty, step, extra) = match i.code() {
                    Code::Retfw => (Ty::I16, 2i64, 0i64),
                    Code::Retfw_imm16 => (Ty::I16, 2i64, i64::from(i.immediate16())),
                    Code::Retfd => (Ty::I32, 4i64, 0i64),
                    _ => (Ty::I32, 4i64, i64::from(i.immediate16())),
                };
                let p0 = self.reg64(X86_ESP);
                let a0 = self.lin(p0);
                let ip = self.load_stack(a0, ty);
                let p1 = self.esp_plus(step);
                let a1 = self.lin(p1);
                let _cs = self.load_stack(a1, ty);
                let ne = self.esp_plus(2 * step + extra);
                self.regs[X86_ESP] = Some(ne);
                let target = self.cast(Cast::Zext, ip, Ty::I64);
                self.exit(ExitKind::Indirect(target));
                return Ok(Flow::End);
            }
            _ => {}
        }
        let extra = match i.code() {
            Code::Retnd => 0,
            Code::Retnd_imm16 => i64::from(i.immediate16()),
            _ => return Err(unsupported(i, "ret form")),
        };
        let e = self.reg64(X86_ESP);
        let a = self.lin(e);
        let t = self.load_stack(a, Ty::I32);
        let target = self.cast(Cast::Zext, t, Ty::I64);
        let ne = self.esp_plus(4 + extra);
        self.regs[X86_ESP] = Some(ne);
        self.exit(ExitKind::Ret(target));
        Ok(Flow::End)
    }

    fn x86_jmp(&mut self, i: &Instruction) -> Result<Flow, Error> {
        if matches!(i.code(), Code::Jmp_m1616 | Code::Jmp_m1632) {
            let (ty, cs_off) = if i.code() == Code::Jmp_m1616 {
                (Ty::I16, 2u64)
            } else {
                (Ty::I32, 4u64)
            };
            let a_off = self.addr(i)?;
            let off = self.load(a_off, ty);
            let d_cs = self.konst(Ty::I64, cs_off);
            let a_cs = self.addr_with_delta(i, Some(d_cs))?;
            let _new_cs = self.load(a_cs, Ty::I16);
            let target = self.cast(Cast::Zext, off, Ty::I64);
            self.exit(ExitKind::Indirect(target));
            return Ok(Flow::End);
        }
        match i.op0_kind() {
            OpKind::NearBranch32 => {
                let target = i.near_branch_target();
                if target >= i.next_ip() && self.is_internal_target(target) {
                    return Ok(Flow::Jump { target });
                }
                self.exit(ExitKind::Direct {
                    target,
                    backedge: target <= i.ip(),
                });
            }
            OpKind::Register | OpKind::Memory if i.op_count() == 1 => {
                let t = self.read(i, 0, Ty::I32)?;
                if self.f.ty(t) != Ty::I32 {
                    return Err(unsupported(i, "non-32-bit indirect jump"));
                }
                let t = self.cast(Cast::Zext, t, Ty::I64);
                self.exit(ExitKind::Indirect(t));
            }
            _ => return Err(unsupported(i, "jump form")),
        }
        Ok(Flow::End)
    }

    /// AAM imm8 (`AH = AL / imm`, `AL = AL % imm`; #DE when 0) and AAD imm8
    /// (`AL = AL + AH * imm`, `AH = 0`). SF/ZF/PF from AL; OF/AF/CF undefined (0).
    fn aam_aad(&mut self, i: &Instruction, m: M) -> Result<Flow, Error> {
        let imm = u64::from(i.immediate8());
        let al = self.read_reg(i, Register::AL)?;
        let al32 = self.cast(Cast::Zext, al, Ty::I32);
        let k = self.konst(Ty::I32, imm);
        let al_new = if m == M::Aam {
            if imm == 0 {
                self.exit(ExitKind::Trap {
                    kind: TrapKind::Divide,
                    pc: i.ip(),
                });
                return Ok(Flow::End);
            }
            let q = self.bin(BinOp::Udiv, al32, k);
            let r = self.bin(BinOp::Urem, al32, k);
            let q8 = self.cast(Cast::Trunc, q, Ty::I8);
            let r8 = self.cast(Cast::Trunc, r, Ty::I8);
            self.write_reg(i, Register::AH, q8)?;
            self.write_reg(i, Register::AL, r8)?;
            r8
        } else {
            let ah = self.read_reg(i, Register::AH)?;
            let ah32 = self.cast(Cast::Zext, ah, Ty::I32);
            let p = self.bin(BinOp::Mul, ah32, k);
            let s = self.bin(BinOp::Add, al32, p);
            let s8 = self.cast(Cast::Trunc, s, Ty::I8);
            let ax = self.cast(Cast::Zext, s8, Ty::I16);
            self.write_reg(i, Register::AX, ax)?;
            s8
        };
        self.flags = Some(self.flags_op(FlagOp::Logic, al_new, al_new, al_new));
        Ok(Flow::Next)
    }

    /// DAA/DAS/AAA/AAS per the SDM pseudocode (OF and, for AAA/AAS, SF/ZF/PF
    /// are undefined: OF = 0, the rest from AL).
    fn bcd_adjust(&mut self, i: &Instruction, m: M) -> Result<(), Error> {
        let f = self.cur_flags();
        let bits = self.push(Op::FlagsBits(f), Ty::I64);
        let bits = self.cast(Cast::Trunc, bits, Ty::I32);
        let k = |t: &mut Tr, v: u64| t.konst(Ty::I32, v);
        let one = k(self, 1);
        let cf = self.bin(BinOp::And, bits, one);
        let four = k(self, 4);
        let af = self.bin(BinOp::Lshr, bits, four);
        let af = self.bin(BinOp::And, af, one);
        let al = self.read_reg(i, Register::AL)?;
        let al = self.cast(Cast::Zext, al, Ty::I32);
        let kf = k(self, 0xf);
        let low = self.bin(BinOp::And, al, kf);
        let k9 = k(self, 9);
        let gt9 = self.push(Op::Icmp(IntCc::Ugt, low, k9), Ty::B1);
        let gt9 = self.cast(Cast::Zext, gt9, Ty::I32);
        let lowadj = self.bin(BinOp::Or, gt9, af);
        let z = k(self, 0);
        let lowc = self.push(Op::Icmp(IntCc::Ne, lowadj, z), Ty::B1);
        let kff = k(self, 0xff);
        let (res, cf_new) = match m {
            M::Daa | M::Das => {
                let op = if m == M::Daa { BinOp::Add } else { BinOp::Sub };
                let k6 = k(self, 6);
                let a6 = self.bin(op, al, k6);
                let al1 = self.push(Op::Select(lowc, a6, al), Ty::I32);
                let k99 = k(self, 0x99);
                let big = self.push(Op::Icmp(IntCc::Ugt, al, k99), Ty::B1);
                let big = self.cast(Cast::Zext, big, Ty::I32);
                let hiadj = self.bin(BinOp::Or, big, cf);
                let hic = self.push(Op::Icmp(IntCc::Ne, hiadj, z), Ty::B1);
                let k60 = k(self, 0x60);
                let a60 = self.bin(op, al1, k60);
                let al2 = self.push(Op::Select(hic, a60, al1), Ty::I32);
                let al2 = self.bin(BinOp::And, al2, kff);
                // DAS keeps the borrow of AL - 6 in CF; DAA's second step decides CF.
                let cf_new = if m == M::Das {
                    let lt6 = self.push(Op::Icmp(IntCc::Ult, al, k6), Ty::B1);
                    let lt6 = self.cast(Cast::Zext, lt6, Ty::I32);
                    let borrow = self.bin(BinOp::And, lt6, lowadj);
                    self.bin(BinOp::Or, hiadj, borrow)
                } else {
                    hiadj
                };
                let r8 = self.cast(Cast::Trunc, al2, Ty::I8);
                self.write_reg(i, Register::AL, r8)?;
                (r8, cf_new)
            }
            _ => {
                // AAA: AX += 0x106; AAS: AX -= 6, AH -= 1. Then AL &= 0xf.
                let ax = self.read_reg(i, Register::AX)?;
                let ax = self.cast(Cast::Zext, ax, Ty::I32);
                let adj = if m == M::Aaa {
                    let d = k(self, 0x106);
                    self.bin(BinOp::Add, ax, d)
                } else {
                    let d = k(self, 0x106);
                    self.bin(BinOp::Sub, ax, d)
                };
                let ax1 = self.push(Op::Select(lowc, adj, ax), Ty::I32);
                let kff0f = k(self, 0xff0f);
                let ax2 = self.bin(BinOp::And, ax1, kff0f);
                let ax16 = self.cast(Cast::Trunc, ax2, Ty::I16);
                self.write_reg(i, Register::AX, ax16)?;
                let r8 = self.cast(Cast::Trunc, ax2, Ty::I8);
                (r8, lowadj)
            }
        };
        let logic = self.flags_op(FlagOp::Logic, res, res, res);
        self.flags = Some(logic);
        let af_sh = self.bin(BinOp::Shl, lowadj, four);
        let raw = self.bin(BinOp::Or, cf_new, af_sh);
        let raw = self.cast(Cast::Trunc, raw, Ty::I8);
        let rf = self.flags_op(FlagOp::Raw, raw, raw, raw);
        self.merge(FlagSet::CF.union(FlagSet::AF), rf);
        Ok(())
    }
}
