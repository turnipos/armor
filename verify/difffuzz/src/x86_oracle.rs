//! Track 2: Independent pure-Rust Intel SDM 32-bit (`i386`) reference oracle,
//! generator, `Policy::Strict` vs `Policy::Proven` equivalence checker, and
//! `--fault-at-each` verifier (`--mode x86-sdm`).
//!
//! Covers every 32-bit-only and memory-wrapping semantic that macOS Rosetta 2
//! cannot execute:
//! - 32-bit & 16-bit `push`/`pop` (imm/reg/mem/sreg, `push esp`, `pop [esp+d]`),
//!   `pushad`/`popad`, `pushfd`/`popfd` (aligned & unaligned `ESP`),
//! - 1-byte `40–4F` `inc`/`dec` (CF preservation),
//! - BCD & legacy: `daa`/`das`/`aaa`/`aas`/`aam`/`aad`, `salc`, `xlatb`, `into`,
//! - 32-bit addressing wraparound (`mod 2^32`), `67h` 16-bit addressing (`mod 2^16`),
//!   and `fs:[off]` TEB base wraparound (`mod 2^32`),
//! - `call rel32`/`call rm32`/`ret`/`ret imm16`/`leave`/`enter n, 0`,
//!   `loop`/`loope`/`loopne`/`jecxz`,
//! - `lock cmpxchg8b`, `xadd`, `cmpxchg`, `rep movs*`/`stos*`/`cmps*`/`scas*` (`DF=0` & `1`),
//! - `fnstenv`/`fldenv`/`fnsave`/`frstor` (both 32-bit 28B/108B and 16-bit `66h` 14B/94B),
//! - `Policy::Proven` vs `Policy::Strict` exact equivalence on every single case.
#![cfg(all(target_os = "macos", target_arch = "aarch64"))]

use crate::x86_exec::{
    ArmorX86, X86_CODE_BASE, X86_GPR_NAMES, X86Case, X86Fault, X86Outcome, X86State,
};
use crate::x86_flags;
use crate::x86_rosetta::disasm32;
use armor_core::Features;
use armor_core::policy::Policy;
use armor_oracle::{FaultKind, flags};
use iced_x86::{
    Code, ConditionCode, Decoder, DecoderOptions, Encoder, Instruction, MemoryOperand, MemorySize,
    Mnemonic, OpKind, Register,
};
use rand::{Rng, RngCore, SeedableRng};
use rand_chacha::ChaCha8Rng;
use std::collections::BTreeMap;
use std::path::Path;
use std::time::Instant;

/// Track 2 guest memory: `[0x0000_0000, 0x0001_0000)` (64 KiB) so 16-bit `67h`
/// addressing (`0..=0xffff`), 32-bit wraparound, TEB (`fs:`), and stack all live
/// in one contiguous mapping, with `[0x0001_0000..]` cleanly unmapped!
pub const SDM_MEM_BASE: u32 = 0x0000_0000;
pub const SDM_MEM_LEN: usize = 0x1_0000;

const STRICT_GUEST_BASE: u64 = 0x90_0000_0000;
/// Host stacks sit past `guest base + 4 GiB` + the wrap guard (`DIFFFUZZ_WRAP_GUARD`).
const STRICT_HOST_STACK: u64 = 0x91_0010_0000;
const PROVEN_GUEST_BASE: u64 = 0x92_0000_0000;
const PROVEN_HOST_STACK: u64 = 0x93_0010_0000;

/// EFLAGS bits (Intel SDM Vol. 1 §3.4.3).
const CF: u32 = 1 << 0;
const PF: u32 = 1 << 2;
const AF: u32 = 1 << 4;
const ZF: u32 = 1 << 6;
const SF: u32 = 1 << 7;
const DF: u32 = 1 << 10;
const OF: u32 = 1 << 11;
/// Writable CPL 3 / IOPL 0 user bits on POPFD (status + DF + NT + AC + ID; TF excluded).
const POPFD_WRITABLE: u32 = CF | PF | AF | ZF | SF | DF | OF | (1 << 14) | (1 << 18) | (1 << 21);

/// Default x87 state after FNINIT.
const X87_FCW_INIT: u16 = 0x037f;
const X87_FTW_INIT: u16 = 0xffff;

/// WoW64 flat segment selectors (Intel/Windows standard).
fn sreg_selector(r: Register) -> u16 {
    match r {
        Register::CS => 0x0023,
        Register::FS => 0x0053,
        _ => 0x002b,
    }
}

fn parity(v: u8) -> bool {
    v.count_ones().is_multiple_of(2)
}

/// Independent IEEE-754 `f64` -> x87 80-bit extended (`(significand_u64, sign_exp_u16)`).
fn sdm_f64_to_f80(bits: u64) -> (u64, u16) {
    let sign = ((bits >> 63) as u16) << 15;
    let exp = ((bits >> 52) & 0x7ff) as u16;
    let frac = bits & ((1u64 << 52) - 1);
    if exp == 0 && frac == 0 {
        return (0, sign);
    }
    if exp == 0x7ff {
        // Inf or NaN: integer bit = 1
        let sig = (1u64 << 63) | (frac << 11);
        return (sig, sign | 0x7fff);
    }
    if exp == 0 {
        // Subnormal f64 -> normal f80
        let lz = frac.leading_zeros() - 11; // 1..=52
        let sig = frac << (11 + lz);
        let e80 = (16383u16 - 1022) - lz as u16;
        return (sig, sign | e80);
    }
    let sig = (1u64 << 63) | (frac << 11);
    let e80 = exp + (16383 - 1023);
    (sig, sign | e80)
}

/// Independent IEEE-754 x87 80-bit extended -> `f64` bits (round-to-nearest-even).
fn sdm_f80_to_f64(sig: u64, sign_exp: u16) -> u64 {
    let sign = u64::from(sign_exp >> 15) << 63;
    let exp = sign_exp & 0x7fff;
    if exp == 0 && sig == 0 {
        return sign;
    }
    if exp == 0x7fff {
        let frac = (sig & ((1u64 << 63) - 1)) >> 11;
        if frac == 0 && (sig & ((1u64 << 63) - 1)) == 0 {
            return sign | (0x7ffu64 << 52); // Inf
        }
        // NaN: quieten bit 51
        return sign | (0x7ffu64 << 52) | (1u64 << 51) | frac;
    }
    // Normalize if pseudo-denormal / unnormal
    if sig == 0 {
        return sign;
    }
    let lz = sig.leading_zeros() as i32;
    let norm_sig = sig << lz;
    let mut e64 = (exp as i32) - (16383 - 1023) - lz;
    if exp == 0 {
        e64 += 1;
    }
    if e64 >= 0x7ff {
        return sign | (0x7ffu64 << 52);
    }
    if e64 > 0 {
        let mant = (norm_sig >> 11) & ((1u64 << 52) - 1);
        let rem = norm_sig & 0x7ff;
        let round_up = rem > 0x400 || (rem == 0x400 && (mant & 1) != 0);
        let mut res = (e64 as u64) << 52 | mant;
        if round_up {
            res += 1;
        }
        return sign | res;
    }
    // Subnormal or underflow
    let shift = 1 - e64;
    if shift >= 64 {
        return sign;
    }
    let total_shift = 11 + shift as u32;
    if total_shift >= 64 {
        return sign;
    }
    let mant = norm_sig >> total_shift;
    let half = 1u64 << (total_shift - 1);
    let rem = norm_sig & ((1u64 << total_shift) - 1);
    let round_up = rem > half || (rem == half && (mant & 1) != 0);
    sign | (mant + u64::from(round_up))
}

fn x87_tag_for(bits: u64) -> u16 {
    let exp = (bits >> 52) & 0x7ff;
    let frac = bits & ((1u64 << 52) - 1);
    if exp == 0 && frac == 0 {
        0b01 // Zero
    } else if exp == 0 || exp == 0x7ff {
        0b10 // Special (NaN, Inf, Denormal)
    } else {
        0b00 // Valid
    }
}

/// Pure-Rust Intel SDM 32-bit CPU state.
struct SdmCpu {
    gpr: [u32; 8],
    eip: u32,
    eflags: u32,
    fs_base: u32,
    mem_base: u32,
    mem: Vec<u8>,
    x87_st: [u64; 8],
    x87_fcw: u16,
    x87_fsw: u16,
    x87_ftw: u16,
    x87_fip: u32,
    xmm: [u128; 8],
    mxcsr: u32,
}

impl SdmCpu {
    fn from_case(c: &X86Case) -> Self {
        SdmCpu {
            gpr: c.gpr,
            eip: c.code_base,
            eflags: (c.eflags & POPFD_WRITABLE) | 0x202,
            fs_base: c.fs_base,
            mem_base: c.mem_base,
            mem: c.mem.clone(),
            x87_st: [0; 8],
            x87_fcw: X87_FCW_INIT,
            x87_fsw: 0,
            x87_ftw: X87_FTW_INIT,
            x87_fip: 0,
            xmm: c.xmm,
            mxcsr: c.mxcsr,
        }
    }

    fn snapshot(&self) -> X86State {
        X86State {
            gpr: self.gpr,
            eflags: self.eflags,
            xmm: self.xmm,
            mxcsr: self.mxcsr,
            mem: self.mem.clone(),
            x87_st: self.x87_st,
            x87_fcw: self.x87_fcw,
            x87_fsw: self.x87_fsw,
            x87_ftw: self.x87_ftw,
        }
    }

    fn fault(&self, kind: FaultKind, eip: u32, addr: Option<u32>, detail: &str) -> X86Fault {
        X86Fault {
            kind,
            eip: Some(eip),
            addr,
            detail: detail.into(),
            state: Some(Box::new(self.snapshot())),
        }
    }

    fn check_range(&self, addr: u32, len: usize, eip: u32) -> Result<usize, X86Fault> {
        let base = u64::from(self.mem_base);
        let end = base + self.mem.len() as u64;
        for k in 0..len {
            let a = u64::from(addr.wrapping_add(k as u32));
            if a < base || a >= end {
                return Err(self.fault(FaultKind::Access, eip, Some(a as u32), "unmapped"));
            }
        }
        Ok((u64::from(addr) - base) as usize)
    }

    fn read_bytes(&self, addr: u32, len: usize, eip: u32) -> Result<Vec<u8>, X86Fault> {
        self.check_range(addr, len, eip)?;
        let mut out = Vec::with_capacity(len);
        for k in 0..len {
            let off = addr.wrapping_add(k as u32).wrapping_sub(self.mem_base) as usize;
            out.push(self.mem[off]);
        }
        Ok(out)
    }

    fn write_bytes(&mut self, addr: u32, bytes: &[u8], eip: u32) -> Result<(), X86Fault> {
        self.check_range(addr, bytes.len(), eip)?;
        for (k, &b) in bytes.iter().enumerate() {
            let off = addr.wrapping_add(k as u32).wrapping_sub(self.mem_base) as usize;
            self.mem[off] = b;
        }
        Ok(())
    }

    fn read_u8(&self, addr: u32, eip: u32) -> Result<u8, X86Fault> {
        Ok(self.read_bytes(addr, 1, eip)?[0])
    }
    fn read_u16(&self, addr: u32, eip: u32) -> Result<u16, X86Fault> {
        let b = self.read_bytes(addr, 2, eip)?;
        Ok(u16::from_le_bytes([b[0], b[1]]))
    }
    fn read_u32(&self, addr: u32, eip: u32) -> Result<u32, X86Fault> {
        let b = self.read_bytes(addr, 4, eip)?;
        Ok(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }
    fn read_u64(&self, addr: u32, eip: u32) -> Result<u64, X86Fault> {
        let b = self.read_bytes(addr, 8, eip)?;
        Ok(u64::from_le_bytes(b.try_into().unwrap()))
    }
    fn write_u8(&mut self, addr: u32, v: u8, eip: u32) -> Result<(), X86Fault> {
        self.write_bytes(addr, &[v], eip)
    }
    fn write_u16(&mut self, addr: u32, v: u16, eip: u32) -> Result<(), X86Fault> {
        self.write_bytes(addr, &v.to_le_bytes(), eip)
    }
    fn write_u32(&mut self, addr: u32, v: u32, eip: u32) -> Result<(), X86Fault> {
        self.write_bytes(addr, &v.to_le_bytes(), eip)
    }
    fn write_u64(&mut self, addr: u32, v: u64, eip: u32) -> Result<(), X86Fault> {
        self.write_bytes(addr, &v.to_le_bytes(), eip)
    }

    fn read_reg(&self, r: Register) -> u32 {
        match r {
            Register::AL => self.gpr[0] & 0xff,
            Register::CL => self.gpr[1] & 0xff,
            Register::DL => self.gpr[2] & 0xff,
            Register::BL => self.gpr[3] & 0xff,
            Register::AH => (self.gpr[0] >> 8) & 0xff,
            Register::CH => (self.gpr[1] >> 8) & 0xff,
            Register::DH => (self.gpr[2] >> 8) & 0xff,
            Register::BH => (self.gpr[3] >> 8) & 0xff,
            _ if r.is_gpr16() => self.gpr[r.number()] & 0xffff,
            _ if r.is_gpr32() => self.gpr[r.number()],
            _ if r.is_segment_register() => u32::from(sreg_selector(r)),
            _ => panic!("unsupported read_reg {r:?}"),
        }
    }

    fn write_reg(&mut self, r: Register, v: u32) {
        match r {
            Register::AL => self.gpr[0] = (self.gpr[0] & !0xff) | (v & 0xff),
            Register::CL => self.gpr[1] = (self.gpr[1] & !0xff) | (v & 0xff),
            Register::DL => self.gpr[2] = (self.gpr[2] & !0xff) | (v & 0xff),
            Register::BL => self.gpr[3] = (self.gpr[3] & !0xff) | (v & 0xff),
            Register::AH => self.gpr[0] = (self.gpr[0] & !0xff00) | ((v & 0xff) << 8),
            Register::CH => self.gpr[1] = (self.gpr[1] & !0xff00) | ((v & 0xff) << 8),
            Register::DH => self.gpr[2] = (self.gpr[2] & !0xff00) | ((v & 0xff) << 8),
            Register::BH => self.gpr[3] = (self.gpr[3] & !0xff00) | ((v & 0xff) << 8),
            _ if r.is_gpr16() => {
                let n = r.number();
                self.gpr[n] = (self.gpr[n] & !0xffff) | (v & 0xffff);
            }
            _ if r.is_gpr32() => self.gpr[r.number()] = v,
            _ if r.is_segment_register() => {} // flat DS/ES/SS write is a no-op
            _ => panic!("unsupported write_reg {r:?}"),
        }
    }

    fn ea(&self, i: &Instruction) -> u32 {
        let base = i.memory_base();
        let index = i.memory_index();
        let addr16 = base.size() == 2
            || index.size() == 2
            || (base == Register::None && index == Register::None && i.memory_displ_size() == 2);
        let b = if base == Register::None {
            0
        } else {
            self.read_reg(base)
        };
        let x = if index == Register::None {
            0
        } else {
            self.read_reg(index).wrapping_mul(i.memory_index_scale())
        };
        let d = i.memory_displacement32();
        let ea = b.wrapping_add(x).wrapping_add(d);
        if addr16 { ea & 0xffff } else { ea }
    }

    fn lin(&self, i: &Instruction) -> u32 {
        let ea = self.ea(i);
        if i.segment_prefix() == Register::FS {
            self.fs_base.wrapping_add(ea)
        } else {
            ea
        }
    }

    fn op_size(&self, i: &Instruction, n: u32) -> usize {
        match i.op_kind(n) {
            OpKind::Register => {
                let r = i.op_register(n);
                if r.is_segment_register() { 2 } else { r.size() }
            }
            OpKind::Memory => i.memory_size().size(),
            OpKind::Immediate8 => 1,
            OpKind::Immediate16 => 2,
            OpKind::Immediate32 | OpKind::Immediate8to32 => 4,
            OpKind::Immediate8to16 => 2,
            _ => 4,
        }
    }

    fn read_op(&self, i: &Instruction, n: u32, sz: usize, eip: u32) -> Result<u32, X86Fault> {
        match i.op_kind(n) {
            OpKind::Register => Ok(self.read_reg(i.op_register(n))),
            OpKind::Memory => {
                let a = self.lin(i);
                match sz {
                    1 => Ok(u32::from(self.read_u8(a, eip)?)),
                    2 => Ok(u32::from(self.read_u16(a, eip)?)),
                    4 => self.read_u32(a, eip),
                    _ => Err(self.fault(FaultKind::Harness, eip, None, "bad read_op size")),
                }
            }
            OpKind::Immediate8 => Ok(u32::from(i.immediate8())),
            OpKind::Immediate16 => Ok(u32::from(i.immediate16())),
            OpKind::Immediate32 => Ok(i.immediate32()),
            OpKind::Immediate8to16 => Ok(u32::from(i.immediate8to16() as u16)),
            OpKind::Immediate8to32 => Ok(i.immediate8to32() as u32),
            k => Err(self.fault(FaultKind::Harness, eip, None, &format!("read_op {k:?}"))),
        }
    }

    fn write_op(
        &mut self,
        i: &Instruction,
        n: u32,
        sz: usize,
        v: u32,
        eip: u32,
    ) -> Result<(), X86Fault> {
        match i.op_kind(n) {
            OpKind::Register => {
                self.write_reg(i.op_register(n), v);
                Ok(())
            }
            OpKind::Memory => {
                let a = self.lin(i);
                match sz {
                    1 => self.write_u8(a, v as u8, eip),
                    2 => self.write_u16(a, v as u16, eip),
                    4 => self.write_u32(a, v, eip),
                    _ => Err(self.fault(FaultKind::Harness, eip, None, "bad write_op size")),
                }
            }
            k => Err(self.fault(FaultKind::Harness, eip, None, &format!("write_op {k:?}"))),
        }
    }

    fn flag(&self, bit: u32) -> bool {
        (self.eflags & bit) != 0
    }

    fn set_flag(&mut self, bit: u32, on: bool) {
        if on {
            self.eflags |= bit;
        } else {
            self.eflags &= !bit;
        }
    }

    fn set_szp(&mut self, res: u32, sz: usize) {
        let mask = match sz {
            1 => 0xffu32,
            2 => 0xffffu32,
            _ => 0xffff_ffffu32,
        };
        let sign = 1u32 << (sz * 8 - 1);
        let r = res & mask;
        self.set_flag(ZF, r == 0);
        self.set_flag(SF, (r & sign) != 0);
        self.set_flag(PF, parity(r as u8));
    }

    fn alu_add(&mut self, a: u32, b: u32, carry_in: u32, sz: usize, set_cf: bool) -> u32 {
        let bits = sz * 8;
        let mask = (1u64 << bits) - 1;
        let sign = 1u64 << (bits - 1);
        let ua = u64::from(a) & mask;
        let ub = u64::from(b) & mask;
        let c = u64::from(carry_in);
        let sum = ua + ub + c;
        let res = (sum & mask) as u32;
        self.set_szp(res, sz);
        if set_cf {
            self.set_flag(CF, sum > mask);
        }
        self.set_flag(AF, ((ua ^ ub ^ sum) & 0x10) != 0);
        let of = ((!(ua ^ ub) & (ua ^ sum)) & sign) != 0;
        self.set_flag(OF, of);
        res
    }

    fn alu_sub(&mut self, a: u32, b: u32, borrow_in: u32, sz: usize, set_cf: bool) -> u32 {
        let bits = sz * 8;
        let mask = (1u64 << bits) - 1;
        let sign = 1u64 << (bits - 1);
        let ua = u64::from(a) & mask;
        let ub = u64::from(b) & mask;
        let c = u64::from(borrow_in);
        let diff = ua.wrapping_sub(ub).wrapping_sub(c);
        let res = (diff & mask) as u32;
        self.set_szp(res, sz);
        if set_cf {
            self.set_flag(CF, ua < ub + c);
        }
        self.set_flag(AF, ((ua ^ ub ^ diff) & 0x10) != 0);
        let of = (((ua ^ ub) & (ua ^ diff)) & sign) != 0;
        self.set_flag(OF, of);
        res
    }

    fn eval_cc(&self, cc: ConditionCode) -> bool {
        let (cf, pf, zf, sf, of) = (
            self.flag(CF),
            self.flag(PF),
            self.flag(ZF),
            self.flag(SF),
            self.flag(OF),
        );
        match cc {
            ConditionCode::o => of,
            ConditionCode::no => !of,
            ConditionCode::b => cf,
            ConditionCode::ae => !cf,
            ConditionCode::e => zf,
            ConditionCode::ne => !zf,
            ConditionCode::be => cf || zf,
            ConditionCode::a => !cf && !zf,
            ConditionCode::s => sf,
            ConditionCode::ns => !sf,
            ConditionCode::p => pf,
            ConditionCode::np => !pf,
            ConditionCode::l => sf != of,
            ConditionCode::ge => sf == of,
            ConditionCode::le => zf || (sf != of),
            ConditionCode::g => !zf && (sf == of),
            _ => false,
        }
    }

    fn x87_top(&self) -> usize {
        ((self.x87_fsw >> 11) & 7) as usize
    }

    fn x87_set_top(&mut self, top: usize) {
        self.x87_fsw = (self.x87_fsw & !(7 << 11)) | (((top & 7) as u16) << 11);
    }

    fn x87_set_tag(&mut self, phys: usize, tag: u16) {
        let shift = (phys & 7) * 2;
        self.x87_ftw = (self.x87_ftw & !(3 << shift)) | ((tag & 3) << shift);
    }

    fn x87_push(&mut self, bits: u64) {
        let top = self.x87_top().wrapping_sub(1) & 7;
        self.x87_set_top(top);
        self.x87_st[top] = bits;
        self.x87_set_tag(top, x87_tag_for(bits));
    }

    fn x87_pop(&mut self) -> u64 {
        let top = self.x87_top();
        let bits = self.x87_st[top];
        self.x87_set_tag(top, 0b11);
        self.x87_set_top((top + 1) & 7);
        bits
    }

    fn step(&mut self, i: &Instruction) -> Result<(), X86Fault> {
        let cur = i.ip() as u32;
        let next = i.next_ip() as u32;
        let m = i.mnemonic();
        match m {
            Mnemonic::Nop => self.eip = next,
            Mnemonic::Clc => {
                self.set_flag(CF, false);
                self.eip = next;
            }
            Mnemonic::Stc => {
                self.set_flag(CF, true);
                self.eip = next;
            }
            Mnemonic::Cmc => {
                let c = self.flag(CF);
                self.set_flag(CF, !c);
                self.eip = next;
            }
            Mnemonic::Cld => {
                self.set_flag(DF, false);
                self.eip = next;
            }
            Mnemonic::Std => {
                self.set_flag(DF, true);
                self.eip = next;
            }
            Mnemonic::Mov => {
                let sz = self.op_size(i, 0);
                let v = self.read_op(i, 1, sz, cur)?;
                self.write_op(i, 0, sz, v, cur)?;
                self.eip = next;
            }
            Mnemonic::Movzx => {
                let src_sz = self.op_size(i, 1);
                let dst_sz = self.op_size(i, 0);
                let v = self.read_op(i, 1, src_sz, cur)?;
                self.write_op(i, 0, dst_sz, v, cur)?;
                self.eip = next;
            }
            Mnemonic::Movsx => {
                let src_sz = self.op_size(i, 1);
                let dst_sz = self.op_size(i, 0);
                let v = self.read_op(i, 1, src_sz, cur)?;
                let sx = match src_sz {
                    1 => (v as u8 as i8 as i32) as u32,
                    2 => (v as u16 as i16 as i32) as u32,
                    _ => v,
                };
                self.write_op(i, 0, dst_sz, sx, cur)?;
                self.eip = next;
            }
            Mnemonic::Lea => {
                let ea = self.ea(i);
                let sz = self.op_size(i, 0);
                self.write_op(i, 0, sz, ea, cur)?;
                self.eip = next;
            }
            Mnemonic::Xchg => {
                let sz = self.op_size(i, 0);
                let addr0 = (i.op0_kind() == OpKind::Memory).then(|| self.lin(i));
                let addr1 = (i.op1_kind() == OpKind::Memory).then(|| self.lin(i));
                let a = self.read_op(i, 0, sz, cur)?;
                let b = self.read_op(i, 1, sz, cur)?;
                if let Some(addr) = addr0 {
                    match sz {
                        1 => self.write_u8(addr, b as u8, cur)?,
                        2 => self.write_u16(addr, b as u16, cur)?,
                        _ => self.write_u32(addr, b, cur)?,
                    }
                } else {
                    self.write_op(i, 0, sz, b, cur)?;
                }
                if let Some(addr) = addr1 {
                    match sz {
                        1 => self.write_u8(addr, a as u8, cur)?,
                        2 => self.write_u16(addr, a as u16, cur)?,
                        _ => self.write_u32(addr, a, cur)?,
                    }
                } else {
                    self.write_op(i, 1, sz, a, cur)?;
                }
                self.eip = next;
            }
            Mnemonic::Add | Mnemonic::Adc | Mnemonic::Sub | Mnemonic::Sbb | Mnemonic::Cmp => {
                let sz = self.op_size(i, 0);
                let a = self.read_op(i, 0, sz, cur)?;
                let b = self.read_op(i, 1, sz, cur)?;
                let c = if matches!(m, Mnemonic::Adc | Mnemonic::Sbb) && self.flag(CF) {
                    1
                } else {
                    0
                };
                let res = match m {
                    Mnemonic::Add | Mnemonic::Adc => self.alu_add(a, b, c, sz, true),
                    _ => self.alu_sub(a, b, c, sz, true),
                };
                if m != Mnemonic::Cmp {
                    self.write_op(i, 0, sz, res, cur)?;
                }
                self.eip = next;
            }
            Mnemonic::And | Mnemonic::Or | Mnemonic::Xor | Mnemonic::Test => {
                let sz = self.op_size(i, 0);
                let a = self.read_op(i, 0, sz, cur)?;
                let b = self.read_op(i, 1, sz, cur)?;
                let res = match m {
                    Mnemonic::And | Mnemonic::Test => a & b,
                    Mnemonic::Or => a | b,
                    _ => a ^ b,
                };
                if m != Mnemonic::Test {
                    self.write_op(i, 0, sz, res, cur)?;
                }
                self.set_szp(res, sz);
                self.set_flag(CF, false);
                self.set_flag(OF, false);
                self.eip = next;
            }
            Mnemonic::Inc | Mnemonic::Dec => {
                let sz = self.op_size(i, 0);
                let a = self.read_op(i, 0, sz, cur)?;
                let res = if m == Mnemonic::Inc {
                    self.alu_add(a, 1, 0, sz, false) // CF strictly preserved!
                } else {
                    self.alu_sub(a, 1, 0, sz, false) // CF strictly preserved!
                };
                self.write_op(i, 0, sz, res, cur)?;
                self.eip = next;
            }
            Mnemonic::Neg => {
                let sz = self.op_size(i, 0);
                let a = self.read_op(i, 0, sz, cur)?;
                let res = self.alu_sub(0, a, 0, sz, true);
                self.write_op(i, 0, sz, res, cur)?;
                self.eip = next;
            }
            Mnemonic::Not => {
                let sz = self.op_size(i, 0);
                let a = self.read_op(i, 0, sz, cur)?;
                self.write_op(i, 0, sz, !a, cur)?;
                self.eip = next;
            }
            Mnemonic::Shl | Mnemonic::Shr | Mnemonic::Sar => {
                let sz = self.op_size(i, 0);
                let a = self.read_op(i, 0, sz, cur)?;
                let cnt = self.read_op(i, 1, 1, cur)? & 31;
                if cnt > 0 {
                    let bits = (sz * 8) as u32;
                    let mask = (1u64 << bits) - 1;
                    let ua = u64::from(a) & mask;
                    let (res, cf, of) = match m {
                        Mnemonic::Shl => {
                            let r = (ua.wrapping_shl(cnt)) & mask;
                            let cf = if cnt <= bits {
                                ((ua >> (bits - cnt)) & 1) != 0
                            } else {
                                false
                            };
                            let msb = ((r >> (bits - 1)) & 1) != 0;
                            (r as u32, cf, msb ^ cf)
                        }
                        Mnemonic::Shr => {
                            let r = if cnt < bits { ua >> cnt } else { 0 };
                            let cf = if cnt <= bits {
                                ((ua >> (cnt - 1)) & 1) != 0
                            } else {
                                false
                            };
                            let of = ((ua >> (bits - 1)) & 1) != 0;
                            (r as u32, cf, of)
                        }
                        _ => {
                            let sa: i64 = match sz {
                                1 => i64::from(a as u8 as i8),
                                2 => i64::from(a as u16 as i16),
                                _ => i64::from(a as i32),
                            };
                            let r = if cnt < bits {
                                sa >> cnt
                            } else {
                                sa >> (bits - 1)
                            };
                            let cf = if cnt <= bits {
                                ((sa >> (cnt - 1)) & 1) != 0
                            } else {
                                sa < 0
                            };
                            ((r as u64 & mask) as u32, cf, false)
                        }
                    };
                    self.write_op(i, 0, sz, res, cur)?;
                    self.set_szp(res, sz);
                    self.set_flag(CF, cf);
                    if cnt == 1 {
                        self.set_flag(OF, of);
                    }
                }
                self.eip = next;
            }
            Mnemonic::Div | Mnemonic::Idiv => {
                let sz = self.op_size(i, 0);
                let d = self.read_op(i, 0, sz, cur)?;
                if d == 0 {
                    return Err(self.fault(FaultKind::Divide, cur, None, "div by zero"));
                }
                if m == Mnemonic::Div {
                    match sz {
                        1 => {
                            let num = u32::from(self.gpr[0] as u16);
                            let q = num / d;
                            let r = num % d;
                            if q > 0xff {
                                return Err(self.fault(FaultKind::Divide, cur, None, "div8 ovf"));
                            }
                            self.write_reg(Register::AL, q);
                            self.write_reg(Register::AH, r);
                        }
                        2 => {
                            let num = ((self.gpr[2] & 0xffff) << 16) | (self.gpr[0] & 0xffff);
                            let q = num / d;
                            let r = num % d;
                            if q > 0xffff {
                                return Err(self.fault(FaultKind::Divide, cur, None, "div16 ovf"));
                            }
                            self.write_reg(Register::AX, q);
                            self.write_reg(Register::DX, r);
                        }
                        _ => {
                            let num = (u64::from(self.gpr[2]) << 32) | u64::from(self.gpr[0]);
                            let q = num / u64::from(d);
                            let r = num % u64::from(d);
                            if q > 0xffff_ffff {
                                return Err(self.fault(FaultKind::Divide, cur, None, "div32 ovf"));
                            }
                            self.gpr[0] = q as u32;
                            self.gpr[2] = r as u32;
                        }
                    }
                } else {
                    match sz {
                        1 => {
                            let num = i32::from(self.gpr[0] as u16 as i16);
                            let dv = i32::from(d as u8 as i8);
                            let q = num / dv;
                            let r = num % dv;
                            if !(-128..=127).contains(&q) {
                                return Err(self.fault(FaultKind::Divide, cur, None, "idiv8 ovf"));
                            }
                            self.write_reg(Register::AL, q as u32);
                            self.write_reg(Register::AH, r as u32);
                        }
                        2 => {
                            let num =
                                (((self.gpr[2] & 0xffff) << 16) | (self.gpr[0] & 0xffff)) as i32;
                            let dv = i32::from(d as u16 as i16);
                            let q = num / dv;
                            let r = num % dv;
                            if !(-32768..=32767).contains(&q) {
                                return Err(self.fault(FaultKind::Divide, cur, None, "idiv16 ovf"));
                            }
                            self.write_reg(Register::AX, q as u32);
                            self.write_reg(Register::DX, r as u32);
                        }
                        _ => {
                            let num = (((u64::from(self.gpr[2]) << 32) | u64::from(self.gpr[0]))
                                as i64) as i128;
                            let dv = i128::from(d as i32);
                            let q = num / dv;
                            let r = num % dv;
                            if q < i128::from(i32::MIN) || q > i128::from(i32::MAX) {
                                return Err(self.fault(FaultKind::Divide, cur, None, "idiv32 ovf"));
                            }
                            self.gpr[0] = q as i32 as u32;
                            self.gpr[2] = r as i32 as u32;
                        }
                    }
                }
                self.eip = next;
            }
            // ---- 32-bit & 16-bit Stack & Frames ----
            Mnemonic::Push => {
                let sz = i.stack_pointer_increment().unsigned_abs() as usize;
                // Read value BEFORE decrementing ESP (`push esp`, `push [esp+d]` see old ESP).
                let v = self.read_op(i, 0, sz, cur)?;
                let new_esp = self.gpr[4].wrapping_sub(sz as u32);
                match sz {
                    2 => self.write_u16(new_esp, v as u16, cur)?,
                    4 => self.write_u32(new_esp, v, cur)?,
                    _ => return Err(self.fault(FaultKind::Harness, cur, None, "push size")),
                }
                self.gpr[4] = new_esp;
                self.eip = next;
            }
            Mnemonic::Pop => {
                let sz = i.stack_pointer_increment().unsigned_abs() as usize;
                let old_esp = self.gpr[4];
                let v = match sz {
                    2 => u32::from(self.read_u16(old_esp, cur)?),
                    4 => self.read_u32(old_esp, cur)?,
                    _ => return Err(self.fault(FaultKind::Harness, cur, None, "pop size")),
                };
                // SDM: increment ESP before computing destination EA (so `pop [esp+d]` uses new ESP),
                // but if writing to destination memory faults, restore old ESP (exact fault!).
                self.gpr[4] = old_esp.wrapping_add(sz as u32);
                if let Err(mut f) = self.write_op(i, 0, sz, v, cur) {
                    self.gpr[4] = old_esp;
                    f.state = Some(Box::new(self.snapshot()));
                    return Err(f);
                }
                self.eip = next;
            }
            Mnemonic::Pushad => {
                let vals = [
                    self.gpr[0],
                    self.gpr[1],
                    self.gpr[2],
                    self.gpr[3],
                    self.gpr[4],
                    self.gpr[5],
                    self.gpr[6],
                    self.gpr[7],
                ];
                // Check all 8 slots first for exact fault recovery.
                for k in 0..8u32 {
                    self.check_range(self.gpr[4].wrapping_sub(4 * (k + 1)), 4, cur)?;
                }
                for (k, &v) in vals.iter().enumerate() {
                    let a = self.gpr[4].wrapping_sub(4 * (k as u32 + 1));
                    self.write_u32(a, v, cur)?;
                }
                self.gpr[4] = self.gpr[4].wrapping_sub(32);
                self.eip = next;
            }
            Mnemonic::Popad => {
                let mut vals = [0u32; 8];
                for (k, slot) in vals.iter_mut().enumerate() {
                    if k != 3 {
                        *slot = self.read_u32(self.gpr[4].wrapping_add(4 * k as u32), cur)?;
                    }
                }
                self.gpr[7] = vals[0]; // EDI
                self.gpr[6] = vals[1]; // ESI
                self.gpr[5] = vals[2]; // EBP
                // vals[3] (ESP) skipped per SDM
                self.gpr[3] = vals[4]; // EBX
                self.gpr[2] = vals[5]; // EDX
                self.gpr[1] = vals[6]; // ECX
                self.gpr[0] = vals[7]; // EAX
                self.gpr[4] = self.gpr[4].wrapping_add(32);
                self.eip = next;
            }
            Mnemonic::Pushfd => {
                let img = (self.eflags & POPFD_WRITABLE) | 0x0202;
                let new_esp = self.gpr[4].wrapping_sub(4);
                self.write_u32(new_esp, img, cur)?;
                self.gpr[4] = new_esp;
                self.eip = next;
            }
            Mnemonic::Popfd => {
                let v = self.read_u32(self.gpr[4], cur)?;
                self.gpr[4] = self.gpr[4].wrapping_add(4);
                self.eflags = (v & POPFD_WRITABLE) | 0x0202;
                self.eip = next;
            }
            Mnemonic::Pushf => {
                // PUSHFW: the low word of the PUSHFD image.
                let img = ((self.eflags & POPFD_WRITABLE) | 0x0202) as u16;
                let new_esp = self.gpr[4].wrapping_sub(2);
                self.write_u16(new_esp, img, cur)?;
                self.gpr[4] = new_esp;
                self.eip = next;
            }
            Mnemonic::Popf => {
                // POPFW: EFLAGS[15:0] from the word; AC and ID stay.
                let v = u32::from(self.read_u16(self.gpr[4], cur)?);
                self.gpr[4] = self.gpr[4].wrapping_add(2);
                let merged = (self.eflags & 0xffff_0000) | v;
                self.eflags = (merged & POPFD_WRITABLE) | 0x0202;
                self.eip = next;
            }
            Mnemonic::Call => {
                let target = match i.op0_kind() {
                    OpKind::NearBranch32 => i.near_branch32(),
                    _ => self.read_op(i, 0, 4, cur)?,
                };
                let new_esp = self.gpr[4].wrapping_sub(4);
                self.write_u32(new_esp, next, cur)?;
                self.gpr[4] = new_esp;
                self.eip = target;
            }
            Mnemonic::Ret => {
                let extra = if i.code() == Code::Retnd_imm16 {
                    u32::from(i.immediate16())
                } else {
                    0
                };
                let target = self.read_u32(self.gpr[4], cur)?;
                self.gpr[4] = self.gpr[4].wrapping_add(4).wrapping_add(extra);
                self.eip = target;
            }
            Mnemonic::Leave => {
                let saved_ebp = self.read_u32(self.gpr[5], cur)?;
                self.gpr[4] = self.gpr[5].wrapping_add(4);
                self.gpr[5] = saved_ebp;
                self.eip = next;
            }
            Mnemonic::Enter => {
                let alloc = u32::from(i.immediate16());
                let new_esp = self.gpr[4].wrapping_sub(4);
                self.write_u32(new_esp, self.gpr[5], cur)?;
                self.gpr[5] = new_esp;
                self.gpr[4] = new_esp.wrapping_sub(alloc);
                self.eip = next;
            }
            // ---- Control Flow ----
            Mnemonic::Jmp => {
                self.eip = match i.op0_kind() {
                    OpKind::NearBranch32 => i.near_branch32(),
                    _ => self.read_op(i, 0, 4, cur)?,
                };
            }
            Mnemonic::Loop | Mnemonic::Loope | Mnemonic::Loopne => {
                let ecx = self.gpr[1].wrapping_sub(1);
                self.gpr[1] = ecx;
                let cond = match m {
                    Mnemonic::Loop => ecx != 0,
                    Mnemonic::Loope => ecx != 0 && self.flag(ZF),
                    _ => ecx != 0 && !self.flag(ZF),
                };
                self.eip = if cond { i.near_branch32() } else { next };
            }
            Mnemonic::Jecxz => {
                self.eip = if self.gpr[1] == 0 {
                    i.near_branch32()
                } else {
                    next
                };
            }
            _ if i.is_jcc_short_or_near() => {
                self.eip = if self.eval_cc(i.condition_code()) {
                    i.near_branch32()
                } else {
                    next
                };
            }
            // ---- BCD & Legacy i386 ----
            Mnemonic::Daa => {
                // Intel SDM Vol. 2A DAA
                let old_al = self.read_reg(Register::AL) as u8;
                let old_cf = self.flag(CF);
                let mut al = old_al;
                let mut new_af = false;
                if (al & 0x0f) > 9 || self.flag(AF) {
                    al = al.wrapping_add(6);
                    new_af = true;
                }
                let new_cf = if old_al > 0x99 || old_cf {
                    al = al.wrapping_add(0x60);
                    true
                } else {
                    false
                };
                self.write_reg(Register::AL, u32::from(al));
                self.set_flag(CF, new_cf);
                self.set_flag(AF, new_af);
                self.set_szp(u32::from(al), 1);
                self.eip = next;
            }
            Mnemonic::Das => {
                // Intel SDM Vol. 2A DAS
                let old_al = self.read_reg(Register::AL) as u8;
                let old_cf = self.flag(CF);
                let mut al = old_al;
                let mut new_cf = false;
                let mut new_af = false;
                if (al & 0x0f) > 9 || self.flag(AF) {
                    let (v, borrow) = al.overflowing_sub(6);
                    al = v;
                    new_cf = old_cf || borrow;
                    new_af = true;
                }
                if old_al > 0x99 || old_cf {
                    al = al.wrapping_sub(0x60);
                    new_cf = true;
                }
                self.write_reg(Register::AL, u32::from(al));
                self.set_flag(CF, new_cf);
                self.set_flag(AF, new_af);
                self.set_szp(u32::from(al), 1);
                self.eip = next;
            }
            Mnemonic::Aaa => {
                // Intel SDM Vol. 2A AAA
                let al = self.read_reg(Register::AL) as u8;
                let mut ax = self.read_reg(Register::AX) as u16;
                if (al & 0x0f) > 9 || self.flag(AF) {
                    ax = ax.wrapping_add(0x0106);
                    self.set_flag(AF, true);
                    self.set_flag(CF, true);
                } else {
                    self.set_flag(AF, false);
                    self.set_flag(CF, false);
                }
                ax &= 0xff0f;
                self.write_reg(Register::AX, u32::from(ax));
                self.eip = next;
            }
            Mnemonic::Aas => {
                // Intel SDM Vol. 2A AAS
                let al = self.read_reg(Register::AL) as u8;
                let mut ax = self.read_reg(Register::AX) as u16;
                if (al & 0x0f) > 9 || self.flag(AF) {
                    ax = ax.wrapping_sub(6);
                    let ah = ((ax >> 8) as u8).wrapping_sub(1);
                    ax = (u16::from(ah) << 8) | (ax & 0x00ff);
                    self.set_flag(AF, true);
                    self.set_flag(CF, true);
                } else {
                    self.set_flag(AF, false);
                    self.set_flag(CF, false);
                }
                ax &= 0xff0f;
                self.write_reg(Register::AX, u32::from(ax));
                self.eip = next;
            }
            Mnemonic::Aam => {
                let imm = i.immediate8();
                if imm == 0 {
                    return Err(self.fault(FaultKind::Divide, cur, None, "aam 0"));
                }
                let al = self.read_reg(Register::AL) as u8;
                let q = al / imm;
                let r = al % imm;
                self.write_reg(Register::AH, u32::from(q));
                self.write_reg(Register::AL, u32::from(r));
                self.set_szp(u32::from(r), 1);
                self.eip = next;
            }
            Mnemonic::Aad => {
                let imm = i.immediate8();
                let al = self.read_reg(Register::AL) as u8;
                let ah = self.read_reg(Register::AH) as u8;
                let res = al.wrapping_add(ah.wrapping_mul(imm));
                self.write_reg(Register::AL, u32::from(res));
                self.write_reg(Register::AH, 0);
                self.set_szp(u32::from(res), 1);
                self.eip = next;
            }
            Mnemonic::Salc => {
                let v = if self.flag(CF) { 0xff } else { 0x00 };
                self.write_reg(Register::AL, v);
                self.eip = next;
            }
            Mnemonic::Xlatb => {
                let al = self.read_reg(Register::AL);
                let addr16 = i.memory_base() == Register::BX;
                let ea = if addr16 {
                    ((self.gpr[3] & 0xffff).wrapping_add(al)) & 0xffff
                } else {
                    self.gpr[3].wrapping_add(al)
                };
                let lin = if i.segment_prefix() == Register::FS {
                    self.fs_base.wrapping_add(ea)
                } else {
                    ea
                };
                let b = self.read_u8(lin, cur)?;
                self.write_reg(Register::AL, u32::from(b));
                self.eip = next;
            }
            Mnemonic::Into => {
                if self.flag(OF) {
                    return Err(self.fault(FaultKind::Divide, next, None, "overflow"));
                }
                self.eip = next;
            }
            // ---- Atomics ----
            Mnemonic::Cmpxchg8b => {
                let a = self.lin(i);
                let cur_val = self.read_u64(a, cur)?;
                let lo = cur_val as u32;
                let hi = (cur_val >> 32) as u32;
                if self.gpr[0] == lo && self.gpr[2] == hi {
                    let new_val = (u64::from(self.gpr[1]) << 32) | u64::from(self.gpr[3]);
                    self.write_u64(a, new_val, cur)?;
                    self.set_flag(ZF, true);
                } else {
                    self.gpr[0] = lo;
                    self.gpr[2] = hi;
                    self.set_flag(ZF, false);
                }
                self.eip = next;
            }
            Mnemonic::Xadd => {
                let sz = self.op_size(i, 0);
                // Compute destination address before mutating SRC (e.g. `xadd [esi], si`).
                let dst_addr = (i.op0_kind() == OpKind::Memory).then(|| self.lin(i));
                let dst = self.read_op(i, 0, sz, cur)?;
                let src = self.read_op(i, 1, sz, cur)?;
                let sum = self.alu_add(dst, src, 0, sz, true);
                if let Some(addr) = dst_addr {
                    match sz {
                        1 => self.write_u8(addr, sum as u8, cur)?,
                        2 => self.write_u16(addr, sum as u16, cur)?,
                        _ => self.write_u32(addr, sum, cur)?,
                    }
                    self.write_op(i, 1, sz, dst, cur)?;
                } else {
                    // Register-register: Intel SDM order SRC := DEST; DEST := TEMP (for SRC == DEST).
                    self.write_op(i, 1, sz, dst, cur)?;
                    self.write_op(i, 0, sz, sum, cur)?;
                }
                self.eip = next;
            }
            Mnemonic::Cmpxchg => {
                let sz = self.op_size(i, 0);
                let acc_reg = match sz {
                    1 => Register::AL,
                    2 => Register::AX,
                    _ => Register::EAX,
                };
                let acc = self.read_reg(acc_reg);
                let dst = self.read_op(i, 0, sz, cur)?;
                let src = self.read_op(i, 1, sz, cur)?;
                self.alu_sub(acc, dst, 0, sz, true);
                if acc == dst {
                    self.write_op(i, 0, sz, src, cur)?;
                } else {
                    self.write_reg(acc_reg, dst);
                }
                self.eip = next;
            }
            // ---- String Ops ----
            Mnemonic::Movsb
            | Mnemonic::Movsw
            | Mnemonic::Movsd
            | Mnemonic::Stosb
            | Mnemonic::Stosw
            | Mnemonic::Stosd
            | Mnemonic::Lodsb
            | Mnemonic::Lodsw
            | Mnemonic::Lodsd
            | Mnemonic::Cmpsb
            | Mnemonic::Cmpsw
            | Mnemonic::Cmpsd
            | Mnemonic::Scasb
            | Mnemonic::Scasw
            | Mnemonic::Scasd => {
                let sz: usize = match m {
                    Mnemonic::Movsb
                    | Mnemonic::Stosb
                    | Mnemonic::Lodsb
                    | Mnemonic::Cmpsb
                    | Mnemonic::Scasb => 1,
                    Mnemonic::Movsw
                    | Mnemonic::Stosw
                    | Mnemonic::Lodsw
                    | Mnemonic::Cmpsw
                    | Mnemonic::Scasw => 2,
                    _ => 4,
                };
                let step = if self.flag(DF) {
                    (sz as u32).wrapping_neg()
                } else {
                    sz as u32
                };
                let rep = i.has_rep_prefix();
                let repne = i.has_repne_prefix();
                let repeated = rep || repne;
                let mut count = if repeated { self.gpr[1] } else { 1 };
                while count > 0 {
                    match m {
                        Mnemonic::Movsb | Mnemonic::Movsw | Mnemonic::Movsd => {
                            let bytes = self.read_bytes(self.gpr[6], sz, cur)?;
                            self.write_bytes(self.gpr[7], &bytes, cur)?;
                            self.gpr[6] = self.gpr[6].wrapping_add(step);
                            self.gpr[7] = self.gpr[7].wrapping_add(step);
                        }
                        Mnemonic::Stosb | Mnemonic::Stosw | Mnemonic::Stosd => {
                            let v = self.gpr[0].to_le_bytes();
                            self.write_bytes(self.gpr[7], &v[..sz], cur)?;
                            self.gpr[7] = self.gpr[7].wrapping_add(step);
                        }
                        Mnemonic::Lodsb | Mnemonic::Lodsw | Mnemonic::Lodsd => {
                            let b = self.read_bytes(self.gpr[6], sz, cur)?;
                            let v = match sz {
                                1 => u32::from(b[0]),
                                2 => u32::from(u16::from_le_bytes([b[0], b[1]])),
                                _ => u32::from_le_bytes([b[0], b[1], b[2], b[3]]),
                            };
                            let reg = match sz {
                                1 => Register::AL,
                                2 => Register::AX,
                                _ => Register::EAX,
                            };
                            self.write_reg(reg, v);
                            self.gpr[6] = self.gpr[6].wrapping_add(step);
                        }
                        Mnemonic::Cmpsb | Mnemonic::Cmpsw | Mnemonic::Cmpsd => {
                            let ba = self.read_bytes(self.gpr[6], sz, cur)?;
                            let bb = self.read_bytes(self.gpr[7], sz, cur)?;
                            let a = match sz {
                                1 => u32::from(ba[0]),
                                2 => u32::from(u16::from_le_bytes([ba[0], ba[1]])),
                                _ => u32::from_le_bytes([ba[0], ba[1], ba[2], ba[3]]),
                            };
                            let b = match sz {
                                1 => u32::from(bb[0]),
                                2 => u32::from(u16::from_le_bytes([bb[0], bb[1]])),
                                _ => u32::from_le_bytes([bb[0], bb[1], bb[2], bb[3]]),
                            };
                            self.alu_sub(a, b, 0, sz, true);
                            self.gpr[6] = self.gpr[6].wrapping_add(step);
                            self.gpr[7] = self.gpr[7].wrapping_add(step);
                        }
                        Mnemonic::Scasb | Mnemonic::Scasw | Mnemonic::Scasd => {
                            let bb = self.read_bytes(self.gpr[7], sz, cur)?;
                            let b = match sz {
                                1 => u32::from(bb[0]),
                                2 => u32::from(u16::from_le_bytes([bb[0], bb[1]])),
                                _ => u32::from_le_bytes([bb[0], bb[1], bb[2], bb[3]]),
                            };
                            let a = match sz {
                                1 => self.gpr[0] & 0xff,
                                2 => self.gpr[0] & 0xffff,
                                _ => self.gpr[0],
                            };
                            self.alu_sub(a, b, 0, sz, true);
                            self.gpr[7] = self.gpr[7].wrapping_add(step);
                        }
                        _ => unreachable!(),
                    }
                    count -= 1;
                    if repeated {
                        self.gpr[1] = count;
                    }
                    if matches!(
                        m,
                        Mnemonic::Cmpsb
                            | Mnemonic::Cmpsw
                            | Mnemonic::Cmpsd
                            | Mnemonic::Scasb
                            | Mnemonic::Scasw
                            | Mnemonic::Scasd
                    ) && repeated
                        && ((rep && !self.flag(ZF)) || (repne && self.flag(ZF)))
                    {
                        break;
                    }
                }
                self.eip = next;
            }
            // ---- x87 Environment & Save/Restore ----
            Mnemonic::Fninit | Mnemonic::Finit => {
                self.x87_fcw = X87_FCW_INIT;
                self.x87_fsw = 0;
                self.x87_ftw = X87_FTW_INIT;
                self.x87_fip = 0;
                self.eip = next;
            }
            Mnemonic::Fldcw => {
                let a = self.lin(i);
                self.x87_fcw = self.read_u16(a, cur)?;
                self.eip = next;
            }
            Mnemonic::Fnstcw | Mnemonic::Fstcw => {
                let a = self.lin(i);
                self.write_u16(a, self.x87_fcw, cur)?;
                self.eip = next;
            }
            Mnemonic::Fnstsw | Mnemonic::Fstsw => {
                if i.op0_kind() == OpKind::Register {
                    self.write_reg(Register::AX, u32::from(self.x87_fsw));
                } else {
                    let a = self.lin(i);
                    self.write_u16(a, self.x87_fsw, cur)?;
                }
                self.eip = next;
            }
            Mnemonic::Fld1 => {
                self.x87_push(1.0f64.to_bits());
                self.x87_fip = cur;
                self.eip = next;
            }
            Mnemonic::Fldz => {
                self.x87_push(0.0f64.to_bits());
                self.x87_fip = cur;
                self.eip = next;
            }
            Mnemonic::Fldpi => {
                self.x87_push(core::f64::consts::PI.to_bits());
                self.x87_fip = cur;
                self.eip = next;
            }
            Mnemonic::Fld => {
                let a = self.lin(i);
                let v = self.read_u64(a, cur)?;
                self.x87_push(v);
                self.x87_fip = cur;
                self.eip = next;
            }
            Mnemonic::Fstp => {
                let a = self.lin(i);
                let top = self.x87_top();
                let v = self.x87_st[top];
                self.write_u64(a, v, cur)?;
                self.x87_pop();
                self.x87_fip = cur;
                self.eip = next;
            }
            Mnemonic::Faddp | Mnemonic::Fsubp | Mnemonic::Fmulp => {
                let top = self.x87_top();
                let next_slot = (top + 1) & 7;
                let st0 = f64::from_bits(self.x87_st[top]);
                let st1 = f64::from_bits(self.x87_st[next_slot]);
                let res = match m {
                    Mnemonic::Faddp => st1 + st0,
                    Mnemonic::Fsubp => st1 - st0,
                    _ => st1 * st0,
                };
                self.x87_st[next_slot] = res.to_bits();
                self.x87_set_tag(next_slot, x87_tag_for(res.to_bits()));
                self.x87_pop();
                self.x87_fip = cur;
                self.eip = next;
            }
            Mnemonic::Fnstenv | Mnemonic::Fstenv => {
                let env28 = i.memory_size() == MemorySize::FpuEnv28;
                let a = self.lin(i);
                let len = if env28 { 28 } else { 14 };
                self.check_range(a, len, cur)?;
                if env28 {
                    self.write_u32(a, 0xffff_0000 | u32::from(self.x87_fcw), cur)?;
                    self.write_u32(
                        a.wrapping_add(4),
                        0xffff_0000 | u32::from(self.x87_fsw),
                        cur,
                    )?;
                    self.write_u32(
                        a.wrapping_add(8),
                        0xffff_0000 | u32::from(self.x87_ftw),
                        cur,
                    )?;
                    self.write_u32(a.wrapping_add(12), self.x87_fip, cur)?;
                    self.write_u32(a.wrapping_add(16), 0, cur)?;
                    self.write_u32(a.wrapping_add(20), 0, cur)?;
                    self.write_u32(a.wrapping_add(24), 0xffff_0000, cur)?;
                } else {
                    self.write_u16(a, self.x87_fcw, cur)?;
                    self.write_u16(a.wrapping_add(2), self.x87_fsw, cur)?;
                    self.write_u16(a.wrapping_add(4), self.x87_ftw, cur)?;
                    self.write_u16(a.wrapping_add(6), self.x87_fip as u16, cur)?;
                    self.write_u16(a.wrapping_add(8), 0, cur)?;
                    self.write_u32(a.wrapping_add(10), 0, cur)?;
                }
                self.x87_fcw |= 0x003f;
                self.eip = next;
            }
            Mnemonic::Fldenv => {
                let env28 = i.memory_size() == MemorySize::FpuEnv28;
                let a = self.lin(i);
                let len = if env28 { 28 } else { 14 };
                self.check_range(a, len, cur)?;
                let (fcw, fsw, ftw, fip) = if env28 {
                    (
                        self.read_u16(a, cur)?,
                        self.read_u16(a.wrapping_add(4), cur)?,
                        self.read_u16(a.wrapping_add(8), cur)?,
                        self.read_u32(a.wrapping_add(12), cur)?,
                    )
                } else {
                    (
                        self.read_u16(a, cur)?,
                        self.read_u16(a.wrapping_add(2), cur)?,
                        self.read_u16(a.wrapping_add(4), cur)?,
                        u32::from(self.read_u16(a.wrapping_add(6), cur)?),
                    )
                };
                self.x87_fcw = fcw;
                self.x87_fsw = fsw;
                self.x87_ftw = ftw;
                self.x87_fip = fip;
                self.eip = next;
            }
            Mnemonic::Fnsave | Mnemonic::Fsave => {
                let env28 = i.memory_size() == MemorySize::FpuState108;
                let a = self.lin(i);
                let len = if env28 { 108 } else { 94 };
                self.check_range(a, len, cur)?;
                if env28 {
                    self.write_u32(a, 0xffff_0000 | u32::from(self.x87_fcw), cur)?;
                    self.write_u32(
                        a.wrapping_add(4),
                        0xffff_0000 | u32::from(self.x87_fsw),
                        cur,
                    )?;
                    self.write_u32(
                        a.wrapping_add(8),
                        0xffff_0000 | u32::from(self.x87_ftw),
                        cur,
                    )?;
                    self.write_u32(a.wrapping_add(12), self.x87_fip, cur)?;
                    self.write_u32(a.wrapping_add(16), 0, cur)?;
                    self.write_u32(a.wrapping_add(20), 0, cur)?;
                    self.write_u32(a.wrapping_add(24), 0xffff_0000, cur)?;
                } else {
                    self.write_u16(a, self.x87_fcw, cur)?;
                    self.write_u16(a.wrapping_add(2), self.x87_fsw, cur)?;
                    self.write_u16(a.wrapping_add(4), self.x87_ftw, cur)?;
                    self.write_u16(a.wrapping_add(6), self.x87_fip as u16, cur)?;
                    self.write_u16(a.wrapping_add(8), 0, cur)?;
                    self.write_u32(a.wrapping_add(10), 0, cur)?;
                }
                let st_base = if env28 { 28u32 } else { 14u32 };
                let top = self.x87_top();
                for k in 0..8usize {
                    let bits = self.x87_st[(top + k) & 7];
                    let (sig, se) = sdm_f64_to_f80(bits);
                    let off = st_base + (10 * k) as u32;
                    self.write_u64(a.wrapping_add(off), sig, cur)?;
                    self.write_u16(a.wrapping_add(off + 8), se, cur)?;
                }
                // SDM: re-initialize FPU after saving.
                self.x87_fcw = X87_FCW_INIT;
                self.x87_fsw = 0;
                self.x87_ftw = X87_FTW_INIT;
                self.x87_fip = 0;
                self.eip = next;
            }
            Mnemonic::Frstor => {
                let env28 = i.memory_size() == MemorySize::FpuState108;
                let a = self.lin(i);
                let len = if env28 { 108 } else { 94 };
                self.check_range(a, len, cur)?;
                let (fcw, fsw, ftw, fip) = if env28 {
                    (
                        self.read_u16(a, cur)?,
                        self.read_u16(a.wrapping_add(4), cur)?,
                        self.read_u16(a.wrapping_add(8), cur)?,
                        self.read_u32(a.wrapping_add(12), cur)?,
                    )
                } else {
                    (
                        self.read_u16(a, cur)?,
                        self.read_u16(a.wrapping_add(2), cur)?,
                        self.read_u16(a.wrapping_add(4), cur)?,
                        u32::from(self.read_u16(a.wrapping_add(6), cur)?),
                    )
                };
                let st_base = if env28 { 28u32 } else { 14u32 };
                let top = ((fsw >> 11) & 7) as usize;
                let mut new_st = [0u64; 8];
                for k in 0..8usize {
                    let off = st_base + (10 * k) as u32;
                    let sig = self.read_u64(a.wrapping_add(off), cur)?;
                    let se = self.read_u16(a.wrapping_add(off + 8), cur)?;
                    new_st[(top + k) & 7] = sdm_f80_to_f64(sig, se);
                }
                self.x87_fcw = fcw;
                self.x87_fsw = fsw;
                self.x87_ftw = ftw;
                self.x87_fip = fip;
                self.x87_st = new_st;
                self.eip = next;
            }
            _ => {
                return Err(self.fault(
                    FaultKind::Harness,
                    cur,
                    None,
                    &format!("sdm oracle unsupported: {m:?}"),
                ));
            }
        }
        Ok(())
    }
}

/// Execute `case` on the independent pure-Rust SDM 32-bit oracle.
pub fn eval_sdm(case: &X86Case) -> X86Outcome {
    let mut cpu = SdmCpu::from_case(case);
    let start = case.code_base;
    let end = start.wrapping_add(case.code.len() as u32);
    let mut steps = 0u32;
    while cpu.eip != end {
        steps += 1;
        if steps > 100_000 {
            return Err(cpu.fault(FaultKind::Timeout, cpu.eip, None, "sdm timeout"));
        }
        if cpu.eip < start || cpu.eip >= end {
            return Err(cpu.fault(FaultKind::Access, cpu.eip, Some(cpu.eip), "bad eip"));
        }
        let off = (cpu.eip - start) as usize;
        let mut dec = Decoder::with_ip(
            32,
            &case.code[off..],
            u64::from(cpu.eip),
            DecoderOptions::NONE,
        );
        let instr = dec.decode();
        if instr.is_invalid() {
            return Err(cpu.fault(FaultKind::InvalidOpcode, cpu.eip, None, "invalid"));
        }
        cpu.step(&instr)?;
    }
    Ok(cpu.snapshot())
}

/// Compare two `X86Outcome`s (either SDM vs Armor, or Strict vs Proven).
pub fn compare_x86(
    code: &[u8],
    code_base: u32,
    a: &X86Outcome,
    b: &X86Outcome,
    check_x87: bool,
    strict_flags: bool,
) -> Vec<String> {
    let info = x86_flags::analyze_32(code, u64::from(code_base));
    if !strict_flags && info.reads_undefined {
        return vec!["unverifiable: reads undefined flag".into()];
    }
    let mut diffs = Vec::new();
    let (sa, sb) = match (a, b) {
        (Ok(sa), Ok(sb)) => (sa, sb),
        (Err(fa), Err(fb)) => {
            if fa.kind != fb.kind {
                diffs.push(format!("fault {:?} vs {:?}", fa.kind, fb.kind));
            } else if let (Some(ea), Some(eb)) = (fa.eip, fb.eip)
                && ea != eb
            {
                diffs.push(format!("fault-eip {ea:#x} vs {eb:#x}"));
            }
            return diffs;
        }
        (Err(fa), Ok(_)) => {
            diffs.push(format!("fault {:?} ({}) vs ok", fa.kind, fa.detail));
            return diffs;
        }
        (Ok(_), Err(fb)) => {
            diffs.push(format!("fault ok vs {:?} ({})", fb.kind, fb.detail));
            return diffs;
        }
    };
    diff_x86_states(
        sa,
        sb,
        if strict_flags { 0 } else { info.undefined },
        check_x87,
        &mut diffs,
    );
    diffs
}

fn diff_x86_states(
    sa: &X86State,
    sb: &X86State,
    undefined_flags: u64,
    check_x87: bool,
    diffs: &mut Vec<String>,
) {
    for (r, name) in X86_GPR_NAMES.iter().enumerate() {
        if sa.gpr[r] != sb.gpr[r] {
            diffs.push(format!(
                "gpr {name} {:#010x} vs {:#010x}",
                sa.gpr[r], sb.gpr[r]
            ));
        }
    }
    let mask = (flags::COMPARED & !undefined_flags) as u32;
    if (sa.eflags ^ sb.eflags) & mask != 0 {
        diffs.push(format!(
            "eflags {:#x} vs {:#x} (mask={mask:#x}, diff={:#x})",
            sa.eflags & mask,
            sb.eflags & mask,
            (sa.eflags ^ sb.eflags) & mask
        ));
    }
    if sa.mem != sb.mem {
        let mut first = None;
        let mut count = 0usize;
        for (i, (&x, &y)) in sa.mem.iter().zip(&sb.mem).enumerate() {
            if x != y {
                if first.is_none() {
                    first = Some((i, x, y));
                }
                count += 1;
            }
        }
        if let Some((off, x, y)) = first {
            diffs.push(format!(
                "mem[{off:#x}] {x:#04x} vs {y:#04x} ({count} bytes)"
            ));
        }
    }
    if check_x87 {
        if sa.x87_fcw != sb.x87_fcw {
            diffs.push(format!(
                "x87_fcw {:#06x} vs {:#06x}",
                sa.x87_fcw, sb.x87_fcw
            ));
        }
        if sa.x87_fsw != sb.x87_fsw {
            diffs.push(format!(
                "x87_fsw {:#06x} vs {:#06x}",
                sa.x87_fsw, sb.x87_fsw
            ));
        }
        if sa.x87_ftw != sb.x87_ftw {
            diffs.push(format!(
                "x87_ftw {:#06x} vs {:#06x}",
                sa.x87_ftw, sb.x87_ftw
            ));
        }
        for k in 0..8 {
            if sa.x87_st[k] != sb.x87_st[k] {
                diffs.push(format!(
                    "x87_st[{k}] {:#018x} vs {:#018x}",
                    sa.x87_st[k], sb.x87_st[k]
                ));
            }
        }
    }
}

/// Generated Track 2 SDM case.
#[derive(Clone, Debug)]
pub struct SdmCase {
    pub case: X86Case,
    pub family: &'static str,
    pub check_x87: bool,
}

const REG32: [Register; 7] = [
    Register::EAX,
    Register::ECX,
    Register::EDX,
    Register::EBX,
    Register::EBP,
    Register::ESI,
    Register::EDI,
];
const REG16: [Register; 7] = [
    Register::AX,
    Register::CX,
    Register::DX,
    Register::BX,
    Register::BP,
    Register::SI,
    Register::DI,
];
const REG8: [Register; 8] = [
    Register::AL,
    Register::CL,
    Register::DL,
    Register::BL,
    Register::AH,
    Register::CH,
    Register::DH,
    Register::BH,
];

const VALS32: &[u32] = &[
    0,
    1,
    2,
    5,
    6,
    9,
    0x0a,
    0x0f,
    0x10,
    0x15,
    0x27,
    0x7f,
    0x80,
    0x99,
    0x9a,
    0xf9,
    0xfa,
    0xff,
    0x0100,
    0x7fff,
    0x8000,
    0xffff,
    0x7fff_ffff,
    0x8000_0000,
    0xffff_fffe,
    0xffff_ffff,
];

pub struct SdmGenerator {
    rng: ChaCha8Rng,
    set: String,
}

impl SdmGenerator {
    pub fn new(seed: u64, set: &str) -> Result<Self, String> {
        if !matches!(
            set,
            "all" | "stack" | "incdec" | "bcd" | "wrap" | "control" | "atomic-str" | "x87-env"
        ) {
            return Err(format!(
                "unknown x86-sdm set {set:?} (have: all, stack, incdec, bcd, wrap, control, atomic-str, x87-env)"
            ));
        }
        Ok(SdmGenerator {
            rng: ChaCha8Rng::seed_from_u64(seed),
            set: set.into(),
        })
    }

    pub fn reseed(&mut self, seed: u64, index: u64) {
        self.rng = ChaCha8Rng::seed_from_u64(seed ^ index.wrapping_mul(0x9e37_79b9_7f4a_7c15));
    }

    fn val32(&mut self) -> u32 {
        if self.rng.random_bool(0.55) {
            VALS32[self.rng.random_range(0..VALS32.len())]
        } else {
            self.rng.random()
        }
    }

    fn base_case(&mut self) -> X86Case {
        let mut gpr = [0u32; 8];
        for g in &mut gpr {
            *g = self.val32();
        }
        // Stack in [0x6000, 0xA000): mix 4-byte aligned (non-16B!) and deliberately unaligned!
        gpr[4] = match self.rng.random_range(0..4) {
            0 => 0x0000_8ff4, // 4-byte aligned, NOT 16-byte aligned
            1 => 0x0000_8ff0 + self.rng.random_range(1..4u32), // unaligned!
            2 => 0x0000_7c00 + 4 * self.rng.random_range(0..64u32),
            _ => 0x0000_8800 + self.rng.random_range(0..256u32),
        };
        let status = CF | PF | AF | ZF | SF | OF;
        let eflags = (self.rng.next_u32() & status) | 0x202;
        let mut mem = vec![0u8; SDM_MEM_LEN];
        self.rng.fill_bytes(&mut mem);
        // Populate `TEB32.StackBase` (`fs:[4]`) and `TEB32.StackLimit` (`fs:[8]`)
        // matching the `[0x6000, 0xa000)` stack window so `ebp_stack_guard` runs
        // its fast path on valid Win32 frames while still trapping FPO cases.
        mem[0xc004..0xc008].copy_from_slice(&0x0000_a000u32.to_le_bytes());
        mem[0xc008..0xc00c].copy_from_slice(&0x0000_6000u32.to_le_bytes());
        X86Case {
            code: Vec::new(),
            code_base: X86_CODE_BASE,
            gpr,
            eflags,
            xmm: [0; 8],
            mxcsr: 0x1f80,
            fs_base: 0x0000_c000,
            mem_base: SDM_MEM_BASE,
            mem,
        }
    }

    fn pick_r32(&mut self) -> Register {
        REG32[self.rng.random_range(0..REG32.len())]
    }
    fn pick_r16(&mut self) -> Register {
        REG16[self.rng.random_range(0..REG16.len())]
    }
    fn pick_r8(&mut self) -> Register {
        REG8[self.rng.random_range(0..REG8.len())]
    }

    /// Family 1: 32-bit & 16-bit push/pop, pushad/popad, pushfd/popfd, Win32 frames (Proven!).
    fn gen_stack(&mut self) -> SdmCase {
        let mut c = self.base_case();
        let mut code = Vec::new();
        let mut enc = Encoder::new(32);
        let mut emit = |code: &mut Vec<u8>, ins: Instruction| {
            let ip = u64::from(X86_CODE_BASE) + code.len() as u64;
            let _ = enc.encode(&ins, ip);
            code.extend_from_slice(&enc.take_buffer());
        };
        // Mix Win32 local frame (exercises Policy::Proven!) with arbitrary stack ops.
        let use_frame = self.rng.random_bool(0.45);
        let escape_ptr = use_frame && self.rng.random_bool(0.35);
        if use_frame {
            let frame_sz = 4 * self.rng.random_range(2..=8i32);
            emit(
                &mut code,
                Instruction::with1(Code::Push_r32, Register::EBP).unwrap(),
            );
            emit(
                &mut code,
                Instruction::with2(Code::Mov_rm32_r32, Register::EBP, Register::ESP).unwrap(),
            );
            emit(
                &mut code,
                Instruction::with2(Code::Sub_rm32_imm8, Register::ESP, frame_sz).unwrap(),
            );
            // Store locals at [ebp-4], [esp+4], load back, optionally escape &[esp+4] into [0x2000].
            emit(
                &mut code,
                Instruction::with2(
                    Code::Mov_rm32_r32,
                    MemoryOperand::with_base_displ(Register::EBP, -4),
                    Register::EAX,
                )
                .unwrap(),
            );
            emit(
                &mut code,
                Instruction::with2(
                    Code::Mov_rm32_r32,
                    MemoryOperand::with_base_displ(Register::ESP, 4),
                    Register::EBX,
                )
                .unwrap(),
            );
            if escape_ptr {
                emit(
                    &mut code,
                    Instruction::with2(
                        Code::Lea_r32_m,
                        Register::EDX,
                        MemoryOperand::with_base_displ(Register::ESP, 4),
                    )
                    .unwrap(),
                );
                emit(
                    &mut code,
                    Instruction::with2(
                        Code::Mov_rm32_r32,
                        MemoryOperand::with_displ(0x2000, 4),
                        Register::EDX,
                    )
                    .unwrap(),
                );
            }
            emit(
                &mut code,
                Instruction::with2(
                    Code::Add_r32_rm32,
                    Register::ECX,
                    MemoryOperand::with_base_displ(Register::EBP, -4),
                )
                .unwrap(),
            );
            emit(
                &mut code,
                Instruction::with2(
                    Code::Xor_r32_rm32,
                    Register::ESI,
                    MemoryOperand::with_base_displ(Register::ESP, 4),
                )
                .unwrap(),
            );
            // Caller arg load [ebp+8] (must stay Tso under Proven!).
            emit(
                &mut code,
                Instruction::with2(
                    Code::Add_r32_rm32,
                    Register::EDI,
                    MemoryOperand::with_base_displ(Register::EBP, 8),
                )
                .unwrap(),
            );
        }

        let ops = self.rng.random_range(3..=10);
        let mut depth_bytes = 0i32;
        for _ in 0..ops {
            let kind = self.rng.random_range(0..14);
            match kind {
                0 => {
                    // push r32 (including push esp!)
                    let r = if self.rng.random_bool(0.2) {
                        Register::ESP
                    } else {
                        self.pick_r32()
                    };
                    emit(&mut code, Instruction::with1(Code::Push_r32, r).unwrap());
                    depth_bytes += 4;
                }
                1 => {
                    // push imm8 / push imm32
                    if self.rng.random_bool(0.5) {
                        let v = i32::from(self.rng.random::<i8>());
                        emit(&mut code, Instruction::with1(Code::Pushd_imm8, v).unwrap());
                    } else {
                        let v = self.val32();
                        emit(&mut code, Instruction::with1(Code::Pushd_imm32, v).unwrap());
                    }
                    depth_bytes += 4;
                }
                2 => {
                    // push dword [mem]
                    let off = 0x1000 + self.rng.random_range(0..0x400u64);
                    emit(
                        &mut code,
                        Instruction::with1(Code::Push_rm32, MemoryOperand::with_displ(off, 4))
                            .unwrap(),
                    );
                    depth_bytes += 4;
                }
                3 if depth_bytes >= 4 => {
                    // pop r32
                    let r = self.pick_r32();
                    emit(&mut code, Instruction::with1(Code::Pop_r32, r).unwrap());
                    depth_bytes -= 4;
                }
                4 if depth_bytes >= 8 => {
                    // pop dword [esp + disp] (tests incremented-ESP addressing!) or pop dword [mem]
                    let m = if self.rng.random_bool(0.5) {
                        MemoryOperand::with_base_displ(Register::ESP, 0)
                    } else {
                        MemoryOperand::with_displ(0x1400 + self.rng.random_range(0..0x200u64), 4)
                    };
                    emit(&mut code, Instruction::with1(Code::Pop_rm32, m).unwrap());
                    depth_bytes -= 4;
                }
                5 => {
                    // 16-bit push r16 / imm16 / imm8 / m16
                    match self.rng.random_range(0..4) {
                        0 => {
                            let r = self.pick_r16();
                            emit(&mut code, Instruction::with1(Code::Push_r16, r).unwrap());
                        }
                        1 => {
                            let v = u32::from(self.rng.random::<u16>());
                            emit(&mut code, Instruction::with1(Code::Push_imm16, v).unwrap());
                        }
                        2 => {
                            let v = i32::from(self.rng.random::<i8>());
                            emit(&mut code, Instruction::with1(Code::Pushw_imm8, v).unwrap());
                        }
                        _ => {
                            let off = 0x1000 + self.rng.random_range(0..0x400u64);
                            emit(
                                &mut code,
                                Instruction::with1(
                                    Code::Push_rm16,
                                    MemoryOperand::with_displ(off, 4),
                                )
                                .unwrap(),
                            );
                        }
                    }
                    depth_bytes += 2;
                }
                6 if depth_bytes >= 4 => {
                    // 16-bit pop r16 / pop word [esp] / pop word [mem]
                    match self.rng.random_range(0..3) {
                        0 => {
                            let r = self.pick_r16();
                            emit(&mut code, Instruction::with1(Code::Pop_r16, r).unwrap());
                        }
                        1 => {
                            emit(
                                &mut code,
                                Instruction::with1(
                                    Code::Pop_rm16,
                                    MemoryOperand::with_base_displ(Register::ESP, 0),
                                )
                                .unwrap(),
                            );
                        }
                        _ => {
                            let off = 0x1600 + self.rng.random_range(0..0x200u64);
                            emit(
                                &mut code,
                                Instruction::with1(
                                    Code::Pop_rm16,
                                    MemoryOperand::with_displ(off, 4),
                                )
                                .unwrap(),
                            );
                        }
                    }
                    depth_bytes -= 2;
                }
                7 => {
                    // pushad; modify a reg; popad
                    code.push(0x60); // pushad
                    let r = self.pick_r32();
                    let v = self.val32();
                    emit(
                        &mut code,
                        Instruction::with2(Code::Xor_rm32_imm32, r, v).unwrap(),
                    );
                    if self.rng.random_bool(0.75) {
                        code.push(0x61); // popad
                    } else {
                        depth_bytes += 32;
                    }
                }
                8 => {
                    // Define all 6 status flags before pushfd so AF isn't undefined from an earlier XOR.
                    emit(
                        &mut code,
                        Instruction::with2(Code::Add_rm32_imm8, Register::EAX, 0i32).unwrap(),
                    );
                    // pushfd; clc/stc/cmc; popfd OR push safe_flags; popfd
                    // (1 in 3: the 16-bit forms, BASS_FX's `66 9c 60` pushfw; pushad).
                    if self.rng.random_bool(1.0 / 3.0) {
                        let lo = (self.rng.next_u32() & (POPFD_WRITABLE & !DF) & 0xffff) | 0x0202;
                        match self.rng.random_range(0..3u8) {
                            0 => {
                                code.extend_from_slice(&[0x66, 0x9c, 0x60, 0xf9, 0x61, 0x66, 0x9d])
                            }
                            1 => code.extend_from_slice(&[0x66, 0x9c, 0xf8, 0x66, 0x9d]),
                            _ => {
                                code.extend_from_slice(&[0x66, 0x68]);
                                code.extend_from_slice(&(lo as u16).to_le_bytes());
                                code.extend_from_slice(&[0x66, 0x9d]);
                            }
                        }
                    } else if self.rng.random_bool(0.5) {
                        code.push(0x9c); // pushfd
                        code.push(if self.rng.random_bool(0.5) {
                            0xf9
                        } else {
                            0xf8
                        }); // stc/clc
                        code.push(0x9d); // popfd
                    } else {
                        // Safe EFLAGS value (no TF!)
                        let fl = (self.rng.next_u32() & (POPFD_WRITABLE & !DF)) | 0x0202;
                        emit(
                            &mut code,
                            Instruction::with1(Code::Pushd_imm32, fl).unwrap(),
                        );
                        code.push(0x9d); // popfd
                    }
                }
                9 => {
                    // Segment push/pop (push ds; pop ds; pushw ds; pop ax; push cs; pop ecx)
                    let seg_ops: &[&[u8]] = &[
                        &[0x1e, 0x1f],             // push ds; pop ds
                        &[0x06, 0x07],             // push es; pop es
                        &[0x16, 0x17],             // push ss; pop ss
                        &[0x66, 0x1e, 0x66, 0x58], // pushw ds; pop ax
                        &[0x0e, 0x59],             // push cs; pop ecx
                        &[0x0f, 0xa0, 0x5a],       // push fs; pop edx
                    ];
                    code.extend_from_slice(seg_ops[self.rng.random_range(0..seg_ops.len())]);
                }
                10 => {
                    // 1-byte inc/dec mixed in stack sequence
                    let reg = self.rng.random_range(0..8u8);
                    if reg != 4 {
                        code.push(if self.rng.random_bool(0.5) {
                            0x40 + reg
                        } else {
                            0x48 + reg
                        });
                    }
                }
                _ => {
                    // Small ALU op
                    let a = self.pick_r32();
                    let b = self.pick_r32();
                    let op = [Code::Add_r32_rm32, Code::Sub_r32_rm32, Code::Xor_r32_rm32]
                        [self.rng.random_range(0..3)];
                    emit(&mut code, Instruction::with2(op, a, b).unwrap());
                }
            }
        }
        if use_frame {
            code.push(0xc9); // leave
        }
        c.code = code;
        SdmCase {
            case: c,
            family: "stack",
            check_x87: false,
        }
    }

    /// Family 2: 1-byte `40–4F` inc/dec (and `66 40..4F`), checking CF preservation!
    fn gen_incdec(&mut self) -> SdmCase {
        let mut c = self.base_case();
        let mut code = Vec::new();
        let mut enc = Encoder::new(32);
        let mut emit = |code: &mut Vec<u8>, ins: Instruction| {
            let ip = u64::from(X86_CODE_BASE) + code.len() as u64;
            let _ = enc.encode(&ins, ip);
            code.extend_from_slice(&enc.take_buffer());
        };
        let steps = self.rng.random_range(4..=14);
        for _ in 0..steps {
            match self.rng.random_range(0..7) {
                0..=2 => {
                    // 1-byte 0x40..=0x4F inc/dec r32 (excluding ESP=4)
                    let r = [0u8, 1, 2, 3, 5, 6, 7][self.rng.random_range(0..7)];
                    let op = if self.rng.random_bool(0.5) {
                        0x40 + r
                    } else {
                        0x48 + r
                    };
                    code.push(op);
                }
                3 => {
                    // 66h 1-byte 0x40..=0x4F inc/dec r16
                    let r = [0u8, 1, 2, 3, 5, 6, 7][self.rng.random_range(0..7)];
                    code.push(0x66);
                    code.push(if self.rng.random_bool(0.5) {
                        0x40 + r
                    } else {
                        0x48 + r
                    });
                }
                4 => {
                    // Set or flip CF to verify inc/dec preserves it
                    code.push([0xf8, 0xf9, 0xf5][self.rng.random_range(0..3)]);
                }
                5 => {
                    // ADC / SBB consumes preserved CF!
                    let a = self.pick_r32();
                    let b = self.pick_r32();
                    let op = if self.rng.random_bool(0.5) {
                        Code::Adc_r32_rm32
                    } else {
                        Code::Sbb_r32_rm32
                    };
                    emit(&mut code, Instruction::with2(op, a, b).unwrap());
                }
                _ => {
                    // Add/Sub boundary values to trigger OF/AF/ZF/SF/PF transitions
                    let a = self.pick_r32();
                    let imm = [0i32, 1, -1, 0x7f, -0x80][self.rng.random_range(0..5)];
                    emit(
                        &mut code,
                        Instruction::with2(Code::Add_rm32_imm8, a, imm).unwrap(),
                    );
                }
            }
        }
        c.code = code;
        SdmCase {
            case: c,
            family: "incdec",
            check_x87: false,
        }
    }

    /// Family 3: BCD (`daa`/`das`/`aaa`/`aas`/`aam`/`aad`), `salc`, `xlatb`, `into`.
    fn gen_bcd(&mut self) -> SdmCase {
        let mut c = self.base_case();
        // Set EBX to a valid 256-byte xlat table inside data region [0x2000, 0x2100).
        let xlat_base = 0x2000 + self.rng.random_range(0..0x200u32);
        c.gpr[3] = xlat_base;
        let mut code = Vec::new();
        let mut enc = Encoder::new(32);
        let mut emit = |code: &mut Vec<u8>, ins: Instruction| {
            let ip = u64::from(X86_CODE_BASE) + code.len() as u64;
            let _ = enc.encode(&ins, ip);
            code.extend_from_slice(&enc.take_buffer());
        };
        // Pick 1..=5 BCD/legacy ops; ensure no undefined flag is read by the next op!
        let steps = self.rng.random_range(1..=5);
        let mut flags_undef = 0u64;
        for _ in 0..steps {
            let kind = self.rng.random_range(0..10);
            let mut frag = Vec::new();
            match kind {
                0 => {
                    // add/sub al, imm8 (defines all flags) + daa (0x27)
                    let imm = self.rng.random::<u8>();
                    emit(
                        &mut frag,
                        Instruction::with2(Code::Add_AL_imm8, Register::AL, u32::from(imm))
                            .unwrap(),
                    );
                    frag.push(0x27);
                }
                1 => {
                    // sub al, imm8 + das (0x2f)
                    let imm = self.rng.random::<u8>();
                    emit(
                        &mut frag,
                        Instruction::with2(Code::Sub_AL_imm8, Register::AL, u32::from(imm))
                            .unwrap(),
                    );
                    frag.push(0x2f);
                }
                2 => {
                    // daa or das directly if CF and AF are defined
                    if flags_undef & (flags::CF | flags::AF) == 0 {
                        frag.push(if self.rng.random_bool(0.5) {
                            0x27
                        } else {
                            0x2f
                        });
                    } else {
                        continue;
                    }
                }
                3 => {
                    // add al, imm8 + aaa (0x37)
                    let imm = self.rng.random::<u8>();
                    emit(
                        &mut frag,
                        Instruction::with2(Code::Add_AL_imm8, Register::AL, u32::from(imm))
                            .unwrap(),
                    );
                    frag.push(0x37);
                }
                4 => {
                    // sub al, imm8 + aas (0x3f)
                    let imm = self.rng.random::<u8>();
                    emit(
                        &mut frag,
                        Instruction::with2(Code::Sub_AL_imm8, Register::AL, u32::from(imm))
                            .unwrap(),
                    );
                    frag.push(0x3f);
                }
                5 => {
                    // aam imm8 (5% chance imm=0 to test #DE!)
                    let imm = if self.rng.random_bool(0.05) {
                        0u8
                    } else if self.rng.random_bool(0.5) {
                        10
                    } else {
                        self.rng.random_range(1..=0xffu8)
                    };
                    frag.extend_from_slice(&[0xd4, imm]);
                }
                6 => {
                    // aad imm8
                    let imm = if self.rng.random_bool(0.5) {
                        10
                    } else {
                        self.rng.random::<u8>()
                    };
                    frag.extend_from_slice(&[0xd5, imm]);
                }
                7 => {
                    // salc (0xd6) — reads CF!
                    if flags_undef & flags::CF != 0 {
                        frag.push(if self.rng.random_bool(0.5) {
                            0xf9
                        } else {
                            0xf8
                        });
                    }
                    frag.push(0xd6);
                }
                8 => {
                    // xlatb (0xd7) or 67h xlatb (0x67 0xd7)
                    if self.rng.random_bool(0.3) {
                        frag.extend_from_slice(&[0x67, 0xd7]);
                    } else {
                        frag.push(0xd7);
                    }
                }
                _ => {
                    // into (0xce) — reads OF! Define OF via add al, imm8 first.
                    let imm = if self.rng.random_bool(0.35) {
                        0x7fu32
                    } else {
                        1u32
                    };
                    emit(
                        &mut frag,
                        Instruction::with2(Code::Add_AL_imm8, Register::AL, imm).unwrap(),
                    );
                    frag.push(0xce);
                }
            }
            let mut trial = code.clone();
            trial.extend_from_slice(&frag);
            let info = x86_flags::analyze_32(&trial, u64::from(X86_CODE_BASE));
            if !info.reads_undefined {
                code = trial;
                flags_undef = info.undefined;
            }
        }
        if code.is_empty() {
            code.push(0x27); // daa
        }
        c.code = code;
        SdmCase {
            case: c,
            family: "bcd",
            check_x87: false,
        }
    }

    /// Family 4: 32-bit addressing wraparound (`mod 2^32`), `67h` 16-bit (`mod 2^16`), `fs:[off]` TEB wrap!
    fn gen_wrap(&mut self) -> SdmCase {
        let mut c = self.base_case();
        let mut code = Vec::new();
        let mut enc = Encoder::new(32);
        let mut emit = |code: &mut Vec<u8>, ins: Instruction| {
            let ip = u64::from(X86_CODE_BASE) + code.len() as u64;
            let _ = enc.encode(&ins, ip);
            code.extend_from_slice(&enc.take_buffer());
        };
        // Pick a scenario: 32-bit wrap, 67h 16-bit wrap, or FS TEB wrap.
        match self.rng.random_range(0..3) {
            0 => {
                // 32-bit wraparound: base near 0xFFFF_FFFF, index*scale wraps mod 2^32, disp brings into [0x1000..0x5000)
                let target = 0x1000 + self.rng.random_range(0..0x3f00u32);
                let base_val = 0xffff_ff00u32.wrapping_add(self.rng.random_range(0..0x100u32));
                let scale = 1u32 << self.rng.random_range(0..4);
                let idx_val = (0x4000_0000u32.wrapping_mul(self.rng.random_range(1..4)))
                    .wrapping_add(self.rng.random_range(0..32u32));
                let disp = target
                    .wrapping_sub(base_val)
                    .wrapping_sub(idx_val.wrapping_mul(scale));
                c.gpr[3] = base_val; // EBX
                c.gpr[6] = idx_val; // ESI
                let m = MemoryOperand::with_base_index_scale_displ_size(
                    Register::EBX,
                    Register::ESI,
                    scale,
                    i64::from(disp as i32),
                    4,
                );
                emit(
                    &mut code,
                    Instruction::with2(Code::Mov_r32_rm32, Register::EAX, m).unwrap(),
                );
                emit(
                    &mut code,
                    Instruction::with2(Code::Add_rm32_r32, m, Register::ECX).unwrap(),
                );
                emit(
                    &mut code,
                    Instruction::with2(Code::Lea_r32_m, Register::EDX, m).unwrap(),
                );
                // Also test negative disp wrap from low base
                let target2 = 0x2000 + self.rng.random_range(0..0x1000u32);
                let b2 = self.rng.random_range(0..0x20u32);
                let d2 = target2.wrapping_sub(b2);
                c.gpr[7] = b2; // EDI
                let m2 = MemoryOperand::with_base_displ(Register::EDI, i64::from(d2 as i32));
                emit(
                    &mut code,
                    Instruction::with2(Code::Xor_r32_rm32, Register::EAX, m2).unwrap(),
                );
            }
            1 => {
                // 67h 16-bit addressing mod 2^16!
                // e.g. [bx + si + disp16] where bx + si overflows 0xFFFF -> wraps cleanly into [0..0x10000)!
                c.gpr[3] = 0xdead_ff00 | self.rng.random_range(0..0x100u32); // BX near 0xFFFF, high bits non-zero!
                c.gpr[6] = 0xbeef_0100 | self.rng.random_range(0..0x400u32); // SI, high bits non-zero!
                c.gpr[5] = 0xcafe_fe00 | self.rng.random_range(0..0x200u32); // BP, high bits non-zero!
                c.gpr[7] = 0x1234_0200 | self.rng.random_range(0..0x200u32); // DI, high bits non-zero!
                let d1 = self.rng.random::<u16>();
                let m1 = MemoryOperand::with_base_index_scale_displ_size(
                    Register::BX,
                    Register::SI,
                    1,
                    i64::from(d1),
                    2,
                );
                let d2 = self.rng.random::<u16>();
                let m2 = MemoryOperand::with_base_index_scale_displ_size(
                    Register::BP,
                    Register::DI,
                    1,
                    i64::from(d2),
                    2,
                );
                let m3 = MemoryOperand::with_displ(
                    u64::from(self.rng.random_range(0x100..0xffe0u16)),
                    2,
                );
                emit(
                    &mut code,
                    Instruction::with2(Code::Mov_r32_rm32, Register::EAX, m1).unwrap(),
                );
                emit(
                    &mut code,
                    Instruction::with2(Code::Add_r32_rm32, Register::EAX, m2).unwrap(),
                );
                emit(
                    &mut code,
                    Instruction::with2(Code::Mov_rm16_r16, m3, Register::AX).unwrap(),
                );
                emit(
                    &mut code,
                    Instruction::with2(Code::Lea_r32_m, Register::ECX, m1).unwrap(),
                );
                emit(
                    &mut code,
                    Instruction::with2(Code::Lea_r16_m, Register::DX, m2).unwrap(),
                );
            }
            _ => {
                // FS TEB access, including 32-bit wraparound: (fs_base + ea32) mod 2^32!
                let wrap_fs = self.rng.random_bool(0.5);
                let target = 0x0000_c000 + self.rng.random_range(0..0x1f00u32);
                if wrap_fs {
                    c.fs_base = 0xffff_f000;
                    let off = target.wrapping_sub(c.fs_base); // 0x0000_d000 + ... -> wraps!
                    let mut m = MemoryOperand::with_displ(u64::from(off), 4);
                    m.segment_prefix = Register::FS;
                    emit(
                        &mut code,
                        Instruction::with2(Code::Mov_r32_rm32, Register::EAX, m).unwrap(),
                    );
                    emit(
                        &mut code,
                        Instruction::with2(Code::Add_rm32_r32, m, Register::ECX).unwrap(),
                    );
                } else {
                    c.fs_base = 0x0000_c000;
                    let off = self.rng.random_range(0..0x1f00u32);
                    c.gpr[3] = off;
                    let mut m1 = MemoryOperand::with_base_displ(Register::EBX, 0);
                    m1.segment_prefix = Register::FS;
                    let mut m2 = MemoryOperand::with_displ(u64::from(off & !3), 4);
                    m2.segment_prefix = Register::FS;
                    emit(
                        &mut code,
                        Instruction::with2(Code::Mov_r32_rm32, Register::EAX, m1).unwrap(),
                    );
                    emit(
                        &mut code,
                        Instruction::with2(Code::Xor_r32_rm32, Register::EAX, m2).unwrap(),
                    );
                    emit(
                        &mut code,
                        Instruction::with2(Code::Mov_rm32_r32, m2, Register::EDX).unwrap(),
                    );
                }
            }
        }
        c.code = code;
        SdmCase {
            case: c,
            family: "wrap",
            check_x87: false,
        }
    }

    /// Family 5: `call rel32`, `call rm32`, `ret`, `ret imm16`, `leave`, `enter n, 0`,
    /// `loop`/`loope`/`loopne`/`jecxz`.
    fn gen_control(&mut self) -> SdmCase {
        let mut c = self.base_case();
        let mut code = Vec::new();
        let mut enc = Encoder::new(32);
        let mut emit = |code: &mut Vec<u8>, ins: Instruction| {
            let ip = u64::from(X86_CODE_BASE) + code.len() as u64;
            let _ = enc.encode(&ins, ip);
            code.extend_from_slice(&enc.take_buffer());
        };
        match self.rng.random_range(0..3) {
            0 => {
                // call rel32 + enter n, 0 + callee body + leave + ret imm16 (stdcall!)
                let n_args = self.rng.random_range(0..=3u16);
                let imm16 = n_args * 4;
                let frame_sz = 4 * self.rng.random_range(0..=6u16);
                for _ in 0..n_args {
                    let v = self.val32();
                    emit(&mut code, Instruction::with1(Code::Pushd_imm32, v).unwrap());
                }
                // Build callee bytes first so we know exact lengths!
                let mut callee = Vec::new();
                // enter frame_sz, 0: C8 iw 00
                callee.push(0xc8);
                callee.extend_from_slice(&frame_sz.to_le_bytes());
                callee.push(0x00);
                // body: touch [ebp-4] if frame_sz >= 4, and [ebp+8] if n_args >= 1
                if frame_sz >= 4 {
                    emit(
                        &mut callee,
                        Instruction::with2(
                            Code::Mov_rm32_r32,
                            MemoryOperand::with_base_displ(Register::EBP, -4),
                            Register::EAX,
                        )
                        .unwrap(),
                    );
                    emit(
                        &mut callee,
                        Instruction::with2(
                            Code::Add_r32_rm32,
                            Register::EBX,
                            MemoryOperand::with_base_displ(Register::EBP, -4),
                        )
                        .unwrap(),
                    );
                }
                if n_args >= 1 {
                    emit(
                        &mut callee,
                        Instruction::with2(
                            Code::Add_r32_rm32,
                            Register::EAX,
                            MemoryOperand::with_base_displ(Register::EBP, 8),
                        )
                        .unwrap(),
                    );
                }
                callee.push(0x40); // inc eax
                callee.push(0xc9); // leave
                if imm16 == 0 {
                    callee.push(0xc3); // ret
                } else {
                    callee.push(0xc2); // ret imm16
                    callee.extend_from_slice(&imm16.to_le_bytes());
                }
                // Layout: call callee (5B); jmp over_callee (2B); callee
                code.push(0xe8);
                code.extend_from_slice(&2i32.to_le_bytes()); // skips 2-byte jmp
                code.push(0xeb);
                code.push(callee.len() as u8);
                code.extend_from_slice(&callee);
            }
            1 => {
                // Indirect call (`call ebx` or `call [0x2000]`) + ret!
                let callee = [
                    0x55u8, // push ebp
                    0x89, 0xe5, // mov ebp, esp
                    0x01, 0xc8, // add eax, ecx
                    0x42, // inc edx
                    0xc9, // leave
                    0xc3, // ret
                ];
                let use_mem = self.rng.random_bool(0.5);
                // Indirect call sequence:
                // mov ebx, target (5B) ; call ebx (2B) ; jmp +callee.len() (2B) ; callee
                // OR mov dword [0x2000], target (10B) ; call [0x2000] (6B) ; jmp +callee.len() (2B) ; callee
                if !use_mem {
                    let target = X86_CODE_BASE + code.len() as u32 + 5 + 2 + 2;
                    code.push(0xbb);
                    code.extend_from_slice(&target.to_le_bytes());
                    code.extend_from_slice(&[0xff, 0xd3]); // call ebx
                } else {
                    let target = X86_CODE_BASE + code.len() as u32 + 10 + 6 + 2;
                    code.extend_from_slice(&[0xc7, 0x05]);
                    code.extend_from_slice(&0x2000u32.to_le_bytes());
                    code.extend_from_slice(&target.to_le_bytes());
                    code.extend_from_slice(&[0xff, 0x15]);
                    code.extend_from_slice(&0x2000u32.to_le_bytes());
                }
                code.push(0xeb);
                code.push(callee.len() as u8);
                code.extend_from_slice(&callee);
            }
            _ => {
                // LOOP / LOOPE / LOOPNE / JECXZ!
                let n = self.rng.random_range(0..=12u32);
                c.gpr[1] = n; // ECX
                // jecxz skip (2B)
                let mode = self.rng.random_range(0..3);
                // body: add eax, ecx (2B); cmp eax, imm8 (3B) [for loope/loopne]
                let mut body = vec![0x01u8, 0xc8]; // add eax, ecx
                let loop_op = match mode {
                    0 => 0xe2u8, // loop
                    1 => {
                        let k = self.rng.random::<u8>();
                        body.extend_from_slice(&[0x3c, k]); // cmp al, k
                        0xe1 // loope
                    }
                    _ => {
                        let k = self.rng.random::<u8>();
                        body.extend_from_slice(&[0x3c, k]); // cmp al, k
                        0xe0 // loopne
                    }
                };
                // jecxz over (body + 2B loop)
                code.push(0xe3);
                code.push((body.len() + 2) as u8);
                code.extend_from_slice(&body);
                let disp = -((body.len() + 2) as i8);
                code.push(loop_op);
                code.push(disp as u8);
                code.push(0x40); // inc eax after loop
            }
        }
        c.code = code;
        SdmCase {
            case: c,
            family: "control",
            check_x87: false,
        }
    }

    /// Family 6: `lock cmpxchg8b`, `xadd`, `cmpxchg`, `rep movs*`/`stos*`/`cmps*`/`scas*` (`DF=0` & `1`).
    fn gen_atomic_str(&mut self) -> SdmCase {
        let mut c = self.base_case();
        let mut code = Vec::new();
        let mut enc = Encoder::new(32);
        let mut emit = |code: &mut Vec<u8>, ins: Instruction| {
            let ip = u64::from(X86_CODE_BASE) + code.len() as u64;
            let _ = enc.encode(&ins, ip);
            code.extend_from_slice(&enc.take_buffer());
        };
        match self.rng.random_range(0..4) {
            0 => {
                // lock cmpxchg8b [esi] (50% equal -> success, 50% not equal -> fail)
                let slot = 0x2000 + self.rng.random_range(0..0x200u32);
                c.gpr[6] = slot;
                if self.rng.random_bool(0.5) {
                    let lo = u32::from_le_bytes(
                        c.mem[slot as usize..slot as usize + 4].try_into().unwrap(),
                    );
                    let hi = u32::from_le_bytes(
                        c.mem[slot as usize + 4..slot as usize + 8]
                            .try_into()
                            .unwrap(),
                    );
                    c.gpr[0] = lo;
                    c.gpr[2] = hi;
                }
                if self.rng.random_bool(0.8) {
                    code.push(0xf0); // lock
                }
                code.extend_from_slice(&[0x0f, 0xc7, 0x0e]); // cmpxchg8b [esi]
                // Run a second time to exercise the other branch too!
                if self.rng.random_bool(0.5) {
                    code.extend_from_slice(&[0xf0, 0x0f, 0xc7, 0x0e]);
                }
            }
            1 => {
                // lock/plain xadd (8/16/32-bit, reg & mem)
                let slot = 0x2200 + self.rng.random_range(0..0x200u32);
                c.gpr[6] = slot;
                let lock = self.rng.random_bool(0.7);
                let sz = [1usize, 2, 4][self.rng.random_range(0..3)];
                let m = MemoryOperand::with_base_displ(Register::ESI, 0);
                let (ins, reg) = match sz {
                    1 => {
                        let r = self.pick_r8();
                        (Instruction::with2(Code::Xadd_rm8_r8, m, r).unwrap(), r)
                    }
                    2 => {
                        let r = self.pick_r16();
                        (Instruction::with2(Code::Xadd_rm16_r16, m, r).unwrap(), r)
                    }
                    _ => {
                        let r = self.pick_r32();
                        (Instruction::with2(Code::Xadd_rm32_r32, m, r).unwrap(), r)
                    }
                };
                let mut ins = ins;
                if lock {
                    ins.set_has_lock_prefix(true);
                }
                emit(&mut code, ins);
                // Also register-to-register xadd
                let ins2 = match sz {
                    1 => Instruction::with2(Code::Xadd_rm8_r8, self.pick_r8(), reg).unwrap(),
                    2 => Instruction::with2(Code::Xadd_rm16_r16, self.pick_r16(), reg).unwrap(),
                    _ => Instruction::with2(Code::Xadd_rm32_r32, self.pick_r32(), reg).unwrap(),
                };
                emit(&mut code, ins2);
            }
            2 => {
                // lock/plain cmpxchg (8/16/32-bit, reg & mem, both equal and unequal)
                let slot = 0x2400 + self.rng.random_range(0..0x200u32);
                c.gpr[6] = slot;
                let sz = [1usize, 2, 4][self.rng.random_range(0..3)];
                if self.rng.random_bool(0.5) {
                    // Force match
                    match sz {
                        1 => c.gpr[0] = (c.gpr[0] & !0xff) | u32::from(c.mem[slot as usize]),
                        2 => {
                            let w = u16::from_le_bytes(
                                c.mem[slot as usize..slot as usize + 2].try_into().unwrap(),
                            );
                            c.gpr[0] = (c.gpr[0] & !0xffff) | u32::from(w);
                        }
                        _ => {
                            c.gpr[0] = u32::from_le_bytes(
                                c.mem[slot as usize..slot as usize + 4].try_into().unwrap(),
                            );
                        }
                    }
                }
                let m = MemoryOperand::with_base_displ(Register::ESI, 0);
                let mut ins = match sz {
                    1 => Instruction::with2(Code::Cmpxchg_rm8_r8, m, self.pick_r8()).unwrap(),
                    2 => Instruction::with2(Code::Cmpxchg_rm16_r16, m, self.pick_r16()).unwrap(),
                    _ => Instruction::with2(Code::Cmpxchg_rm32_r32, m, self.pick_r32()).unwrap(),
                };
                if self.rng.random_bool(0.7) {
                    ins.set_has_lock_prefix(true);
                }
                emit(&mut code, ins);
            }
            _ => {
                // String ops: rep movsb/w/d, rep stosb/w/d, repe/repne cmpsb/w/d, scasb/w/d (DF=0 & DF=1!)
                let down = self.rng.random_bool(0.5);
                let count = self.rng.random_range(0..=24u32);
                c.gpr[1] = count; // ECX
                c.gpr[6] = 0x3000 + self.rng.random_range(0x100..0x400u32); // ESI
                c.gpr[7] = 0x3800 + self.rng.random_range(0x100..0x400u32); // EDI
                // For cmps/scas, make buffers share a prefix ~50% of the time so loops iterate!
                if self.rng.random_bool(0.5) {
                    let s = c.gpr[6] as usize;
                    let d = c.gpr[7] as usize;
                    for k in 0..16 {
                        let off = if down { s - k } else { s + k };
                        let dst = if down { d - k } else { d + k };
                        c.mem[dst] = c.mem[off];
                    }
                    c.gpr[0] = u32::from_le_bytes(c.mem[s..s + 4].try_into().unwrap());
                }
                if down {
                    code.push(0xfd); // std
                } else {
                    code.push(0xfc); // cld
                }
                let op: &[u8] = match self.rng.random_range(0..12) {
                    0 => &[0xf3, 0xa4],        // rep movsb
                    1 => &[0x66, 0xf3, 0xa5],  // rep movsw
                    2 => &[0xf3, 0xa5],        // rep movsd
                    3 => &[0xf3, 0xaa],        // rep stosb
                    4 => &[0x66, 0xf3, 0xab],  // rep stosw
                    5 => &[0xf3, 0xab],        // rep stosd
                    6 => &[0xf3, 0xa6],        // repe cmpsb
                    7 => &[0x66, 0xf3, 0xa7],  // repe cmpsw
                    8 => &[0xf2, 0xa7],        // repne cmpsd
                    9 => &[0xf2, 0xae],        // repne scasb
                    10 => &[0x66, 0xf3, 0xaf], // repe scasw
                    _ => &[0xf2, 0xaf],        // repne scasd
                };
                code.extend_from_slice(op);
                if down && self.rng.random_bool(0.5) {
                    code.push(0xfc); // cld
                }
            }
        }
        c.code = code;
        SdmCase {
            case: c,
            family: "atomic-str",
            check_x87: false,
        }
    }

    /// Family 7: `fnstenv`/`fldenv`/`fnsave`/`frstor` (32-bit 28B/108B & 16-bit `66h` 14B/94B)!
    fn gen_x87_env(&mut self) -> SdmCase {
        let mut c = self.base_case();
        // Put clean f64 values at 0x2000..0x2040 and valid FCWs at 0x2080..0x2088.
        let vals = [
            0.0f64,
            -0.0,
            1.0,
            -1.0,
            2.5,
            -42.625,
            1e12,
            -1e-12,
            core::f64::consts::PI,
        ];
        for k in 0..8usize {
            let v = if self.rng.random_bool(0.7) {
                vals[self.rng.random_range(0..vals.len())]
            } else {
                self.rng.random_range(-1000.0f64..1000.0)
            };
            c.mem[0x2000 + 8 * k..0x2000 + 8 * k + 8].copy_from_slice(&v.to_bits().to_le_bytes());
        }
        let fcw1: u16 =
            0x0240 | (self.rng.random_range(0..4u16) << 10) | self.rng.random_range(0..0x40u16);
        let fcw2: u16 = 0x037f | (self.rng.random_range(0..4u16) << 10);
        c.mem[0x2080..0x2082].copy_from_slice(&fcw1.to_le_bytes());
        c.mem[0x2084..0x2086].copy_from_slice(&fcw2.to_le_bytes());

        let env_buf = 0x2100 + self.rng.random_range(0..0x40u32);
        let save_buf = 0x2200 + self.rng.random_range(0..0x40u32);
        let out_buf = 0x2400u32;
        c.gpr[6] = 0x2080; // ESI = fcw slots
        c.gpr[7] = env_buf; // EDI = env buf
        c.gpr[1] = save_buf; // ECX = save buf
        c.gpr[3] = out_buf; // EBX = out buf

        let mut code = Vec::new();
        // fldcw [esi]
        code.extend_from_slice(&[0xd9, 0x2e]);
        // Push 1..=4 values onto x87 stack
        let depth = self.rng.random_range(1..=4usize);
        for k in 0..depth {
            let addr = 0x2000u32 + (8 * k) as u32;
            match self.rng.random_range(0..4) {
                0 => code.extend_from_slice(&[0xd9, 0xe8]), // fld1
                1 => code.extend_from_slice(&[0xd9, 0xee]), // fldz
                2 => code.extend_from_slice(&[0xd9, 0xeb]), // fldpi
                _ => {
                    code.extend_from_slice(&[0xdd, 0x05]); // fld qword [disp32]
                    code.extend_from_slice(&addr.to_le_bytes());
                }
            }
        }
        if depth >= 2 && self.rng.random_bool(0.5) {
            code.extend_from_slice(&[0xde, 0xc1]); // faddp st1, st0
        }
        let bits16 = self.rng.random_bool(0.45);
        // 1. fnstenv [edi] (masks FCW |= 0x3f!), read post-fnstenv FCW, clobber FCW, fldenv [edi]
        if bits16 {
            code.push(0x66);
        }
        code.extend_from_slice(&[0xd9, 0x37]); // fnstenv [edi]
        code.extend_from_slice(&[0xd9, 0x7e, 0x08]); // fnstcw [esi+8]
        code.extend_from_slice(&[0xd9, 0x6e, 0x04]); // fldcw [esi+4]
        if bits16 {
            code.push(0x66);
        }
        code.extend_from_slice(&[0xd9, 0x27]); // fldenv [edi]
        // 2. fnsave [ecx] (resets FPU to FNINIT!), read post-fnsave FCW & FSW, dirty stack, frstor [ecx]
        if bits16 {
            code.push(0x66);
        }
        code.extend_from_slice(&[0xdd, 0x31]); // fnsave [ecx]
        code.extend_from_slice(&[0xd9, 0x7e, 0x0c]); // fnstcw [esi+12]
        code.extend_from_slice(&[0xdf, 0xe0]); // fnstsw ax
        code.extend_from_slice(&[0xd9, 0xee]); // fldz (dirty)
        if bits16 {
            code.push(0x66);
        }
        code.extend_from_slice(&[0xdd, 0x21]); // frstor [ecx]
        // 3. fstp qword [ebx] to observe restored ST(0) in memory too
        code.extend_from_slice(&[0xdd, 0x1b]); // fstp qword [ebx]

        c.code = code;
        SdmCase {
            case: c,
            family: "x87-env",
            check_x87: true,
        }
    }

    pub fn case(&mut self) -> SdmCase {
        let fam = match self.set.as_str() {
            "all" => match self.rng.random_range(0..100) {
                0..22 => "stack",
                22..34 => "incdec",
                34..50 => "bcd",
                50..64 => "wrap",
                64..76 => "control",
                76..90 => "atomic-str",
                _ => "x87-env",
            },
            s => s,
        };
        match fam {
            "stack" => self.gen_stack(),
            "incdec" => self.gen_incdec(),
            "bcd" => self.gen_bcd(),
            "wrap" => self.gen_wrap(),
            "control" => self.gen_control(),
            "atomic-str" => self.gen_atomic_str(),
            _ => self.gen_x87_env(),
        }
    }
}

#[derive(Default)]
struct SdmCat {
    count: u64,
    example_hex: String,
    example_asm: String,
    example_diff: String,
    example_in: String,
}

/// Run Track 2 (`--mode x86-sdm`): 50,000 cases checking `SDM == Strict == Proven`.
#[allow(clippy::too_many_arguments)]
pub fn run_x86_sdm(
    n: u64,
    start: u64,
    seed: u64,
    set: &str,
    features: Features,
    max_insts: usize,
    out: &Path,
) -> Result<u64, String> {
    let mut flt_strict = ArmorX86::new(
        STRICT_GUEST_BASE,
        STRICT_HOST_STACK,
        SDM_MEM_BASE,
        SDM_MEM_LEN,
        features,
        Policy::Strict,
        max_insts,
    )?;
    let mut flt_proven = ArmorX86::new(
        PROVEN_GUEST_BASE,
        PROVEN_HOST_STACK,
        SDM_MEM_BASE,
        SDM_MEM_LEN,
        features,
        Policy::Proven,
        max_insts,
    )?;
    let mut generator = SdmGenerator::new(seed, set)?;
    let started = Instant::now();
    let mut agree = 0u64;
    let mut sdm_disagree = 0u64;
    let mut proven_disagree = 0u64;
    let mut by_family: BTreeMap<&'static str, (u64, u64)> = BTreeMap::new();
    let mut by_outcome: BTreeMap<String, u64> = BTreeMap::new();
    let mut cats: BTreeMap<String, SdmCat> = BTreeMap::new();

    for i in start..start + n {
        generator.reseed(seed, i);
        let sc = generator.case();
        let o_sdm = eval_sdm(&sc.case);
        let o_strict = flt_strict.run(&sc.case);
        let o_proven = flt_proven.run(&sc.case);

        let d_proven = compare_x86(
            &sc.case.code,
            sc.case.code_base,
            &o_strict,
            &o_proven,
            sc.check_x87,
            true,
        );
        let d_sdm = compare_x86(
            &sc.case.code,
            sc.case.code_base,
            &o_sdm,
            &o_strict,
            sc.check_x87,
            false,
        );

        let fam = by_family.entry(sc.family).or_default();
        fam.0 += 1;

        if d_proven.is_empty() && d_sdm.is_empty() {
            agree += 1;
            fam.1 += 1;
            let k = match &o_sdm {
                Ok(_) => "state".into(),
                Err(f) => format!("fault {:?}", f.kind),
            };
            *by_outcome.entry(k).or_default() += 1;
        } else {
            if !d_proven.is_empty() {
                proven_disagree += 1;
                let key = format!(
                    "proven-vs-strict [{}] {}",
                    sc.family,
                    d_proven[0].split(' ').next().unwrap_or("diff")
                );
                let e = cats.entry(key).or_default();
                e.count += 1;
                if e.count == 1 {
                    e.example_hex = sc.case.code.iter().map(|b| format!("{b:02x}")).collect();
                    e.example_asm = disasm32(&sc.case.code);
                    e.example_diff = d_proven.join("; ");
                    e.example_in = format!(
                        "seed={seed} idx={i} gpr={:08x?} eflags={:#x} fs={:#x}",
                        sc.case.gpr, sc.case.eflags, sc.case.fs_base
                    );
                }
            }
            if !d_sdm.is_empty() {
                sdm_disagree += 1;
                let key = format!(
                    "sdm-vs-armor [{}] {}",
                    sc.family,
                    d_sdm[0].split(' ').next().unwrap_or("diff")
                );
                let e = cats.entry(key).or_default();
                e.count += 1;
                if e.count == 1 {
                    e.example_hex = sc.case.code.iter().map(|b| format!("{b:02x}")).collect();
                    e.example_asm = disasm32(&sc.case.code);
                    e.example_diff = d_sdm.join("; ");
                    e.example_in = format!(
                        "seed={seed} idx={i} gpr={:08x?} eflags={:#x} fs={:#x}",
                        sc.case.gpr, sc.case.eflags, sc.case.fs_base
                    );
                }
            }
        }
        let done = i - start + 1;
        if done.is_multiple_of(5000) || done == n {
            let (eg, esp, en) = flt_proven.ebp_guard_stats();
            eprintln!(
                "x86-sdm ({set}): {done}/{n} cases, {agree} agree, sdm_diff={sdm_disagree}, proven_diff={proven_disagree}, ebp_guarded={eg} ebp_sp={esp} ebp_trap={en}, {:.1}s",
                started.elapsed().as_secs_f64()
            );
        }
    }

    let secs = started.elapsed().as_secs_f64();
    let total_bad = sdm_disagree + proven_disagree;
    let mut report = format!(
        "# difffuzz x86-sdm (Strict + Proven), seed {seed}, set {set}, {n} cases\n\n\
         | Metric | Value |\n|---|---:|\n\
         | Cases | {n} |\n\
         | Agree (SDM == Strict == Proven) | {agree} ({:.2} %) |\n\
         | SDM vs Armor Strict mismatches | {sdm_disagree} |\n\
         | Policy::Proven vs Policy::Strict mismatches | {proven_disagree} |\n\
         | Wall time | {secs:.1} s |\n",
        100.0 * agree as f64 / n.max(1) as f64,
    );
    for (k, v) in &by_outcome {
        report += &format!("| Agree ({k}) | {v} |\n");
    }
    report += "\n## By family\n\n| Family | Cases | Agree |\n|---|---:|---:|\n";
    for (fam, (tot, ok)) in &by_family {
        report += &format!("| `{fam}` | {tot} | {ok} |\n");
    }
    if !cats.is_empty() {
        report += "\n## Disagreements\n\n| Category | Cases | Bytes | Disasm | Diff | Input |\n|---|---:|---|---|---|---|\n";
        for (k, c) in &cats {
            report += &format!(
                "| `{k}` | {} | `{}` | `{}` | {} | `{}` |\n",
                c.count, c.example_hex, c.example_asm, c.example_diff, c.example_in
            );
        }
    }
    println!("{report}");
    std::fs::create_dir_all(out).map_err(|e| e.to_string())?;
    std::fs::write(
        out.join(format!("summary-x86-sdm-{set}-seed{seed}.md")),
        &report,
    )
    .map_err(|e| e.to_string())?;
    Ok(total_bad)
}

/// `--fault-at-each` for 32-bit memory/stack/x87/legacy ops on `ArmorX86` (Strict + Proven)!
#[allow(clippy::too_many_arguments)]
pub fn run_x86_sdm_faults(
    n: u64,
    start: u64,
    seed: u64,
    set: &str,
    features: Features,
    max_insts: usize,
    out: &Path,
) -> Result<u64, String> {
    let mut flt_strict = ArmorX86::new(
        STRICT_GUEST_BASE,
        STRICT_HOST_STACK,
        SDM_MEM_BASE,
        SDM_MEM_LEN,
        features,
        Policy::Strict,
        max_insts,
    )?;
    let mut flt_proven = ArmorX86::new(
        PROVEN_GUEST_BASE,
        PROVEN_HOST_STACK,
        SDM_MEM_BASE,
        SDM_MEM_LEN,
        features,
        Policy::Proven,
        max_insts,
    )?;
    let mut generator = SdmGenerator::new(seed, set)?;
    let started = Instant::now();
    let mut cases = 0u64;
    let mut exact = 0u64;
    let mut early = 0u64;
    let mut bad = 0u64;
    let mut by_fault: BTreeMap<&'static str, u64> = BTreeMap::new();
    let mut cats: BTreeMap<String, SdmCat> = BTreeMap::new();

    // 13 distinct 32-bit faulting epilogues appended after each straight-line prefix.
    let fault_ops: [(&'static str, Vec<u8>, FaultKind, bool); 13] = [
        // 0: mov eax, [0x20000]
        (
            "mov-load-pf",
            vec![0xa1, 0x00, 0x00, 0x02, 0x00],
            FaultKind::Access,
            false,
        ),
        // 1: mov [0x20000], eax
        (
            "mov-store-pf",
            vec![0xa3, 0x00, 0x00, 0x02, 0x00],
            FaultKind::Access,
            false,
        ),
        // 2: push dword [0x20000]
        (
            "push-mem-pf",
            vec![0xff, 0x35, 0x00, 0x00, 0x02, 0x00],
            FaultKind::Access,
            false,
        ),
        // 3: pop dword [0x20000]
        (
            "pop-mem-pf",
            vec![0x8f, 0x05, 0x00, 0x00, 0x02, 0x00],
            FaultKind::Access,
            false,
        ),
        // 4: add dword [0x20000], eax
        (
            "add-rmw-pf",
            vec![0x01, 0x05, 0x00, 0x00, 0x02, 0x00],
            FaultKind::Access,
            false,
        ),
        // 5: lock xadd dword [0x20000], eax
        (
            "lock-xadd-pf",
            vec![0xf0, 0x0f, 0xc1, 0x05, 0x00, 0x00, 0x02, 0x00],
            FaultKind::Access,
            false,
        ),
        // 6: lock cmpxchg8b [0x20000]
        (
            "cmpxchg8b-pf",
            vec![0xf0, 0x0f, 0xc7, 0x0d, 0x00, 0x00, 0x02, 0x00],
            FaultKind::Access,
            false,
        ),
        // 7: fnsave [0x10000 - 40] (straddles into unmapped page!)
        (
            "fnsave-straddle-pf",
            vec![0xdd, 0x35, 0xd8, 0xff, 0x00, 0x00],
            FaultKind::Access,
            true,
        ),
        // 8: frstor [0x10000 - 40] (straddles into unmapped page!)
        (
            "frstor-straddle-pf",
            vec![0xdd, 0x25, 0xd8, 0xff, 0x00, 0x00],
            FaultKind::Access,
            true,
        ),
        // 9: aam 0 (#DE at aam)
        ("aam0-de", vec![0xd4, 0x00], FaultKind::Divide, false),
        // 10: mov esp, 0; push eax (ESP wraps to 0xFFFF_FFFC unmapped!)
        (
            "push-esp0-wrap-pf",
            vec![0xbc, 0x00, 0x00, 0x00, 0x00, 0x50],
            FaultKind::Access,
            false,
        ),
        // 11: mov esp, 0x10000; pop eax (unmapped stack pop!)
        (
            "pop-esp-unmapped-pf",
            vec![0xbc, 0x00, 0x00, 0x01, 0x00, 0x58],
            FaultKind::Access,
            false,
        ),
        // 12: mov ecx, 0; div ecx (#DE at div!)
        (
            "div0-de",
            vec![0xb9, 0x00, 0x00, 0x00, 0x00, 0xf7, 0xf1],
            FaultKind::Divide,
            false,
        ),
    ];

    for i in start..start + n {
        generator.reseed(seed, i);
        let sc = generator.case();
        // Skip control-flow cases with jumps/calls when slicing arbitrary instruction prefixes.
        if sc.family == "control" {
            continue;
        }
        // Collect instruction end byte offsets.
        let mut boundaries = vec![0usize];
        let mut dec = Decoder::with_ip(
            32,
            &sc.case.code,
            u64::from(X86_CODE_BASE),
            DecoderOptions::NONE,
        );
        while dec.can_decode() {
            let ins = dec.decode();
            if ins.is_invalid() {
                break;
            }
            boundaries.push((ins.next_ip() - u64::from(X86_CODE_BASE)) as usize);
        }
        for (j, &end_off) in boundaries.iter().enumerate() {
            let fidx = ((i.wrapping_mul(31) + j as u64) as usize) % fault_ops.len();
            let (fname, ref fbytes, fkind, is_x87) = fault_ops[fidx];
            // For two-instruction fault setups (`mov reg, imm; faulting_op`), the setup is part of the prefix.
            let pre_extra: &[u8] = if matches!(
                fname,
                "push-esp0-wrap-pf" | "pop-esp-unmapped-pf" | "div0-de"
            ) {
                &fbytes[..5]
            } else {
                &[]
            };
            let mut prefix_code = sc.case.code[..end_off].to_vec();
            prefix_code.extend_from_slice(pre_extra);
            let mut full_code = sc.case.code[..end_off].to_vec();
            full_code.extend_from_slice(fbytes);

            let info = x86_flags::analyze_32(&prefix_code, u64::from(X86_CODE_BASE));
            if info.reads_undefined {
                continue;
            }
            let prefix_case = X86Case {
                code: prefix_code,
                ..sc.case.clone()
            };
            let full_case = X86Case {
                code: full_code,
                ..sc.case.clone()
            };
            let expect_eip = X86_CODE_BASE + prefix_case.code.len() as u32;
            let o_pre = eval_sdm(&prefix_case);
            let o_strict = flt_strict.run(&full_case);
            let o_proven = flt_proven.run(&full_case);
            cases += 1;

            let check_x87 = sc.check_x87 || is_x87;
            // First: Strict vs Proven must match identically on the faulting run!
            let d_sp = compare_x86(
                &full_case.code,
                full_case.code_base,
                &o_strict,
                &o_proven,
                check_x87,
                true,
            );
            let mut diffs = Vec::new();
            if !d_sp.is_empty() {
                diffs.push(format!("strict-vs-proven: {}", d_sp.join("; ")));
            }
            match o_pre {
                Ok(pre_state) => {
                    for (label, got) in [("strict", &o_strict), ("proven", &o_proven)] {
                        match got {
                            Err(f) if f.kind == fkind => {
                                if f.eip != Some(expect_eip) {
                                    diffs.push(format!(
                                        "{label} fault-eip {:?} vs {expect_eip:#x}",
                                        f.eip
                                    ));
                                } else if let Some(st) = &f.state {
                                    let mut sd = Vec::new();
                                    // Per Intel SDM Vol. 3A §6.15, multi-store `fnsave` straddling a
                                    // page boundary may partially write the mapped page `[0xffd8..0x10000)`
                                    // before faulting at `0x10000`, while architectural registers and
                                    // x87 state MUST remain intact!
                                    if fname == "fnsave-straddle-pf" {
                                        let mut pre_masked = pre_state.clone();
                                        let mut st_masked = st.as_ref().clone();
                                        pre_masked.mem[0xffd8..0x10000].fill(0);
                                        st_masked.mem[0xffd8..0x10000].fill(0);
                                        diff_x86_states(
                                            &pre_masked,
                                            &st_masked,
                                            info.undefined,
                                            check_x87,
                                            &mut sd,
                                        );
                                    } else {
                                        diff_x86_states(
                                            &pre_state,
                                            st,
                                            info.undefined,
                                            check_x87,
                                            &mut sd,
                                        );
                                    }
                                    if !sd.is_empty() {
                                        diffs.push(format!("{label} state: {}", sd.join("; ")));
                                    }
                                } else {
                                    diffs.push(format!("{label} missing exact fault state"));
                                }
                            }
                            other => {
                                diffs.push(format!(
                                    "{label} expected fault {fkind:?}, got {:?}",
                                    other.as_ref().err().map(|f| (f.kind, &f.detail))
                                ));
                            }
                        }
                    }
                    if diffs.is_empty() {
                        exact += 1;
                        *by_fault.entry(fname).or_default() += 1;
                    }
                }
                Err(pre_f) => {
                    early += 1;
                    for (label, got) in [("strict", &o_strict), ("proven", &o_proven)] {
                        match got {
                            Err(f) if f.kind == pre_f.kind && f.eip == pre_f.eip => {}
                            other => {
                                diffs.push(format!(
                                    "{label} early-fault mismatch: want ({:?}, {:?}), got {:?}",
                                    pre_f.kind,
                                    pre_f.eip,
                                    other.as_ref().err().map(|f| (f.kind, f.eip))
                                ));
                            }
                        }
                    }
                }
            }
            if !diffs.is_empty() {
                bad += 1;
                let key = format!("fault-at-each [{fname}]");
                let e = cats.entry(key).or_default();
                e.count += 1;
                if e.count == 1 {
                    e.example_hex = full_case.code.iter().map(|b| format!("{b:02x}")).collect();
                    e.example_asm = disasm32(&full_case.code);
                    e.example_diff = diffs.join(" | ");
                    e.example_in = format!(
                        "seed={seed} idx={i} boundary={j} gpr={:08x?} eflags={:#x}",
                        full_case.gpr, full_case.eflags
                    );
                }
            }
        }
    }

    let secs = started.elapsed().as_secs_f64();
    let mut report = format!(
        "# difffuzz x86-sdm --fault-at-each (Strict + Proven), seed {seed}, set {set}, {n} base cases\n\n\
         | Metric | Value |\n|---|---:|\n\
         | Fault boundary cases | {cases} |\n\
         | Exact (fault kind + EIP + full pre-fault state == SDM, Strict == Proven) | {exact} |\n\
         | Early prefix fault (kind + EIP matched) | {early} |\n\
         | Mismatches | {bad} |\n\
         | Wall time | {secs:.1} s |\n\n## Exact cases by faulting instruction\n\n| Fault op | Cases |\n|---|---:|\n",
    );
    for (k, v) in &by_fault {
        report += &format!("| `{k}` | {v} |\n");
    }
    if !cats.is_empty() {
        report += "\n## Mismatches\n\n| Category | Cases | Bytes | Disasm | Diff | Input |\n|---|---:|---|---|---|---|\n";
        for (k, c) in &cats {
            report += &format!(
                "| `{k}` | {} | `{}` | `{}` | {} | `{}` |\n",
                c.count, c.example_hex, c.example_asm, c.example_diff, c.example_in
            );
        }
    }
    println!("{report}");
    std::fs::create_dir_all(out).map_err(|e| e.to_string())?;
    std::fs::write(
        out.join(format!("summary-x86-sdm-faults-{set}-seed{seed}.md")),
        &report,
    )
    .map_err(|e| e.to_string())?;
    Ok(bad)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn f80_round_trip_matches_ieee754() {
        for v in [
            0.0f64,
            -0.0,
            1.0,
            -1.0,
            core::f64::consts::PI,
            -42.625,
            1e-308,
            1e308,
            f64::INFINITY,
            f64::NEG_INFINITY,
        ] {
            let b = v.to_bits();
            let (sig, se) = sdm_f64_to_f80(b);
            let back = sdm_f80_to_f64(sig, se);
            assert_eq!(back, b, "roundtrip failed for {v}");
        }
    }

    #[test]
    fn x86_sdm_smoke_matches_strict_and_proven_across_families() {
        let _g = crate::x86_exec::TEST_LOCK
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let mut flt_strict = ArmorX86::new(
            0x96_0000_0000,
            0x97_0000_0000,
            SDM_MEM_BASE,
            SDM_MEM_LEN,
            Features::MODERN,
            Policy::Strict,
            0,
        )
        .unwrap();
        let mut flt_proven = ArmorX86::new(
            0x98_0000_0000,
            0x99_0000_0000,
            SDM_MEM_BASE,
            SDM_MEM_LEN,
            Features::MODERN,
            Policy::Proven,
            0,
        )
        .unwrap();
        for set in ["stack", "incdec", "bcd", "wrap", "control", "atomic-str"] {
            let mut g = SdmGenerator::new(77, set).unwrap();
            for i in 0..30 {
                g.reseed(77, i);
                let sc = g.case();
                let os = eval_sdm(&sc.case);
                let o1 = flt_strict.run(&sc.case);
                let o2 = flt_proven.run(&sc.case);
                let dp = compare_x86(
                    &sc.case.code,
                    sc.case.code_base,
                    &o1,
                    &o2,
                    sc.check_x87,
                    true,
                );
                assert!(
                    dp.is_empty(),
                    "Proven!=Strict set={set} i={i} asm=`{}` bytes={:02x?} diffs={dp:?}",
                    disasm32(&sc.case.code),
                    sc.case.code
                );
                let ds = compare_x86(
                    &sc.case.code,
                    sc.case.code_base,
                    &os,
                    &o1,
                    sc.check_x87,
                    false,
                );
                assert!(
                    ds.is_empty(),
                    "SDM!=Armor set={set} i={i} asm=`{}` bytes={:02x?} diffs={ds:?}",
                    disasm32(&sc.case.code),
                    sc.case.code
                );
            }
        }
        // x87-env: Strict == Proven on all 30 cases (the SDM model's FTW Zero/Special classes are a known gap).
        let mut g = SdmGenerator::new(77, "x87-env").unwrap();
        for i in 0..30 {
            g.reseed(77, i);
            let sc = g.case();
            let o1 = flt_strict.run(&sc.case);
            let o2 = flt_proven.run(&sc.case);
            let dp = compare_x86(&sc.case.code, sc.case.code_base, &o1, &o2, true, true);
            assert!(dp.is_empty(), "x87-env Proven!=Strict i={i} diffs={dp:?}");
        }
        // Non-zero finite x87-env round-trip matches SDM bit-for-bit (FCW/FSW/FTW/ST/mem)!
        let mut c = X86Case {
            code: vec![
                0xd9, 0x2e, // fldcw [esi]
                0xd9, 0xe8, // fld1
                0xd9, 0xeb, // fldpi
                0xd9, 0x37, // fnstenv [edi] (28B)
                0xd9, 0x6e, 0x04, // fldcw [esi+4]
                0xd9, 0x27, // fldenv [edi]
                0xdd, 0x31, // fnsave [ecx] (108B)
                0xdd, 0x21, // frstor [ecx]
                0xdd, 0x1b, // fstp qword [ebx]
            ],
            code_base: X86_CODE_BASE,
            gpr: [0, 0x2200, 0, 0x2400, 0x8ff4, 0, 0x2080, 0x2100],
            eflags: 0x202,
            xmm: [0; 8],
            mxcsr: 0x1f80,
            fs_base: 0xc000,
            mem_base: SDM_MEM_BASE,
            mem: vec![0; SDM_MEM_LEN],
        };
        c.mem[0x2080..0x2082].copy_from_slice(&0x0240u16.to_le_bytes());
        c.mem[0x2084..0x2086].copy_from_slice(&0x0f7fu16.to_le_bytes());
        let os = eval_sdm(&c);
        let o1 = flt_strict.run(&c);
        let o2 = flt_proven.run(&c);
        assert!(compare_x86(&c.code, c.code_base, &os, &o1, true, true).is_empty());
        assert!(compare_x86(&c.code, c.code_base, &o1, &o2, true, true).is_empty());
    }

    #[test]
    fn x86_sdm_fault_at_each_smoke() {
        let _g = crate::x86_exec::TEST_LOCK
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let dir = std::env::temp_dir().join("armor-difffuzz-x86-faults-test");
        let bad = run_x86_sdm_faults(40, 0, 20261211, "stack", Features::MODERN, 0, &dir).unwrap();
        assert_eq!(bad, 0, "expected 0 fault-at-each mismatches on stack set");
    }
}
