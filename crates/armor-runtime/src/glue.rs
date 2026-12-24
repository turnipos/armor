//! Glue between the dispatcher and translated code, built with the core's
//! encoder.
//!
//! - `enter` saves the host's callee-saved registers, loads the guest state
//!   into its ARM64EC homes and jumps to `state.entry`.
//! - `exit` (x16 = next rip, x17 = patchable site or 0): a direct exit goes
//!   to the dispatcher (which links it); an indirect one pays fuel and
//!   probes the thread's L1 inline (§3.2), jumping straight to the target's
//!   poll entry on a hit. Only flag-free instructions run before the save:
//!   NZCV holds guest flags.
//! - `trap` (x16 = rip, x17 = reason) and `poll` (x16 = rip) save and return.
//! - Entry sets FPCR from MXCSR and clears FPSR; the save path folds FPSR
//!   back into MXCSR and restores the host's FPCR/FPSR.
//! - [`prologue_for`]: the bytes in front of every region (`poll_entry:
//!   ldr x16, [x28, poll]; cbnz`, then `fp_entry` when the region uses FP;
//!   40 bytes, 24 without FP); their slow path, which leaves through `poll`,
//!   is a [`slow_stub`] in the region's cold part.

use crate::rt::{
    OFF_FP_ARMED, OFF_X87_ARMED, W_GLUE_POLL, W_IN_SIM, W_ISB_SEQ, W_L1, W_POLL, W_RAS_EPOCH,
    W_RAS_SP, W_XPWL, off,
};
use crate::thread::L1_SET_MASK_BYTES;
use alloc::vec::Vec;
use armor_core::Error;
use armor_core::backend::a64::{
    AddOp, AluOp, Asm, Barrier, BfOp, FpReg, Inst, LogOp, MSz, MovOp, PReg, Shift, Sz, Un1, mov_imm,
};
use armor_core::backend::{FS_BASE_REG, HOMES, RAS_SP_REG, SCRATCH0, SCRATCH1, STATE, fpenv};
use armor_core::state;

/// Glue code and entry offsets.
#[derive(Clone, Debug)]
pub struct Built {
    pub code: Vec<u8>,
    enter: u32,
    exit: u32,
    indirect_exit: u32,
    l2_probe: u32,
    trap: u32,
    poll: u32,
    ras_push: u32,
    noop_ret: u32,
    call: u32,
    ret: u32,
    arm_fp: u32,
    arm_x87: u32,
}

/// Glue placed at a host address.
#[derive(Clone, Copy, Debug)]
pub struct Glue {
    pub enter: u64,
    pub exit: u64,
    pub indirect_exit: u64,
    pub l2_probe: u64,
    pub trap: u64,
    pub poll: u64,
    pub ras_push: u64,
    pub noop_ret: u64,
    pub call: u64,
    pub ret: u64,
    pub arm_fp: u64,
    pub arm_x87: u64,
    pub len: usize,
}

impl Built {
    pub fn at(&self, base: u64) -> Glue {
        Glue {
            enter: base + self.enter as u64,
            exit: base + self.exit as u64,
            indirect_exit: base + self.indirect_exit as u64,
            l2_probe: base + self.l2_probe as u64,
            trap: base + self.trap as u64,
            poll: base + self.poll as u64,
            ras_push: base + self.ras_push as u64,
            noop_ret: base + self.noop_ret as u64,
            call: base + self.call as u64,
            ret: base + self.ret as u64,
            arm_fp: base + self.arm_fp as u64,
            arm_x87: base + self.arm_x87 as u64,
            len: (self.code.len() + 63) & !63,
        }
    }
}

/// Bytes of [`prologue_for`] for a region that uses FP: `b slow` at 0,
/// `arm_fp_stub` at 8, `poll_entry` at 12, `fp_entry` at 32, `entry` at 40
/// (8 mod 16 after the 16-byte header).
pub const PROLOGUE: usize = 40;
pub const ARM_FP_STUB: usize = 8;
pub const POLL_ENTRY: usize = 12;
pub const FP_ENTRY: usize = 32;
/// Bytes of [`prologue_for`] for a region without FP: `b slow` at 0,
/// `poll_entry` at 4, `entry` at 24 (still 8 mod 16 after the header). No
/// `arm_fp_stub` or `fp_entry`: nothing enters it to arm FPCR.
pub const COMPACT_PROLOGUE: usize = 24;
/// `entry - poll_entry` in either prologue when the host polls `W_XPWL`.
pub const POLL_BACK: [usize; 2] = [COMPACT_PROLOGUE - 4, PROLOGUE - POLL_ENTRY];
/// `entry - poll_entry` when the host has no cross-process work list
/// (`Host::has_xpwl == false`), skipping the 3 dead `W_XPWL` instructions.
pub const POLL_BACK_NO_XPWL: [usize; 2] = [COMPACT_PROLOGUE - 16, PROLOGUE - 24];

/// `entry - poll_entry` for a region prologue.
pub const fn poll_back(uses_fp: bool, has_xpwl: bool) -> usize {
    if has_xpwl {
        POLL_BACK[uses_fp as usize]
    } else {
        POLL_BACK_NO_XPWL[uses_fp as usize]
    }
}

/// Prologue bytes in front of a region's entry (see [`prologue_for`]).
pub const fn prologue_len(uses_fp: bool) -> usize {
    if uses_fp { PROLOGUE } else { COMPACT_PROLOGUE }
}

/// Whether the prologue whose last word (at `entry - 4`) is `last` is the
/// FP one: it ends `cbz w16` (`fp_entry`), the compact one `cbnz x16`
/// (`poll_entry`). Only the 64-bit `sf` bit is needed to tell them apart.
pub const fn prologue_uses_fp(last: u32) -> bool {
    last >> 31 == 0
}

/// A region's prologue, [`prologue_len`] bytes of [`Prologue::bytes`].
#[derive(Clone, Copy, Debug)]
pub struct Prologue {
    buf: [u8; PROLOGUE],
    len: usize,
}

impl Prologue {
    pub fn bytes(&self) -> &[u8] {
        &self.buf[..self.len]
    }
}
/// Bytes of a region's [`slow_stub`].
pub const SLOW_STUB: usize = 24;

pub const FRAME_BYTES: usize = 176;
const FRAME: i16 = FRAME_BYTES as i16;
/// Host FPCR and FPSR, restored on exit.
const HOST_FP: i16 = 160;

fn x(n: u8) -> PReg {
    PReg::x(n)
}

fn ldr(rt: PReg, rn: PReg, off: u32) -> Inst<PReg> {
    Inst::Ld {
        sz: MSz::X,
        rt,
        rn,
        off: off as i32,
        acq: false,
    }
}

fn ldr32(rt: PReg, rn: PReg, off: u32) -> Inst<PReg> {
    Inst::Ld {
        sz: MSz::W,
        rt,
        rn,
        off: off as i32,
        acq: false,
    }
}

fn ldr16(rt: PReg, rn: PReg, off: u32) -> Inst<PReg> {
    Inst::Ld {
        sz: MSz::H,
        rt,
        rn,
        off: off as i32,
        acq: false,
    }
}

fn ldr8(rt: PReg, rn: PReg, off: u32) -> Inst<PReg> {
    Inst::Ld {
        sz: MSz::B,
        rt,
        rn,
        off: off as i32,
        acq: false,
    }
}

fn str16(rt: PReg, rn: PReg, off: u32) -> Inst<PReg> {
    Inst::St {
        sz: MSz::H,
        rt,
        rn,
        off: off as i32,
        rel: false,
    }
}

fn str(rt: PReg, rn: PReg, off: u32) -> Inst<PReg> {
    Inst::St {
        sz: MSz::X,
        rt,
        rn,
        off: off as i32,
        rel: false,
    }
}

fn str32(rt: PReg, rn: PReg, off: u32) -> Inst<PReg> {
    Inst::St {
        sz: MSz::W,
        rt,
        rn,
        off: off as i32,
        rel: false,
    }
}

fn mov_sp(rd: PReg, rn: PReg) -> Inst<PReg> {
    Inst::AddImm {
        op: AddOp::Add,
        sz: Sz::X,
        rd,
        rn,
        imm12: 0,
        lsl12: false,
    }
}

/// `d8..d15` to (`store`) or from `CpuState.x87_st[0..8]`, through `x9`.
fn x87_homes_io(a: &mut Asm, store: bool) {
    a.push(Inst::AddImm {
        op: AddOp::Add,
        sz: Sz::X,
        rd: x(9),
        rn: STATE,
        imm12: state::X87_ST as u16,
        lsl12: false,
    });
    for k in 0..4u8 {
        let (d1, d2, rn, off) = (8 + 2 * k, 9 + 2 * k, x(9), 16 * k as i16);
        a.push(if store {
            Inst::StpD { d1, d2, rn, off }
        } else {
            Inst::LdpD { d1, d2, rn, off }
        });
    }
}

/// Push `{x15 ^ (ras_epoch << 48), host}` onto the pinned guard-page RAS stack
/// (`x23 = RAS_SP_REG`, `stp ..., [x23], #16`). 3 instructions, flag-free.
fn ras_push_entry(a: &mut Asm, host: PReg) {
    a.push(ldr(x(9), STATE, off(W_RAS_EPOCH)));
    a.push(Inst::Alu {
        op: AluOp::Eor,
        sz: Sz::X,
        rd: x(9),
        rn: x(15),
        rm: x(9),
        shift: Shift::Lsl,
        amt: 48,
    });
    a.push(Inst::StpXPost {
        rt: x(9),
        rt2: host,
        rn: RAS_SP_REG,
        off: 16,
    });
}

fn movz0(rd: PReg) -> Inst<PReg> {
    Inst::MovWide {
        op: MovOp::Z,
        sz: Sz::X,
        rd,
        imm16: 0,
        hw: 0,
    }
}

pub fn build() -> Result<Built, Error> {
    build_opts(true, true)
}

pub fn build_for(afp: bool) -> Result<Built, Error> {
    build_opts(afp, true)
}

pub fn build_opts(afp: bool, check_fuel: bool) -> Result<Built, Error> {
    build_full(afp, check_fuel, false, 0, true, true, true)
}

/// [`build_opts`] for a [`armor_core::Mode`]: `x87_homes` ([`armor_core::Mode::X86`])
/// keeps x87 slot `p` (`CpuState.x87_st[p]`) in `d(8 + p)` and pins `x20`
/// (`FS_BASE_REG`) to `CpuState.seg_base[0]` while translated code runs, instead
/// of XMM8–15 / R8–R15 (which that mode lacks). When `shared_lookup` is non-zero
/// (`&Cache.shared`), `l2_probe` probes L2 and fills the 2-way L1 inline in
/// assembly before falling back to Rust (`lrcpc`: use `ldapr` instead of `ldar`).
#[inline(never)]
#[allow(clippy::too_many_arguments)]
pub fn build_full(
    afp: bool,
    check_fuel: bool,
    x87_homes: bool,
    shared_lookup: u64,
    has_xpwl: bool,
    live_fpsr: bool,
    lrcpc: bool,
) -> Result<Built, Error> {
    let mut a = Asm::new();
    // XMM homes the glue loads and saves.
    let xmms: u8 = if x87_homes { 8 } else { 16 };
    let sp = PReg::SP;
    let lr = PReg::LR;
    let gpr = |i: usize| state::GPR + 8 * i as u32;
    // enter(state: x0)
    let enter = a.offset();
    a.push(Inst::AddImm {
        op: AddOp::Sub,
        sz: Sz::X,
        rd: sp,
        rn: sp,
        imm12: FRAME as u16,
        lsl12: false,
    });
    for (k, r) in [19u8, 21, 23, 25, 27, 29].iter().enumerate() {
        a.push(Inst::StpX {
            rt: x(*r),
            rt2: x(r + 1),
            rn: sp,
            off: 16 * k as i16,
        });
    }
    for (k, d) in [8u8, 10, 12, 14].iter().enumerate() {
        a.push(Inst::StpD {
            d1: *d,
            d2: d + 1,
            rn: sp,
            off: 96 + 16 * k as i16,
        });
    }
    a.push(mov_sp(STATE, x(0)));
    // Lazy FPCR/FPSR switch (spec §5b): only arm FPCR/FPSR when entering an
    // FP-using region (`OFF_FP_ARMED != 0`), and skip serializing `msr` writes
    // whenever hardware FPCR/FPSR already match. Bit 8 (`OFF_X87_ARMED != 0`)
    // arms x87 FPCR (`AH` only, no `NEP`, `FTZ=0`, `DAZ=0`, `x87_fcw.RC`) and
    // isolates hardware FPSR across contiguous pure-x87 regions.
    let skip_fp_enter = a.label();
    let enter_x87 = a.label();
    let apply_fpcr_enter = a.label();
    let skip_fpcr_enter = a.label();
    a.push(Inst::StpX {
        rt: PReg::ZR,
        rt2: PReg::ZR,
        rn: sp,
        off: HOST_FP,
    });
    a.push(ldr32(x(14), STATE, OFF_FP_ARMED));
    a.push(Inst::Cbz {
        nz: false,
        sz: Sz::W,
        rt: x(14),
        target: skip_fp_enter,
    });
    a.push(Inst::MrsFp {
        reg: FpReg::Fpcr,
        rd: x(9),
    });
    // Host FPCR first; host FPSR is read and saved only in lazy/x87 mode below
    // (live-FPSR SSE mode never restores it, so skip the `mrs` there).
    a.push(str(x(9), sp, HOST_FP as u32));
    a.push(Inst::LogImm {
        op: LogOp::And,
        sz: Sz::W,
        rd: x(13),
        rn: x(14),
        imm: 0x100,
    });
    a.push(Inst::Cbz {
        nz: true,
        sz: Sz::W,
        rt: x(13),
        target: enter_x87,
    });
    a.push(ldr32(x(11), STATE, state::MXCSR));
    fpenv::emit_fpcr_for(x(11), x(12), x(13), afp)
        .into_iter()
        .for_each(|i| a.push(i));
    a.push(Inst::B(apply_fpcr_enter));
    a.bind(enter_x87);
    a.push(Inst::MovWide {
        op: MovOp::Z,
        sz: Sz::W,
        rd: x(12),
        imm16: if afp { fpenv::AH as u16 } else { 0 },
        hw: 0,
    });
    a.push(ldr16(x(11), STATE, state::X87_FCW));
    a.push(Inst::Unary {
        op: Un1::Rbit,
        sz: Sz::W,
        rd: x(11),
        rn: x(11),
    });
    a.push(Inst::Bitfield {
        op: BfOp::Ubfm,
        sz: Sz::W,
        rd: x(11),
        rn: x(11),
        immr: 20,
        imms: 21,
    });
    a.push(Inst::Alu {
        op: AluOp::Orr,
        sz: Sz::W,
        rd: x(12),
        rn: x(12),
        rm: x(11),
        shift: Shift::Lsl,
        amt: 22,
    });
    a.bind(apply_fpcr_enter);
    a.push(Inst::Alu {
        op: AluOp::Eor,
        sz: Sz::X,
        rd: x(13),
        rn: x(12),
        rm: x(9),
        shift: Shift::Lsl,
        amt: 0,
    });
    a.push(Inst::Cbz {
        nz: false,
        sz: Sz::X,
        rt: x(13),
        target: skip_fpcr_enter,
    });
    a.push(Inst::MsrFp {
        reg: FpReg::Fpcr,
        rn: x(12),
    });
    a.bind(skip_fpcr_enter);
    // Live-FPSR mode (`OFF_FP_ARMED == 2`, bit 1 set): hardware FPSR already
    // belongs to this guest thread and stays live across x64 <-> EC crossings.
    a.push(Inst::LogImm {
        op: LogOp::And,
        sz: Sz::W,
        rd: x(13),
        rn: x(14),
        imm: 2,
    });
    a.push(Inst::Cbz {
        nz: true,
        sz: Sz::W,
        rt: x(13),
        target: skip_fp_enter,
    });
    a.push(Inst::MrsFp {
        reg: FpReg::Fpsr,
        rd: x(10),
    });
    a.push(str(x(10), sp, HOST_FP as u32 + 8));
    a.push(Inst::Cbz {
        nz: false,
        sz: Sz::X,
        rt: x(10),
        target: skip_fp_enter,
    });
    a.push(Inst::MsrFp {
        reg: FpReg::Fpsr,
        rn: PReg::ZR,
    });
    a.bind(skip_fp_enter);
    a.push(mov_sp(SCRATCH0, sp));
    a.push(str(SCRATCH0, STATE, state::HOST_SP));
    a.push(ldr(SCRATCH0, STATE, state::NZCV));
    a.push(Inst::MsrNzcv { rn: SCRATCH0 });
    for k in 0..8usize {
        if k == 2 {
            // Pair (4=RSP, 5=RBP) loaded right before `mov sp, SCRATCH0` below.
            continue;
        }
        if x87_homes {
            if matches!(k, 4 | 5 | 7) {
                // Dead R8..R11 / R14..R15 in 32-bit Mode::X86.
                continue;
            }
            if k == 6 {
                // Slot 12 = X86_ESP (`x19`); dead slot 13 (`x20`) holds pinned `FS_BASE`.
                a.push(ldr(HOMES[12], STATE, gpr(12)));
                a.push(ldr(FS_BASE_REG, STATE, state::SEG_BASE));
                continue;
            }
        }
        a.push(Inst::LdpX {
            rt: HOMES[2 * k],
            rt2: HOMES[2 * k + 1],
            rn: STATE,
            off: gpr(2 * k) as i16,
        });
    }
    for k in 0..(xmms / 2) {
        a.push(Inst::LdpQ {
            rt: PReg::v(2 * k),
            rt2: PReg::v(2 * k + 1),
            rn: STATE,
            off: (state::XMM + 32 * k as u32) as i16,
        });
    }
    if x87_homes {
        x87_homes_io(&mut a, false);
    }
    a.push(Inst::LdpX {
        rt: SCRATCH0,
        rt2: HOMES[5],
        rn: STATE,
        off: gpr(4) as i16,
    });
    a.push(mov_sp(sp, SCRATCH0));
    a.push(ldr(RAS_SP_REG, STATE, off(W_RAS_SP)));
    a.push(ldr(SCRATCH0, STATE, state::ENTRY));
    a.push(Inst::Br(SCRATCH0));

    let save = a.label();
    let save_exit = a.label();
    let miss = a.label();
    let indirect_exit = a.label();
    let l1_probe = a.label();
    let l1_way1 = a.label();
    let l2_probe_after_fuel = a.label();
    // exit: x16 = next rip, x17 = patchable site (0 for indirect)
    let exit = a.offset();
    a.push(Inst::Cbz {
        nz: true,
        sz: Sz::X,
        rt: SCRATCH1,
        target: save_exit,
    });
    // Indirect: optionally pay one unit of fuel, then probe the 2-way L1.
    let indirect_exit_off = a.offset();
    a.bind(indirect_exit);
    if check_fuel {
        a.push(ldr(SCRATCH1, STATE, state::FUEL));
        a.push(Inst::Cbz {
            nz: false,
            sz: Sz::X,
            rt: SCRATCH1,
            target: miss,
        });
        a.push(Inst::AddImm {
            op: AddOp::Sub,
            sz: Sz::X,
            rd: SCRATCH1,
            rn: SCRATCH1,
            imm12: 1,
            lsl12: false,
        });
        a.push(str(SCRATCH1, STATE, state::FUEL));
    }
    a.bind(l1_probe);
    // 2-way set-associative `crc32cx` L1 probe; way-0 falls straight through to `br lr`.
    a.push(ldr(x(11), STATE, off(W_L1)));
    a.push(Inst::Crc32c {
        size: 3,
        rd: x(9),
        rn: PReg::ZR,
        rm: SCRATCH0,
    });
    a.push(Inst::LogImm {
        op: LogOp::And,
        sz: Sz::X,
        rd: x(9),
        rn: x(9),
        imm: L1_SET_MASK_BYTES,
    });
    a.push(Inst::Alu {
        op: AluOp::Add,
        sz: Sz::X,
        rd: x(11),
        rn: x(11),
        rm: x(9),
        shift: Shift::Lsl,
        amt: 0,
    });
    a.push(Inst::LdpX {
        rt: x(9),
        rt2: lr,
        rn: x(11),
        off: 0,
    });
    a.push(Inst::Alu {
        op: AluOp::Eor,
        sz: Sz::X,
        rd: x(9),
        rn: x(9),
        rm: SCRATCH0,
        shift: Shift::Lsl,
        amt: 0,
    });
    a.push(Inst::Cbz {
        nz: true,
        sz: Sz::X,
        rt: x(9),
        target: l1_way1,
    });
    a.push(Inst::Br(lr));
    a.bind(l1_way1);
    a.push(Inst::LdpX {
        rt: x(12),
        rt2: lr,
        rn: x(11),
        off: 16,
    });
    a.push(Inst::Alu {
        op: AluOp::Eor,
        sz: Sz::X,
        rd: x(12),
        rn: x(12),
        rm: SCRATCH0,
        shift: Shift::Lsl,
        amt: 0,
    });
    a.push(Inst::Cbz {
        nz: true,
        sz: Sz::X,
        rt: x(12),
        target: l2_probe_after_fuel,
    });
    a.push(Inst::Br(lr));

    // l2_probe: entered directly from polymorphic IC / inline-L1 misses (fuel
    // unpaid); `l2_probe_after_fuel` is reached from `l1_probe` above (fuel paid).
    // Preserves x16 (rip), x23 (RAS_SP), x28 (CpuState), all guest homes, and NZCV.
    let l2_probe_off = a.offset();
    if check_fuel {
        a.push(ldr(x(9), STATE, state::FUEL));
        a.push(Inst::Cbz {
            nz: false,
            sz: Sz::X,
            rt: x(9),
            target: miss,
        });
        a.push(Inst::AddImm {
            op: AddOp::Sub,
            sz: Sz::X,
            rd: x(9),
            rn: x(9),
            imm12: 1,
            lsl12: false,
        });
        a.push(str(x(9), STATE, state::FUEL));
    }
    a.bind(l2_probe_after_fuel);
    if shared_lookup != 0 {
        let l2_loop = a.label();
        let l2_match = a.label();
        let l2_fill_l1 = a.label();
        let l2_way1 = a.label();
        let l2_write_l1 = a.label();
        let l2_go = a.label();
        // Pending poll / flush / doorbell / xpwl -> bail to Rust dispatcher.
        a.push(ldr(x(9), STATE, off(W_POLL)));
        if has_xpwl {
            a.push(ldr(x(10), STATE, off(W_XPWL)));
            a.push(ldr32(x(10), x(10), 0));
            a.push(Inst::Alu {
                op: AluOp::Orr,
                sz: Sz::X,
                rd: x(9),
                rn: x(9),
                rm: x(10),
                shift: Shift::Lsl,
                amt: 0,
            });
        }
        a.push(Inst::Cbz {
            nz: true,
            sz: Sz::X,
            rt: x(9),
            target: miss,
        });
        // x7 = &Cache.shared (pinned Box<SharedLookup>)
        for inst in mov_imm(x(7), PReg::ZR, shared_lookup, Sz::X) {
            a.push(inst);
        }
        // s1 = shared.inval_seq (+8, Acquire BEFORE reading L2!)
        a.push(Inst::AddImm {
            op: AddOp::Add,
            sz: Sz::X,
            rd: x(9),
            rn: x(7),
            imm12: 8,
            lsl12: false,
        });
        a.push(Inst::LdAcq {
            sz: MSz::X,
            rt: x(6),
            rn: x(9),
            rcpc: lrcpc,
        });
        // table = shared.l2 (+0, Acquire); x12 = slots_ptr, x13 = mask
        a.push(Inst::LdAcq {
            sz: MSz::X,
            rt: x(11),
            rn: x(7),
            rcpc: lrcpc,
        });
        a.push(Inst::LdpX {
            rt: x(12),
            rt2: x(13),
            rn: x(11),
            off: 0,
        });
        // Single-instruction hash shared between L2 and L1 (`crc32cx w11, wzr, x16`).
        a.push(Inst::Crc32c {
            size: 3,
            rd: x(11),
            rn: PReg::ZR,
            rm: SCRATCH0,
        });
        // Save raw crc32cx in x17 for L1 set offset below.
        a.push(Inst::Alu {
            op: AluOp::Orr,
            sz: Sz::W,
            rd: SCRATCH1,
            rn: PReg::ZR,
            rm: x(11),
            shift: Shift::Lsl,
            amt: 0,
        });
        a.push(Inst::Alu {
            op: AluOp::And,
            sz: Sz::X,
            rd: x(11),
            rn: x(11),
            rm: x(13),
            shift: Shift::Lsl,
            amt: 0,
        });
        // Cap linear probe at 16 steps (long chains fall back cleanly to Rust).
        a.push(Inst::MovWide {
            op: MovOp::Z,
            sz: Sz::X,
            rd: x(10),
            imm16: 16,
            hw: 0,
        });
        a.bind(l2_loop);
        a.push(Inst::Alu {
            op: AluOp::Add,
            sz: Sz::X,
            rd: x(15),
            rn: x(12),
            rm: x(11),
            shift: Shift::Lsl,
            amt: 4,
        });
        a.push(Inst::LdAcq {
            sz: MSz::X,
            rt: x(14),
            rn: x(15),
            rcpc: lrcpc,
        });
        // EMPTY == u64::MAX -> x14 + 1 == 0
        a.push(Inst::AddImm {
            op: AddOp::Add,
            sz: Sz::X,
            rd: x(9),
            rn: x(14),
            imm12: 1,
            lsl12: false,
        });
        a.push(Inst::Cbz {
            nz: false,
            sz: Sz::X,
            rt: x(9),
            target: miss,
        });
        a.push(Inst::Alu {
            op: AluOp::Eor,
            sz: Sz::X,
            rd: x(9),
            rn: x(14),
            rm: SCRATCH0,
            shift: Shift::Lsl,
            amt: 0,
        });
        a.push(Inst::Cbz {
            nz: false,
            sz: Sz::X,
            rt: x(9),
            target: l2_match,
        });
        a.push(Inst::AddImm {
            op: AddOp::Add,
            sz: Sz::X,
            rd: x(11),
            rn: x(11),
            imm12: 1,
            lsl12: false,
        });
        a.push(Inst::Alu {
            op: AluOp::And,
            sz: Sz::X,
            rd: x(11),
            rn: x(11),
            rm: x(13),
            shift: Shift::Lsl,
            amt: 0,
        });
        a.push(Inst::AddImm {
            op: AddOp::Sub,
            sz: Sz::X,
            rd: x(10),
            rn: x(10),
            imm12: 1,
            lsl12: false,
        });
        a.push(Inst::Cbz {
            nz: true,
            sz: Sz::X,
            rt: x(10),
            target: l2_loop,
        });
        a.push(Inst::B(miss));
        a.bind(l2_match);
        // Load tagged s.host (+8, Acquire), then closing Acquire re-read of s.guest (ABA check).
        a.push(Inst::AddImm {
            op: AddOp::Add,
            sz: Sz::X,
            rd: x(9),
            rn: x(15),
            imm12: 8,
            lsl12: false,
        });
        a.push(Inst::LdAcq {
            sz: MSz::X,
            rt: lr,
            rn: x(9),
            rcpc: lrcpc,
        });
        a.push(Inst::LdAcq {
            sz: MSz::X,
            rt: x(14),
            rn: x(15),
            rcpc: lrcpc,
        });
        a.push(Inst::Alu {
            op: AluOp::Eor,
            sz: Sz::X,
            rd: x(14),
            rn: x(14),
            rm: SCRATCH0,
            shift: Shift::Lsl,
            amt: 0,
        });
        a.push(Inst::Cbz {
            nz: true,
            sz: Sz::X,
            rt: x(14),
            target: miss,
        });
        // Decode low 3-bit tag: 1 = Checked/slow -> bail; else l1_host = (lr & !7) - tag * 4.
        a.push(Inst::LogImm {
            op: LogOp::And,
            sz: Sz::X,
            rd: x(14),
            rn: lr,
            imm: 7,
        });
        a.push(Inst::LogImm {
            op: LogOp::Eor,
            sz: Sz::X,
            rd: x(9),
            rn: x(14),
            imm: 1,
        });
        a.push(Inst::Cbz {
            nz: false,
            sz: Sz::X,
            rt: x(9),
            target: miss,
        });
        a.push(Inst::LogImm {
            op: LogOp::And,
            sz: Sz::X,
            rd: lr,
            rn: lr,
            imm: !7u64,
        });
        a.push(Inst::Alu {
            op: AluOp::Sub,
            sz: Sz::X,
            rd: lr,
            rn: lr,
            rm: x(14),
            shift: Shift::Lsl,
            amt: 2,
        });
        // Reused-arena ISB rule (§3.6 step 6): skip when shared.has_reused (+24) == 0.
        a.push(ldr8(x(9), x(7), 24));
        a.push(Inst::Cbz {
            nz: false,
            sz: Sz::W,
            rt: x(9),
            target: l2_fill_l1,
        });
        a.push(Inst::AddImm {
            op: AddOp::Add,
            sz: Sz::X,
            rd: x(9),
            rn: x(7),
            imm12: 16,
            lsl12: false,
        });
        a.push(Inst::LdAcq {
            sz: MSz::X,
            rt: x(9),
            rn: x(9),
            rcpc: lrcpc,
        });
        a.push(ldr(x(10), STATE, off(W_ISB_SEQ)));
        a.push(Inst::Alu {
            op: AluOp::Eor,
            sz: Sz::X,
            rd: x(11),
            rn: x(9),
            rm: x(10),
            shift: Shift::Lsl,
            amt: 0,
        });
        a.push(Inst::Cbz {
            nz: false,
            sz: Sz::X,
            rt: x(11),
            target: l2_fill_l1,
        });
        a.push(Inst::Isb);
        a.push(Inst::AddImm {
            op: AddOp::Add,
            sz: Sz::X,
            rd: x(11),
            rn: STATE,
            imm12: off(W_ISB_SEQ) as u16,
            lsl12: false,
        });
        a.push(Inst::StRel {
            sz: MSz::X,
            rt: x(9),
            rn: x(11),
        });
        // Race-free 2-way L1 fill (no way0 -> way1 migration).
        a.bind(l2_fill_l1);
        a.push(ldr(x(11), STATE, off(W_L1)));
        a.push(Inst::LogImm {
            op: LogOp::And,
            sz: Sz::X,
            rd: SCRATCH1,
            rn: SCRATCH1,
            imm: L1_SET_MASK_BYTES,
        });
        a.push(Inst::Alu {
            op: AluOp::Add,
            sz: Sz::X,
            rd: x(11),
            rn: x(11),
            rm: SCRATCH1,
            shift: Shift::Lsl,
            amt: 0,
        });
        a.push(ldr(x(14), x(11), 0));
        a.push(Inst::AddImm {
            op: AddOp::Add,
            sz: Sz::X,
            rd: x(15),
            rn: x(14),
            imm12: 1,
            lsl12: false,
        });
        a.push(Inst::Cbz {
            nz: false,
            sz: Sz::X,
            rt: x(15),
            target: l2_write_l1,
        });
        a.push(Inst::Alu {
            op: AluOp::Eor,
            sz: Sz::X,
            rd: x(15),
            rn: x(14),
            rm: SCRATCH0,
            shift: Shift::Lsl,
            amt: 0,
        });
        a.push(Inst::Cbz {
            nz: false,
            sz: Sz::X,
            rt: x(15),
            target: l2_write_l1,
        });
        a.push(ldr(x(14), x(11), 16));
        a.push(Inst::AddImm {
            op: AddOp::Add,
            sz: Sz::X,
            rd: x(15),
            rn: x(14),
            imm12: 1,
            lsl12: false,
        });
        a.push(Inst::Cbz {
            nz: false,
            sz: Sz::X,
            rt: x(15),
            target: l2_way1,
        });
        a.push(Inst::Alu {
            op: AluOp::Eor,
            sz: Sz::X,
            rd: x(15),
            rn: x(14),
            rm: SCRATCH0,
            shift: Shift::Lsl,
            amt: 0,
        });
        a.push(Inst::Cbz {
            nz: false,
            sz: Sz::X,
            rt: x(15),
            target: l2_way1,
        });
        // Pseudo-random victim selection (`(host >> 6) & 1`) with no way migration.
        a.push(Inst::Tbz {
            nz: false,
            rt: lr,
            bit: 6,
            target: l2_write_l1,
        });
        a.bind(l2_way1);
        a.push(Inst::AddImm {
            op: AddOp::Add,
            sz: Sz::X,
            rd: x(11),
            rn: x(11),
            imm12: 16,
            lsl12: false,
        });
        a.bind(l2_write_l1);
        a.push(str(lr, x(11), 8));
        a.push(Inst::StRel {
            sz: MSz::X,
            rt: SCRATCH0,
            rn: x(11),
        });
        // Dekker barrier + inval_seq re-check (§3.2).
        a.push(Inst::Dmb(Barrier::Ish));
        a.push(Inst::AddImm {
            op: AddOp::Add,
            sz: Sz::X,
            rd: x(9),
            rn: x(7),
            imm12: 8,
            lsl12: false,
        });
        a.push(Inst::LdAcq {
            sz: MSz::X,
            rt: x(14),
            rn: x(9),
            rcpc: lrcpc,
        });
        a.push(Inst::Alu {
            op: AluOp::Eor,
            sz: Sz::X,
            rd: x(14),
            rn: x(14),
            rm: x(6),
            shift: Shift::Lsl,
            amt: 0,
        });
        a.push(Inst::Cbz {
            nz: false,
            sz: Sz::X,
            rt: x(14),
            target: l2_go,
        });
        a.push(Inst::MovWide {
            op: MovOp::N,
            sz: Sz::X,
            rd: x(14),
            imm16: 0,
            hw: 0,
        });
        a.push(Inst::StRel {
            sz: MSz::X,
            rt: x(14),
            rn: x(11),
        });
        a.push(Inst::B(miss));
        a.bind(l2_go);
        a.push(Inst::Br(lr));
    }

    a.bind(miss);
    // poll: x16 = rip; straight to the dispatcher (never the L1: the poll bit is still set).
    let poll = a.offset();
    a.push(movz0(SCRATCH1));
    a.bind(save_exit);
    a.push(str(SCRATCH0, STATE, state::RIP));
    a.push(str(SCRATCH1, STATE, state::EXIT_SITE));
    a.push(str(PReg::ZR, STATE, state::REASON));
    a.push(Inst::B(save));
    // trap: x16 = rip, x17 = reason
    let trap = a.offset();
    a.push(str(SCRATCH0, STATE, state::RIP));
    a.push(str(SCRATCH1, STATE, state::REASON));
    a.push(str(PReg::ZR, STATE, state::EXIT_SITE));
    a.bind(save);
    a.push(str(RAS_SP_REG, STATE, off(W_RAS_SP)));
    a.push(mov_sp(SCRATCH0, sp));
    for k in 0..8usize {
        if x87_homes {
            if matches!(k, 4 | 5 | 7) {
                continue;
            }
            if k == 6 {
                a.push(str(HOMES[12], STATE, gpr(12)));
                continue;
            }
        }
        let rt = if k == 2 { SCRATCH0 } else { HOMES[2 * k] };
        a.push(Inst::StpX {
            rt,
            rt2: HOMES[2 * k + 1],
            rn: STATE,
            off: gpr(2 * k) as i16,
        });
    }
    for k in 0..(xmms / 2) {
        a.push(Inst::StpQ {
            rt: PReg::v(2 * k),
            rt2: PReg::v(2 * k + 1),
            rn: STATE,
            off: (state::XMM + 32 * k as u32) as i16,
        });
    }
    if x87_homes {
        x87_homes_io(&mut a, true);
    }
    a.push(Inst::MrsNzcv { rd: SCRATCH0 });
    a.push(str(SCRATCH0, STATE, state::NZCV));
    a.push(ldr(SCRATCH0, STATE, state::HOST_SP));
    a.push(mov_sp(sp, SCRATCH0));
    // Lazy FP restore (§5b): integer-only runs leave FPCR/FPSR untouched and
    // skip folding/restoring completely; SSE runs fold non-zero FPSR into MXCSR,
    // x87 runs fold only FPSR.IOC into x87_fsw.IE, and both skip `msr` writes
    // whenever FPCR/FPSR already match the saved host values.
    let skip_fp_save = a.label();
    let save_x87_fold = a.label();
    let skip_fold = a.label();
    let skip_fpcr_save = a.label();
    a.push(ldr32(x(14), STATE, OFF_FP_ARMED));
    a.push(Inst::Cbz {
        nz: false,
        sz: Sz::W,
        rt: x(14),
        target: skip_fp_save,
    });
    a.push(str32(PReg::ZR, STATE, OFF_FP_ARMED));
    a.push(Inst::MrsFp {
        reg: FpReg::Fpsr,
        rd: x(9),
    });
    a.push(Inst::Cbz {
        nz: false,
        sz: Sz::X,
        rt: x(9),
        target: skip_fold,
    });
    a.push(Inst::LogImm {
        op: LogOp::And,
        sz: Sz::W,
        rd: x(13),
        rn: x(14),
        imm: 0x100,
    });
    a.push(Inst::Cbz {
        nz: true,
        sz: Sz::W,
        rt: x(13),
        target: save_x87_fold,
    });
    a.push(ldr32(x(10), STATE, state::MXCSR));
    fpenv::emit_fold_fpsr(x(10), x(9), x(11))
        .into_iter()
        .for_each(|i| a.push(i));
    a.push(str32(x(10), STATE, state::MXCSR));
    a.push(Inst::B(skip_fold));
    a.bind(save_x87_fold);
    a.push(Inst::LogImm {
        op: LogOp::And,
        sz: Sz::W,
        rd: x(10),
        rn: x(9),
        imm: 1,
    });
    a.push(Inst::Cbz {
        nz: false,
        sz: Sz::W,
        rt: x(10),
        target: skip_fold,
    });
    a.push(ldr16(x(10), STATE, state::X87_FSW));
    a.push(Inst::LogImm {
        op: LogOp::Orr,
        sz: Sz::W,
        rd: x(10),
        rn: x(10),
        imm: 1,
    });
    a.push(str16(x(10), STATE, state::X87_FSW));
    a.bind(skip_fold);
    a.push(Inst::LdpX {
        rt: x(10),
        rt2: x(11),
        rn: sp,
        off: HOST_FP,
    });
    a.push(Inst::MrsFp {
        reg: FpReg::Fpcr,
        rd: x(12),
    });
    a.push(Inst::Alu {
        op: AluOp::Eor,
        sz: Sz::X,
        rd: x(12),
        rn: x(12),
        rm: x(10),
        shift: Shift::Lsl,
        amt: 0,
    });
    a.push(Inst::Cbz {
        nz: false,
        sz: Sz::X,
        rt: x(12),
        target: skip_fpcr_save,
    });
    a.push(Inst::MsrFp {
        reg: FpReg::Fpcr,
        rn: x(10),
    });
    a.bind(skip_fpcr_save);
    // Live-FPSR mode (`w14 & 2 != 0`): keep hardware FPSR intact for EC.
    a.push(Inst::LogImm {
        op: LogOp::And,
        sz: Sz::W,
        rd: x(13),
        rn: x(14),
        imm: 2,
    });
    a.push(Inst::Cbz {
        nz: true,
        sz: Sz::W,
        rt: x(13),
        target: skip_fp_save,
    });
    a.push(Inst::Alu {
        op: AluOp::Eor,
        sz: Sz::X,
        rd: x(12),
        rn: x(9),
        rm: x(11),
        shift: Shift::Lsl,
        amt: 0,
    });
    a.push(Inst::Cbz {
        nz: false,
        sz: Sz::X,
        rt: x(12),
        target: skip_fp_save,
    });
    a.push(Inst::MsrFp {
        reg: FpReg::Fpsr,
        rn: x(11),
    });
    a.bind(skip_fp_save);
    for (k, r) in [19u8, 21, 23, 25, 27, 29].iter().enumerate() {
        a.push(Inst::LdpX {
            rt: x(*r),
            rt2: x(r + 1),
            rn: sp,
            off: 16 * k as i16,
        });
    }
    for (k, d) in [8u8, 10, 12, 14].iter().enumerate() {
        a.push(Inst::LdpD {
            d1: *d,
            d2: d + 1,
            rn: sp,
            off: 96 + 16 * k as i16,
        });
    }
    a.push(Inst::AddImm {
        op: AddOp::Add,
        sz: Sz::X,
        rd: sp,
        rn: sp,
        imm12: FRAME as u16,
        lsl12: false,
    });
    a.push(Inst::Ret(lr));

    // ras_push (direct CALL): x15 = guest return PC, x30 = &site (`bl`);
    // pushes `{x15 ^ (ras_epoch << 48), x30 + 4}` onto the thread's RAS and
    // returns to `site`. Preserves all guest homes, x15 and NZCV (§3.4).
    let ras_push = a.offset();
    a.push(Inst::AddImm {
        op: AddOp::Add,
        sz: Sz::X,
        rd: x(10),
        rn: lr,
        imm12: 4,
        lsl12: false,
    });
    ras_push_entry(&mut a, x(10));
    // noop_ret: used as W_GLUE_RAS_PUSH while running a Checked-page region so
    // its CALLs do not push a potentially modifiable continuation onto RAS.
    let noop_ret = a.offset();
    a.push(Inst::Ret(lr));

    // call (indirect CALL): x16 = guest call target, x15 = guest return PC,
    // x30 = &cont (from `blr`). Pushes `{x15 ^ (ras_epoch << 48), &cont}` and
    // dispatches `x16` through the indirect L1 probe. Flag-free.
    let call = a.offset();
    ras_push_entry(&mut a, lr);
    a.push(Inst::B(indirect_exit));

    // ret (guest RET): x16 = popped guest return PC. Polls W_POLL and checks the
    // top RAS entry in a single branch on 32-bit `Mode::X86` (+ `cbz lr` on X64
    // to reject non-canonical `u64::MAX` matching `RAS_EMPTY`). On hit: commits
    // the pop and executes `ret x30` (matching CPU RSB). On miss: leaves
    // `RAS_SP` untouched and probes L1 (or bails to `miss` if `W_POLL != 0`).
    let ret = a.offset();
    let ret_slow = a.label();
    let ret_miss = a.label();
    a.push(ldr(x(11), STATE, off(W_POLL)));
    a.push(ldr(x(10), STATE, off(W_RAS_EPOCH)));
    a.push(Inst::LdpX {
        rt: x(9),
        rt2: lr,
        rn: RAS_SP_REG,
        off: -16,
    });
    a.push(Inst::Alu {
        op: AluOp::Eor,
        sz: Sz::X,
        rd: x(10),
        rn: SCRATCH0,
        rm: x(10),
        shift: Shift::Lsl,
        amt: 48,
    });
    a.push(Inst::Alu {
        op: AluOp::Eor,
        sz: Sz::X,
        rd: x(9),
        rn: x(9),
        rm: x(10),
        shift: Shift::Lsl,
        amt: 0,
    });
    a.push(Inst::Alu {
        op: AluOp::Orr,
        sz: Sz::X,
        rd: x(9),
        rn: x(9),
        rm: x(11),
        shift: Shift::Lsl,
        amt: 0,
    });
    a.push(Inst::Cbz {
        nz: true,
        sz: Sz::X,
        rt: x(9),
        target: ret_slow,
    });
    if !x87_homes {
        a.push(Inst::Cbz {
            nz: false,
            sz: Sz::X,
            rt: lr,
            target: ret_miss,
        });
    }
    if check_fuel {
        a.push(ldr(x(9), STATE, state::FUEL));
        a.push(Inst::Cbz {
            nz: false,
            sz: Sz::X,
            rt: x(9),
            target: miss,
        });
        a.push(Inst::AddImm {
            op: AddOp::Sub,
            sz: Sz::X,
            rd: x(9),
            rn: x(9),
            imm12: 1,
            lsl12: false,
        });
        a.push(str(x(9), STATE, state::FUEL));
    }
    a.push(Inst::AddImm {
        op: AddOp::Sub,
        sz: Sz::X,
        rd: RAS_SP_REG,
        rn: RAS_SP_REG,
        imm12: 16,
        lsl12: false,
    });
    a.push(Inst::Ret(lr));
    a.bind(ret_slow);
    a.push(Inst::Cbz {
        nz: true,
        sz: Sz::X,
        rt: x(11),
        target: miss,
    });
    a.bind(ret_miss);
    if has_xpwl {
        a.push(ldr(x(9), STATE, off(W_XPWL)));
        a.push(ldr32(x(9), x(9), 0));
        a.push(Inst::Cbz {
            nz: true,
            sz: Sz::W,
            rt: x(9),
            target: miss,
        });
    }
    a.push(Inst::B(l1_probe));

    // arm_fp (in-register SSE FPCR/FPSR arming, §5b): called via `bl glue.arm_fp`
    // from a region's ARM_FP_STUB (offset 8), so `lr` points at POLL_ENTRY (+12)
    // and `b slow` is at `lr - 12`. Handles both fresh `Int -> SSE` (saving host
    // FPCR and, when `!live_fpsr`, host FPSR) and bidirectional `!live_fpsr`
    // `x87 -> SSE` (folding x87 FPSR.IOC into `x87_fsw.IE` and clearing FPSR).
    // Bounces to `slow` if any MXCSR exception is unmasked (#XM) or if `live_fpsr`
    // transitions out of x87. Flag-free: preserves NZCV, SP, and all guest homes.
    let arm_fp = a.offset();
    let arm_fp_slow = a.label();
    let arm_fp_from_int = a.label();
    let arm_fp_clear_fpsr = a.label();
    let arm_fp_set_fpcr = a.label();
    let arm_fp_have_fpcr = a.label();
    let arm_fp_skip_msr = a.label();
    a.push(ldr32(x(16), STATE, state::MXCSR));
    a.push(Inst::LogImm {
        op: LogOp::And,
        sz: Sz::W,
        rd: x(17),
        rn: x(16),
        imm: 0x1f80,
    });
    a.push(Inst::MovWide {
        op: MovOp::Z,
        sz: Sz::W,
        rd: x(9),
        imm16: 0x1f80,
        hw: 0,
    });
    a.push(Inst::Alu {
        op: AluOp::Eor,
        sz: Sz::W,
        rd: x(17),
        rn: x(17),
        rm: x(9),
        shift: Shift::Lsl,
        amt: 0,
    });
    a.push(Inst::Cbz {
        nz: true,
        sz: Sz::W,
        rt: x(17),
        target: arm_fp_slow,
    });
    a.push(ldr32(x(14), STATE, OFF_FP_ARMED));
    a.push(Inst::Cbz {
        nz: false,
        sz: Sz::W,
        rt: x(14),
        target: arm_fp_from_int,
    });
    if live_fpsr {
        a.push(Inst::B(arm_fp_slow));
    } else {
        // Transitioning `x87 -> SSE` in non-live-FPSR mode: fold `FPSR.IOC` into
        // `x87_fsw.IE`, clear `FPSR`, and preserve saved host `(FPCR, FPSR)`.
        a.push(Inst::MrsFp {
            reg: FpReg::Fpsr,
            rd: x(9),
        });
        a.push(Inst::Cbz {
            nz: false,
            sz: Sz::X,
            rt: x(9),
            target: arm_fp_set_fpcr,
        });
        a.push(Inst::Tbz {
            nz: false,
            rt: x(9),
            bit: 0,
            target: arm_fp_clear_fpsr,
        });
        a.push(ldr16(x(10), STATE, state::X87_FSW));
        a.push(Inst::LogImm {
            op: LogOp::Orr,
            sz: Sz::W,
            rd: x(10),
            rn: x(10),
            imm: 1,
        });
        a.push(str16(x(10), STATE, state::X87_FSW));
        a.bind(arm_fp_clear_fpsr);
        a.push(Inst::MsrFp {
            reg: FpReg::Fpsr,
            rn: PReg::ZR,
        });
        a.push(Inst::B(arm_fp_set_fpcr));
    }
    a.bind(arm_fp_from_int);
    a.push(Inst::MrsFp {
        reg: FpReg::Fpcr,
        rd: x(9),
    });
    a.push(ldr(x(10), STATE, state::HOST_SP));
    a.push(str(x(9), x(10), HOST_FP as u32));
    if !live_fpsr {
        a.push(Inst::MrsFp {
            reg: FpReg::Fpsr,
            rd: x(11),
        });
        a.push(str(x(11), x(10), HOST_FP as u32 + 8));
        a.push(Inst::Cbz {
            nz: false,
            sz: Sz::X,
            rt: x(11),
            target: arm_fp_have_fpcr,
        });
        a.push(Inst::MsrFp {
            reg: FpReg::Fpsr,
            rn: PReg::ZR,
        });
    }
    a.push(Inst::B(arm_fp_have_fpcr));
    a.bind(arm_fp_set_fpcr);
    a.push(Inst::MrsFp {
        reg: FpReg::Fpcr,
        rd: x(9),
    });
    a.bind(arm_fp_have_fpcr);
    fpenv::emit_fpcr_for(x(16), x(17), x(13), afp)
        .into_iter()
        .for_each(|i| a.push(i));
    a.push(Inst::Alu {
        op: AluOp::Eor,
        sz: Sz::X,
        rd: x(9),
        rn: x(9),
        rm: x(17),
        shift: Shift::Lsl,
        amt: 0,
    });
    a.push(Inst::Cbz {
        nz: false,
        sz: Sz::X,
        rt: x(9),
        target: arm_fp_skip_msr,
    });
    a.push(Inst::MsrFp {
        reg: FpReg::Fpcr,
        rn: x(17),
    });
    a.bind(arm_fp_skip_msr);
    a.push(Inst::MovWide {
        op: MovOp::Z,
        sz: Sz::W,
        rd: x(9),
        imm16: if live_fpsr { 2 } else { 1 },
        hw: 0,
    });
    a.push(str32(x(9), STATE, OFF_FP_ARMED));
    a.push(Inst::Ret(lr));
    a.bind(arm_fp_slow);
    a.push(Inst::AddImm {
        op: AddOp::Sub,
        sz: Sz::X,
        rd: lr,
        rn: lr,
        imm12: POLL_ENTRY as u16,
        lsl12: false,
    });
    a.push(Inst::Br(lr));

    // arm_x87 (in-register x87 FPCR/FPSR arming): called via `bl glue.arm_x87`
    // from a pure-x87 region's ARM_FP_STUB (offset 8). Handles both fresh
    // `Int -> x87` (saving host FPCR+FPSR) and bidirectional `!live_fpsr`
    // `SSE -> x87` (folding SSE FPSR into `MXCSR`, clearing FPSR, arming x87
    // FPCR, and writing `OFF_FP_ARMED = 0x0100`). Zero JIT exits, zero `NZCV` clobber.
    let arm_x87 = a.offset();
    let arm_x87_from_int = a.label();
    let arm_x87_read_fpcr = a.label();
    let arm_x87_have_fpcr = a.label();
    let arm_x87_skip_msr = a.label();
    a.push(ldr32(x(14), STATE, OFF_FP_ARMED));
    a.push(Inst::Cbz {
        nz: false,
        sz: Sz::W,
        rt: x(14),
        target: arm_x87_from_int,
    });
    a.push(Inst::Tbz {
        nz: true,
        rt: x(14),
        bit: 1,
        target: arm_fp_slow,
    });
    a.push(Inst::MrsFp {
        reg: FpReg::Fpsr,
        rd: x(9),
    });
    a.push(Inst::Cbz {
        nz: false,
        sz: Sz::X,
        rt: x(9),
        target: arm_x87_read_fpcr,
    });
    a.push(ldr32(x(10), STATE, state::MXCSR));
    fpenv::emit_fold_fpsr(x(10), x(9), x(11))
        .into_iter()
        .for_each(|i| a.push(i));
    a.push(str32(x(10), STATE, state::MXCSR));
    a.push(Inst::MsrFp {
        reg: FpReg::Fpsr,
        rn: PReg::ZR,
    });
    a.push(Inst::B(arm_x87_read_fpcr));
    a.bind(arm_x87_from_int);
    a.push(Inst::MrsFp {
        reg: FpReg::Fpcr,
        rd: x(9),
    });
    a.push(ldr(x(10), STATE, state::HOST_SP));
    a.push(str(x(9), x(10), HOST_FP as u32));
    a.push(Inst::MrsFp {
        reg: FpReg::Fpsr,
        rd: x(11),
    });
    a.push(str(x(11), x(10), HOST_FP as u32 + 8));
    a.push(Inst::Cbz {
        nz: false,
        sz: Sz::X,
        rt: x(11),
        target: arm_x87_have_fpcr,
    });
    a.push(Inst::MsrFp {
        reg: FpReg::Fpsr,
        rn: PReg::ZR,
    });
    a.push(Inst::B(arm_x87_have_fpcr));
    a.bind(arm_x87_read_fpcr);
    a.push(Inst::MrsFp {
        reg: FpReg::Fpcr,
        rd: x(9),
    });
    a.bind(arm_x87_have_fpcr);
    a.push(Inst::MovWide {
        op: MovOp::Z,
        sz: Sz::W,
        rd: x(12),
        imm16: if afp { fpenv::AH as u16 } else { 0 },
        hw: 0,
    });
    a.push(ldr16(x(11), STATE, state::X87_FCW));
    a.push(Inst::Unary {
        op: Un1::Rbit,
        sz: Sz::W,
        rd: x(11),
        rn: x(11),
    });
    a.push(Inst::Bitfield {
        op: BfOp::Ubfm,
        sz: Sz::W,
        rd: x(11),
        rn: x(11),
        immr: 20,
        imms: 21,
    });
    a.push(Inst::Alu {
        op: AluOp::Orr,
        sz: Sz::W,
        rd: x(12),
        rn: x(12),
        rm: x(11),
        shift: Shift::Lsl,
        amt: 22,
    });
    a.push(Inst::Alu {
        op: AluOp::Eor,
        sz: Sz::X,
        rd: x(9),
        rn: x(9),
        rm: x(12),
        shift: Shift::Lsl,
        amt: 0,
    });
    a.push(Inst::Cbz {
        nz: false,
        sz: Sz::X,
        rt: x(9),
        target: arm_x87_skip_msr,
    });
    a.push(Inst::MsrFp {
        reg: FpReg::Fpcr,
        rn: x(12),
    });
    a.bind(arm_x87_skip_msr);
    a.push(Inst::MovWide {
        op: MovOp::Z,
        sz: Sz::W,
        rd: x(9),
        imm16: 0x0100,
        hw: 0,
    });
    a.push(str32(x(9), STATE, OFF_FP_ARMED));
    a.push(Inst::Ret(lr));

    let code = a
        .finish()
        .map_err(|_| Error::Internal("glue does not encode".into()))?;
    Ok(Built {
        code,
        enter,
        exit,
        indirect_exit: indirect_exit_off,
        l2_probe: l2_probe_off,
        trap,
        poll,
        ras_push,
        noop_ret,
        call,
        ret,
        arm_fp,
        arm_x87,
    })
}

/// The region prologue placed at host address `at`, whose slow path is the
/// [`slow_stub`] at `slow` (above `at`, within ±1 MiB). With `uses_fp`, 40
/// bytes:
/// `+0:  b slow` (where `glue.arm_fp` bounces to)
/// `+4:  nop`
/// `+8:  arm_fp_stub: bl glue.arm_fp` (when `arm_fp` is in range) or `nop`
/// `+12: poll_entry: ldr x16, [x28, poll]; ldr x17, [x28, xpwl]; ldr w17, [x17];`
/// `             orr x16, x16, x17; cbnz x16, slow`
/// `+32: fp_entry: ldr w16, [x28, OFF_FP_ARMED]; cbz w16, arm_fp_stub/slow`
/// `+40: entry: …`
///
/// Without, 24 bytes ([`COMPACT_PROLOGUE`]): `+0: b slow` (never run, keeps
/// the entry 8 mod 16), `+4: poll_entry` as above, `+24: entry`.
///
/// `None` if `slow` is out of reach.
/// Which lazy FP mode a region's prologue checks at `fp_entry`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FpPrologue {
    /// Pure integer / integer-NEON region (`COMPACT_PROLOGUE`).
    None,
    /// SSE / mixed FP region: checks `OFF_FP_ARMED` (byte `+4`).
    Sse,
    /// Pure x87 region (`Compiled::pure_x87`): checks `OFF_X87_ARMED` (byte `+5`).
    X87,
}

pub fn prologue_for(at: u64, slow: u64, uses_fp: bool, arm_fp: Option<u64>) -> Option<Prologue> {
    prologue_for_mode(
        at,
        slow,
        if uses_fp {
            FpPrologue::Sse
        } else {
            FpPrologue::None
        },
        arm_fp,
        true,
    )
}

/// [`prologue_for`], omitting the 3-instruction `W_XPWL` poll when
/// `has_xpwl` is `false` and selecting SSE vs pure-x87 `fp_entry` check
/// while keeping the fixed 24/40-byte layout and `prologue_uses_fp` tag.
pub fn prologue_for_mode(
    at: u64,
    slow: u64,
    fp: FpPrologue,
    arm_fp: Option<u64>,
    has_xpwl: bool,
) -> Option<Prologue> {
    let uses_fp = fp != FpPrologue::None;
    let arm_bl = if uses_fp {
        arm_fp.and_then(|target| branch_like(0x9400_0000, at + ARM_FP_STUB as u64, target))
    } else {
        None
    };
    // Offsets from `at`; `slow` lies above it.
    let slow = u32::try_from(slow.checked_sub(at)?).ok()?;
    let arm_stub = ARM_FP_STUB as u32;
    let label = |l: armor_core::backend::a64::Label| if l.0 == 0 { slow } else { arm_stub };
    let (slow_l, arm_l) = (
        armor_core::backend::a64::Label(0),
        armor_core::backend::a64::Label(1),
    );
    let mut words = if uses_fp {
        [Inst::B(slow_l), Inst::Nop, Inst::Nop].to_vec()
    } else {
        [Inst::B(slow_l)].to_vec()
    };
    // poll_entry: check the thread poll word (and the host's cross-process
    // work-list header when `has_xpwl`) without touching flags (§4.4, §5.5).
    if has_xpwl {
        words.extend([
            ldr(SCRATCH0, STATE, off(W_POLL)),
            ldr(SCRATCH1, STATE, off(W_XPWL)),
            ldr32(SCRATCH1, SCRATCH1, 0),
            Inst::Alu {
                op: AluOp::Orr,
                sz: Sz::X,
                rd: SCRATCH0,
                rn: SCRATCH0,
                rm: SCRATCH1,
                shift: Shift::Lsl,
                amt: 0,
            },
            Inst::Cbz {
                nz: true,
                sz: Sz::X,
                rt: SCRATCH0,
                target: slow_l,
            },
        ]);
    } else {
        words.extend([
            Inst::Nop,
            Inst::Nop,
            Inst::Nop,
            ldr(SCRATCH0, STATE, off(W_POLL)),
            Inst::Cbz {
                nz: true,
                sz: Sz::X,
                rt: SCRATCH0,
                target: slow_l,
            },
        ]);
    }
    // fp_entry: if this region uses SSE or pure-x87 FP and the matching mode
    // is not yet armed for this run, arm FPCR in-register (SSE live-FPSR mode)
    // or bounce to the dispatcher once (§5b).
    if uses_fp {
        let armed_off = if fp == FpPrologue::X87 {
            OFF_X87_ARMED
        } else {
            OFF_FP_ARMED
        };
        words.extend([
            ldr8(SCRATCH0, STATE, armed_off),
            Inst::Cbz {
                nz: false,
                sz: Sz::W,
                rt: SCRATCH0,
                target: if arm_bl.is_some() { arm_l } else { slow_l },
            },
        ]);
    }
    let mut out = Prologue {
        buf: [0u8; PROLOGUE],
        len: prologue_len(uses_fp),
    };
    debug_assert_eq!(4 * words.len(), out.len);
    for (k, i) in words.iter().enumerate() {
        let w = i.encode(4 * k as u32, &label).ok()?;
        out.buf[4 * k..4 * k + 4].copy_from_slice(&w.to_le_bytes());
    }
    if let Some(bl) = arm_bl {
        out.buf[ARM_FP_STUB..ARM_FP_STUB + 4].copy_from_slice(&bl.to_le_bytes());
    }
    Some(out)
}

/// A region's slow path, in its cold part: `mov x16, #guest` (4 instructions);
/// `ldr x30, [x28, glue_poll]; br x30`.
pub fn slow_stub(guest: u64) -> [u8; SLOW_STUB] {
    let mut mv = mov_imm(SCRATCH0, PReg::ZR, guest, Sz::X);
    // Always four instructions, so the stub has a fixed size.
    while mv.len() < 4 {
        mv.push(Inst::Nop);
    }
    mv.push(ldr(PReg::LR, STATE, off(W_GLUE_POLL)));
    mv.push(Inst::Br(PReg::LR));
    let mut out = [0u8; SLOW_STUB];
    for (k, i) in mv.iter().enumerate() {
        let w = i.encode(0, &|_| 0).unwrap_or(0);
        out[4 * k..4 * k + 4].copy_from_slice(&w.to_le_bytes());
    }
    out
}

/// Most guest bytes a Checked region may cover and still get a
/// [`checked_stub`]: 32 eight-byte compares.
pub const CHECK_MAX_BYTES: usize = 256;
/// A thread leaves an inline check for the dispatcher once per this many
/// entries (`CpuState::chk_count`), so its Rust check keeps counting hits
/// and quiet Checked pages still demote (§4.1).
pub const CHECK_BUDGET: u32 = 16384;
/// Bytes of a [`checked_stub`]'s fault-recovery trap.
const CHECK_TRAP: usize = 28;

/// The guest loads `(offset, log2 size)` a [`checked_stub`] compares for a
/// region of `len` bytes: the widest size that fits, the last load
/// overlapping the one before rather than reading past `len`.
fn check_loads(len: usize) -> impl Iterator<Item = (usize, u8)> {
    let lg: u8 = match len {
        8.. => 3,
        4..=7 => 2,
        2..=3 => 1,
        _ => 0,
    };
    let w = 1usize << lg;
    let full = (0..=len.saturating_sub(w)).step_by(w);
    let tail = (!len.is_multiple_of(w)).then(|| len - w);
    full.chain(tail).map(move |o| (o, lg))
}

/// Bytes of a [`checked_stub`]'s code, its last part: the inline-checked
/// entry is this many bytes before the end of the region's cold part.
pub fn checked_stub_code_len(len: usize) -> usize {
    4 * (7 + 4 * check_loads(len).count())
}

/// Bytes a [`checked_stub`] for `len` guest bytes takes at a cold address
/// `at` (4-byte aligned).
pub fn checked_stub_len(at: u64, len: usize) -> usize {
    let pad = (at.wrapping_neg() % 8) as usize;
    pad + 8 * (1 + check_loads(len).count()) + CHECK_TRAP + checked_stub_code_len(len)
}

/// Most bytes a [`checked_stub`] for `len` guest bytes takes anywhere (with
/// the alignment padding): what a region reserves for it.
pub fn checked_stub_max_len(len: usize) -> usize {
    4 + 8 * (1 + check_loads(len).count()) + CHECK_TRAP + checked_stub_code_len(len)
}

/// A [`checked_stub`]: its bytes, the offsets (from its first byte) of
/// its guest loads, and of the trap they recover to.
#[derive(Debug)]
pub struct CheckedStub {
    pub bytes: Vec<u8>,
    pub loads: Vec<u32>,
    pub trap: u32,
}

/// A Checked region's inline byte check (§4.1), placed at `at` in its cold
/// part. Links, L1 entries and in-region loop yields enter its code (the
/// last [`checked_stub_code_len`] bytes) instead of returning to the
/// dispatcher on every entry. The guest region at `guest` was translated
/// from `src`; `slow` is its prologue's slow stub (re-dispatch at
/// `guest`), `poll_entry` its prologue's poll entry.
///
/// Layout: padding to 8 bytes; literals (`guest`, then each load's expected
/// bytes, zero-extended); the trap; the code:
///
/// ```text
/// ldr w16, [x28, #CHK_COUNT]; add w16, w16, #1; str w16, [x28, #CHK_COUNT]
/// and w16, w16, #(CHECK_BUDGET - 1); cbz w16, slow   // budget: Rust checks
/// ldr x30, =guest
/// per load: ldr{b,h,w,x} x16, [x30, #o]; ldr x17, =expected
///           eor x16, x16, x17; cbnz x16, slow        // changed: Rust redoes it
/// b poll_entry
/// ```
///
/// Flag-free (NZCV holds the guest's flags); writes only x16, x17 and x30,
/// which no region entry reads. A guest load that faults (the page went
/// away under a stale link) resumes at the trap: `Reason::Access` at
/// `guest`. `None` if `src` is empty or longer than [`CHECK_MAX_BYTES`],
/// or a branch is out of range.
pub fn checked_stub(
    at: u64,
    guest: u64,
    src: &[u8],
    slow: u64,
    poll_entry: u64,
) -> Option<CheckedStub> {
    if src.is_empty() || src.len() > CHECK_MAX_BYTES || !at.is_multiple_of(4) {
        return None;
    }
    let loads: Vec<(usize, u8)> = check_loads(src.len()).collect();
    let lits = at + at.wrapping_neg() % 8;
    let trap = lits + 8 * (1 + loads.len() as u64);
    let code = trap + CHECK_TRAP as u64;
    let total = checked_stub_len(at, src.len());
    debug_assert_eq!(
        code + checked_stub_code_len(src.len()) as u64,
        at + total as u64
    );
    // Every address involved lies at or above `poll_entry` (the cold part
    // lies above the region's entry): encode relative to it.
    if slow < poll_entry || at < poll_entry || at + total as u64 - poll_entry > u32::MAX as u64 {
        return None;
    }
    use armor_core::backend::a64::Label;
    let (l_slow, l_poll, l_guest) = (Label(0), Label(1), Label(2));
    let lit = |i: usize| Label(3 + i as u32);
    let addr = |l: Label| match l.0 {
        0 => slow,
        1 => poll_entry,
        n => lits + 8 * (n as u64 - 2),
    };
    let rel = |l: Label| (addr(l) - poll_entry) as u32;
    let mut out = alloc::vec![0u8; total];
    let mut put = |pc: u64, i: Inst<PReg>| -> Option<()> {
        let w = i.encode((pc - poll_entry) as u32, &rel).ok()?;
        let o = (pc - at) as usize;
        out[o..o + 4].copy_from_slice(&w.to_le_bytes());
        Some(())
    };
    // Literals.
    let o = (lits - at) as usize;
    let mut lit_bytes = alloc::vec![0u8; 8 * (1 + loads.len())];
    lit_bytes[..8].copy_from_slice(&guest.to_le_bytes());
    for (i, &(off, lg)) in loads.iter().enumerate() {
        let n = 1usize << lg;
        lit_bytes[8 * (1 + i)..8 * (1 + i) + n].copy_from_slice(&src[off..off + n]);
    }
    // The trap: `mov x16, #guest` (4 words); `movz x17, #Access`;
    // `ldr x30, [x28, #GLUE_TRAP]; br x30`.
    let mut t = mov_imm(SCRATCH0, PReg::ZR, guest, Sz::X);
    while t.len() < 4 {
        t.push(Inst::Nop);
    }
    t.push(Inst::MovWide {
        op: MovOp::Z,
        sz: Sz::X,
        rd: SCRATCH1,
        imm16: state::Reason::Access as u16,
        hw: 0,
    });
    t.push(ldr(PReg::LR, STATE, state::GLUE_TRAP));
    t.push(Inst::Br(PReg::LR));
    debug_assert_eq!(4 * t.len(), CHECK_TRAP);
    for (k, i) in t.into_iter().enumerate() {
        put(trap + 4 * k as u64, i)?;
    }
    // The code.
    let w16 = SCRATCH0;
    let mut words: Vec<Inst<PReg>> = Vec::with_capacity(7 + 4 * loads.len());
    words.extend([
        ldr32(w16, STATE, state::CHK_COUNT),
        Inst::AddImm {
            op: AddOp::Add,
            sz: Sz::W,
            rd: w16,
            rn: w16,
            imm12: 1,
            lsl12: false,
        },
        str32(w16, STATE, state::CHK_COUNT),
        Inst::LogImm {
            op: LogOp::And,
            sz: Sz::W,
            rd: w16,
            rn: w16,
            imm: u64::from(CHECK_BUDGET - 1),
        },
        Inst::Cbz {
            nz: false,
            sz: Sz::W,
            rt: w16,
            target: l_slow,
        },
        Inst::LdrLit {
            rd: PReg::LR,
            target: l_guest,
        },
    ]);
    let mut load_at = Vec::with_capacity(loads.len());
    for (i, &(off, lg)) in loads.iter().enumerate() {
        load_at.push((code - at) as u32 + 4 * words.len() as u32);
        words.extend([
            Inst::Ld {
                sz: [MSz::B, MSz::H, MSz::W, MSz::X][lg as usize],
                rt: w16,
                rn: PReg::LR,
                off: off as i32,
                acq: false,
            },
            Inst::LdrLit {
                rd: SCRATCH1,
                target: lit(i),
            },
            Inst::Alu {
                op: AluOp::Eor,
                sz: Sz::X,
                rd: w16,
                rn: w16,
                rm: SCRATCH1,
                shift: Shift::Lsl,
                amt: 0,
            },
            Inst::Cbz {
                nz: true,
                sz: Sz::X,
                rt: w16,
                target: l_slow,
            },
        ]);
    }
    words.push(Inst::B(l_poll));
    for (k, i) in words.into_iter().enumerate() {
        put(code + 4 * k as u64, i)?;
    }
    out[o..o + lit_bytes.len()].copy_from_slice(&lit_bytes);
    Some(CheckedStub {
        bytes: out,
        loads: load_at,
        trap: (trap - at) as u32,
    })
}

/// `b` or `bl` from `site` to `target`, preserving the opcode of `orig`
/// (`0x1400_0000` for `b`, `0x9400_0000` for `bl`), if in range (±128 MiB).
pub fn branch_like(orig: u32, site: u64, target: u64) -> Option<u32> {
    let op = orig & 0xfc00_0000;
    if op != 0x1400_0000 && op != 0x9400_0000 {
        return None;
    }
    let delta = target.wrapping_sub(site) as i64;
    ((-(1 << 27)..(1 << 27)).contains(&delta) && delta % 4 == 0)
        .then_some(op | (((delta >> 2) as u32) & 0x03ff_ffff))
}

/// Bytes of an indirect-IC miss stub appended to a region's cold part at publish time.
pub const IC_MISS_STUB: usize = 32;

/// Bytes of a [`mxcsr_guard_veneer`] (16-byte aligned).
pub const MXCSR_GUARD_VENEER: usize = 64;

/// 64-byte flag-free veneer for direct exits from `sets_mxcsr` regions:
/// checks `(CpuState.mxcsr & 0x1f80) == 0x1f80`; if all exceptions stay masked,
/// jumps straight to `target_host` (preserving `lr` and `NZCV`); otherwise
/// exits via `W_GLUE_POLL` with `x16 = dst_guest` so the dispatcher selects an
/// unmasked region.
pub fn mxcsr_guard_veneer(target_host: u64, dst_guest: u64) -> [u8; MXCSR_GUARD_VENEER] {
    let mut a = Asm::new();
    let slow = a.label();
    let lit_target = a.label();
    let lit_guest = a.label();
    a.push(ldr32(SCRATCH0, STATE, state::MXCSR));
    a.push(Inst::LogImm {
        op: LogOp::And,
        sz: Sz::W,
        rd: SCRATCH0,
        rn: SCRATCH0,
        imm: 0x1f80,
    });
    a.push(Inst::LogImm {
        op: LogOp::Eor,
        sz: Sz::W,
        rd: SCRATCH0,
        rn: SCRATCH0,
        imm: 0x1f80,
    });
    a.push(Inst::Cbz {
        nz: true,
        sz: Sz::W,
        rt: SCRATCH0,
        target: slow,
    });
    a.push(Inst::LdrLit {
        rd: SCRATCH0,
        target: lit_target,
    });
    a.push(Inst::Br(SCRATCH0));
    a.bind(slow);
    a.push(Inst::LdrLit {
        rd: SCRATCH0,
        target: lit_guest,
    });
    a.push(ldr(PReg::LR, STATE, off(W_GLUE_POLL)));
    a.push(Inst::Br(PReg::LR));
    a.push(Inst::Nop);
    a.bind(lit_target);
    a.push(Inst::Nop);
    a.push(Inst::Nop);
    a.bind(lit_guest);
    a.push(Inst::Nop);
    a.push(Inst::Nop);
    let code = a.finish().expect("mxcsr_guard_veneer encodes");
    debug_assert_eq!(code.len(), 56);
    let mut out = [0u8; MXCSR_GUARD_VENEER];
    out[..40].copy_from_slice(&code[..40]);
    out[40..48].copy_from_slice(&target_host.to_le_bytes());
    out[48..56].copy_from_slice(&dst_guest.to_le_bytes());
    out
}

/// `b` from `site` to `target`, if in range (±128 MiB).
pub fn branch(site: u64, target: u64) -> Option<u32> {
    branch_like(0x1400_0000, site, target)
}

/// Build the 32-byte zero-`NZCV`-clobber miss stub placed at host address
/// `stub` for an [`armor_core::backend::IcSite`] whose 8-byte literal lives at
/// `lit` and whose patchable `b` lives at `branch` (both within ±1 MiB).
///
/// Entered from `slow_offset + 4` with `x16 = target guest RIP` and live guest
/// `NZCV`:
/// - If `[lit] == 0` (cold unpatched site): loads `x17 = branch | 1`
///   and branches to `GLUE_EXIT`, which routes to the dispatcher to patch the IC.
/// - If `[lit] != 0` (patched polymorphic miss or disabled site): sets `x17 = 0`
///   and branches to `GLUE_EXIT`, hitting the fast inline L1 probe with zero
///   dispatcher trip.
pub fn ic_miss_stub(stub: u64, lit: u64, branch: u64) -> Option<[u8; IC_MISS_STUB]> {
    let lit_delta = lit.wrapping_sub(stub) as i64;
    if lit_delta % 4 != 0 || !(-(1 << 20)..(1 << 20)).contains(&lit_delta) {
        return None;
    }
    let branch_delta = branch.wrapping_sub(stub + 8) as i64;
    if !(-(1 << 20)..(1 << 20)).contains(&branch_delta) {
        return None;
    }
    // `ldr x17, lit` (PC-relative 64-bit literal load)
    let w_ldr_lit = 0x5800_0000u32 | (((lit_delta >> 2) as u32 & 0x7_ffff) << 5) | 17;
    // `adr x17, branch` (PC-relative address of `branch_offset`)
    let d_adr = (branch_delta as u32) & 0x1f_ffff;
    let w_adr = 0x1000_0000u32 | ((d_adr & 3) << 29) | ((d_adr >> 2) << 5) | 17;

    let mut a = Asm::new();
    let poly = a.label();
    let go = a.label();
    a.push(Inst::Nop); // +0: spliced `ldr x17, lit`
    a.push(Inst::Cbz {
        nz: true,
        sz: Sz::X,
        rt: SCRATCH1,
        target: poly,
    }); // +4: cbnz x17, poly
    a.push(Inst::Nop); // +8: spliced `adr x17, branch`
    a.push(Inst::LogImm {
        op: LogOp::Orr,
        sz: Sz::X,
        rd: SCRATCH1,
        rn: SCRATCH1,
        imm: 1,
    }); // +12: orr x17, x17, #1
    a.push(Inst::B(go)); // +16: b go
    a.bind(poly);
    a.push(movz0(SCRATCH1)); // +20: movz x17, #0
    a.bind(go);
    a.push(ldr(PReg::LR, STATE, state::GLUE_EXIT)); // +24: ldr x30, [x28, #GLUE_EXIT]
    a.push(Inst::Br(PReg::LR)); // +28: br x30
    let code = a.finish().ok()?;
    if code.len() != IC_MISS_STUB {
        return None;
    }
    let mut out = [0u8; IC_MISS_STUB];
    out.copy_from_slice(&code);
    out[0..4].copy_from_slice(&w_ldr_lit.to_le_bytes());
    out[8..12].copy_from_slice(&w_adr.to_le_bytes());
    Some(out)
}

/// Bytes of one persistent per-target direct ARM64EC entry-thunk stub ([`direct_ec_stub`]):
/// exactly 128 bytes (2 cache lines) on both `!afp` and `+afp`.
pub const DIRECT_EC_STUB: usize = 128;
/// Byte offset of `.Llit_guest_rip` inside [`direct_ec_stub`] (read lock-free on SEH faults).
pub const DIRECT_EC_GUEST_RIP_OFF: usize = 120;
/// Byte offset of `.Lfallback` inside [`direct_ec_stub`].
const DIRECT_EC_FALLBACK_OFF: u32 = 96;
/// CMODX-safe `b .Lfallback` (`+96`) patched over `+0` (`nop`) on stub invalidation.
pub const DIRECT_EC_FALLBACK_PATCH: u32 = 0x1400_0000 | (DIRECT_EC_FALLBACK_OFF / 4);
/// Exact instruction at `+4` inside every [`direct_ec_stub`] (`ldr w14, [x28, #OFF_FP_ARMED]`):
/// never emitted by translated code or region prologues, so `armor_ec_fast_enter`
/// uses it to distinguish a polymorphic L1 `direct_ec_stub` from translated code.
pub const DIRECT_EC_SIG: u32 = 0xb940_0000 | ((OFF_FP_ARMED / 4) << 10) | (28 << 5) | 14;
/// Offset of `TEB->ChpeV2CpuAreaInfo` on Windows ARM64EC (`x18`).
const TEB_CHPE_CPU_AREA_OFF: u32 = 0x1788;

const _: () = {
    assert!(off(W_IN_SIM) - off(W_POLL) == 40);
};

/// Persistent 128-byte (2-cache-line) per-target direct ARM64EC entry-thunk
/// stub placed in an island's non-discarded EC band (`[ISLAND_HDR, PERSIST_EC_BYTES)`).
///
/// Supports zero-ping-pong FP boundary on both `!afp` and `+afp`: when
/// `CpuState.mxcsr == 0x1f80` and x87 bit 8 is clear, hardware `FPSR` already
/// holds all cumulative guest sticky bits, so `+afp` only clears `OFF_FP_ARMED`
/// and `FPCR = 0` inline when `OFF_FP_ARMED != 0` (zero `mrs`/`msr fpsr`, zero
/// `msr fpcr` for integer-only paths). Any non-`0x1f80` `mxcsr` (explicit
/// `ldmxcsr` with sticky bits, non-default rounding/FTZ/DAZ, or unmasked) or
/// x87 mode falls back to `ec_slow_addr` (`armor_ec_fast_exit`).
///
/// Saves pinned `x23 = RAS_SP` to `CpuState`, clears `W_IN_SIM = 0` via LRCPC2
/// `stlur` (sharing `x15 = &W_POLL`), leaves simulation via RCsc
/// `stlrb wzr, [CpuArea]` -> `ldar w17, [W_POLL]`, loads `ARMOR_X64_RET` via
/// PC-relative `ldr lr` from `island_x64_ret_addr` (`±1 MiB`), and executes a
/// monomorphic `br x16` straight to `entry_thunk_pc`. Patching `+0` from `nop`
/// to [`DIRECT_EC_FALLBACK_PATCH`] atomically routes all callers back through
/// `armor_ec_fast_exit`.
#[allow(clippy::too_many_arguments)]
pub fn direct_ec_stub(
    stub_addr: u64,
    ec_slow_addr: u64,
    ec_late_addr: u64,
    island_x64_ret_addr: u64,
    guest_rip: u64,
    ec_target: u64,
    entry_thunk_pc: u64,
    afp: bool,
) -> Option<[u8; DIRECT_EC_STUB]> {
    let b_slow = branch(stub_addr + 100, ec_slow_addr)?;

    let ldr_lit64_signed = |rt: u32, delta_bytes: i64| -> Option<u32> {
        if delta_bytes % 4 != 0 || !(-(1 << 20)..(1 << 20)).contains(&delta_bytes) {
            return None;
        }
        Some(0x5800_0000u32 | ((((delta_bytes >> 2) as u32) & 0x7_ffff) << 5) | rt)
    };
    let cbnz_w_signed = |rt: u32, delta_bytes: i64| -> Option<u32> {
        if delta_bytes % 4 != 0 || !(-(1 << 20)..(1 << 20)).contains(&delta_bytes) {
            return None;
        }
        Some(0x3500_0000u32 | ((((delta_bytes >> 2) as u32) & 0x7_ffff) << 5) | rt)
    };
    let w_ldr_x64_ret =
        ldr_lit64_signed(30, island_x64_ret_addr.wrapping_sub(stub_addr + 60) as i64)?;
    let w_cbnz_late = cbnz_w_signed(17, ec_late_addr.wrapping_sub(stub_addr + 88) as i64)?;
    // `ldr lr, [x4], #8` (post-index 64-bit load: Rt=30, Rn=4, imm9=+8)
    const LDR_LR_X4_POST8: u32 = 0xf840_849e;
    // RCsc instructions (`stlrb`/`ldar`, NOT LRCPC2) so `stlrb wzr, [CpuArea]`
    // -> `ldar w17, [W_POLL]` enforces the SC Dekker late suspend check without
    // a `dmb ish`.
    const STLRB_WZR_X17: u32 = 0x089f_fe3f; // stlrb wzr, [x17]
    const LDAR_W17_X15: u32 = 0x88df_fdf1; // ldar w17, [x15]

    let mut a = Asm::new();
    let fp_ready = a.label();
    let commit_exit = a.label();
    let fallback = a.label();

    // +0: CMODX invalidation gate (`nop` -> `b .Lfallback`)
    a.push(Inst::Nop);
    // +4..+20: verify default MXCSR (0x1f80) and no x87 lazy mode (bit 8).
    a.push(ldr32(x(14), STATE, OFF_FP_ARMED));
    a.push(ldr32(x(11), STATE, state::MXCSR));
    a.push(Inst::LogImm {
        op: LogOp::Eor,
        sz: Sz::W,
        rd: x(12),
        rn: x(11),
        imm: 0x1f80,
    });
    a.push(Inst::Alu {
        op: AluOp::Orr,
        sz: Sz::W,
        rd: x(12),
        rn: x(12),
        rm: x(14),
        shift: Shift::Lsr,
        amt: 8,
    });
    a.push(Inst::Cbz {
        nz: true,
        sz: Sz::W,
        rt: x(12),
        target: fallback,
    });
    // +24..+32: inline FP disarm (same 12-byte footprint on `+afp` and `!afp`).
    // Hardware FPSR stays live across the boundary; only `+afp` resets FPCR=0.
    a.push(Inst::Cbz {
        nz: false,
        sz: Sz::W,
        rt: x(14),
        target: fp_ready,
    });
    a.push(str32(PReg::ZR, STATE, OFF_FP_ARMED));
    if afp {
        a.push(Inst::MsrFp {
            reg: FpReg::Fpcr,
            rn: PReg::ZR,
        });
    } else {
        a.push(Inst::Nop);
    }
    // +36: .Lfp_ready — save pinned `x23 = RAS_SP` before leaving simulation!
    a.bind(fp_ready);
    a.push(str(RAS_SP_REG, STATE, off(W_RAS_SP)));
    // +40..+44: x15 = &W_POLL; W_IN_SIM = 0 (Release via baseline LRCPC2 `stlur`).
    a.push(Inst::AddImm {
        op: AddOp::Add,
        sz: Sz::X,
        rd: x(15),
        rn: STATE,
        imm12: off(W_POLL) as u16,
        lsl12: false,
    });
    a.push(Inst::St {
        sz: MSz::X,
        rt: PReg::ZR,
        rn: x(15),
        off: (off(W_IN_SIM) - off(W_POLL)) as i32,
        rel: true,
    });
    // +48: spliced `ldr x9, +56` (.Llit_ec_target at +104)
    a.push(Inst::Nop);
    // +52: spliced `ldr x16, +60` (.Llit_entry_thunk at +112)
    a.push(Inst::Nop);
    // +56..+72: prepare entry-thunk ABI (x4 = guest RSP, 16B-aligned SP, LR).
    a.push(mov_sp(x(4), PReg::SP));
    // +60: spliced `ldr lr, island_x64_ret_addr` (PC-relative ±1 MiB)
    a.push(Inst::Nop);
    a.push(Inst::Tbz {
        nz: false,
        rt: x(4),
        bit: 3,
        target: commit_exit,
    });
    // +68: spliced `ldr lr, [x4], #8` (faultable on invalid/guard guest RSP)
    a.push(Inst::Nop);
    a.push(mov_sp(PReg::SP, x(4)));
    // +76: .Lcommit_exit — CpuArea.InSimulation = 0 (RCsc Release), RCsc Acquire doorbell, br x16
    a.bind(commit_exit);
    a.push(ldr(x(17), x(18), TEB_CHPE_CPU_AREA_OFF));
    // +80: spliced `stlrb wzr, [x17]`
    a.push(Inst::Nop);
    // +84: spliced `ldar w17, [x15]` (W_POLL)
    a.push(Inst::Nop);
    // +88: spliced `cbnz w17, ec_late_addr` (PC-relative ±1 MiB)
    a.push(Inst::Nop);
    // +92: br x16
    a.push(Inst::Br(x(16)));
    // +96: .Lfallback — load `guest_rip` into x16 and branch to `ec_slow` trampoline
    a.bind(fallback);
    // +96: spliced `ldr x16, +24` (.Llit_guest_rip at +120)
    a.push(Inst::Nop);
    // +100: spliced `b ec_slow_addr`
    a.push(Inst::Nop);

    let code = a.finish().ok()?;
    if code.len() != 104 {
        return None;
    }
    let mut out = [0u8; DIRECT_EC_STUB];
    out[..104].copy_from_slice(&code);
    out[48..52].copy_from_slice(&ldr_lit64_signed(9, 104 - 48)?.to_le_bytes());
    out[52..56].copy_from_slice(&ldr_lit64_signed(16, 112 - 52)?.to_le_bytes());
    out[60..64].copy_from_slice(&w_ldr_x64_ret.to_le_bytes());
    out[68..72].copy_from_slice(&LDR_LR_X4_POST8.to_le_bytes());
    out[80..84].copy_from_slice(&STLRB_WZR_X17.to_le_bytes());
    out[84..88].copy_from_slice(&LDAR_W17_X15.to_le_bytes());
    out[88..92].copy_from_slice(&w_cbnz_late.to_le_bytes());
    out[96..100].copy_from_slice(&ldr_lit64_signed(16, 120 - 96)?.to_le_bytes());
    out[100..104].copy_from_slice(&b_slow.to_le_bytes());
    out[104..112].copy_from_slice(&ec_target.to_le_bytes());
    out[112..120].copy_from_slice(&entry_thunk_pc.to_le_bytes());
    out[120..128].copy_from_slice(&guest_rip.to_le_bytes());
    Some(out)
}

#[cfg(test)]
mod tests {
    /// Run a [`super::checked_stub`] in a small interpreter of the forms it
    /// emits, with `chk_count` = `count` and the live guest bytes `live`
    /// (`None`: unreadable). Returns where it left (`"slow"`, `"poll"` or
    /// `"fault"`, with the pc of the faulting load) and the new count.
    fn run_stub(
        st: &super::CheckedStub,
        at: u64,
        (guest, len): (u64, usize),
        live: Option<&[u8]>,
        count: u32,
        (slow, poll): (u64, u64),
    ) -> (&'static str, u64, u32) {
        use armor_core::state::CHK_COUNT;
        const STATE: u64 = 0x7000_0000;
        let mut x = [0u64; 32];
        x[28] = STATE;
        let mut chk = count;
        let code_at = at + st.bytes.len() as u64 - super::checked_stub_code_len(len) as u64;
        let mut pc = code_at;
        let word = |a: u64| {
            let o = (a - at) as usize;
            u32::from_le_bytes(st.bytes[o..o + 4].try_into().unwrap())
        };
        let lit = |a: u64| {
            let o = (a - at) as usize;
            u64::from_le_bytes(st.bytes[o..o + 8].try_into().unwrap())
        };
        let sext = |v: u64, bits: u32| (v << (64 - bits)) as i64 >> (64 - bits);
        let and_w16 = super::Inst::LogImm {
            op: super::LogOp::And,
            sz: super::Sz::W,
            rd: super::SCRATCH0,
            rn: super::SCRATCH0,
            imm: u64::from(super::CHECK_BUDGET - 1),
        }
        .encode(0, &|_| 0)
        .unwrap();
        for _ in 0..1000 {
            if pc == slow {
                return ("slow", 0, chk);
            }
            if pc == poll {
                return ("poll", 0, chk);
            }
            let w = word(pc);
            let (rt, rn) = ((w & 31) as usize, ((w >> 5) & 31) as usize);
            let mut next = pc + 4;
            if w & 0x3fc0_0000 == 0x3940_0000 || w & 0x3fe0_0c00 == 0x3840_0000 {
                // ldr / ldur (immediate)
                let size = w >> 30;
                let off = if w & 0x3fc0_0000 == 0x3940_0000 {
                    (((w >> 10) & 0xfff) << size) as i64
                } else {
                    sext(u64::from((w >> 12) & 0x1ff), 9)
                };
                let a = x[rn].wrapping_add(off as u64);
                let n = 1usize << size;
                x[rt] = if rn == 28 {
                    assert_eq!((a, n), (STATE + u64::from(CHK_COUNT), 4));
                    u64::from(chk)
                } else {
                    assert_eq!(rn, 30, "guest loads use x30");
                    let Some(b) = live else {
                        return ("fault", pc, chk);
                    };
                    let o = (a - guest) as usize;
                    assert!(
                        a >= guest && o + n <= len && b.len() == len,
                        "load past the region"
                    );
                    let mut v = [0u8; 8];
                    v[..n].copy_from_slice(&b[o..o + n]);
                    u64::from_le_bytes(v)
                };
            } else if w & 0xffc0_0000 == 0xb900_0000 {
                // str w16, [x28, #CHK_COUNT]
                assert_eq!((rn, ((w >> 10) & 0xfff) * 4), (28, CHK_COUNT));
                chk = x[rt] as u32;
            } else if w & 0xff80_0000 == 0x1100_0000 {
                // add w, w, #imm
                x[rt] = u64::from((x[rn] as u32).wrapping_add((w >> 10) & 0xfff));
            } else if w == and_w16 {
                x[16] &= u64::from(super::CHECK_BUDGET - 1);
            } else if w & 0xff20_fc00 == 0xca00_0000 {
                // eor xd, xn, xm
                x[rt] = x[rn] ^ x[((w >> 16) & 31) as usize];
            } else if w & 0xff00_0000 == 0x5800_0000 {
                // ldr x, literal
                x[rt] = lit(pc.wrapping_add((sext(u64::from((w >> 5) & 0x7ffff), 19) * 4) as u64));
            } else if w & 0x7e00_0000 == 0x3400_0000 {
                // cbz / cbnz
                let v = if w >> 31 != 0 {
                    x[rt]
                } else {
                    x[rt] & 0xffff_ffff
                };
                if (v == 0) != (w & (1 << 24) != 0) {
                    next = pc.wrapping_add((sext(u64::from((w >> 5) & 0x7ffff), 19) * 4) as u64);
                }
            } else if w & 0xfc00_0000 == 0x1400_0000 {
                next = pc.wrapping_add((sext(u64::from(w & 0x3ff_ffff), 26) * 4) as u64);
            } else {
                panic!("unexpected word {w:#010x} at {pc:#x}");
            }
            assert!(
                matches!(rt, 16 | 17 | 30)
                    || w & 0xffc0_0000 == 0xb900_0000
                    || w & 0x7e00_0000 == 0x3400_0000
                    || w & 0xfc00_0000 == 0x1400_0000,
                "writes x{rt}"
            );
            pc = next;
        }
        panic!("no exit");
    }

    /// Every length the stub takes: it never reads outside the region,
    /// passes unchanged bytes to the poll entry, sends any one changed
    /// byte to the slow stub, leaves for the dispatcher once per
    /// `CHECK_BUDGET` entries, and every load that faults has the trap.
    #[test]
    fn checked_stub_checks_every_byte() {
        let (poll, slow) = (0x40_0000u64, 0x40_1000u64);
        let guest = 0x1234_5670_0003u64;
        for len in 1..=super::CHECK_MAX_BYTES {
            let src: alloc::vec::Vec<u8> = (0..len).map(|i| (i * 37 + len) as u8).collect();
            for at in [0x40_2000u64, 0x40_2004] {
                let st = super::checked_stub(at, guest, &src, slow, poll).unwrap();
                assert_eq!(st.bytes.len(), super::checked_stub_len(at, len));
                assert!(st.bytes.len() <= super::checked_stub_max_len(len));
                let r = |live: Option<&[u8]>, count| {
                    run_stub(&st, at, (guest, len), live, count, (slow, poll))
                };
                assert_eq!(r(Some(&src), 5).0, "poll", "len {len}");
                assert_eq!(r(Some(&src), 5).2, 6, "counts the entry");
                assert_eq!(r(Some(&src), super::CHECK_BUDGET - 1).0, "slow", "budget");
                assert_eq!(r(Some(&src), u32::MAX).0, "slow", "wraps to 0");
                for i in 0..len {
                    let mut b = src.clone();
                    b[i] ^= 0x40;
                    assert_eq!(r(Some(&b), 5).0, "slow", "len {len}: byte {i} changed");
                }
                let (how, pc, _) = r(None, 5);
                assert_eq!(how, "fault");
                assert!(st.loads.contains(&((pc - at) as u32)), "fault point");
                // The trap: `movz x17, #Access; ldr x30, [x28, #GLUE_TRAP]; br x30`.
                let w = |o: u32| {
                    u32::from_le_bytes(st.bytes[o as usize..o as usize + 4].try_into().unwrap())
                };
                assert_eq!(
                    w(st.trap + 16),
                    0xd280_0011 | (super::state::Reason::Access as u32) << 5
                );
                assert_eq!(
                    w(st.trap + 20),
                    0xf940_0000 | (super::state::GLUE_TRAP / 8) << 10 | 28 << 5 | 30
                );
                assert_eq!(w(st.trap + 24), 0xd61f_03c0, "br x30");
            }
        }
        assert!(super::checked_stub(0x40_2000, guest, &[], slow, poll).is_none());
        let big = [0u8; super::CHECK_MAX_BYTES + 1];
        assert!(super::checked_stub(0x40_2000, guest, &big, slow, poll).is_none());
    }

    #[test]
    fn glue_encodes() {
        for afp in [true, false] {
            let b = super::build_for(afp).unwrap();
            assert!(
                b.enter == 0
                    && b.exit > 0
                    && b.l2_probe > b.indirect_exit
                    && b.poll >= b.l2_probe
                    && b.trap > b.poll
                    && b.ras_push > b.trap
                    && b.call > b.ras_push
                    && b.ret > b.call
                    && b.arm_fp > b.ret
                    && b.arm_x87 > b.arm_fp
            );
            assert_eq!(b.code.len() % 4, 0);
        }
        // Non-AFP omits FIZ bit extraction (2 fewer instructions each in enter and arm_fp).
        assert_eq!(
            super::build_for(true).unwrap().code.len()
                - super::build_for(false).unwrap().code.len(),
            16
        );
        // Omitting fuel checks saves 4 instructions each in indirect exit, l2_probe and ret (48 bytes).
        assert_eq!(
            super::build_opts(true, true).unwrap().code.len()
                - super::build_opts(true, false).unwrap().code.len(),
            48
        );
        // With `shared_lookup != 0`, asm L2 probe + arm_x87 stay well inside GLUE_AREA (4096 B).
        let with_l2 =
            super::build_full(true, true, false, 0x0000_1234_5678_9000, true, false, true).unwrap();
        assert!(
            with_l2.code.len() <= 2048,
            "glue too large: {}",
            with_l2.code.len()
        );
    }

    #[test]
    fn enter_reads_host_fpsr_only_outside_live_fpsr_mode() {
        for afp in [true, false] {
            let b = super::build_for(afp).unwrap();
            let w = |i: usize| u32::from_le_bytes(b.code[4 * i..4 * i + 4].try_into().unwrap());
            let enter_words = b.exit as usize / 4;
            // `mrs x10, fpsr` in enter must sit right after the live-FPSR
            // `cbnz w13` (and the host FPSR store), so live mode never reads it.
            let mut hits = (0..enter_words).filter(|&i| w(i) == (0xd53b_4420 | 10));
            let i = hits.next().expect("host FPSR read in enter");
            assert!(hits.next().is_none(), "one host FPSR read in enter");
            assert_eq!(w(i - 1) & 0xff00_001f, 0x3500_000d, "cbnz w13 precedes mrs");
            // str x10, [sp, #168]
            assert_eq!(w(i + 1), 0xf900_03e0 | (168 / 8) << 10 | 10, "str x10");
        }
    }

    #[test]
    fn prologue_has_fixed_offsets() {
        let w = |p: &[u8], i: usize| u32::from_le_bytes(p[4 * i..4 * i + 4].try_into().unwrap());
        // `slow` 4 KiB above the prologue: `b` +4096, `cbnz` from +28, `cbz` from +36.
        let (at, slow) = (0x10_0000u64, 0x10_1000u64);
        // No FP: 24 bytes, `b slow` then `poll_entry`; the entry stays 8 mod 16.
        let p_int = super::prologue_for(at, slow, false, None).unwrap();
        let p_int = p_int.bytes();
        assert_eq!(p_int.len(), super::COMPACT_PROLOGUE);
        assert_eq!((16 + p_int.len()) % 16, 8);
        assert_eq!(w(p_int, 0), 0x1400_0000 | (4096 / 4), "b slow");
        assert_eq!(
            w(p_int, 1) & 0xffc0_03ff,
            0xf940_0000 | (28 << 5) | 16,
            "ldr x16"
        );
        assert_eq!(
            w(p_int, 5),
            0xb500_0010 | ((4096 - 20) / 4) << 5,
            "cbnz x16, slow"
        );
        let p_fp = super::prologue_for(at, slow, true, None).unwrap();
        let p_fp = p_fp.bytes();
        assert_eq!(p_fp.len(), super::PROLOGUE);
        assert_eq!(w(p_fp, 1), 0xd503_201f, "nop");
        assert_eq!(w(p_fp, 2), 0xd503_201f, "nop arm_fp_stub");
        assert_eq!(
            w(p_fp, 7),
            0xb500_0010 | ((4096 - 28) / 4) << 5,
            "cbnz x16, slow"
        );
        assert_eq!(
            w(p_fp, 9),
            0x3400_0010 | ((4096 - 36) / 4) << 5,
            "cbz w16, slow"
        );
        // `poll_entry` is `POLL_BACK` before the entry in both, and the last
        // word tells the two apart.
        for (p, fp) in [(p_int, false), (p_fp, true)] {
            let poll = p.len() - super::POLL_BACK[fp as usize];
            assert_eq!(w(p, poll / 4), w(p_int, 1), "ldr x16 at poll_entry");
            assert_eq!(super::prologue_uses_fp(w(p, p.len() / 4 - 1)), fp);
            assert_eq!(super::prologue_len(fp), p.len());
        }
        let p_arm = super::prologue_for(at, slow, true, Some(at - 0x1000)).unwrap();
        let p_arm = p_arm.bytes();
        assert_eq!(w(p_arm, 2) & 0xfc00_0000, 0x9400_0000, "bl arm_fp");
        let back = ((8 - 36) / 4) as u32 & 0x7_ffff;
        assert_eq!(w(p_arm, 9), 0x3400_0010 | back << 5, "cbz w16, arm_fp_stub");
        // No FP: never a `bl arm_fp`, whatever `arm_fp` says.
        let p_noarm = super::prologue_for(at, slow, false, Some(at - 0x1000)).unwrap();
        assert_eq!(p_noarm.bytes(), p_int);
        // `glue.arm_fp` returns to `poll_entry`, its slow path to `b slow`.
        assert_eq!(super::POLL_ENTRY, super::ARM_FP_STUB + 4);
        // `slow` must be above the prologue and within `cbnz` reach.
        assert!(super::prologue_for(at, at - 4, false, None).is_none());
        assert!(super::prologue_for(at, at + (1 << 20) + 28, true, None).is_none());
        assert!(super::prologue_for(at, at + (1 << 20) + 24, true, None).is_some());
        assert!(super::prologue_for(at, at + (1 << 20) + 20, false, None).is_none());
        assert!(super::prologue_for(at, at + (1 << 20) + 16, false, None).is_some());
        for g in [0u64, 0x1000, 0x80_0000_0000, u64::MAX] {
            let s = super::slow_stub(g);
            assert_eq!(
                w(&s, 4) & 0xffc0_03ff,
                0xf940_0000 | (28 << 5) | 30,
                "ldr x30"
            );
            assert_eq!(w(&s, 5), 0xd61f_03c0, "br x30");
        }
        assert_eq!(super::branch(0x1000, 0x1008), Some(0x1400_0002));
        assert_eq!(
            super::branch_like(0x9400_0000, 0x1000, 0x1008),
            Some(0x9400_0002)
        );
        assert_eq!(super::branch_like(0xd503_201f, 0x1000, 0x1008), None);
        assert_eq!(super::branch(0, 1 << 28), None);
        let stub = super::ic_miss_stub(0x100, 0xf0, 0x40).expect("in-range IC stub");
        let sw = |i: usize| u32::from_le_bytes(stub[4 * i..4 * i + 4].try_into().unwrap());
        // +0: ldr x17, #-16; +4: cbnz x17, +16; +8: adr x17, #-200; +20: movz x17, #0; +28: br x30
        assert_eq!(sw(0) & 0xff00_001f, 0x5800_0011, "ldr x17, lit");
        assert_eq!(sw(1), 0xb500_0091, "cbnz x17, +16");
        assert_eq!(sw(2) & 0x9f00_001f, 0x1000_0011, "adr x17, branch");
        assert_eq!(sw(4), 0x1400_0002, "b +8");
        assert_eq!(sw(5), 0xd280_0011, "movz x17, #0");
        assert_eq!(sw(7), 0xd61f_03c0, "br x30");
        assert!(super::ic_miss_stub(0x20_0000, 0, 0).is_none());
        let (tgt, dst) = (0x1234_5678_9abc_def0u64, 0x0000_7ff7_0001_2345u64);
        let mv = super::mxcsr_guard_veneer(tgt, dst);
        let mw = |i: usize| u32::from_le_bytes(mv[4 * i..4 * i + 4].try_into().unwrap());
        assert_eq!(mv.len(), super::MXCSR_GUARD_VENEER);
        assert_eq!(mw(5), 0xd61f_0200, "br x16");
        assert_eq!(mw(8), 0xd61f_03c0, "br x30");
        assert_eq!(u64::from_le_bytes(mv[40..48].try_into().unwrap()), tgt);
        assert_eq!(u64::from_le_bytes(mv[48..56].try_into().unwrap()), dst);
    }

    #[test]
    fn direct_ec_stub_128b_encodes_exact_offsets_for_afp_and_no_afp() {
        let w = |b: &[u8], off: usize| u32::from_le_bytes(b[off..off + 4].try_into().unwrap());
        assert_eq!(super::DIRECT_EC_STUB, 128);
        assert_eq!(super::DIRECT_EC_GUEST_RIP_OFF, 120);
        assert_eq!(
            super::DIRECT_EC_FALLBACK_PATCH,
            0x1400_0018,
            "b +96 (.Lfallback)"
        );

        let island = 0x1_0000_0000u64;
        let ec_slow = island + 80;
        let ec_late = island + 96;
        let x64_ret_slot = island + 112;
        let stub_addr = island + 128;
        let stub_afp = super::direct_ec_stub(
            stub_addr,
            ec_slow,
            ec_late,
            x64_ret_slot,
            0x7ff7_0001_1110,
            0x7ff7_0002_2220,
            0x7ff7_0002_3330,
            true,
        )
        .expect("+afp direct EC stub encodes");
        let stub_no_afp = super::direct_ec_stub(
            stub_addr,
            ec_slow,
            ec_late,
            x64_ret_slot,
            0x7ff7_0001_1110,
            0x7ff7_0002_2220,
            0x7ff7_0002_3330,
            false,
        )
        .expect("!afp direct EC stub encodes");
        assert_eq!(stub_afp.len(), 128);
        assert_eq!(stub_no_afp.len(), 128);

        // Both stubs share identical offsets; only +32 differs (`msr fpcr, xzr` vs `nop`).
        for (stub, is_afp) in [(&stub_afp, true), (&stub_no_afp, false)] {
            assert_eq!(w(stub, 0), 0xd503_201f, "+0: nop CMODX gate");
            assert_eq!(
                w(stub, 4),
                super::DIRECT_EC_SIG,
                "+4: ldr w14, [x28, #OFF_FP_ARMED] signature"
            );
            // +20: cbnz w12, +76 (20 + 76 = 96 = .Lfallback)
            assert_eq!(w(stub, 20), 0x3500_000c | ((76 / 4) << 5));
            // +24: cbz w14, +12 (24 + 12 = 36 = .Lfp_ready)
            assert_eq!(w(stub, 24), 0x3400_000e | ((12 / 4) << 5));
            // +28: str wzr, [x28, #OFF_FP_ARMED]
            assert_eq!(
                w(stub, 28),
                0xb900_0000 | ((super::OFF_FP_ARMED / 4) << 10) | (28 << 5) | 31
            );
            // +32: `msr fpcr, xzr` on +afp, `nop` on !afp
            assert_eq!(w(stub, 32), if is_afp { 0xd51b_441f } else { 0xd503_201f });
            // +36: str x23, [x28, #W_RAS_SP]
            assert_eq!(
                w(stub, 36),
                0xf900_0000 | ((super::off(super::W_RAS_SP) / 8) << 10) | (28 << 5) | 23
            );
            // +44: stlur xzr, [x15, #40] (W_IN_SIM = 0, LRCPC2)
            assert_eq!(w(stub, 44), 0xd900_0000 | (40 << 12) | (15 << 5) | 31);
            // +48: ldr x9, +56 (+104 = ec_target); +52: ldr x16, +60 (+112 = entry_thunk)
            assert_eq!(w(stub, 48), 0x5800_0000 | ((56 / 4) << 5) | 9);
            assert_eq!(w(stub, 52), 0x5800_0000 | ((60 / 4) << 5) | 16);
            // +56: mov x4, sp; +60: ldr lr, (x64_ret_slot - (stub_addr + 60))
            assert_eq!(w(stub, 56), 0x9100_03e4, "mov x4, sp");
            let ret_delta = (x64_ret_slot as i64 - (stub_addr + 60) as i64) >> 2;
            assert_eq!(
                w(stub, 60),
                0x5800_0000 | (((ret_delta as u32) & 0x7_ffff) << 5) | 30
            );
            // +64: tbz x4, #3, +12 (+76 = .Lcommit_exit); +68: ldr lr, [x4], #8; +72: mov sp, x4
            assert_eq!(w(stub, 64), 0x3618_0004 | ((12 / 4) << 5));
            assert_eq!(w(stub, 68), 0xf840_849e, "ldr lr, [x4], #8");
            assert_eq!(w(stub, 72), 0x9100_009f, "mov sp, x4");
            // +76: ldr x17, [x18, #0x1788]; +80: stlrb wzr, [x17]; +84: ldar w17, [x15]
            assert_eq!(
                w(stub, 76),
                0xf940_0000 | ((0x1788 / 8) << 10) | (18 << 5) | 17
            );
            assert_eq!(w(stub, 80), 0x089f_fe3f, "stlrb wzr, [x17]");
            assert_eq!(w(stub, 84), 0x88df_fdf1, "ldar w17, [x15]");
            // +88: cbnz w17, (ec_late - (stub_addr + 88)); +92: br x16
            let late_delta = (ec_late as i64 - (stub_addr + 88) as i64) >> 2;
            assert_eq!(
                w(stub, 88),
                0x3500_0000 | (((late_delta as u32) & 0x7_ffff) << 5) | 17
            );
            assert_eq!(w(stub, 92), 0xd61f_0200, "br x16");
            // +96: ldr x16, +24 (+120 = guest_rip); +100: b ec_slow
            assert_eq!(w(stub, 96), 0x5800_0000 | ((24 / 4) << 5) | 16);
            assert_eq!(
                w(stub, 100),
                super::branch(stub_addr + 100, ec_slow).unwrap()
            );
            // Embedded 8-byte literals
            assert_eq!(
                u64::from_le_bytes(stub[104..112].try_into().unwrap()),
                0x7ff7_0002_2220
            );
            assert_eq!(
                u64::from_le_bytes(stub[112..120].try_into().unwrap()),
                0x7ff7_0002_3330
            );
            assert_eq!(
                u64::from_le_bytes(stub[120..128].try_into().unwrap()),
                0x7ff7_0001_1110
            );
        }
        // Out-of-range island_x64_ret (> ±1 MiB) cleanly returns None.
        assert!(
            super::direct_ec_stub(
                island + (2 << 20),
                ec_slow,
                ec_late,
                x64_ret_slot,
                0x1000,
                0x2000,
                0x3000,
                true
            )
            .is_none()
        );
    }

    /// Execute the 128-byte [`super::direct_ec_stub`] in a small interpreter for
    /// both `+afp` and `!afp`: verifies default `mxcsr == 0x1f80` fast path
    /// (with `OFF_FP_ARMED == 0` skipping `msr fpcr`, and `OFF_FP_ARMED == 2`
    /// clearing `FPCR = 0` on `+afp` only), explicit `ldmxcsr` non-zero sticky
    /// bits (`0x1fa0`) taking `.Lfallback`, x87 bit 8 taking `.Lfallback`,
    /// 8-mod-16 vs 16-aligned SP handling, late doorbell, and CMODX retirement.
    #[test]
    fn direct_ec_stub_128b_behavior_covers_afp_mxcsr_and_fallback() {
        const ISLAND: u64 = 0x1_0000_0000;
        const EC_SLOW: u64 = ISLAND + 80;
        const EC_LATE: u64 = ISLAND + 96;
        const X64_RET_SLOT: u64 = ISLAND + 112;
        const STUB_ADDR: u64 = ISLAND + 128;
        const GUEST_RIP: u64 = 0x7ff7_0001_1110;
        const EC_TARGET: u64 = 0x7ff7_0002_2220;
        const ENTRY_THUNK: u64 = 0x7ff7_0002_3330;
        const X64_RET_VAL: u64 = 0x7ff7_0003_4440;
        const RET_ON_STACK: u64 = 0x7ff7_0009_8765;
        const STATE_BASE: u64 = 0x5000_0000;
        const TEB_BASE: u64 = 0x6000_0000;
        const AREA_BASE: u64 = 0x6001_0000;
        const STACK_8: u64 = 0x7000_0008;
        const STACK_16: u64 = 0x7000_0010;

        #[derive(Debug, PartialEq, Eq)]
        struct Res {
            exit: &'static str,
            pc: u64,
            x9: u64,
            x16: u64,
            lr: u64,
            sp: u64,
            fp_armed: u32,
            fpcr_cleared: bool,
            in_sim: u64,
            area_in_sim: u8,
            ras_sp: u64,
        }

        let run = |stub: &[u8; super::DIRECT_EC_STUB],
                   mxcsr: u32,
                   mut fp_armed: u32,
                   sp_init: u64,
                   doorbell: u32|
         -> Res {
            let mut x = [0u64; 32];
            x[18] = TEB_BASE;
            x[23] = 0x4000_1230;
            x[28] = STATE_BASE;
            x[31] = sp_init;
            let mut in_sim = 1u64;
            let mut area_in_sim = 1u8;
            let mut ras_sp = 0u64;
            let mut fpcr_cleared = false;
            let mut pc = STUB_ADDR;
            let sext = |v: u64, bits: u32| (v << (64 - bits)) as i64 >> (64 - bits);
            for _ in 0..64 {
                if pc == EC_SLOW {
                    return Res {
                        exit: "fallback",
                        pc,
                        x9: x[9],
                        x16: x[16],
                        lr: x[30],
                        sp: x[31],
                        fp_armed,
                        fpcr_cleared,
                        in_sim,
                        area_in_sim,
                        ras_sp,
                    };
                }
                if pc == EC_LATE {
                    return Res {
                        exit: "late",
                        pc,
                        x9: x[9],
                        x16: x[16],
                        lr: x[30],
                        sp: x[31],
                        fp_armed,
                        fpcr_cleared,
                        in_sim,
                        area_in_sim,
                        ras_sp,
                    };
                }
                if pc == ENTRY_THUNK {
                    return Res {
                        exit: "entry_thunk",
                        pc,
                        x9: x[9],
                        x16: x[16],
                        lr: x[30],
                        sp: x[31],
                        fp_armed,
                        fpcr_cleared,
                        in_sim,
                        area_in_sim,
                        ras_sp,
                    };
                }
                let o = (pc - STUB_ADDR) as usize;
                let w = u32::from_le_bytes(stub[o..o + 4].try_into().unwrap());
                let (rt, rn) = ((w & 31) as usize, ((w >> 5) & 31) as usize);
                let mut next = pc + 4;
                if w == 0xd503_201f {
                    // nop
                } else if w == 0xd51b_441f {
                    fpcr_cleared = true;
                } else if w == 0xf840_849e {
                    // ldr lr, [x4], #8
                    assert_eq!(x[4], STACK_8);
                    x[30] = RET_ON_STACK;
                    x[4] += 8;
                } else if w == 0x089f_fe3f {
                    assert_eq!(x[17], AREA_BASE);
                    area_in_sim = 0;
                } else if w == 0x88df_fdf1 {
                    assert_eq!(x[15], STATE_BASE + u64::from(super::off(super::W_POLL)));
                    x[17] = u64::from(doorbell);
                } else if w == 0xd61f_0200 {
                    next = x[16];
                } else if w & 0xffc0_0000 == 0xb940_0000 {
                    let off = ((w >> 10) & 0xfff) * 4;
                    assert_eq!(rn, 28);
                    x[rt] = if off == super::OFF_FP_ARMED {
                        u64::from(fp_armed)
                    } else if off == super::state::MXCSR {
                        u64::from(mxcsr)
                    } else {
                        panic!("unexpected 32-bit ldr off {off:#x}");
                    };
                } else if w & 0xffc0_0000 == 0xb900_0000 {
                    let off = ((w >> 10) & 0xfff) * 4;
                    assert_eq!((rn, rt, off), (28, 31, super::OFF_FP_ARMED));
                    fp_armed = 0;
                } else if w & 0xffc0_0000 == 0xf900_0000 {
                    let off = ((w >> 10) & 0xfff) * 8;
                    assert_eq!((rn, rt, off), (28, 23, super::off(super::W_RAS_SP)));
                    ras_sp = x[23];
                } else if w & 0xffc0_0000 == 0xf940_0000 {
                    let off = ((w >> 10) & 0xfff) * 8;
                    assert_eq!((rn, off), (18, 0x1788));
                    x[rt] = AREA_BASE;
                } else if w & 0xffe0_0c00 == 0xd900_0000 {
                    // stlur xzr, [x15, #40]
                    let imm9 = sext(u64::from((w >> 12) & 0x1ff), 9);
                    assert_eq!((rn, rt, imm9), (15, 31, 40));
                    assert_eq!(x[15], STATE_BASE + u64::from(super::off(super::W_POLL)));
                    in_sim = 0;
                } else if w & 0xff80_0000 == 0x9100_0000 {
                    let imm12 = u64::from((w >> 10) & 0xfff);
                    x[rt] = x[rn].wrapping_add(imm12);
                } else if w == 0x5219_156c {
                    // eor w12, w11, #0x1f80
                    x[12] = (x[11] ^ 0x1f80) & 0xffff_ffff;
                } else if w & 0xff20_0000 == 0x2a00_0000 {
                    // orr w12, w12, w14, lsr #8
                    let rm = ((w >> 16) & 31) as usize;
                    let amt = (w >> 10) & 63;
                    x[rt] = ((x[rn] as u32) | ((x[rm] as u32) >> amt)) as u64;
                } else if w & 0xff00_0000 == 0x5800_0000 {
                    let target =
                        pc.wrapping_add((sext(u64::from((w >> 5) & 0x7_ffff), 19) * 4) as u64);
                    x[rt] = if target == X64_RET_SLOT {
                        X64_RET_VAL
                    } else {
                        let lo = (target - STUB_ADDR) as usize;
                        u64::from_le_bytes(stub[lo..lo + 8].try_into().unwrap())
                    };
                } else if w & 0x7e00_0000 == 0x3400_0000 {
                    let v = x[rt] & 0xffff_ffff;
                    if (v == 0) != ((w & (1 << 24)) != 0) {
                        next =
                            pc.wrapping_add((sext(u64::from((w >> 5) & 0x7_ffff), 19) * 4) as u64);
                    }
                } else if w & 0x7f00_0000 == 0x3600_0000 {
                    let bit = (w >> 19) & 31;
                    if ((x[rt] >> bit) & 1) == 0 {
                        next = pc.wrapping_add((sext(u64::from((w >> 5) & 0x3fff), 14) * 4) as u64);
                    }
                } else if w & 0xfc00_0000 == 0x1400_0000 {
                    next = pc.wrapping_add((sext(u64::from(w & 0x3ff_ffff), 26) * 4) as u64);
                } else {
                    panic!("unexpected word {w:#010x} at offset {o}");
                }
                pc = next;
            }
            panic!("direct_ec_stub did not terminate");
        };

        for afp in [true, false] {
            let stub = super::direct_ec_stub(
                STUB_ADDR,
                EC_SLOW,
                EC_LATE,
                X64_RET_SLOT,
                GUEST_RIP,
                EC_TARGET,
                ENTRY_THUNK,
                afp,
            )
            .unwrap();
            // 1. Default mxcsr 0x1f80, armed SSE (`OFF_FP_ARMED = 2`), 8-mod-16 SP:
            //    pops return addr, clears `fp_armed`, clears `FPCR` iff `+afp`.
            let r = run(&stub, 0x1f80, 2, STACK_8, 0);
            assert_eq!(r.exit, "entry_thunk");
            assert_eq!(
                (r.x9, r.x16, r.lr, r.sp),
                (EC_TARGET, ENTRY_THUNK, RET_ON_STACK, STACK_16)
            );
            assert_eq!(
                (r.fp_armed, r.fpcr_cleared, r.in_sim, r.area_in_sim),
                (0, afp, 0, 0)
            );
            assert_eq!(r.ras_sp, 0x4000_1230);

            // 2. Default mxcsr 0x1f80, unarmed (`OFF_FP_ARMED = 0`), 16B-aligned SP:
            //    loads `ARMOR_X64_RET` from `ISLAND_HDR`, skips `msr fpcr` even on `+afp`.
            let r = run(&stub, 0x1f80, 0, STACK_16, 0);
            assert_eq!(r.exit, "entry_thunk");
            assert_eq!((r.lr, r.sp, r.fpcr_cleared), (X64_RET_VAL, STACK_16, false));

            // 3. Explicit `ldmxcsr(0x1fa0)` (non-zero sticky bit): MUST take `.Lfallback`!
            let r = run(&stub, 0x1fa0, 2, STACK_8, 0);
            assert_eq!((r.exit, r.x16, r.in_sim), ("fallback", GUEST_RIP, 1));

            // 4. x87 lazy FP armed (`0x0100`): MUST take `.Lfallback`!
            let r = run(&stub, 0x1f80, 0x0100, STACK_8, 0);
            assert_eq!((r.exit, r.x16, r.in_sim), ("fallback", GUEST_RIP, 1));

            // 5. Late suspend doorbell set: branches directly to `EC_LATE`.
            let r = run(&stub, 0x1f80, 0, STACK_8, 1);
            assert_eq!((r.exit, r.area_in_sim, r.in_sim), ("late", 0, 0));

            // 6. CMODX retired (`+0` patched to `DIRECT_EC_FALLBACK_PATCH`): routes to `.Lfallback`.
            let mut retired = stub;
            retired[0..4].copy_from_slice(&super::DIRECT_EC_FALLBACK_PATCH.to_le_bytes());
            let r = run(&retired, 0x1f80, 0, STACK_8, 0);
            assert_eq!((r.exit, r.x16, r.in_sim), ("fallback", GUEST_RIP, 1));
        }
    }
}
