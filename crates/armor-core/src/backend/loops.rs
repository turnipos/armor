//! In-region inner loops (`Options.in_region_loops`) and preheader LICM:
//! - Detects single-block and multi-block forward DAG regions with one or more
//!   back-edges targeting `region_pc` (`Block(0)`) and invariant net `RSP` (I2).
//! - Emits a zero-`NZCV`-clobber loop preheader initializing `LOOP_CHUNK = 64`
//!   trip count (or bit-exact clamped `fuel` chunk when `fuel_poll`), hoisted
//!   `enter_x87_fp`, loop-invariant `Const`/`ReadHost` values, loop-invariant
//!   `is_aligned16` proofs, and loop-carried `ymm_hi` / x87 `ST(0..7)` NEON homes.
//! - Keeps loop-carried guest GPRs, XMMs, YMM high halves, and x87 `ST` slots in
//!   registers across back-edges with zero hot `PF`/`AF`/`cfinv` whenever entry
//!   flags are dead on the hot path (reconstructing cold `FaultStub`/`Trap`/yield
//!   flags lazily), yielding cleanly to `region_pc` every 64 iterations.

use super::a64::{
    AddOp, AluOp, BfOp, Cond, CsOp, Inst, Label, LogOp, MSz, MovOp, PReg, Shift, Sz, VLog,
    mov_imm_seq,
};
use super::lower::{Form, Lower, SpState, X87FpEnv, imm12, push_trap, sz_of};
use super::{HOMES, MInst, Reg, SCRATCH0, SCRATCH1, STATE, ZR};
use crate::Error;
use crate::ir::{
    BinOp, Block, Cast, Cc, ExitKind, ExitState, Flag, FlagOp, FlagSet, Gpr, HostReg, IntCc, Op,
    Ordering, Term, TrapKind, Ty, UnOp, Value, X87Ctrl, X87Snapshot, X87UnOp,
};
use crate::policy::{PROOF_FRAME_SLOT, PROOF_READONLY_PAGE, Provenance};
use crate::state::{self, Reason};
use alloc::boxed::Box;
use alloc::format;
use alloc::vec;
use alloc::vec::Vec;

/// Maximum in-region loop iterations before yielding when `fuel_poll` is active.
pub(super) const LOOP_CHUNK: u16 = 64;
/// Maximum in-region loop iterations before yielding on a `Checked` SMC page
/// when `fuel_poll` is off: 512 iterations amortizes `checked_stub` 8× while
/// keeping cross-thread rewrite visibility sub-microsecond (~150–300 ns).
pub(super) const LOOP_CHUNK_CHECKED: u16 = 512;
/// Maximum in-region loop iterations before yielding when `fuel_poll` and
/// `checked_loop` are both off: 4096 = `1 << 12`, encoding in one `movz` and
/// one `sub w, w, #1, lsl #12` while amortizing preheader/x87/yield cost 64x.
pub(super) const LOOP_CHUNK_FAST: u16 = 4096;

/// Reusable scratch buffers for [`Lower::detect_loop`] and loop analyses.
#[derive(Default)]
pub(super) struct LoopBufs {
    seen: Vec<(u32, FlagSet)>,
    seen_gen: u32,
    work: Vec<(Value, FlagSet)>,
    cold_trap: Vec<bool>,
    in_loop_pcs: Vec<u64>,
    needs_const_reg: Vec<bool>,
    hosts: Vec<Value>,
    consts: Vec<Value>,
    seen_const: Vec<(u64, Sz)>,
    def_block: Vec<usize>,
    skipped_brif: Vec<bool>,
    to_dec: Vec<(Value, Value)>,
    deferred: Vec<bool>,
    in_b0: Vec<bool>,
    post_bound: Vec<bool>,
    in_live: Vec<bool>,
    post_pure_b0: Vec<bool>,
    out_live: Vec<bool>,
    x87_work: Vec<u32>,
}

/// How cold `FaultStub` / `Trap` / yield sites reconstruct `PF`/`AF` from
/// post-iteration guest `HOMES` without clobbering `NZCV`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum ColdFlagRecon {
    /// `FlagOp::Logic`: `PF` from low byte of `HOMES[gpr]` (`AF` undefined).
    Logic { gpr: u8 },
    /// `FlagOp::Logic` of `And(gpr, mask)`: `PF` from `(HOMES[gpr] & mask) as u8` (`AF` undefined).
    LogicMask { gpr: u8, mask: u8 },
    /// `FlagOp::Add`/`Sub` with constant `k` and result in `HOMES[gpr]`.
    ArithImm { gpr: u8, k: u64, sub: bool },
    /// `FlagOp::Add`/`Sub` with `a` in `HOMES[ga]` and `b` in `HOMES[gb]` or constant `kb`.
    ArithRegs {
        ga: u8,
        gb: Option<u8>,
        kb: u64,
        sub: bool,
    },
}

/// How cold `FaultStub` / `Trap` / yield sites reconstruct `NZCV.C` (x86 `CF`)
/// while preserving `N`, `Z`, and `V`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum ColdCfRecon {
    /// `CF` comes from the same `fl_nzv` currently in `NZCV` (`invert` = needs `cfinv`).
    FromNzcv { invert: bool },
    /// `CF` is preserved from loop entry (`ef`), saved in `LoopInfo.entry_nzcv` (bit 29).
    EntryCf,
    /// `CF = 0` (e.g. `FlagOp::Logic` produced the merged `CF`).
    Zero,
    /// `CF` from 32/64-bit `Add`/`Sub` with constant `k` and result in `HOMES[gpr]`.
    ArithImm { gpr: u8, k: u64, sub: bool, sz: Sz },
    /// `CF` from 32/64-bit `Add`/`Sub` with `a` in `HOMES[ga]` and `b` in `HOMES[gb]` or `kb`.
    ArithRegs {
        ga: u8,
        gb: Option<u8>,
        kb: u64,
        sub: bool,
        sz: Sz,
    },
}

/// How status flags are maintained across in-region back-edges.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum LoopFlags {
    /// `Op::GetFlags` is dead everywhere (hot and cold): 0 hot flag work on back-edge.
    Dead,
    /// `Op::GetFlags` is dead hot and no cold site needs `PF` or `AF`: normalize `NZCV`
    /// to `Form::Add` on back-edges with 0 `PF`/`AF` stores.
    NzcvOnly,
    /// `Op::GetFlags` is dead on the hot path and only referenced by cold fault/trap
    /// sites whose reconstruction GPRs are unmodified: 0 hot `PF`/`AF`/`cfinv`.
    DeferredCold {
        fl_nzv: Value,
        expected_form: Form,
        recon: Option<ColdFlagRecon>,
        cf_recon: ColdCfRecon,
    },
    /// Entry flags are live hot or cold reconstruction is ineligible: full `flags_edge`.
    Full,
}

/// A 16-byte or 32-byte alignment `#GP` check in `Block(0)` proven loop-invariant
/// and safe to hoist into the loop preheader (`I3`-exact).
pub(super) struct PreheaderAlignCheck {
    pub trap_pc: u64,
    pub mask: u8,
    pub key: super::lower::AlignKey,
    pub key16: super::lower::AlignKey,
    pub gpr_terms: Vec<(u8, u8)>,
}

/// Loop-carried x87 stack slots (`ST(0..7)`) and deferred `FSW`/`FTW` updates for
/// pure-x87 single-body inner loops (`has_pure_x87_body`, `top_delta == 0`), both
/// unpinned (register-kept `st_homes`) and pinned (`f.x87_pinned()`, control-word deferral).
pub(super) struct LoopX87 {
    /// Entry `GetX87Ctrl(Fsw)` in `Block(0)`, if present (skipped on hot path).
    pub fsw0: Option<Value>,
    /// `base_top = (Zext(fsw0) >> 11) & 7` value in `Block(0)` (`None` when pinned).
    pub base_top_val: Option<Value>,
    /// Entry `GetX87Ctrl(Ftw)` in `Block(0)`, if present (skipped on hot path).
    pub ftw0: Option<Value>,
    /// Entry/flush `GetX87Ctrl(MmxMask)` in `Block(0)`, if present (skipped on hot path).
    pub mmx0: Option<Value>,
    /// Deferred `SetX87Ctrl(Fsw|FswSticky, fsw_end)` preserving `TOP`: `(set_inst, fsw_end, clear_mask)`.
    pub defer_fsw: Option<(Value, Value, u16)>,
    /// Deferred idempotent `SetX87Ctrl(Ftw, ftw_end)`: `(set_inst, ftw_end, clear_mask, set_mask)`.
    pub defer_ftw: Option<(Value, Value, u16, u16)>,
    /// Deferred constant `SetX87Ctrl(Fip, const_ip)`: `(set_inst, ip)`.
    pub defer_fip: Option<(Value, u64)>,
    /// Deferred idempotent `SetX87Ctrl(MmxMask, mmx_end)`: `(set_inst, mmx_end, clear_mask)` (`0xff` = zero).
    pub defer_mmx: Option<(Value, Value, u8)>,
    /// Read-only x87 slots `(rel_slot, all_get_vals)` hoisted once in preheader into locked NEON regs.
    pub ro_slots: Vec<(u8, Vec<Value>)>,
    /// Written x87 slots `(rel_slot, home_preg, set_inst, end_val)` kept in pinned NEON `v16..v23`.
    pub st_homes: Vec<(u8, PReg, Value, Value)>,
    /// Map each `GetX87St` value in `Block(0)` of a written slot to `(rel_slot, home_preg)`.
    pub get_st_home: Vec<(Value, u8, PReg)>,
}

/// Limit operand of a preheader-clamped counted loop (`CountedChunk`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum CountedLimit {
    Gpr(u8),
    Const(u64),
}

/// Canonical continuation condition of a preheader-clamped counted loop.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum CountedKind {
    /// `iv_next != limit` (power-of-two `|step|`).
    Ne,
    /// `iv_next < limit` unsigned (`step > 0`).
    Ult,
    /// `iv_next <= limit` unsigned (`step > 0`).
    Ule,
    /// `iv_next > limit` unsigned (`step < 0`).
    Ugt,
    /// `iv_next >= limit` unsigned (`step < 0`).
    Uge,
    /// `iv_next < limit` signed (`step > 0`).
    Slt,
    /// `iv_next <= limit` signed (`step > 0`).
    Sle,
    /// `iv_next > limit` signed (`step < 0`).
    Sgt,
    /// `iv_next >= limit` signed (`step < 0`).
    Sge,
}

/// Preheader-clamped counted loop eliminating per-iteration `trip` decrement
/// (`sub w9, #1; cbnz w9`) by clamping `limit` to `<= chunk` iterations in the preheader.
pub(super) struct CountedChunk {
    pub be_bi: usize,
    pub exit_bi: usize,
    pub exit_before_be: bool,
    pub fl_src: Value,
    pub cond: Value,
    pub iv_gpr: u8,
    pub iv0_val: Value,
    pub iv_next: Value,
    pub lim_val: Value,
    pub lim: CountedLimit,
    pub iv_on_left: bool,
    pub kind: CountedKind,
    pub sz: Sz,
    pub step: i64,
    pub is_result_cmp: bool,
    /// When `is_result_cmp` and `exit_bi` reads `fl_src`, `Some((is_sub, af_nonzero))`:
    /// at `exit_bi` (`iv_next == 0`), `subs zr, iv, #0` already left exact zero-result
    /// `NZCV` (`N=0, Z=1, C=1, V=0`) for both `Sub(k, k)` (`Form::Sub`) and
    /// `Add(-k, k)` (`Form::Add`), so `leave_loop_to_post(exit_bi)` stores exact
    /// `PF=0`/`AF` and marks `fl_src` stored without reading `iv0_val`.
    pub result_exit_flags: Option<(bool, bool)>,
    pub needs_iv_init: bool,
    pub chunk_limit: Reg,
    pub iv_init: Option<Reg>,
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum HoistAddr {
    Const(u64),
    Frame { gpr: u8, off: i32, wrap32: bool },
}

pub(super) struct HoistLoad {
    pub rep: Value,
    pub addr: HoistAddr,
    pub ty: Ty,
    pub is_x87_fp: bool,
    pub shufb_only: bool,
    pub dups: Vec<Value>,
}

/// Metadata for an active in-region loop lowering.
pub(super) struct LoopInfo {
    pub in_loop: Vec<bool>,
    pub is_backedge: Vec<bool>,
    pub loop_top: Label,
    pub trip: u32,
    pub trip_sz: Sz,
    pub fuel_base: Option<Reg>,
    pub counted: Option<CountedChunk>,
    pub flags: LoopFlags,
    pub entry_flags: Option<Value>,
    /// Preheader-saved `NZCV` (used when `ColdCfRecon::EntryCf` is active).
    pub entry_nzcv: Option<Reg>,
    pub hoist_x87_fp: bool,
    pub x87_env: Option<X87FpEnv>,
    pub x87: Option<LoopX87>,
    pub preheader_align: Vec<PreheaderAlignCheck>,
    /// Unconditional mod-16/32 loop-invariant alignment checks after any earlier access;
    /// on mismatch the preheader jumps to `unaligned_fallback` (preserving exact `I3` ordering).
    pub deferred_align: Vec<PreheaderAlignCheck>,
    pub backedge_unwritten: Vec<PReg>,
    pub hoist_vals: Vec<Value>,
    /// Preheader-hoisted `PROOF_READONLY_PAGE` constant-address and unaliased
    /// `PROOF_FRAME_SLOT` `Plain` loads.
    pub hoist_ro_loads: Vec<HoistLoad>,
    /// Loop-carried `ymm_hi[n]` halves kept in physical NEON homes `v16..v25` across back-edges.
    pub ymm_homes: Vec<(u8, PReg)>,
    /// Bitmask of `ymm_hi[n]` halves written exclusively with `vzero` on every back-edge
    /// and never read inside the loop: elided from `ymm_homes` and zeroed lazily on exit/yield.
    pub ymm_zero_mask: u16,
    /// Subset of `ymm_zero_mask` left `None` on at least one `!in_loop` exit or snapshot.
    pub post_unwritten_ymm_zero: u16,
    /// Loop-invariant `GetYmmHi(m)` values hoisted into preheader NEON registers (`v16..v30`).
    pub hoist_ymm_hi: Vec<(Value, u8)>,
    /// Subset of `ymm_homes` left `None` on at least one `!in_loop` exit or snapshot.
    pub post_unwritten_ymm: Vec<(u8, PReg)>,
    /// Non-AFP hosts (`!afp`): loop-carried scalar XMMs `(xmm_idx, esz, preheader_save_vreg)` whose entry
    /// upper lanes are saved once in the preheader and restored only on cold exits/faults/yields.
    pub saved_scalar_xmm: Vec<(u8, u8, Reg)>,
    /// Non-AFP hosts (`!afp`): `in_loop`-defined scalar values whose upper lanes are demanded
    /// by `!in_loop` consumers and restored once inside `leave_loop_to_post()`.
    pub post_restore_upper: Vec<(Value, u8, super::lower::UpperSrc)>,
    /// Preheader-hoisted `pshufb` masks `(xmm_idx, masked_vreg)` for loop-invariant `GetXmm(x)` indices.
    pub shufb_masks: Vec<(u8, Reg)>,
}

impl Default for LoopInfo {
    fn default() -> Self {
        Self {
            in_loop: Vec::new(),
            is_backedge: Vec::new(),
            loop_top: Label(0),
            trip: 0,
            trip_sz: Sz::W,
            fuel_base: None,
            counted: None,
            flags: LoopFlags::Dead,
            entry_flags: None,
            entry_nzcv: None,
            hoist_x87_fp: false,
            x87_env: None,
            x87: None,
            preheader_align: Vec::new(),
            deferred_align: Vec::new(),
            backedge_unwritten: Vec::new(),
            hoist_vals: Vec::new(),
            hoist_ro_loads: Vec::new(),
            ymm_homes: Vec::new(),
            ymm_zero_mask: 0,
            post_unwritten_ymm_zero: 0,
            hoist_ymm_hi: Vec::new(),
            post_unwritten_ymm: Vec::new(),
            saved_scalar_xmm: Vec::new(),
            post_restore_upper: Vec::new(),
            shufb_masks: Vec::new(),
        }
    }
}

impl Lower<'_> {
    /// Inspect `self.f` after `analyse()` and build [`LoopInfo`] when the region
    /// is eligible for in-region inner-loop compilation.
    #[inline(never)]
    pub(super) fn detect_loop(&mut self, preds_list: &[Vec<usize>]) -> Option<Box<LoopInfo>> {
        let f = self.f;
        let nb = f.blocks.len();
        // Side-exit x87 payloads only exist in regions without a back-edge;
        // code for one `TOP` can't run an iteration that starts at another.
        if nb == 0
            || !f.x87_exits.is_empty()
            || (f.x87_guard && f.x87_top_moves)
            || !f.blocks.iter().any(|b| {
                matches!(
                    b.term,
                    Some(Term::Exit {
                        kind: ExitKind::Direct {
                            target,
                            backedge: true,
                        },
                        ..
                    }) if target == f.pc
                )
            })
        {
            return None;
        }

        // Reuse the pooled `Box<LoopInfo>` and its backing `Vec`s (0 allocs steady-state).
        let mut li = self
            .loop_info_pool
            .take()
            .unwrap_or_else(|| Box::new(LoopInfo::default()));
        li.is_backedge.clear();
        li.is_backedge.resize(nb, false);
        li.in_loop.clear();
        li.in_loop.resize(nb, false);
        li.backedge_unwritten.clear();
        li.ymm_homes.clear();
        li.hoist_ymm_hi.clear();
        li.post_unwritten_ymm.clear();
        li.preheader_align.clear();
        li.deferred_align.clear();
        li.hoist_vals.clear();
        li.hoist_ro_loads.clear();
        li.saved_scalar_xmm.clear();
        li.post_restore_upper.clear();
        li.shufb_masks.clear();
        li.x87 = None;
        li.counted = None;
        li.x87_env = None;
        li.fuel_base = None;
        li.entry_nzcv = None;

        // 1. Collect all direct back-edges targeting `f.pc` (Block(0)) — zero `unsafe`, zero alloc <= 16.
        let mut is_backedge = core::mem::take(&mut li.is_backedge);
        let mut in_loop = core::mem::take(&mut li.in_loop);
        let mut backedge_unwritten = core::mem::take(&mut li.backedge_unwritten);
        let mut ymm_homes = core::mem::take(&mut li.ymm_homes);
        let mut hoist_ymm_hi = core::mem::take(&mut li.hoist_ymm_hi);
        let mut post_unwritten_ymm = core::mem::take(&mut li.post_unwritten_ymm);
        let mut hoist_vals = core::mem::take(&mut li.hoist_vals);

        let mut backedges_idx = [0usize; 16];
        let mut n_be = 0usize;
        let mut backedges_overflow: Vec<(usize, &ExitState)> = Vec::new();
        let state_of = |bi: usize| -> &ExitState {
            match &f.blocks[bi].term {
                Some(Term::Exit { state, .. }) => state,
                _ => unreachable!(),
            }
        };
        for (bi, b) in f.blocks.iter().enumerate() {
            if let Some(Term::Exit {
                kind:
                    ExitKind::Direct {
                        target,
                        backedge: true,
                    },
                state,
            }) = &b.term
                && *target == f.pc
            {
                is_backedge[bi] = true;
                if n_be < backedges_idx.len() && backedges_overflow.is_empty() {
                    backedges_idx[n_be] = bi;
                    n_be += 1;
                } else {
                    if backedges_overflow.is_empty() {
                        backedges_overflow.reserve(n_be + 1);
                        for &bbi in &backedges_idx[..n_be] {
                            backedges_overflow.push((bbi, state_of(bbi)));
                        }
                    }
                    backedges_overflow.push((bi, state));
                }
            }
        }
        if n_be == 0 {
            li.is_backedge = is_backedge;
            li.in_loop = in_loop;
            li.backedge_unwritten = backedge_unwritten;
            li.ymm_homes = ymm_homes;
            li.hoist_ymm_hi = hoist_ymm_hi;
            li.post_unwritten_ymm = post_unwritten_ymm;
            li.hoist_vals = hoist_vals;
            self.loop_info_pool = Some(li);
            return None;
        }
        let first_state = state_of(backedges_idx[0]);
        let mut backedges_inline = [(0usize, first_state); 16];
        if backedges_overflow.is_empty() {
            for k in 0..n_be {
                let bbi = backedges_idx[k];
                backedges_inline[k] = (bbi, state_of(bbi));
            }
        }
        let backedges: &[(usize, &ExitState)] = if backedges_overflow.is_empty() {
            &backedges_inline[..n_be]
        } else {
            &backedges_overflow
        };

        // 2. Compute `in_loop`: every block that can reach a back-edge to `f.pc`.
        let mut stack_buf = [0usize; 32];
        let mut sp = 0usize;
        let mut stack_vec: Vec<usize> = Vec::new();
        for &(bi, _) in backedges {
            if sp < stack_buf.len() && stack_vec.is_empty() {
                stack_buf[sp] = bi;
                sp += 1;
            } else {
                if stack_vec.is_empty() {
                    stack_vec.extend_from_slice(&stack_buf[..sp]);
                }
                stack_vec.push(bi);
            }
        }
        loop {
            let bi = if !stack_vec.is_empty() {
                stack_vec.pop().unwrap()
            } else if sp > 0 {
                sp -= 1;
                stack_buf[sp]
            } else {
                break;
            };
            if core::mem::replace(&mut in_loop[bi], true) {
                continue;
            }
            for &p in &preds_list[bi] {
                if !in_loop[p] {
                    if sp < stack_buf.len() && stack_vec.is_empty() {
                        stack_buf[sp] = p;
                        sp += 1;
                    } else {
                        if stack_vec.is_empty() {
                            stack_vec.extend_from_slice(&stack_buf[..sp]);
                        }
                        stack_vec.push(p);
                    }
                }
            }
        }
        if !in_loop[0] {
            li.is_backedge = is_backedge;
            li.in_loop = in_loop;
            li.backedge_unwritten = backedge_unwritten;
            li.ymm_homes = ymm_homes;
            li.hoist_ymm_hi = hoist_ymm_hi;
            li.post_unwritten_ymm = post_unwritten_ymm;
            li.hoist_vals = hoist_vals;
            self.loop_info_pool = Some(li);
            return None;
        }

        // 3. Reject forbidden instructions inside the loop body and non-zero RSP delta (I2).
        let mut has_x87_fp = false;
        let mut has_x87_blocker = false;
        let mut rejected = false;
        for (bi, b) in f.blocks.iter().enumerate() {
            if !in_loop[bi] {
                continue;
            }
            for &v in &b.insts {
                match f.op(v) {
                    Op::SetMxcsr(_) | Op::SetSegBase(_, _) => {
                        rejected = true;
                        break;
                    }
                    Op::X87Bin { .. } | Op::X87Cmp { .. } | Op::X87CmpCond { .. } => {
                        has_x87_fp = true
                    }
                    Op::X87Un { op, .. } if !matches!(op, X87UnOp::Abs | X87UnOp::Neg) => {
                        has_x87_fp = true;
                    }
                    Op::GetMxcsr
                    | Op::FBin { .. }
                    | Op::FSqrt { .. }
                    | Op::FRound { .. }
                    | Op::FRecip { .. }
                    | Op::FCvt { .. }
                    | Op::FFromInt { .. }
                    | Op::FToInt { .. }
                    | Op::FCvtV { .. }
                    | Op::FCmpMask { .. }
                    | Op::FFma { .. }
                    | Op::FCvtPsToPh { .. }
                    | Op::FDenorm { .. }
                    | Op::FDenorm3 { .. }
                    | Op::FCheckXm { .. }
                    | Op::Flags {
                        op: crate::ir::FlagOp::FCmp { .. },
                        ..
                    }
                    | Op::SetX87Ctrl(X87Ctrl::Fcw, _) => {
                        has_x87_blocker = true;
                    }
                    _ => {}
                }
            }
            if rejected {
                break;
            }
        }
        if !rejected {
            for &(_, state) in backedges {
                let want = self.canonical_rsp(state.gpr[Gpr::RSP.0 as usize]);
                if self.sp_delta(want, SpState::Entry) != Some(0) {
                    rejected = true;
                    break;
                }
            }
        }
        if rejected {
            li.is_backedge = is_backedge;
            li.in_loop = in_loop;
            li.backedge_unwritten = backedge_unwritten;
            li.ymm_homes = ymm_homes;
            li.hoist_ymm_hi = hoist_ymm_hi;
            li.post_unwritten_ymm = post_unwritten_ymm;
            li.hoist_vals = hoist_vals;
            self.loop_info_pool = Some(li);
            return None;
        }

        // 4. Homes left unwritten on at least one back-edge must stay reserved across the loop.
        for (g, &home) in HOMES.iter().enumerate() {
            if g == Gpr::RSP.0 as usize || super::dead_gpr(f, g) {
                continue;
            }
            if backedges.iter().any(|(_, st)| st.gpr[g].is_none()) {
                backedge_unwritten.push(home);
            }
        }
        for x in 0..16u8 {
            if super::dead_xmm(f, x as usize) {
                continue;
            }
            if backedges.iter().any(|(_, st)| st.xmm[x as usize].is_none()) {
                backedge_unwritten.push(PReg::v(x));
            }
        }
        if f.x86 && !self.x87_mem {
            for p in 0..8u8 {
                if backedges.iter().any(|(_, st)| st.x87[p as usize].is_none()) {
                    backedge_unwritten.push(super::lower::x87_home(p));
                }
            }
        }

        // 4b. Assign up to 10 loop-carried `ymm_hi[n]` halves to NEON homes `v16..v25`
        //     so AVX/AVX2 loops keep `(lo, hi)` pairs in registers with 0 `CpuState` spills.
        //     128-bit VEX ops write `vzero` to `ymm_hi[y]` on every back-edge: never pin a
        //     NEON register for a known-zero half (zero lazily via `ymm_zero_mask` on exit/yield).
        let mut ymm_zero_mask: u16 = 0;
        let mut ymm_written = [false; 16];
        for y in 0..16u8 {
            let written = backedges
                .iter()
                .any(|(_, st)| st.ymm_hi[y as usize].is_some_and(|v| f.op(v) != Op::GetYmmHi(y)));
            ymm_written[y as usize] = written;
            if !written {
                continue;
            }
            let all_zero = backedges
                .iter()
                .all(|(_, st)| st.ymm_hi[y as usize].is_some_and(|v| self.is_zero_v128(v)));
            if all_zero {
                let read_in_loop = f.blocks.iter().enumerate().any(|(bi, b)| {
                    in_loop[bi]
                        && b.insts
                            .iter()
                            .any(|&v| self.live(v) && f.op(v) == Op::GetYmmHi(y))
                });
                if !read_in_loop {
                    ymm_zero_mask |= 1 << y;
                    continue;
                }
            }
            if ymm_homes.len() < 10 {
                let home = PReg::v(16 + ymm_homes.len() as u8);
                ymm_homes.push((y, home));
                if backedges
                    .iter()
                    .any(|(_, st)| st.ymm_hi[y as usize].is_none())
                {
                    backedge_unwritten.push(home);
                }
            }
        }
        // Hoist loop-invariant `GetYmmHi(m)` values in `Block(0)` into remaining `v16..v26`.
        let hoist_ymm_budget = 11usize.saturating_sub(ymm_homes.len());
        if hoist_ymm_budget > 0 {
            for &v in &f.blocks[0].insts {
                if hoist_ymm_hi.len() >= hoist_ymm_budget {
                    break;
                }
                if self.live(v)
                    && let Op::GetYmmHi(m) = f.op(v)
                    && !ymm_written[m as usize]
                    && !hoist_ymm_hi.iter().any(|&(_, existing)| existing == m)
                {
                    hoist_ymm_hi.push((v, m));
                }
            }
        }
        // Track which `ymm_homes` are left `None` on any `!in_loop` exit or snapshot
        // so `leave_loop_to_post()` flushes only those before releasing `v16..v25`.
        for &(y, home) in &ymm_homes {
            let mut needed = false;
            for (bi, b) in f.blocks.iter().enumerate() {
                if in_loop[bi] {
                    continue;
                }
                if let Some(Term::Exit { state, .. }) = &b.term
                    && state.ymm_hi[y as usize].is_none()
                {
                    needed = true;
                    break;
                }
                for &v in &b.insts {
                    if let Op::GuestPc(pc) = f.op(v)
                        && let Some(snap) = f.snapshot(pc)
                        && snap.ymm_hi[y as usize].is_none()
                    {
                        needed = true;
                        break;
                    }
                }
                if needed {
                    break;
                }
            }
            if needed {
                post_unwritten_ymm.push((y, home));
            }
        }
        let mut post_unwritten_ymm_zero: u16 = 0;
        if ymm_zero_mask != 0 {
            for y in 0..16u8 {
                if ymm_zero_mask & (1 << y) == 0 {
                    continue;
                }
                let mut needed = false;
                for (bi, b) in f.blocks.iter().enumerate() {
                    if in_loop[bi] {
                        continue;
                    }
                    if let Some(Term::Exit { state, .. }) = &b.term
                        && state.ymm_hi[y as usize].is_none()
                    {
                        needed = true;
                        break;
                    }
                    for &v in &b.insts {
                        if let Op::GuestPc(pc) = f.op(v)
                            && let Some(snap) = f.snapshot(pc)
                            && snap.ymm_hi[y as usize].is_none()
                        {
                            needed = true;
                            break;
                        }
                    }
                    if needed {
                        break;
                    }
                }
                if needed {
                    post_unwritten_ymm_zero |= 1 << y;
                }
            }
        }

        // 5. Analyse entry-flag liveness (hot vs cold) to pick `LoopFlags`.
        let entry_flags = f.blocks[0]
            .insts
            .iter()
            .copied()
            .find(|&v| f.op(v) == Op::GetFlags);
        let flags = self.classify_loop_flags(entry_flags, &in_loop, &is_backedge, backedges);

        // 6. Check for preheader-hoistable mod-16/32 loop-invariant alignment checks in Block(0)
        //    and deferred checks along the unconditional in-loop spine.
        let preheader_align = self.detect_preheader_align(backedges, entry_flags);
        let deferred_align =
            self.detect_deferred_preheader_align(&in_loop, backedges, &preheader_align);

        // 7. Detect register-kept x87 stack slots / deferred control words (`LoopX87`)
        //    for pure-x87 loops. When `self.pure_x87`, skip hoisting `enter_x87_fp` (runtime arms it).
        let has_pure_x87_body = has_x87_fp && !has_x87_blocker;
        let hoist_x87_fp = has_pure_x87_body && !self.pure_x87;
        let x87 = if has_pure_x87_body && ymm_homes.is_empty() && hoist_ymm_hi.is_empty() {
            self.detect_loop_x87(&in_loop, &is_backedge)
        } else {
            None
        };
        if let Some(lx) = &x87 {
            self.recompute_loop_x87_hot_live(lx, &in_loop);
        }

        // 8. Detect preheader-clamped counted loop (`CountedChunk`) eliminating per-iter `trip`.
        let counted = self.detect_counted_loop(
            preds_list,
            &in_loop,
            &is_backedge,
            backedges,
            flags,
            entry_flags,
            ymm_zero_mask,
            post_unwritten_ymm_zero,
            x87.as_ref(),
        );

        // 9. Select loop-invariant `PROOF_READONLY_PAGE` constant-address loads, `ReadHost`,
        //    `Const`, and `pshufb` masks to hoist into the preheader.
        let needs_entry_nzcv = matches!(
            flags,
            LoopFlags::DeferredCold {
                cf_recon: ColdCfRecon::EntryCf,
                ..
            }
        );
        let shufb_masks = self.select_shufb_masks(&in_loop, &is_backedge);
        let needs_iv_init = counted.as_ref().is_some_and(|c| c.needs_iv_init);
        let hoist_ro_loads = self.select_hoist_ro_loads(
            &in_loop,
            backedges,
            &preheader_align,
            ymm_homes.len() + hoist_ymm_hi.len() + shufb_masks.len(),
            x87.is_some(),
        );
        self.select_hoist_vals(
            &in_loop,
            backedges,
            hoist_x87_fp,
            needs_entry_nzcv,
            needs_iv_init,
            &hoist_ro_loads,
            &mut hoist_vals,
        );

        let loop_top = self.label();
        let trip_sz = if self.fuel_poll { Sz::X } else { Sz::W };
        li.in_loop = in_loop;
        li.is_backedge = is_backedge;
        li.loop_top = loop_top;
        li.trip = 0;
        li.trip_sz = trip_sz;
        li.fuel_base = None;
        li.counted = counted;
        li.flags = flags;
        li.entry_flags = entry_flags;
        li.entry_nzcv = None;
        li.hoist_x87_fp = hoist_x87_fp;
        li.x87_env = None;
        li.x87 = x87;
        li.preheader_align = preheader_align;
        li.deferred_align = deferred_align;
        li.backedge_unwritten = backedge_unwritten;
        li.hoist_vals = hoist_vals;
        li.hoist_ro_loads = hoist_ro_loads;
        li.ymm_homes = ymm_homes;
        li.ymm_zero_mask = ymm_zero_mask;
        li.post_unwritten_ymm_zero = post_unwritten_ymm_zero;
        li.hoist_ymm_hi = hoist_ymm_hi;
        li.post_unwritten_ymm = post_unwritten_ymm;
        li.shufb_masks = shufb_masks;
        Some(li)
    }

    /// Classify whether `Op::GetFlags` is dead, cold-only reconstructible, NZCV-only, or hot-live.
    fn classify_loop_flags(
        &mut self,
        entry_flags: Option<Value>,
        in_loop: &[bool],
        is_backedge: &[bool],
        backedges: &[(usize, &ExitState)],
    ) -> LoopFlags {
        let Some(ef) = entry_flags else {
            return LoopFlags::Dead;
        };
        let f = self.f;
        let nb = f.blocks.len();
        let mut lb = self
            .loop_bufs
            .take()
            .unwrap_or_else(|| Box::new(LoopBufs::default()));

        lb.cold_trap.clear();
        lb.cold_trap.resize(nb, false);
        for (bi, b) in f.blocks.iter().enumerate() {
            if let Some(Term::BrIf { then, .. }) = &b.term
                && self.is_trap_exit(*then)
            {
                lb.cold_trap[then.0 as usize] = in_loop[bi];
            }
        }

        // Precompute `Term::Br` incoming edges using zero-alloc stack buckets (or rare fallback).
        let mut br_cnt = [0u8; 32];
        let mut br_edges = [[0u16; 8]; 32];
        let mut br_preds_heap: Vec<Vec<usize>> = Vec::new();
        let use_heap_br = nb > 32;
        if use_heap_br {
            br_preds_heap.resize_with(nb, Vec::new);
        }
        for (bi, b) in f.blocks.iter().enumerate() {
            if let Some(Term::Br(t, _)) = &b.term {
                let ti = t.0 as usize;
                if !use_heap_br && (br_cnt[ti] as usize) < 8 {
                    br_edges[ti][br_cnt[ti] as usize] = bi as u16;
                    br_cnt[ti] += 1;
                } else {
                    if br_preds_heap.is_empty() {
                        br_preds_heap.resize_with(nb, Vec::new);
                        for j in 0..nb.min(32) {
                            for &edge in br_edges[j].iter().take(br_cnt[j] as usize) {
                                br_preds_heap[j].push(edge as usize);
                            }
                        }
                    }
                    br_preds_heap[ti].push(bi);
                }
            }
        }

        // Mask-aware reachability to `ef`: generation-stamped `lb.seen` avoids O(N) zero-fill/alloc.
        let n_insts = f.insts.len();
        if lb.seen.len() < n_insts {
            lb.seen.resize(n_insts, (0, FlagSet(0)));
        }
        let reaches_ef_mask = |lb: &mut LoopBufs, start: Value, need: FlagSet| -> bool {
            lb.seen_gen = lb.seen_gen.wrapping_add(1);
            if lb.seen_gen == 0 {
                lb.seen.fill((0, FlagSet(0)));
                lb.seen_gen = 1;
            }
            let cur_gen = lb.seen_gen;
            lb.work.clear();
            lb.work.push((start, need));
            while let Some((v, m)) = lb.work.pop() {
                let entry = &mut lb.seen[v.0 as usize];
                let prev = if entry.0 == cur_gen {
                    entry.1
                } else {
                    FlagSet(0)
                };
                let fresh = FlagSet(m.0 & !prev.0);
                if fresh.0 == 0 {
                    continue;
                }
                *entry = (cur_gen, FlagSet(prev.0 | fresh.0));
                if v == ef {
                    return true;
                }
                match f.op(v) {
                    Op::FlagsMerge { mask, new, old } => {
                        let m_new = FlagSet(fresh.0 & mask.0);
                        let m_old = FlagSet(fresh.0 & !mask.0);
                        if m_new.0 != 0 {
                            lb.work.push((new, m_new));
                        }
                        if m_old.0 != 0 {
                            lb.work.push((old, m_old));
                        }
                    }
                    Op::FlagsSel { new, old, .. } => {
                        lb.work.push((new, fresh));
                        lb.work.push((old, fresh));
                    }
                    Op::Param(b, pi) => {
                        let bi = b.0 as usize;
                        if br_preds_heap.is_empty() {
                            for &edge in br_edges[bi].iter().take(br_cnt[bi] as usize) {
                                let pred = edge as usize;
                                if let Some(Term::Br(_, args)) = &f.blocks[pred].term
                                    && let Some(&a) = args.get(pi as usize)
                                {
                                    lb.work.push((a, fresh));
                                }
                            }
                        } else {
                            for &pred in &br_preds_heap[bi] {
                                if let Some(Term::Br(_, args)) = &f.blocks[pred].term
                                    && let Some(&a) = args.get(pi as usize)
                                {
                                    lb.work.push((a, fresh));
                                }
                            }
                        }
                    }
                    _ => {}
                }
            }
            false
        };

        // Check whether any hot consumer or non-backedge, non-cold-trap exit reaches `ef`.
        let mut used_hot = false;
        for (bi, b) in f.blocks.iter().enumerate() {
            for &v in &b.insts {
                if !self.live(v) {
                    continue;
                }
                match f.op(v) {
                    Op::Cond(fl, cc) => {
                        if reaches_ef_mask(&mut lb, fl, cc.reads()) {
                            used_hot = true;
                        }
                    }
                    Op::FlagsBits(fl) => {
                        if reaches_ef_mask(&mut lb, fl, FlagSet::ALL) {
                            used_hot = true;
                        }
                    }
                    Op::FlagsSel { new, old, .. }
                        if reaches_ef_mask(&mut lb, new, FlagSet::ALL)
                            || reaches_ef_mask(&mut lb, old, FlagSet::ALL) =>
                    {
                        used_hot = true;
                    }
                    _ => {}
                }
            }
            if !lb.cold_trap[bi]
                && !is_backedge[bi]
                && let Some(Term::Exit { state, .. }) = &b.term
                && let Some(fl) = state.flags
                && reaches_ef_mask(&mut lb, fl, FlagSet::ALL)
            {
                used_hot = true;
            }
            if !in_loop[bi] && !lb.cold_trap[bi] {
                for &v in &b.insts {
                    match f.op(v) {
                        Op::Cond(fl, cc) if reaches_ef_mask(&mut lb, fl, cc.reads()) => {
                            used_hot = true;
                        }
                        Op::FlagsBits(fl) if reaches_ef_mask(&mut lb, fl, FlagSet::ALL) => {
                            used_hot = true;
                        }
                        _ => {}
                    }
                }
            }
        }
        if used_hot {
            self.loop_bufs = Some(lb);
            return LoopFlags::Full;
        }

        // Collect PCs inside `in_loop` so we can verify every `ef`-reading snapshot is inside `in_loop`.
        lb.in_loop_pcs.clear();
        for (bi, b) in f.blocks.iter().enumerate() {
            if in_loop[bi] {
                for &v in &b.insts {
                    if let Op::GuestPc(pc) = f.op(v) {
                        lb.in_loop_pcs.push(pc);
                    }
                }
            }
        }

        // Check cold uses (fault snapshots and in-loop cold trap exits), accumulating
        // modified-GPR bitmasks so `DeferredCold` checks run in O(1) with zero allocs.
        let mod_gprs = |st: &ExitState| -> u16 {
            let mut m = 0u16;
            for g in 0..16u8 {
                if let Some(v) = st.gpr[g as usize]
                    && f.op(v) != Op::GetReg(Gpr(g))
                {
                    m |= 1u16 << g;
                }
            }
            m
        };
        let mut any_cold = false;
        let mut any_cold_pf_af = false;
        let mut any_cold_cf = false;
        let mut cold_pf_af_mod = 0u16;
        let mut cold_cf_mod = 0u16;
        for (pc, snap) in &f.snapshots {
            if let Some(fl) = snap.flags
                && reaches_ef_mask(&mut lb, fl, FlagSet::ALL)
            {
                if !lb.in_loop_pcs.contains(pc) {
                    self.loop_bufs = Some(lb);
                    return LoopFlags::Full;
                }
                let Some(ef_mask) = self.cold_ef_mask(fl, ef) else {
                    self.loop_bufs = Some(lb);
                    return LoopFlags::Full;
                };
                any_cold = true;
                if ef_mask.has(Flag::Pf) || ef_mask.has(Flag::Af) {
                    any_cold_pf_af = true;
                    cold_pf_af_mod |= mod_gprs(snap);
                }
                if ef_mask.has(Flag::Cf) {
                    any_cold_cf = true;
                    cold_cf_mod |= mod_gprs(snap);
                }
            }
        }
        for (bi, b) in f.blocks.iter().enumerate() {
            if lb.cold_trap[bi]
                && let Some(Term::Exit { state, .. }) = &b.term
                && let Some(fl) = state.flags
                && reaches_ef_mask(&mut lb, fl, FlagSet::ALL)
            {
                let Some(ef_mask) = self.cold_ef_mask(fl, ef) else {
                    self.loop_bufs = Some(lb);
                    return LoopFlags::Full;
                };
                any_cold = true;
                if ef_mask.has(Flag::Pf) || ef_mask.has(Flag::Af) {
                    any_cold_pf_af = true;
                    cold_pf_af_mod |= mod_gprs(state);
                }
                if ef_mask.has(Flag::Cf) {
                    any_cold_cf = true;
                    cold_cf_mod |= mod_gprs(state);
                }
            }
        }
        self.loop_bufs = Some(lb);
        if !any_cold {
            return LoopFlags::Dead;
        }

        // 1. Try `DeferredCold`: all back-edges share a single `fl_back` (either direct `Op::Flags`
        //    or `Op::FlagsMerge { mask: !CF, new: fl_nzv, old: fl_cf }`), giving 0 hot flag ops.
        if let Some(fl_back) = backedges[0].1.flags
            && backedges.iter().all(|(_, st)| st.flags == Some(fl_back))
        {
            let s_back = backedges[0].1;
            let (fl_nzv, fl_cf_opt) = match f.op(fl_back) {
                Op::FlagsMerge { mask, new, old }
                    if mask == FlagSet(FlagSet::ALL.0 & !FlagSet::CF.0) =>
                {
                    (new, Some(old))
                }
                _ => (fl_back, None),
            };
            if let Some((expected_form, recon)) = self.build_pf_af_recon(fl_nzv, s_back, backedges)
            {
                let cf_recon_opt = match fl_cf_opt {
                    None => Some(ColdCfRecon::FromNzcv {
                        invert: expected_form == Form::Sub,
                    }),
                    Some(fl_cf) => self.build_cf_recon(fl_cf, s_back, backedges, Some(ef), true),
                };
                if let Some(cf_recon) = cf_recon_opt {
                    let pf_af_ok = if any_cold_pf_af {
                        let need_gprs: [Option<u8>; 2] = match recon {
                            ColdFlagRecon::Logic { gpr }
                            | ColdFlagRecon::LogicMask { gpr, .. }
                            | ColdFlagRecon::ArithImm { gpr, .. } => [Some(gpr), None],
                            ColdFlagRecon::ArithRegs { ga, gb, .. } => [Some(ga), gb],
                        };
                        need_gprs
                            .into_iter()
                            .flatten()
                            .all(|g| (cold_pf_af_mod & (1u16 << g)) == 0)
                    } else {
                        true
                    };
                    let cf_ok = if any_cold_cf {
                        let cf_gprs: [Option<u8>; 2] = match cf_recon {
                            ColdCfRecon::FromNzcv { .. }
                            | ColdCfRecon::EntryCf
                            | ColdCfRecon::Zero => [None, None],
                            ColdCfRecon::ArithImm { gpr, .. } => [Some(gpr), None],
                            ColdCfRecon::ArithRegs { ga, gb, .. } => [Some(ga), gb],
                        };
                        cf_gprs
                            .into_iter()
                            .flatten()
                            .all(|g| (cold_cf_mod & (1u16 << g)) == 0)
                    } else {
                        true
                    };
                    if pf_af_ok && cf_ok {
                        return LoopFlags::DeferredCold {
                            fl_nzv,
                            expected_form,
                            recon: any_cold_pf_af.then_some(recon),
                            cf_recon,
                        };
                    }
                }
            }
        }

        // 2. Fallback to `NzcvOnly` when no cold site needs `PF` or `AF` and every back-edge
        //    produces a direct `Op::Flags` (`Add`/`Sub`/`Logic`) or leaves flags untouched.
        if !any_cold_pf_af
            && backedges.iter().all(|(_, st)| match st.flags {
                None => true,
                Some(fl) => matches!(
                    f.op(fl),
                    Op::Flags {
                        op: FlagOp::Add | FlagOp::Sub | FlagOp::Logic,
                        ..
                    }
                ),
            })
        {
            return LoopFlags::NzcvOnly;
        }

        LoopFlags::Full
    }

    /// Build a `(expected_form, ColdFlagRecon)` for a direct `Op::Flags` producer `fl_nzv`
    /// whose operands/result survive in post-backedge `HOMES` across all `backedges`.
    fn build_pf_af_recon(
        &self,
        fl_nzv: Value,
        s_back: &ExitState,
        backedges: &[(usize, &ExitState)],
    ) -> Option<(Form, ColdFlagRecon)> {
        let f = self.f;
        match f.op(fl_nzv) {
            Op::Flags {
                op: FlagOp::Logic,
                r,
                ..
            } => {
                if let Some(gpr) = self.gpr_holding_low(r, s_back, backedges) {
                    return Some((Form::Add, ColdFlagRecon::Logic { gpr }));
                }
                if let Op::Bin(BinOp::And, x, y) = f.op(r) {
                    if let Some(k) = self.konst(y)
                        && let Some(gpr) = self.gpr_holding_low(x, s_back, backedges)
                    {
                        return Some((
                            Form::Add,
                            ColdFlagRecon::LogicMask {
                                gpr,
                                mask: (k & 0xff) as u8,
                            },
                        ));
                    }
                    if let Some(k) = self.konst(x)
                        && let Some(gpr) = self.gpr_holding_low(y, s_back, backedges)
                    {
                        return Some((
                            Form::Add,
                            ColdFlagRecon::LogicMask {
                                gpr,
                                mask: (k & 0xff) as u8,
                            },
                        ));
                    }
                }
                None
            }
            Op::Flags {
                op: op @ (FlagOp::Add | FlagOp::Sub),
                a,
                b,
                r,
            } => {
                let sub = op == FlagOp::Sub;
                let form = if sub { Form::Sub } else { Form::Add };
                if let Some(k) = self.konst(b) {
                    if let Some(gpr) = self.gpr_holding_low(r, s_back, backedges) {
                        Some((form, ColdFlagRecon::ArithImm { gpr, k, sub }))
                    } else {
                        self.gpr_holding_low(a, s_back, backedges).map(|ga| {
                            (
                                form,
                                ColdFlagRecon::ArithRegs {
                                    ga,
                                    gb: None,
                                    kb: k,
                                    sub,
                                },
                            )
                        })
                    }
                } else if let (Some(ga), Some(gb)) = (
                    self.gpr_holding_low(a, s_back, backedges),
                    self.gpr_holding_low(b, s_back, backedges),
                ) {
                    Some((
                        form,
                        ColdFlagRecon::ArithRegs {
                            ga,
                            gb: Some(gb),
                            kb: 0,
                            sub,
                        },
                    ))
                } else {
                    None
                }
            }
            _ => None,
        }
    }

    /// Build a `ColdCfRecon` for the `CF` producer `fl_cf` of a `FlagsMerge { mask: !CF, .. }`.
    fn build_cf_recon(
        &self,
        fl_cf: Value,
        s_back: &ExitState,
        backedges: &[(usize, &ExitState)],
        entry_flags: Option<Value>,
        allow_entry_cf: bool,
    ) -> Option<ColdCfRecon> {
        let cf_src = self.src(fl_cf, Flag::Cf);
        if entry_flags == Some(cf_src) {
            return allow_entry_cf.then_some(ColdCfRecon::EntryCf);
        }
        match self.f.op(cf_src) {
            Op::Flags {
                op: FlagOp::Logic, ..
            } => Some(ColdCfRecon::Zero),
            Op::Flags {
                op: op @ (FlagOp::Add | FlagOp::Sub),
                a,
                b,
                r,
            } => {
                let sz = match self.f.ty(a) {
                    Ty::I32 => Sz::W,
                    Ty::I64 => Sz::X,
                    _ => return None,
                };
                let sub = op == FlagOp::Sub;
                if let Some(k) = self.konst(b) {
                    if let Some(gpr) = self.gpr_holding_full(r, sz, s_back, backedges) {
                        Some(ColdCfRecon::ArithImm { gpr, k, sub, sz })
                    } else {
                        self.gpr_holding_full(a, sz, s_back, backedges).map(|ga| {
                            ColdCfRecon::ArithRegs {
                                ga,
                                gb: None,
                                kb: k,
                                sub,
                                sz,
                            }
                        })
                    }
                } else if let (Some(ga), Some(gb)) = (
                    self.gpr_holding_full(a, sz, s_back, backedges),
                    self.gpr_holding_full(b, sz, s_back, backedges),
                ) {
                    Some(ColdCfRecon::ArithRegs {
                        ga,
                        gb: Some(gb),
                        kb: 0,
                        sub,
                        sz,
                    })
                } else {
                    None
                }
            }
            _ => None,
        }
    }

    /// If `fl` reaches `ef` solely via `Op::FlagsMerge` (no `FlagsSel` or block params),
    /// return the exact mask of status flags in `fl` whose source is `ef`.
    fn cold_ef_mask(&self, fl: Value, ef: Value) -> Option<FlagSet> {
        let mut mask = FlagSet(0);
        let mut stack_buf = [(Value(0), FlagSet(0)); 32];
        let mut sp = 1usize;
        stack_buf[0] = (fl, FlagSet::ALL);
        let mut overflow: Vec<(Value, FlagSet)> = Vec::new();
        loop {
            let (v, need) = if !overflow.is_empty() {
                overflow.pop().unwrap()
            } else if sp > 0 {
                sp -= 1;
                stack_buf[sp]
            } else {
                break;
            };
            if need.0 == 0 {
                continue;
            }
            if v == ef {
                mask = FlagSet(mask.0 | need.0);
                continue;
            }
            match self.f.op(v) {
                Op::FlagsMerge { mask: m, new, old } => {
                    for pair in [(new, FlagSet(need.0 & m.0)), (old, FlagSet(need.0 & !m.0))] {
                        if sp < stack_buf.len() && overflow.is_empty() {
                            stack_buf[sp] = pair;
                            sp += 1;
                        } else {
                            if overflow.is_empty() {
                                overflow.extend_from_slice(&stack_buf[..sp]);
                            }
                            overflow.push(pair);
                        }
                    }
                }
                Op::FlagsSel { .. } | Op::Param(..) => return None,
                _ => {}
            }
        }
        Some(mask)
    }

    /// Return guest GPR index `g` (`g != RSP`) whose low 8 bits hold `v`'s low
    /// 8 bits at every back-edge in `backedges`.
    fn gpr_holding_low(
        &self,
        mut v: Value,
        s_back: &ExitState,
        backedges: &[(usize, &ExitState)],
    ) -> Option<u8> {
        let f = self.f;
        // Peel idempotent `test r, r` (`And(x, x)` / `Or(x, x)`) to the tested operand.
        if let Op::Bin(BinOp::And | BinOp::Or, x, y) = f.op(v)
            && self.same_val(x, y)
        {
            v = x;
        }
        let matches_slot = |slot: Option<Value>, g: u8| -> bool {
            match slot {
                Some(val) => {
                    val == v
                        || matches!(f.op(val), Op::Cast(Cast::Zext, x) if x == v)
                        || matches!(f.op(val), Op::Insert { v: x, lsb: 0, .. } if x == v)
                        || matches!(f.op(v), Op::Cast(Cast::Trunc, x) | Op::Extract(x, 0) if x == val)
                }
                None => {
                    f.op(v) == Op::GetReg(Gpr(g))
                        || matches!(
                            f.op(v),
                            Op::Cast(Cast::Trunc, x) | Op::Extract(x, 0)
                                if f.op(x) == Op::GetReg(Gpr(g))
                        )
                }
            }
        };
        for g in 0..16u8 {
            if g == Gpr::RSP.0 {
                continue;
            }
            if matches_slot(s_back.gpr[g as usize], g)
                && backedges
                    .iter()
                    .all(|(_, st)| matches_slot(st.gpr[g as usize], g))
            {
                return Some(g);
            }
        }
        None
    }

    /// Return guest GPR index `g` (`g != RSP`) whose full 32-bit (`Sz::W`) or 64-bit (`Sz::X`)
    /// value equals `v` at every back-edge in `backedges`.
    fn gpr_holding_full(
        &self,
        v: Value,
        sz: Sz,
        s_back: &ExitState,
        backedges: &[(usize, &ExitState)],
    ) -> Option<u8> {
        let f = self.f;
        let matches_slot = |slot: Option<Value>, g: u8| -> bool {
            match sz {
                Sz::X => match slot {
                    Some(val) => val == v,
                    None => f.op(v) == Op::GetReg(Gpr(g)),
                },
                Sz::W => match slot {
                    Some(val) => {
                        val == v
                            || matches!(f.op(val), Op::Cast(Cast::Zext, x) if x == v)
                            || matches!(f.op(v), Op::Cast(Cast::Trunc, x) if x == val)
                    }
                    None => matches!(
                        f.op(v),
                        Op::Cast(Cast::Trunc, x) if f.op(x) == Op::GetReg(Gpr(g))
                    ),
                },
            }
        };
        for g in 0..16u8 {
            if g == Gpr::RSP.0 {
                continue;
            }
            if matches_slot(s_back.gpr[g as usize], g)
                && backedges
                    .iter()
                    .all(|(_, st)| matches_slot(st.gpr[g as usize], g))
            {
                return Some(g);
            }
        }
        None
    }

    /// Match a relative x87 stack slot `s in 0..8` computed from `base_top_val`
    /// (`base_top_val` itself -> `0`, `And(Add(base_top_val, Const(s)), Const(7))` -> `s`).
    fn x87_rel_slot(&self, idx: Value, base_top_val: Value) -> Option<u8> {
        if idx == base_top_val {
            return Some(0);
        }
        let Op::Bin(BinOp::And, sum, k7) = self.f.op(idx) else {
            return None;
        };
        if self.konst(k7) != Some(7) {
            return None;
        }
        let Op::Bin(BinOp::Add, a, b) = self.f.op(sum) else {
            return None;
        };
        if a == base_top_val
            && let Some(s) = self.konst(b)
            && s < 8
        {
            return Some(s as u8);
        }
        if b == base_top_val
            && let Some(s) = self.konst(a)
            && s < 8
        {
            return Some(s as u8);
        }
        None
    }

    /// Match `materialize_ftw`'s rotated mask expression `Lshr(Shl(Const(m32), Shl(bt, 1)), 16)`.
    fn match_ftw_rot_mask(&self, v: Value, base_top_val: Value) -> Option<u16> {
        let Op::Bin(BinOp::Lshr, sl, k16) = self.f.op(v) else {
            return None;
        };
        if self.konst(k16) != Some(16) {
            return None;
        }
        let Op::Bin(BinOp::Shl, m_val, sh_val) = self.f.op(sl) else {
            return None;
        };
        let m32 = self.konst(m_val)?;
        let m = (m32 & 0xffff) as u16;
        if m32 != (m as u64) | ((m as u64) << 16) {
            return None;
        }
        let Op::Bin(BinOp::Shl, bt, k1) = self.f.op(sh_val) else {
            return None;
        };
        if bt != base_top_val || self.konst(k1) != Some(1) {
            return None;
        }
        Some(m)
    }

    /// Detect pure-x87 single-body loop (`top_delta == 0`) eligible to keep `ST(0..7)`
    /// live in NEON `d` registers across back-edges and defer `FSW`/`FTW` stores.
    fn detect_loop_x87(&self, in_loop: &[bool], is_backedge: &[bool]) -> Option<LoopX87> {
        let f = self.f;
        // Single loop body block `Block(0)`: every other `in_loop` block must be a pure back-edge.
        for (bi, b) in f.blocks.iter().enumerate().skip(1) {
            if in_loop[bi]
                && (!is_backedge[bi] || !b.insts.iter().all(|&v| matches!(f.op(v), Op::GuestPc(_))))
            {
                return None;
            }
        }
        let b0 = &f.blocks[0];
        if let Some(t) = &b0.term {
            for s in t.succs() {
                if self.is_trap_exit(s) {
                    return None;
                }
            }
        }

        // Locate single `GetX87Ctrl(Fsw)` and optional `GetX87Ctrl(Ftw)` / `GetX87Ctrl(MmxMask)` in `Block(0)`.
        let mut fsw0: Option<Value> = None;
        let mut ftw0: Option<Value> = None;
        let mut mmx0: Option<Value> = None;
        let mut set_fsw: Option<(Value, Value)> = None;
        let mut set_ftw: Option<(Value, Value)> = None;
        let mut set_fip: Option<(Value, Value)> = None;
        let mut set_mmx: Option<(Value, Value)> = None;
        let mut seen_flush = false;
        let mut gets: Vec<(Value, Value)> = Vec::new();
        let mut sets: Vec<(Value, Value, Value)> = Vec::new();

        for &v in &b0.insts {
            let op = f.op(v);
            match op {
                Op::SetX87Assist { .. }
                | Op::SetX87Ctrl(X87Ctrl::Fcw, _)
                | Op::GetX87Ctrl(X87Ctrl::Fip)
                | Op::GetX87Ioc
                | Op::X87LeaveFp => return None,
                Op::GetX87Ctrl(X87Ctrl::Fsw | X87Ctrl::FswSticky) => {
                    if seen_flush || fsw0.is_some() {
                        return None;
                    }
                    fsw0 = Some(v);
                }
                Op::GetX87Ctrl(X87Ctrl::Ftw) => {
                    if set_ftw.is_some() || ftw0.is_some() {
                        return None;
                    }
                    ftw0 = Some(v);
                }
                Op::GetX87Ctrl(X87Ctrl::MmxMask) => {
                    if set_mmx.is_some() || mmx0.is_some() {
                        return None;
                    }
                    mmx0 = Some(v);
                }
                Op::GetX87St(idx) => {
                    if seen_flush {
                        return None;
                    }
                    gets.push((v, idx));
                }
                Op::SetX87St { idx, v: val } => {
                    seen_flush = true;
                    sets.push((v, idx, val));
                }
                Op::SetX87Ctrl(X87Ctrl::Ftw, val) => {
                    seen_flush = true;
                    if set_ftw.is_some() {
                        return None;
                    }
                    set_ftw = Some((v, val));
                }
                Op::SetX87Ctrl(X87Ctrl::MmxMask, val) => {
                    seen_flush = true;
                    if set_mmx.is_some() {
                        return None;
                    }
                    set_mmx = Some((v, val));
                }
                Op::SetX87Ctrl(X87Ctrl::Fip, val) => {
                    seen_flush = true;
                    if set_fip.is_some() {
                        return None;
                    }
                    set_fip = Some((v, val));
                }
                Op::SetX87Ctrl(X87Ctrl::Fsw | X87Ctrl::FswSticky, val) => {
                    seen_flush = true;
                    if set_fsw.is_some() {
                        return None;
                    }
                    set_fsw = Some((v, val));
                }
                Op::X87Bin { .. }
                | Op::X87Un { .. }
                | Op::X87Cmp { .. }
                | Op::X87CmpCond { .. } => {
                    if seen_flush {
                        return None;
                    }
                }
                _ if op.is_access() => {
                    if seen_flush {
                        return None;
                    }
                }
                Op::GuestPc(pc)
                    if seen_flush && (f.snapshot(pc).is_some() || f.x87_snapshot(pc).is_some()) =>
                {
                    return None;
                }
                _ => {}
            }
        }

        let pinned_top = f.x87_top.filter(|_| f.x87_pinned());
        let base_top_val = if pinned_top.is_some() {
            if !gets.is_empty() || !sets.is_empty() {
                return None;
            }
            None
        } else {
            let fsw0_v = fsw0?;
            if gets.is_empty() && sets.is_empty() {
                return None;
            }
            // Find `base_top_val = And(Lshr(Zext(fsw0), 11), 7)` in `Block(0)`.
            let bt = b0.insts.iter().copied().find(|&v| {
                let Op::Bin(BinOp::And, sh, k7) = f.op(v) else {
                    return false;
                };
                if self.konst(k7) != Some(7) {
                    return false;
                }
                let Op::Bin(BinOp::Lshr, z, k11) = f.op(sh) else {
                    return false;
                };
                self.konst(k11) == Some(11)
                    && matches!(f.op(z), Op::Cast(Cast::Zext, x) if x == fsw0_v)
            })?;
            Some(bt)
        };

        // Resolve every `GetX87St` and `SetX87St` index to a relative slot `0..8`.
        let mut read_gets: [Vec<Value>; 8] = Default::default();
        let mut slot_set: [Option<(Value, Value)>; 8] = [None; 8];
        if let Some(bt) = base_top_val {
            for (v, idx) in gets {
                let s = self.x87_rel_slot(idx, bt)?;
                read_gets[s as usize].push(v);
            }
            for (v, idx, val) in sets {
                let s = self.x87_rel_slot(idx, bt)?;
                if slot_set[s as usize].is_some() {
                    return None;
                }
                slot_set[s as usize] = Some((v, val));
            }
        }

        // Match `SetX87Ctrl(Fsw, fsw_end)` (must preserve TOP bits `0x3800` and be idempotent).
        let defer_fsw = if let Some((set_inst, fsw_end)) = set_fsw {
            let fsw0_v = fsw0?;
            let clear_mask = if fsw_end == fsw0_v {
                0u16
            } else {
                let Op::Cast(Cast::Trunc, cur) = f.op(fsw_end) else {
                    return None;
                };
                let Op::Bin(BinOp::And, z, k) = f.op(cur) else {
                    return None;
                };
                if !matches!(f.op(z), Op::Cast(Cast::Zext, x) if x == fsw0_v) {
                    return None;
                }
                let keep = self.konst(k)?;
                if (keep & 0x3800) != 0x3800 {
                    return None;
                }
                !keep as u16
            };
            Some((set_inst, fsw_end, clear_mask))
        } else {
            None
        };

        // Match `SetX87Ctrl(Ftw, ftw_end)` (must be idempotent rotated `(ftw & !rot(C)) | rot(S)`).
        let defer_ftw = if let Some((set_inst, ftw_end)) = set_ftw {
            let is_zext_ftw0 = |v: Value| {
                ftw0.is_some_and(|ft| matches!(f.op(v), Op::Cast(Cast::Zext, x) if x == ft))
            };
            let (c_mask, s_mask) = if let Some(bt) = pinned_top {
                let unrot = |m: u16| m.rotate_right(2 * u32::from(bt));
                if let Some(k) = self.konst(ftw_end) {
                    (0xffffu16, unrot(k as u16))
                } else if ftw0 == Some(ftw_end) {
                    (0u16, 0u16)
                } else {
                    let Op::Cast(Cast::Trunc, cur) = f.op(ftw_end) else {
                        return None;
                    };
                    if let Some(k) = self.konst(cur) {
                        (0xffffu16, unrot(k as u16))
                    } else if is_zext_ftw0(cur) {
                        (0u16, 0u16)
                    } else if let Op::Bin(BinOp::Or, lhs, rhs) = f.op(cur) {
                        let s = unrot(self.konst(rhs)? as u16);
                        if is_zext_ftw0(lhs) {
                            (s, s)
                        } else if let Op::Bin(BinOp::And, base, km) = f.op(lhs)
                            && is_zext_ftw0(base)
                        {
                            let c = if let Some(keep) = self.konst(km) {
                                unrot(!keep as u16)
                            } else if let Op::Un(UnOp::Not, cm) = f.op(km) {
                                unrot(self.konst(cm)? as u16)
                            } else {
                                return None;
                            };
                            (c, s)
                        } else {
                            return None;
                        }
                    } else if let Op::Bin(BinOp::And, base, km) = f.op(cur)
                        && is_zext_ftw0(base)
                    {
                        let c = if let Some(keep) = self.konst(km) {
                            unrot(!keep as u16)
                        } else if let Op::Un(UnOp::Not, cm) = f.op(km) {
                            unrot(self.konst(cm)? as u16)
                        } else {
                            return None;
                        };
                        (c, 0u16)
                    } else {
                        return None;
                    }
                }
            } else {
                let bt = base_top_val?;
                let Op::Cast(Cast::Trunc, cur) = f.op(ftw_end) else {
                    return None;
                };
                if self.konst(cur) == Some(0) {
                    (0xffffu16, 0u16)
                } else if let Some(s) = self.match_ftw_rot_mask(cur, bt) {
                    (0xffffu16, s)
                } else if is_zext_ftw0(cur) {
                    (0u16, 0u16)
                } else if let Op::Bin(BinOp::Or, lhs, rhs) = f.op(cur) {
                    let s = self.match_ftw_rot_mask(rhs, bt)?;
                    if is_zext_ftw0(lhs) {
                        (s, s)
                    } else if let Op::Bin(BinOp::And, base, inv) = f.op(lhs)
                        && is_zext_ftw0(base)
                        && let Op::Un(UnOp::Not, cm) = f.op(inv)
                    {
                        let c = self.match_ftw_rot_mask(cm, bt)?;
                        (c, s)
                    } else {
                        return None;
                    }
                } else if let Op::Bin(BinOp::And, base, inv) = f.op(cur)
                    && is_zext_ftw0(base)
                    && let Op::Un(UnOp::Not, cm) = f.op(inv)
                {
                    let c = self.match_ftw_rot_mask(cm, bt)?;
                    (c, 0u16)
                } else {
                    return None;
                }
            };
            if (s_mask & !c_mask) != 0 {
                return None;
            }
            Some((set_inst, ftw_end, c_mask, s_mask))
        } else {
            None
        };

        // Match `SetX87Ctrl(Fip, const_ip)`.
        let defer_fip = if let Some((set_inst, fip_val)) = set_fip {
            let ip = self.konst(fip_val)?;
            Some((set_inst, ip))
        } else {
            None
        };

        // Match `SetX87Ctrl(MmxMask, mmx_end)` (constant 0xff00 or idempotent rotated clear+mark).
        let defer_mmx = if let Some((set_inst, mmx_end)) = set_mmx {
            let clear_mask = if self.konst(mmx_end) == Some(0xff00) {
                0xffu8
            } else if let Some(bt) = pinned_top {
                let Op::Cast(Cast::Trunc, cur) = f.op(mmx_end) else {
                    return None;
                };
                let Op::Bin(BinOp::Or, cleared, set_hi) = f.op(cur) else {
                    return None;
                };
                let Op::Bin(BinOp::And, base, keep_v) = f.op(cleared) else {
                    return None;
                };
                if !mmx0.is_some_and(|m0| matches!(f.op(base), Op::Cast(Cast::Zext, x) if x == m0))
                {
                    return None;
                }
                let hi_val = self.konst(set_hi)?;
                let keep = self.konst(keep_v)?;
                let rot = (hi_val >> 8) as u8;
                if (hi_val & !0xff00) != 0 || (keep & 0xffff) != (!(rot as u64) & 0xffff) {
                    return None;
                }
                rot.rotate_right(u32::from(bt))
            } else {
                let bt_val = base_top_val?;
                let Op::Cast(Cast::Trunc, cur) = f.op(mmx_end) else {
                    return None;
                };
                let Op::Bin(BinOp::Or, cleared, set_hi) = f.op(cur) else {
                    return None;
                };
                let Op::Bin(BinOp::And, base, inv) = f.op(cleared) else {
                    return None;
                };
                if !mmx0.is_some_and(|m0| matches!(f.op(base), Op::Cast(Cast::Zext, x) if x == m0))
                {
                    return None;
                }
                let Op::Un(UnOp::Not, rot) = f.op(inv) else {
                    return None;
                };
                let Op::Bin(BinOp::Shl, rot2, k8_hi) = f.op(set_hi) else {
                    return None;
                };
                if rot2 != rot || self.konst(k8_hi) != Some(8) {
                    return None;
                }
                let Op::Bin(BinOp::Lshr, sl, k8) = f.op(rot) else {
                    return None;
                };
                if self.konst(k8) != Some(8) {
                    return None;
                }
                let Op::Bin(BinOp::Shl, m16, bt) = f.op(sl) else {
                    return None;
                };
                if bt != bt_val {
                    return None;
                }
                let mc = self.konst(m16)?;
                let lo = (mc & 0xff) as u8;
                if mc != ((lo as u64) | ((lo as u64) << 8)) {
                    return None;
                }
                lo
            };
            Some((set_inst, mmx_end, clear_mask))
        } else {
            None
        };

        // Ensure `fsw0`, `ftw0`, and `mmx0` are NOT read for any arbitrary hot/post-loop purpose
        // (such as `fnstsw %ax` or `!in_loop` direct reads of `fsw0`/`ftw0`/`mmx0`).
        let mut allowed_fsw_zext_users: Vec<Value> = Vec::new();
        let mut allowed_ftw_zext_users: Vec<Value> = Vec::new();
        let mut allowed_mmx_zext_users: Vec<Value> = Vec::new();
        // `Lshr(Zext(fsw0), 11)` feeding `base_top_val`
        if let Some(bt) = base_top_val
            && let Op::Bin(BinOp::And, sh, _) = f.op(bt)
        {
            allowed_fsw_zext_users.push(sh);
        }
        // `And(Zext(fsw0), keep)` feeding `fsw_end`
        if let Some((_, fsw_end, _)) = defer_fsw
            && let Op::Cast(Cast::Trunc, cur) = f.op(fsw_end)
        {
            allowed_fsw_zext_users.push(cur);
        }
        // `ftw_end`'s top-level `And`/`Or`/`Trunc`
        if let Some((_, ftw_end, _, _)) = defer_ftw
            && let Op::Cast(Cast::Trunc, cur) = f.op(ftw_end)
        {
            allowed_ftw_zext_users.push(ftw_end);
            allowed_ftw_zext_users.push(cur);
            if let Op::Bin(BinOp::Or, lhs, _) = f.op(cur) {
                allowed_ftw_zext_users.push(lhs);
            }
        }
        if let Some((_, mmx_end, _)) = defer_mmx
            && let Op::Cast(Cast::Trunc, cur) = f.op(mmx_end)
        {
            allowed_mmx_zext_users.push(cur);
            if let Op::Bin(BinOp::Or, lhs, _) = f.op(cur) {
                allowed_mmx_zext_users.push(lhs);
            }
        }
        // Cold `x87_snapshots` inside `b0` may also reference `fsw0`/`ftw0`/`mmx0` via pure ops!
        // Collect all `b0` snapshot roots so we distinguish cold snapshot uses from hot/post uses.
        let mut b0_pcs: Vec<u64> = Vec::new();
        for &v in &b0.insts {
            if let Op::GuestPc(pc) = f.op(v) {
                b0_pcs.push(pc);
            }
        }
        let mut snap_val = vec![false; f.insts.len()];
        let mut snap_work: Vec<Value> = Vec::new();
        for (pc, xs) in &f.x87_snapshots {
            if !b0_pcs.contains(pc) {
                continue;
            }
            if let Some(bt) = base_top_val {
                for &(idx, _) in &xs.st {
                    self.x87_rel_slot(idx, bt)?;
                }
            }
            if let Some(v) = xs.fsw {
                snap_work.push(v);
            }
            if let Some(v) = xs.ftw {
                snap_work.push(v);
            }
            if let Some(v) = xs.fip {
                snap_work.push(v);
            }
            if let Some(v) = xs.mmx_mask {
                snap_work.push(v);
            }
        }
        while let Some(v) = snap_work.pop() {
            if core::mem::replace(&mut snap_val[v.0 as usize], true) {
                continue;
            }
            if fsw0 == Some(v) || ftw0 == Some(v) || mmx0 == Some(v) {
                continue;
            }
            for a in f.op(v).args() {
                snap_work.push(a);
            }
        }
        // Check all direct users of `fsw0`, `Zext(fsw0)`, `ftw0`, `Zext(ftw0)`, `mmx0`, `Zext(mmx0)`.
        let mut fsw_zexts: Vec<Value> = Vec::new();
        let mut ftw_zexts: Vec<Value> = Vec::new();
        let mut mmx_zexts: Vec<Value> = Vec::new();
        for b in &f.blocks {
            for &v in &b.insts {
                if let Op::Cast(Cast::Zext, x) = f.op(v) {
                    if fsw0 == Some(x) {
                        fsw_zexts.push(v);
                    }
                    if ftw0 == Some(x) {
                        ftw_zexts.push(v);
                    }
                    if mmx0 == Some(x) {
                        mmx_zexts.push(v);
                    }
                }
            }
        }
        for (bi, b) in f.blocks.iter().enumerate() {
            for &v in &b.insts {
                let is_snap_only = bi == 0 && snap_val[v.0 as usize] && !self.live(v);
                if is_snap_only {
                    continue;
                }
                for a in f.op(v).args() {
                    if fsw0 == Some(a) && !fsw_zexts.contains(&v) {
                        if defer_fsw.is_some_and(|(si, fe, _)| v == si && fe == a) {
                            continue;
                        }
                        return None;
                    }
                    if ftw0 == Some(a) && !ftw_zexts.contains(&v) {
                        if defer_ftw.is_some_and(|(si, fe, _, _)| v == si && fe == a) {
                            continue;
                        }
                        return None;
                    }
                    if mmx0 == Some(a) && !mmx_zexts.contains(&v) {
                        return None;
                    }
                    if fsw_zexts.contains(&a) && !allowed_fsw_zext_users.contains(&v) {
                        return None;
                    }
                    if ftw_zexts.contains(&a) && !allowed_ftw_zext_users.contains(&v) {
                        return None;
                    }
                    if mmx_zexts.contains(&a) && !allowed_mmx_zext_users.contains(&v) {
                        return None;
                    }
                }
            }
            if let Some(t) = &b.term {
                let mut bad = false;
                t.for_each_use(|a| {
                    if fsw0 == Some(a)
                        || ftw0 == Some(a)
                        || mmx0 == Some(a)
                        || fsw_zexts.contains(&a)
                        || ftw_zexts.contains(&a)
                        || mmx_zexts.contains(&a)
                    {
                        bad = true;
                    }
                });
                if bad {
                    return None;
                }
            }
        }

        // Partition slots into read-only (`ro_slots`) vs written (`st_homes` in `v16..v23`).
        let mut ro_slots: Vec<(u8, Vec<Value>)> = Vec::new();
        let mut st_homes: Vec<(u8, PReg, Value, Value)> = Vec::new();
        let mut get_st_home: Vec<(Value, u8, PReg)> = Vec::new();
        for s in 0..8u8 {
            if let Some((set_inst, end_val)) = slot_set[s as usize] {
                let home = PReg::v(16 + st_homes.len() as u8);
                st_homes.push((s, home, set_inst, end_val));
                for &gv in &read_gets[s as usize] {
                    get_st_home.push((gv, s, home));
                }
            } else if !read_gets[s as usize].is_empty() {
                ro_slots.push((s, read_gets[s as usize].clone()));
            }
        }
        if st_homes.is_empty()
            && ro_slots.is_empty()
            && defer_fsw.is_none()
            && defer_ftw.is_none()
            && defer_fip.is_none()
            && defer_mmx.is_none()
        {
            return None;
        }

        Some(LoopX87 {
            fsw0,
            base_top_val,
            ftw0,
            mmx0,
            defer_fsw,
            defer_ftw,
            defer_fip,
            defer_mmx,
            ro_slots,
            st_homes,
            get_st_home,
        })
    }

    /// Recompute `self.hot_live` for `Block(0)` when `LoopX87` is active so deferred
    /// `SetX87*` / `GetX87Ctrl(Fsw/Ftw/MmxMask)` and their pure address/tag-mask chains are
    /// skipped inside `Block(0)` (and materialized on demand in post-loop/fault stubs).
    fn recompute_loop_x87_hot_live(&mut self, lx: &LoopX87, in_loop: &[bool]) {
        let f = self.f;
        let n = f.insts.len();
        let mut lb = self
            .loop_bufs
            .take()
            .unwrap_or_else(|| Box::new(LoopBufs::default()));
        lb.deferred.clear();
        lb.deferred.resize(n, false);
        if let Some(fsw0) = lx.fsw0 {
            lb.deferred[fsw0.0 as usize] = true;
        }
        if let Some(ftw0) = lx.ftw0 {
            lb.deferred[ftw0.0 as usize] = true;
        }
        if let Some(mmx0) = lx.mmx0 {
            lb.deferred[mmx0.0 as usize] = true;
        }
        if let Some((si, _, _)) = lx.defer_fsw {
            lb.deferred[si.0 as usize] = true;
        }
        if let Some((si, _, _, _)) = lx.defer_ftw {
            lb.deferred[si.0 as usize] = true;
        }
        if let Some((si, _)) = lx.defer_fip {
            lb.deferred[si.0 as usize] = true;
        }
        if let Some((si, _, _)) = lx.defer_mmx {
            lb.deferred[si.0 as usize] = true;
        }
        for &(_, _, si, _) in &lx.st_homes {
            lb.deferred[si.0 as usize] = true;
        }
        for (_, gvs) in &lx.ro_slots {
            for &gv in gvs {
                lb.deferred[gv.0 as usize] = true;
            }
        }
        for &(gv, _, _) in &lx.get_st_home {
            lb.deferred[gv.0 as usize] = true;
        }

        lb.cold_trap.clear();
        lb.cold_trap.resize(f.blocks.len(), false);
        for b in &f.blocks {
            if let Some(Term::BrIf { then, .. }) = &b.term
                && self.is_trap_exit(*then)
            {
                lb.cold_trap[then.0 as usize] = true;
            }
        }

        lb.in_b0.clear();
        lb.in_b0.resize(n, false);
        for &v in &f.blocks[0].insts {
            lb.in_b0[v.0 as usize] = true;
        }

        // Values `leave_loop_to_post()` materializes at `!in_loop` entry.
        lb.post_bound.clear();
        lb.post_bound.resize(n, false);
        if let Some(bt) = lx.base_top_val {
            lb.post_bound[bt.0 as usize] = true;
        }
        if let Some((_, fe, _)) = lx.defer_fsw {
            lb.post_bound[fe.0 as usize] = true;
        }
        if let Some((_, fe, _, _)) = lx.defer_ftw {
            lb.post_bound[fe.0 as usize] = true;
        }
        if let Some((_, me, _)) = lx.defer_mmx {
            lb.post_bound[me.0 as usize] = true;
        }

        // 1. In-loop hot liveness (excluding deferred x87 effects, seeding `st_homes` `end_val`s).
        lb.in_live.clear();
        lb.in_live.resize(n, false);
        lb.x87_work.clear();
        for (bi, b) in f.blocks.iter().enumerate() {
            if !in_loop[bi] {
                continue;
            }
            for &v in &b.insts {
                if (f.op(v).has_effect()
                    || (matches!(f.op(v), Op::X87Cmp { .. }) && self.hot_live[v.0 as usize]))
                    && !lb.deferred[v.0 as usize]
                {
                    lb.x87_work.push(v.0);
                }
            }
            if !lb.cold_trap[bi]
                && let Some(t) = &b.term
            {
                t.for_each_use(|a| lb.x87_work.push(a.0));
            }
            lb.x87_work.extend(b.params.iter().map(|p| p.0));
        }
        for &(_, _, _, end_val) in &lx.st_homes {
            lb.x87_work.push(end_val.0);
        }
        while let Some(v) = lb.x87_work.pop() {
            if core::mem::replace(&mut lb.in_live[v as usize], true) {
                continue;
            }
            if lb.deferred[v as usize] {
                continue;
            }
            for a in f.insts[v as usize].op.args() {
                lb.x87_work.push(a.0);
            }
        }

        // 2. Post-loop (`!in_loop`) liveness, stopping at `post_bound` values and sinking
        //    pure `Block(0)` chains rooted purely in `post_bound` + `Const` (e.g. `slot_phys`).
        lb.post_pure_b0.clear();
        lb.post_pure_b0.resize(n, false);
        for &v in &f.blocks[0].insts {
            if lb.post_bound[v.0 as usize] {
                lb.post_pure_b0[v.0 as usize] = true;
            } else if Self::is_deferrable_pure(f.op(v)) && self.flags_of[v.0 as usize].is_none() {
                let all_derived = f
                    .op(v)
                    .args()
                    .all(|a| lb.post_pure_b0[a.0 as usize] || matches!(f.op(a), Op::Const(_)));
                if all_derived {
                    lb.post_pure_b0[v.0 as usize] = true;
                }
            }
        }

        lb.out_live.clear();
        lb.out_live.resize(n, false);
        for (bi, b) in f.blocks.iter().enumerate() {
            if in_loop[bi] {
                continue;
            }
            for &v in &b.insts {
                if f.op(v).has_effect()
                    || (matches!(f.op(v), Op::X87Cmp { .. }) && self.hot_live[v.0 as usize])
                {
                    lb.x87_work.push(v.0);
                }
            }
            if !lb.cold_trap[bi]
                && let Some(t) = &b.term
            {
                t.for_each_use(|a| lb.x87_work.push(a.0));
            }
            lb.x87_work.extend(b.params.iter().map(|p| p.0));
        }
        while let Some(v) = lb.x87_work.pop() {
            if core::mem::replace(&mut lb.out_live[v as usize], true) {
                continue;
            }
            if lb.in_b0[v as usize] && lb.post_pure_b0[v as usize] {
                continue;
            }
            for a in f.insts[v as usize].op.args() {
                lb.x87_work.push(a.0);
            }
        }

        for i in 0..n {
            if lb.in_b0[i] {
                self.hot_live[i] = lb.in_live[i] || (lb.out_live[i] && !lb.post_pure_b0[i]);
            }
        }
        self.loop_bufs = Some(lb);
    }

    /// Detect a preheader-hoistable 16-byte or 32-byte alignment check at the start of `Block(0)`
    /// (before any memory access or state write, with all base terms mod-16/32 loop-invariant).
    fn detect_preheader_align(
        &self,
        backedges: &[(usize, &ExitState)],
        entry_flags: Option<Value>,
    ) -> Vec<PreheaderAlignCheck> {
        let f = self.f;
        let b0 = f.block(Block(0));
        let Some(Term::BrIf { cond, then, .. }) = &b0.term else {
            return Vec::new();
        };
        let Some(Term::Exit {
            kind:
                ExitKind::Trap {
                    kind: TrapKind::Protection,
                    pc: trap_pc,
                },
            state: trap_state,
        }) = &f.block(*then).term
        else {
            return Vec::new();
        };
        // No side effects or memory accesses before the check in Block(0).
        for &v in &b0.insts {
            let op = f.op(v);
            if op.is_access()
                || matches!(
                    op,
                    Op::SyncSp(_)
                        | Op::SetDf(_)
                        | Op::SetEflagsSys(_)
                        | Op::SetSegBase(_, _)
                        | Op::SetMxcsr(_)
                        | Op::SetYmmHi(..)
                        | Op::SetX87Ctrl(..)
                        | Op::SetX87St { .. }
                        | Op::SetX87Assist { .. }
                        | Op::FCheckXm { .. }
                        | Op::FDenorm { store: true, .. }
                        | Op::FDenorm3 { store: true, .. }
                        | Op::Fence(_)
                )
            {
                return Vec::new();
            }
        }
        // Trap state must match exact unmodified entry state (`I3`).
        for g in 0..16u8 {
            if let Some(v) = trap_state.gpr[g as usize]
                && f.op(v) != Op::GetReg(Gpr(g))
            {
                return Vec::new();
            }
        }
        for x in 0..16u8 {
            if let Some(v) = trap_state.xmm[x as usize]
                && f.op(v) != Op::GetXmm(x)
            {
                return Vec::new();
            }
        }
        for y in 0..16u8 {
            if let Some(v) = trap_state.ymm_hi[y as usize]
                && f.op(v) != Op::GetYmmHi(y)
            {
                return Vec::new();
            }
        }
        if trap_state.x87.iter().any(Option::is_some) {
            return Vec::new();
        }
        if trap_state.flags.is_some() && trap_state.flags != entry_flags {
            return Vec::new();
        }
        let Some((addr, mask)) = self.aligned_check_addr(*cond) else {
            return Vec::new();
        };
        let Some(key) = self.align_key(addr, mask) else {
            return Vec::new();
        };
        let Some(key16) = self.align_key(addr, 15) else {
            return Vec::new();
        };
        if key.is_empty() {
            return Vec::new();
        }
        let mut gpr_terms = Vec::with_capacity(key.terms().len());
        for &(val_id, coeff) in key.terms() {
            let Op::GetReg(Gpr(g)) = f.op(Value(val_id)) else {
                return Vec::new();
            };
            if g == Gpr::RSP.0 && coeff != 1 {
                return Vec::new();
            }
            // Every term must be mod-(mask+1) invariant across every back-edge.
            if g != Gpr::RSP.0 {
                for (_, st) in backedges {
                    match st.gpr[g as usize] {
                        None => {}
                        Some(next_v) => {
                            let Some(nk) = self.align_key(next_v, mask) else {
                                return Vec::new();
                            };
                            if coeff.wrapping_mul(nk.c) & mask != 0 || nk.terms() != [(val_id, 1)] {
                                return Vec::new();
                            }
                        }
                    }
                }
            }
            gpr_terms.push((g, coeff));
        }
        vec![PreheaderAlignCheck {
            trap_pc: *trap_pc,
            mask,
            key,
            key16,
            gpr_terms,
        }]
    }

    /// Detect additional mod-16/32 loop-invariant alignment checks along the unconditional
    /// in-loop spine (following `BrIf` to `#GP` traps and unconditional `Br`s).
    /// Because earlier memory accesses may `#PF` or mutate state before these checks, a
    /// preheader failure jumps to the non-looped `unaligned_fallback` copy rather than
    /// trapping directly, keeping `I3` fault ordering and state 100% exact.
    fn detect_deferred_preheader_align(
        &self,
        in_loop: &[bool],
        backedges: &[(usize, &ExitState)],
        preheader_align: &[PreheaderAlignCheck],
    ) -> Vec<PreheaderAlignCheck> {
        let f = self.f;
        let mut out: Vec<PreheaderAlignCheck> = Vec::new();
        let mut bi = 0usize;
        let mut steps = 0usize;
        while bi < f.blocks.len() && in_loop[bi] && steps < f.blocks.len() {
            steps += 1;
            match &f.blocks[bi].term {
                Some(Term::Br(t, _)) => {
                    bi = t.0 as usize;
                }
                Some(Term::BrIf { cond, then, els }) => {
                    let Some(Term::Exit {
                        kind:
                            ExitKind::Trap {
                                kind: TrapKind::Protection,
                                pc: trap_pc,
                            },
                        ..
                    }) = &f.block(*then).term
                    else {
                        break;
                    };
                    if let Some((addr, mask)) = self.aligned_check_addr(*cond)
                        && let Some(key) = self.align_key(addr, mask)
                        && let Some(key16) = self.align_key(addr, 15)
                        && !key.is_empty()
                    {
                        let already = preheader_align.iter().chain(out.iter()).any(|c| {
                            (mask == 15 && c.key16 == key16)
                                || (mask == 31 && c.mask == 31 && c.key == key)
                        });
                        if !already {
                            let mut gpr_terms = Vec::with_capacity(key.terms().len());
                            let mut inv = true;
                            for &(val_id, coeff) in key.terms() {
                                let Op::GetReg(Gpr(g)) = f.op(Value(val_id)) else {
                                    inv = false;
                                    break;
                                };
                                if g == Gpr::RSP.0 && coeff != 1 {
                                    inv = false;
                                    break;
                                }
                                if g != Gpr::RSP.0 {
                                    for (_, st) in backedges {
                                        if let Some(next_v) = st.gpr[g as usize] {
                                            let ok =
                                                self.align_key(next_v, mask).is_some_and(|nk| {
                                                    coeff.wrapping_mul(nk.c) & mask == 0
                                                        && nk.terms() == [(val_id, 1)]
                                                });
                                            if !ok {
                                                inv = false;
                                                break;
                                            }
                                        }
                                    }
                                    if !inv {
                                        break;
                                    }
                                }
                                gpr_terms.push((g, coeff));
                            }
                            if inv {
                                out.push(PreheaderAlignCheck {
                                    trap_pc: *trap_pc,
                                    mask,
                                    key,
                                    key16,
                                    gpr_terms,
                                });
                            }
                        }
                    }
                    bi = els.0 as usize;
                }
                _ => break,
            }
        }
        out
    }

    /// Compute `(chk.key.0 + sum(coeff * home[g])) & chk.mask` into `x16` using `x16`/`x17` only.
    fn emit_align_check_expr(&mut self, chk: &PreheaderAlignCheck) {
        let x16 = Reg::P(SCRATCH0);
        let x17 = Reg::P(SCRATCH1);
        let mut acc_set = false;
        let mut base_reg: Option<Reg> = None;
        if chk.key.c != 0 {
            self.emit(Inst::MovWide {
                op: MovOp::Z,
                sz: Sz::X,
                rd: x16,
                imm16: chk.key.c as u16,
                hw: 0,
            });
            acc_set = true;
        }
        // When `chk.key.c == 0`, pick a `coeff == 1` term first so a subsequent
        // power-of-2 term (`coeff = 2^k`) folds into a single `add x16, base, src, lsl #k`.
        let first_unit = if !acc_set {
            chk.gpr_terms
                .iter()
                .position(|&(g, coeff)| coeff == 1 && g != Gpr::RSP.0)
        } else {
            None
        };
        if let Some(ui) = first_unit {
            base_reg = Some(Reg::P(HOMES[chk.gpr_terms[ui].0 as usize]));
        }
        for (ti, &(g, coeff)) in chk.gpr_terms.iter().enumerate() {
            if Some(ti) == first_unit {
                continue;
            }
            let src = if g == Gpr::RSP.0 {
                self.emit(Inst::AddImm {
                    op: AddOp::Add,
                    sz: Sz::X,
                    rd: x17,
                    rn: Reg::P(PReg::SP),
                    imm12: 0,
                    lsl12: false,
                });
                x17
            } else {
                Reg::P(HOMES[g as usize])
            };
            if coeff.is_power_of_two() {
                let sh = coeff.trailing_zeros() as u8;
                if let Some(br) = base_reg.take() {
                    self.alu_to(AluOp::Add, Sz::X, x16, br, src, Shift::Lsl, sh);
                    acc_set = true;
                } else if !acc_set {
                    self.alu_to(AluOp::Orr, Sz::X, x16, ZR, src, Shift::Lsl, sh);
                    acc_set = true;
                } else {
                    self.alu_to(AluOp::Add, Sz::X, x16, x16, src, Shift::Lsl, sh);
                }
            } else {
                self.emit(Inst::MovWide {
                    op: MovOp::Z,
                    sz: Sz::X,
                    rd: x17,
                    imm16: coeff as u16,
                    hw: 0,
                });
                self.emit(Inst::MulAdd {
                    sub: false,
                    sz: Sz::X,
                    rd: x17,
                    rn: src,
                    rm: x17,
                    ra: ZR,
                });
                if let Some(br) = base_reg.take() {
                    self.alu_to(AluOp::Add, Sz::X, x16, br, x17, Shift::Lsl, 0);
                    acc_set = true;
                } else if !acc_set {
                    self.alu_to(AluOp::Orr, Sz::X, x16, ZR, x17, Shift::Lsl, 0);
                    acc_set = true;
                } else {
                    self.alu_to(AluOp::Add, Sz::X, x16, x16, x17, Shift::Lsl, 0);
                }
            }
        }
        let rn = base_reg.unwrap_or(x16);
        self.emit(Inst::LogImm {
            op: LogOp::And,
            sz: Sz::X,
            rd: x16,
            rn,
            imm: chk.mask as u64,
        });
    }

    /// Decrement `self.uses[addr]` for every hoisted `PreheaderAlignCheck` trap inside
    /// `in_loop` (whose `BrIf` is skipped as proven-false), then re-check indexed
    /// `[base + idx<<s]` folding for `Load`/`Store` in `in_loop` (including across the
    /// single-predecessor chain of hoisted alignment `BrIf` blocks!).
    pub(super) fn refold_preheader_aligned_addrs(&mut self, preds_list: &[Vec<usize>]) {
        let Some(li) = &self.loop_info else {
            return;
        };
        if self.f.x86 || (li.preheader_align.is_empty() && li.deferred_align.is_empty()) {
            return;
        }
        let f = self.f;
        let nb = f.blocks.len();
        let n = f.insts.len();
        let mut lb = self
            .loop_bufs
            .take()
            .unwrap_or_else(|| Box::new(LoopBufs::default()));
        let Some(li) = &self.loop_info else {
            self.loop_bufs = Some(lb);
            return;
        };
        lb.def_block.clear();
        lb.def_block.resize(n, 0);
        for (bi, b) in f.blocks.iter().enumerate() {
            for &p in &b.params {
                lb.def_block[p.0 as usize] = bi;
            }
            for &v in &b.insts {
                lb.def_block[v.0 as usize] = bi;
            }
        }
        let matches_hoisted = |a: Value, mask: u8| -> bool {
            let k16 = self.align_key(a, 15);
            let k32 = (mask == 31).then(|| self.align_key(a, 31)).flatten();
            li.preheader_align
                .iter()
                .chain(li.deferred_align.iter())
                .any(|c| {
                    if mask == 31 {
                        c.mask == 31 && k32.is_some_and(|k| k == c.key)
                    } else {
                        k16.is_some_and(|k| !k.is_empty() && k == c.key16)
                    }
                })
        };
        lb.skipped_brif.clear();
        lb.skipped_brif.resize(nb, false);
        lb.to_dec.clear();
        for (bi, b) in f.blocks.iter().enumerate() {
            if !li.in_loop[bi] {
                continue;
            }
            if let Some(Term::BrIf { cond, then, .. }) = &b.term
                && self.is_trap_exit(*then)
                && self.uses[cond.0 as usize] == 1
                && let Op::Icmp(IntCc::Ne, x, y) = f.op(*cond)
                && let Some((addr, mask)) = self.aligned_check_addr(*cond)
                && matches_hoisted(addr, mask)
            {
                let and_v = if self.konst(y) == Some(0) { x } else { y };
                if self.uses[and_v.0 as usize] == 1 && self.flags_of[and_v.0 as usize].is_none() {
                    lb.skipped_brif[bi] = true;
                    lb.to_dec.push((addr, and_v));
                }
            }
        }
        if lb.to_dec.is_empty() {
            self.loop_bufs = Some(lb);
            return;
        }
        for &(addr, and_v) in &lb.to_dec {
            self.fold[and_v.0 as usize] = true;
            self.uses[addr.0 as usize] = self.uses[addr.0 as usize].saturating_sub(1);
        }
        let Some(li) = &self.loop_info else {
            self.loop_bufs = Some(lb);
            return;
        };
        let skipped_brif = &lb.skipped_brif;
        let def_block = &lb.def_block;
        let same_hoisted_spine = |mut cur: usize, target_def: usize| -> bool {
            let mut steps = 0usize;
            while cur != target_def && steps < nb {
                steps += 1;
                if preds_list[cur].len() != 1 {
                    return false;
                }
                let p = preds_list[cur][0];
                if !li.in_loop[p] {
                    return false;
                }
                let ok = match &f.blocks[p].term {
                    Some(Term::Br(t, args)) => t.0 as usize == cur && args.is_empty(),
                    Some(Term::BrIf { els, .. }) => skipped_brif[p] && els.0 as usize == cur,
                    _ => false,
                };
                if !ok {
                    return false;
                }
                cur = p;
            }
            cur == target_def
        };
        let fits_reg_idx = |side: Value, bytes: u32, fold: &[bool]| -> bool {
            if let Op::Bin(BinOp::Shl, _, k) = f.op(side)
                && fold[side.0 as usize]
            {
                return bytes > 1
                    && matches!(f.op(k), Op::Const(c) if c == bytes.trailing_zeros() as u64);
            }
            true
        };
        let large_const = |c: u64, bytes: u32| {
            let s = c as i64;
            c != 0
                && imm12(c).is_none()
                && !(-256..=255).contains(&s)
                && !(c.is_multiple_of(bytes as u64) && c / bytes as u64 <= 4095)
        };
        for (bi, b) in f.blocks.iter().enumerate() {
            if !li.in_loop[bi] {
                continue;
            }
            for &v in &b.insts {
                let cand = match f.op(v) {
                    Op::Load { addr, ord, .. }
                        if f.ty(v) == Ty::V128
                            || matches!(ord, Ordering::Plain | Ordering::TsoSplit) =>
                    {
                        let bytes = if f.ty(v) == Ty::V128 {
                            16
                        } else {
                            f.ty(v).bits() / 8
                        };
                        Some((addr, bytes))
                    }
                    Op::Store {
                        addr, v: x, ord, ..
                    } if (f.ty(x) == Ty::V128
                        && (ord == Ordering::Plain
                            || ord == Ordering::TsoSplit
                            || !self.feat().lrcpc2))
                        || (f.ty(x) != Ty::V128
                            && matches!(ord, Ordering::Plain | Ordering::TsoSplit)
                            && (!self.fold[x.0 as usize]
                                || matches!(f.ty(x), Ty::I32 | Ty::I64))) =>
                    {
                        let bytes = if f.ty(x) == Ty::V128 {
                            16
                        } else {
                            f.ty(x).bits() / 8
                        };
                        Some((addr, bytes))
                    }
                    _ => None,
                };
                if let Some((addr, bytes)) = cand
                    && f.ty(addr) == Ty::I64
                    && self.uses[addr.0 as usize] == 1
                    && same_hoisted_spine(bi, def_block[addr.0 as usize])
                    && self.flags_of[addr.0 as usize].is_none()
                    && self.carry[addr.0 as usize].is_none()
                    && !self.narrow32[addr.0 as usize]
                    && !self.fold[addr.0 as usize]
                    && let Op::Bin(BinOp::Add, lhs, rhs) = f.op(addr)
                    && match (self.konst(lhs), self.konst(rhs)) {
                        (None, None) => true,
                        (Some(c), None) | (None, Some(c)) => large_const(c, bytes),
                        (Some(_), Some(_)) => false,
                    }
                    && fits_reg_idx(lhs, bytes, &self.fold)
                    && fits_reg_idx(rhs, bytes, &self.fold)
                {
                    self.fold[addr.0 as usize] = true;
                }
            }
        }
        self.loop_bufs = Some(lb);
    }

    /// Detect a single-backedge counted loop whose exit compare can be clamped in the
    /// preheader to `<= chunk` iterations, eliminating per-iteration `trip` (`sub; cbnz`).
    #[allow(clippy::too_many_arguments)]
    fn detect_counted_loop(
        &mut self,
        preds_list: &[Vec<usize>],
        in_loop: &[bool],
        is_backedge: &[bool],
        backedges: &[(usize, &ExitState)],
        flags: LoopFlags,
        entry_flags: Option<Value>,
        ymm_zero_mask: u16,
        post_unwritten_ymm_zero: u16,
        x87: Option<&LoopX87>,
    ) -> Option<CountedChunk> {
        let f = self.f;
        if self.fuel_poll
            || backedges.len() != 1
            || !matches!(flags, LoopFlags::Dead | LoopFlags::DeferredCold { .. })
        {
            return None;
        }
        let (be_bi, s_back) = backedges[0];
        let be_blk = &f.blocks[be_bi];
        let be_pure_exit = matches!(be_blk.term, Some(Term::Exit { .. }))
            && be_blk.params.is_empty()
            && be_blk
                .insts
                .iter()
                .all(|&v| matches!(f.op(v), Op::GuestPc(_)));
        if preds_list[be_bi].len() != 1 || !be_pure_exit {
            return None;
        }
        let cmp_bi = preds_list[be_bi][0];
        let Some(Term::BrIf { cond, then, els }) = f.blocks[cmp_bi].term else {
            return None;
        };
        let (exit_bi, inverted, exit_before_be) = if then.0 as usize == be_bi
            && be_bi == cmp_bi + 1
            && els.0 as usize == cmp_bi + 2
        {
            (els.0 as usize, false, false)
        } else if els.0 as usize == be_bi && be_bi == cmp_bi + 1 && then.0 as usize == cmp_bi + 2 {
            (then.0 as usize, true, false)
        } else if els.0 as usize == be_bi
            && then.0 as usize == cmp_bi + 1
            && be_bi == cmp_bi + 2
            && self.is_exit_only(then)
        {
            (then.0 as usize, true, true)
        } else {
            return None;
        };
        if exit_bi >= f.blocks.len()
            || preds_list[exit_bi].len() != 1
            || !f.blocks[exit_bi].params.is_empty()
            || in_loop[exit_bi]
        {
            return None;
        }
        let Op::Cond(fl, raw_cc) = f.op(cond) else {
            return None;
        };
        let cc = if inverted { raw_cc.negate() } else { raw_cc };
        if !matches!(
            cc,
            Cc::Ne | Cc::B | Cc::Be | Cc::A | Cc::Ae | Cc::L | Cc::Le | Cc::G | Cc::Ge
        ) {
            return None;
        }
        // All flags read by `cc` must come from one `FlagOp::Sub` (or countdown `Add`) producer `fl_src`.
        let need = cc.reads();
        let mut fl_src_opt = None;
        for &flag in &Flag::ALL {
            if need.has(flag) {
                let s = self.src(fl, flag);
                match fl_src_opt {
                    None => fl_src_opt = Some(s),
                    Some(prev) if prev == s => {}
                    Some(_) => return None,
                }
            }
        }
        let fl_src = fl_src_opt?;
        let Op::Flags { op: fl_op, a, b, r } = f.op(fl_src) else {
            return None;
        };
        if !matches!(fl_op, FlagOp::Sub | FlagOp::Add) {
            return None;
        }
        let sz = match f.ty(a) {
            Ty::I32 => Sz::W,
            Ty::I64 => Sz::X,
            _ => return None,
        };
        if self.carry[r.0 as usize].is_some() {
            return None;
        }
        // Ensure `fl_src` is not consumed by any other hot `Cond`/`FlagsBits`/`FlagsSel` inside `in_loop`.
        for (bi, blk) in f.blocks.iter().enumerate() {
            if !in_loop[bi] {
                continue;
            }
            for &v in &blk.insts {
                if v == cond || !self.hot_live[v.0 as usize] {
                    continue;
                }
                match f.op(v) {
                    Op::Cond(cfl, ccc) => {
                        for &flag in &Flag::ALL {
                            if ccc.reads().has(flag) && self.src(cfl, flag) == fl_src {
                                return None;
                            }
                        }
                    }
                    Op::FlagsBits(cfl) => {
                        for &flag in &Flag::ALL {
                            if self.src(cfl, flag) == fl_src {
                                return None;
                            }
                        }
                    }
                    Op::FlagsSel { new, old, .. } => {
                        for src_fl in [new, old] {
                            for &flag in &Flag::ALL {
                                if self.src(src_fl, flag) == fl_src {
                                    return None;
                                }
                            }
                        }
                    }
                    _ => {}
                }
            }
        }

        // Match induction variable `iv_next = iv0 +/- step` against `s_back.gpr[iv_gpr]`.
        let unwrap_getreg = |v: Value| -> Option<(u8, Value)> {
            match f.op(v) {
                Op::GetReg(Gpr(g)) if g != Gpr::RSP.0 => Some((g, v)),
                Op::Cast(Cast::Trunc, inner) if sz == Sz::W => match f.op(inner) {
                    Op::GetReg(Gpr(g)) if g != Gpr::RSP.0 => Some((g, inner)),
                    _ => None,
                },
                _ => None,
            }
        };
        let match_iv = |v: Value| -> Option<(u8, Value, i64)> {
            let (iv0, step) = match f.op(v) {
                Op::Bin(BinOp::Add, x, y) => {
                    if let Some(k) = self.konst(y) {
                        (
                            x,
                            if sz == Sz::W {
                                (k as i32) as i64
                            } else {
                                k as i64
                            },
                        )
                    } else {
                        let k = self.konst(x)?;
                        (
                            y,
                            if sz == Sz::W {
                                (k as i32) as i64
                            } else {
                                k as i64
                            },
                        )
                    }
                }
                Op::Bin(BinOp::Sub, x, y) => {
                    let k = self.konst(y)?;
                    let s = if sz == Sz::W {
                        (k as i32) as i64
                    } else {
                        k as i64
                    };
                    (x, s.checked_neg()?)
                }
                _ => return None,
            };
            let (g, iv0_val) = unwrap_getreg(iv0)?;
            if !(1..=4096).contains(&step.unsigned_abs()) {
                return None;
            }
            let back_v = s_back.gpr[g as usize]?;
            let back_matches = back_v == v
                || (sz == Sz::W
                    && matches!(f.op(back_v), Op::Cast(Cast::Zext, inner) if inner == v));
            back_matches.then_some((g, iv0_val, step))
        };
        let match_limit = |v: Value, iv_gpr: u8| -> Option<CountedLimit> {
            if let Some(c) = self.konst(v) {
                let c_eff = if sz == Sz::W { c & 0xffff_ffff } else { c };
                return Some(CountedLimit::Const(c_eff));
            }
            let (g, _) = unwrap_getreg(v)?;
            if g == iv_gpr {
                return None;
            }
            let inv = match s_back.gpr[g as usize] {
                None => true,
                Some(bv) => f.op(bv) == Op::GetReg(Gpr(g)),
            };
            inv.then_some(CountedLimit::Gpr(g))
        };

        // Case 1: Countdown `dec r; jne` / `sub r, k; jne` / `add r, -k; jne` where
        // `fl_src`'s own result `r` IS `iv_next` and `jne` tests `iv_next != 0`
        // (`LoopFlags::Dead`, `s_back.flags_live == 0`). Also supported when only
        // `exit_bi` (where `iv_next == 0`) reads `fl_src` via its `Term::Exit` /
        // post-loop fault snapshots and nothing post-loop depends on `iv0_val`.
        let fl_reads_src = |arg: Value, mask: FlagSet| -> bool {
            f.ty(arg) == Ty::Flags
                && Flag::ALL
                    .iter()
                    .any(|&fl| mask.has(fl) && self.src(arg, fl) == fl_src)
        };
        let mut in_loop_pcs_for_snap = Vec::new();
        let mut exit_bi_pcs_for_snap = Vec::new();
        for (bi, blk) in f.blocks.iter().enumerate() {
            for &v in &blk.insts {
                if let Op::GuestPc(pc) = f.op(v) {
                    if in_loop[bi] {
                        in_loop_pcs_for_snap.push(pc);
                    } else if bi == exit_bi {
                        exit_bi_pcs_for_snap.push(pc);
                    }
                }
            }
        }
        let exit_reads_fl_src = {
            let mut reads = false;
            for (bi, eb) in f.blocks.iter().enumerate() {
                if in_loop[bi] {
                    continue;
                }
                if eb.insts.iter().any(|&v| {
                    let mut hit = false;
                    f.op(v).for_each_arg(|arg| {
                        if fl_reads_src(arg, FlagSet::ALL) {
                            hit = true;
                        }
                    });
                    hit
                }) {
                    reads = true;
                    break;
                }
                match &eb.term {
                    Some(Term::Br(_, args)) => {
                        if args.iter().any(|&arg| fl_reads_src(arg, FlagSet::ALL)) {
                            reads = true;
                            break;
                        }
                    }
                    Some(Term::Exit { state, .. }) => {
                        if state.flags_live.0 != 0
                            && state
                                .flags
                                .is_some_and(|efl| fl_reads_src(efl, state.flags_live))
                        {
                            reads = true;
                            break;
                        }
                    }
                    Some(Term::BrIf { cond, .. }) if fl_reads_src(*cond, FlagSet::ALL) => {
                        reads = true;
                        break;
                    }
                    Some(Term::BrIf { .. }) | None => {}
                }
            }
            if !reads {
                reads = f
                    .snapshots
                    .iter()
                    .any(|(_, st)| st.flags.is_some_and(|efl| fl_reads_src(efl, FlagSet::ALL)));
            }
            reads
        };
        let can_result_exit_flags = |g: u8, iv0_v: Value| -> bool {
            if !matches!(f.blocks[exit_bi].term, Some(Term::Exit { .. })) {
                return false;
            }
            // No other `!in_loop` block may read `fl_src`, and `exit_bi` itself must
            // not execute flag-producing/consuming ops that could overwrite `NZCV`.
            for (bi, eb) in f.blocks.iter().enumerate() {
                if in_loop[bi] {
                    continue;
                }
                if bi == exit_bi {
                    if eb.insts.iter().any(|&v| {
                        matches!(
                            f.op(v),
                            Op::Flags { .. }
                                | Op::FlagsMerge { .. }
                                | Op::FlagsSel { .. }
                                | Op::Cond(..)
                                | Op::FlagsBits(_)
                                | Op::FCheckXm { .. }
                                | Op::FCmpMask { .. }
                        )
                    }) {
                        return false;
                    }
                    continue;
                }
                if eb.insts.iter().any(|&v| {
                    let mut hit = false;
                    f.op(v).for_each_arg(|arg| {
                        if fl_reads_src(arg, FlagSet::ALL) {
                            hit = true;
                        }
                    });
                    hit
                }) {
                    return false;
                }
                match &eb.term {
                    Some(Term::Br(_, args))
                        if args.iter().any(|&arg| fl_reads_src(arg, FlagSet::ALL)) =>
                    {
                        return false;
                    }
                    Some(Term::Exit { state, .. })
                        if state.flags_live.0 != 0
                            && state
                                .flags
                                .is_some_and(|efl| fl_reads_src(efl, state.flags_live)) =>
                    {
                        return false;
                    }
                    Some(Term::BrIf { cond, .. }) if fl_reads_src(*cond, FlagSet::ALL) => {
                        return false;
                    }
                    _ => {}
                }
            }
            // Only snapshots belonging to `exit_bi` (where `iv_next == 0`) may read `fl_src`.
            for &(pc, ref st) in &f.snapshots {
                if st.flags.is_some_and(|efl| fl_reads_src(efl, FlagSet::ALL))
                    && (in_loop_pcs_for_snap.contains(&pc) || !exit_bi_pcs_for_snap.contains(&pc))
                {
                    return false;
                }
            }
            // Ensure nothing evaluated in `exit_bi` (or its snapshots) reads `iv0_v` /
            // `GetReg(g)` outside `fl_src` and constant-0 `FlagOp::Logic` `CF`/`OF`.
            // Values already materialized inside `in_loop` (non-folded, non-flag
            // `hot_live` values like `v2 = Add(rax, rcx)`) live in their own register
            // before `iv_next` overwrites `HOMES[g]`, so we stop walking at them.
            let depends_on_iv0 = |root: Value| -> bool {
                let mut stack = [Value(0); 32];
                let mut sp = 0usize;
                stack[sp] = root;
                sp += 1;
                let mut steps = 0usize;
                while sp > 0 {
                    sp -= 1;
                    let cur = stack[sp];
                    if cur == iv0_v || f.op(cur) == Op::GetReg(Gpr(g)) {
                        return true;
                    }
                    if cur == r {
                        continue;
                    }
                    // Already materialized into a register in the loop body before `iv_next`
                    // overwrites `HOMES[g]` (unless it's a lazy `Flags` / `Cast` / folded op).
                    if self.hot_live[cur.0 as usize]
                        && !self.fold[cur.0 as usize]
                        && f.ty(cur) != Ty::Flags
                        && !matches!(f.op(cur), Op::Cast(..) | Op::Const(_))
                    {
                        continue;
                    }
                    steps += 1;
                    if steps > 64 {
                        return true;
                    }
                    let mut overflow = false;
                    f.op(cur).for_each_arg(|arg| {
                        if arg != r {
                            if sp < stack.len() {
                                stack[sp] = arg;
                                sp += 1;
                            } else {
                                overflow = true;
                            }
                        }
                    });
                    if overflow {
                        return true;
                    }
                }
                false
            };
            let state_ok = |st: &ExitState, live_mask: FlagSet| -> bool {
                if st.gpr.iter().flatten().any(|&v| depends_on_iv0(v))
                    || st.xmm.iter().flatten().any(|&v| depends_on_iv0(v))
                    || st.ymm_hi.iter().flatten().any(|&v| depends_on_iv0(v))
                {
                    return false;
                }
                if let Some(efl) = st.flags {
                    for &fl in &Flag::ALL {
                        if !live_mask.has(fl) {
                            continue;
                        }
                        let src = self.src(efl, fl);
                        if src == fl_src {
                            continue;
                        }
                        if matches!(
                            f.op(src),
                            Op::Flags {
                                op: FlagOp::Logic,
                                ..
                            }
                        ) && matches!(fl, Flag::Cf | Flag::Of)
                        {
                            continue;
                        }
                        if depends_on_iv0(src) {
                            return false;
                        }
                    }
                }
                true
            };
            if f.blocks[exit_bi].insts.iter().any(|&v| {
                let mut hit = false;
                f.op(v).for_each_arg(|arg| {
                    if depends_on_iv0(arg) {
                        hit = true;
                    }
                });
                hit
            }) {
                return false;
            }
            if let Some(Term::Exit { state, .. }) = &f.blocks[exit_bi].term
                && !state_ok(state, state.flags_live)
            {
                return false;
            }
            for &(pc, ref st) in &f.snapshots {
                if exit_bi_pcs_for_snap.contains(&pc) && !state_ok(st, FlagSet::ALL) {
                    return false;
                }
            }
            true
        };
        let (
            is_result_cmp,
            result_exit_flags,
            iv_on_left,
            iv_next,
            iv_gpr,
            iv0_val,
            step,
            lim_val,
            lim,
        ) = if cc == Cc::Ne
            && matches!(flags, LoopFlags::Dead)
            && s_back.flags_live.0 == 0
            && let Some((g, iv0_v, s)) = match_iv(r)
            && s.unsigned_abs().is_power_of_two()
            && let Some(ref_flags) = if !exit_reads_fl_src {
                Some(None)
            } else if !can_result_exit_flags(g, iv0_v) {
                None
            } else if fl_op == FlagOp::Sub {
                // `a - b == 0` => `a == b`: SF=0, ZF=1, PF=1, OF=0, CF=0, AF=0 for every `b`.
                Some(Some((true, false)))
            } else {
                // `FlagOp::Add`: `a + k == 0 (mod 2^N)`. Derive CF/AF/OF from ADD's own
                // constant operand, NOT the net IV step (e.g. `sub r, 17; add r, 16` has
                // step = -1 but k = 16 => AF = 0; `dec r; add r, 0` has k = 0 => CF = 0, AF = 0).
                let add_k = self.konst(b).or_else(|| self.konst(a));
                let (mask, sign_bit) = if sz == Sz::W {
                    (0xffff_ffffu64, 1u64 << 31)
                } else {
                    (u64::MAX, 1u64 << 63)
                };
                match add_k.map(|k| k & mask) {
                    Some(0) => Some(Some((true, false))),
                    Some(k) if k != sign_bit => Some(Some((false, (k & 0xf) != 0))),
                    _ => None,
                }
            } {
            (
                true,
                ref_flags,
                true,
                r,
                g,
                iv0_v,
                s,
                b,
                CountedLimit::Const(0),
            )
        } else {
            if fl_op != FlagOp::Sub || self.hot_uses[r.0 as usize] > 1 {
                return None;
            }
            if let Some((g, iv0_v, s)) = match_iv(a)
                && let Some(lim) = match_limit(b, g)
            {
                (false, None, true, a, g, iv0_v, s, b, lim)
            } else if let Some((g, iv0_v, s)) = match_iv(b)
                && let Some(lim) = match_limit(a, g)
            {
                (false, None, false, b, g, iv0_v, s, a, lim)
            } else {
                return None;
            }
        };

        let kind = match (cc, iv_on_left, step > 0) {
            (Cc::Ne, _, _) if step.unsigned_abs().is_power_of_two() => CountedKind::Ne,
            (Cc::B, true, true) | (Cc::A, false, true) => CountedKind::Ult,
            (Cc::Be, true, true) | (Cc::Ae, false, true) => CountedKind::Ule,
            (Cc::A, true, false) | (Cc::B, false, false) => CountedKind::Ugt,
            (Cc::Ae, true, false) | (Cc::Be, false, false) => CountedKind::Uge,
            (Cc::L, true, true) | (Cc::G, false, true) => CountedKind::Slt,
            (Cc::Le, true, true) | (Cc::Ge, false, true) => CountedKind::Sle,
            (Cc::G, true, false) | (Cc::L, false, false) => CountedKind::Sgt,
            (Cc::Ge, true, false) | (Cc::Le, false, false) => CountedKind::Sge,
            _ => return None,
        };

        let gpr_unmod = |st: &ExitState, g: u8| match st.gpr[g as usize] {
            None => true,
            Some(v) => f.op(v) == Op::GetReg(Gpr(g)),
        };
        let has_unwritten_ymm_zero = |st: &ExitState, mask: u16| -> bool {
            mask != 0
                && (0..16u8).any(|y| (mask & (1 << y)) != 0 && st.ymm_hi[y as usize].is_none())
        };
        let flags_needs_iv_init = matches!(flags, LoopFlags::DeferredCold { .. });
        let x87_has_defer = x87.is_some_and(|lx| {
            lx.defer_fsw.is_some()
                || lx.defer_ftw.is_some()
                || lx.defer_fip.is_some()
                || lx.defer_mmx.is_some()
        });
        let mut x87_needs_iv_init = false;
        let mut ymm_needs_iv_init = post_unwritten_ymm_zero != 0;

        if flags_needs_iv_init {
            // Verify `iv_gpr` (and `lim_g` if register) are unmodified in every `ef`-reading
            // cold state so `finish_loop_exit_cold` can test `HOMES[iv_gpr] == iv_init` and
            // recompute `subs zr, real_lhs, real_rhs` on `iter > 0`.
            let ef = entry_flags?;
            let check_st = |st: &ExitState| -> bool {
                let Some(sfl) = st.flags else {
                    return true;
                };
                if self.cold_ef_mask(sfl, ef).is_none_or(|m| m.0 == 0) {
                    return true;
                }
                if !gpr_unmod(st, iv_gpr) {
                    return false;
                }
                if let CountedLimit::Gpr(lg) = lim
                    && !gpr_unmod(st, lg)
                {
                    return false;
                }
                true
            };
            for (_, snap) in &f.snapshots {
                if !check_st(snap) {
                    return None;
                }
            }
            for (bi, blk) in f.blocks.iter().enumerate() {
                if in_loop[bi] {
                    if let Some(Term::BrIf { then, els, .. }) = &blk.term {
                        for t in [*then, *els] {
                            if self.is_trap_exit(t)
                                && let Some(Term::Exit { state, .. }) = &f.block(t).term
                                && !check_st(state)
                            {
                                return None;
                            }
                        }
                    }
                    if !is_backedge[bi]
                        && let Some(Term::Exit { state, .. }) = &blk.term
                        && !check_st(state)
                    {
                        return None;
                    }
                }
            }
        }

        if x87_has_defer || ymm_zero_mask != 0 {
            for (bi, blk) in f.blocks.iter().enumerate() {
                if in_loop[bi] {
                    for &v in &blk.insts {
                        if let Op::GuestPc(pc) = f.op(v)
                            && let Some(snap) = f.snapshot(pc)
                        {
                            if x87_has_defer {
                                if !gpr_unmod(snap, iv_gpr) {
                                    return None;
                                }
                                x87_needs_iv_init = true;
                            }
                            if has_unwritten_ymm_zero(snap, ymm_zero_mask) {
                                if !gpr_unmod(snap, iv_gpr) {
                                    return None;
                                }
                                ymm_needs_iv_init = true;
                            }
                        }
                    }
                    if !is_backedge[bi]
                        && let Some(Term::Exit { state, .. }) = &blk.term
                        && has_unwritten_ymm_zero(state, ymm_zero_mask)
                    {
                        if !gpr_unmod(state, iv_gpr) {
                            return None;
                        }
                        ymm_needs_iv_init = true;
                    }
                    if let Some(Term::BrIf { then, els, .. }) = &blk.term {
                        for t in [*then, *els] {
                            if !in_loop[t.0 as usize]
                                && (self.is_exit_only(t) || self.is_trap_exit(t))
                                && let Some(Term::Exit { state, .. }) = &f.block(t).term
                                && has_unwritten_ymm_zero(state, ymm_zero_mask)
                            {
                                if !gpr_unmod(state, iv_gpr) {
                                    return None;
                                }
                                ymm_needs_iv_init = true;
                            }
                        }
                    }
                } else if post_unwritten_ymm_zero != 0 {
                    if let Some(Term::Exit { state, .. }) = &blk.term
                        && has_unwritten_ymm_zero(state, post_unwritten_ymm_zero)
                        && !gpr_unmod(state, iv_gpr)
                    {
                        return None;
                    }
                    for &v in &blk.insts {
                        if let Op::GuestPc(pc) = f.op(v)
                            && let Some(snap) = f.snapshot(pc)
                            && has_unwritten_ymm_zero(snap, post_unwritten_ymm_zero)
                            && !gpr_unmod(snap, iv_gpr)
                        {
                            return None;
                        }
                    }
                }
            }
        }

        let needs_iv_init = flags_needs_iv_init || x87_needs_iv_init || ymm_needs_iv_init;

        // Skip hot emission of `r = Sub(a, b)` for `cmp` (not countdown `dec` where `r` IS `iv_next`);
        // always clear `flags_of[r]` so the hot loop compares directly against `chunk_limit`.
        if !is_result_cmp {
            self.fold[r.0 as usize] = true;
        }
        self.flags_of[r.0 as usize] = None;

        Some(CountedChunk {
            be_bi,
            exit_bi,
            exit_before_be,
            fl_src,
            cond,
            iv_gpr,
            iv0_val,
            iv_next,
            lim_val,
            lim,
            iv_on_left,
            kind,
            sz,
            step,
            is_result_cmp,
            result_exit_flags,
            needs_iv_init,
            chunk_limit: ZR,
            iv_init: None,
        })
    }

    /// Parse an invariant frame load/store address `GetReg(g) +/- off` (or i386
    /// `zext32(GetReg(g) +/- off) + guest_base`) with `|off| <= 4095`.
    fn parse_frame_addr(&self, addr: Value) -> Option<(u8, i32, bool)> {
        let f = self.f;
        if f.x86 {
            let gb = f.guest_base;
            let inner = match f.op(addr) {
                _ if gb == 0 => addr,
                Op::Bin(BinOp::Add, z, c) if self.konst(c) == Some(gb) => z,
                Op::Bin(BinOp::Add, c, z) if self.konst(c) == Some(gb) => z,
                _ => return None,
            };
            let Op::Cast(Cast::Zext, t) = f.op(inner) else {
                // Direct `GetReg(g) + off` without wrap (when `upper_zero` elided it).
                let (mut cur, mut off) = (inner, 0i64);
                for _ in 0..4 {
                    match f.op(cur) {
                        Op::Bin(BinOp::Add, x, c) if let Some(k) = self.konst(c) => {
                            off = off.wrapping_add(k as u32 as i32 as i64);
                            cur = x;
                        }
                        Op::Bin(BinOp::Add, c, x) if let Some(k) = self.konst(c) => {
                            off = off.wrapping_add(k as u32 as i32 as i64);
                            cur = x;
                        }
                        Op::Bin(BinOp::Sub, x, c) if let Some(k) = self.konst(c) => {
                            off = off.wrapping_sub(k as u32 as i32 as i64);
                            cur = x;
                        }
                        _ => break,
                    }
                }
                let Op::GetReg(Gpr(g)) = f.op(cur) else {
                    return None;
                };
                return (off.abs() <= 4095).then_some((g, off as i32, true));
            };
            if f.ty(t) != Ty::I32 {
                return None;
            }
            let (x, d) = match f.op(t) {
                Op::Cast(Cast::Trunc, a) if f.ty(a) == Ty::I64 => match f.op(a) {
                    Op::Bin(BinOp::Add, x, c) if let Some(k) = self.konst(c) => {
                        (x, k as u32 as i32)
                    }
                    Op::Bin(BinOp::Add, c, x) if let Some(k) = self.konst(c) => {
                        (x, k as u32 as i32)
                    }
                    Op::Bin(BinOp::Sub, x, c) if let Some(k) = self.konst(c) => {
                        (x, (k as u32).wrapping_neg() as i32)
                    }
                    _ => (a, 0),
                },
                Op::Bin(BinOp::Add, xt, c)
                    if let Op::Cast(Cast::Trunc, x) = f.op(xt)
                        && f.ty(x) == Ty::I64
                        && let Some(k) = self.konst(c) =>
                {
                    (x, k as u32 as i32)
                }
                Op::Bin(BinOp::Add, c, xt)
                    if let Op::Cast(Cast::Trunc, x) = f.op(xt)
                        && f.ty(x) == Ty::I64
                        && let Some(k) = self.konst(c) =>
                {
                    (x, k as u32 as i32)
                }
                Op::Bin(BinOp::Sub, xt, c)
                    if let Op::Cast(Cast::Trunc, x) = f.op(xt)
                        && f.ty(x) == Ty::I64
                        && let Some(k) = self.konst(c) =>
                {
                    (x, (k as u32).wrapping_neg() as i32)
                }
                _ => return None,
            };
            let Op::GetReg(Gpr(g)) = f.op(x) else {
                return None;
            };
            return (d.abs() <= 4095).then_some((g, d, true));
        }
        let (mut cur, mut off) = (addr, 0i64);
        for _ in 0..4 {
            match f.op(cur) {
                Op::Bin(BinOp::Add, x, c) if let Some(k) = self.konst(c) => {
                    off = off.wrapping_add(k as i64);
                    cur = x;
                }
                Op::Bin(BinOp::Add, c, x) if let Some(k) = self.konst(c) => {
                    off = off.wrapping_add(k as i64);
                    cur = x;
                }
                Op::Bin(BinOp::Sub, x, c) if let Some(k) = self.konst(c) => {
                    off = off.wrapping_sub(k as i64);
                    cur = x;
                }
                _ => break,
            }
        }
        let Op::GetReg(Gpr(g)) = f.op(cur) else {
            return None;
        };
        (off.abs() <= 4095).then_some((g, off as i32, false))
    }

    /// Match an invariant address-base operand: `GetReg(g)`, `Zext(GetReg(g): I32)`,
    /// or `Zext(Trunc.I32(GetReg(g)))` (always verifying the `Zext` input is `Ty::I32`).
    fn inv_gpr_addr_base(&self, x: Value) -> Option<(u8, bool)> {
        let f = self.f;
        match f.op(x) {
            Op::GetReg(Gpr(g)) => Some((g, false)),
            Op::Cast(Cast::Zext, inner) if f.ty(inner) == Ty::I32 => match f.op(inner) {
                Op::GetReg(Gpr(g)) => Some((g, true)),
                Op::Cast(Cast::Trunc, gval) => match f.op(gval) {
                    Op::GetReg(Gpr(g)) => Some((g, true)),
                    _ => None,
                },
                _ => None,
            },
            _ => None,
        }
    }

    /// Select loop-invariant `PROOF_READONLY_PAGE` constant-address and strictly
    /// non-aliased `PROOF_FRAME_SLOT` `Plain` loads inside `in_loop` to hoist once
    /// into the preheader.
    fn select_hoist_ro_loads(
        &self,
        in_loop: &[bool],
        backedges: &[(usize, &ExitState)],
        preheader_align: &[PreheaderAlignCheck],
        used_neon_pre: usize,
        has_loop_x87: bool,
    ) -> Vec<HoistLoad> {
        let f = self.f;
        if f.provenance.is_empty() {
            return Vec::new();
        }
        // Leave >= 4-5 scratch NEON regs (`v16..v30`, plus `v8..v15` on `x86 && x87_mem`).
        let neon_cap: usize = if f.x86 && self.x87_mem { 16 } else { 11 };
        let mut neon_budget = if has_loop_x87 {
            0
        } else {
            neon_cap.saturating_sub(used_neon_pre + 1)
        };
        let mut gpr_budget = 2usize;

        // Bitmask of GPRs invariant across every back-edge (`RSP` is always invariant in x64).
        let mut inv_gpr = if f.x86 { 0u16 } else { 1u16 << Gpr::RSP.0 };
        for g in 0..16u8 {
            if !f.x86 && g == Gpr::RSP.0 {
                continue;
            }
            if backedges.iter().all(|(_, sb)| match sb.gpr[g as usize] {
                None => true,
                Some(bv) => f.op(bv) == Op::GetReg(Gpr(g)),
            }) {
                inv_gpr |= 1 << g;
            }
        }

        // Summarize stores in `in_loop`: to avoid any aliasing with `.pdata`
        // `V::MaybeFrame` pointers, block `PROOF_FRAME_SLOT` hoisting whenever ANY
        // store/atomic in `in_loop` is not an exact `parse_frame_addr` store.
        let mut frame_hoist_blocked = self.sp_gapped;
        let mut frame_stores_buf = [(0u8, 0i32, 0i32); 16];
        let mut n_fstores = 0usize;
        for (bi, b) in f.blocks.iter().enumerate() {
            if !in_loop[bi] || frame_hoist_blocked {
                continue;
            }
            for &v in &b.insts {
                match f.op(v) {
                    Op::Rmw { .. }
                    | Op::Cas { .. }
                    | Op::Cas128 { .. }
                    | Op::MaskMovQ { .. }
                    | Op::VMaskStore { .. } => {
                        frame_hoist_blocked = true;
                        break;
                    }
                    Op::Store { addr, v: sv, .. } => {
                        let bytes = (f.ty(sv).bits() / 8) as i32;
                        if let Some((sg, so, _)) = self.parse_frame_addr(addr)
                            && n_fstores < frame_stores_buf.len()
                        {
                            frame_stores_buf[n_fstores] = (sg, so, bytes);
                            n_fstores += 1;
                        } else {
                            frame_hoist_blocked = true;
                            break;
                        }
                    }
                    Op::Store256 { addr, .. } => {
                        if let Some((sg, so, _)) = self.parse_frame_addr(addr)
                            && n_fstores < frame_stores_buf.len()
                        {
                            frame_stores_buf[n_fstores] = (sg, so, 32);
                            n_fstores += 1;
                        } else {
                            frame_hoist_blocked = true;
                            break;
                        }
                    }
                    _ => {}
                }
            }
        }
        let frame_stores = &frame_stores_buf[..n_fstores];

        // Track which blocks can host fault-exact preheader `PROOF_FRAME_SLOT` loads:
        // only blocks along the entry spine BEFORE any non-frame memory access or
        // non-preheader-hoisted trap/branch (preserving I3 exact fault ordering).
        let is_frame_slot = |v: Value| {
            f.provenance
                .iter()
                .any(|r| r.value == v && r.why == Provenance::Proof(PROOF_FRAME_SLOT))
        };
        let mut frame_safe_blocks = [usize::MAX; 16];
        let mut n_fsafe = 0usize;
        if !frame_hoist_blocked {
            let mut sbi = 0usize;
            let mut steps = 0usize;
            while sbi < f.blocks.len()
                && in_loop[sbi]
                && steps < f.blocks.len()
                && n_fsafe < frame_safe_blocks.len()
            {
                frame_safe_blocks[n_fsafe] = sbi;
                n_fsafe += 1;
                steps += 1;
                if f.blocks[sbi]
                    .insts
                    .iter()
                    .any(|&u| f.op(u).is_access() && !is_frame_slot(u))
                {
                    break;
                }
                match &f.blocks[sbi].term {
                    Some(Term::Br(t, _)) => sbi = t.0 as usize,
                    Some(Term::BrIf { then, els, .. })
                        if matches!(
                            f.block(*then).term,
                            Some(Term::Exit {
                                kind: ExitKind::Trap {
                                    kind: TrapKind::Protection,
                                    pc: trap_pc,
                                },
                                ..
                            }) if preheader_align.iter().any(|pa| pa.trap_pc == trap_pc)
                        ) =>
                    {
                        sbi = els.0 as usize;
                    }
                    _ => break,
                }
            }
        }
        let sp_gpr = if f.x86 {
            crate::state::X86_ESP as u8
        } else {
            Gpr::RSP.0
        };

        let mut out: Vec<HoistLoad> = Vec::new();
        for (bi, b) in f.blocks.iter().enumerate() {
            if !in_loop[bi] {
                continue;
            }
            let mut saw_non_frame_access = false;
            let bi_frame_safe = frame_safe_blocks[..n_fsafe].contains(&bi);
            for &v in &b.insts {
                if f.op(v).is_access() && !is_frame_slot(v) {
                    saw_non_frame_access = true;
                }
                if !self.hot_live[v.0 as usize] || self.sext_load[v.0 as usize].is_some() {
                    continue;
                }
                let Op::Load {
                    addr,
                    ord: Ordering::Plain,
                    ..
                } = f.op(v)
                else {
                    continue;
                };
                let ty = f.ty(v);
                let is_x87_fp = self.x87_fp_use[v.0 as usize] && matches!(ty, Ty::I32 | Ty::I64);
                let is_vec = ty == Ty::V128;
                if !is_vec && !is_x87_fp && !matches!(ty, Ty::I32 | Ty::I64) {
                    continue;
                }
                let hoist_addr = if let Some(c) = self.konst(addr) {
                    let is_ro = f
                        .provenance
                        .iter()
                        .any(|r| r.value == v && r.why == Provenance::Proof(PROOF_READONLY_PAGE));
                    if !is_ro {
                        continue;
                    }
                    HoistAddr::Const(c)
                } else if bi_frame_safe
                    && !saw_non_frame_access
                    && !frame_hoist_blocked
                    && is_frame_slot(v)
                    && let Some((gpr, off, wrap32)) = self.parse_frame_addr(addr)
                    && (inv_gpr >> gpr) & 1 != 0
                    && (gpr != sp_gpr || off >= 0)
                {
                    let bytes = (ty.bits() / 8) as i32;
                    let disjoint = frame_stores
                        .iter()
                        .all(|&(sg, so, sb)| sg == gpr && (off + bytes <= so || so + sb <= off));
                    if !disjoint {
                        continue;
                    }
                    HoistAddr::Frame { gpr, off, wrap32 }
                } else {
                    continue;
                };
                if let Some(entry) = out
                    .iter_mut()
                    .find(|e| e.addr == hoist_addr && e.ty == ty && e.is_x87_fp == is_x87_fp)
                {
                    entry.dups.push(v);
                    continue;
                }
                if is_vec || is_x87_fp {
                    if neon_budget == 0 {
                        continue;
                    }
                    neon_budget -= 1;
                } else {
                    if gpr_budget == 0 {
                        continue;
                    }
                    gpr_budget -= 1;
                }
                out.push(HoistLoad {
                    rep: v,
                    addr: hoist_addr,
                    ty,
                    is_x87_fp,
                    shufb_only: false,
                    dups: Vec::new(),
                });
            }
        }

        // Mark hoisted `V128` loads used ONLY as `VOp::Shufb` masks (and absent from
        // every exit state / snapshot) so the preheader pre-masks `d &= 0x8f` once.
        for hl in &mut out {
            if hl.ty != Ty::V128 {
                continue;
            }
            let matches_hl = |u: Value| u == hl.rep || hl.dups.contains(&u);
            let mut shufb_uses = 0usize;
            let mut other_use = false;
            for b in &f.blocks {
                for &u in &b.insts {
                    match f.op(u) {
                        crate::ir::Op::VBin(crate::ir::VOp::Shufb, a, mb) => {
                            if matches_hl(a) {
                                other_use = true;
                            }
                            if matches_hl(mb) {
                                shufb_uses += 1;
                            }
                        }
                        op => op.for_each_arg(|arg| {
                            if matches_hl(arg) {
                                other_use = true;
                            }
                        }),
                    }
                }
                if let Some(t) = &b.term {
                    t.for_each_use(|arg| {
                        if matches_hl(arg) {
                            other_use = true;
                        }
                    });
                }
            }
            for (_, snap) in &f.snapshots {
                snap.for_each(|arg| {
                    if matches_hl(arg) {
                        other_use = true;
                    }
                });
            }
            if shufb_uses > 0 && !other_use {
                hl.shufb_only = true;
            }
        }
        out
    }

    /// Select up to `budget` loop-invariant `ReadHost`, pure invariant address-base
    /// `Add`/`Sub` (`|disp| > 255`), and non-immediate `Const` values inside `in_loop`
    /// to hoist into the preheader.
    #[allow(clippy::too_many_arguments)]
    fn select_hoist_vals(
        &mut self,
        in_loop: &[bool],
        backedges: &[(usize, &ExitState)],
        hoist_x87_fp: bool,
        needs_entry_nzcv: bool,
        needs_iv_init: bool,
        hoist_ro_loads: &[HoistLoad],
        out: &mut Vec<Value>,
    ) {
        out.clear();
        let f = self.f;
        let n = f.insts.len();
        // Bitmask of non-RSP GPRs invariant across every back-edge.
        let mut inv_gpr = 0u16;
        for g in 0..16u8 {
            if g == Gpr::RSP.0 {
                continue;
            }
            if backedges.iter().all(|(_, sb)| match sb.gpr[g as usize] {
                None => true,
                Some(bv) => f.op(bv) == Op::GetReg(Gpr(g)),
            }) {
                inv_gpr |= 1 << g;
            }
        }
        let ro_gpr_count = hoist_ro_loads
            .iter()
            .filter(|hl| hl.ty != Ty::V128 && !hl.is_x87_fp)
            .count();
        // Keep ample scratch headroom (11 scratch GPRs + up to 6 dead guest GPRs
        // in 32-bit Mode::X86; trip/chunk_limit takes 1, fuel_base 1, entry_rsp 1,
        // hoisted x87_fp takes 1, entry_nzcv 1, iv_init 1, ro_gpr loads).
        let used_pre = 1
            + usize::from(self.fuel_poll)
            + usize::from(self.entry_rsp.is_some())
            + usize::from(hoist_x87_fp)
            + usize::from(needs_entry_nzcv)
            + usize::from(needs_iv_init)
            + ro_gpr_count;
        let extra_dead = (0..16).filter(|&g| super::dead_gpr(f, g)).count();
        let cap = 5 + extra_dead.min(4);
        let budget = cap.saturating_sub(used_pre);
        if budget == 0 {
            return;
        }

        let is_hoisted_ro = |v: Value| {
            hoist_ro_loads
                .iter()
                .any(|hl| hl.rep == v || hl.dups.contains(&v))
        };

        let mut lb = self
            .loop_bufs
            .take()
            .unwrap_or_else(|| Box::new(LoopBufs::default()));
        // Identify which `Op::Const` values actually need a register materialization
        // on the hot path (as opposed to being folded into immediate operands).
        lb.needs_const_reg.clear();
        lb.needs_const_reg.resize(n, false);
        for (bi, b) in f.blocks.iter().enumerate() {
            if !in_loop[bi] {
                continue;
            }
            for &v in &b.insts {
                if !self.hot_live[v.0 as usize] || is_hoisted_ro(v) {
                    continue;
                }
                match f.op(v) {
                    Op::Bin(op, a, b) => {
                        if let Some(ca) = self.konst(a)
                            && ca != 0
                        {
                            lb.needs_const_reg[a.0 as usize] = true;
                        }
                        if let Some(cb) = self.konst(b)
                            && cb != 0
                        {
                            let ty = f.ty(v);
                            let sz = sz_of(ty);
                            let neg_fits = matches!(ty, Ty::I32 | Ty::I64)
                                && imm12(cb.wrapping_neg() & ty.mask()).is_some();
                            let folded = match op {
                                BinOp::Add | BinOp::Sub => imm12(cb).is_some() || neg_fits,
                                BinOp::And | BinOp::Or | BinOp::Xor => {
                                    super::a64::bitmask(cb, sz).is_some()
                                }
                                BinOp::Shl
                                | BinOp::Lshr
                                | BinOp::Ashr
                                | BinOp::Rotl
                                | BinOp::Rotr => true,
                                _ => false,
                            };
                            if !folded {
                                lb.needs_const_reg[b.0 as usize] = true;
                            }
                        }
                    }
                    Op::Load { addr, .. } => {
                        if self.konst(addr).is_some_and(|c| c != 0) {
                            lb.needs_const_reg[addr.0 as usize] = true;
                        }
                    }
                    Op::Store { addr, v: x, .. } | Op::Rmw { addr, v: x, .. } => {
                        for operand in [addr, x] {
                            if self.konst(operand).is_some_and(|c| c != 0) {
                                lb.needs_const_reg[operand.0 as usize] = true;
                            }
                        }
                    }
                    Op::Cas {
                        addr,
                        expected,
                        new,
                        ..
                    } => {
                        for operand in [addr, expected, new] {
                            if self.konst(operand).is_some_and(|c| c != 0) {
                                lb.needs_const_reg[operand.0 as usize] = true;
                            }
                        }
                    }
                    Op::Cas128 { addr, .. } => {
                        if self.konst(addr).is_some_and(|c| c != 0) {
                            lb.needs_const_reg[addr.0 as usize] = true;
                        }
                    }
                    Op::VFromInt(x) | Op::VSetLane { v: x, .. } | Op::FFromInt { v: x, .. } => {
                        if self.konst(x).is_some_and(|c| c != 0) {
                            lb.needs_const_reg[x.0 as usize] = true;
                        }
                    }
                    Op::Select(_, a, b) => {
                        for x in [a, b] {
                            if self.konst(x).is_some_and(|c| c != 0) {
                                lb.needs_const_reg[x.0 as usize] = true;
                            }
                        }
                    }
                    Op::Icmp(cc, a, b) => {
                        if self.konst(a).is_some_and(|c| c != 0) {
                            lb.needs_const_reg[a.0 as usize] = true;
                        }
                        if let Some(cb) = self.konst(b)
                            && cb != 0
                            && (imm12(cb).is_none()
                                || matches!(cc, IntCc::Slt | IntCc::Sle | IntCc::Sgt | IntCc::Sge)
                                    && f.ty(a).bits() < 32)
                        {
                            lb.needs_const_reg[b.0 as usize] = true;
                        }
                    }
                    _ => {}
                }
            }
        }

        lb.hosts.clear();
        lb.consts.clear();
        lb.seen_const.clear();
        let inv_gpr_of = |x: Value| -> Option<(u8, bool)> {
            self.inv_gpr_addr_base(x)
                .filter(|&(g, _)| (inv_gpr >> g) & 1 != 0)
        };
        let mut seen_addr_buf = [(BinOp::Add, 0u8, false, false, 0u64); 16];
        let mut n_seen_addr = 0usize;
        // Under `wrap_guard_ends && !wrap_guard`, hoist at most one small positive
        // offset (`1..=255`) per loop-invariant GPR so the first access in the loop
        // needs no `add w` and later accesses on that GPR fold via `proven_safe_32`.
        let mut hoisted_small_pos_gprs = 0u16;
        for (bi, b) in f.blocks.iter().enumerate() {
            if !in_loop[bi] {
                continue;
            }
            for &v in &b.insts {
                if !self.hot_live[v.0 as usize] || is_hoisted_ro(v) {
                    continue;
                }
                match f.op(v) {
                    Op::ReadHost(HostReg::FsBase) if f.x86 => {}
                    Op::ReadHost(HostReg::FsBase | HostReg::GsBase | HostReg::CounterFreq) => {
                        lb.hosts.push(v);
                    }
                    Op::Bin(op @ (BinOp::Add | BinOp::Sub), x, y)
                        if f.ty(v) == Ty::I64
                            && !self.fold[v.0 as usize]
                            && self.flags_of[v.0 as usize].is_none()
                            && self.carry[v.0 as usize].is_none()
                            && let Some((g, zext32)) = inv_gpr_of(x)
                            && let Some(c) = self.konst(y) =>
                    {
                        let narrow = self.narrow32[v.0 as usize];
                        let c_eff = if narrow { c as u32 as u64 } else { c };
                        let c_neg = if narrow {
                            (c as u32).wrapping_neg() as u64
                        } else {
                            c.wrapping_neg()
                        };
                        let small_pos = f.x86
                            && !self.wrap_guard
                            && self.wrap_guard_ends
                            && narrow
                            && op == BinOp::Add
                            && c_eff > 0
                            && c_eff <= 255
                            && (hoisted_small_pos_gprs >> g) & 1 == 0;
                        if (c_eff != 0 && c_eff > 255 && c_neg > 255) || small_pos {
                            let key = (op, g, zext32 && !narrow, narrow, c_eff);
                            if !seen_addr_buf[..n_seen_addr].contains(&key)
                                && n_seen_addr < seen_addr_buf.len()
                            {
                                seen_addr_buf[n_seen_addr] = key;
                                n_seen_addr += 1;
                                if small_pos {
                                    hoisted_small_pos_gprs |= 1 << g;
                                }
                                lb.hosts.push(v);
                            }
                        }
                    }
                    Op::Const(c) if c != 0 && lb.needs_const_reg[v.0 as usize] => {
                        let key = (c, sz_of(f.ty(v)));
                        if !lb.seen_const.contains(&key) {
                            lb.seen_const.push(key);
                            lb.consts.push(v);
                        }
                    }
                    _ => {}
                }
            }
        }

        // Prioritize TLS/freq loads, then multi-instruction constants, then single-inst constants.
        // Insertion sort avoids `driftsort`'s large stack buffer (0 `__chkstk` on ARM64EC).
        let cost = |v: Value| -> usize {
            match f.op(v) {
                Op::Const(c) => mov_imm_seq(ZR, ZR, c, sz_of(f.ty(v))).len(),
                _ => 0,
            }
        };
        for i in 1..lb.consts.len() {
            let v = lb.consts[i];
            let cv = cost(v);
            let mut j = i;
            while j > 0 && cost(lb.consts[j - 1]) < cv {
                lb.consts[j] = lb.consts[j - 1];
                j -= 1;
            }
            lb.consts[j] = v;
        }
        for &v in lb.hosts.iter().chain(lb.consts.iter()) {
            if out.len() >= budget {
                break;
            }
            out.push(v);
        }
        self.loop_bufs = Some(lb);
    }

    /// Active in-region loop yield chunk `(movz_imm16, sub_imm12, sub_lsl12)`:
    /// `64` when `fuel_poll` is set; `512` when `checked_loop` is set; `4096`
    /// (`1 << 12`) otherwise.
    pub(super) fn loop_chunk(&self) -> (u16, u16, bool) {
        if self.fuel_poll {
            (LOOP_CHUNK, LOOP_CHUNK, false)
        } else if self.checked_loop {
            (LOOP_CHUNK_CHECKED, LOOP_CHUNK_CHECKED, false)
        } else {
            (LOOP_CHUNK_FAST, 1, true)
        }
    }

    /// Emit the loop preheader (before `MInst::LoopHeader; Label(loop_top)`).
    /// Preserves hardware `NZCV` (0 flag-setting instructions) and all guest homes.
    #[inline(never)]
    pub(super) fn emit_loop_preheader(&mut self) -> Result<(), Error> {
        let Some(mut info) = self.loop_info.take() else {
            return Ok(());
        };

        // 1. Preheader-hoisted 16-byte/32-byte alignment checks (BEFORE touching fuel or FPCR,
        //    so a `#GP` trap or unaligned fallback sees exact unmodified entry state).
        for chk in &info.preheader_align {
            let trap_lbl = self.label();
            self.emit_align_check_expr(chk);
            self.emit(Inst::Cbz {
                nz: true,
                sz: Sz::X,
                rt: Reg::P(SCRATCH0),
                target: trap_lbl,
            });
            self.out.push(MInst::TrapBegin);
            self.out.push(MInst::Label(trap_lbl));
            push_trap(&mut self.out, chk.trap_pc, Reason::Protection);
            self.out.push(MInst::TrapEnd);
            if !chk.key16.is_empty() && !self.aligned16_keys.contains(&chk.key16) {
                self.aligned16_keys.push(chk.key16);
            }
            if chk.mask == 31 && !self.aligned32_keys.contains(&chk.key) {
                self.aligned32_keys.push(chk.key);
            }
        }
        if !info.deferred_align.is_empty() {
            let fb_lbl = self.label();
            self.unaligned_fallback = Some(fb_lbl);
            for chk in &info.deferred_align {
                self.emit_align_check_expr(chk);
                self.emit(Inst::Cbz {
                    nz: true,
                    sz: Sz::X,
                    rt: Reg::P(SCRATCH0),
                    target: fb_lbl,
                });
                if !chk.key16.is_empty() && !self.aligned16_keys.contains(&chk.key16) {
                    self.aligned16_keys.push(chk.key16);
                }
                if chk.mask == 31 && !self.aligned32_keys.contains(&chk.key) {
                    self.aligned32_keys.push(chk.key);
                }
            }
        }

        // 2. Trip counter (or preheader-clamped `chunk_limit` for `CountedChunk`), 0 NZCV clobber.
        if let Some(ref mut counted) = info.counted {
            let (chunk_val, _, _) = self.loop_chunk();
            let sz = counted.sz;
            let abs_step = counted.step.unsigned_abs();
            let span = (chunk_val as u64) * abs_step;
            let iv0 = Reg::P(HOMES[counted.iv_gpr as usize]);
            let save_nzcv = if matches!(info.flags, LoopFlags::DeferredCold { .. }) {
                let sv = self.new_v();
                self.emit(Inst::MrsNzcv { rd: sv });
                Some(sv)
            } else {
                None
            };
            if counted.needs_iv_init {
                let init_r = self.new_v();
                self.alu_to(AluOp::Orr, sz, init_r, ZR, iv0, Shift::Lsl, 0);
                counted.iv_init = Some(init_r);
            }
            let lim_r = match counted.lim {
                CountedLimit::Gpr(lg) => Reg::P(HOMES[lg as usize]),
                CountedLimit::Const(c) => self.mov_const(c, sz),
            };
            let t_span = self.mov_const(span, sz);
            let chunk_lim = self.new_v();
            match counted.kind {
                CountedKind::Ne => {
                    let t_chk = self.alu(
                        if counted.step > 0 {
                            AluOp::Add
                        } else {
                            AluOp::Sub
                        },
                        sz,
                        iv0,
                        t_span,
                    );
                    let t_rem = if counted.step > 0 {
                        self.alu(AluOp::Sub, sz, lim_r, iv0)
                    } else if lim_r == ZR {
                        iv0
                    } else {
                        self.alu(AluOp::Sub, sz, iv0, lim_r)
                    };
                    let t_m1 = self.new_v();
                    self.emit(Inst::AddImm {
                        op: AddOp::Sub,
                        sz,
                        rd: t_m1,
                        rn: t_rem,
                        imm12: 1,
                        lsl12: false,
                    });
                    self.alu_to(AluOp::Subs, sz, ZR, t_m1, t_span, Shift::Lsl, 0);
                    if abs_step > 1 {
                        let t_sel = self.new_v();
                        self.emit(Inst::Csel {
                            op: CsOp::Csel,
                            sz,
                            rd: t_sel,
                            rn: lim_r,
                            rm: t_chk,
                            cond: Cond::Lo,
                        });
                        self.emit(Inst::LogImm {
                            op: LogOp::Ands,
                            sz,
                            rd: ZR,
                            rn: t_rem,
                            imm: abs_step - 1,
                        });
                        self.emit(Inst::Csel {
                            op: CsOp::Csel,
                            sz,
                            rd: chunk_lim,
                            rn: t_sel,
                            rm: t_chk,
                            cond: Cond::Eq,
                        });
                    } else {
                        self.emit(Inst::Csel {
                            op: CsOp::Csel,
                            sz,
                            rd: chunk_lim,
                            rn: lim_r,
                            rm: t_chk,
                            cond: Cond::Lo,
                        });
                    }
                }
                CountedKind::Ult => {
                    let t_add = self.new_v();
                    self.alu_to(AluOp::Adds, sz, t_add, iv0, t_span, Shift::Lsl, 0);
                    let t_chk = self.new_v();
                    self.emit(Inst::Csel {
                        op: CsOp::Csel,
                        sz,
                        rd: t_chk,
                        rn: ZR,
                        rm: t_add,
                        cond: Cond::Hs,
                    });
                    self.alu_to(AluOp::Subs, sz, ZR, lim_r, t_chk, Shift::Lsl, 0);
                    self.emit(Inst::Csel {
                        op: CsOp::Csel,
                        sz,
                        rd: chunk_lim,
                        rn: lim_r,
                        rm: t_chk,
                        cond: Cond::Lo,
                    });
                }
                CountedKind::Ule => {
                    let t_span_inc = self.mov_const((chunk_val as u64 - 1) * abs_step, sz);
                    let t_inc = self.alu(AluOp::Add, sz, iv0, t_span_inc);
                    self.alu_to(AluOp::Adds, sz, ZR, iv0, t_span, Shift::Lsl, 0);
                    let t_chk = self.new_v();
                    self.emit(Inst::Csel {
                        op: CsOp::Csel,
                        sz,
                        rd: t_chk,
                        rn: ZR,
                        rm: t_inc,
                        cond: Cond::Hs,
                    });
                    self.alu_to(AluOp::Subs, sz, ZR, lim_r, t_chk, Shift::Lsl, 0);
                    self.emit(Inst::Csel {
                        op: CsOp::Csel,
                        sz,
                        rd: chunk_lim,
                        rn: lim_r,
                        rm: t_chk,
                        cond: Cond::Lo,
                    });
                }
                CountedKind::Ugt => {
                    let t_sub = self.new_v();
                    self.alu_to(AluOp::Subs, sz, t_sub, iv0, t_span, Shift::Lsl, 0);
                    let t_chk = self.new_v();
                    self.emit(Inst::Csel {
                        op: CsOp::Csinv,
                        sz,
                        rd: t_chk,
                        rn: t_sub,
                        rm: ZR,
                        cond: Cond::Hs,
                    });
                    self.alu_to(AluOp::Subs, sz, ZR, lim_r, t_chk, Shift::Lsl, 0);
                    self.emit(Inst::Csel {
                        op: CsOp::Csel,
                        sz,
                        rd: chunk_lim,
                        rn: lim_r,
                        rm: t_chk,
                        cond: Cond::Hi,
                    });
                }
                CountedKind::Uge => {
                    let t_span_inc = self.mov_const((chunk_val as u64 - 1) * abs_step, sz);
                    let t_inc = self.alu(AluOp::Sub, sz, iv0, t_span_inc);
                    self.alu_to(AluOp::Subs, sz, ZR, iv0, t_span, Shift::Lsl, 0);
                    let t_chk = self.new_v();
                    self.emit(Inst::Csel {
                        op: CsOp::Csinv,
                        sz,
                        rd: t_chk,
                        rn: t_inc,
                        rm: ZR,
                        cond: Cond::Hs,
                    });
                    self.alu_to(AluOp::Subs, sz, ZR, lim_r, t_chk, Shift::Lsl, 0);
                    self.emit(Inst::Csel {
                        op: CsOp::Csel,
                        sz,
                        rd: chunk_lim,
                        rn: lim_r,
                        rm: t_chk,
                        cond: Cond::Hi,
                    });
                }
                CountedKind::Slt => {
                    let t_add = self.new_v();
                    self.alu_to(AluOp::Adds, sz, t_add, iv0, t_span, Shift::Lsl, 0);
                    let t_min = self.new_v();
                    self.emit(Inst::MovWide {
                        op: MovOp::Z,
                        sz,
                        rd: t_min,
                        imm16: 0x8000,
                        hw: if sz == Sz::W { 1 } else { 3 },
                    });
                    let t_chk = self.new_v();
                    self.emit(Inst::Csel {
                        op: CsOp::Csel,
                        sz,
                        rd: t_chk,
                        rn: t_min,
                        rm: t_add,
                        cond: Cond::Vs,
                    });
                    self.alu_to(AluOp::Subs, sz, ZR, lim_r, t_chk, Shift::Lsl, 0);
                    self.emit(Inst::Csel {
                        op: CsOp::Csel,
                        sz,
                        rd: chunk_lim,
                        rn: lim_r,
                        rm: t_chk,
                        cond: Cond::Lt,
                    });
                }
                CountedKind::Sle => {
                    let t_span_inc = self.mov_const((chunk_val as u64 - 1) * abs_step, sz);
                    let t_inc = self.alu(AluOp::Add, sz, iv0, t_span_inc);
                    self.alu_to(AluOp::Adds, sz, ZR, iv0, t_span, Shift::Lsl, 0);
                    let t_min = self.new_v();
                    self.emit(Inst::MovWide {
                        op: MovOp::Z,
                        sz,
                        rd: t_min,
                        imm16: 0x8000,
                        hw: if sz == Sz::W { 1 } else { 3 },
                    });
                    let t_chk = self.new_v();
                    self.emit(Inst::Csel {
                        op: CsOp::Csel,
                        sz,
                        rd: t_chk,
                        rn: t_min,
                        rm: t_inc,
                        cond: Cond::Vs,
                    });
                    self.alu_to(AluOp::Subs, sz, ZR, lim_r, t_chk, Shift::Lsl, 0);
                    self.emit(Inst::Csel {
                        op: CsOp::Csel,
                        sz,
                        rd: chunk_lim,
                        rn: lim_r,
                        rm: t_chk,
                        cond: Cond::Lt,
                    });
                }
                CountedKind::Sgt => {
                    let t_sub = self.new_v();
                    self.alu_to(AluOp::Subs, sz, t_sub, iv0, t_span, Shift::Lsl, 0);
                    let max_val = if sz == Sz::W {
                        i32::MAX as u64
                    } else {
                        i64::MAX as u64
                    };
                    let t_max = self.mov_const(max_val, sz);
                    let t_chk = self.new_v();
                    self.emit(Inst::Csel {
                        op: CsOp::Csel,
                        sz,
                        rd: t_chk,
                        rn: t_max,
                        rm: t_sub,
                        cond: Cond::Vs,
                    });
                    self.alu_to(AluOp::Subs, sz, ZR, lim_r, t_chk, Shift::Lsl, 0);
                    self.emit(Inst::Csel {
                        op: CsOp::Csel,
                        sz,
                        rd: chunk_lim,
                        rn: lim_r,
                        rm: t_chk,
                        cond: Cond::Gt,
                    });
                }
                CountedKind::Sge => {
                    let t_span_inc = self.mov_const((chunk_val as u64 - 1) * abs_step, sz);
                    let t_inc = self.alu(AluOp::Sub, sz, iv0, t_span_inc);
                    self.alu_to(AluOp::Subs, sz, ZR, iv0, t_span, Shift::Lsl, 0);
                    let max_val = if sz == Sz::W {
                        i32::MAX as u64
                    } else {
                        i64::MAX as u64
                    };
                    let t_max = self.mov_const(max_val, sz);
                    let t_chk = self.new_v();
                    self.emit(Inst::Csel {
                        op: CsOp::Csel,
                        sz,
                        rd: t_chk,
                        rn: t_max,
                        rm: t_inc,
                        cond: Cond::Vs,
                    });
                    self.alu_to(AluOp::Subs, sz, ZR, lim_r, t_chk, Shift::Lsl, 0);
                    self.emit(Inst::Csel {
                        op: CsOp::Csel,
                        sz,
                        rd: chunk_lim,
                        rn: lim_r,
                        rm: t_chk,
                        cond: Cond::Gt,
                    });
                }
            }
            counted.chunk_limit = chunk_lim;
            if let Some(sv) = save_nzcv {
                self.emit(Inst::MsrNzcv { rn: sv });
                if matches!(
                    info.flags,
                    LoopFlags::DeferredCold {
                        cf_recon: ColdCfRecon::EntryCf,
                        ..
                    }
                ) {
                    info.entry_nzcv = Some(sv);
                }
            }
            info.trip = 0;
            info.fuel_base = None;
        } else if self.fuel_poll {
            let fuel_orig = self.new_v();
            self.emit(Inst::Ld {
                sz: MSz::X,
                rt: fuel_orig,
                rn: Reg::P(STATE),
                off: state::FUEL as i32,
                acq: false,
            });
            let x16 = Reg::P(SCRATCH0);
            let x17 = Reg::P(SCRATCH1);
            let have_trip = self.label();
            // `x17 = fuel >> 6`: non-zero iff `fuel >= 64`.
            self.emit(Inst::Bitfield {
                op: BfOp::Ubfm,
                sz: Sz::X,
                rd: x17,
                rn: fuel_orig,
                immr: 6,
                imms: 63,
            });
            self.emit(Inst::MovWide {
                op: MovOp::Z,
                sz: Sz::X,
                rd: x16,
                imm16: LOOP_CHUNK,
                hw: 0,
            });
            self.emit(Inst::Cbz {
                nz: true,
                sz: Sz::X,
                rt: x17,
                target: have_trip,
            });
            // `fuel < 64`: `start_trip = fuel + 1` (in `1..=64`). No vreg defined here!
            self.emit(Inst::AddImm {
                op: AddOp::Add,
                sz: Sz::X,
                rd: x16,
                rn: fuel_orig,
                imm12: 1,
                lsl12: false,
            });
            self.out.push(MInst::Label(have_trip));
            let trip_reg = self.new_v();
            self.alu_to(AluOp::Orr, Sz::X, trip_reg, ZR, x16, Shift::Lsl, 0);
            let fuel_base = self.alu(AluOp::Sub, Sz::X, fuel_orig, trip_reg);
            let Reg::V(trip_id) = trip_reg else {
                return Err(Error::Internal("trip reg not virtual".into()));
            };
            info.trip = trip_id;
            info.fuel_base = Some(fuel_base);
        } else {
            let (chunk_val, _, _) = self.loop_chunk();
            let trip_reg = self.new_v();
            self.emit(Inst::MovWide {
                op: MovOp::Z,
                sz: Sz::W,
                rd: trip_reg,
                imm16: chunk_val,
                hw: 0,
            });
            let Reg::V(trip_id) = trip_reg else {
                return Err(Error::Internal("trip reg not virtual".into()));
            };
            info.trip = trip_id;
            info.fuel_base = None;
        }

        // 2b. Save entry `NZCV` once in preheader if `ColdCfRecon::EntryCf` needs it.
        if info.entry_nzcv.is_none()
            && matches!(
                info.flags,
                LoopFlags::DeferredCold {
                    cf_recon: ColdCfRecon::EntryCf,
                    ..
                }
            )
        {
            let rd = self.new_v();
            self.emit(Inst::MrsNzcv { rd });
            info.entry_nzcv = Some(rd);
        }

        // 3. Hoist `enter_x87_fp()` ONCE into the preheader for pure-x87 loops.
        if info.hoist_x87_fp {
            self.enter_x87_fp();
            info.x87_env = self.x87_fp;
        }

        // 3b. MXCSR.PE for RCP*/RSQRT* (`recip_exact`), kept across iterations.
        if self.wants_fp_status(&info.in_loop) {
            self.load_fp_status();
        }

        // 4. Hoist entry RSP read (since net RSP delta == 0 across iterations).
        if let Some(v_rsp) = self.entry_rsp {
            let d = self.new_v();
            self.emit(Inst::AddImm {
                op: AddOp::Add,
                sz: Sz::X,
                rd: d,
                rn: Reg::P(PReg::SP),
                imm12: 0,
                lsl12: false,
            });
            self.set_vreg(v_rsp, d, true);
        }

        // 5. Hoist loop-invariant `ReadHost`, pure invariant address-base `Add`/`Sub`,
        //    and `Const` values into the preheader (0 NZCV clobbers).
        let mut hoisted_consts: Vec<(u64, Sz, Reg)> = Vec::new();
        let mut hoisted_addrs: Vec<(BinOp, u8, bool, bool, u64, Reg)> = Vec::new();
        for &v in &info.hoist_vals {
            match self.f.op(v) {
                Op::ReadHost(r) => {
                    let d = self.new_v();
                    match r {
                        HostReg::CounterFreq => self.emit(Inst::MrsSys {
                            rd: d,
                            reg: super::a64::SysReg::Cntfrq,
                        }),
                        HostReg::FsBase | HostReg::GsBase => self.emit(Inst::Ld {
                            sz: MSz::X,
                            rt: d,
                            rn: Reg::P(STATE),
                            off: (state::SEG_BASE + 8 * (r == HostReg::GsBase) as u32) as i32,
                            acq: false,
                        }),
                        HostReg::Counter => continue,
                    }
                    self.set_vreg(v, d, true);
                }
                Op::Bin(op @ (BinOp::Add | BinOp::Sub), x, y) => {
                    let Some(c) = self.konst(y) else { continue };
                    let Some((g, zext32)) = self.inv_gpr_addr_base(x) else {
                        continue;
                    };
                    // Honor `narrow32[v]`: i386 `ea_with_delta` relies on 32-bit W-register
                    // wraparound + zero-extension so `Trunc(I32)+Zext(I64)` stays a no-op.
                    let narrow = self.narrow32[v.0 as usize];
                    let sz = if narrow { Sz::W } else { Sz::X };
                    let eff_zext = zext32 && !narrow;
                    let c_eff = if narrow { c as u32 as u64 } else { c };
                    let c_neg = if narrow {
                        (c as u32).wrapping_neg() as u64
                    } else {
                        c.wrapping_neg()
                    };
                    let base = if eff_zext {
                        let z = self.new_v();
                        self.alu_to(
                            AluOp::Orr,
                            Sz::W,
                            z,
                            ZR,
                            Reg::P(HOMES[g as usize]),
                            Shift::Lsl,
                            0,
                        );
                        z
                    } else {
                        Reg::P(HOMES[g as usize])
                    };
                    let sub = op == BinOp::Sub;
                    let d = if let Some((imm, lsl12)) = imm12(c_eff) {
                        let d = self.new_v();
                        self.emit(Inst::AddImm {
                            op: if sub { AddOp::Sub } else { AddOp::Add },
                            sz,
                            rd: d,
                            rn: base,
                            imm12: imm,
                            lsl12,
                        });
                        d
                    } else if let Some((imm, lsl12)) = imm12(c_neg) {
                        let d = self.new_v();
                        self.emit(Inst::AddImm {
                            op: if sub { AddOp::Add } else { AddOp::Sub },
                            sz,
                            rd: d,
                            rn: base,
                            imm12: imm,
                            lsl12,
                        });
                        d
                    } else {
                        let kc = self.mov_const(c_eff, sz);
                        self.alu(if sub { AluOp::Sub } else { AluOp::Add }, sz, base, kc)
                    };
                    self.set_vreg(v, d, true);
                    hoisted_addrs.push((op, g, eff_zext, narrow, c_eff, d));
                }
                Op::Const(c) => {
                    let sz = sz_of(self.f.ty(v));
                    let r = self.mov_const(c, sz);
                    self.set_vreg(v, r, true);
                    hoisted_consts.push((c, sz, r));
                }
                _ => {}
            }
        }
        // Share hoisted invariant address bases across duplicate `Add`/`Sub` nodes in the loop.
        if !hoisted_addrs.is_empty() {
            for (bi, b) in self.f.blocks.iter().enumerate() {
                if !info.in_loop[bi] {
                    continue;
                }
                for &v in &b.insts {
                    if self.vreg[v.0 as usize].is_none()
                        && !self.fold[v.0 as usize]
                        && self.flags_of[v.0 as usize].is_none()
                        && self.carry[v.0 as usize].is_none()
                        && let Op::Bin(op @ (BinOp::Add | BinOp::Sub), x, y) = self.f.op(v)
                        && self.f.ty(v) == Ty::I64
                        && let Some(c) = self.konst(y)
                        && let Some((g, zext32)) = self.inv_gpr_addr_base(x)
                    {
                        let narrow = self.narrow32[v.0 as usize];
                        let eff_zext = zext32 && !narrow;
                        let c_eff = if narrow { c as u32 as u64 } else { c };
                        if let Some(&(_, _, _, _, _, r)) =
                            hoisted_addrs.iter().find(|&&(ho, hg, hz, hn, hc, _)| {
                                ho == op && hg == g && hz == eff_zext && hn == narrow && hc == c_eff
                            })
                        {
                            self.set_vreg(v, r, true);
                            info.hoist_vals.push(v);
                        }
                    }
                }
            }
        }
        // Share hoisted constant registers across duplicate `Op::Const(c)` nodes in the loop.
        if !hoisted_consts.is_empty() {
            for (bi, b) in self.f.blocks.iter().enumerate() {
                if !info.in_loop[bi] {
                    continue;
                }
                for &v in &b.insts {
                    if self.vreg[v.0 as usize].is_none()
                        && let Op::Const(c) = self.f.op(v)
                        && let Some(&(_, _, r)) = hoisted_consts
                            .iter()
                            .find(|&&(hc, hsz, _)| hc == c && hsz == sz_of(self.f.ty(v)))
                    {
                        self.set_vreg(v, r, true);
                    }
                }
            }
        }

        // 5b. Hoist loop-invariant `GetYmmHi(m)` values into locked NEON scratch regs.
        for &(v, m) in &info.hoist_ymm_hi {
            let d = self.new_q();
            self.emit(Inst::LdQ {
                rt: d,
                rn: Reg::P(STATE),
                off: (state::YMM_HI + 16 * m as u32) as i32,
            });
            self.set_vreg(v, d, false);
        }

        // 5c. Load loop-carried `ymm_hi[y]` halves into their pinned NEON homes `v16..v25`.
        for &(y, home) in &info.ymm_homes {
            self.emit(Inst::LdQ {
                rt: Reg::P(home),
                rn: Reg::P(STATE),
                off: (state::YMM_HI + 16 * y as u32) as i32,
            });
        }

        // 5d. Load loop-carried & read-only x87 `ST(0..7)` slots ONCE into NEON `d` regs.
        if let Some(lx) = &info.x87
            && (!lx.ro_slots.is_empty() || !lx.st_homes.is_empty())
        {
            let x16 = Reg::P(SCRATCH0);
            let x17 = Reg::P(SCRATCH1);
            self.emit_load_x87_base_top(x16);
            for (s, gvs) in &lx.ro_slots {
                self.emit_x87_slot_ptr(x17, x16, *s);
                let qd = self.new_q();
                self.emit(Inst::LdD {
                    rt: qd,
                    rn: x17,
                    off: state::X87_ST as i32,
                });
                for &gv in gvs {
                    self.x87_dreg[gv.0 as usize] = Some(qd);
                }
            }
            for &(s, home, _, _) in &lx.st_homes {
                self.emit_x87_slot_ptr(x17, x16, s);
                self.emit(Inst::LdD {
                    rt: Reg::P(home),
                    rn: x17,
                    off: state::X87_ST as i32,
                });
            }
        }

        // 5e. Save entry upper lanes of `!afp` loop-carried scalar XMMs into locked scratch regs.
        for &mut (x, _, ref mut save_r) in &mut info.saved_scalar_xmm {
            let d = self.new_q();
            let src = Reg::P(PReg::v(x));
            self.emit(Inst::VLogic {
                op: VLog::Orr,
                rd: d,
                rn: src,
                rm: src,
            });
            *save_r = d;
        }

        // 5f. Hoist loop-invariant `pshufb` index masks (`xmm & 0x8f`) into locked scratch regs.
        if !info.shufb_masks.is_empty() {
            let m8f = self.new_q();
            self.emit(Inst::Movi8 { rd: m8f, imm: 0x8f });
            for &mut (x, ref mut mask_r) in &mut info.shufb_masks {
                let d = self.new_q();
                self.emit(Inst::VLogic {
                    op: VLog::And,
                    rd: d,
                    rn: Reg::P(PReg::v(x)),
                    rm: m8f,
                });
                *mask_r = d;
            }
        }

        // 5g. Hoist `PROOF_READONLY_PAGE` and unaliased `PROOF_FRAME_SLOT` `Plain` loads.
        if !info.hoist_ro_loads.is_empty() {
            let x16 = Reg::P(SCRATCH0);
            let x17 = Reg::P(SCRATCH1);
            let mut m8f_ro: Option<Reg> = None;
            for hl in &info.hoist_ro_loads {
                match hl.addr {
                    HoistAddr::Const(addr) => {
                        for inst in mov_imm_seq(x16, ZR, addr, Sz::X) {
                            self.emit(inst);
                        }
                    }
                    HoistAddr::Frame { gpr, off, wrap32 } => {
                        let base_r = if !self.f.x86 && gpr == Gpr::RSP.0 {
                            Reg::P(PReg::SP)
                        } else {
                            Reg::P(HOMES[gpr as usize])
                        };
                        let abs_off = off.unsigned_abs() as u16;
                        let op = if off < 0 { AddOp::Sub } else { AddOp::Add };
                        if wrap32 {
                            // Always compute into GPR `x16` with exact 32-bit zero-extension.
                            self.emit(Inst::AddImm {
                                op,
                                sz: Sz::W,
                                rd: x16,
                                rn: base_r,
                                imm12: abs_off,
                                lsl12: false,
                            });
                            if self.f.guest_base != 0 {
                                for inst in mov_imm_seq(x17, ZR, self.f.guest_base, Sz::X) {
                                    self.emit(inst);
                                }
                                self.emit(Inst::Alu {
                                    op: AluOp::Add,
                                    sz: Sz::X,
                                    rd: x16,
                                    rn: x16,
                                    rm: x17,
                                    shift: Shift::Lsl,
                                    amt: 0,
                                });
                            }
                        } else {
                            // SA0-safe: materialize `SP +/- off` into `x16` before loading.
                            self.emit(Inst::AddImm {
                                op,
                                sz: Sz::X,
                                rd: x16,
                                rn: base_r,
                                imm12: abs_off,
                                lsl12: false,
                            });
                        }
                    }
                }
                if hl.ty == Ty::V128 {
                    let mut d = self.new_q();
                    self.emit(Inst::LdQ {
                        rt: d,
                        rn: x16,
                        off: 0,
                    });
                    if hl.shufb_only {
                        let m8f = *m8f_ro.get_or_insert_with(|| {
                            let m = self.new_q();
                            self.emit(Inst::Movi8 { rd: m, imm: 0x8f });
                            m
                        });
                        let masked = self.new_q();
                        self.emit(Inst::VLogic {
                            op: VLog::And,
                            rd: masked,
                            rn: d,
                            rm: m8f,
                        });
                        d = masked;
                    }
                    self.set_vreg(hl.rep, d, false);
                    for &dv in &hl.dups {
                        self.set_vreg(dv, d, false);
                    }
                } else if hl.is_x87_fp {
                    let d = self.new_q();
                    self.emit(if hl.ty == Ty::I32 {
                        Inst::LdS {
                            rt: d,
                            rn: x16,
                            off: 0,
                        }
                    } else {
                        Inst::LdD {
                            rt: d,
                            rn: x16,
                            off: 0,
                        }
                    });
                    self.x87_dreg[hl.rep.0 as usize] = Some(d);
                    for &dv in &hl.dups {
                        self.x87_dreg[dv.0 as usize] = Some(d);
                    }
                } else {
                    let d = self.new_v();
                    self.emit(Inst::Ld {
                        sz: if hl.ty == Ty::I32 { MSz::W } else { MSz::X },
                        rt: d,
                        rn: x16,
                        off: 0,
                        acq: false,
                    });
                    self.set_vreg(hl.rep, d, true);
                    for &dv in &hl.dups {
                        self.set_vreg(dv, d, true);
                    }
                }
            }
        }

        // 6. Reserve live guest GPR homes, live guest XMM/x87 homes, and pinned YMM/x87 homes
        //    up to `LoopHeader` so preheader vregs live in disjoint scratch registers (while
        //    dead 32-bit GPRs `x2..x5, x20..x22` remain allocatable in `Mode::X86`).
        let header_idx = self.out.len();
        for (g, &home) in HOMES.iter().enumerate() {
            if g != Gpr::RSP.0 as usize && !super::dead_gpr(self.f, g) {
                self.reserve_home(home, header_idx);
            }
        }
        for x in 0..16u8 {
            if !super::dead_xmm(self.f, x as usize) {
                self.reserve_home(PReg::v(x), header_idx);
            }
        }
        if self.f.x86 && !self.x87_mem {
            for p in 0..8u8 {
                self.reserve_home(super::lower::x87_home(p), header_idx);
            }
        }
        for &(_, home) in &info.ymm_homes {
            self.reserve_home(home, header_idx);
        }
        if let Some(lx) = &info.x87 {
            for &(_, home, _, _) in &lx.st_homes {
                self.reserve_home(home, header_idx);
            }
        }

        // 7. Emit `MInst::LoopHeader` and bind `loop_top:`.
        let loop_top = info.loop_top;
        self.out.push(MInst::LoopHeader);
        self.out.push(MInst::Label(loop_top));
        self.loop_info = Some(info);
        self.in_loop_active = true;
        Ok(())
    }

    /// Load `base_top = (CpuState.x87_fsw >> 11) & 7` into `rd` (zero `NZCV` clobber).
    fn emit_load_x87_base_top(&mut self, rd: Reg) {
        self.out.push(MInst::I(Inst::Ld {
            sz: MSz::H,
            rt: rd,
            rn: Reg::P(STATE),
            off: state::X87_FSW as i32,
            acq: false,
        }));
        self.out.push(MInst::I(Inst::Bitfield {
            op: BfOp::Ubfm,
            sz: Sz::W,
            rd,
            rn: rd,
            immr: 11,
            imms: 13,
        }));
    }

    /// Compute `ptr = x28 + (((base_top + s) & 7) << 3)` in `ptr` (preserves `base_top`, 0 NZCV).
    fn emit_x87_slot_ptr(&mut self, ptr: Reg, base_top: Reg, s: u8) {
        let idx = if s == 0 {
            base_top
        } else {
            self.out.push(MInst::I(Inst::AddImm {
                op: AddOp::Add,
                sz: Sz::W,
                rd: ptr,
                rn: base_top,
                imm12: s as u16,
                lsl12: false,
            }));
            self.out.push(MInst::I(Inst::LogImm {
                op: LogOp::And,
                sz: Sz::W,
                rd: ptr,
                rn: ptr,
                imm: 7,
            }));
            ptr
        };
        self.out.push(MInst::I(Inst::Alu {
            op: AluOp::Add,
            sz: Sz::X,
            rd: ptr,
            rn: Reg::P(STATE),
            rm: idx,
            shift: Shift::Lsl,
            amt: 3,
        }));
    }

    /// Flush deferred `FSW` clear and/or idempotent rotated `FTW` clear/set to `CpuState`
    /// using ONLY `x16`/`x17` (0 virtual regs, 0 `NZCV` clobber).
    fn emit_x87_ctrl_flush_cold(
        &mut self,
        fsw_clear: u16,
        ftw_clear: u16,
        ftw_set: u16,
        fip: Option<u64>,
        mmx_clear: u8,
    ) {
        let x16 = Reg::P(SCRATCH0);
        let x17 = Reg::P(SCRATCH1);
        if fsw_clear != 0 {
            self.out.push(MInst::I(Inst::Ld {
                sz: MSz::H,
                rt: x16,
                rn: Reg::P(STATE),
                off: state::X87_FSW as i32,
                acq: false,
            }));
            self.out.push(MInst::I(Inst::MovWide {
                op: MovOp::Z,
                sz: Sz::W,
                rd: x17,
                imm16: !fsw_clear,
                hw: 0,
            }));
            self.out.push(MInst::I(Inst::Alu {
                op: AluOp::And,
                sz: Sz::W,
                rd: x16,
                rn: x16,
                rm: x17,
                shift: Shift::Lsl,
                amt: 0,
            }));
            self.out.push(MInst::I(Inst::St {
                sz: MSz::H,
                rt: x16,
                rn: Reg::P(STATE),
                off: state::X87_FSW as i32,
                rel: false,
            }));
        }
        if (ftw_clear | ftw_set) != 0 {
            let emit_rot_into_x17 = |l: &mut Self, mask: u16| {
                l.emit_load_x87_base_top(x16);
                // `w16 = 2 * base_top`
                l.out.push(MInst::I(Inst::Bitfield {
                    op: BfOp::Ubfm,
                    sz: Sz::W,
                    rd: x16,
                    rn: x16,
                    immr: 31,
                    imms: 30,
                }));
                l.out.push(MInst::I(Inst::MovWide {
                    op: MovOp::Z,
                    sz: Sz::W,
                    rd: x17,
                    imm16: mask,
                    hw: 0,
                }));
                l.out.push(MInst::I(Inst::MovWide {
                    op: MovOp::K,
                    sz: Sz::W,
                    rd: x17,
                    imm16: mask,
                    hw: 1,
                }));
                l.out.push(MInst::I(Inst::ShiftV {
                    op: Shift::Lsl,
                    sz: Sz::W,
                    rd: x17,
                    rn: x17,
                    rm: x16,
                }));
                l.out.push(MInst::I(Inst::Bitfield {
                    op: BfOp::Ubfm,
                    sz: Sz::W,
                    rd: x17,
                    rn: x17,
                    immr: 16,
                    imms: 31,
                }));
            };
            if ftw_clear == 0xffff {
                if ftw_set == 0 {
                    self.out.push(MInst::I(Inst::St {
                        sz: MSz::H,
                        rt: ZR,
                        rn: Reg::P(STATE),
                        off: state::X87_FTW as i32,
                        rel: false,
                    }));
                } else {
                    emit_rot_into_x17(self, ftw_set);
                    self.out.push(MInst::I(Inst::St {
                        sz: MSz::H,
                        rt: x17,
                        rn: Reg::P(STATE),
                        off: state::X87_FTW as i32,
                        rel: false,
                    }));
                }
            } else {
                if ftw_clear != 0 && ftw_clear != ftw_set {
                    emit_rot_into_x17(self, ftw_clear);
                    self.out.push(MInst::I(Inst::Ld {
                        sz: MSz::H,
                        rt: x16,
                        rn: Reg::P(STATE),
                        off: state::X87_FTW as i32,
                        acq: false,
                    }));
                    self.out.push(MInst::I(Inst::Alu {
                        op: AluOp::Bic,
                        sz: Sz::W,
                        rd: x16,
                        rn: x16,
                        rm: x17,
                        shift: Shift::Lsl,
                        amt: 0,
                    }));
                    self.out.push(MInst::I(Inst::St {
                        sz: MSz::H,
                        rt: x16,
                        rn: Reg::P(STATE),
                        off: state::X87_FTW as i32,
                        rel: false,
                    }));
                }
                if ftw_set != 0 {
                    emit_rot_into_x17(self, ftw_set);
                    self.out.push(MInst::I(Inst::Ld {
                        sz: MSz::H,
                        rt: x16,
                        rn: Reg::P(STATE),
                        off: state::X87_FTW as i32,
                        acq: false,
                    }));
                    self.out.push(MInst::I(Inst::Alu {
                        op: AluOp::Orr,
                        sz: Sz::W,
                        rd: x16,
                        rn: x16,
                        rm: x17,
                        shift: Shift::Lsl,
                        amt: 0,
                    }));
                    self.out.push(MInst::I(Inst::St {
                        sz: MSz::H,
                        rt: x16,
                        rn: Reg::P(STATE),
                        off: state::X87_FTW as i32,
                        rel: false,
                    }));
                }
            }
        }
        if let Some(ip) = fip {
            self.out.push(MInst::I(Inst::MovWide {
                op: MovOp::Z,
                sz: Sz::X,
                rd: x16,
                imm16: (ip & 0xffff) as u16,
                hw: 0,
            }));
            for hw in 1..4u8 {
                let chunk = ((ip >> (16 * hw)) & 0xffff) as u16;
                if chunk != 0 {
                    self.out.push(MInst::I(Inst::MovWide {
                        op: MovOp::K,
                        sz: Sz::X,
                        rd: x16,
                        imm16: chunk,
                        hw,
                    }));
                }
            }
            self.out.push(MInst::I(Inst::St {
                sz: MSz::X,
                rt: x16,
                rn: Reg::P(STATE),
                off: state::X87_FIP as i32,
                rel: false,
            }));
        }
        if mmx_clear != 0 {
            if mmx_clear == 0xff {
                self.out.push(MInst::I(Inst::MovWide {
                    op: MovOp::Z,
                    sz: Sz::W,
                    rd: x16,
                    imm16: 0xff00,
                    hw: 0,
                }));
                self.out.push(MInst::I(Inst::St {
                    sz: MSz::H,
                    rt: x16,
                    rn: Reg::P(STATE),
                    off: state::X87_MMX_MASK as i32,
                    rel: false,
                }));
            } else {
                self.emit_load_x87_base_top(x16);
                let m16 = (mmx_clear as u16) | ((mmx_clear as u16) << 8);
                self.out.push(MInst::I(Inst::MovWide {
                    op: MovOp::Z,
                    sz: Sz::W,
                    rd: x17,
                    imm16: m16,
                    hw: 0,
                }));
                self.out.push(MInst::I(Inst::ShiftV {
                    op: Shift::Lsl,
                    sz: Sz::W,
                    rd: x17,
                    rn: x17,
                    rm: x16,
                }));
                self.out.push(MInst::I(Inst::Bitfield {
                    op: BfOp::Ubfm,
                    sz: Sz::W,
                    rd: x17,
                    rn: x17,
                    immr: 8,
                    imms: 15,
                }));
                self.out.push(MInst::I(Inst::Ld {
                    sz: MSz::H,
                    rt: x16,
                    rn: Reg::P(STATE),
                    off: state::X87_MMX_MASK as i32,
                    acq: false,
                }));
                self.out.push(MInst::I(Inst::Alu {
                    op: AluOp::Bic,
                    sz: Sz::W,
                    rd: x16,
                    rn: x16,
                    rm: x17,
                    shift: Shift::Lsl,
                    amt: 0,
                }));
                self.out.push(MInst::I(Inst::Alu {
                    op: AluOp::Orr,
                    sz: Sz::W,
                    rd: x16,
                    rn: x16,
                    rm: x17,
                    shift: Shift::Lsl,
                    amt: 8,
                }));
                self.out.push(MInst::I(Inst::St {
                    sz: MSz::H,
                    rt: x16,
                    rn: Reg::P(STATE),
                    off: state::X87_MMX_MASK as i32,
                    rel: false,
                }));
            }
        }
    }

    /// True if `v` is a `GetX87Ctrl(Fsw/Ftw/MmxMask)` skipped inside `Block(0)` by `LoopX87`.
    pub(super) fn is_loop_x87_deferred_ctrl(&self, v: Value) -> bool {
        let Some(lx) = self.loop_info.as_ref().and_then(|li| li.x87.as_ref()) else {
            return false;
        };
        lx.fsw0 == Some(v) || lx.ftw0 == Some(v) || lx.mmx0 == Some(v)
    }

    /// True if `v` is a `SetX87St` or `SetX87Ctrl(Fsw/Ftw/Fip/MmxMask)` skipped inside `Block(0)` by `LoopX87`.
    pub(super) fn is_loop_x87_deferred_set(&self, v: Value) -> bool {
        let Some(lx) = self.loop_info.as_ref().and_then(|li| li.x87.as_ref()) else {
            return false;
        };
        lx.defer_fsw.is_some_and(|(si, _, _)| si == v)
            || lx.defer_ftw.is_some_and(|(si, _, _, _)| si == v)
            || lx.defer_fip.is_some_and(|(si, _)| si == v)
            || lx.defer_mmx.is_some_and(|(si, _, _)| si == v)
            || lx.st_homes.iter().any(|&(_, _, si, _)| si == v)
    }

    /// Return `(rel_slot, home_preg)` if `v` is a `GetX87St` bound to a loop-carried NEON home.
    pub(super) fn loop_x87_get_home(&self, v: Value) -> Option<(u8, PReg)> {
        let lx = self.loop_info.as_ref()?.x87.as_ref()?;
        lx.get_st_home
            .iter()
            .find(|&&(gv, _, _)| gv == v)
            .map(|&(_, s, h)| (s, h))
    }

    /// Flush all `LoopX87` `st_homes` (physical `Reg::P(home)`) and deferred `FSW`/`FTW`
    /// inside a post-`ParMove` cold yield stub using ONLY `x16`/`x17` (0 NZCV clobber).
    fn flush_loop_x87_homes_cold(&mut self) {
        let (st_homes, fsw_clear, ftw_clear, ftw_set, fip, mmx_clear) = {
            let Some(lx) = self.loop_info.as_ref().and_then(|li| li.x87.as_ref()) else {
                return;
            };
            let homes: Vec<(u8, PReg)> = lx.st_homes.iter().map(|&(s, h, _, _)| (s, h)).collect();
            let fsw_c = lx.defer_fsw.map_or(0, |(_, _, c)| c);
            let (ftw_c, ftw_s) = lx.defer_ftw.map_or((0, 0), |(_, _, c, s)| (c, s));
            let fip = lx.defer_fip.map(|(_, ip)| ip);
            let mmx_c = lx.defer_mmx.map_or(0, |(_, _, c)| c);
            (homes, fsw_c, ftw_c, ftw_s, fip, mmx_c)
        };
        let x16 = Reg::P(SCRATCH0);
        let x17 = Reg::P(SCRATCH1);
        if !st_homes.is_empty() {
            self.emit_load_x87_base_top(x16);
            for (s, home) in st_homes {
                self.emit_x87_slot_ptr(x17, x16, s);
                self.out.push(MInst::I(Inst::StD {
                    rt: Reg::P(home),
                    rn: x17,
                    off: state::X87_ST as i32,
                }));
            }
        }
        self.emit_x87_ctrl_flush_cold(fsw_clear, ftw_clear, ftw_set, fip, mmx_clear);
    }

    /// Flush `LoopX87` on transition from `Block(0)` to `!in_loop` post-loop code or an
    /// in-loop exit: stores each written slot's `end_val`, flushes `FSW`/`FTW`/`FIP`/`MmxMask`,
    /// and binds `base_top_val`/`fsw_end`/`ftw_end` so post-loop blocks reuse them directly (0 NZCV clobber).
    pub(super) fn flush_loop_x87_to_post(&mut self) -> Result<(), Error> {
        let (st_ends, base_top_val, defer_fsw, defer_ftw, defer_fip, defer_mmx) = {
            let Some(lx) = self.loop_info.as_ref().and_then(|li| li.x87.as_ref()) else {
                return Ok(());
            };
            let ends: Vec<(u8, Value)> = lx.st_homes.iter().map(|&(s, _, _, ev)| (s, ev)).collect();
            (
                ends,
                lx.base_top_val,
                lx.defer_fsw,
                lx.defer_ftw,
                lx.defer_fip,
                lx.defer_mmx,
            )
        };
        let x16 = Reg::P(SCRATCH0);
        let x17 = Reg::P(SCRATCH1);
        if !st_ends.is_empty() {
            let mut dregs = Vec::with_capacity(st_ends.len());
            for (s, ev) in st_ends {
                dregs.push((s, self.val_d(ev)?));
            }
            self.emit_load_x87_base_top(x16);
            for (s, qd) in dregs {
                self.emit_x87_slot_ptr(x17, x16, s);
                self.emit(Inst::StD {
                    rt: qd,
                    rn: x17,
                    off: state::X87_ST as i32,
                });
            }
        }
        let fsw_clear = defer_fsw.map_or(0, |(_, _, c)| c);
        let (ftw_clear, ftw_set) = defer_ftw.map_or((0, 0), |(_, _, c, s)| (c, s));
        let fip = defer_fip.map(|(_, ip)| ip);
        let mmx_clear = defer_mmx.map_or(0, |(_, _, c)| c);
        self.emit_x87_ctrl_flush_cold(fsw_clear, ftw_clear, ftw_set, fip, mmx_clear);

        // Materialize post-loop handles (ra.rs DCE deletes any that `!in_loop` never reads).
        if let Some(bt_val) = base_top_val
            && self.vreg[bt_val.0 as usize].is_none()
        {
            let fsw = self.new_v();
            self.emit(Inst::Ld {
                sz: MSz::H,
                rt: fsw,
                rn: Reg::P(STATE),
                off: state::X87_FSW as i32,
                acq: false,
            });
            let bt = self.ubfx(Sz::W, fsw, 11, 3);
            self.set_vreg(bt_val, bt, true);
            if let Some((_, fsw_end, _)) = defer_fsw
                && self.vreg[fsw_end.0 as usize].is_none()
            {
                self.set_vreg(fsw_end, fsw, true);
            }
        } else if let Some((_, fsw_end, _)) = defer_fsw
            && self.vreg[fsw_end.0 as usize].is_none()
        {
            let fsw = self.new_v();
            self.emit(Inst::Ld {
                sz: MSz::H,
                rt: fsw,
                rn: Reg::P(STATE),
                off: state::X87_FSW as i32,
                acq: false,
            });
            self.set_vreg(fsw_end, fsw, true);
        }
        if let Some((_, ftw_end, _, _)) = defer_ftw
            && self.vreg[ftw_end.0 as usize].is_none()
        {
            let ftw = self.new_v();
            self.emit(Inst::Ld {
                sz: MSz::H,
                rt: ftw,
                rn: Reg::P(STATE),
                off: state::X87_FTW as i32,
                acq: false,
            });
            self.set_vreg(ftw_end, ftw, true);
        }
        if let Some((_, mmx_end, _)) = defer_mmx
            && self.vreg[mmx_end.0 as usize].is_none()
        {
            let mmx = self.new_v();
            self.emit(Inst::Ld {
                sz: MSz::H,
                rt: mmx,
                rn: Reg::P(STATE),
                off: state::X87_MMX_MASK as i32,
                acq: false,
            });
            self.set_vreg(mmx_end, mmx, true);
        }
        Ok(())
    }

    /// Branch to `skip` iff the active loop is still on iteration 0 (0 NZCV clobber).
    /// Handles `fuel_poll` (`fuel_base + trip == state.FUEL`), `CountedChunk`
    /// (`cur_iv == iv_init`), and trip-counted loops (`trip == chunk`).
    fn emit_loop_skip_if_iter0(
        &mut self,
        skip: Label,
        state: Option<&ExitState>,
    ) -> Result<(), Error> {
        let Some((trip, fuel_base, counted)) = self.loop_info.as_ref().map(|li| {
            (
                Reg::V(li.trip),
                li.fuel_base,
                li.counted
                    .as_ref()
                    .map(|c| (c.iv_gpr, c.iv0_val, c.iv_init, c.sz)),
            )
        }) else {
            return Ok(());
        };
        let x16 = Reg::P(SCRATCH0);
        let x17 = Reg::P(SCRATCH1);
        if let Some(fb) = fuel_base {
            self.out.push(MInst::I(Inst::Alu {
                op: AluOp::Add,
                sz: Sz::X,
                rd: x16,
                rn: fb,
                rm: trip,
                shift: Shift::Lsl,
                amt: 0,
            }));
            self.out.push(MInst::I(Inst::Ld {
                sz: MSz::X,
                rt: x17,
                rn: Reg::P(STATE),
                off: state::FUEL as i32,
                acq: false,
            }));
            self.out.push(MInst::I(Inst::Alu {
                op: AluOp::Eor,
                sz: Sz::X,
                rd: x17,
                rn: x16,
                rm: x17,
                shift: Shift::Lsl,
                amt: 0,
            }));
            self.out.push(MInst::I(Inst::Cbz {
                nz: false,
                sz: Sz::X,
                rt: x17,
                target: skip,
            }));
        } else if let Some((iv_gpr, iv0_val, iv_init_opt, sz)) = counted {
            let iv_init = iv_init_opt.ok_or_else(|| {
                Error::Internal("CountedChunk iter==0 check missing iv_init".into())
            })?;
            let (cur_iv, reserve_home) = match state.and_then(|s| s.gpr[iv_gpr as usize]) {
                Some(v) => (self.val(v)?, None),
                None if state.is_some() => {
                    let home = HOMES[iv_gpr as usize];
                    (Reg::P(home), Some(home))
                }
                None => (self.val(iv0_val)?, None),
            };
            self.out.push(MInst::I(Inst::Alu {
                op: AluOp::Eor,
                sz,
                rd: x16,
                rn: cur_iv,
                rm: iv_init,
                shift: Shift::Lsl,
                amt: 0,
            }));
            if let Some(home) = reserve_home {
                let at = self.out.len();
                self.reserve_home(home, at);
            }
            self.out.push(MInst::I(Inst::Cbz {
                nz: false,
                sz,
                rt: x16,
                target: skip,
            }));
        } else {
            let (_, sub_imm12, sub_lsl12) = self.loop_chunk();
            self.out.push(MInst::I(Inst::AddImm {
                op: AddOp::Sub,
                sz: Sz::W,
                rd: x16,
                rn: trip,
                imm12: sub_imm12,
                lsl12: sub_lsl12,
            }));
            self.out.push(MInst::I(Inst::Cbz {
                nz: false,
                sz: Sz::W,
                rt: x16,
                target: skip,
            }));
        }
        Ok(())
    }

    /// Flush `LoopX87` state inside an in-loop cold `fault_stub` BEFORE `flush_x87_snapshot(xs)`:
    /// - When `iter > 0`, applies deferred `FSW`/`FTW` updates to `CpuState` so lazy `val(fsw0)`
    ///   and `val(ftw0)` inside `flush_x87_snapshot` read exact start-of-iteration `FSW`/`FTW`.
    /// - Stores every `st_home` not already overwritten by `xs.st` from its physical `Reg::P(home)`
    ///   and reserves that home up through this fault stub (0 NZCV clobber).
    pub(super) fn flush_loop_x87_fault_stub(
        &mut self,
        xs: Option<&X87Snapshot>,
        state: &ExitState,
    ) -> Result<(), Error> {
        let (fsw_clear, ftw_clear, ftw_set, fip, mmx_clear, to_store) = {
            let Some(li) = &self.loop_info else {
                return Ok(());
            };
            let Some(lx) = &li.x87 else {
                return Ok(());
            };
            let mut covered = [false; 8];
            if let Some(xs) = xs
                && let Some(bt) = lx.base_top_val
            {
                for &(idx, _) in &xs.st {
                    if let Some(s) = self.x87_rel_slot(idx, bt) {
                        covered[s as usize] = true;
                    }
                }
            }
            let to_store: Vec<(u8, PReg)> = lx
                .st_homes
                .iter()
                .filter(|&&(s, _, _, _)| !covered[s as usize])
                .map(|&(s, h, _, _)| (s, h))
                .collect();
            let fsw_c = lx.defer_fsw.map_or(0, |(_, _, c)| c);
            let (ftw_c, ftw_s) = lx.defer_ftw.map_or((0, 0), |(_, _, c, s)| (c, s));
            let fip = lx.defer_fip.map(|(_, ip)| ip);
            let mmx_c = lx.defer_mmx.map_or(0, |(_, _, c)| c);
            (fsw_c, ftw_c, ftw_s, fip, mmx_c, to_store)
        };
        let x16 = Reg::P(SCRATCH0);
        let x17 = Reg::P(SCRATCH1);

        // 1. Apply deferred FSW/FTW/FIP/MmxMask when `iter > 0` (must NOT overwrite `state.FUEL` yet,
        //    since `finish_loop_exit_cold` compares `fuel_base + trip` with `state.FUEL`!).
        if fsw_clear != 0 || (ftw_clear | ftw_set) != 0 || fip.is_some() || mmx_clear != 0 {
            let skip_ctrl = self.label();
            self.emit_loop_skip_if_iter0(skip_ctrl, Some(state))?;
            self.emit_x87_ctrl_flush_cold(fsw_clear, ftw_clear, ftw_set, fip, mmx_clear);
            self.out.push(MInst::Label(skip_ctrl));
        }

        // 2. Store uncovered start-of-iteration `st_homes` (on iter 0 they hold exact entry values).
        if !to_store.is_empty() {
            self.emit_load_x87_base_top(x16);
            for &(s, home) in &to_store {
                self.emit_x87_slot_ptr(x17, x16, s);
                self.out.push(MInst::I(Inst::StD {
                    rt: Reg::P(home),
                    rn: x17,
                    off: state::X87_ST as i32,
                }));
            }
            let at = self.out.len();
            for &(_, home) in &to_store {
                self.reserve_home(home, at);
            }
        }
        Ok(())
    }

    /// True if `BrIf { cond, then, els }` is the latch of an active `CountedChunk`
    /// loop (either normal `then == be_bi` or inverted `els == be_bi`).
    pub(super) fn is_counted_latch(&self, cond: Value, then: Block, els: Block) -> bool {
        self.loop_info
            .as_ref()
            .and_then(|li| li.counted.as_ref())
            .is_some_and(|c| {
                c.cond == cond
                    && ((c.be_bi == then.0 as usize && c.exit_bi == els.0 as usize)
                        || (c.be_bi == els.0 as usize && c.exit_bi == then.0 as usize))
            })
    }

    /// True if `b` is an in-region back-edge block (`Direct { target: f.pc, backedge: true }`).
    pub(super) fn is_loop_backedge(&self, b: Block) -> bool {
        self.loop_info
            .as_ref()
            .is_some_and(|li| li.is_backedge[b.0 as usize])
    }

    /// True if block `bi` is inside the active in-region loop body.
    pub(super) fn is_in_loop(&self, bi: usize) -> bool {
        self.loop_info.as_ref().is_some_and(|li| li.in_loop[bi])
    }

    /// True if `self.loop_info` skips eager `PF`/`AF`/`cfinv` on back-edges.
    pub(super) fn loop_defers_backedge_flags(&self) -> bool {
        self.loop_info.as_ref().is_some_and(|li| {
            matches!(
                li.flags,
                LoopFlags::Dead | LoopFlags::NzcvOnly | LoopFlags::DeferredCold { .. }
            )
        })
    }

    /// Return the preheader-hoisted `X87FpEnv`, if any.
    pub(super) fn loop_x87_env(&self) -> Option<X87FpEnv> {
        self.loop_info.as_ref().and_then(|li| li.x87_env)
    }

    /// Return the pinned physical NEON home (`v16..v25`) for loop-carried `ymm_hi[n]`, if any.
    pub(super) fn loop_ymm_home(&self, n: u8) -> Option<PReg> {
        self.loop_info
            .as_ref()?
            .ymm_homes
            .iter()
            .find(|&&(y, _)| y == n)
            .map(|&(_, h)| h)
    }

    pub(super) fn loop_saved_scalar_xmm(&self, n: u8) -> Option<(u8, Reg)> {
        self.loop_info
            .as_ref()?
            .saved_scalar_xmm
            .iter()
            .find(|&&(x, _, _)| x == n)
            .map(|&(_, esz, r)| (esz, r))
    }

    pub(super) fn loop_shufb_mask(&self, n: u8) -> Option<Reg> {
        self.loop_info
            .as_ref()?
            .shufb_masks
            .iter()
            .find(|&&(x, _)| x == n)
            .map(|&(_, r)| r)
    }

    pub(super) fn loop_hoist_shufb_mask(&self, v: Value) -> Option<Reg> {
        let info = self.loop_info.as_ref()?;
        info.hoist_ro_loads
            .iter()
            .any(|hl| hl.shufb_only && (hl.rep == v || hl.dups.contains(&v)))
            .then(|| self.vreg[v.0 as usize])
            .flatten()
    }

    /// Find up to 4 loop-invariant `GetXmm(x)` operands used as `VOp::Shufb` masks
    /// inside `in_loop` blocks so `rb & 0x8f` can be hoisted into the preheader.
    fn select_shufb_masks(&self, in_loop: &[bool], is_backedge: &[bool]) -> Vec<(u8, Reg)> {
        let mut written_xmm = 0u16;
        for (bi, b) in self.f.blocks.iter().enumerate() {
            if !is_backedge[bi] {
                continue;
            }
            if let Some(Term::Exit { state, .. }) = &b.term {
                for (x, &opt_v) in state.xmm.iter().enumerate() {
                    if let Some(v) = opt_v
                        && self.f.op(v) != Op::GetXmm(x as u8)
                    {
                        written_xmm |= 1 << x;
                    }
                }
            }
        }
        let mut out: Vec<(u8, Reg)> = Vec::new();
        for (bi, b) in self.f.blocks.iter().enumerate() {
            if !in_loop[bi] {
                continue;
            }
            for &v in &b.insts {
                if let Op::VBin(crate::ir::VOp::Shufb, _, rb) = self.f.op(v)
                    && let Op::GetXmm(x) = self.f.op(rb)
                    && (written_xmm >> x) & 1 == 0
                    && !out.iter().any(|&(k, _)| k == x)
                {
                    out.push((x, Reg::P(PReg::ZR)));
                    if out.len() >= 4 {
                        return out;
                    }
                }
            }
        }
        out
    }

    /// Re-seed `self.aligned16_keys` / `self.aligned32_keys` with preheader-verified keys.
    pub(super) fn restore_preheader_align_keys(&mut self) {
        if let Some(li) = &self.loop_info {
            for chk in li.preheader_align.iter().chain(li.deferred_align.iter()) {
                if !chk.key16.is_empty() && !self.aligned16_keys.contains(&chk.key16) {
                    self.aligned16_keys.push(chk.key16);
                }
                if chk.mask == 31 && !self.aligned32_keys.contains(&chk.key) {
                    self.aligned32_keys.push(chk.key);
                }
            }
        }
    }

    /// Flush `state.fuel` (`fuel_base + trip`) when `fuel_poll == true`. Zero `NZCV` clobber.
    pub(super) fn flush_loop_fuel(&mut self) {
        let Some(li) = &self.loop_info else {
            return;
        };
        let Some(fuel_base) = li.fuel_base else {
            return;
        };
        let trip = Reg::V(li.trip);
        let x16 = Reg::P(SCRATCH0);
        self.alu_to(AluOp::Add, Sz::X, x16, fuel_base, trip, Shift::Lsl, 0);
        self.emit(Inst::St {
            sz: MSz::X,
            rt: x16,
            rn: Reg::P(STATE),
            off: state::FUEL as i32,
            rel: false,
        });
    }

    /// Zero `CpuState.ymm_hi` lanes in `mask` only when `iter > 0` (so an exit or
    /// fault on iteration 0 before the VEX.128 write preserves entry `ymm_hi`).
    /// Uses only `x16`/`x17`/`xzr`; zero `NZCV` clobber.
    pub(super) fn emit_loop_iter_gt0_zero_ymm(
        &mut self,
        mask: u16,
        lazy: bool,
        state: Option<&ExitState>,
    ) -> Result<(), Error> {
        if self.loop_info.is_none() {
            return Ok(());
        }
        let skip = self.label();
        self.emit_loop_skip_if_iter0(skip, state)?;
        self.zero_ymm_hi(mask, lazy);
        self.out.push(MInst::Label(skip));
        Ok(())
    }

    /// Transition cleanly from `in_loop` to `!in_loop` block `target_bi`:
    /// restore SSE `FPCR`/`FPSR`, flush exact `state.fuel`, flush `LoopX87` state,
    /// flush any loop-pinned `ymm_hi` homes left unwritten on `!in_loop` paths, and emit
    /// `MInst::LoopExit` so RA unlocks loop registers and stops counting hot-loop spills.
    pub(super) fn leave_loop_to_post(&mut self, target_bi: usize) -> Result<(), Error> {
        if !self.in_loop_active {
            return Ok(());
        }
        self.leave_x87_fp();
        self.flush_loop_fuel();
        self.flush_loop_x87_to_post()?;
        let (to_flush, post_zero, post_upper, at_counted_exit, counted_result_flags) =
            match &self.loop_info {
                Some(li) => (
                    li.post_unwritten_ymm.clone(),
                    li.post_unwritten_ymm_zero,
                    li.post_restore_upper.clone(),
                    li.counted.as_ref().is_some_and(|c| c.exit_bi == target_bi),
                    li.counted
                        .as_ref()
                        .filter(|c| c.exit_bi == target_bi)
                        .and_then(|c| c.result_exit_flags.map(|f| (c.fl_src, f))),
                ),
                None => (Vec::new(), 0, Vec::new(), false, None),
            };
        if !to_flush.is_empty() {
            for &(y, home) in &to_flush {
                self.emit(Inst::StQ {
                    rt: Reg::P(home),
                    rn: Reg::P(STATE),
                    off: (state::YMM_HI + 16 * y as u32) as i32,
                });
            }
            self.ymm_dirty();
            let at = self.out.len();
            for &(_, home) in &to_flush {
                self.reserve_home(home, at);
            }
        }
        if post_zero != 0 {
            if at_counted_exit {
                // At the counted loop's own latch exit, every `ymm_zero_mask`
                // lane has already been zeroed on iteration 0.
                self.zero_ymm_hi(post_zero, to_flush.is_empty());
            } else {
                self.emit_loop_iter_gt0_zero_ymm(post_zero, to_flush.is_empty(), None)?;
            }
        }
        // Restore `!afp` upper lanes of any `in_loop` scalar values demanded by `!in_loop`
        // consumers ONCE here before `MInst::LoopExit` unlocks `saved_scalar_xmm`.
        for (v, esz, src) in post_upper {
            if let Some(rv) = self.vreg[v.0 as usize] {
                let rs = self.upper_src_reg(src);
                let d = self.new_q();
                self.emit(Inst::VLogic {
                    op: VLog::Orr,
                    rd: d,
                    rn: rs,
                    rm: rs,
                });
                self.emit(Inst::InsLane0 { esz, rd: d, rn: rv });
                self.set_vreg(v, d, false);
            }
        }
        if let Some((fl_src, (is_sub, af_nonzero))) = counted_result_flags {
            // `iv_next == 0` on both paths entering `exit_bi`: `subs zr, iv, #0`
            // already populated `NZCV = (0, 1, 1, 0)` (exact `Form::Sub` for
            // `k - k == 0` and exact `Form::Add` for `(-k) + k == 0`). Publish
            // exact zero-result `PF`/`AF` once here and mark `fl_src` stored.
            self.store_byte(ZR, state::PF);
            if af_nonzero {
                let t = self.new_v();
                self.emit(Inst::MovWide {
                    op: MovOp::Z,
                    sz: Sz::W,
                    rd: t,
                    imm16: 0x10,
                    hw: 0,
                });
                self.store_byte(t, state::AF);
            } else {
                self.store_byte(ZR, state::AF);
            }
            self.mark_stored(fl_src);
            let form = if is_sub { Form::Sub } else { Form::Add };
            self.nzcv = Some((fl_src, form));
            self.const_zero_flags = Some((fl_src, form, af_nonzero));
        }
        self.out.push(MInst::LoopExit);
        self.in_loop_active = false;
        Ok(())
    }

    /// Compute `(need_counted_nzcv, cf_recon_opt, need_pf, need_af, recon_opt)` if `state`
    /// is a cold fault/trap exit requiring `iter > 0` deferred back-edge flag reconstruction.
    #[allow(clippy::type_complexity)]
    fn deferred_flag_fixup(
        &self,
        state: &ExitState,
    ) -> Option<(bool, Option<ColdCfRecon>, bool, bool, Option<ColdFlagRecon>)> {
        let li = self.loop_info.as_ref()?;
        let LoopFlags::DeferredCold {
            fl_nzv,
            recon,
            cf_recon,
            ..
        } = li.flags
        else {
            return None;
        };
        let ef = li.entry_flags?;
        let fl = state.flags?;
        let ef_mask = self.cold_ef_mask(fl, ef)?;
        let need_counted_nzcv = li.counted.as_ref().is_some_and(|c| c.fl_src == fl_nzv)
            && (ef_mask.0 & (FlagSet::CF.0 | FlagSet::ZF.0 | FlagSet::SF.0 | FlagSet::OF.0)) != 0;
        let need_cf = ef_mask.has(Flag::Cf) && cf_recon != ColdCfRecon::FromNzcv { invert: false };
        let need_pf = ef_mask.has(Flag::Pf);
        let need_af = ef_mask.has(Flag::Af);
        (need_counted_nzcv || need_cf || need_pf || need_af).then_some((
            need_counted_nzcv,
            need_cf.then_some(cf_recon),
            need_pf,
            need_af,
            recon,
        ))
    }

    /// True if `state` is a cold fault/trap exit that needs `iter > 0` deferred
    /// back-edge `PF`/`AF`/`CF` reconstruction.
    pub(super) fn needs_deferred_flag_fixup(&self, state: &ExitState) -> bool {
        self.deferred_flag_fixup(state).is_some()
    }

    /// Finalize an exit/trap/fault stub inside `in_loop` AFTER `write_back_regs`:
    /// flushes `state.fuel` and, if `state` references `entry_flags` under
    /// `LoopFlags::DeferredCold`, reconstructs `CF`/`PF`/`AF` (and exact `NZCV` for
    /// `CountedChunk`) when `iter > 0`. Uses only `x16`/`x17`, preserves `N/Z/V` in
    /// `NZCV` on `iter == 0`, and reads unmodified guest GPRs from `HOMES`.
    pub(super) fn finish_loop_exit_cold(&mut self, state: &ExitState) {
        let Some(li) = &self.loop_info else {
            return;
        };
        let trip = Reg::V(li.trip);
        let fuel_base = li.fuel_base;
        let entry_nzcv = li.entry_nzcv;
        let counted_cold = li
            .counted
            .as_ref()
            .map(|c| (c.iv_gpr, c.iv_init, c.lim, c.iv_on_left, c.sz));
        let fixup = self.deferred_flag_fixup(state);
        let x16 = Reg::P(SCRATCH0);
        let x17 = Reg::P(SCRATCH1);

        match (fuel_base, fixup) {
            (None, None) => {}
            (Some(fb), None) => {
                self.alu_to(AluOp::Add, Sz::X, x16, fb, trip, Shift::Lsl, 0);
                self.emit(Inst::St {
                    sz: MSz::X,
                    rt: x16,
                    rn: Reg::P(STATE),
                    off: state::FUEL as i32,
                    rel: false,
                });
            }
            (fb_opt, Some((need_counted_nzcv, cf_opt, need_pf, need_af, recon_opt))) => {
                let iter0_ok = self.label();
                if let Some(fb) = fb_opt {
                    // `x16 = fb + trip = exact new fuel`; `x17 = orig fuel` in CpuState.
                    // `x16 == x17` iff `iters_taken == 0` (iteration 0!).
                    self.alu_to(AluOp::Add, Sz::X, x16, fb, trip, Shift::Lsl, 0);
                    self.emit(Inst::Ld {
                        sz: MSz::X,
                        rt: x17,
                        rn: Reg::P(STATE),
                        off: state::FUEL as i32,
                        acq: false,
                    });
                    self.emit(Inst::St {
                        sz: MSz::X,
                        rt: x16,
                        rn: Reg::P(STATE),
                        off: state::FUEL as i32,
                        rel: false,
                    });
                    self.alu_to(AluOp::Eor, Sz::X, x17, x16, x17, Shift::Lsl, 0);
                    self.emit(Inst::Cbz {
                        nz: false,
                        sz: Sz::X,
                        rt: x17,
                        target: iter0_ok,
                    });
                } else if let Some((iv_gpr, Some(iv_init), _, _, sz)) = counted_cold {
                    // `HOMES[iv_gpr] == iv_init` iff `iters_taken == 0` (0 NZCV clobber!).
                    self.alu_to(
                        AluOp::Eor,
                        sz,
                        x16,
                        Reg::P(HOMES[iv_gpr as usize]),
                        iv_init,
                        Shift::Lsl,
                        0,
                    );
                    self.emit(Inst::Cbz {
                        nz: false,
                        sz,
                        rt: x16,
                        target: iter0_ok,
                    });
                } else {
                    let (_, sub_imm12, sub_lsl12) = self.loop_chunk();
                    self.emit(Inst::AddImm {
                        op: AddOp::Sub,
                        sz: Sz::W,
                        rd: x16,
                        rn: trip,
                        imm12: sub_imm12,
                        lsl12: sub_lsl12,
                    });
                    self.emit(Inst::Cbz {
                        nz: false,
                        sz: Sz::W,
                        rt: x16,
                        target: iter0_ok,
                    });
                }
                if need_counted_nzcv && let Some((iv_gpr, _, lim, iv_on_left, sz)) = counted_cold {
                    let iv_r = Reg::P(HOMES[iv_gpr as usize]);
                    let lim_r = match lim {
                        CountedLimit::Gpr(lg) => Reg::P(HOMES[lg as usize]),
                        CountedLimit::Const(c) => {
                            for inst in mov_imm_seq(x17, ZR, c, sz) {
                                self.out.push(MInst::I(inst));
                            }
                            x17
                        }
                    };
                    let (lhs, rhs) = if iv_on_left {
                        (iv_r, lim_r)
                    } else {
                        (lim_r, iv_r)
                    };
                    self.out.push(MInst::I(Inst::Alu {
                        op: AluOp::Subs,
                        sz,
                        rd: ZR,
                        rn: lhs,
                        rm: rhs,
                        shift: Shift::Lsl,
                        amt: 0,
                    }));
                }
                if let Some(cf) = cf_opt {
                    self.emit_cold_cf_recon(cf, entry_nzcv);
                }
                if (need_pf || need_af)
                    && let Some(recon) = recon_opt
                {
                    self.emit_cold_flag_recon(recon, need_pf, need_af);
                }
                self.out.push(MInst::Label(iter0_ok));
            }
        }
    }

    /// Reconstruct `NZCV.C` (x86 `CF`) while preserving `N`, `Z`, and `V`, using ONLY
    /// `x16`/`x17`, physical `HOMES`, and optional `entry_nzcv` (0 virtual regs).
    fn emit_cold_cf_recon(&mut self, cf: ColdCfRecon, entry_nzcv: Option<Reg>) {
        let x16 = Reg::P(SCRATCH0);
        let x17 = Reg::P(SCRATCH1);
        match cf {
            ColdCfRecon::FromNzcv { invert: false } => {}
            ColdCfRecon::FromNzcv { invert: true } => {
                self.out.push(MInst::I(Inst::Cfinv));
            }
            ColdCfRecon::Zero => {
                self.out.push(MInst::I(Inst::MrsNzcv { rd: x16 }));
                self.out.push(MInst::I(Inst::LogImm {
                    op: LogOp::And,
                    sz: Sz::X,
                    rd: x16,
                    rn: x16,
                    imm: !(1u64 << 29),
                }));
                self.out.push(MInst::I(Inst::MsrNzcv { rn: x16 }));
            }
            ColdCfRecon::EntryCf => {
                let Some(en) = entry_nzcv else {
                    return;
                };
                self.out.push(MInst::I(Inst::MrsNzcv { rd: x16 }));
                self.out.push(MInst::I(Inst::LogImm {
                    op: LogOp::And,
                    sz: Sz::X,
                    rd: x16,
                    rn: x16,
                    imm: !(1u64 << 29),
                }));
                self.out.push(MInst::I(Inst::LogImm {
                    op: LogOp::And,
                    sz: Sz::X,
                    rd: x17,
                    rn: en,
                    imm: 1u64 << 29,
                }));
                self.out.push(MInst::I(Inst::Alu {
                    op: AluOp::Orr,
                    sz: Sz::X,
                    rd: x16,
                    rn: x16,
                    rm: x17,
                    shift: Shift::Lsl,
                    amt: 0,
                }));
                self.out.push(MInst::I(Inst::MsrNzcv { rn: x16 }));
            }
            ColdCfRecon::ArithImm { gpr, k, sub, sz } => {
                let r = Reg::P(HOMES[gpr as usize]);
                let k_eff = if sz == Sz::W { k & 0xffff_ffff } else { k };
                self.out.push(MInst::I(Inst::MrsNzcv { rd: x16 }));
                // Add (`r = a + k`): CF = (r < k) -> `subs zr, r, k` gives C = !CF (`Cond::Cc`).
                // Sub (`r = a - k`): CF = carry(r + k) -> `adds zr, r, k` gives C = CF (`Cond::Cs`).
                if let Some((i, lsl12)) = imm12(k_eff) {
                    self.out.push(MInst::I(Inst::AddImm {
                        op: if sub { AddOp::Adds } else { AddOp::Subs },
                        sz,
                        rd: ZR,
                        rn: r,
                        imm12: i,
                        lsl12,
                    }));
                } else {
                    for inst in mov_imm_seq(x17, ZR, k_eff, sz) {
                        self.out.push(MInst::I(inst));
                    }
                    self.out.push(MInst::I(Inst::Alu {
                        op: if sub { AluOp::Adds } else { AluOp::Subs },
                        sz,
                        rd: ZR,
                        rn: r,
                        rm: x17,
                        shift: Shift::Lsl,
                        amt: 0,
                    }));
                }
                // `csinc w17, wzr, wzr, cond.invert()` sets `w17 = 1` when `cond` holds.
                self.out.push(MInst::I(Inst::Csel {
                    op: CsOp::Csinc,
                    sz: Sz::W,
                    rd: x17,
                    rn: ZR,
                    rm: ZR,
                    cond: if sub { Cond::Lo } else { Cond::Hs },
                }));
                self.out.push(MInst::I(Inst::LogImm {
                    op: LogOp::And,
                    sz: Sz::X,
                    rd: x16,
                    rn: x16,
                    imm: !(1u64 << 29),
                }));
                self.out.push(MInst::I(Inst::Alu {
                    op: AluOp::Orr,
                    sz: Sz::X,
                    rd: x16,
                    rn: x16,
                    rm: x17,
                    shift: Shift::Lsl,
                    amt: 29,
                }));
                self.out.push(MInst::I(Inst::MsrNzcv { rn: x16 }));
            }
            ColdCfRecon::ArithRegs {
                ga,
                gb,
                kb,
                sub,
                sz,
            } => {
                let ra = Reg::P(HOMES[ga as usize]);
                self.out.push(MInst::I(Inst::MrsNzcv { rd: x16 }));
                if let Some(gb) = gb {
                    let rb = Reg::P(HOMES[gb as usize]);
                    self.out.push(MInst::I(Inst::Alu {
                        op: if sub { AluOp::Subs } else { AluOp::Adds },
                        sz,
                        rd: ZR,
                        rn: ra,
                        rm: rb,
                        shift: Shift::Lsl,
                        amt: 0,
                    }));
                } else {
                    let k_eff = if sz == Sz::W { kb & 0xffff_ffff } else { kb };
                    if let Some((i, lsl12)) = imm12(k_eff) {
                        self.out.push(MInst::I(Inst::AddImm {
                            op: if sub { AddOp::Subs } else { AddOp::Adds },
                            sz,
                            rd: ZR,
                            rn: ra,
                            imm12: i,
                            lsl12,
                        }));
                    } else {
                        for inst in mov_imm_seq(x17, ZR, k_eff, sz) {
                            self.out.push(MInst::I(inst));
                        }
                        self.out.push(MInst::I(Inst::Alu {
                            op: if sub { AluOp::Subs } else { AluOp::Adds },
                            sz,
                            rd: ZR,
                            rn: ra,
                            rm: x17,
                            shift: Shift::Lsl,
                            amt: 0,
                        }));
                    }
                }
                // Sub: `subs zr, a, b` gives C = !CF (`Cond::Lo`). Add: `adds` gives C = CF (`Cond::Hs`).
                self.out.push(MInst::I(Inst::Csel {
                    op: CsOp::Csinc,
                    sz: Sz::W,
                    rd: x17,
                    rn: ZR,
                    rm: ZR,
                    cond: if sub { Cond::Hs } else { Cond::Lo },
                }));
                self.out.push(MInst::I(Inst::LogImm {
                    op: LogOp::And,
                    sz: Sz::X,
                    rd: x16,
                    rn: x16,
                    imm: !(1u64 << 29),
                }));
                self.out.push(MInst::I(Inst::Alu {
                    op: AluOp::Orr,
                    sz: Sz::X,
                    rd: x16,
                    rn: x16,
                    rm: x17,
                    shift: Shift::Lsl,
                    amt: 29,
                }));
                self.out.push(MInst::I(Inst::MsrNzcv { rn: x16 }));
            }
        }
    }

    /// Reconstruct `CpuState.pf` and `CpuState.af` inside a cold fault/trap/yield stub
    /// using only `x16`/`x17` and physical `HOMES` (zero `NZCV` clobber).
    fn emit_cold_flag_recon(&mut self, recon: ColdFlagRecon, need_pf: bool, need_af: bool) {
        let x16 = Reg::P(SCRATCH0);
        let x17 = Reg::P(SCRATCH1);
        match recon {
            ColdFlagRecon::Logic { gpr } => {
                if need_pf {
                    self.store_byte(Reg::P(HOMES[gpr as usize]), state::PF);
                }
            }
            ColdFlagRecon::LogicMask { gpr, mask } => {
                if need_pf {
                    let r = Reg::P(HOMES[gpr as usize]);
                    if mask == 0 {
                        self.store_byte(ZR, state::PF);
                    } else if mask == 0xff {
                        self.store_byte(r, state::PF);
                    } else if super::a64::bitmask(mask as u64, Sz::W).is_some() {
                        self.out.push(MInst::I(Inst::LogImm {
                            op: LogOp::And,
                            sz: Sz::W,
                            rd: x16,
                            rn: r,
                            imm: mask as u64,
                        }));
                        self.store_byte(x16, state::PF);
                    } else {
                        self.out.push(MInst::I(Inst::MovWide {
                            op: MovOp::Z,
                            sz: Sz::W,
                            rd: x16,
                            imm16: mask as u16,
                            hw: 0,
                        }));
                        self.out.push(MInst::I(Inst::Alu {
                            op: AluOp::And,
                            sz: Sz::W,
                            rd: x16,
                            rn: r,
                            rm: x16,
                            shift: Shift::Lsl,
                            amt: 0,
                        }));
                        self.store_byte(x16, state::PF);
                    }
                }
            }
            ColdFlagRecon::ArithImm { gpr, k, sub } => {
                let r = Reg::P(HOMES[gpr as usize]);
                if need_pf {
                    self.store_byte(r, state::PF);
                }
                if need_af {
                    // `a = r + k` (for Sub) or `a = r - k` (for Add); low 5 bits determine AF.
                    let k_low = k & 0x1f;
                    let a_op = if sub { AddOp::Add } else { AddOp::Sub };
                    self.out.push(MInst::I(Inst::AddImm {
                        op: a_op,
                        sz: Sz::W,
                        rd: x16,
                        rn: r,
                        imm12: k_low as u16,
                        lsl12: false,
                    }));
                    if k_low != 0 {
                        self.out.push(MInst::I(Inst::MovWide {
                            op: MovOp::Z,
                            sz: Sz::W,
                            rd: x17,
                            imm16: k_low as u16,
                            hw: 0,
                        }));
                        self.out.push(MInst::I(Inst::Alu {
                            op: AluOp::Eor,
                            sz: Sz::W,
                            rd: x16,
                            rn: x16,
                            rm: x17,
                            shift: Shift::Lsl,
                            amt: 0,
                        }));
                    }
                    self.out.push(MInst::I(Inst::Alu {
                        op: AluOp::Eor,
                        sz: Sz::W,
                        rd: x16,
                        rn: x16,
                        rm: r,
                        shift: Shift::Lsl,
                        amt: 0,
                    }));
                    self.store_byte(x16, state::AF);
                }
            }
            ColdFlagRecon::ArithRegs { ga, gb, kb, sub } => {
                let ra = Reg::P(HOMES[ga as usize]);
                if let Some(gb) = gb {
                    let rb = Reg::P(HOMES[gb as usize]);
                    let op = if sub { AluOp::Sub } else { AluOp::Add };
                    self.out.push(MInst::I(Inst::Alu {
                        op,
                        sz: Sz::W,
                        rd: x16,
                        rn: ra,
                        rm: rb,
                        shift: Shift::Lsl,
                        amt: 0,
                    }));
                    if need_pf {
                        self.store_byte(x16, state::PF);
                    }
                    if need_af {
                        self.out.push(MInst::I(Inst::Alu {
                            op: AluOp::Eor,
                            sz: Sz::W,
                            rd: x17,
                            rn: ra,
                            rm: rb,
                            shift: Shift::Lsl,
                            amt: 0,
                        }));
                        self.out.push(MInst::I(Inst::Alu {
                            op: AluOp::Eor,
                            sz: Sz::W,
                            rd: x16,
                            rn: x17,
                            rm: x16,
                            shift: Shift::Lsl,
                            amt: 0,
                        }));
                        self.store_byte(x16, state::AF);
                    }
                } else {
                    let k_low = (kb & 0xff) as u16;
                    let op = if sub { AddOp::Sub } else { AddOp::Add };
                    self.out.push(MInst::I(Inst::AddImm {
                        op,
                        sz: Sz::W,
                        rd: x16,
                        rn: ra,
                        imm12: k_low,
                        lsl12: false,
                    }));
                    if need_pf {
                        self.store_byte(x16, state::PF);
                    }
                    if need_af {
                        self.out.push(MInst::I(Inst::MovWide {
                            op: MovOp::Z,
                            sz: Sz::W,
                            rd: x17,
                            imm16: k_low,
                            hw: 0,
                        }));
                        self.out.push(MInst::I(Inst::Alu {
                            op: AluOp::Eor,
                            sz: Sz::W,
                            rd: x17,
                            rn: ra,
                            rm: x17,
                            shift: Shift::Lsl,
                            amt: 0,
                        }));
                        self.out.push(MInst::I(Inst::Alu {
                            op: AluOp::Eor,
                            sz: Sz::W,
                            rd: x16,
                            rn: x17,
                            rm: x16,
                            shift: Shift::Lsl,
                            amt: 0,
                        }));
                        self.store_byte(x16, state::AF);
                    }
                }
            }
        }
    }

    /// Lower an inline `BrIf { cond, then: backedge_block, els }` so the hot
    /// loop-continue path falls straight into the in-region back-edge and `!cond`
    /// branches out to `els`.
    pub(super) fn lower_loop_backedge_brif(
        &mut self,
        cond: Value,
        then: Block,
        els: Block,
        block_labels: &[Label],
    ) -> Result<(usize, bool), Error> {
        let counted_match = self.loop_info.as_ref().and_then(|li| {
            let c = li.counted.as_ref()?;
            let matches = c.cond == cond
                && ((c.be_bi == then.0 as usize && c.exit_bi == els.0 as usize)
                    || (c.be_bi == els.0 as usize && c.exit_bi == then.0 as usize));
            matches.then_some((
                li.loop_top,
                li.flags,
                c.be_bi,
                c.exit_bi,
                c.exit_before_be,
                c.fl_src,
                c.iv_next,
                c.lim_val,
                c.lim,
                c.iv_on_left,
                c.kind,
                c.sz,
                c.is_result_cmp,
                c.result_exit_flags,
                c.chunk_limit,
            ))
        });
        if let Some((
            loop_top,
            flags_mode,
            be_bi,
            exit_bi,
            exit_before_be,
            fl_src,
            iv_next,
            lim_val,
            lim,
            iv_on_left,
            kind,
            sz,
            is_result_cmp,
            result_exit_flags,
            chunk_limit,
        )) = counted_match
        {
            let be_blk = Block(be_bi as u32);
            let exit_blk = Block(exit_bi as u32);
            let Some(Term::Exit { state: s_back, .. }) = &self.f.block(be_blk).term else {
                return Err(Error::Internal(format!("{be_blk} is not a back-edge exit")));
            };
            // Materialize any deferred non-const GPR values BEFORE touching `NZCV`.
            for &g in s_back.gpr.iter().flatten() {
                if self.vreg[g.0 as usize].is_none() && !matches!(self.f.op(g), Op::Const(_)) {
                    self.val(g)?;
                }
            }
            let iv_r = self.val(iv_next)?;
            let arm_cc = match (kind, iv_on_left) {
                (CountedKind::Ne, _) => Cond::Ne,
                (CountedKind::Ult, true) | (CountedKind::Ugt, false) => Cond::Lo,
                (CountedKind::Ule, true) | (CountedKind::Uge, false) => Cond::Ls,
                (CountedKind::Ugt, true) | (CountedKind::Ult, false) => Cond::Hi,
                (CountedKind::Uge, true) | (CountedKind::Ule, false) => Cond::Hs,
                (CountedKind::Slt, true) | (CountedKind::Sgt, false) => Cond::Lt,
                (CountedKind::Sle, true) | (CountedKind::Sge, false) => Cond::Le,
                (CountedKind::Sgt, true) | (CountedKind::Slt, false) => Cond::Gt,
                (CountedKind::Sge, true) | (CountedKind::Sle, false) => Cond::Ge,
            };
            // Hot back-edge compare against preheader-clamped `chunk_limit` (0 `LoopDec`!).
            let (hot_lhs, hot_rhs) = if iv_on_left {
                (iv_r, chunk_limit)
            } else {
                (chunk_limit, iv_r)
            };
            let exit_check_lbl = self.label();
            self.alu_to(AluOp::Subs, sz, ZR, hot_lhs, hot_rhs, Shift::Lsl, 0);
            self.nzcv = if is_result_cmp {
                None
            } else {
                Some((fl_src, Form::Sub))
            };
            self.emit(Inst::Bcond(arm_cc.invert(), exit_check_lbl));

            // Hot back-edge continuation: zero `LoopDec`, zero unused label between Bcond and B!
            let saved = (self.save_path_state(), self.x87_fp, self.in_loop_active);
            self.out.push(MInst::SideExitBegin);
            if let LoopFlags::DeferredCold {
                fl_nzv,
                expected_form,
                ..
            } = flags_mode
                && fl_nzv != fl_src
            {
                let got = self.ensure_nzcv(fl_nzv)?;
                if got != expected_form {
                    self.emit(Inst::Cfinv);
                    self.nzcv = Some((fl_nzv, expected_form));
                }
            }
            // A mixed x87+SSE loop (`loop_x87_env().is_none()`) expects SSE `FPCR`
            // at `loop_top`, so restore SSE `FPCR` before the back-edge jump.
            if self.loop_x87_env().is_none() && self.region_x87.is_none() {
                self.leave_x87_fp();
            }
            self.emit_backedge_parmove(s_back)?;
            self.out.push(MInst::LoopBack);
            self.emit(Inst::B(loop_top));
            self.out.push(MInst::SideExitEnd);
            self.restore_saved_path_state(saved.0);
            self.x87_fp = saved.1;
            self.in_loop_active = saved.2;

            // Loop-exit disambiguator (runs ONCE per chunk/exit):
            // 1. `chunk_limit == real_limit` (0 NZCV clobber!) -> real exit at `exit_blk`.
            // 2. Otherwise re-compare against `real_limit`: if still continuing -> cold yield,
            //    else fall through to `exit_blk` with exact `NZCV` from `subs zr, real_lhs, real_rhs`.
            let x16 = Reg::P(SCRATCH0);
            let x17 = Reg::P(SCRATCH1);
            let yield_lbl = self.label();
            self.out.push(MInst::Label(exit_check_lbl));
            match lim {
                CountedLimit::Const(0) => {
                    self.emit(Inst::Cbz {
                        nz: false,
                        sz,
                        rt: chunk_limit,
                        target: block_labels[exit_bi],
                    });
                    let (real_lhs, real_rhs) = if iv_on_left { (iv_r, ZR) } else { (ZR, iv_r) };
                    self.alu_to(AluOp::Subs, sz, ZR, real_lhs, real_rhs, Shift::Lsl, 0);
                }
                _ => {
                    let real_lim = match lim {
                        CountedLimit::Gpr(_) => self.val(lim_val)?,
                        CountedLimit::Const(c) => {
                            for inst in mov_imm_seq(x17, ZR, c, sz) {
                                self.emit(inst);
                            }
                            x17
                        }
                    };
                    self.alu_to(AluOp::Eor, sz, x16, chunk_limit, real_lim, Shift::Lsl, 0);
                    self.emit(Inst::Cbz {
                        nz: false,
                        sz,
                        rt: x16,
                        target: block_labels[exit_bi],
                    });
                    let (real_lhs, real_rhs) = if iv_on_left {
                        (iv_r, real_lim)
                    } else {
                        (real_lim, iv_r)
                    };
                    self.alu_to(AluOp::Subs, sz, ZR, real_lhs, real_rhs, Shift::Lsl, 0);
                }
            }
            self.emit(Inst::Bcond(arm_cc, yield_lbl));

            // Cold out-of-line yield stub (1/4096 iterations).
            let ysaved = (
                self.save_path_state(),
                self.x87_fp,
                self.in_loop_active,
                self.in_loop_cold_exit,
            );
            self.in_loop_cold_exit = true;
            self.nzcv = if is_result_cmp {
                None
            } else {
                Some((fl_src, Form::Sub))
            };
            self.out.push(MInst::TrapBegin);
            self.out.push(MInst::Label(yield_lbl));
            self.leave_x87_fp();
            self.flush_loop_x87_to_post()?;
            self.write_back(s_back, None, None)?;
            self.exit_tail(ExitKind::Direct {
                target: self.f.pc,
                backedge: true,
            })?;
            self.out.push(MInst::TrapEnd);
            self.restore_saved_path_state(ysaved.0);
            self.x87_fp = ysaved.1;
            self.in_loop_active = ysaved.2;
            self.in_loop_cold_exit = ysaved.3;

            self.nzcv = if let Some((is_sub, _)) = result_exit_flags {
                Some((fl_src, if is_sub { Form::Sub } else { Form::Add }))
            } else if is_result_cmp {
                None
            } else {
                Some((fl_src, Form::Sub))
            };
            if exit_before_be {
                self.out.push(MInst::Label(block_labels[exit_bi]));
                self.leave_loop_to_post(exit_bi)?;
                self.terminate(exit_blk)?;
                self.const_zero_flags = None;
                return Ok((be_bi + 1, false));
            }
            return Ok((exit_bi, true));
        }
        self.branch_unless(cond, block_labels[els.0 as usize])?;
        let saved = (self.save_path_state(), self.x87_fp, self.in_loop_active);
        self.out.push(MInst::SideExitBegin);
        self.out.push(MInst::Label(block_labels[then.0 as usize]));
        self.lower_loop_backedge(then)?;
        self.out.push(MInst::SideExitEnd);
        self.restore_saved_path_state(saved.0);
        self.x87_fp = saved.1;
        self.in_loop_active = saved.2;
        Ok((els.0 as usize, true))
    }

    /// Build a post-`ParMove` flag reconstruction plan for cold `yield_lbl` when
    /// `s_back.flags` can be finalized purely from post-`ParMove` `HOMES`, live `NZCV`,
    /// and `entry_nzcv` (enabling `ParMove` before `LoopDec` -> backward `cbnz`).
    fn build_yield_flag_plan(
        &self,
        b: Block,
        s_back: &ExitState,
        flags_mode: LoopFlags,
        entry_flags: Option<Value>,
        entry_nzcv: Option<Reg>,
    ) -> Option<Option<(ColdCfRecon, ColdFlagRecon, bool)>> {
        let Some(fl) = s_back.flags else {
            return Some(None);
        };
        if matches!(flags_mode, LoopFlags::Full) {
            // `flags_edge` already runs before `LoopDec` for `Full`: 0 yield flag work.
            return Some(None);
        }
        let (fl_nzv, fl_cf_opt) = match self.f.op(fl) {
            Op::FlagsMerge { mask, new, old }
                if mask == FlagSet(FlagSet::ALL.0 & !FlagSet::CF.0) =>
            {
                (new, Some(old))
            }
            _ => (fl, None),
        };
        // Live `NZCV` must already hold `(fl_nzv, Form::Add | Form::Sub)` right now!
        let cur_form = match self.nzcv {
            Some((x, f @ (Form::Add | Form::Sub))) if x == fl_nzv => f,
            _ => return None,
        };
        let slice = [(b.0 as usize, s_back)];
        let (_, recon) = self.build_pf_af_recon(fl_nzv, s_back, &slice)?;
        let cf_recon = match fl_cf_opt {
            None => ColdCfRecon::FromNzcv {
                invert: cur_form == Form::Sub,
            },
            Some(fl_cf) => {
                self.build_cf_recon(fl_cf, s_back, &slice, entry_flags, entry_nzcv.is_some())?
            }
        };
        let need_af = !matches!(
            recon,
            ColdFlagRecon::Logic { .. } | ColdFlagRecon::LogicMask { .. }
        );
        Some(Some((cf_recon, recon, need_af)))
    }

    /// Emit `emit_sp(Entry)`, overflow `ymm_hi` stores, and back-edge `ParMove`
    /// (covering GPRs, XMMs, loop-pinned `ymm_homes`, and `LoopX87` `st_homes`).
    fn emit_backedge_parmove(&mut self, s_back: &ExitState) -> Result<(), Error> {
        self.emit_sp(SpState::Entry)?;
        // Max entries: 10 ymm_homes + 8 x87_ends + 15 GPR + 16 XMM + 8 x87 = 57.
        let mut moves = [(PReg::ZR, ZR); 64];
        let mut n_moves = 0usize;
        let mut unwritten = [PReg::ZR; 64];
        let mut n_unwritten = 0usize;
        let mut dirty = false;
        let ymm_zero_mask = self.loop_info.as_ref().map_or(0, |li| li.ymm_zero_mask);
        for (i, &y) in s_back.ymm_hi.iter().enumerate() {
            let idx = i as u8;
            if ymm_zero_mask & (1 << idx) != 0 {
                continue;
            }
            if let Some(home) = self.loop_ymm_home(idx) {
                match y {
                    Some(yv) => {
                        moves[n_moves] = (home, self.val(yv)?);
                        n_moves += 1;
                    }
                    None => {
                        unwritten[n_unwritten] = home;
                        n_unwritten += 1;
                    }
                }
            } else if let Some(yv) = y
                && self.f.op(yv) != Op::GetYmmHi(idx)
            {
                let ry = self.val(yv)?;
                self.emit(Inst::StQ {
                    rt: ry,
                    rn: Reg::P(STATE),
                    off: (state::YMM_HI + 16 * i as u32) as i32,
                });
                dirty |= !self.is_zero_v128(yv);
            }
        }
        if dirty {
            self.ymm_dirty();
        }
        let mut x87_ends = [(PReg::ZR, Value(0)); 8];
        let mut n_x87 = 0usize;
        if let Some(lx) = self.loop_info.as_ref().and_then(|li| li.x87.as_ref()) {
            for &(_, h, _, ev) in &lx.st_homes {
                x87_ends[n_x87] = (h, ev);
                n_x87 += 1;
            }
        }
        for &(home, ev) in &x87_ends[..n_x87] {
            moves[n_moves] = (home, self.val_d(ev)?);
            n_moves += 1;
        }
        for (i, &g) in s_back.gpr.iter().enumerate() {
            match g {
                _ if i == Gpr::RSP.0 as usize => {}
                Some(g) => {
                    moves[n_moves] = (HOMES[i], self.val(g)?);
                    n_moves += 1;
                }
                None if super::dead_gpr(self.f, i) => {}
                None => {
                    unwritten[n_unwritten] = HOMES[i];
                    n_unwritten += 1;
                }
            }
        }
        for (i, &x) in s_back.xmm.iter().enumerate() {
            match x {
                Some(x) => {
                    moves[n_moves] = (PReg::v(i as u8), self.val(x)?);
                    n_moves += 1;
                }
                None if super::dead_xmm(self.f, i) => {}
                None => {
                    unwritten[n_unwritten] = PReg::v(i as u8);
                    n_unwritten += 1;
                }
            }
        }
        if self.f.x86 && !self.x87_mem {
            for (p, &x) in s_back.x87.iter().enumerate() {
                let home = super::lower::x87_home(p as u8);
                match x {
                    Some(x) => {
                        moves[n_moves] = (home, self.val_d(x)?);
                        n_moves += 1;
                    }
                    None => {
                        unwritten[n_unwritten] = home;
                        n_unwritten += 1;
                    }
                }
            }
        }
        let at = self.out.len();
        for &home in &unwritten[..n_unwritten] {
            self.reserve_home(home, at);
        }
        self.push_par_move(&moves[..n_moves]);
        Ok(())
    }

    /// Lower an in-region back-edge block `b` (`Term::Exit { Direct { target: f.pc, backedge: true } }`).
    pub(super) fn lower_loop_backedge(&mut self, b: Block) -> Result<(), Error> {
        let f = self.f;
        let Some(Term::Exit { state: s_back, .. }) = &f.block(b).term else {
            return Err(Error::Internal(format!("{b} is not a back-edge exit")));
        };
        let (
            loop_top,
            trip,
            trip_sz,
            fuel_base,
            flags_mode,
            entry_flags,
            entry_nzcv,
            ymm_homes,
            ymm_zero_mask,
        ) = {
            let li = self
                .loop_info
                .as_ref()
                .ok_or_else(|| Error::Internal("missing loop_info".into()))?;
            (
                li.loop_top,
                li.trip,
                li.trip_sz,
                li.fuel_base,
                li.flags,
                li.entry_flags,
                li.entry_nzcv,
                li.ymm_homes.clone(),
                li.ymm_zero_mask,
            )
        };

        // 1. Materialize any deferred non-const GPR values BEFORE touching `NZCV`.
        let need_pre = |l: &Self, v: Value| {
            l.vreg[v.0 as usize].is_none() && !matches!(l.f.op(v), Op::Const(_))
        };
        for &g in s_back.gpr.iter().flatten() {
            if need_pre(self, g) {
                self.val(g)?;
            }
        }

        // 2. Hot back-edge flag handling (0 instructions for Dead, DeferredCold, NzcvOnly-Add!).
        let emit_hot_backedge_flags = |l: &mut Self| -> Result<(), Error> {
            match flags_mode {
                LoopFlags::Dead => {}
                LoopFlags::NzcvOnly => {
                    if let Some(fl) = s_back.flags {
                        match l.nzcv {
                            Some((x, Form::Add)) if x == fl => {}
                            Some((x, Form::Sub)) if x == fl => {
                                l.emit(Inst::Cfinv);
                                l.nzcv = Some((fl, Form::Add));
                            }
                            _ => {
                                let got = l.ensure_nzcv(fl)?;
                                if got == Form::Sub {
                                    l.emit(Inst::Cfinv);
                                    l.nzcv = Some((fl, Form::Add));
                                }
                            }
                        }
                    }
                }
                LoopFlags::DeferredCold {
                    fl_nzv,
                    expected_form,
                    ..
                } => match l.nzcv {
                    Some((x, form)) if x == fl_nzv && form == expected_form => {}
                    Some((x, Form::Add | Form::Sub)) if x == fl_nzv => {
                        l.emit(Inst::Cfinv);
                        l.nzcv = Some((fl_nzv, expected_form));
                    }
                    _ => {
                        let got = l.ensure_nzcv(fl_nzv)?;
                        if got != expected_form {
                            l.emit(Inst::Cfinv);
                            l.nzcv = Some((fl_nzv, expected_form));
                        }
                    }
                },
                LoopFlags::Full => {
                    if let Some(fl) = s_back.flags {
                        l.flags_edge(fl)?;
                    }
                }
            }
            Ok(())
        };

        // A mixed x87+SSE loop (`loop_x87_env().is_none()`) expects SSE `FPCR`
        // at `loop_top`, so restore SSE `FPCR` before looping back.
        if self.loop_x87_env().is_none() && self.region_x87.is_none() {
            self.leave_x87_fp();
        }
        // Try emitting hot flags + `ParMove` BEFORE `LoopDec` so `LoopDec`'s `cbz` is
        // immediately followed by `B(loop_top)` and `assemble` inverts it to backward `cbnz`!
        emit_hot_backedge_flags(self)?;
        let yield_plan = self.build_yield_flag_plan(b, s_back, flags_mode, entry_flags, entry_nzcv);

        if let Some(flag_fixup) = yield_plan {
            // Fast path: `ParMove` BEFORE `LoopDec` -> `sub; cbnz trip, loop_top; b yield_lbl`.
            self.emit_backedge_parmove(s_back)?;
            let yield_lbl = self.label();
            self.out.push(MInst::LoopDec {
                trip,
                sz: trip_sz,
                on_zero: yield_lbl,
            });
            // Cold out-of-line yield stub (1/64 iterations; zero virtual regs allocated here).
            let saved = (
                self.save_path_state(),
                self.x87_fp,
                self.in_loop_active,
                self.in_loop_cold_exit,
            );
            self.in_loop_cold_exit = true;
            self.out.push(MInst::TrapBegin);
            self.out.push(MInst::Label(yield_lbl));
            self.leave_x87_fp();
            if let Some(fb) = fuel_base {
                let x16 = Reg::P(SCRATCH0);
                self.out.push(MInst::I(Inst::AddImm {
                    op: AddOp::Add,
                    sz: Sz::X,
                    rd: x16,
                    rn: fb,
                    imm12: 1,
                    lsl12: false,
                }));
                self.out.push(MInst::I(Inst::St {
                    sz: MSz::X,
                    rt: x16,
                    rn: Reg::P(STATE),
                    off: state::FUEL as i32,
                    rel: false,
                }));
            }
            self.flush_loop_x87_homes_cold();
            if self.x87_mem {
                // `write_back_regs` reloads them on every other way out.
                self.x87_homes_mem(false, SCRATCH0);
            }
            for &(y, home) in &ymm_homes {
                self.out.push(MInst::I(Inst::StQ {
                    rt: Reg::P(home),
                    rn: Reg::P(STATE),
                    off: (state::YMM_HI + 16 * y as u32) as i32,
                }));
            }
            if !ymm_homes.is_empty() {
                // `ymm_dirty`, pushed like the stores above.
                self.out.push(MInst::I(Inst::St {
                    sz: MSz::B,
                    rt: ZR,
                    rn: Reg::P(STATE),
                    off: state::YMM_CLEAN as i32,
                    rel: false,
                }));
            }
            if ymm_zero_mask != 0 {
                self.zero_ymm_hi(ymm_zero_mask, ymm_homes.is_empty());
            }
            // Restore deferred `!afp` upper lanes on `s_back` XMM homes in place via `v31`
            // (0 virtual registers allocated in the fast yield stub).
            let v31 = Reg::P(PReg::v(31));
            for (i, &opt_x) in s_back.xmm.iter().enumerate() {
                let restore = match opt_x {
                    Some(x) => self.deferred_upper[x.0 as usize]
                        .map(|(esz, src)| (esz, self.upper_src_reg(src))),
                    None => self.loop_saved_scalar_xmm(i as u8),
                };
                if let Some((esz, rs)) = restore {
                    let dst = Reg::P(PReg::v(i as u8));
                    self.out.push(MInst::I(Inst::VLogic {
                        op: VLog::Orr,
                        rd: v31,
                        rn: rs,
                        rm: rs,
                    }));
                    self.out.push(MInst::I(Inst::InsLane0 {
                        esz,
                        rd: v31,
                        rn: dst,
                    }));
                    self.out.push(MInst::I(Inst::VLogic {
                        op: VLog::Orr,
                        rd: dst,
                        rn: v31,
                        rm: v31,
                    }));
                }
            }
            if let Some((cf_recon, recon, need_af)) = flag_fixup {
                self.emit_cold_cf_recon(cf_recon, entry_nzcv);
                self.emit_cold_flag_recon(recon, true, need_af);
            }
            self.exit_tail(ExitKind::Direct {
                target: self.f.pc,
                backedge: true,
            })?;
            self.out.push(MInst::TrapEnd);
            self.restore_saved_path_state(saved.0);
            self.x87_fp = saved.1;
            self.in_loop_active = saved.2;
            self.in_loop_cold_exit = saved.3;

            self.out.push(MInst::LoopBack);
            self.emit(Inst::B(loop_top));
            return Ok(());
        }

        // Fallback path (when yield needs pre-ParMove flag operands, e.g. CAS retry):
        // `LoopDec` before `ParMove`, full `write_back` in cold `yield_lbl`.
        let yield_lbl = self.label();
        self.out.push(MInst::LoopDec {
            trip,
            sz: trip_sz,
            on_zero: yield_lbl,
        });
        let saved = (
            self.save_path_state(),
            self.x87_fp,
            self.in_loop_active,
            self.in_loop_cold_exit,
        );
        self.in_loop_cold_exit = true;
        self.out.push(MInst::TrapBegin);
        self.out.push(MInst::Label(yield_lbl));
        self.leave_x87_fp();
        self.flush_loop_x87_to_post()?;
        if let Some(fb) = fuel_base {
            let x16 = Reg::P(SCRATCH0);
            self.emit(Inst::AddImm {
                op: AddOp::Add,
                sz: Sz::X,
                rd: x16,
                rn: fb,
                imm12: 1,
                lsl12: false,
            });
            self.emit(Inst::St {
                sz: MSz::X,
                rt: x16,
                rn: Reg::P(STATE),
                off: state::FUEL as i32,
                rel: false,
            });
        }
        self.write_back(s_back, None, None)?;
        self.exit_tail(ExitKind::Direct {
            target: self.f.pc,
            backedge: true,
        })?;
        self.out.push(MInst::TrapEnd);
        self.restore_saved_path_state(saved.0);
        self.x87_fp = saved.1;
        self.in_loop_active = saved.2;
        self.in_loop_cold_exit = saved.3;

        self.emit_backedge_parmove(s_back)?;
        self.out.push(MInst::LoopBack);
        self.emit(Inst::B(loop_top));
        Ok(())
    }

    /// Extend `self.reserved` for `backedge_unwritten` homes up to `loop_end_idx`
    /// so no instruction anywhere inside the loop body can clobber an invariant home.
    pub(super) fn finalize_loop_reservations(&mut self, loop_end_idx: usize) {
        let homes: Vec<PReg> = match &self.loop_info {
            Some(li) => li.backedge_unwritten.clone(),
            None => return,
        };
        for home in homes {
            self.reserve_home(home, loop_end_idx);
        }
    }
}
