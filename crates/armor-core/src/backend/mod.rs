//! IR → ARM64: lowering to [`a64::Inst`] over virtual registers, register
//! allocation (fixed ARM64EC guest homes + linear scan for temps), encoding.
//!
//! Private JIT ABI on top of the ARM64EC map (docs/ir.md § Registers):
//! x28 points at the [`crate::state::CpuState`], x16/x17 are glue and
//! parallel-move scratch, x18 is never touched (macOS and Windows own it).

pub mod a64;
mod flags;
pub mod fpenv;
mod loops;
mod lower;
mod ra;
mod stubs;

use crate::ir::Func;
use crate::{Error, Features, Stage};
use a64::{Asm, Inst, Label, PReg};
use alloc::vec::Vec;

/// Host home of each guest GPR at region edges (x86 order; RSP is SP).
pub const HOMES: [PReg; 16] = [
    PReg(8),
    PReg(0),
    PReg(1),
    PReg(27),
    PReg::SP,
    PReg(29),
    PReg(25),
    PReg(26),
    PReg(2),
    PReg(3),
    PReg(4),
    PReg(5),
    PReg(19),
    PReg(20),
    PReg(21),
    PReg(22),
];
/// Guest GPR `g` / XMM `x` has no architectural state in `f`'s mode: in
/// [`crate::Mode::X86`] only `gpr[0..8]` (slot 4 = the host stack),
/// `gpr[X86_ESP]` and `xmm[0..8]` exist (the WoW64 `STATE_CONVENTIONS`).
/// Their homes need not keep the entry value up to an exit, so the
/// allocator may use them as scratch; `CpuState` then holds garbage there.
pub(crate) fn dead_gpr(f: &Func, g: usize) -> bool {
    f.x86 && g >= 8 && g != crate::state::X86_ESP
}

/// See [`dead_gpr`].
pub(crate) fn dead_xmm(f: &Func, x: usize) -> bool {
    f.x86 && x >= 8
}

/// Holds the `CpuState` pointer in translated code.
pub const STATE: PReg = PReg(28);
/// Pinned return-address-stack pointer (`CpuState.rt[W_RAS_SP]`) in translated code.
pub const RAS_SP_REG: PReg = PReg(23);
/// Pinned 32-bit `FS` segment base (`CpuState.seg_base[0]`, TEB32 on WoW64 / GDT TLS
/// on i386 Linux) in [`crate::Mode::X86`] translated code (reuses dead R13 home `x20`).
pub const FS_BASE_REG: PReg = PReg(20);
pub const SCRATCH0: PReg = PReg(16);
pub const SCRATCH1: PReg = PReg(17);

/// A register before allocation.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Reg {
    V(u32),
    P(PReg),
}

pub const ZR: Reg = Reg::P(PReg::ZR);

/// Lowered code before register allocation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum MInst {
    I(Inst<Reg>),
    Label(Label),
    /// Start of a guest instruction (fault side table).
    GuestPc(u64),
    /// Move values into fixed registers at once (exit edges); indexes `Lowered::par_moves[start..start+len]`.
    ParMove(u32, u16),
    /// A side exit's code follows; the allocator saves its state here…
    SideExitBegin,
    /// …and restores it here, where the main trace resumes.
    SideExitEnd,
    /// A side-exit trap follows (allocated on the state at the branch, placed
    /// out of line after exit stubs and before fault-recovery stubs)…
    TrapBegin,
    /// …up to here.
    TrapEnd,
    /// A short forward-skipped block (`cbz` skips to the label right after
    /// `SkipEnd`); no value defined inside may escape, and the allocator
    /// reconciles any evicted register before `SkipEnd`.
    SkipBegin,
    SkipEnd,
    /// The next instruction is a guest access whose fault recovery stub
    /// starts at this label.
    FaultPoint(Label),
    /// Recovery stub code follows (allocated like a side exit on the state
    /// after the access, placed out of line)…
    FaultBegin,
    /// …up to here.
    FaultEnd,
    /// Start of IR block `b` in a multi-block forward DAG (restores the
    /// block's incoming register allocation state).
    BlockBegin(u32),
    /// Internal CFG edge targeting IR block `to`, binding its non-flags block
    /// params `(param_vreg, arg_reg)` indexed in `Lowered::edge_moves[start..start+len]`.
    /// Reconciles register homes without modifying NZCV.
    Edge {
        to: u32,
        start: u32,
        len: u16,
    },
    /// Conditional branch fork to two single-predecessor, param-free blocks
    /// (captures the current register allocation state for both targets).
    Fork {
        targets: [u32; 2],
    },
    /// Boundary between the loop preheader and `loop_top:` (binds pinned guest
    /// homes and locks live preheader-invariant registers across the loop body).
    LoopHeader,
    /// Decrement loop trip register `trip` in place (`sub trip, trip, #1`) and
    /// branch to `on_zero` if it hits 0 (zero `NZCV` clobber).
    LoopDec {
        trip: u32,
        sz: a64::Sz,
        on_zero: Label,
    },
    /// Marks an in-region back-edge to `LoopHeader` for RA liveness (followed by `B(loop_top)`).
    LoopBack,
    /// Marks the transition from hot `in_loop` code to `!in_loop` post-loop code
    /// (releases locked loop registers and stops counting hot-loop spills).
    LoopExit,
}

/// A direct exit: its patchable `b` and the guest target.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ExitSite {
    pub offset: u32,
    pub target: u64,
}

/// Kind of patchable monomorphic indirect-branch inline cache site.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum IcKind {
    /// Indirect jump (`jmp r/m`): patched `branch_offset` is `b target`.
    Jump,
    /// Indirect call (`call r/m`): patched `branch_offset` is `b target` after RAS push.
    Call,
}

/// Patchable 1-slot monomorphic inline cache metadata for an indirect exit.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct IcSite {
    /// Byte offset in `Compiled.code` of the 8-byte aligned cached guest RIP literal (initially 0).
    pub literal_offset: u32,
    /// Byte offset in `Compiled.code` of the patchable `b` instruction (initially `b slow_l1`).
    pub branch_offset: u32,
    /// Byte offset in `Compiled.code` of `slow_l1` (for unpatching on unlink/flush).
    pub slow_offset: u32,
    pub kind: IcKind,
}

/// Backend compilation flags (all optional perf knobs default to off/compatible).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CompileOpts {
    pub fuel_poll: bool,
    pub in_region_loops: bool,
    pub checked_loop: bool,
    pub indirect_ic: bool,
    /// Inline L1 probe at indirect exits (`Options.inline_l1_indirect`).
    pub inline_l1: bool,
    /// Inline RAS push at `CallDirect` exits (`Options.inline_ras || Options.inline_ras_push`).
    pub inline_ras_push: bool,
    /// Inline RAS pop/check at `Ret` exits (`Options.inline_ras`).
    pub inline_ras_ret: bool,
    /// Suppress RAS pushes at `CallDirect`/`CallIndirect` (`Options.no_ras_push`).
    pub no_ras_push: bool,
    /// i386 `[x + d]` without the 32-bit wrap (`Options.wrap_guard`).
    pub wrap_guard: bool,
    /// Two-sided 32-bit ends guard (`Options.wrap_guard_ends`).
    pub wrap_guard_ends: bool,
    /// Runtime manages lazy x87 FP mode (`Options.x87_fp_armed`).
    pub x87_fp_armed: bool,
}

impl Default for CompileOpts {
    fn default() -> Self {
        CompileOpts {
            fuel_poll: true,
            in_region_loops: false,
            checked_loop: false,
            indirect_ic: false,
            inline_l1: false,
            inline_ras_push: false,
            inline_ras_ret: false,
            no_ras_push: false,
            wrap_guard: false,
            wrap_guard_ends: false,
            x87_fp_armed: false,
        }
    }
}

/// A translated region. Position independent; exits reach the glue through
/// addresses in the `CpuState`.
///
/// `code[..hot_len]` is the hot part, entered at offset 0: the main trace and
/// its inline side exits. `code[hot_len..]` is the cold part: exit,
/// continuation, timeout and IC-miss stubs, side-exit traps, fault-recovery
/// stubs, IC literals and any unaligned fallback. As one buffer `code` runs
/// anywhere; the runtime may also place the cold part elsewhere within ±1 MiB
/// of the hot part after [`Compiled::relocate`]. Every offset below is into
/// `code` as one buffer.
#[derive(Clone, Debug, Default)]
pub struct Compiled {
    pub code: Vec<u8>,
    /// Bytes of the hot part; `0` means all of `code` is hot (no split).
    pub hot_len: u32,
    /// Offsets of the PC-relative instructions (`b`/`bl`/`b.cond`/`cbz`/
    /// `cbnz`/`adr`/`ldr` literal) whose target lies on the other side of
    /// `hot_len`, ascending.
    pub relocs: Vec<u32>,
    pub exits: Vec<ExitSite>,
    /// Patchable monomorphic inline-cache sites (`Options.indirect_ic`).
    pub ic_sites: Vec<IcSite>,
    /// (host offset, guest pc) at each guest instruction start, ascending.
    pub pcs: Vec<(u32, u64)>,
    pub guest_len: u64,
    pub guest_insts: usize,
    /// Spill stores and reloads (register pressure; code-size gate).
    pub spills: u32,
    /// Provenance of every relaxed guest access in the code (empty under
    /// `Policy::Strict`). Fault handling and audits read it.
    pub relaxed: Vec<crate::policy::Relaxed>,
    /// Guest ranges proved read-only (`PROOF_READONLY_PAGE`) for per-page
    /// selective invalidation in the runtime.
    pub ro_ranges: Vec<crate::policy::AddrRange>,
    /// (host offset of a faulting guest access, offset of its recovery
    /// stub), ascending. The stub writes the exact guest state of that
    /// instruction back and leaves through the trap glue.
    pub faults: Vec<(u32, u32)>,
    /// True iff the region executes `Op::SetMxcsr` (`LDMXCSR`/`FXRSTOR`),
    /// changing guest `MXCSR` exception masks. Hoisted x87 `FPCR` saves/restores
    /// keep `MXCSR` unchanged and leave this `false`.
    pub sets_mxcsr: bool,
    /// True iff the region executes `Op::SetSegBase(1, _)` (`WRGSBASE`),
    /// invalidating the Windows `Options::immutable_teb` GS-base invariant.
    pub writes_gs_base: bool,
    /// True iff lowered as a chunked counted loop (`CountedChunk`).
    pub counted_chunk: bool,
    /// True iff lowered as a countdown `CountedChunk` with live exit flags.
    pub counted_chunk_exit_flags: bool,
    /// True iff the region is pure x87 compiled with `Options::x87_fp_armed`
    /// (omits per-region `enter_x87_fp`/`leave_x87_fp` and expects the runtime
    /// to arm x87 FPCR/FPSR once via `OFF_X87_ARMED`).
    pub pure_x87: bool,
    /// True iff the region reads or modifies `X87_FCW`/`X87_FSW.IE` (`fnstsw`,
    /// `fnclex`, `fninit`, `fldcw`, `fxsave`/`fnsave`/`frstor`/MMX) and must
    /// therefore leave lazy x87 FP mode (`OFF_X87_ARMED`) before executing.
    pub x87_sync: bool,
    /// True iff the region is acyclic and every exit is `Ret`, a strictly
    /// backward `Direct` edge (`target < guest`, guaranteed to enter
    /// `poll_entry`), or `Trap`. Such a region cannot participate in an
    /// unpolled cycle, so L1 / indirect IC entries can enter `fp_entry()`
    /// directly without paying `poll_entry()` twice per dispatch.
    pub skip_l1_poll: bool,
    /// 1-hop local status-flag demand at region entry (6-bit `FlagSet` mask).
    pub entry_flags_live: u8,
    /// External `(target_pc, used_live_mask)` dependencies where cross-region
    /// `target_flags` narrowed an exit's live flags.
    pub flag_dep_targets: Vec<(u64, u8)>,
    /// Non-contiguous extra guest spans chained into this superblock.
    pub extra_spans: crate::ir::ExtraSpans,
    /// True iff the region lowered at least one static RO jump table (`B1a`).
    pub has_jump_table: bool,
    /// True iff this region emits a 32-bit `Func::ebp_stack_guard` runtime guard.
    pub has_ebp_guard: bool,
    /// True iff this region relaxed at least one `[ebp±k]` access via `sp_track`
    /// (zero runtime guard, e.g. after `push ebp; mov ebp, esp`).
    pub has_ebp_sp_relaxed: bool,
}

impl Compiled {
    /// Bytes of the hot part ([`Compiled::hot_len`], `code.len()` when unsplit).
    pub fn hot(&self) -> usize {
        match self.hot_len as usize {
            0 => self.code.len(),
            n => n.min(self.code.len()),
        }
    }

    /// Patch [`Compiled::relocs`] for the cold part placed `delta` bytes
    /// after its offset in `code` (relative to the hot part). `Err` if a
    /// target leaves its instruction's range; then `code` is unchanged.
    pub fn relocate(&mut self, delta: i64) -> Result<(), Error> {
        if delta == 0 {
            return Ok(());
        }
        let hot = self.hot();
        let mut words = Vec::with_capacity(self.relocs.len());
        for &at in &self.relocs {
            let at = at as usize;
            let w = self
                .code
                .get(at..at + 4)
                .and_then(|b| b.try_into().ok())
                .map(u32::from_le_bytes)
                .ok_or_else(|| Error::Internal("reloc outside the code".into()))?;
            // A hot instruction reaches `delta` further into cold code; a cold
            // one reaches `delta` less far back into hot code.
            let d = if at < hot { delta } else { -delta };
            words.push(
                a64::retarget(w, d)
                    .ok_or_else(|| Error::Backend("cold part out of branch range".into()))?,
            );
        }
        for (&at, w) in self.relocs.iter().zip(words) {
            self.code[at as usize..at as usize + 4].copy_from_slice(&w.to_le_bytes());
        }
        Ok(())
    }
}

pub fn compile(f: &Func, feat: &Features) -> Result<Compiled, Error> {
    compile_with_opts(f, feat, CompileOpts::default())
}

pub fn compile_with_fuel(f: &Func, feat: &Features, fuel_poll: bool) -> Result<Compiled, Error> {
    compile_with_opts(
        f,
        feat,
        CompileOpts {
            fuel_poll,
            ..CompileOpts::default()
        },
    )
}

pub fn compile_with_opts(f: &Func, feat: &Features, opts: CompileOpts) -> Result<Compiled, Error> {
    compile_probed(f, feat, opts, &mut |_| {}, &mut Scratch::default())
}

/// Buffers the backend reuses across compiles (part of [`crate::Scratch`]).
#[derive(Default)]
pub struct Scratch {
    lower: lower::LowerBufs,
    ra: ra::RaBufs,
    stubs: stubs::StubBufs,
    asm: Asm,
    labels: Vec<Label>,
    points: Vec<(u32, Label)>,
    pinned: Vec<Label>,
    /// Per IR value: still in a block (`assemble`'s `relaxed` filter).
    placed: Vec<bool>,
    /// Reusable buffers for [`forward_empty_side_exits`].
    fwd_out: Vec<ra::AInst>,
    fwd_dropped: Vec<Label>,
    fwd_refs: Vec<u32>,
    fwd_bad_ref: Vec<bool>,
    fwd_label_pos: Vec<u32>,
    fwd_drop_mask: Vec<bool>,
    fwd_remap: Vec<(Label, Label)>,
    /// The last [`compile_probed`] emitted an in-region loop.
    pub(crate) looped: bool,
    /// Pre-RA hot-size bail for an oversized multi-span superblock.
    pub(crate) superblock_too_big: bool,
}

impl core::fmt::Debug for Scratch {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.write_str("backend::Scratch")
    }
}

/// [`compile_with_opts`] in `s`'s buffers, calling `probe` at the end of
/// every backend [`Stage`].
#[inline(never)]
pub fn compile_probed(
    f: &Func,
    feat: &Features,
    opts: CompileOpts,
    probe: &mut dyn FnMut(Stage),
    s: &mut Scratch,
) -> Result<Compiled, Error> {
    s.looped = false;
    s.superblock_too_big = false;
    if opts.in_region_loops {
        let low = lower::lower(f, feat, opts, probe, &mut s.lower)?;
        if low.is_loop {
            match ra::allocate_loop(&low, &mut s.ra) {
                Ok((code, spills, 0, hot_end)) => {
                    probe(Stage::Ra);
                    let needs_fallback = low.unaligned_fallback.is_some();
                    let c = assemble(f, &low, &code, spills, hot_end, s);
                    probe(Stage::Emit);
                    s.ra.recycle(code);
                    if let Ok(mut c) = c {
                        s.lower.recycle(low);
                        s.looped = true;
                        if !needs_fallback {
                            return Ok(c);
                        }
                        // Append the non-looped fallback for cold misaligned entry (I3 exact).
                        let plain = CompileOpts {
                            in_region_loops: false,
                            ..opts
                        };
                        let fb_low = lower::lower(f, feat, plain, probe, &mut s.lower)?;
                        if let Ok(fb) = allocate_assemble(f, fb_low, probe, s) {
                            // The whole fallback (entered only on a misaligned
                            // entry) joins the cold part: its own hot/cold
                            // branches stay inside it, so need no relocs.
                            let base = c.code.len() as u32;
                            c.code.extend_from_slice(&fb.code);
                            c.exits.extend(fb.exits.into_iter().map(|e| ExitSite {
                                offset: e.offset + base,
                                target: e.target,
                            }));
                            c.faults
                                .extend(fb.faults.into_iter().map(|(a, b)| (a + base, b + base)));
                            c.ic_sites.extend(fb.ic_sites.into_iter().map(|ic| IcSite {
                                literal_offset: ic.literal_offset + base,
                                branch_offset: ic.branch_offset + base,
                                slow_offset: ic.slow_offset + base,
                                kind: ic.kind,
                            }));
                            c.pcs
                                .extend(fb.pcs.into_iter().map(|(o, pc)| (o + base, pc)));
                            return Ok(c);
                        }
                        let fb_low = lower::lower(f, feat, plain, probe, &mut s.lower)?;
                        return allocate_assemble(f, fb_low, probe, s);
                    }
                }
                Ok(_) | Err(Error::RegAlloc | Error::Backend(_)) => probe(Stage::Ra),
                Err(e) => return Err(e),
            }
            s.lower.recycle(low);
            let plain = CompileOpts {
                in_region_loops: false,
                ..opts
            };
            let low = lower::lower(f, feat, plain, probe, &mut s.lower)?;
            return allocate_assemble(f, low, probe, s);
        }
        if superblock_exceeds_hot_cap(f, &low) {
            s.superblock_too_big = true;
            s.lower.recycle(low);
            return Err(Error::Backend(alloc::string::String::from(
                "superblock hot cap",
            )));
        }
        return allocate_assemble(f, low, probe, s);
    }
    let low = lower::lower(f, feat, opts, probe, &mut s.lower)?;
    if superblock_exceeds_hot_cap(f, &low) {
        s.superblock_too_big = true;
        s.lower.recycle(low);
        return Err(Error::Backend(alloc::string::String::from(
            "superblock hot cap",
        )));
    }
    allocate_assemble(f, low, probe, s)
}

/// Conservative pre-RA hot-size check for multi-span superblocks: counts only
/// hot instructions outside cold stub/fault/trap blocks that are guaranteed to
/// emit at least 1 AArch64 word (4 B). If even that strict lower bound exceeds
/// `MAX_SUPERBLOCK_HOT_BYTES`, skip RA+Emit and retry Span 0 alone.
fn superblock_exceeds_hot_cap(f: &Func, low: &lower::Lowered) -> bool {
    if f.extra_spans.is_empty() {
        return false;
    }
    let max_words = crate::ir::MAX_SUPERBLOCK_HOT_BYTES / 4;
    if low.cold_at <= max_words {
        return false;
    }
    let mut min_words = 0usize;
    let mut cold_depth = 0u32;
    for mi in &low.code[..low.cold_at] {
        match mi {
            MInst::FaultBegin | MInst::SideExitBegin | MInst::TrapBegin => cold_depth += 1,
            MInst::FaultEnd | MInst::SideExitEnd | MInst::TrapEnd => {
                cold_depth = cold_depth.saturating_sub(1);
            }
            MInst::I(inst)
                if cold_depth == 0
                    && !matches!(
                        inst,
                        a64::Inst::Alu {
                            op: a64::AluOp::Orr,
                            ..
                        } | a64::Inst::VLogic {
                            op: a64::VLog::Orr,
                            ..
                        } | a64::Inst::B(_)
                    ) =>
            {
                min_words += 1;
                if min_words > max_words {
                    return true;
                }
            }
            _ => {}
        }
    }
    false
}

fn allocate_assemble(
    f: &Func,
    low: lower::Lowered,
    probe: &mut dyn FnMut(Stage),
    s: &mut Scratch,
) -> Result<Compiled, Error> {
    let (code, spills, hot_end) = ra::allocate(&low, &mut s.ra)?;
    probe(Stage::Ra);
    let c = assemble(f, &low, &code, spills, hot_end, s);
    probe(Stage::Emit);
    s.ra.recycle(code);
    s.lower.recycle(low);
    c
}

/// Encode allocated `code`; `code[hot_end..]` is the cold part.
fn assemble(
    f: &Func,
    low: &lower::Lowered,
    code: &[ra::AInst],
    spills: u32,
    hot_end: usize,
    s: &mut Scratch,
) -> Result<Compiled, Error> {
    let mut nlabels = low.labels;
    let forwarded = forward_empty_side_exits(code, hot_end, low, s);
    let code = if forwarded { &s.fwd_out[..] } else { code };
    let mut pinned = core::mem::take(&mut s.pinned);
    pinned.clear();
    pinned.extend(
        low.exits
            .iter()
            .filter(|&&(l, _)| !s.fwd_dropped.contains(&l))
            .map(|&(l, _)| l),
    );
    for &(a, b, c, _) in &low.ic_sites {
        pinned.extend([a, b, c]);
    }
    pinned.extend(low.unaligned_fallback);
    let shared =
        stubs::share_fault_stubs(code, hot_end, &mut nlabels, f.x86, &pinned, &mut s.stubs);
    s.pinned = pinned;
    let code = if shared { &s.stubs.out[..] } else { code };
    let asm = &mut s.asm;
    asm.clear();
    let mut labels = core::mem::take(&mut s.labels);
    labels.clear();
    labels.extend((0..nlabels).map(|_| asm.label()));
    let mut pcs = Vec::with_capacity(f.guest_insts);
    let mut points = core::mem::take(&mut s.points);
    points.clear();
    let dropped_exits = &s.fwd_dropped;
    let is_patchable_site = |l: Label| {
        (!dropped_exits.contains(&l) && low.exits.iter().any(|&(el, _)| el == l))
            || low.ic_sites.iter().any(|&(_, bl, _, _)| bl == l)
    };
    let mut hot_len = None;
    let mut idx = 0;
    while idx < code.len() {
        if idx >= hot_end && hot_len.is_none() {
            hot_len = Some(asm.offset());
        }
        // A branch never falls through across the split: the parts may move apart.
        let part_end = if idx < hot_end { hot_end } else { code.len() };
        match code[idx] {
            // Invert `cbz rt, cold_yield; b loop_top` -> `cbnz rt, loop_top; b cold_yield`
            // so the hot 63/64 back-edge executes 1 taken branch instead of 2.
            ra::AInst::I(Inst::Cbz {
                nz: false,
                sz,
                rt,
                target: yield_lbl,
            }) if idx + 1 < part_end
                && matches!(
                    code[idx + 1],
                    ra::AInst::I(Inst::B(loop_lbl))
                        if asm.label_offset(labels[loop_lbl.0 as usize]).is_some()
                ) =>
            {
                let ra::AInst::I(Inst::B(loop_lbl)) = code[idx + 1] else {
                    unreachable!();
                };
                asm.push(Inst::Cbz {
                    nz: true,
                    sz,
                    rt,
                    target: loop_lbl,
                });
                asm.push(Inst::B(yield_lbl));
                idx += 2;
                continue;
            }
            // Invert `b.cond exit_lbl; b target; exit_lbl:` -> `b.!cond target`
            // (eliminates the jump-over on counted loops when back-edge ParMove is empty).
            ra::AInst::I(Inst::Bcond(cc, exit_lbl))
                if idx + 1 < part_end
                    && matches!(
                        code[idx + 1],
                        ra::AInst::I(Inst::B(_target))
                            if falls_through_to(&code[idx + 2..part_end], exit_lbl)
                    ) =>
            {
                let ra::AInst::I(Inst::B(target)) = code[idx + 1] else {
                    unreachable!();
                };
                asm.push(Inst::Bcond(cc.invert(), target));
                idx += 2;
                continue;
            }
            ra::AInst::I(Inst::B(target))
                if !matches!(idx.checked_sub(1).and_then(|p| code.get(p)), Some(ra::AInst::Label(l)) if is_patchable_site(*l))
                    && falls_through_to(&code[idx + 1..part_end], target) => {}
            ra::AInst::I(i) => asm.push(i),
            ra::AInst::Label(l) => asm.bind(labels[l.0 as usize]),
            ra::AInst::GuestPc(pc) => pcs.push((asm.offset(), pc)),
            ra::AInst::Fault(l) => points.push((asm.offset(), l)),
        }
        idx += 1;
    }
    let hot_len = hot_len.unwrap_or(asm.offset());
    debug_assert!(pcs.windows(2).all(|w| w[0].0 <= w[1].0));
    debug_assert!(points.windows(2).all(|w| w[0].0 < w[1].0));
    let mut faults = Vec::with_capacity(points.len());
    for &(at, l) in &points {
        let stub = asm
            .label_offset(labels[l.0 as usize])
            .ok_or_else(|| Error::Internal("unbound fault stub".into()))?;
        faults.push((at, stub));
    }
    let mut exits = Vec::with_capacity(low.exits.len());
    for &(l, target) in &low.exits {
        if dropped_exits.contains(&l) {
            continue;
        }
        let offset = asm
            .label_offset(labels[l.0 as usize])
            .ok_or_else(|| Error::Internal("unbound exit site".into()))?;
        exits.push(ExitSite { offset, target });
    }
    let mut ic_sites = Vec::with_capacity(low.ic_sites.len());
    if !low.ic_sites.is_empty() {
        asm.align8();
        for &(lit_lbl, branch_lbl, slow_lbl, kind) in &low.ic_sites {
            asm.bind(labels[lit_lbl.0 as usize]);
            let literal_offset = asm.offset();
            asm.push_u64(0);
            let branch_offset = asm
                .label_offset(labels[branch_lbl.0 as usize])
                .ok_or_else(|| Error::Internal("unbound IC branch site".into()))?;
            let slow_offset = asm
                .label_offset(labels[slow_lbl.0 as usize])
                .ok_or_else(|| Error::Internal("unbound IC slow path".into()))?;
            ic_sites.push(IcSite {
                literal_offset,
                branch_offset,
                slow_offset,
                kind,
            });
        }
    }
    if let Some(lbl) = low.unaligned_fallback {
        asm.align8();
        asm.bind(labels[lbl.0 as usize]);
    }
    let mut relocs = Vec::new();
    if hot_len < asm.offset() {
        asm.cross_refs(hot_len, &mut relocs);
    }
    let code = asm
        .encode()
        .map_err(|_| Error::Backend("unencodable instruction (branch range?)".into()));
    s.labels = labels;
    s.points = points;
    let code = code?;
    let sets_mxcsr = f.blocks.iter().any(|b| {
        b.insts
            .iter()
            .any(|&v| matches!(f.op(v), crate::ir::Op::SetMxcsr(_)))
    });
    let writes_gs_base = f.blocks.iter().any(|b| {
        b.insts
            .iter()
            .any(|&v| matches!(f.op(v), crate::ir::Op::SetSegBase(1, _)))
    });
    // Values still in a block (one table instead of a block scan per record).
    let mut placed = core::mem::take(&mut s.placed);
    placed.clear();
    placed.resize(f.insts.len(), false);
    for b in &f.blocks {
        for &v in &b.insts {
            placed[v.0 as usize] = true;
        }
    }
    // Accesses DCE removed have no code to explain.
    let relaxed: Vec<crate::policy::Relaxed> = f
        .provenance
        .iter()
        .filter(|r| {
            placed.get(r.value.0 as usize).copied().unwrap_or(false)
                || f.blocks.iter().any(|b| {
                    matches!(
                        b.term,
                        Some(crate::ir::Term::Exit {
                            kind: crate::ir::ExitKind::RepString { pc, ord, .. },
                            ..
                        }) if pc == r.pc && ord == crate::ir::Ordering::Plain
                    )
                })
        })
        .copied()
        .collect();
    let has_ro = !f.jump_tables.is_empty()
        || relaxed
            .iter()
            .any(|r| r.why == crate::policy::Provenance::Proof(crate::policy::PROOF_READONLY_PAGE));
    let ro_ranges = if has_ro {
        f.ro_ranges.clone()
    } else {
        Vec::new()
    };
    s.placed = placed;
    Ok(Compiled {
        hot_len: if hot_len as usize >= code.len() {
            0
        } else {
            hot_len
        },
        relocs,
        code,
        exits,
        ic_sites,
        pcs,
        guest_len: f.guest_len,
        guest_insts: f.guest_insts,
        spills,
        relaxed,
        ro_ranges,
        faults,
        sets_mxcsr,
        writes_gs_base,
        counted_chunk: low.counted_chunk,
        counted_chunk_exit_flags: low.counted_chunk_exit_flags,
        pure_x87: low.pure_x87,
        x87_sync: low.x87_sync,
        skip_l1_poll: low.skip_l1_poll,
        entry_flags_live: f.entry_flags_live,
        flag_dep_targets: f.flag_dep_targets.clone(),
        extra_spans: f.extra_spans,
        has_jump_table: !f.jump_tables.is_empty(),
        has_ebp_guard: f.ebp_stack_guard.is_some(),
        has_ebp_sp_relaxed: f.ebp_sp_relaxed,
    })
}

/// Post-RA cold empty same-target direct side-exit forwarding: if a cold
/// side-exit (`TrapBegin..TrapEnd`) consists solely of
/// `Label(l_side); Label(l_site_side); B(l_stub_side)` targeting the exact same
/// non-backedge `ExitKind::Direct { target, backedge: false }` as another hot
/// `ExitSite` `l_site_main` (`< hot_end`), rewrite branches targeting `l_side`
/// to `l_site_main`, drop `l_site_side` from `exits`, and drop `l_side` and
/// `l_stub_side` from `code[hot_end..]`.
fn forward_empty_side_exits(
    code: &[ra::AInst],
    hot_end: usize,
    low: &lower::Lowered,
    s: &mut Scratch,
) -> bool {
    s.fwd_dropped.clear();
    if low.cold_direct_side_exits.is_empty() || low.direct_stubs.len() < 2 {
        return false;
    }
    let nlbl = low.labels as usize;
    s.fwd_refs.clear();
    s.fwd_refs.resize(nlbl, 0);
    s.fwd_bad_ref.clear();
    s.fwd_bad_ref.resize(nlbl, false);
    s.fwd_label_pos.clear();
    s.fwd_label_pos.resize(nlbl, u32::MAX);
    s.fwd_remap.clear();

    for &(a, b, c, _) in &low.ic_sites {
        for l in [a, b, c] {
            if let Some(slot) = s.fwd_bad_ref.get_mut(l.0 as usize) {
                *slot = true;
            }
        }
    }
    if let Some(l) = low.unaligned_fallback
        && let Some(slot) = s.fwd_bad_ref.get_mut(l.0 as usize)
    {
        *slot = true;
    }

    for (idx, a) in code.iter().enumerate() {
        match *a {
            ra::AInst::Label(l) => {
                if let Some(slot) = s.fwd_label_pos.get_mut(l.0 as usize) {
                    *slot = idx as u32;
                }
            }
            ra::AInst::Fault(l) => {
                if let Some(slot) = s.fwd_bad_ref.get_mut(l.0 as usize) {
                    *slot = true;
                }
            }
            ra::AInst::I(inst) => match inst {
                Inst::B(l) | Inst::Bcond(_, l) | Inst::Cbz { target: l, .. } => {
                    if let Some(slot) = s.fwd_refs.get_mut(l.0 as usize) {
                        *slot += 1;
                    }
                }
                Inst::Tbz { target: l, .. } => {
                    if let Some(slot) = s.fwd_refs.get_mut(l.0 as usize) {
                        *slot += 1;
                    }
                    // Cold `tbz` (±32 KiB) cannot be retargeted across the ±1 MiB hot/cold split.
                    if idx >= hot_end
                        && let Some(slot) = s.fwd_bad_ref.get_mut(l.0 as usize)
                    {
                        *slot = true;
                    }
                }
                Inst::Adr { target: l, .. } | Inst::LdrLit { target: l, .. } | Inst::Bl(l) => {
                    if let Some(slot) = s.fwd_refs.get_mut(l.0 as usize) {
                        *slot += 1;
                    }
                    if let Some(slot) = s.fwd_bad_ref.get_mut(l.0 as usize) {
                        *slot = true;
                    }
                }
                _ => {}
            },
            ra::AInst::GuestPc(_) => {}
        }
    }

    let is_uncond_end =
        |a: &ra::AInst| matches!(a, ra::AInst::I(Inst::B(_) | Inst::Br(_) | Inst::Ret(_)));
    let in_exits = |l: Label| low.exits.iter().any(|&(el, _)| el == l);
    let in_ic_or_fb = |l: Label| {
        low.unaligned_fallback == Some(l)
            || low
                .ic_sites
                .iter()
                .any(|&(a, b, c, _)| l == a || l == b || l == c)
    };

    s.fwd_drop_mask.clear();
    s.fwd_drop_mask.resize(code.len(), false);

    for &(l_side, l_site_side, l_stub_side, target) in &low.cold_direct_side_exits {
        let Some(&(_, l_site_main, _, _)) =
            low.direct_stubs.iter().find(|&&(l_stub, ls, t, plain)| {
                if !plain || ls == l_site_side || t != target {
                    return false;
                }
                let pos = s
                    .fwd_label_pos
                    .get(ls.0 as usize)
                    .copied()
                    .unwrap_or(u32::MAX) as usize;
                pos < hot_end
                    && code.get(pos) == Some(&ra::AInst::Label(ls))
                    && code.get(pos + 1) == Some(&ra::AInst::I(Inst::B(l_stub)))
            })
        else {
            continue;
        };

        let side_pos = s
            .fwd_label_pos
            .get(l_side.0 as usize)
            .copied()
            .unwrap_or(u32::MAX) as usize;
        let stub_pos = s
            .fwd_label_pos
            .get(l_stub_side.0 as usize)
            .copied()
            .unwrap_or(u32::MAX) as usize;
        if side_pos < hot_end
            || side_pos + 2 >= code.len()
            || stub_pos < hot_end
            || stub_pos + 2 >= code.len()
        {
            continue;
        }
        if (side_pos > hot_end && !is_uncond_end(&code[side_pos - 1]))
            || (stub_pos > hot_end && !is_uncond_end(&code[stub_pos - 1]))
        {
            continue;
        }
        if code[side_pos] != ra::AInst::Label(l_side)
            || code[side_pos + 1] != ra::AInst::Label(l_site_side)
            || code[side_pos + 2] != ra::AInst::I(Inst::B(l_stub_side))
        {
            continue;
        }
        if code[stub_pos] != ra::AInst::Label(l_stub_side)
            || code[stub_pos + 1]
                != ra::AInst::I(Inst::Adr {
                    rd: SCRATCH1,
                    target: l_site_side,
                })
        {
            continue;
        }
        let stub_len = match code[stub_pos + 2] {
            ra::AInst::I(Inst::B(_)) => 3,
            ra::AInst::Label(_) => 2,
            _ => continue,
        };
        if s.fwd_bad_ref[l_side.0 as usize]
            || in_exits(l_side)
            || s.fwd_refs[l_site_side.0 as usize] != 1
            || in_ic_or_fb(l_site_side)
            || s.fwd_refs[l_stub_side.0 as usize] != 1
            || s.fwd_bad_ref[l_stub_side.0 as usize]
            || in_exits(l_stub_side)
        {
            continue;
        }
        if s.fwd_drop_mask[side_pos..side_pos + 3].iter().any(|&d| d)
            || s.fwd_drop_mask[stub_pos..stub_pos + stub_len]
                .iter()
                .any(|&d| d)
        {
            continue;
        }
        s.fwd_drop_mask[side_pos..side_pos + 3].fill(true);
        s.fwd_drop_mask[stub_pos..stub_pos + stub_len].fill(true);
        s.fwd_remap.push((l_side, l_site_main));
        s.fwd_dropped.push(l_site_side);
    }

    if s.fwd_remap.is_empty() {
        return false;
    }

    let remap = |l: Label| -> Label {
        s.fwd_remap
            .iter()
            .find_map(|&(from, to)| (from == l).then_some(to))
            .unwrap_or(l)
    };
    s.fwd_out.clear();
    s.fwd_out.reserve(code.len());
    for (idx, a) in code.iter().enumerate() {
        if s.fwd_drop_mask[idx] {
            continue;
        }
        let a = match a {
            ra::AInst::I(Inst::B(l)) => ra::AInst::I(Inst::B(remap(*l))),
            ra::AInst::I(Inst::Bcond(cc, l)) => ra::AInst::I(Inst::Bcond(*cc, remap(*l))),
            ra::AInst::I(Inst::Cbz { nz, sz, rt, target }) => ra::AInst::I(Inst::Cbz {
                nz: *nz,
                sz: *sz,
                rt: *rt,
                target: remap(*target),
            }),
            ra::AInst::I(Inst::Tbz {
                nz,
                rt,
                bit,
                target,
            }) => ra::AInst::I(Inst::Tbz {
                nz: *nz,
                rt: *rt,
                bit: *bit,
                target: remap(*target),
            }),
            other => other.clone(),
        };
        s.fwd_out.push(a);
    }
    true
}

/// True if `rest` reaches `Label(target)` with only intervening labels (no
/// instructions, guest PC markers, or fault points).
fn falls_through_to(rest: &[ra::AInst], target: Label) -> bool {
    for a in rest {
        match *a {
            ra::AInst::Label(l) if l == target => return true,
            ra::AInst::Label(_) => {}
            _ => return false,
        }
    }
    false
}

#[cfg(test)]
mod tests;
