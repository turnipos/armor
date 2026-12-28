//! IR → [`MInst`] over virtual registers. One pass in block order; flags
//! and single-use conditions are produced at their consumer (`flags.rs`).
//!
//! Narrow values (i8/i16) keep garbage above their width; `zx` records
//! which values are known zero-extended to 64 bits, so most 32-bit results
//! (W-register ops) need no extra `mov w, w` when written back.

use super::a64::{
    AddOp, AluOp, AtOp, Barrier, BfOp, CarryOp, Cond, CsOp, FMulAddOp, FS1, FS2, FpReg, Inst,
    Label, LogOp, MSz, MemExt, MovOp, PReg, Shift, SysReg, Sz, Un1, V2Op, V3Op, VLog, VSh, bitmask,
    mov_imm_seq,
};
use super::loops::LoopInfo;
use super::{
    CompileOpts, FS_BASE_REG, HOMES, IcKind, MInst, RAS_SP_REG, Reg, SCRATCH0, SCRATCH1, STATE, ZR,
    fpenv,
};
use crate::ir::{
    BinOp, Block, Cast, Cc, CvtV, Denorm, ExitKind, ExitState, FOp, Fence, Flag, FlagOp, FlagSet,
    FmaOp, Func, Gpr, HostReg, IntCc, Op, Ordering, RepStringOp, RmwOp, Term, TrapKind, Ty, UnOp,
    VOp, VShift, Value, X87Ctrl, X87Snapshot, X87UnOp,
};
use crate::state::{self, Reason};
use crate::{Error, Features};
use alloc::boxed::Box;
use alloc::format;
use alloc::vec::Vec;

/// Inline zero-allocation key for [`Lower::align_key`] (at most 12 additive terms).
#[derive(Clone, Copy, Debug)]
pub(super) struct AlignKey {
    pub c: u8,
    len: u8,
    terms: [(u32, u8); 12],
}

impl AlignKey {
    #[inline]
    pub fn terms(&self) -> &[(u32, u8)] {
        &self.terms[..self.len as usize]
    }
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }
}

impl PartialEq for AlignKey {
    fn eq(&self, o: &Self) -> bool {
        self.c == o.c && self.len == o.len && self.terms() == o.terms()
    }
}
impl Eq for AlignKey {}

/// Lightweight undo marker for `fault_stub_sp`, `FlagsSel` skips, and inline side exits.
pub(super) struct UndoMark {
    prev_active: bool,
    vreg_len: usize,
    x87_len: usize,
    nzcv_len: usize,
    stored_len: usize,
    bits_len: usize,
    fcmp_self_eq_len: usize,
    a16_len: usize,
    a32_len: usize,
    safe32_len: usize,
    a16_keys_len: usize,
    a32_keys_len: usize,
    nzcv: Option<(Value, Form)>,
    cmp0: Option<Value>,
    cur_sp: Option<SpState>,
}

/// How far [`Lower::gapped`] moves SP below guest RSP around a store or atomic
/// of code without unwind info: more than such code was seen to keep below
/// RSP (Denuvo: 0x5dc), so a fault's ~3 KiB of Wine frames land below it.
pub(crate) const UNWINDLESS_SP_GAP: u32 = 0x2000;

/// Lowered region, ready for allocation.
/// Buffers [`lower`] reuses across compiles (part of [`super::Scratch`]).
#[derive(Default)]
pub(super) struct LowerBufs {
    out: Vec<MInst>,
    par_moves: Vec<(PReg, Reg)>,
    edge_moves: Vec<(u32, Reg)>,
    stubs: Vec<MInst>,
    way1_buf: Vec<MInst>,
    vreg: Vec<Option<Reg>>,
    zx: Vec<bool>,
    vec: Vec<bool>,
    hot_live: Vec<bool>,
    cold_live: Vec<bool>,
    hot_uses: Vec<u32>,
    hot_direct_flag: Vec<bool>,
    flag_demand: Vec<FlagSet>,
    saved_nzcv: Vec<Option<Reg>>,
    flags_of: Vec<Option<Value>>,
    fold: Vec<bool>,
    sext_load: Vec<Option<Sz>>,
    narrow32: Vec<bool>,
    below4g: Vec<bool>,
    carry: Vec<Option<(Value, Option<Value>)>>,
    bits: Vec<((u32, u8), Reg)>,
    fcmp_self_eq: Vec<((u32, u8, bool), Reg)>,
    exit_flags: Vec<bool>,
    eager_flags: Vec<bool>,
    needs_result: Vec<bool>,
    needs_sub_form: Vec<bool>,
    stored: Vec<bool>,
    pinned: Vec<(u32, PReg)>,
    exits: Vec<(Label, u64)>,
    cold_direct_side_exits: Vec<(Label, Label, Label, u64)>,
    ic_sites: Vec<(Label, Label, Label, IcKind)>,
    reserved: Vec<(PReg, usize)>,
    late_fault: Vec<bool>,
    aligned16: Vec<bool>,
    aligned16_keys: Vec<AlignKey>,
    aligned32: Vec<bool>,
    aligned32_keys: Vec<AlignKey>,
    proven_safe_32: Vec<bool>,
    folded_32_dom: Vec<bool>,
    uz_s: Vec<bool>,
    uz_d: Vec<bool>,
    br_if_only: Vec<bool>,
    lane_demand: Vec<u8>,
    deferred_upper: Vec<Option<(u8, UpperSrc)>>,
    direct_stubs: Vec<(Label, Label, u64, bool)>,
    cont_stubs: Vec<(Label, Label)>,
    x87_dreg: Vec<Option<Reg>>,
    x87_fp_use: Vec<bool>,
    path_pool: Vec<PathState>,
    undo_vreg: Vec<(u32, Option<Reg>, bool)>,
    undo_x87: Vec<(u32, Option<Reg>)>,
    undo_nzcv: Vec<(u32, Option<Reg>)>,
    undo_stored: Vec<(u32, bool)>,
    undo_a16: Vec<u32>,
    undo_a32: Vec<u32>,
    undo_safe32: Vec<u32>,
    dag_idom: Vec<usize>,
    dag_param_vreg: Vec<Option<Reg>>,
    dag_block_out: Vec<Option<PathState>>,
    upper_root: Vec<Option<(u8, u8)>>,
    upper_dem: Vec<u8>,
    upper_def_in_loop: Vec<bool>,
    upper_in_loop_pcs: Vec<u64>,
    upper_blk_preds: Vec<u32>,
    upper_post_restore: Vec<bool>,
    uses: Vec<u32>,
    block_labels: Vec<Label>,
    preds: Vec<u32>,
    preds_list: Vec<Vec<usize>>,
    ab: Option<Box<AnalyseBufs>>,
    loop_bufs: Option<Box<super::loops::LoopBufs>>,
    loop_info_pool: Option<Box<super::loops::LoopInfo>>,
    mark_stack: Vec<(Value, FlagSet)>,
}

/// Scratch vectors of [`Lower::analyse`].
#[derive(Default)]
pub(super) struct AnalyseBufs {
    cold_trap_block: Vec<bool>,
    proven_false_trap: Vec<bool>,
    sroot: Vec<usize>,
    idom: Vec<usize>,
    preds: Vec<Vec<usize>>,
    low32: Vec<u32>,
    work: Vec<(u32, u32)>,
    shl_fold_uses: Vec<u32>,
    br_preds: Vec<Vec<usize>>,
    def_block: Vec<usize>,
    memo: Vec<Option<bool>>,
    safe_32: Vec<bool>,
    b0_safe_32: Vec<u32>,
}

/// Ensure `v` has at least `n` cleared rows without truncating extra rows
/// (so inner `Vec` capacities stay warm across compiles). Callers slice `&v[..n]`.
fn rows<T>(v: &mut Vec<Vec<T>>, n: usize) -> Vec<Vec<T>> {
    let mut v = core::mem::take(v);
    if v.len() < n {
        v.resize_with(n, Vec::new);
    }
    for row in &mut v[..n] {
        row.clear();
    }
    v
}

/// An empty `Vec` with `v`'s capacity.
fn empty<T>(v: &mut Vec<T>) -> Vec<T> {
    let mut v = core::mem::take(v);
    v.clear();
    v
}

/// `vec![x; n]` in `v`'s buffer.
fn filled<T: Clone>(v: &mut Vec<T>, n: usize, x: T) -> Vec<T> {
    let mut v = empty(v);
    v.resize(n, x);
    v
}

impl LowerBufs {
    /// Take back the buffers of a [`Lowered`] nobody needs any more.
    pub(super) fn recycle(&mut self, low: Lowered) {
        self.out = low.code;
        self.par_moves = low.par_moves;
        self.edge_moves = low.edge_moves;
        self.pinned = low.pinned;
        self.exits = low.exits;
        self.direct_stubs = low.direct_stubs;
        self.cold_direct_side_exits = low.cold_direct_side_exits;
        self.ic_sites = low.ic_sites;
        self.vec = low.vec;
        self.reserved = low.reserved;
    }
}

pub(super) struct Lowered {
    pub code: Vec<MInst>,
    pub par_moves: Vec<(PReg, Reg)>,
    pub edge_moves: Vec<(u32, Reg)>,
    pub nvregs: u32,
    /// Virtual registers that start in a fixed register (guest entry values).
    pub pinned: Vec<(u32, PReg)>,
    pub labels: u32,
    /// Patchable branch label and guest target of each direct exit.
    pub exits: Vec<(Label, u64)>,
    /// Direct-exit stub entries `(stub_label, site_label, target, is_plain_direct)`
    /// where `is_plain_direct` is true iff `ExitKind::Direct { backedge: false }`.
    pub direct_stubs: Vec<(Label, Label, u64, bool)>,
    /// Cold out-of-line side exits `(side_label, site_label, stub_label, target)`
    /// eligible for post-RA empty same-target forwarding.
    pub cold_direct_side_exits: Vec<(Label, Label, Label, u64)>,
    /// Patchable indirect-branch IC sites `(literal_label, branch_label, slow_label, kind)`.
    pub ic_sites: Vec<(Label, Label, Label, IcKind)>,
    /// Per virtual register: SIMD&FP class.
    pub vec: Vec<bool>,
    /// Guest homes an exit leaves unwritten, each with the code index of the
    /// last such exit: not allocatable up to there.
    pub reserved: Vec<(PReg, usize)>,
    /// True in 32-bit [`crate::Mode::X86`] (`x20` pinned to `FS_BASE_REG`).
    pub x86: bool,
    /// True when lowered as an in-region inner loop (`Options.in_region_loops`).
    pub is_loop: bool,
    /// True when lowered as a chunked counted loop (`CountedChunk`).
    pub counted_chunk: bool,
    /// True when lowered as a countdown `CountedChunk` with live exit flags.
    pub counted_chunk_exit_flags: bool,
    /// True when pure x87 compiled with `CompileOpts::x87_fp_armed`.
    pub pure_x87: bool,
    /// True when the region reads/mutates `X87_FCW` or `X87_FSW.IE` and must
    /// leave lazy x87 FP mode before entering.
    pub x87_sync: bool,
    /// True when acyclic and every exit is `Ret`, strictly backward `Direct`,
    /// or `Trap` (safe to skip `poll_entry` on L1 / IC entry).
    pub skip_l1_poll: bool,
    /// End-of-code label targeted by deferred preheader alignment checks (`None` when unused).
    pub unaligned_fallback: Option<Label>,
    /// Index in `code` where the out-of-line stubs start (exit, continuation,
    /// timeout and IC-miss stubs): the hot/cold split ([`super::Compiled::hot_len`]).
    pub cold_at: usize,
}

/// Source of architectural upper lanes for a deferred `!afp` scalar FP value.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum UpperSrc {
    /// Unmodified guest XMM register `x`; `PReg::v(x)` holds exact entry upper lanes.
    InvariantXmm(u8),
    /// Loop-carried scalar XMM `x` whose entry upper lanes live in a preheader scratch reg.
    SavedLoopXmm(u8),
    /// Dominating entry `GetXmm(x)` SSA value in a non-loop modified-XMM scalar chain.
    Value(Value),
}

const LANE_NONE: u8 = 0;
const LANE_S: u8 = 1; // [31:0]
const LANE_D: u8 = 2; // [63:0]
const LANE_FULL: u8 = 3; // [127:0]

fn esz_lane(esz: u8) -> u8 {
    if esz == 2 { LANE_S } else { LANE_D }
}

/// What ARM C means for the flags value NZCV currently holds.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Form {
    /// C = x86 CF (after ADDS, ANDS, the edge format).
    Add,
    /// C = !x86 CF (after SUBS).
    Sub,
    /// The raw FCMP result of a float compare (N less, Z equal, C greater,
    /// equal or unordered, V unordered); AXFLAG turns it into `Sub`.
    Fcmp,
}

/// Pre-computed AF strategy before an eager `adds`/`subs`/`adcs`/`sbcs`.
#[derive(Clone, Copy)]
enum PreAf {
    /// `(c & 0xf) == 0` on `Add`/`Sub`: AF is identically 0.
    Zero,
    /// `(c & 0xf) == 8` on `Add`/`Sub`: `AF = !r[3]` (`Add`) or `r[3]` (`Sub`), 0 reads of `a`.
    HalfNibble { sub: bool },
    /// General `AF = (x ^ r)[4]`.
    Xor(Reg),
}

/// What hardware `SP` currently holds (`docs/runtime.md` §1 I2): either the
/// region's entry `RSP` or `val(base) + off` (from [`Lower::rsp_base_off`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum SpState {
    Entry,
    Val(Value, i64),
}

/// Active hoisted x87 FP environment (`FPCR` switched to `x87_fcw.RC` with
/// `FTZ=0, DAZ=0` and `FPSR` saved so SSE `MXCSR` is untouched).
/// Packed into 1 GPR (`[63:32] = old_fpsr`, `[31] = fpcr_changed`,
/// `[30:0] = old_fpcr`) to keep x87 loop register pressure minimal.
#[derive(Clone, Copy)]
pub(super) struct X87FpEnv {
    pub saved: Reg,
}

/// Saved per-path lowering state at the end of an IR block (used to restore
/// dominating state at successors and merge points in multi-block DAGs).
#[derive(Clone, Default)]
pub(super) struct PathState {
    vreg: Vec<Option<Reg>>,
    zx: Vec<bool>,
    nzcv: Option<(Value, Form)>,
    cmp0: Option<Value>,
    saved_nzcv: Vec<Option<Reg>>,
    bits: Vec<((u32, u8), Reg)>,
    fcmp_self_eq: Vec<((u32, u8, bool), Reg)>,
    stored: Vec<bool>,
    cur_sp: Option<SpState>,
    aligned16: Vec<bool>,
    aligned16_keys: Vec<AlignKey>,
    aligned32: Vec<bool>,
    aligned32_keys: Vec<AlignKey>,
    proven_safe_32: Vec<bool>,
    x87_dreg: Vec<Option<Reg>>,
    fp_status: Option<Reg>,
}

pub(super) struct Lower<'a> {
    pub f: &'a Func,
    pub out: Vec<MInst>,
    par_moves: Vec<(PReg, Reg)>,
    edge_moves: Vec<(u32, Reg)>,
    stubs: Vec<MInst>,
    way1_buf: Vec<MInst>,
    pub(super) vreg: Vec<Option<Reg>>,
    /// Per IR value: its register holds the value zero-extended to 64 bits.
    pub(super) zx: Vec<bool>,
    /// `W` register whose bit 5 (`MXCSR.PE`) is set only if the guest's sticky
    /// PE is ([`Lower::recip_exact`]); the other bits are unspecified.
    fp_status: Option<Reg>,
    /// No op of the region clears status flags, so `fp_status` stays true.
    fp_status_sticky: bool,
    nv: u32,
    vec: Vec<bool>,
    pub(super) uses: Vec<u32>,
    /// Values reachable from hot effects and non-cold-trap terminators
    /// (excluding cold `f.snapshots` and cold side-exit traps).
    pub(super) hot_live: Vec<bool>,
    /// Values only read below a taken side branch they don't dominate (see
    /// [`Lower::analyse`]): lowered on demand there, but every flag/fold
    /// annotation still sees them.
    pub(super) cold_live: Vec<bool>,
    /// Use counts from hot instructions and non-cold-trap terminators.
    pub(super) hot_uses: Vec<u32>,
    /// Flags values directly consumed by a hot `Cond`, `FlagsBits`, or `FlagsSel`.
    hot_direct_flag: Vec<bool>,
    /// Per `Ty::Flags` value: which status flags are demanded downstream.
    flag_demand: Vec<FlagSet>,
    /// The flags value NZCV holds, if any.
    pub nzcv: Option<(Value, Form)>,
    /// Zero-result countdown-exit flags `(fl_src, form, af_nonzero)` scoped to `exit_bi`:
    /// exact `NZCV = (0, 1, 1, 0)` (`subs xzr, xzr, xzr`) without reading overwritten `iv0`.
    pub const_zero_flags: Option<(Value, Form, bool)>,
    /// Value NZCV currently holds `cmp v, #0` for, if any.
    pub cmp0: Option<Value>,
    /// Lazily saved `mrs rd, nzcv` per `Op::GetFlags` or `Op::Param(Ty::Flags)`.
    pub saved_nzcv: Vec<Option<Reg>>,
    /// Arithmetic result → the flags value computed from it (ADDS/SUBS/ANDS).
    pub(super) flags_of: Vec<Option<Value>>,
    /// Values folded into their single user (constant left shifts into
    /// add/sub; ADC/SBB's inner add/sub and carry-in into ADCS/SBCS).
    pub(super) fold: Vec<bool>,
    /// `Load` whose sole consumer is `Cast::Sext`: lower directly as `LdSigned` / `LdReg`.
    pub(super) sext_load: Vec<Option<Sz>>,
    /// 64-bit Add/Sub whose sole user is `Cast::Trunc` to I32: compute in W.
    pub(super) narrow32: Vec<bool>,
    /// i386 regions: I64 values provably below 2³² ([`Self::below_4g_values`]):
    /// truncating one is free, and [`Self::wrap_guard`] folds them as bases.
    below4g: Vec<bool>,
    /// ADC/SBB results lowered to ADCS/SBCS: the `cond.b` carry-in and the
    /// flags value computed from them, if any.
    pub(super) carry: Vec<Option<(Value, Option<Value>)>>,
    /// Flag bits already computed on this path, by (flags value, flag).
    pub bits: Vec<((u32, u8), Reg)>,
    /// Per-path CSE cache for `fcmeq(v, v)` (`cmpord`/`cmpunord` self-check):
    /// keyed by `(value_id, esz, scalar)`, cleared on `SetMxcsr` / `BlockBegin`.
    fcmp_self_eq: Vec<((u32, u8, bool), Reg)>,
    /// Flags values some hot exit writes back directly.
    pub exit_flags: Vec<bool>,
    /// Flags values safe to store PF/AF (and eager `cfinv`) at their producer:
    /// every reachable non-cold-trap exit writes this exact flags value.
    eager_flags: Vec<bool>,
    /// Flags values whose result `r` is read by some exit or merge (incl. via merge/sel).
    needs_result: Vec<bool>,
    /// Sub flags consumed by `Cc::Be`/`Cc::A` or `Sbb`, which prefer `Form::Sub`.
    needs_sub_form: Vec<bool>,
    /// Flags values whose PF/AF bytes are already in the `CpuState`.
    pub stored: Vec<bool>,
    labels: u32,
    pinned: Vec<(u32, PReg)>,
    exits: Vec<(Label, u64)>,
    cold_direct_side_exits: Vec<(Label, Label, Label, u64)>,
    ic_sites: Vec<(Label, Label, Label, IcKind)>,
    pub(super) entry_rsp: Option<Value>,
    /// What hardware `SP` holds at the current point in the trace (`None` = unknown at merge).
    cur_sp: Option<SpState>,
    feat: Features,
    pub(super) fuel_poll: bool,
    pub(super) checked_loop: bool,
    indirect_ic: bool,
    /// Inline L1 probe at `Indirect`/`CallIndirect` exits (`Options.inline_l1_indirect`).
    inline_l1: bool,
    /// Inline RAS push at `CallDirect` exits (`Options.inline_ras || Options.inline_ras_push`).
    inline_ras_push: bool,
    /// Inline RAS pop/check at `Ret` exits (`Options.inline_ras`).
    inline_ras_ret: bool,
    /// Suppress RAS pushes at `CallDirect`/`CallIndirect` (`Options.no_ras_push`).
    no_ras_push: bool,
    /// [`CompileOpts::wrap_guard`].
    pub(super) wrap_guard: bool,
    /// [`CompileOpts::wrap_guard_ends`].
    pub(super) wrap_guard_ends: bool,
    /// Guest pc of the instruction being lowered (for `Unsupported`).
    pc: u64,
    reserved: Vec<(PReg, usize)>,
    /// Index in `reserved` of each register (`u8::MAX`: none).
    reserved_at: [u8; 128],
    /// Index into `self.f.snapshots` for the current guest instruction's fault snapshot.
    snap: Option<usize>,
    /// While lowering a guest access: its recovery stub's label.
    fault: Option<Label>,
    /// True while hardware SP is lowered by [`UNWINDLESS_SP_GAP`] across a
    /// contiguous run of unwindless gapped stores/atomics in one block.
    pub(super) sp_gapped: bool,
    /// Flags values computed before a later access of the same guest
    /// instruction: their PF/AF bytes must not be stored early, or a fault
    /// there would see them instead of the instruction's old flags.
    late_fault: Vec<bool>,
    /// Values proven 16-byte aligned on the current path (e.g. after `m128` #GP check).
    aligned16: Vec<bool>,
    /// Canonical mod-16 additive keys proven 0 mod 16 on the current path (matches `[base+idx+0x10]` after `[base+idx]`).
    pub(super) aligned16_keys: Vec<AlignKey>,
    /// Values proven 32-byte aligned on the current path (e.g. after `m256` #GP check).
    aligned32: Vec<bool>,
    /// Canonical mod-32 additive keys proven 0 mod 32 on the current path.
    pub(super) aligned32_keys: Vec<AlignKey>,
    /// `Mode::X86` + `wrap_guard_ends`: `below_4g` SSA bases proven in
    /// `[0x8000, 0xFFFF_0100)` by a dominating unconditional memory access on
    /// the current path (so `[x + d]` for `-256 <= d && d + bytes <= 0xFE00`
    /// cannot wrap 32 bits in either direction).
    proven_safe_32: Vec<bool>,
    /// `Mode::X86` + `wrap_guard_ends`: `Load`/`Store` ops whose 32-bit base is
    /// already proven in `[0x8000, 0xFFFF_00FF]` by a dominating unconditional
    /// access, so `folded_addr_base` folds positive `[x + d]` offsets too.
    folded_32_dom: Vec<bool>,
    /// Pinned vreg per loop-carried `GetYmmHi(n)` in `Block(0)`.
    loop_ymm_pinned: [Option<Reg>; 16],
    /// Pinned vreg per loop-carried x87 `ST(s)` home in `Block(0)`.
    loop_x87_pinned: [Option<Reg>; 8],
    /// Per `V128` IR value: bits `[127:32]` are guaranteed 0 (`upper_zero_s`).
    uz_s: Vec<bool>,
    /// Per `V128` IR value: bits `[127:64]` are guaranteed 0 (`upper_zero_d`).
    uz_d: Vec<bool>,
    /// Zero-test `Icmp(Eq|Ne, x, 0)` used exclusively as `Term::BrIf` conditions:
    /// lower directly as `cbz`/`cbnz` at each branch without materialising `cset`/clobbering NZCV.
    br_if_only: Vec<bool>,
    /// Per `V128` IR value (when `!afp`): maximum lane width demanded across all uses/exits/snapshots.
    lane_demand: Vec<u8>,
    /// Per `V128` IR value (when `!afp`): upper lanes above `esz` omitted on the hot path and
    /// reconstructed from `UpperSrc` in cold exit/fault/yield stubs (`write_back_regs`).
    pub(super) deferred_upper: Vec<Option<(u8, UpperSrc)>>,
    /// Bitmask of guest XMM registers overwritten on at least one `Term::Exit`.
    written_xmm: u16,
    /// End-of-code fallback label targeted by deferred preheader alignment checks.
    pub(super) unaligned_fallback: Option<Label>,
    /// Shared `ldr x30, [x28, #GLUE_EXIT]; br x30` tail for cold exit stubs in `stubs`.
    exit_glue_label: Option<Label>,
    /// Shared `ldr x16, [x28, #GLUE_RAS_PUSH]; br x16` cold stub for compact `!inline_ras && indirect_ic` CALLs.
    ras_push_glue_label: Option<Label>,
    /// Shared `ldr x30, [x28, #GLUE_RET]; br x30` cold stub for compact `!inline_ras && indirect_ic` RETs.
    ret_glue_label: Option<Label>,
    /// Shared `ldr x30, [x28, #GLUE_TRAP]; br x30` tail for non-fault traps.
    trap_glue_label: Option<Label>,
    /// Per-reason `mov x17, #reason; b trap_glue` tails so multiple traps with
    /// the same `Reason` share the reason load as well as `GLUE_TRAP`.
    trap_reason_labels: [(Reason, Label); 8],
    trap_reason_len: usize,
    /// Direct-exit stub entries `(stub_label, site_label, target, is_plain_direct)` grouped by target at end.
    direct_stubs: Vec<(Label, Label, u64, bool)>,
    /// Return-continuation stub entries `(stub_label, site_label)` (x16 already set by glue_ret).
    cont_stubs: Vec<(Label, Label)>,
    /// True if any direct/call exit needs `GLUE_EXIT` in `stubs` (so `Indirect` can share it).
    has_stub_exits: bool,
    /// Active hoisted x87 FP environment (`Some` while hardware FPCR/FPSR are in x87 mode).
    pub(super) x87_fp: Option<X87FpEnv>,
    /// Region-wide x87 FP environment of a pure-x87 multi-block region (no SSE/AVX
    /// float op, no `FCW` write, no in-region loop): entered once at the start of
    /// `Block(0)` and kept across internal edges; only exits and stubs leave it.
    pub(super) region_x87: Option<X87FpEnv>,
    /// `NZCV` holds `fcmp(a, b, signal)` of these x87 values, emitted at `out[pos - 1]`.
    x87_fcmp: Option<(Value, Value, bool, usize)>,
    /// Per IR value (`Ty::I64`): cached NEON `d` register holding its `f64` bits.
    pub(super) x87_dreg: Vec<Option<Reg>>,
    /// Per IR value (`Ty::I64`): consumed as an `f64` by `X87Bin`/`X87Un`/`X87Cmp`/`SetX87St`.
    pub(super) x87_fp_use: Vec<bool>,
    /// `Mode::X86` with a dynamic `TOP` touching `CpuState.x87_st`: the x87
    /// homes go to `CpuState` on entry and come back at every exit.
    pub(super) x87_mem: bool,
    /// Pure-x87 region with runtime-managed lazy x87 FP mode (`CompileOpts::x87_fp_armed`):
    /// omits per-region `enter_x87_fp`/`leave_x87_fp`.
    pub(super) pure_x87: bool,
    /// Region inspects `X87_FSW.IE` or mutates `X87_FCW`/`X87_FSW.IE`.
    x87_sync: bool,
    /// Region can safely skip `poll_entry` on L1 / IC entry (`Compiled::skip_l1_poll`).
    skip_l1_poll: bool,
    /// True when the region contains scalar FP ops that query `dead_upper_lane` on `afp`.
    has_scalar_fp_ops: bool,
    /// True when the region defines at least one `Ty::V128` value.
    has_v128: bool,
    /// Active in-region inner-loop metadata (`Options.in_region_loops`).
    pub(super) loop_info: Option<Box<LoopInfo>>,
    /// True while lowering inside `in_loop` blocks (fuel & loop x87_fp still active).
    pub(super) in_loop_active: bool,
    /// True while lowering inside a cold loop exit, yield, or fault stub
    /// (enables reconstructing overwritten `Add`/`Sub` LHS `a = r -/+ b` from `r`
    /// so hot loop arithmetic updates guest homes in place with zero `ParMove`s).
    pub(super) in_loop_cold_exit: bool,
    /// Recycled [`PathState`] buffers.
    path_pool: Vec<PathState>,
    undo_active: bool,
    undo_vreg: Vec<(u32, Option<Reg>, bool)>,
    undo_x87: Vec<(u32, Option<Reg>)>,
    undo_nzcv: Vec<(u32, Option<Reg>)>,
    undo_stored: Vec<(u32, bool)>,
    undo_a16: Vec<u32>,
    undo_a32: Vec<u32>,
    undo_safe32: Vec<u32>,
    dag_idom: Vec<usize>,
    dag_param_vreg: Vec<Option<Reg>>,
    dag_block_out: Vec<Option<PathState>>,
    upper_root: Vec<Option<(u8, u8)>>,
    upper_dem: Vec<u8>,
    upper_def_in_loop: Vec<bool>,
    upper_in_loop_pcs: Vec<u64>,
    upper_blk_preds: Vec<u32>,
    upper_post_restore: Vec<bool>,
    ab: Option<Box<AnalyseBufs>>,
    pub(super) loop_bufs: Option<Box<super::loops::LoopBufs>>,
    pub(super) loop_info_pool: Option<Box<super::loops::LoopInfo>>,
    mark_stack: Vec<(Value, FlagSet)>,
}

pub(super) fn sz_of(ty: Ty) -> Sz {
    if ty == Ty::I64 { Sz::X } else { Sz::W }
}

fn msz(ty: Ty) -> MSz {
    match ty {
        Ty::I8 | Ty::B1 => MSz::B,
        Ty::I16 => MSz::H,
        Ty::I32 => MSz::W,
        _ => MSz::X,
    }
}

/// `add/sub` immediate: 12 bits, optionally shifted by 12.
pub(super) fn imm12(c: u64) -> Option<(u16, bool)> {
    if c < 4096 {
        Some((c as u16, false))
    } else if c & 0xfff == 0 && c >> 12 < 4096 {
        Some(((c >> 12) as u16, true))
    } else {
        None
    }
}

/// Sign-extend the `bits`-wide constant `c` to 64 bits.
/// `off` encodes in an access of `bytes` bytes: a signed 9-bit offset
/// (`ldur`, `ldapur`, ...) or, when `plain`, a scaled unsigned 12-bit one.
fn off_fits(off: i64, bytes: u32, plain: bool) -> bool {
    let b = i64::from(bytes.max(1));
    (-256..256).contains(&off) || (plain && off >= 0 && off % b == 0 && off / b < 4096)
}

fn sext(c: u64, bits: u32) -> u64 {
    if bits >= 64 {
        c
    } else {
        (((c << (64 - bits)) as i64) >> (64 - bits)) as u64
    }
}

impl<'a> Lower<'a> {
    /// A lowerer for `f` in `bufs`'s buffers. Out of line so the ~2 KiB
    /// struct is built in place, not copied through `lower`'s frame
    /// (`0 __chkstk` on ARM64EC).
    #[inline(never)]
    fn new(f: &'a Func, feat: &Features, opts: CompileOpts, bufs: &mut LowerBufs) -> Lower<'a> {
        let n = f.insts.len();
        let mut path_pool = core::mem::take(&mut bufs.path_pool);
        let mut dag_block_out = core::mem::take(&mut bufs.dag_block_out);
        for ps in dag_block_out.drain(..).flatten() {
            path_pool.push(ps);
        }
        Lower {
            f,
            out: empty(&mut bufs.out),
            par_moves: empty(&mut bufs.par_moves),
            edge_moves: empty(&mut bufs.edge_moves),
            stubs: empty(&mut bufs.stubs),
            way1_buf: empty(&mut bufs.way1_buf),
            vreg: filled(&mut bufs.vreg, n, None),
            zx: filled(&mut bufs.zx, n, false),
            nv: 0,
            vec: empty(&mut bufs.vec),
            uses: {
                let mut u = empty(&mut bufs.uses);
                f.use_counts_into(&mut u);
                u
            },
            hot_live: filled(&mut bufs.hot_live, n, false),
            cold_live: filled(&mut bufs.cold_live, n, false),
            hot_uses: filled(&mut bufs.hot_uses, n, 0),
            hot_direct_flag: filled(&mut bufs.hot_direct_flag, n, false),
            flag_demand: filled(&mut bufs.flag_demand, n, FlagSet(0)),
            nzcv: None,
            const_zero_flags: None,
            cmp0: None,
            saved_nzcv: filled(&mut bufs.saved_nzcv, n, None),
            flags_of: filled(&mut bufs.flags_of, n, None),
            fold: filled(&mut bufs.fold, n, false),
            sext_load: filled(&mut bufs.sext_load, n, None),
            narrow32: filled(&mut bufs.narrow32, n, false),
            below4g: filled(&mut bufs.below4g, n, false),
            carry: filled(&mut bufs.carry, n, None),
            bits: empty(&mut bufs.bits),
            fcmp_self_eq: empty(&mut bufs.fcmp_self_eq),
            exit_flags: filled(&mut bufs.exit_flags, n, false),
            eager_flags: filled(&mut bufs.eager_flags, n, false),
            needs_result: filled(&mut bufs.needs_result, n, false),
            needs_sub_form: filled(&mut bufs.needs_sub_form, n, false),
            stored: filled(&mut bufs.stored, n, false),
            labels: 0,
            pinned: empty(&mut bufs.pinned),
            exits: empty(&mut bufs.exits),
            cold_direct_side_exits: empty(&mut bufs.cold_direct_side_exits),
            ic_sites: empty(&mut bufs.ic_sites),
            entry_rsp: None,
            cur_sp: Some(SpState::Entry),
            feat: *feat,
            fuel_poll: opts.fuel_poll,
            checked_loop: opts.checked_loop,
            indirect_ic: opts.indirect_ic,
            inline_l1: opts.inline_l1,
            inline_ras_push: opts.inline_ras_push,
            inline_ras_ret: opts.inline_ras_ret,
            no_ras_push: opts.no_ras_push,
            wrap_guard: opts.wrap_guard,
            wrap_guard_ends: opts.wrap_guard_ends,
            pc: 0,
            reserved: empty(&mut bufs.reserved),
            reserved_at: [u8::MAX; 128],
            snap: None,
            fault: None,
            sp_gapped: false,
            late_fault: filled(&mut bufs.late_fault, n, false),
            aligned16: filled(&mut bufs.aligned16, n, false),
            aligned16_keys: empty(&mut bufs.aligned16_keys),
            aligned32: filled(&mut bufs.aligned32, n, false),
            aligned32_keys: empty(&mut bufs.aligned32_keys),
            proven_safe_32: filled(&mut bufs.proven_safe_32, n, false),
            folded_32_dom: if f.x86 && opts.wrap_guard_ends && !opts.wrap_guard {
                filled(&mut bufs.folded_32_dom, n, false)
            } else {
                empty(&mut bufs.folded_32_dom)
            },
            loop_ymm_pinned: [None; 16],
            loop_x87_pinned: [None; 8],
            uz_s: filled(&mut bufs.uz_s, n, false),
            uz_d: filled(&mut bufs.uz_d, n, false),
            br_if_only: filled(&mut bufs.br_if_only, n, false),
            lane_demand: filled(&mut bufs.lane_demand, n, LANE_FULL),
            deferred_upper: filled(&mut bufs.deferred_upper, n, None),
            written_xmm: 0,
            unaligned_fallback: None,
            exit_glue_label: None,
            ras_push_glue_label: None,
            ret_glue_label: None,
            trap_glue_label: None,
            trap_reason_labels: [(Reason::Exit, Label(0)); 8],
            trap_reason_len: 0,
            direct_stubs: empty(&mut bufs.direct_stubs),
            cont_stubs: empty(&mut bufs.cont_stubs),
            has_stub_exits: false,
            x87_fp: None,
            region_x87: None,
            x87_fcmp: None,
            x87_dreg: filled(&mut bufs.x87_dreg, n, None),
            x87_fp_use: filled(&mut bufs.x87_fp_use, n, false),
            x87_mem: f.x86
                && !f.x87_pinned()
                && (f.blocks.iter().any(|b| {
                    b.insts
                        .iter()
                        .any(|&v| matches!(f.op(v), Op::GetX87St(_) | Op::SetX87St { .. }))
                }) || f.x87_exits.iter().any(|(_, xs)| !xs.st.is_empty())
                    || f.x87_snapshots.iter().any(|(_, xs)| !xs.st.is_empty())),
            pure_x87: opts.x87_fp_armed && Self::is_pure_x87(f),
            x87_sync: Self::needs_x87_sync(f),
            fp_status: None,
            fp_status_sticky: Self::fp_status_is_sticky(f),
            skip_l1_poll: Self::is_skip_l1_poll(f),
            has_scalar_fp_ops: false,
            has_v128: false,
            loop_info: None,
            in_loop_active: false,
            in_loop_cold_exit: false,
            path_pool,
            undo_active: false,
            undo_vreg: empty(&mut bufs.undo_vreg),
            undo_x87: empty(&mut bufs.undo_x87),
            undo_nzcv: empty(&mut bufs.undo_nzcv),
            undo_stored: empty(&mut bufs.undo_stored),
            undo_a16: empty(&mut bufs.undo_a16),
            undo_a32: empty(&mut bufs.undo_a32),
            undo_safe32: empty(&mut bufs.undo_safe32),
            dag_idom: empty(&mut bufs.dag_idom),
            dag_param_vreg: empty(&mut bufs.dag_param_vreg),
            dag_block_out,
            upper_root: empty(&mut bufs.upper_root),
            upper_dem: empty(&mut bufs.upper_dem),
            upper_def_in_loop: empty(&mut bufs.upper_def_in_loop),
            upper_in_loop_pcs: empty(&mut bufs.upper_in_loop_pcs),
            upper_blk_preds: empty(&mut bufs.upper_blk_preds),
            upper_post_restore: empty(&mut bufs.upper_post_restore),
            ab: bufs.ab.take(),
            loop_bufs: bufs.loop_bufs.take(),
            loop_info_pool: bufs.loop_info_pool.take(),
            mark_stack: empty(&mut bufs.mark_stack),
        }
    }
}

#[inline(never)]
pub(super) fn lower(
    f: &Func,
    feat: &Features,
    opts: CompileOpts,
    probe: &mut dyn FnMut(crate::Stage),
    bufs: &mut LowerBufs,
) -> Result<Lowered, Error> {
    let mut l = Lower::new(f, feat, opts, bufs);
    l.analyse();
    let nb = f.blocks.len();
    let mut block_labels: Vec<Label> = empty(&mut bufs.block_labels);
    block_labels.extend((0..nb).map(|_| l.label()));
    let mut preds = filled(&mut bufs.preds, nb, 0u32);
    let mut preds_list: Vec<Vec<usize>> = rows(&mut bufs.preds_list, nb);
    for (bi, b) in f.blocks.iter().enumerate() {
        if let Some(t) = &b.term {
            for s in t.succs() {
                preds[s.0 as usize] += 1;
                preds_list[s.0 as usize].push(bi);
            }
        }
    }
    if opts.in_region_loops {
        probe(crate::Stage::Lower);
        l.loop_info = l.detect_loop(&preds_list[..nb]);
        l.refold_preheader_aligned_addrs(&preds_list[..nb]);
        if l.loop_defers_backedge_flags() {
            // Sink PF/AF/cfinv out of hot loop bodies into cold exits, yields, and fault stubs.
            for (bi, b) in f.blocks.iter().enumerate() {
                if l.is_in_loop(bi) {
                    for &v in &b.insts {
                        l.eager_flags[v.0 as usize] = false;
                    }
                }
            }
        }
    }
    let is_loop = l.loop_info.is_some();
    if (!l.feat.afp && l.has_v128) || l.has_scalar_fp_ops {
        l.analyse_upper_lanes();
    }
    l.emit_x87_top_guard();
    l.emit_ebp_stack_guard();
    if l.x87_mem {
        l.x87_homes_mem(true, SCRATCH0);
    }
    if is_loop {
        l.emit_loop_preheader()?;
    }
    if opts.in_region_loops {
        probe(crate::Stage::Loops);
    }
    if is_single_trace(f, &preds) {
        l.lower_single_trace(&block_labels, &preds)?;
    } else {
        l.lower_dag(&block_labels, &preds, &preds_list[..nb])?;
    }
    l.emit_collected_stubs();
    let mut code = l.out;
    let cold_at = code.len();
    code.append(&mut l.stubs);
    probe(crate::Stage::Lower);
    bufs.stubs = l.stubs;
    bufs.way1_buf = l.way1_buf;
    bufs.vreg = l.vreg;
    bufs.zx = l.zx;
    bufs.hot_live = l.hot_live;
    bufs.cold_live = l.cold_live;
    bufs.hot_uses = l.hot_uses;
    bufs.hot_direct_flag = l.hot_direct_flag;
    bufs.flag_demand = l.flag_demand;
    bufs.saved_nzcv = l.saved_nzcv;
    bufs.flags_of = l.flags_of;
    bufs.fold = l.fold;
    bufs.sext_load = l.sext_load;
    bufs.narrow32 = l.narrow32;
    bufs.below4g = l.below4g;
    bufs.carry = l.carry;
    bufs.bits = l.bits;
    bufs.fcmp_self_eq = l.fcmp_self_eq;
    bufs.exit_flags = l.exit_flags;
    bufs.eager_flags = l.eager_flags;
    bufs.needs_result = l.needs_result;
    bufs.needs_sub_form = l.needs_sub_form;
    bufs.stored = l.stored;
    bufs.late_fault = l.late_fault;
    bufs.aligned16 = l.aligned16;
    bufs.aligned16_keys = l.aligned16_keys;
    bufs.aligned32 = l.aligned32;
    bufs.aligned32_keys = l.aligned32_keys;
    bufs.proven_safe_32 = l.proven_safe_32;
    bufs.folded_32_dom = l.folded_32_dom;
    bufs.uz_s = l.uz_s;
    bufs.uz_d = l.uz_d;
    bufs.br_if_only = l.br_if_only;
    bufs.lane_demand = l.lane_demand;
    bufs.deferred_upper = l.deferred_upper;
    let unaligned_fallback = l.unaligned_fallback;
    let counted_chunk = l.loop_info.as_ref().is_some_and(|li| li.counted.is_some());
    let counted_chunk_exit_flags = l
        .loop_info
        .as_ref()
        .and_then(|li| li.counted.as_ref())
        .is_some_and(|c| c.result_exit_flags.is_some());
    bufs.cont_stubs = l.cont_stubs;
    bufs.x87_dreg = l.x87_dreg;
    bufs.x87_fp_use = l.x87_fp_use;
    bufs.path_pool = l.path_pool;
    bufs.undo_vreg = l.undo_vreg;
    bufs.undo_x87 = l.undo_x87;
    bufs.undo_nzcv = l.undo_nzcv;
    bufs.undo_stored = l.undo_stored;
    bufs.undo_a16 = l.undo_a16;
    bufs.undo_a32 = l.undo_a32;
    bufs.undo_safe32 = l.undo_safe32;
    bufs.dag_idom = l.dag_idom;
    bufs.dag_param_vreg = l.dag_param_vreg;
    bufs.dag_block_out = l.dag_block_out;
    bufs.upper_root = l.upper_root;
    bufs.upper_dem = l.upper_dem;
    bufs.upper_def_in_loop = l.upper_def_in_loop;
    bufs.upper_in_loop_pcs = l.upper_in_loop_pcs;
    bufs.upper_blk_preds = l.upper_blk_preds;
    bufs.upper_post_restore = l.upper_post_restore;
    bufs.uses = l.uses;
    bufs.ab = l.ab;
    bufs.loop_bufs = l.loop_bufs;
    bufs.loop_info_pool = l.loop_info.or(l.loop_info_pool);
    bufs.mark_stack = l.mark_stack;
    bufs.block_labels = block_labels;
    bufs.preds = preds;
    bufs.preds_list = preds_list;
    Ok(Lowered {
        code,
        par_moves: l.par_moves,
        edge_moves: l.edge_moves,
        nvregs: l.nv,
        pinned: l.pinned,
        labels: l.labels,
        exits: l.exits,
        direct_stubs: l.direct_stubs,
        cold_direct_side_exits: l.cold_direct_side_exits,
        ic_sites: l.ic_sites,
        vec: l.vec,
        reserved: l.reserved,
        x86: f.x86,
        is_loop,
        counted_chunk,
        counted_chunk_exit_flags,
        pure_x87: l.pure_x87,
        x87_sync: l.x87_sync,
        skip_l1_poll: !is_loop && l.skip_l1_poll,
        unaligned_fallback,
        cold_at,
    })
}

/// True when `f` is a single straight trace with Tier-0 inline side exits only.
fn is_single_trace(f: &Func, preds: &[u32]) -> bool {
    let mut bi = 0;
    while bi < f.blocks.len() {
        if !f.blocks[bi].params.is_empty() {
            return false;
        }
        match &f.blocks[bi].term {
            Some(Term::Exit { .. }) => bi += 1,
            Some(Term::Br(t, args)) if args.is_empty() => {
                let ti = t.0 as usize;
                if ti != bi + 1 || preds[ti] != 1 {
                    return false;
                }
                bi += 1;
            }
            Some(Term::BrIf { then, els, .. }) => {
                let ti = then.0 as usize;
                let ei = els.0 as usize;
                let td = &f.blocks[ti];
                let is_exit = td.insts.is_empty() && matches!(td.term, Some(Term::Exit { .. }));
                if ti != bi + 1 || ei != bi + 2 || !is_exit || preds[ti] != 1 || preds[ei] != 1 {
                    return false;
                }
                bi = ei;
            }
            _ => return false,
        }
    }
    true
}

/// Immediate dominators on a topological forward DAG (`u < v` for every edge `u -> v`).
fn compute_idom_into(preds_list: &[Vec<usize>], idom: &mut Vec<usize>) {
    let nb = preds_list.len();
    idom.clear();
    idom.resize(nb, 0);
    let intersect = |idom: &[usize], mut a: usize, mut b: usize| {
        while a != b {
            while a > b {
                a = idom[a];
            }
            while b > a {
                b = idom[b];
            }
        }
        a
    };
    for bi in 1..nb {
        if preds_list[bi].is_empty() {
            continue;
        }
        let mut d = preds_list[bi][0];
        for &p in &preds_list[bi][1..] {
            d = intersect(idom, d, p);
        }
        idom[bi] = d;
    }
}

/// Inline flag-free 2-way set-associative `crc32cx` L1 probe (runtime spec §3.2,
/// the same hash as `armor_runtime::glue`'s `indirect_exit`) for the guest RIP
/// in `target_reg` (`SCRATCH0` or `SCRATCH1`; `SCRATCH0` must hold the target
/// RIP before `br lr` because native L1 targets read `x16`), loading `L1_PTR`
/// from `[x28, #L1_PTR]` in parallel with `crc32cx` and using `x9, x11, x12` as
/// temps. Way-0 falls straight through (`0` taken conditional branches on ~90%
/// way-0 hits); way-1 is outlined into `way1_out`. Pays one unit of fuel on an
/// L1 hit when `fuel_poll` is set (misses fall back without double-decrement).
/// Zero `NZCV` clobber.
#[allow(clippy::too_many_arguments)]
fn l1_probe(
    out: &mut Vec<MInst>,
    way1_out: &mut Vec<MInst>,
    target_reg: PReg,
    fuel_poll: bool,
    miss: Label,
    hit: Label,
    way1: Label,
) {
    let x9 = Reg::P(PReg::x(9));
    let x11 = Reg::P(PReg::x(11));
    let x12 = Reg::P(PReg::x(12));
    let lr = Reg::P(PReg::LR);
    let tgt = Reg::P(target_reg);
    let st = Reg::P(STATE);
    let mut i = |x: Inst<Reg>| out.push(MInst::I(x));
    // Issue `ldr x11, [x28, #L1_PTR]` and `crc32cx` independently in parallel.
    i(Inst::Ld {
        sz: MSz::X,
        rt: x11,
        rn: st,
        off: state::L1_PTR as i32,
        acq: false,
    });
    i(Inst::Crc32c {
        size: 3,
        rd: x9,
        rn: ZR,
        rm: tgt,
    });
    i(Inst::LogImm {
        op: LogOp::And,
        sz: Sz::X,
        rd: x9,
        rn: x9,
        imm: state::L1_SET_MASK_BYTES,
    });
    i(Inst::Alu {
        op: AluOp::Add,
        sz: Sz::X,
        rd: x11,
        rn: x11,
        rm: x9,
        shift: Shift::Lsl,
        amt: 0,
    });
    // Way 0 falls straight through to `hit:` -> `br lr` (0 taken cond branches).
    i(Inst::LdpX {
        rt: x9,
        rt2: lr,
        rn: x11,
        off: 0,
    });
    i(Inst::Alu {
        op: AluOp::Eor,
        sz: Sz::X,
        rd: x9,
        rn: x9,
        rm: tgt,
        shift: Shift::Lsl,
        amt: 0,
    });
    i(Inst::Cbz {
        nz: true,
        sz: Sz::X,
        rt: x9,
        target: way1,
    });
    out.push(MInst::Label(hit));
    let mut i = |x: Inst<Reg>| out.push(MInst::I(x));
    if fuel_poll {
        i(Inst::Ld {
            sz: MSz::X,
            rt: x9,
            rn: st,
            off: state::FUEL as i32,
            acq: false,
        });
        i(Inst::Cbz {
            nz: false,
            sz: Sz::X,
            rt: x9,
            target: miss,
        });
        i(Inst::AddImm {
            op: AddOp::Sub,
            sz: Sz::X,
            rd: x9,
            rn: x9,
            imm12: 1,
            lsl12: false,
        });
        i(Inst::St {
            sz: MSz::X,
            rt: x9,
            rn: st,
            off: state::FUEL as i32,
            rel: false,
        });
    }
    i(Inst::Br(lr));

    // Outlined way-1 probe (loads directly into `lr`, eliminating `mov lr, x11`).
    way1_out.push(MInst::Label(way1));
    way1_out.push(MInst::I(Inst::LdpX {
        rt: x12,
        rt2: lr,
        rn: x11,
        off: 16,
    }));
    way1_out.push(MInst::I(Inst::Alu {
        op: AluOp::Eor,
        sz: Sz::X,
        rd: x12,
        rn: x12,
        rm: tgt,
        shift: Shift::Lsl,
        amt: 0,
    }));
    if fuel_poll {
        way1_out.push(MInst::I(Inst::Cbz {
            nz: false,
            sz: Sz::X,
            rt: x12,
            target: hit,
        }));
        way1_out.push(MInst::I(Inst::B(miss)));
    } else {
        way1_out.push(MInst::I(Inst::Cbz {
            nz: true,
            sz: Sz::X,
            rt: x12,
            target: miss,
        }));
        way1_out.push(MInst::I(Inst::Br(lr)));
    }
}

fn push_glue(out: &mut Vec<MInst>, off: u32) {
    out.push(MInst::I(Inst::Ld {
        sz: MSz::X,
        rt: Reg::P(PReg::LR),
        rn: Reg::P(STATE),
        off: off as i32,
        acq: false,
    }));
    out.push(MInst::I(Inst::Br(Reg::P(PReg::LR))));
}

/// `x16 = pc; x17 = reason`, then the trap glue.
pub(super) fn push_trap(out: &mut Vec<MInst>, pc: u64, reason: Reason) {
    for i in mov_imm_seq(Reg::P(SCRATCH0), ZR, pc, Sz::X) {
        out.push(MInst::I(i));
    }
    out.push(MInst::I(Inst::MovWide {
        op: MovOp::Z,
        sz: Sz::X,
        rd: Reg::P(SCRATCH1),
        imm16: reason as u16,
        hw: 0,
    }));
    push_glue(out, state::GLUE_TRAP);
}

fn unsupported(what: &str) -> Error {
    Error::Backend(format!("lowering: {what}"))
}

/// Home of physical x87 slot `p` in [`crate::Mode::X86`] (`d8..d15`).
pub(super) fn x87_home(p: u8) -> PReg {
    PReg::v(8 + p)
}

fn x87_ctrl_off(c: X87Ctrl) -> i32 {
    match c {
        X87Ctrl::Fcw => state::X87_FCW as i32,
        X87Ctrl::Fsw | X87Ctrl::FswSticky => state::X87_FSW as i32,
        X87Ctrl::Ftw => state::X87_FTW as i32,
        X87Ctrl::Fip => state::X87_FIP as i32,
        X87Ctrl::MmxMask => state::X87_MMX_MASK as i32,
    }
}

fn x87_ctrl_msz(c: X87Ctrl) -> MSz {
    match c {
        X87Ctrl::Fip => MSz::X,
        X87Ctrl::Fcw | X87Ctrl::Fsw | X87Ctrl::FswSticky | X87Ctrl::Ftw | X87Ctrl::MmxMask => {
            MSz::H
        }
    }
}

impl<'a> Lower<'a> {
    /// Use-dependent facts: which results feed flags, which flags reach exits,
    /// and hot-vs-cold liveness (isolating cold `f.snapshots` and side-exit traps
    /// from the hot trace).
    #[inline(never)]
    fn analyse(&mut self) {
        let f = self.f;
        let n = f.insts.len();
        if f.x86 {
            self.below_4g_values();
        }
        let mut ab = self.ab.take().unwrap_or_default();
        if f.x86 && self.wrap_guard_ends && !self.wrap_guard {
            let mut safe = empty(&mut ab.safe_32);
            safe.resize(n, false);
            let mut b0_safe = empty(&mut ab.b0_safe_32);
            let note_acc =
                |this: &Self, addr: Value, safe: &mut [bool], rec: &mut Option<&mut Vec<u32>>| {
                    if let Some((x, d0, _)) = this.decompose_32(addr, true)
                        && (-256..=0x7fff).contains(&d0)
                        && this.below4g[x.0 as usize]
                        && !safe[x.0 as usize]
                    {
                        safe[x.0 as usize] = true;
                        if let Some(r) = rec.as_deref_mut() {
                            r.push(x.0);
                        }
                    }
                };
            for (bi, b) in f.blocks.iter().enumerate() {
                if bi > 0 {
                    safe.fill(false);
                    for &x in &b0_safe {
                        safe[x as usize] = true;
                    }
                }
                let mut rec = (bi == 0).then_some(&mut b0_safe);
                for &v in &b.insts {
                    match f.op(v) {
                        Op::Load { addr, .. } | Op::Store { addr, .. } => {
                            if let Some((x, d, _)) = self.decompose_32(addr, false)
                                && safe[x.0 as usize]
                                && d >= -256
                                && self.below4g[x.0 as usize]
                            {
                                self.folded_32_dom[v.0 as usize] = true;
                            }
                            note_acc(self, addr, &mut safe, &mut rec);
                        }
                        Op::Rmw { addr, .. } | Op::Cas { addr, .. } | Op::Cas128 { addr, .. } => {
                            note_acc(self, addr, &mut safe, &mut rec);
                        }
                        _ => {}
                    }
                }
            }
            ab.safe_32 = safe;
            ab.b0_safe_32 = b0_safe;
        }

        // Account for static RO jump-table index uses before folding analyses
        // so `jt.idx` is never folded away into a dead shift/add chain.
        for jt in &f.jump_tables {
            self.uses[jt.idx.0 as usize] += 1;
        }
        if !f.jump_tables.is_empty() {
            self.has_stub_exits = true;
        }

        // Identify cold side-exit trap blocks (`BrIf` whose `then` is a trap exit).
        let mut cold_trap_block = filled(&mut ab.cold_trap_block, f.blocks.len(), false);
        // Side exits that write cached x87 state back (`f.x87_exits`) leave x87
        // compare-and-branch code: their state (`fnstsw` AX, `test`/`sahf` flags)
        // is lowered inside the exit stub too, not on the fallthrough.
        for b in &f.blocks {
            if let Some(Term::BrIf { then, .. }) = &b.term
                && (self.is_trap_exit(*then)
                    || (self.is_exit_only(*then) && f.x87_exit(*then).is_some()))
            {
                cold_trap_block[then.0 as usize] = true;
            }
        }

        // Hot liveness & hot use counts: exclude `f.snapshots` and cold trap exits
        // so cold-only flags and pure computations stay out of the hot path.
        // A value only needed below the taken side of an x87 compare branch
        // (`BrIf` `then` with a single predecessor) is `cold_live`: lowered on
        // demand there (`fnstsw ax` for `test ah, 41h; jp`), so the
        // fallthrough keeps just `fcmp; b.cc`. Its arguments are needed there too.
        let nb = f.blocks.len();
        let mut def_block = filled(&mut ab.def_block, n, 0usize);
        let mut sroot = filled(&mut ab.sroot, nb, usize::MAX);
        let mut idom = filled(&mut ab.idom, nb, 0usize);
        {
            let mut npred = filled(&mut ab.memo, nb, None::<bool>);
            for (bi, b) in f.blocks.iter().enumerate() {
                for &v in b.insts.iter().chain(&b.params) {
                    def_block[v.0 as usize] = bi;
                }
                let Some(t) = &b.term else { continue };
                for s in t.succs() {
                    let si = s.0 as usize;
                    // `Some(true)`: one predecessor, the taken edge of a `BrIf`.
                    // A loop back-edge is no side path: keep its state eager.
                    let back = matches!(&f.blocks[si].term, Some(Term::Exit {
                        kind: ExitKind::Direct { target, .. },
                        ..
                    }) if *target == f.pc);
                    // Only x87 compare branches (`fnstsw ax; test ah, k; jcc`):
                    // sinking integer values extends their inputs' live ranges
                    // (PF/AF sources), which costs copies around in-place
                    // inserts into guest homes.
                    let side = !back
                        && matches!(t, Term::BrIf { cond, then, els }
                            if *then == s && *els != s
                                && matches!(f.op(*cond), Op::X87CmpCond { .. }));
                    npred[si] = match npred[si] {
                        None if si > bi => Some(side),
                        _ => Some(false),
                    };
                }
            }
            // Immediate dominators (blocks are in topological order).
            let mut preds = rows(&mut ab.preds, nb);
            for (bi, b) in f.blocks.iter().enumerate() {
                if let Some(t) = &b.term {
                    t.succs().for_each(|s| preds[s.0 as usize].push(bi));
                }
            }
            for bi in 1..nb {
                let mut d: Option<usize> = None;
                for &p in &preds[bi] {
                    d = Some(match d {
                        None => p,
                        Some(mut a) => {
                            let mut b2 = p;
                            while a != b2 {
                                while a > b2 {
                                    a = idom[a];
                                }
                                while b2 > a {
                                    b2 = idom[b2];
                                }
                            }
                            a
                        }
                    });
                }
                idom[bi] = d.filter(|&d| d < bi).unwrap_or(0);
                sroot[bi] = if npred[bi] == Some(true) {
                    bi
                } else {
                    sroot[idom[bi]]
                };
            }
            ab.preds = preds;
            ab.memo = npred;
        }
        // `r` (a side root, or none) dominates block `d`.
        let dominated = |r: usize, mut d: usize| {
            if r == usize::MAX {
                return true;
            }
            while d > r {
                d = idom[d];
            }
            d == r
        };
        // Pre-scan single-predecessor inline trap chains for alignment checks
        // proven false by static `align_key` (`c == 0 && terms.is_empty()`) or a
        // dominating earlier alignment check on the same key. Skipping their
        // `cond` in `hot_live` / `hot_uses` eliminates dead `add` + `and #15`.
        let mut proven_false_trap = filled(&mut ab.proven_false_trap, nb, false);
        if nb >= 3 {
            let mut known16: Vec<AlignKey> = Vec::new();
            let mut known32: Vec<AlignKey> = Vec::new();
            let mut prev_inline_els: Option<usize> = None;
            for (bi, b) in f.blocks.iter().enumerate() {
                if prev_inline_els != Some(bi) {
                    known16.clear();
                    known32.clear();
                }
                prev_inline_els = None;
                if let Some(Term::BrIf { cond, then, els }) = b.term
                    && then.0 as usize == bi + 1
                    && els.0 as usize == bi + 2
                    && self.is_trap_exit(then)
                    && ab.preds[then.0 as usize].len() == 1
                    && ab.preds[els.0 as usize].len() == 1
                    && f.blocks[els.0 as usize].params.is_empty()
                {
                    let is_false = self.konst(cond) == Some(0)
                        || self.aligned_check_addr(cond).is_some_and(|(a, mask)| {
                            self.align_key(a, mask).is_some_and(|k| {
                                (k.c == 0 && k.is_empty())
                                    || if mask == 31 {
                                        known32.contains(&k)
                                    } else {
                                        known16.contains(&k)
                                    }
                            })
                        });
                    if is_false {
                        proven_false_trap[bi] = true;
                    } else if let Some((a, mask)) = self.aligned_check_addr(cond) {
                        if let Some(k16) = self.align_key(a, 15)
                            && !k16.is_empty()
                            && !known16.contains(&k16)
                        {
                            known16.push(k16);
                        }
                        if mask == 31
                            && let Some(k32) = self.align_key(a, 31)
                            && !k32.is_empty()
                            && !known32.contains(&k32)
                        {
                            known32.push(k32);
                        }
                    }
                    prev_inline_els = Some(els.0 as usize);
                }
            }
        }

        let mut work: Vec<(u32, u32)> = empty(&mut ab.work);
        for (bi, b) in f.blocks.iter().enumerate() {
            for &v in &b.insts {
                if f.op(v).has_effect() && !self.is_dead_jt_load(v) {
                    work.push((v.0, bi as u32));
                }
            }
            if !cold_trap_block[bi]
                && let Some(t) = &b.term
            {
                if let Some(jt) = f.jump_tables.iter().find(|jt| jt.block.0 as usize == bi)
                    && let Term::Exit { state, .. } = t
                {
                    work.push((jt.idx.0, bi as u32));
                    state.for_each(|a| work.push((a.0, bi as u32)));
                } else if proven_false_trap[bi] {
                    // Proven-false inline trap: `cond` is never branched on.
                } else {
                    t.for_each_use(|a| work.push((a.0, bi as u32)));
                }
            }
            work.extend(b.params.iter().map(|p| (p.0, bi as u32)));
        }
        while let Some((v, at)) = work.pop() {
            let d = def_block[v as usize];
            if dominated(sroot[at as usize], d) {
                // Needed where it is defined.
                if !core::mem::replace(&mut self.hot_live[v as usize], true) {
                    self.for_each_hot_arg(Value(v), |a| work.push((a.0, d as u32)));
                }
            } else if !self.hot_live[v as usize]
                && !core::mem::replace(&mut self.cold_live[v as usize], true)
            {
                self.for_each_hot_arg(Value(v), |a| work.push((a.0, at)));
            }
        }
        // Keep any unshadowed `Op::X87Cmp` on the hot path so its sticky
        // `FPSR.IOC` (`FSW.IE`) side effect on NaN is never dropped when its
        // `C3/C2/C0` value is dead or cold-only (`hot_uses[v] == 0` emits just
        // `fcmp(e)` without the bitmask `csel` sequence).
        for (bi, b) in f.blocks.iter().enumerate() {
            if cold_trap_block[bi] {
                continue;
            }
            for (idx, &v) in b.insts.iter().enumerate() {
                if self.hot_live[v.0 as usize] {
                    continue;
                }
                let Op::X87Cmp { a, b: rhs, signal } = f.op(v) else {
                    continue;
                };
                // Only accept shadows placed before the first `GetX87Ioc` after `v`
                // so a read of `FPSR.IOC` (`fnstsw ax`) never observes a missing `IE`.
                let limit = b.insts[idx + 1..]
                    .iter()
                    .position(|&iv| matches!(f.op(iv), Op::GetX87Ioc))
                    .map_or(b.insts.len(), |off| idx + 1 + off);
                let shadowed = b.insts[..limit].iter().any(|&iv| {
                    self.hot_live[iv.0 as usize]
                        && match f.op(iv) {
                            Op::X87CmpCond {
                                a: ha,
                                b: hb,
                                signal: hsig,
                                ..
                            }
                            | Op::X87Cmp {
                                a: ha,
                                b: hb,
                                signal: hsig,
                            } => {
                                ((ha == a && hb == rhs) || (ha == rhs && hb == a))
                                    && (!signal || hsig)
                            }
                            _ => false,
                        }
                });
                if !shadowed {
                    work.push((v.0, bi as u32));
                    while let Some((wv, at)) = work.pop() {
                        let d = def_block[wv as usize];
                        if dominated(sroot[at as usize], d) {
                            if !core::mem::replace(&mut self.hot_live[wv as usize], true) {
                                self.for_each_hot_arg(Value(wv), |arg| {
                                    work.push((arg.0, d as u32))
                                });
                            }
                        } else if !self.hot_live[wv as usize]
                            && !core::mem::replace(&mut self.cold_live[wv as usize], true)
                        {
                            self.for_each_hot_arg(Value(wv), |arg| work.push((arg.0, at)));
                        }
                    }
                }
            }
        }
        for v in 0..n {
            if self.hot_live[v] {
                self.cold_live[v] = false;
                let mut args = [None; 4];
                let mut len = 0usize;
                self.for_each_hot_arg(Value(v as u32), |a| {
                    if len < 4 {
                        args[len] = Some(a);
                        len += 1;
                    }
                });
                for a in args[..len].iter().flatten() {
                    self.hot_uses[a.0 as usize] += 1;
                }
            }
        }
        for (bi, b) in f.blocks.iter().enumerate() {
            if !cold_trap_block[bi]
                && let Some(t) = &b.term
            {
                if let Some(jt) = f.jump_tables.iter().find(|jt| jt.block.0 as usize == bi)
                    && let Term::Exit { state, .. } = t
                {
                    self.hot_uses[jt.idx.0 as usize] += 1;
                    state.for_each(|a| self.hot_uses[a.0 as usize] += 1);
                } else if proven_false_trap[bi] {
                    // Proven-false inline trap: `cond` is never branched on.
                } else {
                    t.for_each_use(|a| self.hot_uses[a.0 as usize] += 1);
                }
            }
        }

        let mut shl_fold_uses = filled(&mut ab.shl_fold_uses, n, 0u32);
        for (bi, b) in f.blocks.iter().enumerate() {
            for &v in &b.insts {
                let hot = self.live(v);
                match f.op(v) {
                    Op::Flags { op, a, b, r } if hot => {
                        if matches!(op, FlagOp::Adc | FlagOp::Sbb)
                            && let Some((c, _)) = self.carry[r.0 as usize]
                            && matches!(f.op(r), Op::Bin(_, t, _) if matches!(f.op(t), Op::Bin(_, x, y) if x == a && y == b))
                        {
                            self.carry[r.0 as usize] = Some((c, Some(v)));
                        }
                        let feeds = match (op, f.op(r)) {
                            (FlagOp::Add, Op::Bin(BinOp::Add, x, y))
                            | (FlagOp::Sub, Op::Bin(BinOp::Sub, x, y)) => x == a && y == b,
                            (FlagOp::Logic, Op::Bin(BinOp::And, _, _)) => true,
                            (FlagOp::Logic, Op::Bin(BinOp::Xor | BinOp::Or, x, y)) => {
                                self.same_val(x, y)
                            }
                            _ => false,
                        };
                        if feeds && f.ty(r).bits() >= 32 {
                            self.flags_of[r.0 as usize] = Some(v);
                        }
                    }
                    // r = (a ± b) ± zext(CF): one ADCS/SBCS (32/64-bit).
                    Op::Bin(op @ (BinOp::Add | BinOp::Sub), t, z)
                        if hot
                            && matches!(f.ty(v), Ty::I32 | Ty::I64)
                            && self.uses[t.0 as usize] == 1
                            && self.uses[z.0 as usize] == 1
                            && matches!(f.op(t), Op::Bin(o, ..) if o == op)
                            && let Op::Cast(Cast::Zext, c) = f.op(z)
                            && self.uses[c.0 as usize] == 1
                            && matches!(f.op(c), Op::Cond(_, Cc::B)) =>
                    {
                        self.carry[v.0 as usize] = Some((c, None));
                        self.fold[t.0 as usize] = true;
                        self.fold[z.0 as usize] = true;
                        if op == BinOp::Sub
                            && let Op::Cond(fl, _) = f.op(c)
                        {
                            let s = self.src(fl, Flag::Cf);
                            self.needs_sub_form[s.0 as usize] = true;
                        }
                    }
                    Op::Cond(fl, cc) if hot => {
                        for flag in Flag::ALL {
                            if cc.reads().has(flag) {
                                let s = self.src(fl, flag);
                                self.hot_direct_flag[s.0 as usize] = true;
                            }
                        }
                        if matches!(cc, Cc::Be | Cc::A) {
                            for flag in [Flag::Cf, Flag::Zf] {
                                let s = self.src(fl, flag);
                                self.needs_sub_form[s.0 as usize] = true;
                            }
                        }
                        if matches!(cc, Cc::P | Cc::Np) {
                            self.mark_flag_results(fl, FlagSet::PF);
                        }
                    }
                    Op::FlagsBits(fl) if hot => {
                        for flag in Flag::ALL {
                            let s = self.src(fl, flag);
                            self.hot_direct_flag[s.0 as usize] = true;
                        }
                        self.mark_flag_results(fl, FlagSet::ALL);
                    }
                    Op::FlagsSel { new, old, .. } if hot => {
                        for src in [new, old] {
                            let s = self.src(src, Flag::Zf);
                            self.hot_direct_flag[s.0 as usize] = true;
                        }
                    }
                    Op::GetReg(Gpr::RSP) => self.entry_rsp = Some(v),
                    Op::Bin(BinOp::Add | BinOp::Sub, _, y)
                        if let Op::Bin(BinOp::Shl, _, k) = f.op(y)
                            && self.konst(k).is_some_and(|k| k < f.ty(y).bits() as u64) =>
                    {
                        shl_fold_uses[y.0 as usize] += 1;
                    }
                    // `add (shl x, k), y` (`[idx*4 + table]`): `bin` commutes it so the
                    // shift folds, unless `y` is an `add`-immediate anyway.
                    Op::Bin(BinOp::Add, x, y)
                        if let Op::Bin(BinOp::Shl, _, k) = f.op(x)
                            && self.konst(k).is_some_and(|k| k < f.ty(x).bits() as u64)
                            && self.konst(y).is_none_or(|c| imm12(c).is_none()) =>
                    {
                        shl_fold_uses[x.0 as usize] += 1;
                    }
                    Op::X87Bin { a, b, .. }
                    | Op::X87Cmp { a, b, .. }
                    | Op::X87CmpCond { a, b, .. } => {
                        self.x87_fp_use[a.0 as usize] = true;
                        self.x87_fp_use[b.0 as usize] = true;
                    }
                    Op::X87Un { op, a } if !matches!(op, X87UnOp::F32ToF64 | X87UnOp::I64ToF64) => {
                        self.x87_fp_use[a.0 as usize] = true;
                    }
                    // `Plain` scalar FP data goes straight between memory and a
                    // SIMD&FP register (`ldr s/d`, `str s/d`); a GPR copy is made
                    // only on demand (`val`), never a `ldr w/x; fmov` round trip.
                    Op::VFromInt(a) if self.hot_live[v.0 as usize] && self.plain_scalar_load(a) => {
                        self.x87_fp_use[a.0 as usize] = true;
                    }
                    Op::X87Un {
                        op: X87UnOp::F32ToF64,
                        a,
                    } if let Op::Cast(Cast::Zext, l) = f.op(a)
                        && self.plain_scalar_load(l) =>
                    {
                        self.x87_fp_use[l.0 as usize] = true;
                        if self.uses[a.0 as usize] == 1 {
                            self.fold[a.0 as usize] = true;
                        }
                    }
                    Op::Store {
                        v: x,
                        ord: Ordering::Plain | Ordering::TsoSplit,
                        ..
                    } if self.uses[x.0 as usize] == 1
                        && match f.op(x) {
                            Op::VToInt(_) => true,
                            Op::Cast(Cast::Trunc, y) => {
                                f.ty(x) == Ty::I32
                                    && matches!(
                                        f.op(y),
                                        Op::X87Un {
                                            op: X87UnOp::F64ToF32,
                                            ..
                                        }
                                    )
                            }
                            _ => false,
                        } =>
                    {
                        self.fold[x.0 as usize] = true;
                    }
                    Op::FSqrt { scalar: true, .. }
                    | Op::FRound { scalar: true, .. }
                    | Op::FRecip { scalar: true, .. }
                    | Op::FCvt { .. }
                    | Op::FFromInt { .. }
                    | Op::FFma { scalar: true, .. } => {
                        self.has_scalar_fp_ops = true;
                    }
                    Op::VBin(VOp::Or, a, b)
                        if self.uses[a.0 as usize] == 1 && self.uses[b.0 as usize] == 1 =>
                    {
                        let bsl_pair = match (f.op(a), f.op(b)) {
                            (Op::VBin(VOp::AndNot, m1, _), Op::VBin(VOp::And, m2, _))
                            | (Op::VBin(VOp::And, m2, _), Op::VBin(VOp::AndNot, m1, _)) => m1 == m2,
                            _ => false,
                        };
                        if bsl_pair {
                            self.fold[a.0 as usize] = true;
                            self.fold[b.0 as usize] = true;
                        }
                    }
                    _ => {}
                }
            }
            if let Some(Term::Exit { kind, state }) = &b.term {
                for (xi, &ox) in state.xmm.iter().enumerate() {
                    if let Some(xv) = ox
                        && f.op(xv) != Op::GetXmm(xi as u8)
                    {
                        self.written_xmm |= 1u16 << xi;
                    }
                }
                if !cold_trap_block[bi]
                    && let Some(fl) = state.flags
                {
                    let live = state.flags_live;
                    if live.0 != 0 {
                        self.exit_flags[fl.0 as usize] = true;
                        let zf_src = self.src(fl, Flag::Zf);
                        if live.has(Flag::Zf) {
                            self.hot_direct_flag[zf_src.0 as usize] = true;
                        }
                        self.mark_flag_results(fl, live);
                    }
                }
                if matches!(
                    kind,
                    ExitKind::Direct { .. }
                        | ExitKind::CallDirect { .. }
                        | ExitKind::CallIndirect { .. }
                        | ExitKind::RepString { .. }
                ) {
                    self.has_stub_exits = true;
                }
            }
            let mut access_after = false;
            for &v in b.insts.iter().rev() {
                match f.op(v) {
                    Op::GuestPc(_) => access_after = false,
                    op if op.is_access() || matches!(op, Op::FCheckXm { .. }) => {
                        access_after = true
                    }
                    _ => self.late_fault[v.0 as usize] = access_after,
                }
            }
        }
        // Backward flag demand across the DAG (including exits, snapshots, and Flags params).
        let nb = f.blocks.len();
        let mut br_preds: Vec<Vec<usize>> = rows(&mut ab.br_preds, nb);
        for (bi, b) in f.blocks.iter().enumerate() {
            if let Some(Term::Br(t, _)) = &b.term {
                br_preds[t.0 as usize].push(bi);
            }
        }
        for (_, snap) in &f.snapshots {
            if let Some(fl) = snap.flags {
                self.flag_demand[fl.0 as usize] = FlagSet::ALL;
            }
        }
        for (bi, b) in f.blocks.iter().enumerate().rev() {
            if let Some(Term::Exit { state, .. }) = &b.term
                && let Some(fl) = state.flags
            {
                self.flag_demand[fl.0 as usize] =
                    self.flag_demand[fl.0 as usize].union(state.flags_live);
            }
            for &v in b.insts.iter().rev() {
                match f.op(v) {
                    Op::FlagsBits(fl) => {
                        self.flag_demand[fl.0 as usize] = FlagSet::ALL;
                    }
                    Op::Cond(fl, cc) => {
                        self.flag_demand[fl.0 as usize] =
                            self.flag_demand[fl.0 as usize].union(cc.reads());
                    }
                    Op::FlagsMerge { mask, new, old } => {
                        let d = self.flag_demand[v.0 as usize];
                        self.flag_demand[new.0 as usize] =
                            self.flag_demand[new.0 as usize].union(FlagSet(d.0 & mask.0));
                        self.flag_demand[old.0 as usize] =
                            self.flag_demand[old.0 as usize].union(FlagSet(d.0 & !mask.0));
                    }
                    Op::FlagsSel { new, old, .. } => {
                        let d = self.flag_demand[v.0 as usize];
                        self.flag_demand[new.0 as usize] =
                            self.flag_demand[new.0 as usize].union(d);
                        self.flag_demand[old.0 as usize] =
                            self.flag_demand[old.0 as usize].union(d);
                    }
                    _ => {}
                }
            }
            for (pi, &p) in b.params.iter().enumerate() {
                if f.ty(p) != Ty::Flags {
                    continue;
                }
                let d = self.flag_demand[p.0 as usize];
                for &pred in &br_preds[bi] {
                    if let Some(Term::Br(_, args)) = &f.blocks[pred].term {
                        let arg = args[pi];
                        self.flag_demand[arg.0 as usize] =
                            self.flag_demand[arg.0 as usize].union(d);
                        if d.0 != 0 {
                            let zf_src = self.src(arg, Flag::Zf);
                            self.hot_direct_flag[zf_src.0 as usize] = true;
                            self.mark_flag_results(arg, d);
                        }
                    }
                }
            }
        }
        // Only eager-store PF/AF (and eager `cfinv`) at a flags producer when EVERY
        // reachable non-cold-trap exit from its block needs that exact flags value
        // (avoids polluting dead-flag back-edges or hot paths before cold side exits).
        let mut memo: Vec<Option<bool>> = empty(&mut ab.memo);
        for (fl_idx, &start_bi) in def_block.iter().enumerate() {
            if !self.exit_flags[fl_idx] || self.late_fault[fl_idx] {
                continue;
            }
            let fl = Value(fl_idx as u32);
            memo.clear();
            memo.resize(nb, None);
            fn all_exits_need(
                f: &Func,
                cold_trap: &[bool],
                memo: &mut [Option<bool>],
                bi: usize,
                fl: Value,
            ) -> bool {
                if cold_trap[bi] {
                    return true;
                }
                if let Some(r) = memo[bi] {
                    return r;
                }
                let r = match &f.blocks[bi].term {
                    Some(Term::Exit { state, .. }) => {
                        state.flags == Some(fl)
                            && state.flags_live.has(Flag::Pf)
                            && state.flags_live.has(Flag::Af)
                            && state.flags_live.has(Flag::Cf)
                    }
                    Some(Term::Br(t, _)) => all_exits_need(f, cold_trap, memo, t.0 as usize, fl),
                    Some(Term::BrIf { then, els, .. }) => {
                        all_exits_need(f, cold_trap, memo, then.0 as usize, fl)
                            && all_exits_need(f, cold_trap, memo, els.0 as usize, fl)
                    }
                    None => false,
                };
                memo[bi] = Some(r);
                r
            }
            self.eager_flags[fl_idx] = all_exits_need(f, &cold_trap_block, &mut memo, start_bi, fl);
        }
        for (vi, &cnt) in shl_fold_uses.iter().enumerate() {
            if cnt > 0 && cnt == self.uses[vi] && self.flags_of[vi].is_none() {
                self.fold[vi] = true;
            }
        }
        // 64-bit add/sub chains only read through `trunc.i32` (i386 address
        // arithmetic: `[ebx+esi]`, `[ebx+esi+1]`) compute in W registers: the
        // low 32 bits are the same, and the truncations become free. Users
        // come after their operands, so walking backwards decides every user
        // of a value before the value itself.
        let mut low32 = filled(&mut ab.low32, n, 0u32);
        for b in f.blocks.iter().rev() {
            for &v in b.insts.iter().rev() {
                match f.op(v) {
                    Op::Cast(Cast::Trunc, a) if f.ty(v) == Ty::I32 && f.ty(a) == Ty::I64 => {
                        low32[a.0 as usize] += 1;
                    }
                    Op::Bin(BinOp::Add | BinOp::Sub, x, y)
                        if f.ty(v) == Ty::I64
                            && self.uses[v.0 as usize] > 0
                            && low32[v.0 as usize] == self.uses[v.0 as usize]
                            && self.flags_of[v.0 as usize].is_none()
                            && self.carry[v.0 as usize].is_none() =>
                    {
                        let fits = |s: Value| match f.op(s) {
                            Op::Bin(BinOp::Shl, _, k) if self.fold[s.0 as usize] => {
                                self.konst(k).is_some_and(|k| k < 32)
                            }
                            _ => true,
                        };
                        if fits(x) && fits(y) {
                            self.narrow32[v.0 as usize] = true;
                            low32[x.0 as usize] += 1;
                            low32[y.0 as usize] += 1;
                        }
                    }
                    _ => {}
                }
            }
        }
        ab.low32 = low32;
        // Wave 4B folds: Sext(Load), Madd/Msub, indexed LdReg/StReg, VMovMask zero/all-1s, Tbz.
        let can_tbz_region = f.insts.len() < 2048;
        let fl_refs = |fl: Value, x: Value| -> u32 {
            let mut cnt = 0u32;
            f.op(fl).for_each_arg(|u| {
                if u == x {
                    cnt += 1;
                }
            });
            cnt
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
        for (bi, b) in f.blocks.iter().enumerate() {
            for &v in &b.insts {
                match f.op(v) {
                    // `Sext(Load)` -> `ldrsb`/`ldrsh`/`ldrsw`/`ldapurs*`.
                    Op::Cast(Cast::Sext, a)
                        if matches!(f.ty(v), Ty::I32 | Ty::I64)
                            && matches!(f.ty(a), Ty::I8 | Ty::I16 | Ty::I32)
                            && self.uses[a.0 as usize] == 1
                            && def_block[a.0 as usize] == bi
                            && !self.x87_fp_use[a.0 as usize]
                            && let Op::Load { ord, fp: false, .. } = f.op(a)
                            && (matches!(ord, Ordering::Plain | Ordering::TsoSplit)
                                || (ord == Ordering::Tso && self.feat.lrcpc2)) =>
                    {
                        self.sext_load[a.0 as usize] = Some(sz_of(f.ty(v)));
                    }
                    // `Add(Mul(x,y), c)` / `Sub(c, Mul(x,y))` -> `madd` / `msub`.
                    Op::Bin(op @ (BinOp::Add | BinOp::Sub), a, b_arg)
                        if matches!(f.ty(v), Ty::I32 | Ty::I64)
                            && self.flags_of[v.0 as usize].is_none()
                            && self.carry[v.0 as usize].is_none()
                            && !self.narrow32[v.0 as usize]
                            && !self.fold[v.0 as usize] =>
                    {
                        let ty = f.ty(v);
                        let try_mul = |m: Value, fold: &[bool]| -> bool {
                            matches!(f.op(m), Op::Bin(BinOp::Mul, ..))
                                && f.ty(m) == ty
                                && def_block[m.0 as usize] == bi
                                && self.uses[m.0 as usize] == 1
                                && self.flags_of[m.0 as usize].is_none()
                                && !fold[m.0 as usize]
                        };
                        if op == BinOp::Add && try_mul(a, &self.fold) {
                            self.fold[a.0 as usize] = true;
                        } else if try_mul(b_arg, &self.fold) {
                            self.fold[b_arg.0 as usize] = true;
                        } else {
                            // Dead-flag `Add(a, zext(cond))` -> `cinc` (`csinc rd, ra, ra, !cc`)
                            // and `Sub(0, zext(cond))` -> `csetm` (`csinv rd, zr, zr, !cc`).
                            let try_zext_cond = |z: Value, fold: &[bool]| -> bool {
                                matches!(f.op(z), Op::Cast(Cast::Zext, c)
                                    if self.uses[c.0 as usize] == 1
                                        && matches!(f.op(c), Op::Cond(..) | Op::Icmp(..)))
                                    && def_block[z.0 as usize] == bi
                                    && self.uses[z.0 as usize] == 1
                                    && !fold[z.0 as usize]
                            };
                            if op == BinOp::Add && try_zext_cond(b_arg, &self.fold) {
                                self.fold[b_arg.0 as usize] = true;
                            } else if op == BinOp::Add && try_zext_cond(a, &self.fold) {
                                self.fold[a.0 as usize] = true;
                            } else if op == BinOp::Sub
                                && self.konst(a) == Some(0)
                                && try_zext_cond(b_arg, &self.fold)
                            {
                                self.fold[b_arg.0 as usize] = true;
                            }
                        }
                    }
                    // `And(Lshr(x, k), mask)` -> single `ubfx`, and `And`/`Or`/`Xor`
                    // with single-use constant `Shl`/`Lshr`/`Ashr`/`Rotr` -> shifted operand.
                    Op::Bin(op @ (BinOp::And | BinOp::Or | BinOp::Xor), a, b_arg)
                        if matches!(f.ty(v), Ty::I32 | Ty::I64)
                            && self.flags_of[v.0 as usize].is_none()
                            && !self.fold[v.0 as usize] =>
                    {
                        let ty = f.ty(v);
                        let bits = ty.bits();
                        let try_shift = |s: Value, fold: &[bool]| -> bool {
                            matches!(
                                f.op(s),
                                Op::Bin(
                                    BinOp::Shl | BinOp::Lshr | BinOp::Ashr | BinOp::Rotr,
                                    _,
                                    k
                                ) if self.konst(k).is_some_and(|c| c > 0 && c < bits as u64)
                            ) && f.ty(s) == ty
                                && def_block[s.0 as usize] == bi
                                && self.uses[s.0 as usize] == 1
                                && self.flags_of[s.0 as usize].is_none()
                                && !fold[s.0 as usize]
                        };
                        if op == BinOp::And
                            && let Some(mask) = self.konst(b_arg)
                            && mask > 0
                            && (mask & mask.wrapping_add(1)) == 0
                            && let Op::Bin(BinOp::Lshr, _, k) = f.op(a)
                            && f.ty(a) == ty
                            && def_block[a.0 as usize] == bi
                            && self.uses[a.0 as usize] == 1
                            && self.flags_of[a.0 as usize].is_none()
                            && !self.fold[a.0 as usize]
                            && let Some(sh) = self.konst(k)
                            && sh < bits as u64
                            && sh + mask.trailing_ones() as u64 <= bits as u64
                        {
                            self.fold[a.0 as usize] = true;
                        } else if self.konst(b_arg).is_none() && try_shift(b_arg, &self.fold) {
                            self.fold[b_arg.0 as usize] = true;
                        } else if self.konst(b_arg).is_none() && try_shift(a, &self.fold) {
                            self.fold[a.0 as usize] = true;
                        }
                    }
                    // Peel redundant `And(cnt, 31/63)` before `ShiftV` (A64 masks hardware shift count),
                    // and fold `Ashr/Lshr(Shl(x, k1), k2)` -> `sbfx`/`sbfiz`/`ubfx`/`ubfiz` and
                    // `Shl(And(x, (1<<w)-1), k)` -> `ubfiz`.
                    Op::Bin(sop @ (BinOp::Shl | BinOp::Lshr | BinOp::Ashr), lhs, cnt)
                        if matches!(f.ty(v), Ty::I32 | Ty::I64)
                            && self.flags_of[v.0 as usize].is_none()
                            && !self.fold[v.0 as usize] =>
                    {
                        let ty = f.ty(v);
                        let bits = ty.bits() as u64;
                        if let Some(k2) = self.konst(cnt) {
                            if k2 > 0
                                && k2 < bits
                                && def_block[lhs.0 as usize] == bi
                                && self.uses[lhs.0 as usize] == 1
                                && self.flags_of[lhs.0 as usize].is_none()
                                && !self.fold[lhs.0 as usize]
                                && f.ty(lhs) == ty
                            {
                                match (sop, f.op(lhs)) {
                                    (BinOp::Ashr | BinOp::Lshr, Op::Bin(BinOp::Shl, _, k1))
                                        if self.konst(k1).is_some_and(|c| c > 0 && c < bits) =>
                                    {
                                        self.fold[lhs.0 as usize] = true;
                                    }
                                    (BinOp::Shl, Op::Bin(BinOp::And, _, m))
                                        if self.konst(m).is_some_and(|mask| {
                                            mask > 0 && (mask & mask.wrapping_add(1)) == 0
                                        }) =>
                                    {
                                        self.fold[lhs.0 as usize] = true;
                                    }
                                    _ => {}
                                }
                            }
                        } else if def_block[cnt.0 as usize] == bi
                            && self.uses[cnt.0 as usize] == 1
                            && self.flags_of[cnt.0 as usize].is_none()
                            && !self.fold[cnt.0 as usize]
                            && let Op::Bin(BinOp::And, _, m) = f.op(cnt)
                            && self.konst(m) == Some(bits - 1)
                        {
                            self.fold[cnt.0 as usize] = true;
                        }
                    }
                    // `Trunc.I8(Insert(_, Cast(Zext, c: B1), 0))` (`setcc al; movzx eax, al`):
                    // fold the dead `Insert` when only its low byte is read.
                    Op::Cast(Cast::Trunc, a)
                        if f.ty(v) == Ty::I8
                            && def_block[a.0 as usize] == bi
                            && self.uses[a.0 as usize] == 1
                            && !self.fold[a.0 as usize]
                            && let Op::Insert { v: ins, lsb: 0, .. } = f.op(a)
                            && f.ty(ins) == Ty::I8 =>
                    {
                        self.fold[a.0 as usize] = true;
                    }
                    // Fold `VExtend { to - from == 1, a: VByteShift { left: false, amt: 8 } }`
                    // into a single `sshll2`/`ushll2` (AVX2 256-bit `vpmovsx`/`vpmovzx`).
                    Op::VExtend { from, to, a, .. }
                        if to == from + 1
                            && self.uses[a.0 as usize] == 1
                            && matches!(
                                f.op(a),
                                Op::VByteShift {
                                    left: false,
                                    amt: 8,
                                    ..
                                }
                            ) =>
                    {
                        self.fold[a.0 as usize] = true;
                    }
                    // Indexed `[base + idx<<s]` -> `LdReg`/`StReg`/`LdRegQ`/`StRegQ`/`LdRegS`/`LdRegD`/`StRegS`/`StRegD`.
                    Op::Load { addr, ord, .. }
                        if !f.x86
                            && (f.ty(v) == Ty::V128
                                || matches!(ord, Ordering::Plain | Ordering::TsoSplit)) =>
                    {
                        let bytes = if f.ty(v) == Ty::V128 {
                            16
                        } else {
                            f.ty(v).bits() / 8
                        };
                        let large_const = |c: u64| {
                            let s = c as i64;
                            c != 0
                                && imm12(c).is_none()
                                && !(-256..=255).contains(&s)
                                && !(c.is_multiple_of(bytes as u64) && c / bytes as u64 <= 4095)
                        };
                        if f.ty(addr) == Ty::I64
                            && self.uses[addr.0 as usize] == 1
                            && def_block[addr.0 as usize] == bi
                            && self.flags_of[addr.0 as usize].is_none()
                            && self.carry[addr.0 as usize].is_none()
                            && !self.narrow32[addr.0 as usize]
                            && !self.fold[addr.0 as usize]
                            && let Op::Bin(BinOp::Add, lhs, rhs) = f.op(addr)
                            && match (self.konst(lhs), self.konst(rhs)) {
                                (None, None) => true,
                                (Some(c), None) | (None, Some(c)) => large_const(c),
                                (Some(_), Some(_)) => false,
                            }
                            && fits_reg_idx(lhs, bytes, &self.fold)
                            && fits_reg_idx(rhs, bytes, &self.fold)
                        {
                            self.fold[addr.0 as usize] = true;
                        }
                    }
                    Op::Store {
                        addr, v: x, ord, ..
                    } if !f.x86
                        && ((f.ty(x) == Ty::V128
                            && (ord == Ordering::Plain
                                || ord == Ordering::TsoSplit
                                || !self.feat.lrcpc2))
                            || (f.ty(x) != Ty::V128
                                && matches!(ord, Ordering::Plain | Ordering::TsoSplit)
                                && (!self.fold[x.0 as usize]
                                    || matches!(f.ty(x), Ty::I32 | Ty::I64)))) =>
                    {
                        let bytes = if f.ty(x) == Ty::V128 {
                            16
                        } else {
                            f.ty(x).bits() / 8
                        };
                        let large_const = |c: u64| {
                            let s = c as i64;
                            c != 0
                                && imm12(c).is_none()
                                && !(-256..=255).contains(&s)
                                && !(c.is_multiple_of(bytes as u64) && c / bytes as u64 <= 4095)
                        };
                        if f.ty(addr) == Ty::I64
                            && self.uses[addr.0 as usize] == 1
                            && def_block[addr.0 as usize] == bi
                            && self.flags_of[addr.0 as usize].is_none()
                            && self.carry[addr.0 as usize].is_none()
                            && !self.narrow32[addr.0 as usize]
                            && !self.fold[addr.0 as usize]
                            && let Op::Bin(BinOp::Add, lhs, rhs) = f.op(addr)
                            && match (self.konst(lhs), self.konst(rhs)) {
                                (None, None) => true,
                                (Some(c), None) | (None, Some(c)) => large_const(c),
                                (Some(_), Some(_)) => false,
                            }
                            && fits_reg_idx(lhs, bytes, &self.fold)
                            && fits_reg_idx(rhs, bytes, &self.fold)
                        {
                            self.fold[addr.0 as usize] = true;
                        }
                    }
                    _ => {}
                }
            }
            if let Some(Term::BrIf { cond, then, .. }) = b.term
                && self.uses[cond.0 as usize] == 1
            {
                let hot_br = can_tbz_region
                    && !self.is_trap_exit(then)
                    && !self.is_exit_only(then)
                    && f.x87_exit(then).is_none();
                match f.op(cond) {
                    Op::Cond(fl, Cc::E | Cc::Ne) if self.uses[fl.0 as usize] == 1 => {
                        match f.op(fl) {
                            Op::Flags {
                                op: FlagOp::Logic,
                                r,
                                ..
                            } if self.uses[r.0 as usize] == fl_refs(fl, r) => {
                                if let Some((_, _, v_fold)) = self.match_vmovmask_chain(r) {
                                    for u in v_fold.into_iter().flatten() {
                                        self.fold[u.0 as usize] = true;
                                        self.flags_of[u.0 as usize] = None;
                                    }
                                    self.fold[r.0 as usize] = true;
                                    self.flags_of[r.0 as usize] = None;
                                } else if hot_br
                                    && let Op::Bin(BinOp::And, x, k) = f.op(r)
                                    && let Some(c) = self.konst(k)
                                    && c.is_power_of_two()
                                    && c.trailing_zeros() < f.ty(x).bits()
                                {
                                    self.fold[r.0 as usize] = true;
                                    self.flags_of[r.0 as usize] = None;
                                }
                            }
                            Op::Flags {
                                op: FlagOp::Add,
                                a: m,
                                b: k1,
                                r,
                            } if f.ty(m) == Ty::I32
                                && self.konst(k1) == Some(1)
                                && self.uses[r.0 as usize] == fl_refs(fl, r)
                                && self.uses[m.0 as usize] == 1 + fl_refs(fl, m)
                                && let Some((0, Some(_), v_fold)) =
                                    self.match_vmovmask_chain(m) =>
                            {
                                for u in v_fold.into_iter().flatten() {
                                    self.fold[u.0 as usize] = true;
                                    self.flags_of[u.0 as usize] = None;
                                }
                                self.fold[m.0 as usize] = true;
                                self.fold[r.0 as usize] = true;
                                self.flags_of[r.0 as usize] = None;
                            }
                            Op::Flags {
                                op: FlagOp::Sub,
                                a: m,
                                b: k,
                                r,
                            } if self.uses[r.0 as usize] == fl_refs(fl, r)
                                && self.uses[m.0 as usize] == 1 + fl_refs(fl, m)
                                && let Some((esz, hi, v_fold)) = self.match_vmovmask_chain(m)
                                && matches!(
                                    (esz, hi.is_some(), self.konst(k)),
                                    (0, false, Some(0xffff))
                                        | (2, false, Some(0xf))
                                        | (2, true, Some(0xff))
                                ) =>
                            {
                                for u in v_fold.into_iter().flatten() {
                                    self.fold[u.0 as usize] = true;
                                    self.flags_of[u.0 as usize] = None;
                                }
                                self.fold[m.0 as usize] = true;
                                self.fold[r.0 as usize] = true;
                                self.flags_of[r.0 as usize] = None;
                            }
                            _ => {}
                        }
                    }
                    Op::Icmp(IntCc::Eq | IntCc::Ne, a, b_arg) => {
                        let r = match (f.op(a), f.op(b_arg)) {
                            (_, Op::Const(0)) => Some(a),
                            (Op::Const(0), _) => Some(b_arg),
                            _ => None,
                        };
                        if let Some(r) = r
                            && self.uses[r.0 as usize] == 1
                        {
                            if let Some((_, _, v_fold)) = self.match_vmovmask_chain(r) {
                                for u in v_fold.into_iter().flatten() {
                                    self.fold[u.0 as usize] = true;
                                    self.flags_of[u.0 as usize] = None;
                                }
                                self.fold[r.0 as usize] = true;
                                self.flags_of[r.0 as usize] = None;
                            } else if hot_br
                                && let Op::Bin(BinOp::And, x, k) = f.op(r)
                                && let Some(c) = self.konst(k)
                                && c.is_power_of_two()
                                && c.trailing_zeros() < f.ty(x).bits()
                            {
                                self.fold[r.0 as usize] = true;
                                self.flags_of[r.0 as usize] = None;
                            }
                        }
                    }
                    _ => {}
                }
            }
        }
        // Zero-test `Icmp(Eq|Ne, x, 0)` used exclusively as `Term::BrIf` conditions:
        // keep unfused so `branch_cond` emits `cbz`/`cbnz` without clobbering NZCV.
        for b in &f.blocks {
            for &v in &b.insts {
                if let Op::Icmp(IntCc::Eq | IntCc::Ne, a, b_arg) = f.op(v)
                    && matches!(f.ty(a), Ty::I32 | Ty::I64)
                    && (matches!(f.op(a), Op::Const(0)) || matches!(f.op(b_arg), Op::Const(0)))
                    && self.uses[v.0 as usize] > 0
                {
                    self.br_if_only[v.0 as usize] = true;
                }
            }
        }
        for b in &f.blocks {
            for &v in &b.insts {
                f.op(v)
                    .for_each_arg(|a| self.br_if_only[a.0 as usize] = false);
            }
            match &b.term {
                Some(Term::Br(_, args)) => {
                    for &a in args {
                        self.br_if_only[a.0 as usize] = false;
                    }
                }
                Some(Term::Exit { kind, state }) => {
                    if let ExitKind::Indirect(v)
                    | ExitKind::CallIndirect { target: v, .. }
                    | ExitKind::Ret(v) = *kind
                    {
                        self.br_if_only[v.0 as usize] = false;
                    }
                    if let ExitKind::CallDirect { ret, .. } = *kind {
                        self.br_if_only[ret.0 as usize] = false;
                    }
                    if let ExitKind::CallIndirect { ret, .. } = *kind {
                        self.br_if_only[ret.0 as usize] = false;
                    }
                    for v in state
                        .gpr
                        .iter()
                        .chain(state.xmm.iter())
                        .chain(state.ymm_hi.iter())
                        .chain(state.x87.iter())
                        .flatten()
                    {
                        self.br_if_only[v.0 as usize] = false;
                    }
                    if let Some(fl) = state.flags {
                        self.br_if_only[fl.0 as usize] = false;
                    }
                }
                Some(Term::BrIf { .. }) | None => {}
            }
        }
        for jt in &f.jump_tables {
            self.br_if_only[jt.idx.0 as usize] = false;
        }
        for (_, snap) in &f.snapshots {
            for v in snap
                .gpr
                .iter()
                .chain(snap.xmm.iter())
                .chain(snap.ymm_hi.iter())
                .chain(snap.x87.iter())
                .flatten()
            {
                self.br_if_only[v.0 as usize] = false;
            }
            if let Some(fl) = snap.flags {
                self.br_if_only[fl.0 as usize] = false;
            }
        }
        // Non-AFP (`!afp`) zero-upper-lane tracking for `V128` values (and V128 block params).
        self.has_v128 = f.insts.iter().any(|i| i.ty == Ty::V128);
        if self.has_v128 {
            for (bi, b) in f.blocks.iter().enumerate() {
                for (pi, &p) in b.params.iter().enumerate() {
                    if f.ty(p) != Ty::V128 || br_preds[bi].is_empty() {
                        continue;
                    }
                    let mut all_s = true;
                    let mut all_d = true;
                    for &pred in &br_preds[bi] {
                        if let Some(Term::Br(_, args)) = &f.blocks[pred].term {
                            let a = args[pi];
                            all_s &= self.uz_s[a.0 as usize];
                            all_d &= self.uz_d[a.0 as usize];
                        } else {
                            all_s = false;
                            all_d = false;
                        }
                    }
                    self.uz_s[p.0 as usize] = all_s;
                    self.uz_d[p.0 as usize] = all_d || all_s;
                }
                for &v in &b.insts {
                    if f.ty(v) != Ty::V128 {
                        continue;
                    }
                    let (s, d) = match f.op(v) {
                        Op::VFromInt(a) => match f.ty(a) {
                            Ty::I32 => (true, true),
                            Ty::I64 => {
                                let s = self.konst(a).is_some_and(|c| c >> 32 == 0)
                                    || matches!(
                                        f.op(a),
                                        Op::Cast(Cast::Zext, x) if f.ty(x).bits() <= 32
                                    );
                                (s, true)
                            }
                            _ => (false, false),
                        },
                        Op::VZext64(a) => (self.uz_s[a.0 as usize], true),
                        Op::VBin(vop, a, b) => match vop {
                            VOp::Xor | VOp::AndNot | VOp::Sub(_) | VOp::SubSat { .. } if a == b => {
                                (true, true)
                            }
                            VOp::And => (
                                self.uz_s[a.0 as usize] || self.uz_s[b.0 as usize],
                                self.uz_d[a.0 as usize] || self.uz_d[b.0 as usize],
                            ),
                            VOp::AndNot => (self.uz_s[b.0 as usize], self.uz_d[b.0 as usize]),
                            VOp::Or | VOp::Xor => (
                                self.uz_s[a.0 as usize] && self.uz_s[b.0 as usize],
                                self.uz_d[a.0 as usize] && self.uz_d[b.0 as usize],
                            ),
                            VOp::Add(e) | VOp::Sub(e) | VOp::MulLo(e) => (
                                e <= 2 && self.uz_s[a.0 as usize] && self.uz_s[b.0 as usize],
                                self.uz_d[a.0 as usize] && self.uz_d[b.0 as usize],
                            ),
                            VOp::Shift(VShift::Lshr, _) => {
                                (self.uz_s[a.0 as usize], self.uz_d[a.0 as usize])
                            }
                            VOp::Shift(VShift::Ashr, e) => {
                                (e <= 2 && self.uz_s[a.0 as usize], self.uz_d[a.0 as usize])
                            }
                            _ => (false, false),
                        },
                        Op::VShiftImm {
                            kind: VShift::Lshr,
                            a,
                            ..
                        } => (self.uz_s[a.0 as usize], self.uz_d[a.0 as usize]),
                        Op::VShiftImm {
                            kind: VShift::Ashr,
                            esz,
                            a,
                            ..
                        } => (esz <= 2 && self.uz_s[a.0 as usize], self.uz_d[a.0 as usize]),
                        Op::VByteShift {
                            left: false,
                            a,
                            amt,
                        } => {
                            if amt >= 12 {
                                (true, true)
                            } else if amt >= 8 {
                                (self.uz_d[a.0 as usize], true)
                            } else {
                                (false, false)
                            }
                        }
                        Op::FCvtV {
                            kind: CvtV::PdToDq { .. } | CvtV::PdToPs,
                            ..
                        }
                        | Op::FCvtPsToPh { hi: None, .. } => (false, true),
                        Op::VInsLow { base, v: x, esz } => {
                            if esz == 2 {
                                (self.uz_s[base.0 as usize], self.uz_d[base.0 as usize])
                            } else {
                                (
                                    self.uz_d[base.0 as usize] && self.uz_s[x.0 as usize],
                                    self.uz_d[base.0 as usize],
                                )
                            }
                        }
                        Op::FBin {
                            scalar: true,
                            esz,
                            a,
                            ..
                        }
                        | Op::FSqrt {
                            scalar: true,
                            esz,
                            base: a,
                            ..
                        }
                        | Op::FRound {
                            scalar: true,
                            esz,
                            base: a,
                            ..
                        }
                        | Op::FCvt {
                            to: esz, base: a, ..
                        }
                        | Op::FFromInt { esz, base: a, .. }
                        | Op::FFma {
                            scalar: true,
                            esz,
                            base: a,
                            ..
                        }
                        | Op::FCmpMask {
                            scalar: true,
                            esz,
                            a,
                            ..
                        } => (esz == 2 && self.uz_s[a.0 as usize], self.uz_d[a.0 as usize]),
                        Op::FRecip {
                            scalar: true, base, ..
                        } => (self.uz_s[base.0 as usize], self.uz_d[base.0 as usize]),
                        _ => (false, false),
                    };
                    self.uz_s[v.0 as usize] = s;
                    self.uz_d[v.0 as usize] = d || s;
                }
            }
        }
        self.analyse_x87_fp_params();
        ab.cold_trap_block = cold_trap_block;
        ab.proven_false_trap = proven_false_trap;
        ab.sroot = sroot;
        ab.idom = idom;
        ab.work = work;
        ab.shl_fold_uses = shl_fold_uses;
        ab.br_preds = br_preds;
        ab.def_block = def_block;
        ab.memo = memo;
        self.ab = Some(ab);
    }

    /// x87 values that only travel (pinned homes at exits, block parameters
    /// between x87 ops) stay in SIMD&FP registers: such an `I64` parameter
    /// gets a `d` register (`lower_dag`), and so do the arguments feeding it.
    fn analyse_x87_fp_params(&mut self) {
        let f = self.f;
        if !f.x86 {
            return;
        }
        for (_, st) in &f.snapshots {
            for &x in st.x87.iter().flatten() {
                self.x87_fp_use[x.0 as usize] = true;
            }
        }
        for b in f.blocks.iter().rev() {
            match &b.term {
                Some(Term::Exit { state, .. }) => {
                    for &x in state.x87.iter().flatten() {
                        self.x87_fp_use[x.0 as usize] = true;
                    }
                }
                Some(Term::Br(t, args)) => {
                    for (&p, &a) in f.block(*t).params.iter().zip(args) {
                        if f.ty(p) == Ty::I64 && self.x87_fp_use[p.0 as usize] {
                            self.x87_fp_use[a.0 as usize] = true;
                        }
                    }
                }
                _ => {}
            }
        }
    }

    /// An `I64` block parameter held as an `f64` in a `d` register.
    fn x87_param(&self, p: Value) -> bool {
        self.f.x86 && self.f.ty(p) == Ty::I64 && self.x87_fp_use[p.0 as usize]
    }

    /// True if bits above lane 0 (`[127:32]` for `esz == 2`, `[127:64]` for `esz == 3`)
    /// of `V128` value `v` are guaranteed zero.
    fn upper_zero(&self, v: Value, esz: u8) -> bool {
        if esz == 2 {
            self.uz_s[v.0 as usize]
        } else {
            self.uz_d[v.0 as usize]
        }
    }

    /// True if `!afp` scalar op `v` (of width `esz`) may omit `InsLane0` on the hot path
    /// because its upper lanes are either dead everywhere or reconstructed in cold stubs.
    fn skip_upper_lane(&self, v: Value, esz: u8) -> bool {
        !self.feat.afp
            && (self.lane_demand[v.0 as usize] <= esz_lane(esz)
                || self.deferred_upper[v.0 as usize].is_some())
    }

    /// True when no consumer anywhere (including exits/snapshots) reads bits
    /// above lane 0 of `v` (valid on both `afp` and `!afp` after Pass A).
    fn dead_upper_lane(&self, v: Value, esz: u8) -> bool {
        self.lane_demand[v.0 as usize] <= esz_lane(esz)
    }

    /// Register holding the architectural upper lanes of `src` (reserving `PReg::v(x)` if invariant).
    pub(super) fn upper_src_reg(&mut self, src: UpperSrc) -> Reg {
        match src {
            UpperSrc::InvariantXmm(x) => {
                let home = PReg::v(x);
                let at = self.out.len();
                self.reserve_home(home, at);
                Reg::P(home)
            }
            UpperSrc::SavedLoopXmm(x) => self
                .loop_saved_scalar_xmm(x)
                .map(|(_, r)| r)
                .expect("SavedLoopXmm missing preheader reg"),
            UpperSrc::Value(v) => {
                self.vreg[v.0 as usize].expect("UpperSrc::Value must be lowered in Block(0)")
            }
        }
    }

    /// True if `v` had its deferred `!afp` upper lanes restored into `self.vreg[v]`
    /// upon leaving the loop via `leave_loop_to_post()`.
    pub(super) fn is_post_restored_upper(&self, v: Value) -> bool {
        !self.in_loop_active
            && self
                .loop_info
                .as_ref()
                .is_some_and(|li| li.post_restore_upper.iter().any(|&(pv, _, _)| pv == v))
    }

    /// Fresh vector register holding the architectural upper lanes of `base` (using its
    /// deferred `UpperSrc` when `base` omitted `InsLane0` on the hot path).
    fn copy_upper_base(&mut self, base: Value, esz: u8) -> Result<Reg, Error> {
        if !self.is_post_restored_upper(base)
            && let Some((b_esz, src)) = self.deferred_upper[base.0 as usize]
            && b_esz == esz
        {
            let r = self.upper_src_reg(src);
            let d = self.new_q();
            self.emit(Inst::VLogic {
                op: VLog::Orr,
                rd: d,
                rn: r,
                rm: r,
            });
            return Ok(d);
        }
        self.copy_q(base)
    }

    /// Complete a `!afp` scalar FP result `t` (lane 0 computed, upper lanes zeroed/arbitrary):
    /// skip `InsLane0` when `base` is `upper_zero` or `v`'s upper lanes are dead/deferred.
    fn insert_lane0_or_skip(
        &mut self,
        v: Value,
        base: Value,
        esz: u8,
        t: Reg,
    ) -> Result<Reg, Error> {
        if self.upper_zero(base, esz) || self.skip_upper_lane(v, esz) {
            Ok(t)
        } else {
            let d = self.copy_upper_base(base, esz)?;
            self.emit(Inst::InsLane0 { esz, rd: d, rn: t });
            Ok(d)
        }
    }

    /// Exact backward lane-demand & cold upper-lane reconstruction analysis for `!afp` hosts.
    ///
    /// Computes:
    /// 1. `lane_demand[v]`: maximum lane width of `V128` value `v` read across all instructions,
    ///    exits, and fault snapshots (`LANE_S` = 32b, `LANE_D` = 64b, `LANE_FULL` = 128b).
    /// 2. `deferred_upper[v]`: scalar ops whose upper lanes are dead on the hot path and only
    ///    directly exposed in `ExitState.xmm` of cold exits/faults/yields, rooted at an invariant
    ///    `GetXmm(x)` or a loop-carried scalar `SavedLoopXmm(x)` saved in the loop preheader.
    #[inline(never)]
    fn analyse_upper_lanes(&mut self) {
        let f = self.f;
        let n = f.insts.len();
        let nb = f.blocks.len();

        let scalar_base = |op: Op| -> Option<(u8, Value)> {
            match op {
                Op::FBin {
                    scalar: true,
                    esz,
                    a,
                    ..
                }
                | Op::FCmpMask {
                    scalar: true,
                    esz,
                    a,
                    ..
                } => Some((esz, a)),
                Op::FSqrt {
                    scalar: true,
                    esz,
                    base,
                    ..
                }
                | Op::FRound {
                    scalar: true,
                    esz,
                    base,
                    ..
                }
                | Op::FFromInt { esz, base, .. }
                | Op::FFma {
                    scalar: true,
                    esz,
                    base,
                    ..
                }
                | Op::VInsLow { base, esz, .. } => Some((esz, base)),
                Op::FRecip {
                    scalar: true, base, ..
                } => Some((2, base)),
                Op::FCvt { to, base, .. } => Some((to, base)),
                _ => None,
            }
        };

        let bytes_to_lane = |b: usize| -> u8 {
            if b == 0 {
                LANE_NONE
            } else if b <= 4 {
                LANE_S
            } else if b <= 8 {
                LANE_D
            } else {
                LANE_FULL
            }
        };

        let propagate_op = |v: Value, d: u8, demand: &mut [u8], skip_base_upper: bool| {
            let op = f.op(v);
            match op {
                Op::FBin {
                    scalar: true,
                    esz,
                    a,
                    b,
                    ..
                }
                | Op::FCmpMask {
                    scalar: true,
                    esz,
                    a,
                    b,
                    ..
                } => {
                    let e = esz_lane(esz);
                    demand[b.0 as usize] = demand[b.0 as usize].max(e);
                    let ad = if skip_base_upper { e } else { d.max(e) };
                    demand[a.0 as usize] = demand[a.0 as usize].max(ad);
                }
                Op::FSqrt {
                    scalar: true,
                    esz,
                    base,
                    src,
                }
                | Op::FRound {
                    scalar: true,
                    esz,
                    base,
                    src,
                    ..
                } => {
                    let e = esz_lane(esz);
                    demand[src.0 as usize] = demand[src.0 as usize].max(e);
                    if !skip_base_upper && d > e {
                        demand[base.0 as usize] = demand[base.0 as usize].max(d);
                    }
                }
                Op::FRecip {
                    scalar: true,
                    base,
                    src,
                    ..
                } => {
                    demand[src.0 as usize] = demand[src.0 as usize].max(LANE_S);
                    if !skip_base_upper && d > LANE_S {
                        demand[base.0 as usize] = demand[base.0 as usize].max(d);
                    }
                }
                Op::FCvt { to, base, src } => {
                    let to_e = esz_lane(to);
                    let from_e = esz_lane(5 - to);
                    demand[src.0 as usize] = demand[src.0 as usize].max(from_e);
                    if !skip_base_upper && d > to_e {
                        demand[base.0 as usize] = demand[base.0 as usize].max(d);
                    }
                }
                Op::FFromInt { esz, base, .. } => {
                    let e = esz_lane(esz);
                    if !skip_base_upper && d > e {
                        demand[base.0 as usize] = demand[base.0 as usize].max(d);
                    }
                }
                Op::FFma {
                    scalar: true,
                    esz,
                    base,
                    x,
                    y,
                    z,
                    ..
                } => {
                    let e = esz_lane(esz);
                    for u in [x, y, z] {
                        demand[u.0 as usize] = demand[u.0 as usize].max(e);
                    }
                    if !skip_base_upper && d > e {
                        demand[base.0 as usize] = demand[base.0 as usize].max(d);
                    }
                }
                Op::FToInt { esz, v: x, .. } => {
                    demand[x.0 as usize] = demand[x.0 as usize].max(esz_lane(esz));
                }
                Op::Flags {
                    op: FlagOp::FCmp { esz, .. } | FlagOp::FCmpCold { esz },
                    a,
                    b,
                    ..
                }
                | Op::FDenorm {
                    scalar: true,
                    esz,
                    a,
                    b,
                    ..
                } => {
                    let e = esz_lane(esz);
                    demand[a.0 as usize] = demand[a.0 as usize].max(e);
                    demand[b.0 as usize] = demand[b.0 as usize].max(e);
                }
                Op::FDenorm3 {
                    scalar: true,
                    esz,
                    a,
                    b,
                    c,
                    ..
                } => {
                    let e = esz_lane(esz);
                    for u in [a, b, c] {
                        demand[u.0 as usize] = demand[u.0 as usize].max(e);
                    }
                }
                Op::VToInt(a) => {
                    let e = if f.ty(v) == Ty::I32 { LANE_S } else { LANE_D };
                    demand[a.0 as usize] = demand[a.0 as usize].max(e);
                }
                Op::VZext64(a) => {
                    demand[a.0 as usize] = demand[a.0 as usize].max(d.min(LANE_D));
                }
                Op::VInsLow { base, v: x, esz } => {
                    let e = esz_lane(esz);
                    demand[x.0 as usize] = demand[x.0 as usize].max(e);
                    if !skip_base_upper && d > e {
                        demand[base.0 as usize] = demand[base.0 as usize].max(d);
                    }
                }
                Op::VBroadcast { esz, a } => {
                    if d > LANE_NONE {
                        let e = if esz <= 2 { LANE_S } else { LANE_D };
                        demand[a.0 as usize] = demand[a.0 as usize].max(e);
                    }
                }
                Op::VLaneToInt(a, lane) => {
                    let e = if lane == 0 { LANE_D } else { LANE_FULL };
                    demand[a.0 as usize] = demand[a.0 as usize].max(e);
                }
                Op::VGetLane { a, esz, lane } => {
                    let e = bytes_to_lane((lane as usize + 1) << esz);
                    demand[a.0 as usize] = demand[a.0 as usize].max(e);
                }
                Op::VShuffle { esz, a, b, sel } => {
                    if d > LANE_NONE {
                        let nlanes = (16usize >> esz) as u8;
                        let mut max_a = 0usize;
                        let mut max_b = 0usize;
                        for &s in &sel[..nlanes as usize] {
                            if s < nlanes {
                                max_a = max_a.max((s as usize + 1) << esz);
                            } else {
                                max_b = max_b.max(((s - nlanes) as usize + 1) << esz);
                            }
                        }
                        demand[a.0 as usize] = demand[a.0 as usize].max(bytes_to_lane(max_a));
                        demand[b.0 as usize] = demand[b.0 as usize].max(bytes_to_lane(max_b));
                    }
                }
                Op::VBin(VOp::Xor | VOp::AndNot | VOp::Sub(_) | VOp::SubSat { .. }, a, b)
                    if a == b => {}
                Op::VBin(VOp::And | VOp::Or | VOp::Xor | VOp::AndNot, a, b) => {
                    demand[a.0 as usize] = demand[a.0 as usize].max(d);
                    demand[b.0 as usize] = demand[b.0 as usize].max(d);
                }
                Op::VBin(VOp::UnpackLo(_), a, b) => {
                    if d > LANE_NONE {
                        demand[a.0 as usize] = demand[a.0 as usize].max(LANE_D);
                        demand[b.0 as usize] = demand[b.0 as usize].max(LANE_D);
                    }
                }
                Op::FCvtV {
                    kind: CvtV::DqToPd | CvtV::PsToPd | CvtV::PhToPsLo,
                    a,
                } => {
                    demand[a.0 as usize] = demand[a.0 as usize].max(LANE_D);
                }
                _ => {
                    op.for_each_arg(|a| {
                        if f.ty(a) == Ty::V128 {
                            demand[a.0 as usize] = LANE_FULL;
                        }
                    });
                }
            }
        };

        // Pass A: exact total demand across all instructions, exits, and fault snapshots.
        self.lane_demand.fill(LANE_NONE);
        for b in &f.blocks {
            if let Some(Term::Exit { state, .. }) = &b.term {
                for &v in state.xmm.iter().chain(state.ymm_hi.iter()).flatten() {
                    self.lane_demand[v.0 as usize] = LANE_FULL;
                }
            }
        }
        for (_, snap) in &f.snapshots {
            for &v in snap.xmm.iter().chain(snap.ymm_hi.iter()).flatten() {
                self.lane_demand[v.0 as usize] = LANE_FULL;
            }
        }
        for bi in (0..nb).rev() {
            let b = &f.blocks[bi];
            if let Some(Term::Br(t, args)) = &b.term {
                for (pi, &a) in args.iter().enumerate() {
                    if f.ty(a) == Ty::V128 {
                        let pd = self.lane_demand[f.blocks[t.0 as usize].params[pi].0 as usize];
                        self.lane_demand[a.0 as usize] = self.lane_demand[a.0 as usize].max(pd);
                    }
                }
            }
            for &v in b.insts.iter().rev() {
                let d = self.lane_demand[v.0 as usize];
                propagate_op(v, d, &mut self.lane_demand, false);
            }
        }
        if self.feat.afp {
            return;
        }

        // Forward pass: map each uniform-width scalar chain to its root `(esz, GetXmm(x))`.
        // `(0, x)` marks `Op::GetXmm(x)` itself (wildcard width).
        let mut root = filled(&mut self.upper_root, n, None);
        let mut get_xmm_val: [Option<Value>; 16] = [None; 16];
        let mut get_xmm_multi = [false; 16];
        for (bi, b) in f.blocks.iter().enumerate() {
            // Propagate `root` across `Ty::V128` block parameters when all incoming edges agree.
            for (pi, &p) in b.params.iter().enumerate() {
                if f.ty(p) != Ty::V128 {
                    continue;
                }
                let mut merged: Option<(u8, u8)> = None;
                let mut ok = false;
                for pred in 0..bi {
                    if let Some(Term::Br(t, args)) = &f.blocks[pred].term
                        && t.0 as usize == bi
                    {
                        let Some(&a) = args.get(pi) else {
                            ok = false;
                            break;
                        };
                        let Some((ae, ax)) = root[a.0 as usize] else {
                            ok = false;
                            break;
                        };
                        match merged {
                            None => {
                                merged = Some((ae, ax));
                                ok = true;
                            }
                            Some((me, mx)) if mx == ax && (me == ae || me == 0 || ae == 0) => {
                                merged = Some((me.max(ae), mx));
                            }
                            _ => {
                                ok = false;
                                break;
                            }
                        }
                    }
                }
                if ok {
                    root[p.0 as usize] = merged;
                }
            }
            for &v in &b.insts {
                match f.op(v) {
                    Op::GetXmm(x) => {
                        root[v.0 as usize] = Some((0, x));
                        if get_xmm_val[x as usize].is_some() {
                            get_xmm_multi[x as usize] = true;
                        } else {
                            get_xmm_val[x as usize] = Some(v);
                        }
                    }
                    op => {
                        if let Some((esz, base)) = scalar_base(op)
                            && !self.upper_zero(base, esz)
                            && let Some((r_esz, x)) = root[base.0 as usize]
                            && (r_esz == 0 || r_esz == esz)
                        {
                            root[v.0 as usize] = Some((esz, x));
                        }
                    }
                }
            }
        }

        // Classify guest XMMs:
        // - `invariant_xmm[x]`: never modified in any exit or fault snapshot.
        // - `has_none_exit[x]`: at least one exit/snapshot leaves `xmm[x]` unwritten (`None`).
        let mut invariant_xmm = [true; 16];
        let mut has_none_exit = [false; 16];
        let mut check_state = |st: &ExitState| {
            for x in 0..16usize {
                match st.xmm[x] {
                    None => has_none_exit[x] = true,
                    Some(v) => {
                        if f.op(v) != Op::GetXmm(x as u8) {
                            invariant_xmm[x] = false;
                        }
                    }
                }
            }
        };
        for b in &f.blocks {
            if let Some(Term::Exit { state, .. }) = &b.term {
                check_state(state);
            }
        }
        for (_, snap) in &f.snapshots {
            check_state(snap);
        }

        let is_loop = self.loop_info.is_some();
        let mut def_in_loop = filled(&mut self.upper_def_in_loop, n, false);
        let mut in_loop_pcs = empty(&mut self.upper_in_loop_pcs);
        let mut has_multi_pred_post_merge = false;
        if let Some(li) = &self.loop_info {
            let mut blk_preds = filled(&mut self.upper_blk_preds, nb, 0u32);
            for b in &f.blocks {
                if let Some(t) = &b.term {
                    for s in t.succs() {
                        blk_preds[s.0 as usize] += 1;
                    }
                }
            }
            for (bi, b) in f.blocks.iter().enumerate() {
                if li.in_loop[bi] {
                    for &p in &b.params {
                        def_in_loop[p.0 as usize] = true;
                    }
                    for &v in &b.insts {
                        def_in_loop[v.0 as usize] = true;
                        if let Op::GuestPc(pc) = f.op(v) {
                            in_loop_pcs.push(pc);
                        }
                    }
                } else if blk_preds[bi] > 1 {
                    has_multi_pred_post_merge = true;
                }
            }
            self.upper_blk_preds = blk_preds;
        }
        let mut loop_cand: [Option<u8>; 16] = [None; 16];
        if let Some(li) = &self.loop_info {
            // Identify loop-carried scalar XMMs written on back-edges exclusively via
            // uniform-width scalar ops rooted at their own `GetXmm(x)`.
            let has_budget = li.x87.is_none()
                && 6usize.saturating_sub(li.ymm_homes.len() + li.hoist_ymm_hi.len()) > 0;
            if has_budget {
                for x in 0..16u8 {
                    if invariant_xmm[x as usize] || get_xmm_multi[x as usize] {
                        continue;
                    }
                    let Some(gx) = get_xmm_val[x as usize] else {
                        continue;
                    };
                    if self.uz_s[gx.0 as usize] && self.uz_d[gx.0 as usize] {
                        continue;
                    }
                    let mut esz_opt: Option<u8> = None;
                    let mut ok = true;
                    for (bi, b) in f.blocks.iter().enumerate() {
                        if !li.is_backedge[bi] {
                            continue;
                        }
                        if let Some(Term::Exit { state, .. }) = &b.term
                            && let Some(v) = state.xmm[x as usize]
                            && f.op(v) != Op::GetXmm(x)
                        {
                            if let Some((esz, rx)) = root[v.0 as usize]
                                && esz != 0
                                && rx == x
                                && (esz_opt.is_none() || esz_opt == Some(esz))
                            {
                                esz_opt = Some(esz);
                            } else {
                                ok = false;
                                break;
                            }
                        }
                    }
                    if ok && let Some(esz) = esz_opt {
                        loop_cand[x as usize] = Some(esz);
                    }
                }
            }
        }

        // For non-loop regions, modified XMMs with a single dominating `GetXmm(x)` in
        // Block(0) and a chain of >= 2 scalar ops can defer `InsLane0` until exit/snapshot,
        // collapsing N-1 intermediate `mov + ins` pairs into a single `InsLane0` at exit.
        let mut chain_counts = [0u16; 16];
        let mut get_xmm_in_b0 = [false; 16];
        if !is_loop {
            for &v in &f.blocks[0].insts {
                if let Op::GetXmm(x) = f.op(v)
                    && self.hot_live[v.0 as usize]
                {
                    get_xmm_in_b0[x as usize] = true;
                }
            }
            for b in &f.blocks {
                for &v in &b.insts {
                    if let Some((esz, x)) = root[v.0 as usize]
                        && esz != 0
                        && !invariant_xmm[x as usize]
                        && !get_xmm_multi[x as usize]
                        && get_xmm_in_b0[x as usize]
                    {
                        chain_counts[x as usize] = chain_counts[x as usize].saturating_add(1);
                    }
                }
            }
        }
        let non_loop_defer = |x: u8| -> bool {
            !is_loop && !invariant_xmm[x as usize] && chain_counts[x as usize] >= 2
        };

        // Helper: run Pass B (`inst_demand`) given the accepted `loop_saved` set.
        // For loops, also records `post_restore[u]` for `in_loop`-defined scalar values
        // whose upper lanes are only demanded by `!in_loop` post-loop consumers (restored
        // once in `leave_loop_to_post()` so `!in_loop` ops like `cvtss2sd` never poison
        // the hot loop body's `saved_scalar_xmm` analysis).
        let mut dem = core::mem::take(&mut self.upper_dem);
        let mut post_restore = filled(&mut self.upper_post_restore, n, false);
        let run_pass_b =
            |loop_saved: &[Option<u8>; 16], dem: &mut Vec<u8>, post_restore: &mut Vec<bool>| {
                let is_eligible_root = |r: Option<(u8, u8)>| -> Option<(u8, u8)> {
                    let (esz, x) = r?;
                    if esz == 0 {
                        return None;
                    }
                    if invariant_xmm[x as usize]
                        || loop_saved[x as usize] == Some(esz)
                        || non_loop_defer(x)
                    {
                        Some((esz, x))
                    } else {
                        None
                    }
                };
                // Eligible for one-shot restoration at `leave_loop_to_post()`.
                let post_restorable_esz = |u: Value| -> Option<u8> {
                    if !is_loop || has_multi_pred_post_merge || !def_in_loop[u.0 as usize] {
                        return None;
                    }
                    match root[u.0 as usize]? {
                        (0, x) => loop_saved[x as usize],
                        (esz, x)
                            if invariant_xmm[x as usize] || loop_saved[x as usize] == Some(esz) =>
                        {
                            Some(esz)
                        }
                        _ => None,
                    }
                };
                dem.clear();
                dem.resize(n, LANE_NONE);
                post_restore.fill(false);
                // Seed non-reconstructible ExitState entries.
                for (bi, b) in f.blocks.iter().enumerate() {
                    let is_be = self.loop_info.as_ref().is_some_and(|li| li.is_backedge[bi]);
                    let blk_in_loop = self.loop_info.as_ref().is_none_or(|li| li.in_loop[bi]);
                    if let Some(Term::Exit { state, .. }) = &b.term {
                        for &v in state.ymm_hi.iter().flatten() {
                            dem[v.0 as usize] = LANE_FULL;
                        }
                        for (dst, &opt_v) in state.xmm.iter().enumerate() {
                            let Some(v) = opt_v else { continue };
                            if is_be {
                                let back_ok = match is_eligible_root(root[v.0 as usize]) {
                                    Some((esz, x))
                                        if x as usize == dst && loop_saved[dst] == Some(esz) =>
                                    {
                                        true
                                    }
                                    Some((_, x))
                                        if invariant_xmm[x as usize]
                                            && get_xmm_val[dst].is_none()
                                            && !has_none_exit[dst] =>
                                    {
                                        true
                                    }
                                    _ => false,
                                };
                                if !back_ok {
                                    dem[v.0 as usize] = LANE_FULL;
                                }
                            } else if !blk_in_loop {
                                if let Some(esz) = post_restorable_esz(v) {
                                    dem[v.0 as usize] = dem[v.0 as usize].max(esz_lane(esz));
                                    post_restore[v.0 as usize] = true;
                                } else if is_eligible_root(root[v.0 as usize]).is_none() {
                                    dem[v.0 as usize] = LANE_FULL;
                                }
                            } else if is_eligible_root(root[v.0 as usize]).is_none() {
                                dem[v.0 as usize] = LANE_FULL;
                            }
                        }
                    }
                }
                for (pc, snap) in &f.snapshots {
                    let snap_in_loop = !is_loop || in_loop_pcs.contains(pc);
                    for &v in snap.ymm_hi.iter().flatten() {
                        dem[v.0 as usize] = LANE_FULL;
                    }
                    for &v in snap.xmm.iter().flatten() {
                        if !snap_in_loop {
                            if let Some(esz) = post_restorable_esz(v) {
                                dem[v.0 as usize] = dem[v.0 as usize].max(esz_lane(esz));
                                post_restore[v.0 as usize] = true;
                            } else if is_eligible_root(root[v.0 as usize]).is_none() {
                                dem[v.0 as usize] = LANE_FULL;
                            }
                        } else if is_eligible_root(root[v.0 as usize]).is_none() {
                            dem[v.0 as usize] = LANE_FULL;
                        }
                    }
                }

                // Fixed-point backward sweep (converges in <= 2 rounds; 3 for safety).
                let rounds = if is_loop { 3 } else { 1 };
                for _ in 0..rounds {
                    if let Some(li) = &self.loop_info {
                        for (bi, b) in f.blocks.iter().enumerate() {
                            if !li.is_backedge[bi] {
                                continue;
                            }
                            if let Some(Term::Exit { state, .. }) = &b.term {
                                for (dst, &opt_v) in state.xmm.iter().enumerate() {
                                    if let Some(v) = opt_v
                                        && let Some(gd) = get_xmm_val[dst]
                                    {
                                        let gd_dem = dem[gd.0 as usize];
                                        dem[v.0 as usize] = dem[v.0 as usize].max(gd_dem);
                                    }
                                }
                            }
                        }
                    }
                    for bi in (0..nb).rev() {
                        let b = &f.blocks[bi];
                        let blk_in_loop = self.loop_info.as_ref().is_none_or(|li| li.in_loop[bi]);
                        if let Some(Term::Br(t, args)) = &b.term {
                            for (pi, &a) in args.iter().enumerate() {
                                if f.ty(a) == Ty::V128 {
                                    let pd = dem[f.blocks[t.0 as usize].params[pi].0 as usize];
                                    if !blk_in_loop
                                        && let Some(esz) = post_restorable_esz(a)
                                        && pd > esz_lane(esz)
                                    {
                                        dem[a.0 as usize] = dem[a.0 as usize].max(esz_lane(esz));
                                        post_restore[a.0 as usize] = true;
                                    } else {
                                        dem[a.0 as usize] = dem[a.0 as usize].max(pd);
                                    }
                                }
                            }
                        }
                        for &v in b.insts.iter().rev() {
                            let d = dem[v.0 as usize];
                            let skip_base = is_eligible_root(root[v.0 as usize]).is_some();
                            if !blk_in_loop {
                                // Capture cross-boundary demands onto `def_in_loop` scalar operands:
                                // cap their in-loop demand at `esz_lane(esz)` and mark for one-shot
                                // restoration in `leave_loop_to_post()`.
                                let mut saved_in = [(Value(0), 0u8); 4];
                                let mut n_saved = 0usize;
                                f.op(v).for_each_arg(|u| {
                                    if n_saved < 4
                                        && post_restorable_esz(u).is_some()
                                        && !saved_in[..n_saved].iter().any(|&(su, _)| su == u)
                                    {
                                        saved_in[n_saved] = (u, dem[u.0 as usize]);
                                        n_saved += 1;
                                    }
                                });
                                propagate_op(v, d, dem, skip_base);
                                for &(u, prev_d) in &saved_in[..n_saved] {
                                    if let Some(esz) = post_restorable_esz(u) {
                                        let lim = esz_lane(esz);
                                        if dem[u.0 as usize] > lim {
                                            post_restore[u.0 as usize] = true;
                                            dem[u.0 as usize] = prev_d.max(lim);
                                        }
                                    }
                                }
                            } else {
                                propagate_op(v, d, dem, skip_base);
                            }
                        }
                    }
                }
            };

        run_pass_b(&loop_cand, &mut dem, &mut post_restore);

        // Filter `loop_cand` to those actually scalar-only inside the loop & within NEON reg budget.
        let mut loop_saved = [None; 16];
        let mut saved_entries: Vec<(u8, u8, Reg)> = Vec::new();
        let mut changed = false;
        if let Some(li) = &self.loop_info {
            let budget = if li.x87.is_some() {
                0
            } else {
                6usize.saturating_sub(li.ymm_homes.len() + li.hoist_ymm_hi.len())
            };
            let mut count = 0usize;
            for x in 0..16u8 {
                let Some(esz) = loop_cand[x as usize] else {
                    continue;
                };
                let lim = esz_lane(esz);
                let Some(gx) = get_xmm_val[x as usize] else {
                    changed = true;
                    continue;
                };
                let mut ok = dem[gx.0 as usize] <= lim && count < budget;
                if ok {
                    for (bi, b) in f.blocks.iter().enumerate() {
                        if !li.is_backedge[bi] {
                            continue;
                        }
                        if let Some(Term::Exit { state, .. }) = &b.term
                            && let Some(v) = state.xmm[x as usize]
                            && dem[v.0 as usize] > lim
                        {
                            ok = false;
                            break;
                        }
                    }
                }
                if ok {
                    loop_saved[x as usize] = Some(esz);
                    saved_entries.push((x, esz, Reg::P(PReg::ZR)));
                    count += 1;
                } else {
                    changed = true;
                }
            }
        }
        if changed {
            run_pass_b(&loop_saved, &mut dem, &mut post_restore);
        }
        let mut post_restore_entries: Vec<(Value, u8, UpperSrc)> = Vec::new();
        if is_loop {
            for (vi, &need) in post_restore.iter().enumerate() {
                if !need || !def_in_loop[vi] {
                    continue;
                }
                let v = Value(vi as u32);
                match root[vi] {
                    Some((0, x)) if let Some(esz) = loop_saved[x as usize] => {
                        post_restore_entries.push((v, esz, UpperSrc::SavedLoopXmm(x)));
                    }
                    Some((esz, x)) if esz != 0 && dem[vi] <= esz_lane(esz) => {
                        if invariant_xmm[x as usize] {
                            post_restore_entries.push((v, esz, UpperSrc::InvariantXmm(x)));
                        } else if loop_saved[x as usize] == Some(esz) {
                            post_restore_entries.push((v, esz, UpperSrc::SavedLoopXmm(x)));
                        }
                    }
                    _ => {}
                }
            }
        }
        if let Some(li) = &mut self.loop_info {
            li.saved_scalar_xmm = saved_entries;
            li.post_restore_upper = post_restore_entries;
        }

        // Populate `deferred_upper[v]` for `loop_saved` entry `GetXmm(x)` values,
        // `Ty::V128` block params, and scalar ops whose upper lanes are dead in hot
        // instructions (`dem <= esz_lane`) yet needed in `copy_upper_base` or cold
        // exits/snapshots. On iteration 2+ of a `loop_saved` loop, `GetXmm(x)` holds
        // the back-edge scalar result with stale/zeroed upper lanes, so any scalar op
        // rooted at `GetXmm(x)` whose own result is read at wider width (`addps`,
        // `addsd`, `movups`, cross-register copy) must source its upper lanes from
        // `SavedLoopXmm(x)` rather than `copy_q(GetXmm(x))`.
        self.deferred_upper.fill(None);
        for x in 0..16u8 {
            if let Some(esz) = loop_saved[x as usize]
                && let Some(gx) = get_xmm_val[x as usize]
            {
                self.deferred_upper[gx.0 as usize] = Some((esz, UpperSrc::SavedLoopXmm(x)));
            }
        }
        for b in &f.blocks {
            for &p in &b.params {
                if f.ty(p) != Ty::V128 {
                    continue;
                }
                if let Some((r_esz, x)) = root[p.0 as usize] {
                    let eff_esz = if r_esz != 0 {
                        Some(r_esz)
                    } else {
                        loop_saved[x as usize]
                    };
                    if let Some(esz) = eff_esz
                        && self.lane_demand[p.0 as usize] > esz_lane(esz)
                        && dem[p.0 as usize] <= esz_lane(esz)
                    {
                        if r_esz != 0 && invariant_xmm[x as usize] {
                            self.deferred_upper[p.0 as usize] =
                                Some((esz, UpperSrc::InvariantXmm(x)));
                        } else if loop_saved[x as usize] == Some(esz) {
                            self.deferred_upper[p.0 as usize] =
                                Some((esz, UpperSrc::SavedLoopXmm(x)));
                        } else if r_esz != 0
                            && non_loop_defer(x)
                            && let Some(gx) = get_xmm_val[x as usize]
                        {
                            self.deferred_upper[p.0 as usize] = Some((esz, UpperSrc::Value(gx)));
                        }
                    }
                }
            }
            for &v in &b.insts {
                let Some((esz, base)) = scalar_base(f.op(v)) else {
                    continue;
                };
                if self.upper_zero(base, esz) || self.lane_demand[v.0 as usize] <= esz_lane(esz) {
                    continue;
                }
                if dem[v.0 as usize] <= esz_lane(esz)
                    && let Some((r_esz, x)) = root[v.0 as usize]
                    && r_esz == esz
                {
                    if invariant_xmm[x as usize] {
                        self.deferred_upper[v.0 as usize] = Some((esz, UpperSrc::InvariantXmm(x)));
                    } else if loop_saved[x as usize] == Some(esz) {
                        self.deferred_upper[v.0 as usize] = Some((esz, UpperSrc::SavedLoopXmm(x)));
                    } else if non_loop_defer(x)
                        && let Some(gx) = get_xmm_val[x as usize]
                    {
                        self.deferred_upper[v.0 as usize] = Some((esz, UpperSrc::Value(gx)));
                    }
                }
            }
        }
        self.upper_root = root;
        self.upper_dem = dem;
        self.upper_def_in_loop = def_in_loop;
        self.upper_in_loop_pcs = in_loop_pcs;
        self.upper_post_restore = post_restore;
    }

    /// Two operands of the same binary op represent the same value (including
    /// duplicate `Trunc`/`Extract` reads of the same guest sub-register).
    pub(super) fn same_val(&self, a: Value, b: Value) -> bool {
        a == b
            || match (self.f.op(a), self.f.op(b)) {
                (Op::Cast(Cast::Trunc, x), Op::Cast(Cast::Trunc, y)) => x == y,
                (Op::Extract(x, lx), Op::Extract(y, ly)) => x == y && lx == ly,
                _ => false,
            }
    }

    /// Mark every `Op::Flags` whose result `r` may be read on the hot path
    /// (for `PF` or `AF`, respecting `FlagsMerge` masks).
    fn mark_flag_results(&mut self, fl: Value, flags: FlagSet) {
        let pf_af = FlagSet(flags.0 & (FlagSet::PF.0 | FlagSet::AF.0));
        if pf_af.0 == 0 {
            return;
        }
        let mut stack = core::mem::take(&mut self.mark_stack);
        stack.clear();
        stack.push((fl, pf_af));
        while let Some((v, need)) = stack.pop() {
            match self.f.op(v) {
                Op::FlagsMerge { mask, new, old } => {
                    let for_new = FlagSet(need.0 & mask.0);
                    let for_old = FlagSet(need.0 & !mask.0);
                    if for_new.0 != 0 {
                        stack.push((new, for_new));
                    }
                    if for_old.0 != 0 {
                        stack.push((old, for_old));
                    }
                }
                Op::FlagsSel { new, old, .. } => {
                    stack.push((new, need));
                    stack.push((old, need));
                }
                Op::Flags { .. } => {
                    self.needs_result[v.0 as usize] = true;
                }
                _ => {}
            }
        }
        self.mark_stack = stack;
    }

    /// `v` is read on the hot path or on a cold exit path (not just by fault
    /// snapshots or cold trap exits).
    pub(super) fn live(&self, v: Value) -> bool {
        self.hot_live[v.0 as usize] || self.cold_live[v.0 as usize]
    }

    pub(super) fn is_exit_only(&self, b: Block) -> bool {
        let d = self.f.block(b);
        d.insts.is_empty() && matches!(d.term, Some(Term::Exit { .. }))
    }

    pub(super) fn is_trap_exit(&self, b: Block) -> bool {
        matches!(
            self.f.block(b).term,
            Some(Term::Exit {
                kind: ExitKind::Trap { .. },
                ..
            })
        )
    }

    /// A copy of the path state, in recycled buffers.
    pub(super) fn save_path_state(&mut self) -> PathState {
        let mut s = self.path_pool.pop().unwrap_or_default();
        s.vreg.clone_from(&self.vreg);
        s.zx.clone_from(&self.zx);
        s.nzcv = self.nzcv;
        s.cmp0 = self.cmp0;
        s.saved_nzcv.clone_from(&self.saved_nzcv);
        s.bits.clone_from(&self.bits);
        s.fcmp_self_eq.clone_from(&self.fcmp_self_eq);
        s.stored.clone_from(&self.stored);
        s.cur_sp = self.cur_sp;
        s.aligned16.clone_from(&self.aligned16);
        s.aligned16_keys.clone_from(&self.aligned16_keys);
        s.aligned32.clone_from(&self.aligned32);
        s.aligned32_keys.clone_from(&self.aligned32_keys);
        s.proven_safe_32.clone_from(&self.proven_safe_32);
        s.x87_dreg.clone_from(&self.x87_dreg);
        s.fp_status = self.fp_status;
        s
    }

    pub(super) fn restore_path_state(&mut self, s: &PathState) {
        self.vreg.clone_from(&s.vreg);
        self.zx.clone_from(&s.zx);
        self.nzcv = s.nzcv;
        self.cmp0 = s.cmp0;
        self.saved_nzcv.clone_from(&s.saved_nzcv);
        self.bits.clone_from(&s.bits);
        self.fcmp_self_eq.clone_from(&s.fcmp_self_eq);
        self.stored.clone_from(&s.stored);
        self.cur_sp = s.cur_sp;
        self.aligned16.clone_from(&s.aligned16);
        self.aligned16_keys.clone_from(&s.aligned16_keys);
        self.aligned32.clone_from(&s.aligned32);
        self.aligned32_keys.clone_from(&s.aligned32_keys);
        self.proven_safe_32.clone_from(&s.proven_safe_32);
        self.x87_dreg.clone_from(&s.x87_dreg);
        self.fp_status = s.fp_status;
    }

    /// [`Lower::restore_path_state`] from a state nobody needs again: moves
    /// it back and recycles the buffers.
    pub(super) fn restore_saved_path_state(&mut self, mut s: PathState) {
        core::mem::swap(&mut self.vreg, &mut s.vreg);
        core::mem::swap(&mut self.zx, &mut s.zx);
        self.nzcv = s.nzcv;
        self.cmp0 = s.cmp0;
        core::mem::swap(&mut self.saved_nzcv, &mut s.saved_nzcv);
        core::mem::swap(&mut self.bits, &mut s.bits);
        core::mem::swap(&mut self.fcmp_self_eq, &mut s.fcmp_self_eq);
        core::mem::swap(&mut self.stored, &mut s.stored);
        self.cur_sp = s.cur_sp;
        core::mem::swap(&mut self.aligned16, &mut s.aligned16);
        core::mem::swap(&mut self.aligned16_keys, &mut s.aligned16_keys);
        core::mem::swap(&mut self.aligned32, &mut s.aligned32);
        core::mem::swap(&mut self.aligned32_keys, &mut s.aligned32_keys);
        core::mem::swap(&mut self.proven_safe_32, &mut s.proven_safe_32);
        core::mem::swap(&mut self.x87_dreg, &mut s.x87_dreg);
        self.fp_status = s.fp_status;
        self.path_pool.push(s);
    }

    /// True iff `b` is a short cold `Term::Exit` block whose body instructions
    /// do not touch FP/x87 environment state, so it can be safely sunk
    /// out-of-line into `TrapBegin..TrapEnd` in `lower_dag` (nested `TrapBegin`
    /// and `FaultBegin` regions from `TsoChecked` loads/stores are handled by
    /// `ra.rs`'s LIFO stub stack).
    fn can_sink_cold_exit_block(&self, b: Block) -> bool {
        let blk = self.f.block(b);
        if blk.insts.len() > 16 || !blk.params.is_empty() {
            return false;
        }
        let Some(Term::Exit { kind, .. }) = blk.term else {
            return false;
        };
        // Only sink genuinely cold call/trap exits (e.g. JIT GC safepoints and
        // exception-throw calls skipped by a forward branch), leaving symmetric
        // `Ret`/`Direct` diamond arms inline.
        if !matches!(kind, ExitKind::CallDirect { .. } | ExitKind::Trap { .. }) {
            return false;
        }
        if self
            .loop_info
            .as_ref()
            .and_then(|li| li.counted.as_ref())
            .is_some_and(|c| c.exit_bi == b.0 as usize)
        {
            return false;
        }
        blk.insts.iter().all(|&v| match self.f.op(v) {
            Op::Const(_)
            | Op::GuestPc(_)
            | Op::GetReg(_)
            | Op::GetFlags
            | Op::GetDf
            | Op::GetEflagsSys
            | Op::SyncSp(_)
            | Op::Bin(..)
            | Op::Un(..)
            | Op::Cast(..)
            | Op::Extract(..)
            | Op::Extr { .. }
            | Op::Insert { .. }
            | Op::Icmp(..)
            | Op::Select(..)
            | Op::Flags { .. }
            | Op::FlagsMerge { .. }
            | Op::FlagsSel { .. }
            | Op::Cond(..)
            | Op::FlagsBits(_) => true,
            Op::Load { fp: false, .. } => self.f.ty(v).is_int(),
            Op::Store {
                v: val, fp: false, ..
            } => self.f.ty(val).is_int(),
            _ => false,
        })
    }

    /// Lower a cold `els == bi + 1` single-predecessor `Term::Exit` arm (such as
    /// a JIT GC safepoint or exception-throw call skipped by a forward branch to
    /// `then == bi + 2`) out-of-line into `TrapBegin..TrapEnd`, letting the hot
    /// `then` continuation fall through with zero taken branch.
    fn lower_cold_els_exit(
        &mut self,
        bi: usize,
        cond: Value,
        then: Block,
        els: Block,
        then_preds: u32,
        block_labels: &[Label],
    ) -> Result<(usize, bool), Error> {
        let l_cold = block_labels[els.0 as usize];
        self.branch_unless_cold(cond, l_cold)?;
        let saved = (
            self.undo_begin(),
            self.x87_fp,
            self.in_loop_active,
            self.fp_status,
            self.const_zero_flags,
        );
        let prev_direct = self.direct_stubs.len();
        self.out.push(MInst::TrapBegin);
        self.out.push(MInst::Label(l_cold));
        self.block_body(els)?;
        self.terminate(els)?;
        self.out.push(MInst::TrapEnd);
        if self.f.block(els).insts.is_empty() && self.direct_stubs.len() == prev_direct + 1 {
            let (stub, site, target, plain_direct) = self.direct_stubs[prev_direct];
            if plain_direct {
                self.cold_direct_side_exits
                    .push((l_cold, site, stub, target));
            }
        }
        self.undo_restore(saved.0);
        self.x87_fp = saved.1;
        self.in_loop_active = saved.2;
        self.fp_status = saved.3;
        self.const_zero_flags = saved.4;
        if then.0 as usize == bi + 2 && then_preds == 1 {
            Ok((then.0 as usize, true))
        } else {
            if then_preds > 1 && self.in_loop_active && !self.is_in_loop(then.0 as usize) {
                self.leave_loop_to_post(then.0 as usize)?;
            } else if !(self.in_loop_active && self.loop_x87_env().is_some())
                && self.region_x87.is_none()
            {
                self.leave_x87_fp();
            }
            self.save_live_nzcv();
            self.out.push(MInst::Edge {
                to: then.0,
                start: 0,
                len: 0,
            });
            if then.0 as usize != bi + 2 {
                self.emit(Inst::B(block_labels[then.0 as usize]));
            }
            Ok((bi + 2, false))
        }
    }

    /// Lower a Tier-0 inline side exit (`then == bi+1`, `els == bi+2`, `then` is exit-only).
    /// Returns the next block index and whether that block continues inline (no `BlockBegin`).
    fn lower_inline_side_exit(
        &mut self,
        cond: Value,
        then: Block,
        els: Block,
        block_labels: &[Label],
    ) -> Result<(usize, bool), Error> {
        if self.is_loop_backedge(then) || self.is_counted_latch(cond, then, els) {
            return self.lower_loop_backedge_brif(cond, then, els, block_labels);
        }
        // Trap exits and exits that write cached x87 state back are cold: out of
        // line, so the fallthrough runs straight on.
        let trap_exit = self.is_trap_exit(then);
        let x87_exit = self.f.x87_exit(then).is_some();
        if trap_exit || x87_exit {
            if trap_exit && self.is_proven_false_trap(cond) {
                return Ok((els.0 as usize, true));
            }
            self.branch_if_cold(cond, block_labels[then.0 as usize])?;
            let saved = (self.undo_begin(), self.x87_fp, self.in_loop_active);
            self.out.push(MInst::TrapBegin);
            self.out.push(MInst::Label(block_labels[then.0 as usize]));
            self.terminate(then)?;
            self.out.push(MInst::TrapEnd);
            self.undo_restore(saved.0);
            self.x87_fp = saved.1;
            self.in_loop_active = saved.2;
            self.note_not_taken_aligned16(cond);
            Ok((els.0 as usize, true))
        } else if !self.is_loop_backedge(els)
            && self.try_shared_exit(
                cond,
                then,
                els,
                block_labels[then.0 as usize],
                block_labels[els.0 as usize],
            )?
        {
            Ok((els.0 as usize + 1, false))
        } else if matches!(
            self.f.block(then).term,
            Some(Term::Exit {
                kind: ExitKind::Direct { backedge: true, .. },
                ..
            })
        ) {
            // Hot back-edge exit (when compiled without in-region loops): keep inline
            // so the hot loop iteration falls through without jumping to cold code.
            self.branch_unless(cond, block_labels[els.0 as usize])?;
            let saved = (self.undo_begin(), self.x87_fp, self.in_loop_active);
            self.out.push(MInst::SideExitBegin);
            self.out.push(MInst::Label(block_labels[then.0 as usize]));
            self.terminate(then)?;
            self.out.push(MInst::SideExitEnd);
            self.undo_restore(saved.0);
            self.x87_fp = saved.1;
            self.in_loop_active = saved.2;
            Ok((els.0 as usize, true))
        } else {
            // Early side-exit out of the trace (`then` exits the region while `els`
            // continues straight on): drain `then` out of line into `traps` (cold slab)
            // so the straight-line continuation `els` falls through with zero jump-over
            // branch and compact hot I-cache.
            let l_side = block_labels[then.0 as usize];
            self.branch_if_cold(cond, l_side)?;
            let saved = (self.undo_begin(), self.x87_fp, self.in_loop_active);
            let prev_direct = self.direct_stubs.len();
            self.out.push(MInst::TrapBegin);
            self.out.push(MInst::Label(l_side));
            self.terminate(then)?;
            self.out.push(MInst::TrapEnd);
            if self.direct_stubs.len() == prev_direct + 1 {
                let (stub, site, target, plain_direct) = self.direct_stubs[prev_direct];
                if plain_direct {
                    self.cold_direct_side_exits
                        .push((l_side, site, stub, target));
                }
            }
            self.undo_restore(saved.0);
            self.x87_fp = saved.1;
            self.in_loop_active = saved.2;
            Ok((els.0 as usize, true))
        }
    }

    #[inline(never)]
    fn lower_single_trace(&mut self, block_labels: &[Label], preds: &[u32]) -> Result<(), Error> {
        let f = self.f;
        let mut bi = 0;
        let mut keep_nzcv = false;
        let mut max_loop_out = self.out.len();
        self.enter_region_x87();
        while bi < f.blocks.len() {
            if bi > 0 {
                self.out.push(MInst::Label(block_labels[bi]));
                if !(keep_nzcv && preds[bi] == 1) {
                    self.save_live_nzcv();
                    self.nzcv = None;
                    self.cmp0 = None;
                    self.bits.clear();
                    self.fcmp_self_eq.clear();
                    self.aligned16.fill(false);
                    self.aligned16_keys.clear();
                    self.aligned32.fill(false);
                    self.aligned32_keys.clear();
                    self.proven_safe_32.fill(false);
                    if self.is_in_loop(bi) {
                        self.restore_preheader_align_keys();
                    }
                }
                if self.in_loop_active && !self.is_in_loop(bi) {
                    self.leave_loop_to_post(bi)?;
                }
            }
            keep_nzcv = false;
            self.block_body(Block(bi as u32))?;
            match &f.blocks[bi].term {
                Some(Term::Br(t, args)) => {
                    if !args.is_empty() {
                        return Err(unsupported("block arguments"));
                    }
                    if self.in_loop_active && !self.is_in_loop(t.0 as usize) {
                        self.leave_loop_to_post(t.0 as usize)?;
                    } else if !(self.in_loop_active && self.loop_x87_env().is_some())
                        && self.region_x87.is_none()
                    {
                        self.leave_x87_fp();
                    }
                    if t.0 as usize != bi + 1 {
                        self.emit(Inst::B(block_labels[t.0 as usize]));
                    }
                    if self.is_in_loop(bi) {
                        max_loop_out = max_loop_out.max(self.out.len());
                    }
                    // A fallthrough into a single-predecessor block (a `jmp` inside the
                    // region, same loop membership) keeps NZCV and the other path facts,
                    // like a `BrIf` continuation: `adc; jmp L; L: mov [m], r; exit`
                    // reuses ADCS's NZCV instead of rebuilding all four flags.
                    keep_nzcv =
                        t.0 as usize == bi + 1 && self.is_in_loop(bi) == self.is_in_loop(bi + 1);
                    bi += 1;
                }
                Some(Term::BrIf { cond, then, els }) => {
                    let (next, cont) =
                        self.lower_inline_side_exit(*cond, *then, *els, block_labels)?;
                    if self.is_in_loop(bi) {
                        max_loop_out = max_loop_out.max(self.out.len());
                    }
                    keep_nzcv = cont;
                    bi = next;
                }
                Some(Term::Exit { .. }) => {
                    if self.is_loop_backedge(Block(bi as u32)) {
                        self.lower_loop_backedge(Block(bi as u32))?;
                    } else {
                        self.terminate(Block(bi as u32))?;
                    }
                    if self.is_in_loop(bi) {
                        max_loop_out = max_loop_out.max(self.out.len());
                    }
                    bi += 1;
                }
                None => return Err(Error::Internal(format!("b{bi} has no terminator"))),
            }
        }
        self.finalize_loop_reservations(max_loop_out);
        Ok(())
    }

    #[inline(never)]
    fn lower_dag(
        &mut self,
        block_labels: &[Label],
        preds: &[u32],
        preds_list: &[Vec<usize>],
    ) -> Result<(), Error> {
        let f = self.f;
        let nb = f.blocks.len();
        let n = f.insts.len();
        let mut idom = core::mem::take(&mut self.dag_idom);
        compute_idom_into(preds_list, &mut idom);

        // Pre-allocate virtual registers for all non-Flags block parameters so
        // predecessor `Term::Br` edges can bind them before visiting the merge block.
        let mut param_vreg = filled(&mut self.dag_param_vreg, n, None);
        for b in &f.blocks {
            for &p in &b.params {
                match f.ty(p) {
                    Ty::Flags => {}
                    Ty::V128 => param_vreg[p.0 as usize] = Some(self.new_q()),
                    _ if self.x87_param(p) => param_vreg[p.0 as usize] = Some(self.new_q()),
                    _ => param_vreg[p.0 as usize] = Some(self.new_v()),
                }
            }
        }

        let mut block_out = core::mem::take(&mut self.dag_block_out);
        for ps in block_out.drain(..).flatten() {
            self.path_pool.push(ps);
        }
        block_out.resize_with(nb, || None);
        let mut bi = 0;
        let mut inline_cont = false;
        let mut max_loop_out = self.out.len();
        self.enter_region_x87();
        while bi < nb {
            self.const_zero_flags = None;
            if bi > 0 {
                if inline_cont {
                    self.out.push(MInst::Label(block_labels[bi]));
                    if self.in_loop_active && !self.is_in_loop(bi) {
                        self.leave_loop_to_post(bi)?;
                    }
                } else {
                    self.out.push(MInst::BlockBegin(bi as u32));
                    self.out.push(MInst::Label(block_labels[bi]));
                    let entering_loop = self.is_in_loop(bi);
                    self.x87_fp = if entering_loop {
                        self.loop_x87_env()
                    } else {
                        self.region_x87
                    };
                    if preds_list[bi].len() == 1 {
                        let p = preds_list[bi][0];
                        let st = block_out[p].as_ref().ok_or_else(|| {
                            Error::Internal(format!("b{bi}: predecessor b{p} not lowered"))
                        })?;
                        self.restore_path_state(st);
                        if !entering_loop && self.is_in_loop(p) {
                            // Crossed from `in_loop` to `!in_loop` via a direct `Fork` edge
                            // (`Term::Br` already called `leave_loop_to_post` on its edge).
                            if matches!(f.blocks[p].term, Some(Term::BrIf { .. })) {
                                self.x87_fp = self.loop_x87_env();
                                self.in_loop_active = true;
                                if !self.is_trap_exit(Block(bi as u32)) {
                                    self.leave_loop_to_post(bi)?;
                                }
                            } else {
                                self.in_loop_active = false;
                            }
                        } else {
                            self.in_loop_active = entering_loop;
                        }
                    } else {
                        let dom = idom[bi];
                        let dom_st = block_out[dom].as_ref().ok_or_else(|| {
                            Error::Internal(format!("b{bi}: idom b{dom} not lowered"))
                        })?;
                        self.restore_path_state(dom_st);
                        self.in_loop_active = entering_loop;
                        // Reconcile hardware SP state across all predecessors (I2): keep
                        // only when every predecessor agrees on a dominating `SpState`.
                        let first_sp = block_out[preds_list[bi][0]].as_ref().and_then(|s| s.cur_sp);
                        let sp_ok = first_sp.is_some_and(|sp| {
                            let dom_ok = match sp {
                                SpState::Entry => true,
                                SpState::Val(base, _) => self.vreg[base.0 as usize].is_some(),
                            };
                            dom_ok
                                && preds_list[bi][1..].iter().all(|&p| {
                                    block_out[p].as_ref().and_then(|s| s.cur_sp) == Some(sp)
                                })
                        });
                        self.cur_sp = if sp_ok { first_sp } else { None };
                        // Reconcile hardware NZCV across predecessors if no Flags param.
                        let first_nzcv = block_out[preds_list[bi][0]].as_ref().and_then(|s| s.nzcv);
                        let nzcv_ok = first_nzcv.is_some_and(|nf| {
                            preds_list[bi][1..]
                                .iter()
                                .all(|&p| block_out[p].as_ref().and_then(|s| s.nzcv) == Some(nf))
                        });
                        self.nzcv = if nzcv_ok { first_nzcv } else { None };
                        self.cmp0 = None;
                        self.stored.fill(false);
                    }
                    if entering_loop {
                        self.restore_preheader_align_keys();
                    }
                    // Bind block parameters at block entry.
                    for &p in &f.blocks[bi].params {
                        if f.ty(p) == Ty::Flags {
                            self.nzcv = Some((p, Form::Add));
                        } else if let Some(r) = param_vreg[p.0 as usize] {
                            if self.x87_param(p) {
                                self.vreg[p.0 as usize] = None;
                                self.x87_dreg[p.0 as usize] = Some(r);
                            } else {
                                self.set(p, r, f.ty(p) == Ty::I64);
                            }
                        }
                    }
                }
            }
            inline_cont = false;
            self.block_body(Block(bi as u32))?;
            match &f.blocks[bi].term {
                Some(Term::Br(t, args)) => {
                    if self.in_loop_active && !self.is_in_loop(t.0 as usize) {
                        self.leave_loop_to_post(t.0 as usize)?;
                    } else if !(self.in_loop_active && self.loop_x87_env().is_some())
                        && self.region_x87.is_none()
                    {
                        self.leave_x87_fp();
                    }
                    let params = &f.block(*t).params;
                    let edge_start = self.edge_moves.len() as u32;
                    let mut fl_edge: Option<(Value, Value)> = None;
                    // Materialise all non-flags args BEFORE setting flags so deferred
                    // `Cond`/`Icmp` materialisation cannot clobber NZCV.
                    for (&p, &a) in params.iter().zip(args.iter()) {
                        if f.ty(p) == Ty::Flags {
                            fl_edge = Some((p, a));
                        } else if let Some(Reg::V(pv)) = param_vreg[p.0 as usize] {
                            let ra = if self.x87_param(p) {
                                self.val_d(a)?
                            } else {
                                self.val(a)?
                            };
                            self.edge_moves.push((pv, ra));
                        }
                    }
                    let edge_len = (self.edge_moves.len() as u32 - edge_start) as u16;
                    if let Some((p_fl, arg_fl)) = fl_edge {
                        let demand = self.flag_demand[p_fl.0 as usize];
                        self.flags_edge_for_demand(arg_fl, demand)?;
                    }
                    block_out[bi] = Some(self.save_path_state());
                    self.out.push(MInst::Edge {
                        to: t.0,
                        start: edge_start,
                        len: edge_len,
                    });
                    if t.0 as usize != bi + 1 {
                        self.emit(Inst::B(block_labels[t.0 as usize]));
                    }
                    if self.is_in_loop(bi) {
                        max_loop_out = max_loop_out.max(self.out.len());
                    }
                    bi += 1;
                }
                Some(Term::BrIf { cond, then, els }) => {
                    let is_inline = (then.0 as usize == bi + 1
                        && els.0 as usize == bi + 2
                        && self.is_exit_only(*then)
                        && preds[then.0 as usize] == 1
                        && preds[els.0 as usize] == 1
                        && f.blocks[els.0 as usize].params.is_empty())
                        || self.is_counted_latch(*cond, *then, *els);
                    let is_cold_els = !is_inline
                        && els.0 as usize == bi + 1
                        && preds[els.0 as usize] == 1
                        && f.blocks[then.0 as usize].params.is_empty()
                        && !self.is_loop_backedge(*els)
                        && !self.is_loop_backedge(*then)
                        && !matches!(
                            f.blocks[then.0 as usize].term,
                            Some(Term::Exit {
                                kind: ExitKind::CallDirect { .. } | ExitKind::Trap { .. },
                                ..
                            })
                        )
                        && (!self.in_loop_active
                            || self.loop_info.as_ref().is_none_or(|li| {
                                li.post_restore_upper.is_empty()
                                    && li.post_unwritten_ymm.is_empty()
                                    && li.post_unwritten_ymm_zero == 0
                            }))
                        && self.can_sink_cold_exit_block(*els);
                    if is_inline {
                        let (next, cont) =
                            self.lower_inline_side_exit(*cond, *then, *els, block_labels)?;
                        block_out[bi] = Some(self.save_path_state());
                        if self.is_in_loop(bi) {
                            max_loop_out = max_loop_out.max(self.out.len());
                        }
                        inline_cont = cont;
                        bi = next;
                    } else if is_cold_els {
                        let (next, cont) = self.lower_cold_els_exit(
                            bi,
                            *cond,
                            *then,
                            *els,
                            preds[then.0 as usize],
                            block_labels,
                        )?;
                        block_out[bi] = Some(self.save_path_state());
                        if self.is_in_loop(bi) {
                            max_loop_out = max_loop_out.max(self.out.len());
                        }
                        inline_cont = cont;
                        bi = next;
                    } else {
                        if !(self.in_loop_active && self.loop_x87_env().is_some())
                            && self.region_x87.is_none()
                        {
                            self.leave_x87_fp();
                        }
                        self.save_live_nzcv();
                        if els.0 as usize == bi + 1 {
                            self.branch_if(*cond, block_labels[then.0 as usize])?;
                        } else if then.0 as usize == bi + 1 {
                            self.branch_unless(*cond, block_labels[els.0 as usize])?;
                        } else {
                            self.branch_if(*cond, block_labels[then.0 as usize])?;
                            self.emit(Inst::B(block_labels[els.0 as usize]));
                        }
                        block_out[bi] = Some(self.save_path_state());
                        self.out.push(MInst::Fork {
                            targets: [then.0, els.0],
                        });
                        if self.is_in_loop(bi) {
                            max_loop_out = max_loop_out.max(self.out.len());
                        }
                        bi += 1;
                    }
                }
                Some(Term::Exit { .. }) => {
                    if self.is_loop_backedge(Block(bi as u32)) {
                        self.lower_loop_backedge(Block(bi as u32))?;
                    } else {
                        self.terminate(Block(bi as u32))?;
                    }
                    if self.is_in_loop(bi) {
                        max_loop_out = max_loop_out.max(self.out.len());
                    }
                    bi += 1;
                }
                None => return Err(Error::Internal(format!("b{bi} has no terminator"))),
            }
        }
        self.finalize_loop_reservations(max_loop_out);
        self.dag_idom = idom;
        self.dag_param_vreg = param_vreg;
        self.dag_block_out = block_out;
        Ok(())
    }

    /// When a `BrIf` ends in two exit-only blocks with the same guest state,
    /// hoist PF/AF, compatible NZCV conversions (`axflag`/`cfinv`), and register
    /// write-back (`SP` + `ParMove`) once before the branch.
    fn try_shared_exit(
        &mut self,
        cond: Value,
        then: Block,
        els: Block,
        then_label: Label,
        els_label: Label,
    ) -> Result<bool, Error> {
        if !self.is_exit_only(els)
            || self.vreg[cond.0 as usize].is_some()
            || self.f.x87_exit(then).is_some()
            || self.f.x87_exit(els).is_some()
        {
            return Ok(false);
        }
        let f = self.f;
        let (
            Some(Term::Exit {
                kind: k_then,
                state: s_then,
            }),
            Some(Term::Exit {
                kind: k_els,
                state: s_els,
            }),
        ) = (&f.block(then).term, &f.block(els).term)
        else {
            return Ok(false);
        };
        let (k_then, k_els) = (*k_then, *k_els);
        if s_then.gpr != s_els.gpr
            || s_then.xmm != s_els.xmm
            || s_then.ymm_hi != s_els.ymm_hi
            || s_then.flags != s_els.flags
            || s_then.x87 != s_els.x87
            || !matches!(k_then, ExitKind::Direct { .. } | ExitKind::Trap { .. })
            || !matches!(k_els, ExitKind::Direct { .. } | ExitKind::Trap { .. })
        {
            return Ok(false);
        }
        let flags_live = s_then.flags_live.union(s_els.flags_live);
        // Both exits have dead flags: share write-back directly with zero flag fixup!
        if s_then.flags.is_none() || flags_live.0 == 0 {
            self.leave_x87_fp();
            let arm_cc = self.cond_of(cond)?;
            self.write_back_regs(s_then, None, None)?;
            self.emit(Inst::Bcond(arm_cc.invert(), els_label));
            self.out.push(MInst::Label(then_label));
            self.exit_tail(k_then)?;
            self.out.push(MInst::Label(els_label));
            self.exit_tail(k_els)?;
            return Ok(true);
        }
        let Op::Cond(fl, cc) = self.f.op(cond) else {
            return Ok(false);
        };
        if s_then.flags != Some(fl) {
            return Ok(false);
        }
        // Allow direct producers OR `inc`/`dec` (`FlagsMerge(ALL-CF, new, _)`) when `CF` is dead.
        let eff_fl = if self.direct(fl) {
            fl
        } else if let Op::FlagsMerge { mask, new, .. } = self.f.op(fl)
            && !flags_live.has(Flag::Cf)
            && !cc.reads().has(Flag::Cf)
            && (flags_live.0 & !mask.0) == 0
            && self.direct(new)
        {
            new
        } else {
            return Ok(false);
        };
        let is_fcmp = matches!(
            self.f.op(eff_fl),
            Op::Flags {
                op: FlagOp::FCmp { .. } | FlagOp::FCmpCold { .. },
                ..
            }
        );
        // Non-float JP/JNP tests parity in NZCV and clobbers `fl`.
        if matches!(cc, Cc::P | Cc::Np) && !is_fcmp {
            return Ok(false);
        }
        self.leave_x87_fp();
        // Materialise PF/AF and prepare NZCV before ParMove writes guest homes.
        if !matches!(self.f.op(eff_fl), Op::GetFlags | Op::Param(..)) {
            self.flags_pf_af_for_demand(eff_fl, flags_live)?;
        }
        let mut form = self.ensure_nzcv(eff_fl)?;
        if form == Form::Fcmp && !matches!(cc, Cc::P | Cc::Np) {
            form = self.fcmp_axflag(eff_fl)?;
        }
        if form == Form::Sub && !matches!(cc, Cc::Be | Cc::A) && flags_live.has(Flag::Cf) {
            self.emit(Inst::Cfinv);
            form = Form::Add;
            self.nzcv = Some((eff_fl, form));
        }
        let arm_cc = self.cond_flags(eff_fl, cc)?;
        // `cond_flags` may have inverted C (Form::Add -> Form::Sub for Be/A).
        let final_form = self.held(eff_fl).unwrap_or(form);
        self.write_back_regs(s_then, None, None)?;
        self.emit(Inst::Bcond(arm_cc.invert(), els_label));
        let need_cf = flags_live.has(Flag::Cf);
        let finish_nzcv = |l: &mut Self| match final_form {
            Form::Add => {}
            Form::Sub => {
                if need_cf {
                    l.emit(Inst::Cfinv);
                }
            }
            Form::Fcmp => {
                l.emit_fcmp_axflag_seq();
                if need_cf {
                    l.emit(Inst::Cfinv);
                }
            }
        };
        self.out.push(MInst::Label(then_label));
        finish_nzcv(self);
        self.exit_tail(k_then)?;
        self.out.push(MInst::Label(els_label));
        finish_nzcv(self);
        self.exit_tail(k_els)?;
        Ok(true)
    }

    fn block_body(&mut self, b: Block) -> Result<(), Error> {
        let insts = &self.f.block(b).insts;
        for idx in 0..insts.len() {
            self.inst(insts[idx], &insts[idx + 1..])?;
        }
        Ok(())
    }

    pub(super) fn terminate(&mut self, b: Block) -> Result<(), Error> {
        let f = self.f;
        match &f.block(b).term {
            Some(Term::Exit { kind, state }) => self.exit(b, *kind, state, f.x87_exit(b)),
            _ => Err(Error::Internal(format!("{b} is not an exit"))),
        }
    }

    /// True if `v` is a `PROOF_READONLY_PAGE` jump-table load whose sole user
    /// chain feeds `ExitKind::Indirect(target)` (zero other uses in code,
    /// architectural `ExitState`, or fault/x87 snapshots), so its load can be
    /// skipped entirely when the switch lowers to a direct jump table.
    fn is_dead_jt_load(&self, v: Value) -> bool {
        if self.f.jump_tables.is_empty() {
            return false;
        }
        self.f.jump_tables.iter().any(|jt| {
            if jt.load != v {
                return false;
            }
            let Some(Term::Exit {
                kind: ExitKind::Indirect(target),
                ..
            }) = self.f.block(jt.block).term
            else {
                return false;
            };
            if self.uses[target.0 as usize] != 1 {
                return false;
            }
            if target == v {
                return true;
            }
            let mut cur = target;
            for _ in 0..4 {
                match self.f.op(cur) {
                    Op::Cast(_, inner) => {
                        if self.uses[inner.0 as usize] != 1 {
                            return false;
                        }
                        if inner == v {
                            return true;
                        }
                        cur = inner;
                    }
                    Op::Bin(BinOp::Add, a, b) => {
                        let touches =
                            |u: Value| u == v || matches!(self.f.op(u), Op::Cast(_, x) if x == v);
                        let next = if touches(a) {
                            a
                        } else if touches(b) {
                            b
                        } else {
                            return false;
                        };
                        if self.uses[next.0 as usize] != 1 {
                            return false;
                        }
                        if next == v {
                            return true;
                        }
                        cur = next;
                    }
                    _ => return false,
                }
            }
            false
        })
    }

    // ---- small helpers ----

    pub fn label(&mut self) -> Label {
        self.labels += 1;
        Label(self.labels - 1)
    }

    pub fn new_v(&mut self) -> Reg {
        self.nv += 1;
        self.vec.push(false);
        Reg::V(self.nv - 1)
    }

    /// A SIMD&FP virtual register.
    pub fn new_q(&mut self) -> Reg {
        self.nv += 1;
        self.vec.push(true);
        Reg::V(self.nv - 1)
    }

    /// Save hardware `NZCV` into a virtual register if it still holds entry
    /// flags (`Op::GetFlags`) or a `Ty::Flags` block param in `Form::Add` and
    /// has not been saved yet. `ra.rs` deletes this pure `MrsNzcv` if unused.
    pub fn save_live_nzcv(&mut self) {
        if let Some((cur, Form::Add)) = self.nzcv
            && matches!(self.f.op(cur), Op::GetFlags | Op::Param(..))
            && self.saved_nzcv[cur.0 as usize].is_none()
        {
            let d = self.new_v();
            self.out.push(MInst::I(Inst::MrsNzcv { rd: d }));
            if self.undo_active {
                self.undo_nzcv
                    .push((cur.0, self.saved_nzcv[cur.0 as usize]));
            }
            self.saved_nzcv[cur.0 as usize] = Some(d);
        }
    }

    pub(super) fn bits_get(&self, key: (u32, u8)) -> Option<Reg> {
        self.bits
            .iter()
            .rev()
            .find_map(|&(k, r)| (k == key).then_some(r))
    }

    pub(super) fn bits_insert(&mut self, key: (u32, u8), r: Reg) {
        self.bits.push((key, r));
    }

    pub(super) fn push_par_move(&mut self, moves: &[(PReg, Reg)]) {
        let start = self.par_moves.len() as u32;
        self.par_moves.extend_from_slice(moves);
        self.out.push(MInst::ParMove(start, moves.len() as u16));
    }

    pub(super) fn undo_begin(&mut self) -> UndoMark {
        let prev_active = core::mem::replace(&mut self.undo_active, true);
        UndoMark {
            prev_active,
            vreg_len: self.undo_vreg.len(),
            x87_len: self.undo_x87.len(),
            nzcv_len: self.undo_nzcv.len(),
            stored_len: self.undo_stored.len(),
            bits_len: self.bits.len(),
            fcmp_self_eq_len: self.fcmp_self_eq.len(),
            a16_len: self.undo_a16.len(),
            a32_len: self.undo_a32.len(),
            safe32_len: self.undo_safe32.len(),
            a16_keys_len: self.aligned16_keys.len(),
            a32_keys_len: self.aligned32_keys.len(),
            nzcv: self.nzcv,
            cmp0: self.cmp0,
            cur_sp: self.cur_sp,
        }
    }

    pub(super) fn undo_restore(&mut self, m: UndoMark) {
        for (i, r, z) in self.undo_vreg.drain(m.vreg_len..).rev() {
            self.vreg[i as usize] = r;
            self.zx[i as usize] = z;
        }
        for (i, d) in self.undo_x87.drain(m.x87_len..).rev() {
            self.x87_dreg[i as usize] = d;
        }
        for (i, r) in self.undo_nzcv.drain(m.nzcv_len..).rev() {
            self.saved_nzcv[i as usize] = r;
        }
        for (i, b) in self.undo_stored.drain(m.stored_len..).rev() {
            self.stored[i as usize] = b;
        }
        for i in self.undo_a16.drain(m.a16_len..).rev() {
            self.aligned16[i as usize] = false;
        }
        for i in self.undo_a32.drain(m.a32_len..).rev() {
            self.aligned32[i as usize] = false;
        }
        for i in self.undo_safe32.drain(m.safe32_len..).rev() {
            self.proven_safe_32[i as usize] = false;
        }
        self.aligned16_keys.truncate(m.a16_keys_len);
        self.aligned32_keys.truncate(m.a32_keys_len);
        self.bits.truncate(m.bits_len);
        self.fcmp_self_eq.truncate(m.fcmp_self_eq_len);
        self.nzcv = m.nzcv;
        self.cmp0 = m.cmp0;
        self.cur_sp = m.cur_sp;
        self.undo_active = m.prev_active;
    }

    #[inline]
    fn set_x87_dreg(&mut self, v: Value, d: Reg) {
        let idx = v.0 as usize;
        if self.undo_active {
            self.undo_x87.push((v.0, self.x87_dreg[idx]));
        }
        self.x87_dreg[idx] = Some(d);
    }

    #[inline]
    pub(super) fn mark_stored(&mut self, v: Value) {
        let idx = v.0 as usize;
        if self.undo_active && !self.stored[idx] {
            self.undo_stored.push((v.0, false));
        }
        self.stored[idx] = true;
    }

    /// Return the register holding saved `NZCV` for `Op::GetFlags` or a `Flags`
    /// block param, materialising `mrs` lazily if hardware `NZCV` still holds it.
    pub(super) fn ensure_saved_nzcv(&mut self, v: Value) -> Result<Reg, Error> {
        if let Some(r) = self.saved_nzcv[v.0 as usize] {
            return Ok(r);
        }
        self.save_live_nzcv();
        self.saved_nzcv[v.0 as usize]
            .ok_or_else(|| Error::Internal(format!("flags: no saved NZCV for {v}")))
    }

    pub fn emit(&mut self, i: Inst<Reg>) {
        if i.sets_nzcv() {
            self.save_live_nzcv();
            self.nzcv = None;
            self.cmp0 = None;
            self.x87_fcmp = None;
        }
        self.out.push(MInst::I(i));
    }

    fn set(&mut self, v: Value, r: Reg, zx: bool) {
        let idx = v.0 as usize;
        if self.undo_active {
            self.undo_vreg.push((v.0, self.vreg[idx], self.zx[idx]));
        }
        self.vreg[idx] = Some(r);
        self.zx[idx] = zx;
    }

    pub(super) fn set_vreg(&mut self, v: Value, r: Reg, zx: bool) {
        self.set(v, r, zx);
    }

    pub(super) fn reserve_home(&mut self, home: PReg, at: usize) {
        match self.reserved_at[home.0 as usize] {
            u8::MAX => {
                self.reserved_at[home.0 as usize] = self.reserved.len() as u8;
                self.reserved.push((home, at));
            }
            k => {
                let r = &mut self.reserved[k as usize];
                r.1 = r.1.max(at);
            }
        }
    }

    pub fn konst(&self, v: Value) -> Option<u64> {
        match self.f.op(v) {
            Op::Const(c) => Some(c),
            _ => None,
        }
    }

    /// Pure stateless ops safe to skip on the hot path when only referenced by
    /// cold fault snapshots or cold side-exit traps (lowered on demand in `val`).
    /// Ops that need the SSE `FPCR`/`FPSR` (or change `FCW`): they end an x87 FP run.
    pub(super) fn leaves_x87_fp(op: Op) -> bool {
        matches!(
            op,
            Op::GetMxcsr
                | Op::SetMxcsr(_)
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
                    op: FlagOp::FCmp { .. },
                    ..
                }
                | Op::SetX87Ctrl(X87Ctrl::Fcw, _)
                | Op::X87LeaveFp
        )
    }

    /// Ops that switch to the x87 FP environment.
    pub(super) fn needs_x87_fp(op: Op) -> bool {
        match op {
            Op::X87Bin { .. } | Op::X87Cmp { .. } | Op::X87CmpCond { .. } => true,
            Op::X87Un { op, .. } => !matches!(op, X87UnOp::Abs | X87UnOp::Neg),
            _ => false,
        }
    }

    /// True when the entire region is pure x87 FP (at least one x87 FP op and
    /// zero SSE FP ops, `fldcw`, `fnclex`/`fninit`/`fnstsw`-before-x87,
    /// `X87LeaveFp`, `SetX87Assist`, or an assist side exit), eligible for runtime-managed lazy x87
    /// FP mode (`Options::x87_fp_armed`). `Op::GetX87Ioc` (used by multi-block
    /// `x87_merge` and post-x87 `fnstsw`) reads `FPSR.IOC` directly in x87 mode.
    fn is_pure_x87(f: &Func) -> bool {
        let mut any = false;
        for b in &f.blocks {
            for &v in &b.insts {
                let op = f.op(v);
                if Self::leaves_x87_fp(op)
                    || matches!(
                        op,
                        Op::SetX87Assist { .. } | Op::SetX87Ctrl(X87Ctrl::Fsw, _)
                    )
                {
                    return false;
                }
                if Self::needs_x87_fp(op) {
                    any = true;
                }
            }
            if matches!(
                b.term,
                Some(Term::Exit {
                    kind: ExitKind::Trap {
                        kind: TrapKind::X87AssistOp(_),
                        ..
                    },
                    ..
                })
            ) {
                return false;
            }
        }
        any
    }

    /// True when the region observes `X87_FSW.IE` without prior x87 ops or
    /// overwrites `X87_FCW`/`X87_FSW.IE` and therefore must flush/exit lazy
    /// x87 FP mode (`OFF_X87_ARMED`) on entry.
    fn needs_x87_sync(f: &Func) -> bool {
        f.blocks.iter().any(|b| {
            b.insts.iter().any(|&v| {
                matches!(
                    f.op(v),
                    Op::X87LeaveFp | Op::SetX87Ctrl(X87Ctrl::Fcw | X87Ctrl::Fsw, _)
                )
            })
        })
    }

    /// True when the region is acyclic and every exit is `Ret`, strictly
    /// backward `Direct` (`target < f.pc`), or `Trap` (zero forward/self
    /// `Direct`, `Call*`, `Indirect`, or `RepString` exits). Entering via L1
    /// at `fp_entry()` instead of `poll_entry()` cannot form an unpolled cycle.
    fn is_skip_l1_poll(f: &Func) -> bool {
        if !f.extra_spans.is_empty() {
            return false;
        }
        let mut any_exit = false;
        for b in &f.blocks {
            if let Some(Term::Exit { kind, .. }) = &b.term {
                any_exit = true;
                match *kind {
                    ExitKind::Ret(_) | ExitKind::Trap { .. } => {}
                    ExitKind::Direct { target, .. } if target < f.pc => {}
                    _ => return false,
                }
            }
        }
        any_exit
    }

    /// True for a multi-block region whose x87 FP environment can stay set
    /// from `Block(0)` to its exits: it has x87 FP ops and nothing that leaves.
    fn region_x87_eligible(&self) -> bool {
        let f = self.f;
        if self.loop_info.is_some() || f.blocks.len() < 2 {
            return false;
        }
        let mut any = false;
        for b in &f.blocks {
            for &v in &b.insts {
                let op = f.op(v);
                if Self::leaves_x87_fp(op) {
                    return false;
                }
                any |= Self::needs_x87_fp(op);
            }
        }
        any
    }

    /// Enter the region-wide x87 FP environment at the start of `Block(0)`.
    fn enter_region_x87(&mut self) {
        if self.region_x87_eligible() {
            self.enter_x87_fp();
            self.region_x87 = self.x87_fp;
        }
    }

    pub(super) fn is_deferrable_pure(op: Op) -> bool {
        match op {
            Op::Bin(b, ..) => !matches!(b, BinOp::Udiv | BinOp::Sdiv | BinOp::Urem | BinOp::Srem),
            Op::Un(u, _) => !matches!(u, UnOp::Popcnt),
            Op::Cast(..)
            | Op::Extract(..)
            | Op::Extr { .. }
            | Op::Insert { .. }
            | Op::Icmp(..)
            | Op::Cond(..)
            | Op::VFromInt(..) => true,
            _ => false,
        }
    }

    /// The register of an integer or boolean value, lowering it on demand.
    pub fn val(&mut self, v: Value) -> Result<Reg, Error> {
        if let Some(r) = self.vreg[v.0 as usize] {
            return Ok(r);
        }
        if let Some(qd) = self.x87_dreg[v.0 as usize] {
            let d = self.new_v();
            self.emit(Inst::FmovFromV {
                sz: Sz::X,
                rd: d,
                rn: qd,
            });
            self.set(v, d, true);
            return Ok(d);
        }
        let ty = self.f.ty(v);
        match self.f.op(v) {
            Op::Const(c) => {
                let r = self.mov_const(c, sz_of(ty));
                self.set(v, r, true);
                Ok(r)
            }
            Op::Cond(..) | Op::Icmp(..) | Op::X87CmpCond { .. } => {
                let c = self.cond_of(v)?;
                let d = self.cset(c);
                self.set(v, d, true);
                Ok(d)
            }
            Op::X87Cmp { a, b, signal } => self.lower_x87_cmp_on_demand(v, a, b, signal),
            // Results only flags needed were computed into ZR, or cold-only pure
            // ops skipped on the hot path: lower on demand (never setting NZCV).
            Op::Bin(op, a, b) => {
                self.bin(v, op, a, b, false)?;
                self.vreg[v.0 as usize].ok_or_else(|| Error::Internal(format!("{v} unlowered")))
            }
            Op::Un(op, a) => {
                self.lower_un(v, op, a, ty)?;
                self.vreg[v.0 as usize].ok_or_else(|| Error::Internal(format!("{v} unlowered")))
            }
            Op::Cast(c, a) => {
                self.cast(v, c, a, ty)?;
                self.vreg[v.0 as usize].ok_or_else(|| Error::Internal(format!("{v} unlowered")))
            }
            Op::Extract(a, lsb) => {
                self.lower_extract(v, a, lsb, ty)?;
                self.vreg[v.0 as usize].ok_or_else(|| Error::Internal(format!("{v} unlowered")))
            }
            Op::Extr { hi, lo, lsb } => {
                self.lower_extr(v, hi, lo, lsb, ty)?;
                self.vreg[v.0 as usize].ok_or_else(|| Error::Internal(format!("{v} unlowered")))
            }
            Op::Insert { base, v: x, lsb } => {
                self.lower_insert(v, base, x, lsb, ty)?;
                self.vreg[v.0 as usize].ok_or_else(|| Error::Internal(format!("{v} unlowered")))
            }
            // Folded into an `str s/d` but needed in a GPR elsewhere (cold paths).
            Op::VToInt(a) => self.lower_vtoint(v, a, ty),
            Op::VFromInt(a) => self.lower_vfromint(v, a),
            Op::VMovMask { esz, a } => {
                let d = self.movmask(esz, a)?;
                self.set(v, d, true);
                Ok(d)
            }
            Op::GetX87Ctrl(c) => {
                let d = self.new_v();
                self.emit(Inst::Ld {
                    sz: x87_ctrl_msz(c),
                    rt: d,
                    rn: Reg::P(STATE),
                    off: x87_ctrl_off(c),
                    acq: false,
                });
                self.set(v, d, true);
                Ok(d)
            }
            Op::GetX87Ioc => {
                let raw = self.new_v();
                if self.x87_fp.is_some() || self.pure_x87 {
                    self.emit(Inst::MrsFp {
                        reg: FpReg::Fpsr,
                        rd: raw,
                    });
                } else {
                    self.emit(Inst::Ld {
                        sz: MSz::H,
                        rt: raw,
                        rn: Reg::P(STATE),
                        off: state::X87_FSW as i32,
                        acq: false,
                    });
                }
                let ioc = self.logimm(LogOp::And, Sz::W, raw, 1);
                self.set(v, ioc, true);
                Ok(ioc)
            }
            _ => Err(Error::Internal(format!("{v} used before it is lowered"))),
        }
    }

    pub fn cset(&mut self, c: Cond) -> Reg {
        let d = self.new_v();
        self.emit(Inst::Csel {
            op: CsOp::Csinc,
            sz: Sz::W,
            rd: d,
            rn: ZR,
            rm: ZR,
            cond: c.invert(),
        });
        d
    }

    pub fn alu(&mut self, op: AluOp, sz: Sz, rn: Reg, rm: Reg) -> Reg {
        let d = self.new_v();
        self.alu_to(op, sz, d, rn, rm, Shift::Lsl, 0);
        d
    }

    #[allow(clippy::too_many_arguments)]
    pub fn alu_to(&mut self, op: AluOp, sz: Sz, rd: Reg, rn: Reg, rm: Reg, shift: Shift, amt: u8) {
        self.emit(Inst::Alu {
            op,
            sz,
            rd,
            rn,
            rm,
            shift,
            amt,
        });
    }

    /// `ubfx d, r, #lsb, #width`.
    pub fn ubfx(&mut self, sz: Sz, r: Reg, lsb: u32, width: u32) -> Reg {
        if r == ZR {
            return ZR;
        }
        let d = self.new_v();
        self.emit(Inst::Bitfield {
            op: BfOp::Ubfm,
            sz,
            rd: d,
            rn: r,
            immr: lsb as u8,
            imms: (lsb + width - 1) as u8,
        });
        d
    }

    /// `lsl d, r, #k` on W registers (k in 1..=31).
    pub fn lsl_w(&mut self, r: Reg, k: u32) -> Reg {
        if r == ZR {
            return ZR;
        }
        let d = self.new_v();
        self.emit(Inst::Bitfield {
            op: BfOp::Ubfm,
            sz: Sz::W,
            rd: d,
            rn: r,
            immr: ((32 - k) % 32) as u8,
            imms: (31 - k) as u8,
        });
        d
    }

    pub fn logimm(&mut self, op: LogOp, sz: Sz, r: Reg, imm: u64) -> Reg {
        let d = self.new_v();
        self.emit(Inst::LogImm {
            op,
            sz,
            rd: d,
            rn: r,
            imm,
        });
        d
    }

    pub fn mov_const(&mut self, c: u64, sz: Sz) -> Reg {
        if c == 0 {
            return ZR;
        }
        let d = self.new_v();
        for i in mov_imm_seq(d, ZR, c, sz) {
            self.emit(i);
        }
        d
    }

    /// The value zero-extended to 64 bits.
    pub fn zext64(&mut self, v: Value) -> Result<Reg, Error> {
        let r = self.val(v)?;
        if self.zx[v.0 as usize] || r == ZR {
            return Ok(r);
        }
        Ok(match self.f.ty(v).bits() {
            8 => self.ubfx(Sz::W, r, 0, 8),
            16 => self.ubfx(Sz::W, r, 0, 16),
            32 => self.alu(AluOp::Orr, Sz::W, ZR, r),
            _ => r,
        })
    }

    /// The value sign-extended to 64 bits.
    pub fn sext64(&mut self, v: Value) -> Result<Reg, Error> {
        let r = self.val(v)?;
        let bits = self.f.ty(v).bits();
        if bits == 64 || r == ZR {
            return Ok(r);
        }
        let d = self.new_v();
        self.emit(Inst::Bitfield {
            op: BfOp::Sbfm,
            sz: Sz::X,
            rd: d,
            rn: r,
            immr: 0,
            imms: (bits - 1) as u8,
        });
        Ok(d)
    }

    /// Normalise a narrow value for a W-register operation that reads all 32 bits.
    pub(super) fn widen32(&mut self, v: Value, signed: bool) -> Result<Reg, Error> {
        let r = self.val(v)?;
        let bits = self.f.ty(v).bits();
        if bits >= 32 || r == ZR || (!signed && self.zx[v.0 as usize]) {
            return Ok(r);
        }
        let d = self.new_v();
        self.emit(Inst::Bitfield {
            op: if signed { BfOp::Sbfm } else { BfOp::Ubfm },
            sz: Sz::W,
            rd: d,
            rn: r,
            immr: 0,
            imms: (bits - 1) as u8,
        });
        Ok(d)
    }

    // ---- instructions ----

    pub(super) fn feat(&self) -> Features {
        self.feat
    }

    /// `Unsupported` at the current guest instruction unless the host has `what`.
    fn need(&self, have: bool, what: &str) -> Result<(), Error> {
        if have {
            Ok(())
        } else {
            Err(Error::Unsupported {
                pc: self.pc,
                what: format!("host without {what}"),
            })
        }
    }

    fn sync_sp_for_snap(&mut self, snap: Option<usize>) -> Result<(), Error> {
        if let Some(si) = snap {
            let want = self.canonical_rsp(self.f.snapshots[si].1.gpr[Gpr::RSP.0 as usize]);
            self.sync_sp_for_fault(want)?;
        }
        Ok(())
    }

    /// Find a second `Ty::V128` load under the same `GuestPc` at `addr + 16`
    /// (with no intervening effects or uses of `v`) to pair into `LdpQ`.
    fn find_paired_v128_load<'b>(
        &self,
        v: Value,
        addr: Value,
        ord: Ordering,
        rest: &'b [Value],
    ) -> Option<(Value, &'b [Value])> {
        let split_add = |a: Value| -> (Value, i64) {
            match self.f.op(a) {
                Op::Bin(BinOp::Add, x, k) if let Some(c) = self.konst(k) => (x, c as i64),
                Op::Bin(BinOp::Sub, x, k) if let Some(c) = self.konst(k) => {
                    (x, (c as i64).wrapping_neg())
                }
                _ => (a, 0),
            }
        };
        let (base1, off1) = split_add(addr);
        for (idx, &u) in rest.iter().enumerate() {
            let op = self.f.op(u);
            match op {
                Op::GuestPc(_) => return None,
                Op::Load {
                    addr: addr2,
                    ord: ord2,
                    ..
                } if self.f.ty(u) == Ty::V128
                    && ord2 == ord
                    && self.vreg[u.0 as usize].is_none() =>
                {
                    let (base2, off2) = split_add(addr2);
                    let adjacent = (addr2 == addr && false)
                        || (base2 == addr && off2 == 16)
                        || (base2 == base1 && off2 == off1.wrapping_add(16));
                    return adjacent.then_some((u, &rest[idx + 1..]));
                }
                _ if op.has_effect() => return None,
                _ => {
                    let mut uses_v = false;
                    op.for_each_arg(|a| {
                        if a == v {
                            uses_v = true;
                        }
                    });
                    if uses_v {
                        return None;
                    }
                }
            }
        }
        None
    }

    /// Match a 128-bit `VMovMask(0|2, lo)` or 256-bit `Or(VMovMask(0|2, lo), Shl(VMovMask(0|2, hi), 16>>e))`
    /// whose inner nodes are single-use. Returns `(esz, Option<hi_vec>, inner_nodes_to_fold)`.
    fn match_vmovmask_chain(&self, v: Value) -> Option<(u8, Option<Value>, [Option<Value>; 3])> {
        match self.f.op(v) {
            Op::VMovMask {
                esz: e @ (0 | 2), ..
            } => Some((e, None, [None, None, None])),
            Op::Bin(BinOp::Or, x, y) => {
                for (lo_n, sh_n) in [(x, y), (y, x)] {
                    if let Op::VMovMask {
                        esz: e @ (0 | 2), ..
                    } = self.f.op(lo_n)
                        && self.uses[lo_n.0 as usize] == 1
                        && self.uses[sh_n.0 as usize] == 1
                        && let Op::Bin(BinOp::Shl, hi_n, k) = self.f.op(sh_n)
                        && self.konst(k) == Some(16u64 >> e)
                        && self.uses[hi_n.0 as usize] == 1
                        && let Op::VMovMask { esz: e2, a: hi } = self.f.op(hi_n)
                        && e2 == e
                    {
                        return Some((e, Some(hi), [Some(lo_n), Some(sh_n), Some(hi_n)]));
                    }
                }
                None
            }
            _ => None,
        }
    }

    /// Lower a zero or all-ones branch directly on a folded `VMovMask` chain via
    /// `umaxv`/`uminv` + `fmov` + `tbz`/`cbz` (4 instructions instead of 15–17).
    #[allow(clippy::too_many_arguments)]
    fn emit_vmovmask_branch(
        &mut self,
        v: Value,
        esz: u8,
        hi: Option<Value>,
        all_ones: bool,
        branch_if_bit_set: bool,
        target: Label,
        can_tbz: bool,
    ) -> Result<(), Error> {
        let lo = match self.f.op(v) {
            Op::VMovMask { a, .. } => a,
            Op::Bin(BinOp::Or, x, y) => match (self.f.op(x), self.f.op(y)) {
                (Op::VMovMask { a, .. }, _) => a,
                (_, Op::VMovMask { a, .. }) => a,
                _ => unreachable!(),
            },
            _ => unreachable!(),
        };
        let rlo = self.val(lo)?;
        let vec = if let Some(hi) = hi {
            let rhi = self.val(hi)?;
            self.vlog(if all_ones { VLog::And } else { VLog::Orr }, rlo, rhi)
        } else {
            rlo
        };
        let red = self.v2(
            if all_ones { V2Op::Uminv } else { V2Op::Umaxv },
            esz,
            true,
            vec,
        );
        let w = self.new_v();
        self.emit(Inst::FmovFromV {
            sz: Sz::W,
            rd: w,
            rn: red,
        });
        let bit = if esz == 0 { 7u8 } else { 31u8 };
        if can_tbz {
            self.emit(Inst::Tbz {
                nz: branch_if_bit_set,
                rt: w,
                bit,
                target,
            });
        } else {
            let m = self.new_v();
            self.emit(Inst::LogImm {
                op: LogOp::And,
                sz: Sz::W,
                rd: m,
                rn: w,
                imm: 1u64 << bit,
            });
            self.emit(Inst::Cbz {
                nz: branch_if_bit_set,
                sz: Sz::W,
                rt: m,
                target,
            });
        }
        Ok(())
    }

    /// Lower a folded `[base + idx<<s]` address into register-offset operands for
    /// `LdReg`/`StReg`/`LdRegQ`/`StRegQ`.
    fn addr_reg_mode(
        &mut self,
        addr: Value,
        bytes: u32,
    ) -> Result<Option<(Reg, Reg, MemExt, bool)>, Error> {
        if !self.fold[addr.0 as usize] || self.vreg[addr.0 as usize].is_some() {
            return Ok(None);
        }
        let Op::Bin(BinOp::Add, lhs, rhs) = self.f.op(addr) else {
            return Ok(None);
        };
        // Prefer `addr_mode`'s 2-insn `add/sub #hi12, lsl #12; ldr/str [xT, #lo]`
        // over a 3+-insn `movz; movk; ldr/str [xBase, xIdx]` when a constant splits cleanly.
        if let Some(c) = self.konst(rhs).or_else(|| self.konst(lhs))
            && Self::split_hi12_lo(c as i64, bytes, true).is_some()
            && mov_imm_seq(Reg::P(SCRATCH0), ZR, c, Sz::X).len() >= 2
        {
            return Ok(None);
        }
        let inspect = |side: Value| -> Option<(Value, MemExt, bool)> {
            if let Op::Bin(BinOp::Shl, inner, k) = self.f.op(side)
                && self.fold[side.0 as usize]
                && self.vreg[side.0 as usize].is_none()
                && bytes > 1
                && self.konst(k) == Some(bytes.trailing_zeros() as u64)
            {
                return Some((inner, MemExt::Lsl, true));
            }
            None
        };
        let (base, idx, ext, scaled) = if let Some((ix, e, s)) = inspect(rhs) {
            (lhs, ix, e, s)
        } else if let Some((ix, e, s)) = inspect(lhs) {
            (rhs, ix, e, s)
        } else {
            (lhs, rhs, MemExt::Lsl, false)
        };
        let rn = self.val(base)?;
        let rm = self.val(idx)?;
        let (rn, rm) = if rn == ZR && ext == MemExt::Lsl && !scaled && rm != ZR {
            (rm, rn)
        } else {
            (self.not_zr(rn), rm)
        };
        Ok(Some((rn, rm, ext, scaled)))
    }

    /// True if a `Ty::V128` TSO load is followed within the same `GuestPc` (with
    /// no intervening stores/atomics/fences) by another `Ty::V128` TSO load that
    /// emits `dmb ishld` (e.g. the two 128-bit halves of a 256-bit AVX load).
    fn has_later_same_pc_v128_tso_load(&self, rest: &[Value]) -> bool {
        for &u in rest {
            match self.f.op(u) {
                Op::GuestPc(_) => return false,
                Op::Load { ord, .. } if self.f.ty(u) == Ty::V128 && ord != Ordering::Plain => {
                    return true;
                }
                op if op.has_effect() => return false,
                _ => {}
            }
        }
        false
    }

    fn inst(&mut self, v: Value, rest: &[Value]) -> Result<(), Error> {
        let op = self.f.op(v);
        if let Op::GuestPc(pc) = op {
            self.snap = self.f.snapshots.iter().position(|(p, _)| *p == pc);
        }
        let snap = self.snap;
        if self.f.unwindless_gapped.binary_search(&v).is_ok() {
            return self.gapped(v, snap, rest);
        }
        match op {
            Op::SyncSp(a) => self.lower_sync_sp(a, rest),
            Op::MaskMovQ {
                addr,
                data,
                mask,
                ord,
            } => {
                self.sync_sp_for_snap(snap)?;
                self.maskmovq(addr, data, mask, ord, snap)
            }
            Op::Store256 { addr, lo, hi, ord } => {
                self.sync_sp_for_snap(snap)?;
                self.store256(addr, lo, hi, ord, snap)?;
                if self.f.x86 && self.wrap_guard_ends && !self.wrap_guard {
                    self.note_safe_32(addr);
                }
                Ok(())
            }
            Op::CondLoad {
                cond,
                addr,
                fallback,
                ord,
            } => {
                self.sync_sp_for_snap(snap)?;
                self.cond_load(v, cond, addr, fallback, ord, snap)
            }
            Op::VMaskProbe { addr, mask, esz } => {
                self.sync_sp_for_snap(snap)?;
                self.vmask_probe(addr, mask, esz, snap)
            }
            Op::VMaskStore {
                addr,
                mask,
                data,
                esz,
                ord,
            } => {
                self.sync_sp_for_snap(snap)?;
                self.vmask_store(addr, mask, data, esz, ord, snap)
            }
            Op::Load { .. }
                if self.vreg[v.0 as usize].is_some() || self.x87_dreg[v.0 as usize].is_some() =>
            {
                Ok(())
            }
            Op::Store { .. } if self.vreg[v.0 as usize].is_some() => Ok(()),
            Op::Store {
                addr,
                v: x,
                ord: Ordering::Tso,
                ..
            } if self.f.ty(x) == Ty::V128
                && self.feat.lrcpc2
                && !self.is_aligned16(addr)
                && self.try_store_v128_group(v, addr, x, snap, rest)? =>
            {
                if self.f.x86 && self.wrap_guard_ends && !self.wrap_guard {
                    self.note_safe_32(addr);
                }
                Ok(())
            }
            Op::Load { addr, ord, .. } if self.f.ty(v) == Ty::V128 => {
                if self.vreg[v.0 as usize].is_some() {
                    return Ok(());
                }
                self.sync_sp_for_snap(snap)?;
                if let Some((u, rest_after_u)) = self.find_paired_v128_load(v, addr, ord, rest) {
                    let (rn, off) = self.addr_mode(addr, 16, true)?;
                    if off % 16 == 0 && (-1024..=1008).contains(&off) {
                        let fl = snap.map(|_| self.label());
                        self.fault = fl;
                        let d1 = self.new_q();
                        let d2 = self.new_q();
                        self.emit_access(Inst::LdpQ {
                            rt: d1,
                            rt2: d2,
                            rn,
                            off: off as i16,
                        });
                        self.fault = None;
                        let need_dmb = ord != Ordering::Plain
                            && !self.has_later_same_pc_v128_tso_load(rest_after_u);
                        if need_dmb {
                            self.emit(Inst::Dmb(Barrier::IshLd));
                        }
                        if let (Some(fl), Some(si)) = (fl, snap) {
                            self.fault_stub_idx(fl, si)?;
                        }
                        self.set(v, d1, false);
                        self.set(u, d2, false);
                        if self.f.x86 && self.wrap_guard_ends && !self.wrap_guard {
                            self.note_safe_32(addr);
                        }
                        return Ok(());
                    }
                }
                let eff_ord =
                    if ord != Ordering::Plain && self.has_later_same_pc_v128_tso_load(rest) {
                        Ordering::Plain
                    } else {
                        ord
                    };
                let d = self.load_v128(addr, eff_ord, snap)?;
                self.set(v, d, false);
                if self.f.x86 && self.wrap_guard_ends && !self.wrap_guard {
                    self.note_safe_32(addr);
                }
                Ok(())
            }
            Op::Load {
                addr,
                ord: Ordering::TsoChecked,
                ..
            } if snap.is_some() => {
                self.sync_sp_for_snap(snap)?;
                self.load_checked(v, addr, snap)?;
                if self.f.x86 && self.wrap_guard_ends && !self.wrap_guard {
                    self.note_safe_32(addr);
                }
                Ok(())
            }
            _ if op.is_access() && snap.is_some() => {
                // Invariant I2 (`docs/runtime.md` §1): host SP <= guest RSP
                // (with at most 4 KiB lag on increments) at every faulting access.
                self.sync_sp_for_snap(snap)?;
                let l = self.label();
                self.fault = Some(l);
                let r = self.inst_body(v);
                self.fault = None;
                r?;
                self.fault_stub_idx(l, snap.unwrap())
            }
            _ => self.inst_body(v),
        }
    }

    /// A guest access: marked as a fault point when it has a stub.
    fn emit_access(&mut self, i: Inst<Reg>) {
        if let Some(l) = self.fault {
            self.out.push(MInst::FaultPoint(l));
        }
        self.emit(i);
    }

    /// Convenience wrapper looking up snapshot index `si` in `self.f.snapshots`.
    fn fault_stub_idx(&mut self, l: Label, si: usize) -> Result<(), Error> {
        let f = self.f;
        let (pc, state) = &f.snapshots[si];
        let gap = if self.sp_gapped { UNWINDLESS_SP_GAP } else { 0 };
        self.fault_stub_sp(l, *pc, state, gap)
    }

    /// The recovery stub of a guest access: writes the guest
    /// state from before its instruction back and leaves through the trap
    /// glue with `Reason::Access`. Allocated on the state right after the
    /// access, so every value sits where it was when the access faulted.
    /// When `sp_gap != 0` ([`Self::gapped`]), moves SP back first.
    fn fault_stub_sp(
        &mut self,
        l: Label,
        pc: u64,
        state: &ExitState,
        sp_gap: u32,
    ) -> Result<(), Error> {
        let mark = self.undo_begin();
        let saved = (self.x87_fp, self.in_loop_active, self.in_loop_cold_exit);
        self.in_loop_cold_exit = self.in_loop_active;
        self.out.push(MInst::FaultBegin);
        self.out.push(MInst::Label(l));
        if sp_gap != 0 {
            self.sp_gap(AddOp::Add, sp_gap);
        }
        let xs = self.f.x87_snapshot(pc);
        if self.in_loop_active {
            self.flush_loop_x87_fault_stub(xs, state)?;
        }
        if let Some(xs) = xs {
            self.flush_x87_snapshot(xs)?;
        }
        self.leave_x87_fp();
        self.write_back(state, None, None)?;
        if self.in_loop_active {
            self.finish_loop_exit_cold(state);
        }
        push_trap(&mut self.out, pc, Reason::Access);
        self.out.push(MInst::FaultEnd);
        self.undo_restore(mark);
        self.x87_fp = saved.0;
        self.in_loop_active = saved.1;
        self.in_loop_cold_exit = saved.2;
        Ok(())
    }

    fn inst_body(&mut self, v: Value) -> Result<(), Error> {
        let ty = self.f.ty(v);
        let full = matches!(ty, Ty::I32 | Ty::I64);
        let op = self.f.op(v);
        if !self.hot_live[v.0 as usize] && (Self::is_deferrable_pure(op) || self.is_dead_jt_load(v))
        {
            return Ok(());
        }
        if Self::leaves_x87_fp(op) {
            self.leave_x87_fp();
        }
        match op {
            Op::Const(_) => {}
            Op::Param(..) => return Err(unsupported("block params")),
            Op::GetReg(g) => {
                if self.vreg[v.0 as usize].is_some() {
                    // Already hoisted to the loop preheader (e.g. invariant RSP).
                    return Ok(());
                }
                let d = self.new_v();
                if g == Gpr::RSP {
                    self.emit(Inst::AddImm {
                        op: AddOp::Add,
                        sz: Sz::X,
                        rd: d,
                        rn: Reg::P(PReg::SP),
                        imm12: 0,
                        lsl12: false,
                    });
                } else if let (Reg::V(n), Some(&home)) = (d, HOMES.get(g.0 as usize)) {
                    self.pinned.push((n, home));
                }
                self.set(v, d, true);
            }
            Op::GetXmm(n) => {
                let d = self.new_q();
                if let Reg::V(k) = d {
                    self.pinned.push((k, PReg::v(n)));
                }
                self.set(v, d, false);
            }
            Op::GetX87Home(p) => {
                // The `d` view of home `v(8 + p)`; `val` moves it to a GPR on demand.
                let d = self.new_q();
                if let Reg::V(k) = d {
                    self.pinned.push((k, x87_home(p)));
                }
                self.set_x87_dreg(v, d);
            }
            Op::GetYmmHi(n) => {
                if self.vreg[v.0 as usize].is_some() {
                    // Already hoisted to the loop preheader (invariant YMM high half).
                    return Ok(());
                }
                if let Some(home) = self.loop_ymm_home(n) {
                    if let Some(r) = self.loop_ymm_pinned[n as usize] {
                        self.set(v, r, false);
                        return Ok(());
                    }
                    let d = self.new_q();
                    if let Reg::V(k) = d {
                        self.pinned.push((k, home));
                    }
                    self.loop_ymm_pinned[n as usize] = Some(d);
                    self.set(v, d, false);
                    return Ok(());
                }
                let d = self.new_q();
                self.emit(Inst::LdQ {
                    rt: d,
                    rn: Reg::P(STATE),
                    off: (state::YMM_HI + 16 * n as u32) as i32,
                });
                self.set(v, d, false);
            }
            Op::SetYmmHi(n, a) => {
                let ra = self.val(a)?;
                self.emit(Inst::StQ {
                    rt: ra,
                    rn: Reg::P(STATE),
                    off: (state::YMM_HI + 16 * n as u32) as i32,
                });
                if !self.is_zero_v128(a) {
                    self.ymm_dirty();
                }
            }
            Op::VBroadcast { esz, a } => {
                let ra = self.val(a)?;
                let d = self.new_q();
                self.emit(Inst::DupElem {
                    esz,
                    rd: d,
                    rn: ra,
                    si: 0,
                });
                self.set(v, d, false);
            }
            Op::VPerm256D { lo, hi, idx } => {
                let d = self.vperm256d(lo, hi, idx)?;
                self.set(v, d, false);
            }
            Op::VSha256Rnds2 { dst, src, wk } => {
                let d = self.vsha256rnds2(dst, src, wk)?;
                self.set(v, d, false);
            }
            Op::VBin(op, a, b) => {
                let d = self.vbin(op, a, b)?;
                self.set(v, d, false);
            }
            Op::VLane {
                base,
                v: x,
                esz,
                di,
                si,
            } => {
                let rx = self.val(x)?;
                let d = self.copy_q(base)?;
                self.emit(Inst::InsElem {
                    esz,
                    rd: d,
                    di,
                    rn: rx,
                    si,
                });
                self.set(v, d, false);
            }
            Op::VLaneToInt(x, lane) => {
                let rx = self.val(x)?;
                let d = self.new_v();
                self.emit(Inst::Umov {
                    esz: 3,
                    rd: d,
                    rn: rx,
                    si: lane,
                });
                self.set(v, d, true);
            }
            Op::VGetLane { a, esz, lane } => {
                let ra = self.val(a)?;
                let d = self.new_v();
                self.emit(Inst::Umov {
                    esz,
                    rd: d,
                    rn: ra,
                    si: lane,
                });
                self.set(v, d, true);
            }
            Op::VSetLane {
                base,
                v: x,
                esz,
                lane,
            } => {
                let rx = self.val(x)?;
                let d = self.copy_q(base)?;
                self.emit(Inst::InsGpr {
                    esz,
                    rd: d,
                    di: lane,
                    rn: rx,
                });
                self.set(v, d, false);
            }
            Op::VExtend {
                signed,
                from,
                to,
                a,
            } => {
                if to == from + 1
                    && self.fold[a.0 as usize]
                    && self.vreg[a.0 as usize].is_none()
                    && let Op::VByteShift {
                        left: false,
                        a: src,
                        amt: 8,
                    } = self.f.op(a)
                {
                    let r = self.val(src)?;
                    let op = if signed { VSh::Sshll } else { VSh::Ushll };
                    let d = self.new_q();
                    self.emit(Inst::VShift {
                        op,
                        esz: from,
                        q: true,
                        rd: d,
                        rn: r,
                        amt: 0,
                    });
                    self.set(v, d, false);
                    return Ok(());
                }
                let mut r = self.val(a)?;
                for e in from..to {
                    let op = if signed { VSh::Sshll } else { VSh::Ushll };
                    let d = self.new_q();
                    self.emit(Inst::VShift {
                        op,
                        esz: e,
                        q: false,
                        rd: d,
                        rn: r,
                        amt: 0,
                    });
                    r = d;
                }
                self.set(v, r, false);
            }
            Op::VAlign { hi, lo, amt } => {
                let (rh, rl) = (self.val(hi)?, self.val(lo)?);
                let d = match amt {
                    0 => rl,
                    16 => rh,
                    32.. => self.movi(0, true),
                    n => {
                        let (rn, rm, idx) = if n < 16 {
                            (rl, rh, n)
                        } else {
                            (rh, self.movi(0, true), n - 16)
                        };
                        let d = self.new_q();
                        self.emit(Inst::Ext { rd: d, rn, rm, idx });
                        d
                    }
                };
                self.set(v, d, false);
            }
            Op::VShiftImm { kind, esz, a, amt } => {
                let d = self.vshift_imm(kind, esz, a, amt)?;
                self.set(v, d, false);
            }
            Op::VByteShift { left, a, amt } => {
                let ra = self.val(a)?;
                let d = match amt {
                    0 => ra,
                    16.. => self.movi(0, true),
                    n => {
                        let z = self.movi(0, true);
                        let (rn, rm, idx) = if left { (z, ra, 16 - n) } else { (ra, z, n) };
                        let d = self.new_q();
                        self.emit(Inst::Ext { rd: d, rn, rm, idx });
                        d
                    }
                };
                self.set(v, d, false);
            }
            Op::VShuffle { esz, a, b, sel } => {
                let d = self.shuffle(esz, a, b, sel)?;
                self.set(v, d, false);
            }
            Op::VMovMask { .. } if self.fold[v.0 as usize] => {}
            Op::VMovMask { esz, a } => {
                let d = self.movmask(esz, a)?;
                self.set(v, d, true);
            }
            Op::FCvtV { kind, a } => {
                let d = self.cvt_v(kind, a)?;
                self.set(v, d, false);
            }
            Op::VFromInt(a) => {
                self.lower_vfromint(v, a)?;
            }
            // Folded: the `Plain` store writes lane 0 with `str s/d`.
            Op::VToInt(_) if self.fold[v.0 as usize] => {}
            Op::VToInt(a) => {
                self.lower_vtoint(v, a, ty)?;
            }
            Op::VZext64(a) => {
                let ra = self.val(a)?;
                let d = self.new_q();
                self.emit(Inst::FmovD { rd: d, rn: ra });
                self.set(v, d, false);
            }
            Op::VInsLow { base, v: x, esz } => {
                let rx = self.val(x)?;
                let d = if self.skip_upper_lane(v, esz)
                    || (self.upper_zero(base, esz) && self.upper_zero(x, esz))
                {
                    rx
                } else if esz == 3 && self.uz_d[base.0 as usize] {
                    let d = self.new_q();
                    self.emit(Inst::FmovD { rd: d, rn: rx });
                    d
                } else {
                    let d = self.copy_upper_base(base, esz)?;
                    self.emit(Inst::InsLane0 { esz, rd: d, rn: rx });
                    d
                };
                self.set(v, d, false);
            }
            Op::GetFlags => {
                self.nzcv = Some((v, Form::Add));
            }
            Op::GuestPc(pc) => {
                self.pc = pc;
                self.out.push(MInst::GuestPc(pc));
            }
            Op::GetMxcsr => {
                // CpuState.mxcsr | the FPSR flags raised since entry (including
                // FPSR.IDC bit 7 -> MXCSR.DE bit 1 for live-FPSR EC interoperability).
                let mx = self.new_v();
                self.emit(Inst::Ld {
                    sz: MSz::W,
                    rt: mx,
                    rn: Reg::P(STATE),
                    off: state::MXCSR as i32,
                    acq: false,
                });
                let fpsr = self.new_v();
                self.emit(Inst::MrsFp {
                    reg: FpReg::Fpsr,
                    rd: fpsr,
                });
                let ioc = self.and_imm(fpsr, 1);
                let rest = self.and_imm(fpsr, 0x1e);
                let idc = self.new_v();
                self.emit(Inst::Bitfield {
                    op: BfOp::Ubfm,
                    sz: Sz::W,
                    rd: idc,
                    rn: fpsr,
                    immr: 7,
                    imms: 7,
                });
                let m1 = self.new_v();
                self.alu_to(AluOp::Orr, Sz::W, m1, mx, ioc, Shift::Lsl, 0);
                let m2 = self.new_v();
                self.alu_to(AluOp::Orr, Sz::W, m2, m1, rest, Shift::Lsl, 1);
                let m3 = self.new_v();
                self.alu_to(AluOp::Orr, Sz::W, m3, m2, idc, Shift::Lsl, 1);
                self.set(v, m3, true);
            }
            Op::SetMxcsr(a) => {
                // New status flags replace the old: clear FPSR, which the exit glue folds in.
                self.fcmp_self_eq.clear();
                let ra = self.val(a)?;
                self.emit(Inst::St {
                    sz: MSz::W,
                    rt: ra,
                    rn: Reg::P(STATE),
                    off: state::MXCSR as i32,
                    rel: false,
                });
                self.emit(Inst::MsrFp {
                    reg: FpReg::Fpsr,
                    rn: ZR,
                });
                // FPCR as fpenv::mxcsr_to_fpcr_for: omit AH, NEP, and FIZ without AFP.
                let mut acc = if self.feat.afp {
                    self.mov_const(fpenv::AH | fpenv::NEP, Sz::W)
                } else {
                    ZR
                };
                let map: &[(u32, u8)] = if self.feat.afp {
                    &[(13, 23), (14, 22), (15, 24), (6, 0), (6, 19)]
                } else {
                    &[(13, 23), (14, 22), (15, 24), (6, 19)]
                };
                for &(from, to) in map {
                    let t = self.ubfx(Sz::W, ra, from, 1);
                    let n = self.new_v();
                    self.alu_to(AluOp::Orr, Sz::W, n, acc, t, Shift::Lsl, to);
                    acc = n;
                }
                self.emit(Inst::MsrFp {
                    reg: FpReg::Fpcr,
                    rn: acc,
                });
            }
            Op::SyncSp(a) => {
                let want = self.canonical_rsp(Some(a));
                self.emit_sp(want)?;
            }
            Op::GetDf => {
                let d = self.new_v();
                self.emit(Inst::Ld {
                    sz: MSz::B,
                    rt: d,
                    rn: Reg::P(STATE),
                    off: state::DF as i32,
                    acq: false,
                });
                self.set(v, d, true);
            }
            Op::SetDf(a) => {
                let ra = self.val(a)?;
                self.store_byte(ra, state::DF);
            }
            Op::GetEflagsSys => {
                let d = self.new_v();
                self.emit(Inst::Ld {
                    sz: MSz::W,
                    rt: d,
                    rn: Reg::P(STATE),
                    off: state::EFLAGS_SYS as i32,
                    acq: false,
                });
                self.set(v, d, true);
            }
            Op::SetEflagsSys(a) => {
                let ra = self.val(a)?;
                self.emit(Inst::St {
                    sz: MSz::W,
                    rt: ra,
                    rn: Reg::P(STATE),
                    off: state::EFLAGS_SYS as i32,
                    rel: false,
                });
            }
            Op::SetSegBase(idx, a) => {
                let ra = self.val(a)?;
                self.emit(Inst::St {
                    sz: MSz::X,
                    rt: ra,
                    rn: Reg::P(STATE),
                    off: (state::SEG_BASE + 8 * u32::from(idx)) as i32,
                    rel: false,
                });
            }
            Op::ReadHost(r) => {
                if self.vreg[v.0 as usize].is_some() {
                    // Already hoisted to the loop preheader.
                    return Ok(());
                }
                if self.f.x86 && r == HostReg::FsBase {
                    // `x20` (`FS_BASE_REG`) holds `CpuState.seg_base[0]` across `Mode::X86` regions.
                    self.set(v, Reg::P(FS_BASE_REG), true);
                    return Ok(());
                }
                let d = self.new_v();
                match r {
                    HostReg::Counter | HostReg::CounterFreq => self.emit(Inst::MrsSys {
                        rd: d,
                        reg: if r == HostReg::Counter {
                            SysReg::Cntvct
                        } else {
                            SysReg::Cntfrq
                        },
                    }),
                    HostReg::FsBase | HostReg::GsBase => self.emit(Inst::Ld {
                        sz: MSz::X,
                        rt: d,
                        rn: Reg::P(STATE),
                        off: (state::SEG_BASE + 8 * (r == HostReg::GsBase) as u32) as i32,
                        acq: false,
                    }),
                }
                self.set(v, d, true);
            }
            Op::ScaleTsc { cnt, freq } => {
                let d = self.scale_tsc(cnt, freq)?;
                self.set(v, d, true);
            }
            Op::Fence(k) => self.emit(match k {
                Fence::Full => Inst::Dmb(Barrier::Ish),
                Fence::Load => Inst::Dmb(Barrier::IshLd),
                Fence::Store => Inst::Dmb(Barrier::IshSt),
                Fence::Spin => Inst::Isb,
            }),
            Op::Bin(..) | Op::Cast(..) | Op::Insert { .. }
                if self.fold[v.0 as usize] || self.vreg[v.0 as usize].is_some() => {}
            Op::Bin(op, a, b) => self.bin(v, op, a, b, true)?,
            Op::Un(op, a) => self.lower_un(v, op, a, ty)?,
            Op::Crc32 { acc, src } => {
                let size = match self.f.ty(src) {
                    Ty::I8 => 0,
                    Ty::I16 => 1,
                    Ty::I32 => 2,
                    _ => 3,
                };
                let (rn, rm) = (self.val(acc)?, self.val(src)?);
                let d = self.new_v();
                self.emit(Inst::Crc32c {
                    size,
                    rd: d,
                    rn,
                    rm,
                });
                self.set(v, d, true);
            }
            Op::Cast(c, a) => self.cast(v, c, a, ty)?,
            Op::Extract(a, lsb) => self.lower_extract(v, a, lsb, ty)?,
            Op::Extr { hi, lo, lsb } => self.lower_extr(v, hi, lo, lsb, ty)?,
            Op::Insert { base, v: x, lsb } => self.lower_insert(v, base, x, lsb, ty)?,
            Op::Icmp(..) | Op::Cond(..) => {
                if self.hot_uses[v.0 as usize] != 1 && !self.br_if_only[v.0 as usize] {
                    let c = self.cond_of(v)?;
                    let d = self.cset(c);
                    self.set(v, d, true);
                }
            }
            Op::Select(c, a, b) => {
                let sz = sz_of(ty);
                let ka = self.konst(a);
                let kb = self.konst(b);
                let all1 = full.then_some(ty.mask());
                let is_add1 = |x: Value, y: Value| -> bool {
                    full && matches!(self.f.op(x), Op::Bin(BinOp::Add, l, r)
                        if (l == y && self.konst(r) == Some(1))
                            || (r == y && self.konst(l) == Some(1)))
                };
                let is_not = |x: Value, y: Value| -> bool {
                    full && matches!(self.f.op(x), Op::Un(UnOp::Not, u) if u == y)
                };
                let is_neg = |x: Value, y: Value| -> bool {
                    full && (matches!(self.f.op(x), Op::Un(UnOp::Neg, u) if u == y)
                        || matches!(self.f.op(x), Op::Bin(BinOp::Sub, z, u)
                            if u == y && self.konst(z) == Some(0)))
                };
                // Lower constant / unary-offset selects directly into `csinc`/`csinv`/`csneg`
                // without materialising `1`, `-1`, `x + 1`, `~x`, or `-x`.
                let (op, rn, rm, inv, z) = if ka == Some(0) && kb == Some(1) {
                    (CsOp::Csinc, ZR, ZR, false, true)
                } else if ka == Some(1) && kb == Some(0) {
                    (CsOp::Csinc, ZR, ZR, true, true)
                } else if all1.is_some() && ka == Some(0) && kb == all1 {
                    (CsOp::Csinv, ZR, ZR, false, true)
                } else if all1.is_some() && ka == all1 && kb == Some(0) {
                    (CsOp::Csinv, ZR, ZR, true, true)
                } else if is_add1(b, a) {
                    let ra = self.val(a)?;
                    (CsOp::Csinc, ra, ra, false, true)
                } else if is_add1(a, b) {
                    let rb = self.val(b)?;
                    (CsOp::Csinc, rb, rb, true, true)
                } else if is_not(b, a) {
                    let ra = self.val(a)?;
                    (CsOp::Csinv, ra, ra, false, true)
                } else if is_not(a, b) {
                    let rb = self.val(b)?;
                    (CsOp::Csinv, rb, rb, true, true)
                } else if is_neg(b, a) {
                    let ra = self.val(a)?;
                    (CsOp::Csneg, ra, ra, false, true)
                } else if is_neg(a, b) {
                    let rb = self.val(b)?;
                    (CsOp::Csneg, rb, rb, true, true)
                } else if kb == Some(1) {
                    let ra = self.val(a)?;
                    (CsOp::Csinc, ra, ZR, false, full || self.zx[a.0 as usize])
                } else if ka == Some(1) {
                    let rb = self.val(b)?;
                    (CsOp::Csinc, rb, ZR, true, full || self.zx[b.0 as usize])
                } else if all1.is_some() && kb == all1 {
                    let ra = self.val(a)?;
                    (CsOp::Csinv, ra, ZR, false, true)
                } else if all1.is_some() && ka == all1 {
                    let rb = self.val(b)?;
                    (CsOp::Csinv, rb, ZR, true, true)
                } else {
                    let ra = self.val(a)?;
                    let rb = self.val(b)?;
                    (
                        CsOp::Csel,
                        ra,
                        rb,
                        false,
                        full || (self.zx[a.0 as usize] && self.zx[b.0 as usize]),
                    )
                };
                let cond = self.cond_of(c)?;
                let d = self.new_v();
                self.emit(Inst::Csel {
                    op,
                    sz,
                    rd: d,
                    rn,
                    rm,
                    cond: if inv { cond.invert() } else { cond },
                });
                self.set(v, d, z);
            }
            Op::Flags {
                op: FlagOp::FCmp { .. },
                ..
            } => {
                // Compare here, in program order, for its MXCSR status bits.
                self.fcmp(v)?;
                if self.eager_flags[v.0 as usize] {
                    self.store_fcmp_pf_af(v)?;
                    self.mark_stored(v);
                }
            }
            Op::Flags {
                op: FlagOp::Logic,
                r,
                ..
            } if self.eager_flags[v.0 as usize] && !self.stored[v.0 as usize] => {
                // Narrow logic ops (e.g. `test al, al`) don't feed `flags_of`;
                // store PF once before any branch instead of in each exit.
                let rr = self.val(r)?;
                self.store_pf(rr);
                self.mark_stored(v);
            }
            Op::Flags { .. } | Op::FlagsMerge { .. } | Op::FlagsSel { .. } => {}
            Op::FBin {
                op,
                esz,
                scalar,
                a,
                b,
            } => {
                // Bit-exact `fmul vd.{4s,2d}, vn.{4s,2d}, vm.{s,d}[lane]` when `b` is a
                // single-lane broadcast (`a` stays `rn`, preserving dual-NaN payload order).
                if !scalar
                    && op == FOp::Mul
                    && matches!(esz, 2 | 3)
                    && let Some((src, lane)) = self.broadcast_lane_src(b, esz)
                {
                    let (ra, rsrc) = (self.val(a)?, self.val(src)?);
                    let d = self.new_q();
                    self.emit(Inst::FMulElem {
                        esz,
                        rd: d,
                        rn: ra,
                        rm: rsrc,
                        lane,
                    });
                    self.set(v, d, false);
                    return Ok(());
                }
                let (ra, rb) = (self.val(a)?, self.val(b)?);
                let d = if self.feat.afp {
                    let d = self.new_q();
                    // Scalar: FPCR.NEP keeps the other lanes of `rn` (= a).
                    self.emit(if scalar {
                        Inst::FScalar2 {
                            op: match op {
                                FOp::Add => FS2::Add,
                                FOp::Sub => FS2::Sub,
                                FOp::Mul => FS2::Mul,
                                FOp::Div => FS2::Div,
                                FOp::Min => FS2::Min,
                                FOp::Max => FS2::Max,
                                FOp::Addp => unreachable!(),
                            },
                            esz,
                            rd: d,
                            rn: ra,
                            rm: rb,
                        }
                    } else {
                        Inst::V3 {
                            op: match op {
                                FOp::Add => V3Op::Fadd,
                                FOp::Sub => V3Op::Fsub,
                                FOp::Mul => V3Op::Fmul,
                                FOp::Div => V3Op::Fdiv,
                                FOp::Min => V3Op::Fmin,
                                FOp::Max => V3Op::Fmax,
                                FOp::Addp => V3Op::Faddp,
                            },
                            esz,
                            rd: d,
                            rn: ra,
                            rm: rb,
                        }
                    });
                    d
                } else if scalar {
                    match op {
                        FOp::Min | FOp::Max => {
                            if self
                                .nzcv
                                .is_some_and(|(cur, _)| self.hot_direct_flag[cur.0 as usize])
                                && (!self.upper_zero(a, esz)
                                    || self.upper_zero(b, esz)
                                    || self.skip_upper_lane(v, esz))
                            {
                                // Scalar `fcmgt s/d` + `bsl`: exact lane-0 compare and
                                // IEEE-754 `#I`/`#D` exceptions with ZERO `NZCV` clobber
                                // when hardware `NZCV` is live (avoids `mrs`/`msr nzcv`).
                                let (x, y) = if op == FOp::Min { (rb, ra) } else { (ra, rb) };
                                let mask = self.new_q();
                                self.emit(Inst::FcmScalar {
                                    op: V3Op::Fcmgt,
                                    esz,
                                    rd: mask,
                                    rn: x,
                                    rm: y,
                                });
                                self.emit(Inst::Bsl {
                                    rd: mask,
                                    rn: ra,
                                    rm: rb,
                                });
                                self.insert_lane0_or_skip(v, a, esz, mask)?
                            } else {
                                let t = self.new_q();
                                self.emit(Inst::Fcmp {
                                    esz,
                                    signal: true,
                                    rn: ra,
                                    rm: rb,
                                });
                                self.emit(Inst::Fcsel {
                                    esz,
                                    rd: t,
                                    rn: ra,
                                    rm: rb,
                                    cond: if op == FOp::Min { Cond::Mi } else { Cond::Gt },
                                });
                                self.insert_lane0_or_skip(v, a, esz, t)?
                            }
                        }
                        _ => {
                            let t = self.new_q();
                            self.emit(Inst::FScalar2 {
                                op: match op {
                                    FOp::Add => FS2::Add,
                                    FOp::Sub => FS2::Sub,
                                    FOp::Mul => FS2::Mul,
                                    FOp::Div => FS2::Div,
                                    FOp::Min | FOp::Max | FOp::Addp => unreachable!(),
                                },
                                esz,
                                rd: t,
                                rn: ra,
                                rm: rb,
                            });
                            self.insert_lane0_or_skip(v, a, esz, t)?
                        }
                    }
                } else {
                    match op {
                        FOp::Min | FOp::Max => {
                            let (x, y) = if op == FOp::Min { (rb, ra) } else { (ra, rb) };
                            let mask = self.v3(V3Op::Fcmgt, esz, x, y);
                            if self.uses[a.0 as usize] == 1
                                && a != b
                                && matches!(self.f.op(a), Op::Param(..) | Op::GetXmm(_))
                                && !matches!(self.f.op(a), Op::GetXmm(x) if (self.written_xmm >> x) & 1 == 0)
                            {
                                let d = self.copy_q(a)?;
                                self.emit(Inst::Bif {
                                    rd: d,
                                    rn: rb,
                                    rm: mask,
                                });
                                d
                            } else if self.uses[b.0 as usize] == 1
                                && a != b
                                && matches!(self.f.op(b), Op::Param(..) | Op::GetXmm(_))
                                && !matches!(self.f.op(b), Op::GetXmm(x) if (self.written_xmm >> x) & 1 == 0)
                            {
                                let d = self.copy_q(b)?;
                                self.emit(Inst::Bit {
                                    rd: d,
                                    rn: ra,
                                    rm: mask,
                                });
                                d
                            } else {
                                self.emit(Inst::Bsl {
                                    rd: mask,
                                    rn: ra,
                                    rm: rb,
                                });
                                mask
                            }
                        }
                        _ => self.v3(
                            match op {
                                FOp::Add => V3Op::Fadd,
                                FOp::Sub => V3Op::Fsub,
                                FOp::Mul => V3Op::Fmul,
                                FOp::Div => V3Op::Fdiv,
                                FOp::Addp => V3Op::Faddp,
                                FOp::Min | FOp::Max => unreachable!(),
                            },
                            esz,
                            ra,
                            rb,
                        ),
                    }
                };
                self.set(v, d, false);
            }
            Op::FSqrt {
                esz,
                scalar,
                base,
                src,
            } => {
                let rs = self.val(src)?;
                let d = if scalar && self.feat.afp {
                    let break_dep = self.dead_upper_lane(v, esz) || self.upper_zero(base, esz);
                    let d = if break_dep {
                        self.movi(0, true)
                    } else {
                        self.copy_q(base)?
                    };
                    self.emit(Inst::FScalar1 {
                        op: FS1::Sqrt,
                        esz,
                        merge: true,
                        rd: d,
                        rn: rs,
                    });
                    d
                } else if scalar {
                    let t = self.new_q();
                    self.emit(Inst::FScalar1 {
                        op: FS1::Sqrt,
                        esz,
                        merge: false,
                        rd: t,
                        rn: rs,
                    });
                    self.insert_lane0_or_skip(v, base, esz, t)?
                } else {
                    let d = self.new_q();
                    self.emit(Inst::V2 {
                        op: V2Op::Fsqrt,
                        esz,
                        q: true,
                        rd: d,
                        rn: rs,
                    });
                    d
                };
                self.set(v, d, false);
            }
            Op::FRound {
                esz,
                scalar,
                imm,
                base,
                src,
            } => {
                // MXCSR mode: FRINTX (raises inexact) or FRINTI. A fixed mode:
                // FRINTN/M/P/Z, plus a FRINTX whose value is dropped, for the
                // inexact flag (being integral doesn't depend on the mode).
                let rs = self.val(src)?;
                let (op, op1, extra) = match (imm & 4 != 0, imm & 8 != 0, imm & 3) {
                    (true, false, _) => (V2Op::Frintx, FS1::Frintx, false),
                    (true, true, _) => (V2Op::Frinti, FS1::Frinti, false),
                    (false, quiet, m) => {
                        let (o, o1) = [
                            (V2Op::Frintn, FS1::Frintn),
                            (V2Op::Frintm, FS1::Frintm),
                            (V2Op::Frintp, FS1::Frintp),
                            (V2Op::Frintz, FS1::Frintz),
                        ][m as usize];
                        (o, o1, !quiet)
                    }
                };
                let d = if scalar {
                    let d = if self.feat.afp {
                        let break_dep = self.dead_upper_lane(v, esz) || self.upper_zero(base, esz);
                        let d = if break_dep {
                            self.movi(0, true)
                        } else {
                            self.copy_q(base)?
                        };
                        self.emit(Inst::FScalar1 {
                            op: op1,
                            esz,
                            merge: true,
                            rd: d,
                            rn: rs,
                        });
                        d
                    } else {
                        let t = self.new_q();
                        self.emit(Inst::FScalar1 {
                            op: op1,
                            esz,
                            merge: false,
                            rd: t,
                            rn: rs,
                        });
                        self.insert_lane0_or_skip(v, base, esz, t)?
                    };
                    if extra {
                        let t = if self.feat.afp {
                            self.movi(0, true)
                        } else {
                            self.new_q()
                        };
                        self.emit(Inst::FScalar1 {
                            op: FS1::Frintx,
                            esz,
                            merge: self.feat.afp,
                            rd: t,
                            rn: rs,
                        });
                    }
                    d
                } else {
                    let d = self.v2(op, esz, true, rs);
                    if extra {
                        self.v2(V2Op::Frintx, esz, true, rs);
                    }
                    d
                };
                self.set(v, d, false);
            }
            Op::FRecip {
                rsqrt,
                scalar,
                base,
                src,
            } => {
                let rs = self.val(src)?;
                // RPRES + `FPCR.AH` (armed for every FP region with AFP):
                // one 12-bit estimate, no flags, denormals and tiny results
                // flushed, rounding mode ignored, as x86 (`Features::rpres`).
                let d = if self.feat.afp && self.feat.rpres && scalar {
                    let op = if rsqrt { FS1::Frsqrte } else { FS1::Frecpe };
                    let break_dep = self.dead_upper_lane(v, 2) || self.upper_zero(base, 2);
                    let d = if break_dep {
                        self.movi(0, true)
                    } else {
                        self.copy_q(base)?
                    };
                    self.emit(Inst::FScalar1 {
                        op,
                        esz: 2,
                        merge: true,
                        rd: d,
                        rn: rs,
                    });
                    d
                } else {
                    let q = if self.feat.afp && self.feat.rpres {
                        let op = if rsqrt { V2Op::Frsqrte } else { V2Op::Frecpe };
                        self.v2(op, 2, true, rs)
                    } else {
                        self.recip_exact(rsqrt, scalar, rs)
                    };
                    if scalar {
                        if self.skip_upper_lane(v, 2) {
                            q
                        } else {
                            let d = self.copy_upper_base(base, 2)?;
                            self.emit(Inst::InsElem {
                                esz: 2,
                                rd: d,
                                di: 0,
                                rn: q,
                                si: 0,
                            });
                            d
                        }
                    } else {
                        q
                    }
                };
                self.set(v, d, false);
            }
            Op::FCvt { to, base, src } => {
                let rs = self.val(src)?;
                let d = if self.feat.afp {
                    let break_dep = self.dead_upper_lane(v, to) || self.upper_zero(base, to);
                    let d = if break_dep {
                        self.movi(0, true)
                    } else {
                        self.copy_q(base)?
                    };
                    self.emit(Inst::FScalar1 {
                        op: FS1::Cvt,
                        esz: 5 - to,
                        merge: true,
                        rd: d,
                        rn: rs,
                    });
                    d
                } else {
                    let t = self.new_q();
                    self.emit(Inst::FScalar1 {
                        op: FS1::Cvt,
                        esz: 5 - to,
                        merge: false,
                        rd: t,
                        rn: rs,
                    });
                    self.insert_lane0_or_skip(v, base, to, t)?
                };
                self.set(v, d, false);
            }
            Op::FFromInt { esz, base, v: x } => {
                let rx = self.val(x)?;
                let d = if self.feat.afp {
                    let break_dep = self.dead_upper_lane(v, esz) || self.upper_zero(base, esz);
                    let d = if break_dep {
                        self.movi(0, true)
                    } else {
                        self.copy_q(base)?
                    };
                    self.emit(Inst::Scvtf {
                        esz,
                        sz: sz_of(self.f.ty(x)),
                        merge: true,
                        rd: d,
                        rn: rx,
                    });
                    d
                } else {
                    let t = self.new_q();
                    self.emit(Inst::Scvtf {
                        esz,
                        sz: sz_of(self.f.ty(x)),
                        merge: false,
                        rd: t,
                        rn: rx,
                    });
                    self.insert_lane0_or_skip(v, base, esz, t)?
                };
                self.set(v, d, false);
            }
            Op::FToInt { esz, trunc, v: x } => {
                // FRINT32/64 give -2^(n-1) and IE for NaN and overflow, so
                // FCVTZS then yields the x86 integer indefinite. Under FPCR.NEP=1
                // (`afp`), break the false read dependency on `t` with zero-cycle `movi`.
                let rx = self.val(x)?;
                let t = if self.feat.afp {
                    self.movi(0, true)
                } else {
                    self.new_q()
                };
                let op = match (ty == Ty::I64, trunc) {
                    (false, true) => FS1::Frint32z,
                    (false, false) => FS1::Frint32x,
                    (true, true) => FS1::Frint64z,
                    (true, false) => FS1::Frint64x,
                };
                self.emit(Inst::FScalar1 {
                    op,
                    esz,
                    merge: self.feat.afp,
                    rd: t,
                    rn: rx,
                });
                let d = self.new_v();
                self.emit(Inst::Fcvtzs {
                    esz,
                    sz: sz_of(ty),
                    rd: d,
                    rn: t,
                });
                self.set(v, d, true);
            }
            Op::FCmpMask {
                pred,
                esz,
                scalar,
                a,
                b,
            } => {
                let d = self.fcmp_mask(v, pred, esz, scalar, a, b)?;
                self.set(v, d, false);
            }
            Op::FFma {
                op,
                esz,
                scalar,
                base,
                x,
                y,
                z,
            } => {
                let d = self.ffma(v, op, esz, scalar, base, x, y, z)?;
                self.set(v, d, false);
            }
            Op::FCvtPsToPh { imm, lo, hi } => {
                let d = self.fcvt_ps2ph(imm, lo, hi)?;
                self.set(v, d, false);
            }
            Op::FDenorm {
                kind,
                esz,
                scalar,
                a,
                b,
                store,
            } => {
                let d = self.denorm(kind, esz, scalar, a, b, store)?;
                if let Some(r) = d {
                    self.set(v, r, true);
                }
            }
            Op::FDenorm3 {
                op,
                esz,
                scalar,
                a,
                b,
                c,
                store,
            } => {
                let d = self.denorm3(op, esz, scalar, [a, b, c], store)?;
                if let Some(r) = d {
                    self.set(v, r, true);
                }
            }
            Op::FCheckXm {
                unmasked,
                scalar,
                de,
            } => self.fcheck_xm(v, unmasked, scalar, de)?,
            Op::GetX87Ctrl(c) => {
                if self.is_loop_x87_deferred_ctrl(v) {
                    return Ok(());
                }
                let off = x87_ctrl_off(c);
                let d = self.new_v();
                self.emit(Inst::Ld {
                    sz: x87_ctrl_msz(c),
                    rt: d,
                    rn: Reg::P(STATE),
                    off,
                    acq: false,
                });
                self.set(v, d, true);
            }
            Op::SetX87Ctrl(c, a) => {
                if self.is_loop_x87_deferred_set(v) {
                    return Ok(());
                }
                let ra = self.val(a)?;
                if c == X87Ctrl::FswSticky
                    && self.f.blocks.len() > 1
                    && self.region_x87.is_none()
                    && self.loop_info.is_none()
                {
                    let old = self.new_v();
                    self.emit(Inst::Ld {
                        sz: MSz::H,
                        rt: old,
                        rn: Reg::P(STATE),
                        off: state::X87_FSW as i32,
                        acq: false,
                    });
                    let ie = self.logimm(LogOp::And, Sz::W, old, 1);
                    let merged = self.alu(AluOp::Orr, Sz::W, ra, ie);
                    self.emit(Inst::St {
                        sz: MSz::H,
                        rt: merged,
                        rn: Reg::P(STATE),
                        off: state::X87_FSW as i32,
                        rel: false,
                    });
                } else {
                    self.emit(Inst::St {
                        sz: x87_ctrl_msz(c),
                        rt: ra,
                        rn: Reg::P(STATE),
                        off: x87_ctrl_off(c),
                        rel: false,
                    });
                }
            }
            Op::GetX87Ioc if !self.hot_live[v.0 as usize] && self.can_defer_ioc(v) => {}
            Op::GetX87Ioc => {
                let raw = self.new_v();
                if self.x87_fp.is_some() || self.pure_x87 {
                    self.emit(Inst::MrsFp {
                        reg: FpReg::Fpsr,
                        rd: raw,
                    });
                } else {
                    self.emit(Inst::Ld {
                        sz: MSz::H,
                        rt: raw,
                        rn: Reg::P(STATE),
                        off: state::X87_FSW as i32,
                        acq: false,
                    });
                }
                let ioc = self.logimm(LogOp::And, Sz::W, raw, 1);
                self.set(v, ioc, true);
            }
            Op::X87LeaveFp => {
                // `leaves_x87_fp(Op::X87LeaveFp)` already called `self.leave_x87_fp()`.
            }
            Op::GetX87St(idx) => {
                if self.x87_dreg[v.0 as usize].is_some() {
                    return Ok(());
                }
                if let Some((s, home)) = self.loop_x87_get_home(v) {
                    if let Some(d) = self.loop_x87_pinned[s as usize] {
                        self.set_x87_dreg(v, d);
                        return Ok(());
                    }
                    let d = self.new_q();
                    if let Reg::V(k) = d {
                        self.pinned.push((k, home));
                    }
                    self.loop_x87_pinned[s as usize] = Some(d);
                    self.set_x87_dreg(v, d);
                    return Ok(());
                }
                let (rn, off) = self.x87_st_addr(idx)?;
                if self.x87_fp_use[v.0 as usize] {
                    let qd = self.new_q();
                    self.emit(Inst::LdD { rt: qd, rn, off });
                    self.set_x87_dreg(v, qd);
                } else {
                    let d = self.new_v();
                    self.emit(Inst::Ld {
                        sz: MSz::X,
                        rt: d,
                        rn,
                        off,
                        acq: false,
                    });
                    self.set(v, d, true);
                }
            }
            Op::SetX87St { idx, v: x } => {
                if self.is_loop_x87_deferred_set(v) {
                    return Ok(());
                }
                self.emit_set_x87_st(idx, x)?;
            }
            Op::SetX87Assist { op, arg1, arg2 } => {
                let r1 = self.val(arg1)?;
                let r2 = self.val(arg2)?;
                let rop = self.mov_const(op as u64, Sz::W);
                self.emit(Inst::St {
                    sz: MSz::H,
                    rt: rop,
                    rn: Reg::P(STATE),
                    off: state::X87_ASSIST_OP as i32,
                    rel: false,
                });
                self.emit(Inst::St {
                    sz: MSz::X,
                    rt: r1,
                    rn: Reg::P(STATE),
                    off: state::X87_ASSIST_ARG as i32,
                    rel: false,
                });
                self.emit(Inst::St {
                    sz: MSz::X,
                    rt: r2,
                    rn: Reg::P(STATE),
                    off: state::X87_ASSIST_ARG2 as i32,
                    rel: false,
                });
            }
            Op::X87Bin { op, a, b } => {
                let fs2 = match op {
                    FOp::Add => FS2::Add,
                    FOp::Sub => FS2::Sub,
                    FOp::Mul => FS2::Mul,
                    FOp::Div => FS2::Div,
                    _ => return Err(Error::Internal("bad x87 binop".into())),
                };
                self.enter_x87_fp();
                let (qa, qb) = (self.val_d(a)?, self.val_d(b)?);
                let qd = self.new_q();
                self.emit(Inst::FScalar2 {
                    op: fs2,
                    esz: 3,
                    rd: qd,
                    rn: qa,
                    rm: qb,
                });
                self.set_x87_dreg(v, qd);
            }
            Op::X87Un { op, a } => match op {
                X87UnOp::Abs | X87UnOp::Neg if self.feat.afp => {
                    // `FPCR.AH = 1` keeps a NaN's sign in `fabs`/`fneg`; `fchs`/`fabs`
                    // flip or clear bit 63 of any value, so use integer bit ops.
                    let ra = self.val(a)?;
                    let r = if op == X87UnOp::Abs {
                        self.logimm(LogOp::And, Sz::X, ra, !(1u64 << 63))
                    } else {
                        self.logimm(LogOp::Eor, Sz::X, ra, 1u64 << 63)
                    };
                    self.set(v, r, true);
                }
                X87UnOp::Abs | X87UnOp::Neg => {
                    // Bitwise sign-bit ops never read FPCR or write FPSR.
                    let qa = self.val_d(a)?;
                    let qd = self.new_q();
                    self.emit(Inst::FScalar1 {
                        op: if op == X87UnOp::Abs {
                            FS1::Abs
                        } else {
                            FS1::Neg
                        },
                        esz: 3,
                        merge: false,
                        rd: qd,
                        rn: qa,
                    });
                    self.set_x87_dreg(v, qd);
                }
                X87UnOp::Sqrt | X87UnOp::RndInt => {
                    self.enter_x87_fp();
                    let qa = self.val_d(a)?;
                    let qd = self.new_q();
                    self.emit(Inst::FScalar1 {
                        op: if op == X87UnOp::Sqrt {
                            FS1::Sqrt
                        } else {
                            FS1::Frinti
                        },
                        esz: 3,
                        merge: false,
                        rd: qd,
                        rn: qa,
                    });
                    self.set_x87_dreg(v, qd);
                }
                X87UnOp::F32ToF64 => {
                    self.enter_x87_fp();
                    let qa = if let Op::Cast(Cast::Zext, l) = self.f.op(a)
                        && matches!(self.f.op(l), Op::Load { .. })
                        && let Some(q) = self.x87_dreg[l.0 as usize]
                    {
                        q
                    } else {
                        let ra = self.val(a)?;
                        let qa = self.new_q();
                        self.emit(Inst::FmovToV {
                            sz: Sz::W,
                            rd: qa,
                            rn: ra,
                        });
                        qa
                    };
                    let qd = self.new_q();
                    self.emit(Inst::FScalar1 {
                        op: FS1::Cvt,
                        esz: 2,
                        merge: false,
                        rd: qd,
                        rn: qa,
                    });
                    self.set_x87_dreg(v, qd);
                }
                X87UnOp::F64ToF32 => {
                    self.enter_x87_fp();
                    let qa = self.val_d(a)?;
                    let qd = self.new_q();
                    self.emit(Inst::FScalar1 {
                        op: FS1::Cvt,
                        esz: 3,
                        merge: false,
                        rd: qd,
                        rn: qa,
                    });
                    // `fcvt s` zeroes bits 32..: `val` gives the zero-extended
                    // f32 bits on demand; an `fst m32` stores `s` directly.
                    self.set_x87_dreg(v, qd);
                }
                X87UnOp::I64ToF64 => {
                    self.enter_x87_fp();
                    let ra = self.val(a)?;
                    let qd = self.new_q();
                    self.emit(Inst::Scvtf {
                        esz: 3,
                        sz: Sz::X,
                        merge: false,
                        rd: qd,
                        rn: ra,
                    });
                    self.set_x87_dreg(v, qd);
                }
                X87UnOp::F64ToI32 { trunc } | X87UnOp::F64ToI64 { trunc } => {
                    self.enter_x87_fp();
                    let is64 = matches!(op, X87UnOp::F64ToI64 { .. });
                    let qa = self.val_d(a)?;
                    let qt = self.new_q();
                    self.emit(Inst::FScalar1 {
                        op: match (is64, trunc) {
                            (false, true) => FS1::Frint32z,
                            (false, false) => FS1::Frint32x,
                            (true, true) => FS1::Frint64z,
                            (true, false) => FS1::Frint64x,
                        },
                        esz: 3,
                        merge: false,
                        rd: qt,
                        rn: qa,
                    });
                    let d = self.new_v();
                    self.emit(Inst::Fcvtzs {
                        esz: 3,
                        sz: if is64 { Sz::X } else { Sz::W },
                        rd: d,
                        rn: qt,
                    });
                    self.set(v, d, true);
                }
            },
            // Cold-only compares (FSW/AX/EFLAGS only stubs read) lower on demand in `val`.
            Op::X87Cmp { .. } | Op::X87CmpCond { .. } if !self.hot_live[v.0 as usize] => {}
            Op::X87CmpCond { a, b, signal, .. } => {
                self.enter_x87_fp();
                self.x87_fcmp(a, b, signal)?;
                if self.hot_uses[v.0 as usize] != 1 {
                    let c = self.cond_of(v)?;
                    let d = self.cset(c);
                    self.set(v, d, true);
                }
            }
            Op::X87Cmp { a, b, signal } => {
                self.enter_x87_fp();
                if self.hot_uses[v.0 as usize] == 0 {
                    // Kept solely for sticky `FPSR.IOC` (`FSW.IE`) side effect on NaN;
                    // any cold stub reading `v` materialises the `C3/C2/C0` bits on demand.
                    self.x87_fcmp(a, b, signal)?;
                } else {
                    self.lower_x87_cmp(v, a, b, signal)?;
                }
            }
            Op::FlagsBits(fl) => {
                let d = self.flags_bits(fl)?;
                self.set(v, d, true);
            }
            Op::Load { .. } if ty == Ty::V128 => {}
            Op::Store {
                addr, v: x, ord, ..
            } if self.f.ty(x) == Ty::V128 => {
                self.store_v128(addr, x, ord)?;
            }
            Op::Load { addr, ord, .. } if ord == Ordering::Tso && !self.feat.lrcpc2 => {
                let rn = self.val(addr)?;
                let rn = self.not_zr(rn);
                let d = self.new_v();
                self.emit_access(Inst::LdAcq {
                    sz: msz(ty),
                    rt: d,
                    rn,
                    rcpc: self.feat.lrcpc,
                });
                self.set(v, d, true);
            }
            Op::Store {
                addr, v: x, ord, ..
            } if ord == Ordering::Tso && !self.feat.lrcpc2 => {
                let rt = self.val(x)?;
                let rn = self.val(addr)?;
                let rn = self.not_zr(rn);
                self.emit_access(Inst::StRel {
                    sz: msz(self.f.ty(x)),
                    rt,
                    rn,
                });
            }
            Op::Load { addr, ord, .. }
                if matches!(ord, Ordering::Plain | Ordering::TsoSplit)
                    && self.x87_fp_use[v.0 as usize]
                    && matches!(ty, Ty::I32 | Ty::I64) =>
            {
                let bytes = ty.bits() / 8;
                let q = self.new_q();
                if let Some((rn, rm, ext, scaled)) = self.addr_reg_mode(addr, bytes)? {
                    self.emit_access(if ty == Ty::I32 {
                        Inst::LdRegS {
                            rt: q,
                            rn,
                            rm,
                            ext,
                            scaled,
                        }
                    } else {
                        Inst::LdRegD {
                            rt: q,
                            rn,
                            rm,
                            ext,
                            scaled,
                        }
                    });
                } else {
                    let (rn, off) = self.addr_mode(addr, bytes, true)?;
                    self.emit_access(if ty == Ty::I32 {
                        Inst::LdS { rt: q, rn, off }
                    } else {
                        Inst::LdD { rt: q, rn, off }
                    });
                }
                if ord == Ordering::TsoSplit {
                    self.emit(Inst::Dmb(Barrier::IshLd));
                }
                self.set_x87_dreg(v, q);
            }
            Op::Store {
                addr,
                v: x,
                ord: ord @ (Ordering::Plain | Ordering::TsoSplit),
                ..
            } if let Some((q, s32)) = self.fp_store_src(x)? => {
                let bytes = if s32 { 4 } else { 8 };
                if let Some((rn, rm, ext, scaled)) = self.addr_reg_mode(addr, bytes)? {
                    if ord == Ordering::TsoSplit {
                        self.emit(Inst::Dmb(Barrier::IshSt));
                    }
                    self.emit_access(if s32 {
                        Inst::StRegS {
                            rt: q,
                            rn,
                            rm,
                            ext,
                            scaled,
                        }
                    } else {
                        Inst::StRegD {
                            rt: q,
                            rn,
                            rm,
                            ext,
                            scaled,
                        }
                    });
                } else {
                    let (rn, off) = self.addr_mode(addr, bytes, true)?;
                    if ord == Ordering::TsoSplit {
                        self.emit(Inst::Dmb(Barrier::IshSt));
                    }
                    self.emit_access(if s32 {
                        Inst::StS { rt: q, rn, off }
                    } else {
                        Inst::StD { rt: q, rn, off }
                    });
                }
            }
            Op::Load {
                addr,
                ord: Ordering::TsoChecked,
                ..
            } => self.load_checked(v, addr, None)?,
            Op::Store {
                addr,
                v: x,
                ord: Ordering::TsoChecked,
                ..
            } => self.store_checked(addr, x)?,
            Op::Load { addr, ord, .. } => {
                let plain = matches!(ord, Ordering::Plain | Ordering::TsoSplit);
                let signed = self.sext_load[v.0 as usize];
                let bytes = ty.bits() / 8;
                let d = self.new_v();
                if plain && let Some((rn, rm, ext, scaled)) = self.addr_reg_mode(addr, bytes)? {
                    self.emit_access(Inst::LdReg {
                        sz: msz(ty),
                        signed,
                        rt: d,
                        rn,
                        rm,
                        ext,
                        scaled,
                    });
                } else {
                    let (rn, off) = self.addr_mode(addr, bytes, plain)?;
                    if let Some(wide) = signed {
                        self.emit_access(Inst::LdSigned {
                            sz: msz(ty),
                            wide,
                            rt: d,
                            rn,
                            off,
                            acq: !plain,
                        });
                    } else {
                        self.emit_access(Inst::Ld {
                            sz: msz(ty),
                            rt: d,
                            rn,
                            off,
                            acq: !plain,
                        });
                    }
                }
                if ord == Ordering::TsoSplit {
                    self.emit(Inst::Dmb(Barrier::IshLd));
                }
                self.set(v, d, true);
            }
            Op::Store {
                addr, v: x, ord, ..
            } => {
                let rt = self.val(x)?;
                let plain = matches!(ord, Ordering::Plain | Ordering::TsoSplit);
                let bytes = self.f.ty(x).bits() / 8;
                if plain && let Some((rn, rm, ext, scaled)) = self.addr_reg_mode(addr, bytes)? {
                    if ord == Ordering::TsoSplit {
                        self.emit(Inst::Dmb(Barrier::IshSt));
                    }
                    self.emit_access(Inst::StReg {
                        sz: msz(self.f.ty(x)),
                        rt,
                        rn,
                        rm,
                        ext,
                        scaled,
                    });
                } else {
                    let (rn, off) = self.addr_mode(addr, bytes, plain)?;
                    if ord == Ordering::TsoSplit {
                        // Every ordered guest load already emits LDAPR/LDAR or DMB ISHLD
                        // (ordering LD->ST), so DMB ISHST suffices for ST->ST before a
                        // plain store (matching store_v128/store_f64/rep_string).
                        self.emit(Inst::Dmb(Barrier::IshSt));
                    }
                    self.emit_access(Inst::St {
                        sz: msz(self.f.ty(x)),
                        rt,
                        rn,
                        off,
                        rel: !plain,
                    });
                }
            }
            Op::MaskMovQ { .. }
            | Op::Store256 { .. }
            | Op::CondLoad { .. }
            | Op::VMaskProbe { .. }
            | Op::VMaskStore { .. } => {}
            Op::Rmw { op, addr, v: x } => {
                self.need(self.feat.lse, "LSE (atomics)")?;
                let rs = self.val(x)?;
                let op = match op {
                    RmwOp::Add => AtOp::Add,
                    RmwOp::Clr => AtOp::Clr,
                    RmwOp::Or => AtOp::Set,
                    RmwOp::Xor => AtOp::Eor,
                    RmwOp::Swap => AtOp::Swp,
                };
                let rn = self.val(addr)?;
                let rn = self.not_zr(rn);
                let d = self.new_v();
                self.emit_access(Inst::Atomic {
                    op,
                    sz: msz(ty),
                    rs,
                    rt: d,
                    rn,
                });
                self.set(v, d, true);
            }
            Op::Cas {
                addr,
                expected,
                new,
            } => {
                self.need(self.feat.lse, "LSE (atomics)")?;
                // CASAL compares the low bits and overwrites `rs` with the old value.
                let re = self.val(expected)?;
                let rt = self.val(new)?;
                let rn = self.val(addr)?;
                let rn = self.not_zr(rn);
                let d = self.new_v();
                self.alu_to(AluOp::Orr, Sz::X, d, ZR, re, Shift::Lsl, 0);
                self.emit_access(Inst::Casal {
                    sz: msz(ty),
                    rs: d,
                    rt,
                    rn,
                });
                self.set(v, d, true);
            }
            Op::Cas128 {
                addr,
                expected,
                new,
            } => {
                let d = self.cas128(addr, expected, new)?;
                self.set(v, d, false);
            }
        }
        if self.f.x86 && self.wrap_guard_ends && !self.wrap_guard {
            match op {
                Op::Load { addr, .. } if ty != Ty::V128 => self.note_safe_32(addr),
                Op::Store { addr, .. }
                | Op::Rmw { addr, .. }
                | Op::Cas { addr, .. }
                | Op::Cas128 { addr, .. } => self.note_safe_32(addr),
                _ => {}
            }
        }
        Ok(())
    }

    /// CMPXCHG16B as an LDAXP/STLXP loop (CASP would need register pairs).
    /// The loop works in x16/x17 and defines no allocated register, so
    /// nothing the allocator frees mid-loop is reused before the back-edge:
    ///
    /// ```text
    /// loop: ldaxp x16, x17, [a]; eor x16, x16, e_lo; eor x17, x17, e_hi
    ///       cbnz x16, fail; cbnz x17, fail
    ///       stlxp w16, n_lo, n_hi, [a]; cbnz w16, loop
    ///       mov x16, e_lo; mov x17, e_hi; b done
    /// fail: eor x16, x16, e_lo; eor x17, x17, e_hi    // the old value
    ///       stlxp st, x16, x17, [a]; cbnz st, loop    // x86 writes it back
    /// done: d = x17:x16
    /// ```
    fn cas128(&mut self, addr: Value, expected: Value, new: Value) -> Result<Reg, Error> {
        let (re, rnew) = (self.val(expected)?, self.val(new)?);
        let ra = self.val(addr)?;
        let ra = self.not_zr(ra);
        let lane = |l: &mut Self, r: Reg, si: u8| {
            let d = l.new_v();
            l.emit(Inst::Umov {
                esz: 3,
                rd: d,
                rn: r,
                si,
            });
            d
        };
        let (e_lo, e_hi) = (lane(self, re, 0), lane(self, re, 1));
        let (n_lo, n_hi) = (lane(self, rnew, 0), lane(self, rnew, 1));
        let st = self.mov_const(0, Sz::W);
        let (x16, x17) = (Reg::P(SCRATCH0), Reg::P(SCRATCH1));
        let (top, fail, done) = (self.label(), self.label(), self.label());
        let eor =
            |l: &mut Self, r: Reg, e: Reg| l.alu_to(AluOp::Eor, Sz::X, r, r, e, Shift::Lsl, 0);
        let cbnz = |l: &mut Self, sz: Sz, rt: Reg, target: Label| {
            l.emit(Inst::Cbz {
                nz: true,
                sz,
                rt,
                target,
            })
        };
        self.out.push(MInst::Label(top));
        self.emit_access(Inst::Ldaxp {
            rt: x16,
            rt2: x17,
            rn: ra,
        });
        eor(self, x16, e_lo);
        eor(self, x17, e_hi);
        cbnz(self, Sz::X, x16, fail);
        cbnz(self, Sz::X, x17, fail);
        self.emit_access(Inst::Stlxp {
            rs: x16,
            rt: n_lo,
            rt2: n_hi,
            rn: ra,
        });
        cbnz(self, Sz::W, x16, top);
        self.alu_to(AluOp::Orr, Sz::X, x16, ZR, e_lo, Shift::Lsl, 0);
        self.alu_to(AluOp::Orr, Sz::X, x17, ZR, e_hi, Shift::Lsl, 0);
        self.emit(Inst::B(done));
        self.out.push(MInst::Label(fail));
        eor(self, x16, e_lo);
        eor(self, x17, e_hi);
        self.emit_access(Inst::Stlxp {
            rs: st,
            rt: x16,
            rt2: x17,
            rn: ra,
        });
        cbnz(self, Sz::W, st, top);
        self.out.push(MInst::Label(done));
        let d = self.new_q();
        self.emit(Inst::FmovToV {
            sz: Sz::X,
            rd: d,
            rn: x16,
        });
        self.emit(Inst::InsGpr {
            esz: 3,
            rd: d,
            di: 1,
            rn: x17,
        });
        Ok(d)
    }

    /// Extract `(addr, mask)` if `cond` is a 16-byte (`mask = 15`) or 32-byte (`mask = 31`)
    /// alignment trap test (`(addr & mask) != 0`).
    pub(super) fn aligned_check_addr(&self, cond: Value) -> Option<(Value, u8)> {
        let Op::Icmp(IntCc::Ne, x, y) = self.f.op(cond) else {
            return None;
        };
        let t = if self.konst(y) == Some(0) {
            x
        } else if self.konst(x) == Some(0) {
            y
        } else {
            return None;
        };
        let Op::Bin(BinOp::And, a, b) = self.f.op(t) else {
            return None;
        };
        if let Some(m) = self.konst(b).filter(|&k| k == 15 || k == 31) {
            Some((a, m as u8))
        } else {
            self.konst(a)
                .filter(|&k| k == 15 || k == 31)
                .map(|m| (b, m as u8))
        }
    }

    /// True if `cond` for a cold trap exit is proven `false` on this path
    /// (constant 0, or a 16/32-byte alignment check on an already-proven-aligned address).
    fn is_proven_false_trap(&self, cond: Value) -> bool {
        if self.konst(cond) == Some(0) {
            return true;
        }
        self.aligned_check_addr(cond).is_some_and(|(a, m)| {
            if m == 31 {
                self.is_aligned32(a)
            } else {
                self.is_aligned16(a)
            }
        })
    }

    /// Canonical mod-`(mask+1)` (`mask = 15` or `31`) additive decomposition
    /// `(const_mod, sorted (value_id, coeff_mod))` of integer expression `v`.
    pub(super) fn align_key(&self, v: Value, mask: u8) -> Option<AlignKey> {
        let modulus = mask + 1;
        let bits = modulus.trailing_zeros();
        let mut c_acc = 0u8;
        let mut terms = [(0u32, 0u8); 12];
        let mut n_terms = 0usize;
        let mut stack = [(Value(0), 0u8, 0u8); 32];
        stack[0] = (v, 1u8, 0u8);
        let mut sp = 1usize;
        while sp > 0 {
            sp -= 1;
            let (cur, scale, depth) = stack[sp];
            let scale = scale & mask;
            if scale == 0 {
                continue;
            }
            if depth >= 12 || n_terms >= 12 || sp + 2 > stack.len() {
                return None;
            }
            match self.f.op(cur) {
                Op::Const(k) => {
                    c_acc = c_acc.wrapping_add(((k as u8) & mask).wrapping_mul(scale)) & mask
                }
                Op::Bin(BinOp::Add, x, y) => {
                    stack[sp] = (x, scale, depth + 1);
                    stack[sp + 1] = (y, scale, depth + 1);
                    sp += 2;
                }
                Op::Bin(BinOp::Sub, x, y) => {
                    stack[sp] = (x, scale, depth + 1);
                    stack[sp + 1] = (y, modulus.wrapping_sub(scale) & mask, depth + 1);
                    sp += 2;
                }
                Op::Bin(BinOp::Shl, x, k) if let Some(s) = self.konst(k) => {
                    if s < bits as u64 {
                        stack[sp] = (x, (scale << s) & mask, depth + 1);
                        sp += 1;
                    }
                }
                Op::Bin(BinOp::Mul, x, k) if let Some(c) = self.konst(k) => {
                    stack[sp] = (x, scale.wrapping_mul((c as u8) & mask) & mask, depth + 1);
                    sp += 1;
                }
                Op::Bin(BinOp::Mul, k, x) if let Some(c) = self.konst(k) => {
                    stack[sp] = (x, scale.wrapping_mul((c as u8) & mask) & mask, depth + 1);
                    sp += 1;
                }
                Op::Bin(BinOp::And, a, b)
                    if self
                        .konst(a)
                        .or_else(|| self.konst(b))
                        .is_some_and(|k| (k as u8) & mask == 0) => {}
                Op::Cast(Cast::Zext | Cast::Sext, x) if self.f.ty(x).bits() >= bits => {
                    stack[sp] = (x, scale, depth + 1);
                    sp += 1;
                }
                Op::Cast(Cast::Trunc, x) if self.f.ty(cur).bits() >= bits => {
                    stack[sp] = (x, scale, depth + 1);
                    sp += 1;
                }
                _ => {
                    terms[n_terms] = (cur.0, scale);
                    n_terms += 1;
                }
            }
        }
        terms[..n_terms].sort_unstable_by_key(|t| t.0);
        let mut merged = [(0u32, 0u8); 12];
        let mut n_merged = 0usize;
        for &(id, coeff) in &terms[..n_terms] {
            if n_merged > 0 && merged[n_merged - 1].0 == id {
                merged[n_merged - 1].1 = (merged[n_merged - 1].1 + coeff) & mask;
            } else {
                merged[n_merged] = (id, coeff);
                n_merged += 1;
            }
        }
        let mut out_len = 0usize;
        for i in 0..n_merged {
            if merged[i].1 != 0 {
                merged[out_len] = merged[i];
                out_len += 1;
            }
        }
        Some(AlignKey {
            c: c_acc & mask,
            len: out_len as u8,
            terms: merged,
        })
    }

    /// Record that `cond` was NOT taken, marking any `a & 15 != 0` or `a & 31 != 0`
    /// operand (and any base differing from it by a multiple of 16/32) aligned.
    fn note_not_taken_aligned16(&mut self, cond: Value) {
        if let Some((a, mask)) = self.aligned_check_addr(cond) {
            if let Some(key) = self.align_key(a, 15)
                && !key.is_empty()
                && !self.aligned16_keys.contains(&key)
            {
                self.aligned16_keys.push(key);
            }
            if mask == 31
                && let Some(key) = self.align_key(a, 31)
                && !key.is_empty()
                && !self.aligned32_keys.contains(&key)
            {
                self.aligned32_keys.push(key);
            }
            let mut v = a;
            for _ in 0..8 {
                if self.undo_active && !self.aligned16[v.0 as usize] {
                    self.undo_a16.push(v.0);
                }
                self.aligned16[v.0 as usize] = true;
                match self.f.op(v) {
                    Op::Bin(BinOp::Add | BinOp::Sub, x, c)
                        if self.konst(c).is_some_and(|k| k & 15 == 0) =>
                    {
                        v = x;
                    }
                    Op::Bin(BinOp::Add, c, x) if self.konst(c).is_some_and(|k| k & 15 == 0) => {
                        v = x;
                    }
                    _ => break,
                }
            }
            if mask == 31 {
                let mut v = a;
                for _ in 0..8 {
                    if self.undo_active && !self.aligned32[v.0 as usize] {
                        self.undo_a32.push(v.0);
                    }
                    self.aligned32[v.0 as usize] = true;
                    match self.f.op(v) {
                        Op::Bin(BinOp::Add | BinOp::Sub, x, c)
                            if self.konst(c).is_some_and(|k| k & 31 == 0) =>
                        {
                            v = x;
                        }
                        Op::Bin(BinOp::Add, c, x) if self.konst(c).is_some_and(|k| k & 31 == 0) => {
                            v = x;
                        }
                        _ => break,
                    }
                }
            }
        }
    }

    fn is_aligned16(&self, v: Value) -> bool {
        if let Some(key) = self.align_key(v, 15) {
            if key.c == 0 && key.is_empty() {
                return true;
            }
            if self.aligned16_keys.contains(&key) {
                return true;
            }
        }
        self.is_aligned16_depth(v, 8)
    }

    fn is_aligned32(&self, v: Value) -> bool {
        if let Some(key) = self.align_key(v, 31) {
            if key.c == 0 && key.is_empty() {
                return true;
            }
            if self.aligned32_keys.contains(&key) {
                return true;
            }
        }
        self.is_aligned32_depth(v, 8)
    }

    fn is_aligned32_depth(&self, mut v: Value, depth: u8) -> bool {
        for _ in 0..depth {
            if self.aligned32[v.0 as usize] {
                return true;
            }
            match self.f.op(v) {
                Op::Const(k) => return k & 31 == 0,
                Op::Bin(BinOp::And, _, c) | Op::Bin(BinOp::And, c, _)
                    if self.konst(c).is_some_and(|k| k & 31 == 0) =>
                {
                    return true;
                }
                Op::Bin(BinOp::Shl, _, c) if self.konst(c).is_some_and(|k| k >= 5) => {
                    return true;
                }
                Op::Bin(BinOp::Add | BinOp::Sub, x, c)
                    if self.konst(c).is_some_and(|k| k & 31 == 0) =>
                {
                    v = x;
                }
                Op::Bin(BinOp::Add, c, x) if self.konst(c).is_some_and(|k| k & 31 == 0) => {
                    v = x;
                }
                Op::Bin(BinOp::Add | BinOp::Sub, x, y) if depth >= 2 => {
                    return self.is_aligned32_depth(x, depth / 2)
                        && self.is_aligned32_depth(y, depth / 2);
                }
                _ => return false,
            }
        }
        false
    }

    fn is_aligned16_depth(&self, mut v: Value, depth: u8) -> bool {
        for _ in 0..depth {
            if self.aligned16[v.0 as usize] {
                return true;
            }
            match self.f.op(v) {
                Op::Const(k) => return k & 15 == 0,
                Op::Bin(BinOp::And, _, c) | Op::Bin(BinOp::And, c, _)
                    if self.konst(c).is_some_and(|k| k & 15 == 0) =>
                {
                    return true;
                }
                Op::Bin(BinOp::Shl, _, c) if self.konst(c).is_some_and(|k| k >= 4) => {
                    return true;
                }
                Op::Bin(BinOp::Add | BinOp::Sub, x, c)
                    if self.konst(c).is_some_and(|k| k & 15 == 0) =>
                {
                    v = x;
                }
                Op::Bin(BinOp::Add, c, x) if self.konst(c).is_some_and(|k| k & 15 == 0) => {
                    v = x;
                }
                Op::Bin(BinOp::Add | BinOp::Sub, x, y) if depth >= 2 => {
                    return self.is_aligned16_depth(x, depth / 2)
                        && self.is_aligned16_depth(y, depth / 2);
                }
                _ => return false,
            }
        }
        false
    }

    /// `sp = sp ± gap` (`gap` a multiple of 4 KiB).
    fn sp_gap(&mut self, op: AddOp, gap: u32) {
        self.emit(Inst::AddImm {
            op,
            sz: Sz::X,
            rd: Reg::P(PReg::SP),
            rn: Reg::P(PReg::SP),
            imm12: (gap >> 12) as u16,
            lsl12: true,
        });
    }

    /// True if another [`Func::unwindless_gapped`] op follows in `rest` with
    /// only pure non-SP instructions (`GuestPc`, ALU, constants, non-RSP
    /// reads) in between AND its snapshot's `RSP` already satisfies
    /// [`Self::sync_sp_for_fault`] with `self.cur_sp`, allowing [`gapped`] to
    /// coalesce `sub/add sp` pairs without skipping an `RSP` sync.
    fn has_next_gapped_before_sp(&self, rest: &[Value]) -> bool {
        let mut next_snap = self.snap;
        for &u in rest {
            if self.f.unwindless_gapped.binary_search(&u).is_ok() {
                return match next_snap {
                    Some(si) => {
                        let want =
                            self.canonical_rsp(self.f.snapshots[si].1.gpr[Gpr::RSP.0 as usize]);
                        self.cur_sp
                            .is_some_and(|cur| matches!(self.sp_delta(want, cur), Some(0..=4096)))
                    }
                    None => self.snap.is_none(),
                };
            }
            let op = self.f.op(u);
            if let Op::GuestPc(pc) = op {
                next_snap = self.f.snapshots.iter().position(|(p, _)| *p == pc);
                continue;
            }
            if op.is_access() || op.has_effect() || matches!(op, Op::GetReg(Gpr(4))) {
                return false;
            }
        }
        false
    }

    /// A store or atomic in [`Func::unwindless_gapped`], lowered as usual but
    /// with SP [`UNWINDLESS_SP_GAP`] below guest RSP. A fault x86 wouldn't take
    /// (a write to a code page the SMC tracker holds read-only, a misaligned
    /// atomic) is handled as anywhere else, but Wine writes its exception
    /// frames below the gap instead of over the data code without unwind info
    /// keeps just below RSP: Denuvo in Jurassic World Evolution 2 rewrites its
    /// code byte by byte (`mov [r14], r8b`) and swaps with `[rax-0x574]`,
    /// `rax = rsp | k`. Its recovery stub moves SP back first. Safe because no
    /// operand reads SP: `GetReg(RSP)` copies it in program order and nothing
    /// is rematerialized from it. Contiguous gapped ops in one basic block with
    /// compatible `RSP` share a single `sub/add sp` bracket.
    fn gapped(&mut self, v: Value, snap: Option<usize>, rest: &[Value]) -> Result<(), Error> {
        if !self.sp_gapped {
            self.sync_sp_for_snap(snap)?;
            self.sp_gap(AddOp::Sub, UNWINDLESS_SP_GAP);
            self.sp_gapped = true;
        } else if let Some(si) = snap {
            let want = self.canonical_rsp(self.f.snapshots[si].1.gpr[Gpr::RSP.0 as usize]);
            debug_assert!(
                self.cur_sp
                    .is_some_and(|cur| matches!(self.sp_delta(want, cur), Some(0..=4096))),
                "gapped SP coalescing crossed an unsynced RSP change"
            );
        }
        let r = match self.f.op(v) {
            Op::SyncSp(a) => self.lower_sync_sp(a, rest),
            Op::MaskMovQ {
                addr,
                data,
                mask,
                ord,
            } => self.maskmovq(addr, data, mask, ord, snap),
            Op::Store256 { addr, lo, hi, ord } => self.store256(addr, lo, hi, ord, snap),
            Op::VMaskProbe { addr, mask, esz } => self.vmask_probe(addr, mask, esz, snap),
            Op::VMaskStore {
                addr,
                mask,
                data,
                esz,
                ord,
            } => self.vmask_store(addr, mask, data, esz, ord, snap),
            _ => {
                let l = snap.map(|_| self.label());
                self.fault = l;
                let r = self.inst_body(v);
                self.fault = None;
                if r.is_ok()
                    && let (Some(l), Some(si)) = (l, snap)
                {
                    self.fault_stub_idx(l, si)?;
                }
                r
            }
        };
        r?;
        if !self.has_next_gapped_before_sp(rest) {
            self.sp_gap(AddOp::Add, UNWINDLESS_SP_GAP);
            self.sp_gapped = false;
        }
        Ok(())
    }

    /// `v` is the all-zero V128 constant ([`Op::VFromInt`] of 0).
    pub(super) fn is_zero_v128(&self, v: Value) -> bool {
        matches!(self.f.op(v), Op::VFromInt(z) if self.f.op(z) == Op::Const(0))
            || matches!(
                self.f.op(v),
                Op::VBin(
                    VOp::Xor | VOp::AndNot | VOp::Sub(_) | VOp::SubSat { .. },
                    a,
                    b
                ) if a == b
            )
    }

    /// `strb wzr, [x28, #YMM_CLEAN]`: a possibly nonzero `ymm_hi` was stored.
    pub(super) fn ymm_dirty(&mut self) {
        self.emit(Inst::St {
            sz: MSz::B,
            rt: ZR,
            rn: Reg::P(STATE),
            off: state::YMM_CLEAN as i32,
            rel: false,
        });
    }

    /// Store zero to the `ymm_hi` halves in `mask`. `lazy`: skip it all when
    /// `CpuState.ymm_clean` says every half is zero already (`ldrb; cbz dirty`
    /// = 8 B hot; the 16 `stp` zeroing body lives out of line in `self.stubs`).
    /// When `mask` covers all 16, mark the state clean. Only x16/x17 and `xzr`,
    /// so nothing the register allocator places sits behind the branch; NZCV
    /// is untouched.
    pub(super) fn zero_ymm_hi(&mut self, mask: u16, lazy: bool) {
        let x16 = Reg::P(SCRATCH0);
        let x17 = Reg::P(SCRATCH1);
        if lazy {
            let dirty = self.label();
            let done = self.label();
            self.emit(Inst::Ld {
                sz: MSz::B,
                rt: x17,
                rn: Reg::P(STATE),
                off: state::YMM_CLEAN as i32,
                acq: false,
            });
            self.emit(Inst::Cbz {
                nz: false,
                sz: Sz::W,
                rt: x17,
                target: dirty,
            });
            self.out.push(MInst::Label(done));
            self.stubs.push(MInst::Label(dirty));
            self.stubs.push(MInst::I(Inst::AddImm {
                op: AddOp::Add,
                sz: Sz::X,
                rd: x17,
                rn: Reg::P(STATE),
                imm12: state::YMM_HI as u16,
                lsl12: false,
            }));
            for i in (0..16).filter(|i| mask & 1 << i != 0) {
                self.stubs.push(MInst::I(Inst::StpX {
                    rt: ZR,
                    rt2: ZR,
                    rn: x17,
                    off: 16 * i,
                }));
            }
            if mask == u16::MAX {
                self.stubs.push(MInst::I(Inst::MovWide {
                    op: MovOp::Z,
                    sz: Sz::W,
                    rd: x16,
                    imm16: 1,
                    hw: 0,
                }));
                self.stubs.push(MInst::I(Inst::St {
                    sz: MSz::B,
                    rt: x16,
                    rn: Reg::P(STATE),
                    off: state::YMM_CLEAN as i32,
                    rel: false,
                }));
            }
            self.stubs.push(MInst::I(Inst::B(done)));
            return;
        }
        self.emit(Inst::AddImm {
            op: AddOp::Add,
            sz: Sz::X,
            rd: x17,
            rn: Reg::P(STATE),
            imm12: state::YMM_HI as u16,
            lsl12: false,
        });
        for i in (0..16).filter(|i| mask & 1 << i != 0) {
            self.emit(Inst::StpX {
                rt: ZR,
                rt2: ZR,
                rn: x17,
                off: 16 * i,
            });
        }
        if mask == u16::MAX {
            self.emit(Inst::MovWide {
                op: MovOp::Z,
                sz: Sz::W,
                rd: x16,
                imm16: 1,
                hw: 0,
            });
            self.emit(Inst::St {
                sz: MSz::B,
                rt: x16,
                rn: Reg::P(STATE),
                off: state::YMM_CLEAN as i32,
                rel: false,
            });
        }
    }

    /// No op clears MXCSR status flags: PE, once seen set, stays set to the
    /// region's end (every other op only adds flags or puts FPSR back).
    fn fp_status_is_sticky(f: &Func) -> bool {
        !f.blocks.iter().any(|b| {
            b.insts
                .iter()
                .any(|&v| matches!(f.op(v), Op::SetMxcsr(_) | Op::FCheckXm { .. }))
        })
    }

    /// The region computes RCP*/RSQRT* without RPRES ([`Lower::recip_exact`])
    /// in a block `in_loop` selects, and can keep [`Lower::fp_status`].
    pub(super) fn wants_fp_status(&self, in_loop: &[bool]) -> bool {
        self.fp_status_sticky
            && !(self.feat.afp && self.feat.rpres)
            && self.f.blocks.iter().zip(in_loop).any(|(b, &l)| {
                l && b
                    .insts
                    .iter()
                    .any(|&v| self.live(v) && matches!(self.f.op(v), Op::FRecip { .. }))
            })
    }

    /// Load [`Lower::fp_status`]: `CpuState.mxcsr` holds every flag folded at
    /// an exit, so its PE is set only if the guest's is.
    pub(super) fn load_fp_status(&mut self) -> Reg {
        let r = self.new_v();
        self.emit(Inst::Ld {
            sz: MSz::W,
            rt: r,
            rn: Reg::P(STATE),
            off: state::MXCSR as i32,
            acq: false,
        });
        if self.fp_status_sticky && !self.undo_active {
            self.fp_status = Some(r);
        }
        r
    }

    /// A `W` register with bit 31 set unless `1/x` (or `1/sqrt(x)`) of every
    /// lane used can raise nothing but IXC: `x` is a positive normal for
    /// `rsqrt`; `2^-126 <= |x| < 2^126` for the reciprocal, whose result is
    /// then normal too. The other bits are unspecified.
    fn recip_special(&mut self, rsqrt: bool, scalar: bool, rs: Reg) -> Reg {
        if !scalar {
            // `e = x >> 23` (sign and exponent), or the exponent alone; the
            // unsigned `e - 1` is at most 253 (251) for the inputs above.
            let (x, amt, max) = if rsqrt {
                (rs, 23, 253)
            } else {
                (self.vshift(VSh::Shl, 2, rs, 1), 24, 251)
            };
            let e = self.vshift(VSh::Ushr, 2, x, amt);
            let m1 = self.movi(!0, true);
            let e = self.v3(V3Op::Add, 2, e, m1);
            let lim = self.new_q();
            self.emit(Inst::Movi32 { rd: lim, imm: max });
            let bad = self.v3(V3Op::Cmhi, 2, e, lim);
            let any = self.v2(V2Op::Umaxv, 2, true, bad);
            let r = self.new_v();
            self.emit(Inst::FmovFromV {
                sz: Sz::W,
                rd: r,
                rn: any,
            });
            return r;
        }
        let bits = self.new_v();
        self.emit(Inst::FmovFromV {
            sz: Sz::W,
            rd: bits,
            rn: rs,
        });
        let addsub = |s: &mut Self, op: AddOp, rn: Reg, imm12: u16, lsl12: bool| {
            let rd = s.new_v();
            s.emit(Inst::AddImm {
                op,
                sz: Sz::W,
                rd,
                rn,
                imm12,
                lsl12,
            });
            rd
        };
        let r = self.new_v();
        if rsqrt {
            // `bits - 2^23` is negative below the normals, `bits + 2^23` from
            // infinity up; for a negative `x` one of them always is.
            let lo = addsub(self, AddOp::Sub, bits, 0x800, true);
            let hi = addsub(self, AddOp::Add, bits, 0x800, true);
            self.alu_to(AluOp::Orr, Sz::W, r, lo, hi, Shift::Lsl, 0);
        } else {
            // `e - 1` is negative for `e == 0`; bit 8 of `e + 3` is set for `e >= 253`.
            let e = self.ubfx(Sz::W, bits, 23, 8);
            let lo = addsub(self, AddOp::Sub, e, 1, false);
            let hi = addsub(self, AddOp::Add, e, 3, false);
            self.alu_to(AluOp::Orr, Sz::W, r, lo, hi, Shift::Lsl, 23);
        }
        r
    }

    /// Exact `1/x` or `1/sqrt(x)` (scalar `s` when `scalar`, else `.4s`)
    /// without a trace in the status flags: x86 raises none for RCP*/RSQRT*.
    ///
    /// `fdiv`/`fsqrt` do, but for ordinary inputs ([`Lower::recip_special`])
    /// only IXC, which changes nothing once the guest's sticky PE is set. So
    /// the hot path is the plain operations behind one check, and FPSR (`mrs`
    /// waits for all FP work in flight) is only read out of line: first to
    /// learn PE, then, if the inputs or a clear PE need it, to put FPSR back.
    fn recip_exact(&mut self, rsqrt: bool, scalar: bool, rs: Reg) -> Reg {
        let (x16, x17) = (Reg::P(SCRATCH0), Reg::P(SCRATCH1));
        let status = match self.fp_status {
            Some(r) => r,
            None => self.load_fp_status(),
        };
        let one = |s: &mut Self| {
            let k = s.mov_const(0x3f80_0000, Sz::W);
            let one = s.new_q();
            s.emit(if scalar {
                Inst::FmovToV {
                    sz: Sz::W,
                    rd: one,
                    rn: k,
                }
            } else {
                Inst::DupGpr {
                    esz: 2,
                    rd: one,
                    rn: k,
                }
            });
            one
        };
        // Lanes a program doesn't use are often +0 (a scalar load, `w`), and
        // `1/0` raises DZC every time: divide by 1 there, then turn the 1.0
        // (0x3f80_0000) into +inf (0x7f80_0000) by or-ing its bits in.
        let packed = (!scalar).then(|| {
            let one = one(self);
            let zero = self.v2(V2Op::Cmeq0, 2, true, rs);
            let fill = self.vlog(VLog::And, zero, one);
            (one, zero, self.vlog(VLog::Orr, rs, fill))
        });
        let rs = packed.map_or(rs, |p| p.2);
        let special = self.recip_special(rsqrt, scalar, rs);
        let (protect, run, restore, done) =
            (self.label(), self.label(), self.label(), self.label());
        // x17 != 0: `special`, or PE (bit 5) not known set. `special` and
        // `status` are read last before the branch, so both are in registers
        // where the cold path reads them (and it defines no other).
        let check = |s: &mut Self| {
            s.alu_to(AluOp::Orn, Sz::W, x17, special, status, Shift::Lsl, 26);
            s.emit(Inst::Bitfield {
                op: BfOp::Ubfm,
                sz: Sz::W,
                rd: x17,
                rn: x17,
                immr: 31,
                imms: 31,
            });
        };
        check(self);
        self.emit(Inst::Cbz {
            nz: true,
            sz: Sz::W,
            rt: x17,
            target: protect,
        });
        self.out.push(MInst::TrapBegin);
        self.out.push(MInst::Label(protect));
        // FPSR.IXC (bit 4) is PE too: add it to `status`, then look again.
        self.emit(Inst::MrsFp {
            reg: FpReg::Fpsr,
            rd: x16,
        });
        self.alu_to(AluOp::Orr, Sz::W, x17, x16, status, Shift::Lsr, 1);
        self.emit(Inst::Bitfield {
            op: BfOp::Ubfm,
            sz: Sz::W,
            rd: x17,
            rn: x17,
            immr: 4,
            imms: 4,
        });
        self.emit(Inst::Bitfield {
            op: BfOp::Bfm,
            sz: Sz::W,
            rd: status,
            rn: x17,
            immr: 27,
            imms: 0,
        });
        check(self);
        self.emit(Inst::B(run));
        self.out.push(MInst::TrapEnd);
        self.out.push(MInst::Label(run));

        let q = if let Some((one, zero, _)) = packed {
            let t = if rsqrt {
                self.v2(V2Op::Fsqrt, 2, true, rs)
            } else {
                rs
            };
            let q = self.v3(V3Op::Fdiv, 2, one, t);
            let inf = self.vshift(VSh::Shl, 2, zero, 24);
            let inf = self.vshift(VSh::Ushr, 2, inf, 1);
            self.vlog(VLog::Orr, q, inf)
        } else {
            let one = one(self);
            let t = if rsqrt {
                let s = self.new_q();
                self.emit(Inst::FScalar1 {
                    op: FS1::Sqrt,
                    esz: 2,
                    merge: false,
                    rd: s,
                    rn: rs,
                });
                s
            } else {
                rs
            };
            let d = self.new_q();
            self.emit(Inst::FScalar2 {
                op: FS2::Div,
                esz: 2,
                rd: d,
                rn: one,
                rm: t,
            });
            d
        };
        self.emit(Inst::Cbz {
            nz: true,
            sz: Sz::W,
            rt: x17,
            target: restore,
        });
        self.out.push(MInst::TrapBegin);
        self.out.push(MInst::Label(restore));
        self.emit(Inst::MrsFp {
            reg: FpReg::Fpsr,
            rd: x17,
        });
        self.alu_to(AluOp::Eor, Sz::X, x17, x17, x16, Shift::Lsl, 0);
        self.emit(Inst::Cbz {
            nz: false,
            sz: Sz::X,
            rt: x17,
            target: done,
        });
        self.emit(Inst::MsrFp {
            reg: FpReg::Fpsr,
            rn: x16,
        });
        self.emit(Inst::B(done));
        self.out.push(MInst::TrapEnd);
        self.out.push(MInst::Label(done));
        q
    }

    /// x16 nonzero when a scalar access at `[rn, #off]` may take an alignment
    /// fault. With LSE2 (`ldapur`/`stlur` fault only across 16 bytes) that is
    /// exactly the 16-byte crossing, `((addr & 15) + bytes - 1) & 16`, so a
    /// misaligned access inside a granule stays on the fast path; without it,
    /// any misalignment, `addr & (bytes - 1)`. Uses `rn` before the caller's
    /// branch, so it sits in a register on both paths. NZCV is untouched.
    fn align_bits(&mut self, rn: Reg, off: i32, bytes: u32) {
        let x16 = Reg::P(SCRATCH0);
        let granule = if self.feat.lse2 { 16 } else { bytes as i32 };
        let base = if off % granule == 0 {
            rn
        } else {
            // Only the low bits matter: `off mod granule` keeps them.
            let k = off.rem_euclid(granule) as u16;
            self.emit(Inst::AddImm {
                op: AddOp::Add,
                sz: Sz::X,
                rd: x16,
                rn,
                imm12: k,
                lsl12: false,
            });
            x16
        };
        if !self.feat.lse2 {
            self.emit(Inst::LogImm {
                op: LogOp::And,
                sz: Sz::X,
                rd: x16,
                rn: base,
                imm: u64::from(bytes - 1),
            });
            return;
        }
        self.emit(Inst::LogImm {
            op: LogOp::And,
            sz: Sz::X,
            rd: x16,
            rn: base,
            imm: 15,
        });
        self.emit(Inst::AddImm {
            op: AddOp::Add,
            sz: Sz::X,
            rd: x16,
            rn: x16,
            imm12: (bytes - 1) as u16,
            lsl12: false,
        });
        self.emit(Inst::LogImm {
            op: LogOp::And,
            sz: Sz::X,
            rd: x16,
            rn: x16,
            imm: 16,
        });
    }

    /// A [`Ordering::TsoChecked`] scalar load, which never takes an alignment
    /// fault: `ldapur` when it can't fault ([`Self::align_bits`]), else (out
    /// of line) the `TsoSplit` form `ldur; dmb ishld`. Both paths load into x17
    /// and `mov d, x17` follows the join, so the register state is the same on
    /// both; each access gets its own recovery stub, allocated on the state
    /// right after it (the same on both paths: only x16/x17 change).
    fn load_checked(&mut self, v: Value, addr: Value, snap: Option<usize>) -> Result<(), Error> {
        let ty = self.f.ty(v);
        let bytes = ty.bits() / 8;
        let (rn, off) = self.addr_mode(addr, bytes, false)?;
        let x16 = Reg::P(SCRATCH0);
        let x17 = Reg::P(SCRATCH1);
        self.align_bits(rn, off, bytes);
        let slow = self.label();
        let done = self.label();
        self.emit(Inst::Cbz {
            nz: true,
            sz: Sz::X,
            rt: x16,
            target: slow,
        });
        let fl_slow = snap.map(|_| self.label());
        self.out.push(MInst::TrapBegin);
        self.out.push(MInst::Label(slow));
        self.fault = fl_slow;
        self.emit_access(Inst::Ld {
            sz: msz(ty),
            rt: x17,
            rn,
            off,
            acq: false,
        });
        self.fault = None;
        self.emit(Inst::Dmb(Barrier::IshLd));
        self.emit(Inst::B(done));
        self.out.push(MInst::TrapEnd);
        if let (Some(fl), Some(si)) = (fl_slow, snap) {
            self.fault_stub_idx(fl, si)?;
        }
        let fl_fast = snap.map(|_| self.label());
        self.fault = fl_fast;
        self.emit_access(Inst::Ld {
            sz: msz(ty),
            rt: x17,
            rn,
            off,
            acq: true,
        });
        self.fault = None;
        if let (Some(fl), Some(si)) = (fl_fast, snap) {
            self.fault_stub_idx(fl, si)?;
        }
        self.out.push(MInst::Label(done));
        let d = self.new_v();
        self.alu_to(AluOp::Orr, Sz::X, d, ZR, x17, Shift::Lsl, 0);
        self.set(v, d, true);
        Ok(())
    }

    /// A [`Ordering::TsoChecked`] scalar store: `stlur` when it can't fault
    /// ([`Self::align_bits`]), else (out of line) `dmb ishst; stur`. The value goes
    /// to x17 before the branch (in a register on both paths); both stores
    /// share the instruction's recovery stub, as nothing is defined here.
    fn store_checked(&mut self, addr: Value, x: Value) -> Result<(), Error> {
        let ty = self.f.ty(x);
        let bytes = ty.bits() / 8;
        let rt = self.val(x)?;
        let (rn, off) = self.addr_mode(addr, bytes, false)?;
        let x16 = Reg::P(SCRATCH0);
        let x17 = Reg::P(SCRATCH1);
        self.alu_to(AluOp::Orr, Sz::X, x17, ZR, rt, Shift::Lsl, 0);
        self.align_bits(rn, off, bytes);
        let slow = self.label();
        let done = self.label();
        self.emit(Inst::Cbz {
            nz: true,
            sz: Sz::X,
            rt: x16,
            target: slow,
        });
        self.out.push(MInst::TrapBegin);
        self.out.push(MInst::Label(slow));
        self.emit(Inst::Dmb(Barrier::IshSt));
        self.emit_access(Inst::St {
            sz: msz(ty),
            rt: x17,
            rn,
            off,
            rel: false,
        });
        self.emit(Inst::B(done));
        self.out.push(MInst::TrapEnd);
        self.emit_access(Inst::St {
            sz: msz(ty),
            rt: x17,
            rn,
            off,
            rel: true,
        });
        self.out.push(MInst::Label(done));
        Ok(())
    }

    /// Lower a 128-bit vector load. `Plain` emits a single `ldr q`; under strict
    /// TSO (`LRCPC2`), `ldr q; dmb ishld` outperforms `2 × ldapur + fmov + ins`
    /// by ~42% on M4 Pro (no GPR→NEON cross-domain hop or runtime alignment check)
    /// and saves 11 instructions in the code-size gate.
    fn load_v128(&mut self, addr: Value, ord: Ordering, snap: Option<usize>) -> Result<Reg, Error> {
        let reg_mode = self.addr_reg_mode(addr, 16)?;
        let (rn, off) = if reg_mode.is_none() {
            self.addr_mode(addr, 16, true)?
        } else {
            (ZR, 0)
        };
        let fl = snap.map(|_| self.label());
        self.fault = fl;
        let d = self.new_q();
        if let Some((rn, rm, ext, scaled)) = reg_mode {
            self.emit_access(Inst::LdRegQ {
                rt: d,
                rn,
                rm,
                ext,
                scaled,
            });
        } else {
            self.emit_access(Inst::LdQ { rt: d, rn, off });
        }
        self.fault = None;
        if ord != Ordering::Plain {
            self.emit(Inst::Dmb(Barrier::IshLd));
        }
        if let (Some(fl), Some(si)) = (fl, snap) {
            self.fault_stub_idx(fl, si)?;
        }
        Ok(d)
    }

    /// Lower a 128-bit vector store. Under TSO with LRCPC2, 16-byte-aligned stores
    /// use two pipelined 64-bit `stlur` release stores (avoiding store-queue-draining
    /// `dmb ishst`, which stalls streaming DRAM stores >10× on Apple Silicon, and safe
    /// for I3 since a 16B-aligned access cannot cross a 4 KiB page or 16B LSE2 granule);
    /// unaligned stores take a cold out-of-line `dmb ishst; str q`.
    fn store_v128(&mut self, addr: Value, x: Value, ord: Ordering) -> Result<(), Error> {
        let rt = self.val(x)?;
        // `str q`, or two `stlur x` at `off` and `off + 8` (below).
        let q = ord == Ordering::Plain || ord == Ordering::TsoSplit || !self.feat.lrcpc2;
        if q && let Some((rn, rm, ext, scaled)) = self.addr_reg_mode(addr, 16)? {
            if ord != Ordering::Plain {
                self.emit(Inst::Dmb(Barrier::IshSt));
            }
            self.emit_access(Inst::StRegQ {
                rt,
                rn,
                rm,
                ext,
                scaled,
            });
            return Ok(());
        }
        let (mut rn, mut off) = self.addr_mode(addr, 16, q)?;
        if ord == Ordering::Plain {
            self.emit_access(Inst::StQ { rt, rn, off });
            return Ok(());
        }
        if ord == Ordering::TsoSplit || !self.feat.lrcpc2 {
            // Every guest load already emits LDAPR/LDAR or DMB ISHLD (ordering LD->ST),
            // so DMB ISHST suffices for ST->ST before a plain vector store.
            self.emit(Inst::Dmb(Barrier::IshSt));
            self.emit_access(Inst::StQ { rt, rn, off });
            return Ok(());
        }
        if off > 247 {
            let r = self.val(addr)?;
            rn = self.not_zr(r);
            off = 0;
        }
        let x16 = Reg::P(SCRATCH0);
        let x17 = Reg::P(SCRATCH1);
        if self.is_aligned16(addr) {
            self.emit(Inst::FmovFromV {
                sz: Sz::X,
                rd: x17,
                rn: rt,
            });
            self.emit(Inst::Umov {
                esz: 3,
                rd: x16,
                rn: rt,
                si: 1,
            });
            self.emit_access(Inst::St {
                sz: MSz::X,
                rt: x17,
                rn,
                off,
                rel: true,
            });
            self.emit_access(Inst::St {
                sz: MSz::X,
                rt: x16,
                rn,
                off: off + 8,
                rel: true,
            });
            return Ok(());
        }
        // Emit `fmov` (uses `rt`) and `and` (uses `rn`) BEFORE `cbnz` so both
        // operands are guaranteed in physical registers at `TrapBegin`, keeping
        // the register-allocator state identical across both paths at `done`.
        let slow = self.label();
        let done = self.label();
        self.emit(Inst::FmovFromV {
            sz: Sz::X,
            rd: x17,
            rn: rt,
        });
        let check_reg = if off & 15 == 0 {
            rn
        } else {
            let (op, imm12) = if off >= 0 {
                (AddOp::Add, off as u16)
            } else {
                (AddOp::Sub, (-off) as u16)
            };
            self.emit(Inst::AddImm {
                op,
                sz: Sz::X,
                rd: x16,
                rn,
                imm12,
                lsl12: false,
            });
            x16
        };
        self.emit(Inst::LogImm {
            op: LogOp::And,
            sz: Sz::X,
            rd: x16,
            rn: check_reg,
            imm: 15,
        });
        self.emit(Inst::Cbz {
            nz: true,
            sz: Sz::X,
            rt: x16,
            target: slow,
        });
        self.out.push(MInst::TrapBegin);
        self.out.push(MInst::Label(slow));
        self.emit(Inst::Dmb(Barrier::IshSt));
        self.emit_access(Inst::StQ { rt, rn, off });
        self.emit(Inst::B(done));
        self.out.push(MInst::TrapEnd);
        self.emit(Inst::Umov {
            esz: 3,
            rd: x16,
            rn: rt,
            si: 1,
        });
        self.emit_access(Inst::St {
            sz: MSz::X,
            rt: x17,
            rn,
            off,
            rel: true,
        });
        self.emit_access(Inst::St {
            sz: MSz::X,
            rt: x16,
            rn,
            off: off + 8,
            rel: true,
        });
        self.out.push(MInst::Label(done));
        Ok(())
    }

    /// Group up to 4 contiguous unaligned `V128` TSO stores with identical mod-16
    /// alignment (`align_key(addr, 15)`) under ONE shared `and #15; cbnz` check and
    /// ONE cold `dmb ishst`, keeping per-store `FaultPoint` snapshots `I3`-exact.
    fn try_store_v128_group(
        &mut self,
        v0: Value,
        addr0: Value,
        x0: Value,
        snap0: Option<usize>,
        rest: &[Value],
    ) -> Result<bool, Error> {
        let Some(key0) = self.align_key(addr0, 15) else {
            return Ok(false);
        };
        if key0.is_empty() {
            return Ok(false);
        }
        let base_ready = |l: &Self, a: Value| -> bool {
            let mut cur = a;
            for _ in 0..4 {
                if l.vreg[cur.0 as usize].is_some()
                    || matches!(l.f.op(cur), Op::GetReg(Gpr::RSP) | Op::Const(_))
                {
                    return true;
                }
                match l.f.op(cur) {
                    Op::Bin(BinOp::Add, x, y) if l.konst(y).is_some() => cur = x,
                    Op::Bin(BinOp::Add, y, x) if l.konst(y).is_some() => cur = x,
                    Op::Bin(BinOp::Sub, x, y) if l.konst(y).is_some() => cur = x,
                    _ => return false,
                }
            }
            false
        };
        let sp0 =
            snap0.map(|si| self.canonical_rsp(self.f.snapshots[si].1.gpr[Gpr::RSP.0 as usize]));
        let mut group: [(Value, Value, Value, Option<usize>); 4] = [(v0, addr0, x0, snap0); 4];
        let mut count = 1usize;
        let mut cur_snap = snap0;
        for &u in rest {
            if count >= 4 {
                break;
            }
            match self.f.op(u) {
                Op::GuestPc(pc) => {
                    cur_snap = self.f.snapshots.iter().position(|(p, _)| *p == pc);
                }
                Op::Const(_) => {}
                Op::Bin(BinOp::Add | BinOp::Sub, a, b)
                    if self.flags_of[u.0 as usize].is_none()
                        && (self.konst(a).is_some() || self.konst(b).is_some()) => {}
                Op::Store {
                    addr,
                    v: x,
                    ord: Ordering::Tso,
                    ..
                } if self.f.ty(x) == Ty::V128
                    && self.vreg[u.0 as usize].is_none()
                    && self.vreg[x.0 as usize].is_some()
                    && self.f.unwindless_gapped.binary_search(&u).is_err()
                    && !self.is_aligned16(addr)
                    && self.align_key(addr, 15) == Some(key0)
                    && base_ready(self, addr)
                    && cur_snap.map(|si| {
                        self.canonical_rsp(self.f.snapshots[si].1.gpr[Gpr::RSP.0 as usize])
                    }) == sp0 =>
                {
                    group[count] = (u, addr, x, cur_snap);
                    count += 1;
                }
                _ => break,
            }
        }
        if count < 2 {
            return Ok(false);
        }
        self.sync_sp_for_snap(snap0)?;
        // Resolve every store's `(rt, rn, off)` BEFORE `cbnz` and require a shared
        // base register `rn0` so only `rt[0..count]` (<=4 V-regs) and `rn0` (1 GPR)
        // are used inside `TrapBegin..TrapEnd`, all guaranteed resident before `cbnz`.
        #[derive(Clone, Copy)]
        struct StoreSlot {
            rt: Reg,
            off: i32,
            fl_slow: Option<Label>,
            fl_fast: Option<Label>,
            snap: Option<usize>,
        }
        let mut resolved = [StoreSlot {
            rt: ZR,
            off: 0,
            fl_slow: None,
            fl_fast: None,
            snap: None,
        }; 4];
        let mut rn0 = ZR;
        let mut actual = 0usize;
        for i in 0..count {
            let (_, addr, x, s) = group[i];
            let (rn, off) = self.addr_mode(addr, 16, false)?;
            if off > 247 {
                if i == 0 {
                    return Ok(false);
                }
                break;
            }
            if i == 0 {
                rn0 = rn;
            } else if rn != rn0 {
                break;
            }
            let rt = self.val(x)?;
            let fl_slow = s.map(|_| self.label());
            let fl_fast = s.map(|_| self.label());
            resolved[i] = StoreSlot {
                rt,
                off,
                fl_slow,
                fl_fast,
                snap: s,
            };
            actual = i + 1;
        }
        if actual < 2 {
            return Ok(false);
        }
        let count = actual;
        let x16 = Reg::P(SCRATCH0);
        let x17 = Reg::P(SCRATCH1);
        let slow = self.label();
        let done = self.label();
        // Touch every distinct `rt[i]` BEFORE `cbnz` via `fmov` (whose result is used
        // directly by the fast path's low-64 `stlur`), and `rn0` via `and #15`, so
        // every operand of `TrapBegin..TrapEnd` is already in a physical register at
        // `TrapBegin` and RA state stays identical at `done`.
        let rt0 = resolved[0].rt;
        let mut r_lo: [Reg; 4] = [x17; 4];
        for i in 1..count {
            let rt = resolved[i].rt;
            if rt == rt0 {
                r_lo[i] = x17;
            } else if let Some(j) = (1..i).find(|&j| resolved[j].rt == rt) {
                r_lo[i] = r_lo[j];
            } else {
                let d = self.new_v();
                self.emit(Inst::FmovFromV {
                    sz: Sz::X,
                    rd: d,
                    rn: rt,
                });
                r_lo[i] = d;
            }
        }
        self.emit(Inst::FmovFromV {
            sz: Sz::X,
            rd: x17,
            rn: rt0,
        });
        let off0 = resolved[0].off;
        let check_reg = if off0 & 15 == 0 {
            rn0
        } else {
            let (op, imm12) = if off0 >= 0 {
                (AddOp::Add, off0 as u16)
            } else {
                (AddOp::Sub, (-off0) as u16)
            };
            self.emit(Inst::AddImm {
                op,
                sz: Sz::X,
                rd: x16,
                rn: rn0,
                imm12,
                lsl12: false,
            });
            x16
        };
        self.emit(Inst::LogImm {
            op: LogOp::And,
            sz: Sz::X,
            rd: x16,
            rn: check_reg,
            imm: 15,
        });
        self.emit(Inst::Cbz {
            nz: true,
            sz: Sz::X,
            rt: x16,
            target: slow,
        });
        self.out.push(MInst::TrapBegin);
        self.out.push(MInst::Label(slow));
        self.emit(Inst::Dmb(Barrier::IshSt));
        for &slot in &resolved[..count] {
            if let Some(si) = slot.snap {
                self.out.push(MInst::GuestPc(self.f.snapshots[si].0));
            }
            self.fault = slot.fl_slow;
            self.emit_access(Inst::StQ {
                rt: slot.rt,
                rn: rn0,
                off: slot.off,
            });
        }
        self.fault = None;
        self.emit(Inst::B(done));
        self.out.push(MInst::TrapEnd);
        for &slot in &resolved[..count] {
            if let (Some(fl), Some(si)) = (slot.fl_slow, slot.snap) {
                self.fault_stub_idx(fl, si)?;
            }
        }
        for (i, &slot) in resolved[..count].iter().enumerate() {
            if i > 0
                && let Some(si) = slot.snap
            {
                self.out.push(MInst::GuestPc(self.f.snapshots[si].0));
            }
            self.emit(Inst::Umov {
                esz: 3,
                rd: x16,
                rn: slot.rt,
                si: 1,
            });
            self.fault = slot.fl_fast;
            self.emit_access(Inst::St {
                sz: MSz::X,
                rt: r_lo[i],
                rn: rn0,
                off: slot.off,
                rel: true,
            });
            self.emit_access(Inst::St {
                sz: MSz::X,
                rt: x16,
                rn: rn0,
                off: slot.off + 8,
                rel: true,
            });
            self.fault = None;
            if let (Some(fl), Some(si)) = (slot.fl_fast, slot.snap) {
                self.fault_stub_idx(fl, si)?;
            }
        }
        self.out.push(MInst::Label(done));
        for &(u, _, _, _) in &group[1..count] {
            self.vreg[u.0 as usize] = Some(ZR);
        }
        Ok(true)
    }

    /// Byte-masked 64-bit store (`MASKMOVQ`): stores byte `k` of `data` to
    /// `addr + k` iff bit 7 of byte `k` of `mask` is set, with per-byte
    /// `FaultPoint` stubs inside `SkipBegin..SkipEnd`.
    fn maskmovq(
        &mut self,
        addr: Value,
        data: Value,
        mask: Value,
        ord: Ordering,
        snap: Option<usize>,
    ) -> Result<(), Error> {
        let r_addr = self.val(addr)?;
        let r_addr = self.not_zr(r_addr);
        let r_data = self.val(data)?;
        let r_mask = self.val(mask)?;
        if r_mask == ZR {
            return Ok(());
        }
        let x16 = Reg::P(SCRATCH0);
        let x17 = Reg::P(SCRATCH1);
        if ord == Ordering::TsoSplit {
            // Hoist one store-store barrier before the 8 masked byte stores.
            self.emit(Inst::Dmb(Barrier::IshSt));
        }
        for k in 0..8u8 {
            let skip = self.label();
            self.emit(Inst::Tbz {
                nz: false,
                rt: r_mask,
                bit: 8 * k + 7,
                target: skip,
            });
            self.out.push(MInst::SkipBegin);
            let byte_reg = if k == 0 {
                r_data
            } else {
                self.emit(Inst::Bitfield {
                    op: BfOp::Ubfm,
                    sz: Sz::X,
                    rd: x17,
                    rn: r_data,
                    immr: 8 * k,
                    imms: 8 * k + 7,
                });
                x17
            };
            let fl = snap.map(|_| self.label());
            self.fault = fl;
            match ord {
                Ordering::Plain | Ordering::TsoSplit => {
                    self.emit_access(Inst::St {
                        sz: MSz::B,
                        rt: byte_reg,
                        rn: r_addr,
                        off: k as i32,
                        rel: false,
                    });
                }
                _ if !self.feat.lrcpc2 => {
                    let dst = if k == 0 {
                        r_addr
                    } else {
                        self.emit(Inst::AddImm {
                            op: AddOp::Add,
                            sz: Sz::X,
                            rd: x16,
                            rn: r_addr,
                            imm12: k as u16,
                            lsl12: false,
                        });
                        x16
                    };
                    self.emit_access(Inst::StRel {
                        sz: MSz::B,
                        rt: byte_reg,
                        rn: dst,
                    });
                }
                _ => {
                    self.emit_access(Inst::St {
                        sz: MSz::B,
                        rt: byte_reg,
                        rn: r_addr,
                        off: k as i32,
                        rel: true,
                    });
                }
            }
            self.fault = None;
            if let (Some(fl), Some(si)) = (fl, snap) {
                self.fault_stub_idx(fl, si)?;
            }
            self.out.push(MInst::SkipEnd);
            self.out.push(MInst::Label(skip));
        }
        Ok(())
    }

    /// Emit a byte write-permission probe at `[rn]` (clobbering `tmp`, preserving memory).
    fn emit_byte_write_probe(&mut self, rn: Reg, tmp: Reg) {
        if self.feat.lse {
            self.emit_access(Inst::Atomic {
                op: AtOp::Set,
                sz: MSz::B,
                rs: ZR,
                rt: tmp,
                rn,
            });
        } else {
            self.emit_access(Inst::Ld {
                sz: MSz::B,
                rt: tmp,
                rn,
                off: 0,
                acq: false,
            });
            self.emit_access(Inst::St {
                sz: MSz::B,
                rt: tmp,
                rn,
                off: 0,
                rel: false,
            });
        }
    }

    /// 256-bit vector store `(lo, hi)` with `I3` page-straddle write-permission
    /// probing on unaligned addresses so page 1 is untouched if page 2 faults.
    fn store256(
        &mut self,
        addr: Value,
        lo: Value,
        hi: Value,
        ord: Ordering,
        snap: Option<usize>,
    ) -> Result<(), Error> {
        let rlo = self.val(lo)?;
        let rhi = self.val(hi)?;
        let (mut rn, mut off) = self.addr_mode(addr, 32, false)?;
        let use_stlur = ord == Ordering::Tso && self.feat.lrcpc2;
        let max_off = if use_stlur { 231 } else { 239 };
        if off > max_off {
            let r = self.val(addr)?;
            rn = self.not_zr(r);
            off = 0;
        }
        if !self.is_aligned32(addr) {
            let x16 = Reg::P(SCRATCH0);
            let x17 = Reg::P(SCRATCH1);
            if off == 0 {
                self.alu_to(AluOp::Orr, Sz::X, x16, ZR, rn, Shift::Lsl, 0);
            } else {
                let (op, imm12) = if off >= 0 {
                    (AddOp::Add, off as u16)
                } else {
                    (AddOp::Sub, (-off) as u16)
                };
                self.emit(Inst::AddImm {
                    op,
                    sz: Sz::X,
                    rd: x16,
                    rn,
                    imm12,
                    lsl12: false,
                });
            }
            self.emit(Inst::AddImm {
                op: AddOp::Add,
                sz: Sz::X,
                rd: x17,
                rn: x16,
                imm12: 31,
                lsl12: false,
            });
            self.alu_to(AluOp::Eor, Sz::X, x17, x16, x17, Shift::Lsl, 0);
            self.emit(Inst::Bitfield {
                op: BfOp::Ubfm,
                sz: Sz::X,
                rd: x17,
                rn: x17,
                immr: 12,
                imms: 63,
            });
            let probe = self.label();
            let resume = self.label();
            self.emit(Inst::Cbz {
                nz: true,
                sz: Sz::X,
                rt: x17,
                target: probe,
            });
            let fl_probe = snap.map(|_| self.label());
            self.out.push(MInst::TrapBegin);
            self.out.push(MInst::Label(probe));
            self.fault = fl_probe;
            self.emit_byte_write_probe(x16, x17);
            self.emit(Inst::AddImm {
                op: AddOp::Add,
                sz: Sz::X,
                rd: x17,
                rn: x16,
                imm12: 31,
                lsl12: false,
            });
            self.emit_byte_write_probe(x17, x16);
            self.fault = None;
            self.emit(Inst::B(resume));
            self.out.push(MInst::TrapEnd);
            // Emit the probe fault stub OUTSIDE `TrapBegin..TrapEnd` (exact same RA state!).
            if let (Some(fl), Some(si)) = (fl_probe, snap) {
                self.fault_stub_idx(fl, si)?;
            }
            self.out.push(MInst::Label(resume));
        }
        if use_stlur {
            // Under TSO with LRCPC2, 16-byte-aligned 256-bit stores use four pipelined
            // 64-bit `stlur` release stores (avoiding store-queue-draining `dmb ishst`,
            // which stalls streaming AVX2 DRAM stores ~5-10× on Apple Silicon). Unaligned
            // stores take a cold out-of-line `dmb ishst; stp q / 2×str q`.
            let x16 = Reg::P(SCRATCH0);
            let x17 = Reg::P(SCRATCH1);
            let fl_fast = snap.map(|_| self.label());
            if self.is_aligned16(addr) || self.is_aligned32(addr) {
                self.emit(Inst::FmovFromV {
                    sz: Sz::X,
                    rd: x17,
                    rn: rlo,
                });
                self.emit(Inst::Umov {
                    esz: 3,
                    rd: x16,
                    rn: rlo,
                    si: 1,
                });
                self.fault = fl_fast;
                self.emit_access(Inst::St {
                    sz: MSz::X,
                    rt: x17,
                    rn,
                    off,
                    rel: true,
                });
                self.emit_access(Inst::St {
                    sz: MSz::X,
                    rt: x16,
                    rn,
                    off: off + 8,
                    rel: true,
                });
                self.fault = None;
                self.emit(Inst::FmovFromV {
                    sz: Sz::X,
                    rd: x17,
                    rn: rhi,
                });
                self.emit(Inst::Umov {
                    esz: 3,
                    rd: x16,
                    rn: rhi,
                    si: 1,
                });
                self.fault = fl_fast;
                self.emit_access(Inst::St {
                    sz: MSz::X,
                    rt: x17,
                    rn,
                    off: off + 16,
                    rel: true,
                });
                self.emit_access(Inst::St {
                    sz: MSz::X,
                    rt: x16,
                    rn,
                    off: off + 24,
                    rel: true,
                });
                self.fault = None;
                if let (Some(fl), Some(si)) = (fl_fast, snap) {
                    self.fault_stub_idx(fl, si)?;
                }
                return Ok(());
            }
            // Use `rhi`, `rlo`, and `rn` BEFORE `cbnz` so all three live in physical
            // registers at `TrapBegin`, keeping RA state identical at `done`.
            let slow = self.label();
            let done = self.label();
            let fl_slow = snap.map(|_| self.label());
            let rhi_lo = self.new_v();
            self.emit(Inst::FmovFromV {
                sz: Sz::X,
                rd: rhi_lo,
                rn: rhi,
            });
            self.emit(Inst::FmovFromV {
                sz: Sz::X,
                rd: x17,
                rn: rlo,
            });
            let check_reg = if off & 15 == 0 {
                rn
            } else {
                let (op, imm12) = if off >= 0 {
                    (AddOp::Add, off as u16)
                } else {
                    (AddOp::Sub, (-off) as u16)
                };
                self.emit(Inst::AddImm {
                    op,
                    sz: Sz::X,
                    rd: x16,
                    rn,
                    imm12,
                    lsl12: false,
                });
                x16
            };
            self.emit(Inst::LogImm {
                op: LogOp::And,
                sz: Sz::X,
                rd: x16,
                rn: check_reg,
                imm: 15,
            });
            self.emit(Inst::Cbz {
                nz: true,
                sz: Sz::X,
                rt: x16,
                target: slow,
            });
            self.out.push(MInst::TrapBegin);
            self.out.push(MInst::Label(slow));
            self.emit(Inst::Dmb(Barrier::IshSt));
            self.fault = fl_slow;
            if off % 16 == 0 && (-1024..=1008).contains(&off) {
                self.emit_access(Inst::StpQ {
                    rt: rlo,
                    rt2: rhi,
                    rn,
                    off: off as i16,
                });
            } else {
                self.emit_access(Inst::StQ { rt: rlo, rn, off });
                self.emit_access(Inst::StQ {
                    rt: rhi,
                    rn,
                    off: off + 16,
                });
            }
            self.fault = None;
            self.emit(Inst::B(done));
            self.out.push(MInst::TrapEnd);
            if let (Some(fl), Some(si)) = (fl_slow, snap) {
                self.fault_stub_idx(fl, si)?;
            }
            self.emit(Inst::Umov {
                esz: 3,
                rd: x16,
                rn: rlo,
                si: 1,
            });
            self.fault = fl_fast;
            self.emit_access(Inst::St {
                sz: MSz::X,
                rt: x17,
                rn,
                off,
                rel: true,
            });
            self.emit_access(Inst::St {
                sz: MSz::X,
                rt: x16,
                rn,
                off: off + 8,
                rel: true,
            });
            self.fault = None;
            self.emit(Inst::Umov {
                esz: 3,
                rd: x16,
                rn: rhi,
                si: 1,
            });
            self.fault = fl_fast;
            self.emit_access(Inst::St {
                sz: MSz::X,
                rt: rhi_lo,
                rn,
                off: off + 16,
                rel: true,
            });
            self.emit_access(Inst::St {
                sz: MSz::X,
                rt: x16,
                rn,
                off: off + 24,
                rel: true,
            });
            self.fault = None;
            if let (Some(fl), Some(si)) = (fl_fast, snap) {
                self.fault_stub_idx(fl, si)?;
            }
            self.out.push(MInst::Label(done));
            return Ok(());
        }
        if ord != Ordering::Plain {
            self.emit(Inst::Dmb(Barrier::IshSt));
        }
        if off % 16 == 0 && (-1024..=1008).contains(&off) {
            let fl = snap.map(|_| self.label());
            self.fault = fl;
            self.emit_access(Inst::StpQ {
                rt: rlo,
                rt2: rhi,
                rn,
                off: off as i16,
            });
            self.fault = None;
            if let (Some(fl), Some(si)) = (fl, snap) {
                self.fault_stub_idx(fl, si)?;
            }
            return Ok(());
        }
        let fl_lo = snap.map(|_| self.label());
        self.fault = fl_lo;
        self.emit_access(Inst::StQ { rt: rlo, rn, off });
        self.fault = None;
        if let (Some(fl), Some(si)) = (fl_lo, snap) {
            self.fault_stub_idx(fl, si)?;
        }
        let fl_hi = snap.map(|_| self.label());
        self.fault = fl_hi;
        self.emit_access(Inst::StQ {
            rt: rhi,
            rn,
            off: off + 16,
        });
        self.fault = None;
        if let (Some(fl), Some(si)) = (fl_hi, snap) {
            self.fault_stub_idx(fl, si)?;
        }
        Ok(())
    }

    /// Conditional `I32`/`I64` guest load: loads `[addr]` iff `cond != 0`, else returns `fallback`.
    fn cond_load(
        &mut self,
        v: Value,
        cond: Value,
        addr: Value,
        fallback: Value,
        ord: Ordering,
        snap: Option<usize>,
    ) -> Result<(), Error> {
        let ty = self.f.ty(v);
        let rc = self.val(cond)?;
        let rfb = self.val(fallback)?;
        let (rn, off) = if ord != Ordering::Plain && !self.feat.lrcpc2 {
            let r = self.val(addr)?;
            (self.not_zr(r), 0)
        } else {
            self.addr_mode(addr, ty.bits() / 8, ord == Ordering::Plain)?
        };
        let x16 = Reg::P(SCRATCH0);
        self.alu_to(AluOp::Orr, sz_of(ty), x16, ZR, rfb, Shift::Lsl, 0);
        let skip = self.label();
        self.emit(Inst::Cbz {
            nz: false,
            sz: Sz::W,
            rt: rc,
            target: skip,
        });
        self.out.push(MInst::SkipBegin);
        let fl = snap.map(|_| self.label());
        self.fault = fl;
        match ord {
            Ordering::Plain => self.emit_access(Inst::Ld {
                sz: msz(ty),
                rt: x16,
                rn,
                off,
                acq: false,
            }),
            Ordering::TsoSplit => {
                self.emit_access(Inst::Ld {
                    sz: msz(ty),
                    rt: x16,
                    rn,
                    off,
                    acq: false,
                });
                self.emit(Inst::Dmb(Barrier::IshLd));
            }
            _ if !self.feat.lrcpc2 => {
                self.emit_access(Inst::LdAcq {
                    sz: msz(ty),
                    rt: x16,
                    rn,
                    rcpc: self.feat.lrcpc,
                });
            }
            _ => self.emit_access(Inst::Ld {
                sz: msz(ty),
                rt: x16,
                rn,
                off,
                acq: true,
            }),
        }
        self.fault = None;
        if let (Some(fl), Some(si)) = (fl, snap) {
            self.fault_stub_idx(fl, si)?;
        }
        self.out.push(MInst::SkipEnd);
        self.out.push(MInst::Label(skip));
        let d = self.new_v();
        self.alu_to(AluOp::Orr, sz_of(ty), d, ZR, x16, Shift::Lsl, 0);
        self.set(v, d, true);
        Ok(())
    }

    /// Probe write permission on every active (`mask` sign bit = 1) `esz`-sized lane at `addr`.
    fn vmask_probe(
        &mut self,
        addr: Value,
        mask: Value,
        esz: u8,
        snap: Option<usize>,
    ) -> Result<(), Error> {
        let r_addr = self.val(addr)?;
        let r_addr = self.not_zr(r_addr);
        let r_mask = self.val(mask)?;
        let nlanes = 16u8 >> esz;
        let lane_bytes = 1u16 << esz;
        let sign_bit = if esz == 2 { 31 } else { 63 };
        let x16 = Reg::P(SCRATCH0);
        let x17 = Reg::P(SCRATCH1);
        for k in 0..nlanes {
            let skip = self.label();
            self.emit(Inst::Umov {
                esz,
                rd: x16,
                rn: r_mask,
                si: k,
            });
            self.emit(Inst::Tbz {
                nz: false,
                rt: x16,
                bit: sign_bit,
                target: skip,
            });
            self.out.push(MInst::SkipBegin);
            let off = k as u16 * lane_bytes;
            if off == 0 {
                self.alu_to(AluOp::Orr, Sz::X, x16, ZR, r_addr, Shift::Lsl, 0);
            } else {
                self.emit(Inst::AddImm {
                    op: AddOp::Add,
                    sz: Sz::X,
                    rd: x16,
                    rn: r_addr,
                    imm12: off,
                    lsl12: false,
                });
            }
            let fl = snap.map(|_| self.label());
            self.fault = fl;
            self.emit_byte_write_probe(x16, x17);
            self.emit(Inst::AddImm {
                op: AddOp::Add,
                sz: Sz::X,
                rd: x16,
                rn: x16,
                imm12: lane_bytes - 1,
                lsl12: false,
            });
            self.emit_byte_write_probe(x16, x17);
            self.fault = None;
            if let (Some(fl), Some(si)) = (fl, snap) {
                self.fault_stub_idx(fl, si)?;
            }
            self.out.push(MInst::SkipEnd);
            self.out.push(MInst::Label(skip));
        }
        Ok(())
    }

    /// Lane-masked 128-bit store (`vmaskmovps`/`pd`, `vpmaskmovd`/`q`).
    fn vmask_store(
        &mut self,
        addr: Value,
        mask: Value,
        data: Value,
        esz: u8,
        ord: Ordering,
        snap: Option<usize>,
    ) -> Result<(), Error> {
        let r_addr = self.val(addr)?;
        let r_addr = self.not_zr(r_addr);
        let r_mask = self.val(mask)?;
        let r_data = self.val(data)?;
        let nlanes = 16u8 >> esz;
        let lane_bytes = 1u16 << esz;
        let (m_sz, sign_bit) = match esz {
            0 => (MSz::B, 7),
            2 => (MSz::W, 31),
            _ => (MSz::X, 63),
        };
        let x16 = Reg::P(SCRATCH0);
        let x17 = Reg::P(SCRATCH1);
        if ord == Ordering::TsoSplit {
            // Hoist one store-store barrier before the lane-masked stores.
            self.emit(Inst::Dmb(Barrier::IshSt));
        }
        for k in 0..nlanes {
            let skip = self.label();
            self.emit(Inst::Umov {
                esz,
                rd: x16,
                rn: r_mask,
                si: k,
            });
            self.emit(Inst::Tbz {
                nz: false,
                rt: x16,
                bit: sign_bit,
                target: skip,
            });
            self.out.push(MInst::SkipBegin);
            self.emit(Inst::Umov {
                esz,
                rd: x17,
                rn: r_data,
                si: k,
            });
            let off = (k as u16 * lane_bytes) as i32;
            let fl = snap.map(|_| self.label());
            self.fault = fl;
            match ord {
                Ordering::Plain | Ordering::TsoSplit => self.emit_access(Inst::St {
                    sz: m_sz,
                    rt: x17,
                    rn: r_addr,
                    off,
                    rel: false,
                }),
                _ if !self.feat.lrcpc2 => {
                    let dst = if off == 0 {
                        r_addr
                    } else {
                        self.emit(Inst::AddImm {
                            op: AddOp::Add,
                            sz: Sz::X,
                            rd: x16,
                            rn: r_addr,
                            imm12: off as u16,
                            lsl12: false,
                        });
                        x16
                    };
                    self.emit_access(Inst::StRel {
                        sz: m_sz,
                        rt: x17,
                        rn: dst,
                    });
                }
                _ => self.emit_access(Inst::St {
                    sz: m_sz,
                    rt: x17,
                    rn: r_addr,
                    off,
                    rel: true,
                }),
            }
            self.fault = None;
            if let (Some(fl), Some(si)) = (fl, snap) {
                self.fault_stub_idx(fl, si)?;
            }
            self.out.push(MInst::SkipEnd);
            self.out.push(MInst::Label(skip));
        }
        Ok(())
    }

    /// Build byte-index table for 32-bit lane permutes (`mask` = 3 for 128-bit `vpermilps`,
    /// `mask` = 7 for 256-bit `vpermps`/`vpermd`).
    fn perm32_byte_indices(&mut self, r_idx: Reg, mask: u8) -> Reg {
        let km = self.new_q();
        self.emit(Inst::Movi32 { rd: km, imm: mask });
        let im = self.vlog(VLog::And, r_idx, km);
        let b4 = self.vshift(VSh::Shl, 2, im, 2);
        let v_rep = self.new_q();
        self.emit(Inst::Movi8 { rd: v_rep, imm: 1 });
        let b_rep = self.v3(V3Op::Mul, 2, b4, v_rep);
        let k_off = self.mov_const(0x0302_0100, Sz::W);
        let v_off = self.new_q();
        self.emit(Inst::DupGpr {
            esz: 2,
            rd: v_off,
            rn: k_off,
        });
        self.v3(V3Op::Add, 0, b_rep, v_off)
    }

    /// Cross-lane 32-bit permute from `(lo, hi)` using low 3 bits of each 32-bit lane in `idx`.
    fn vperm256d(&mut self, lo: Value, hi: Value, idx: Value) -> Result<Reg, Error> {
        let (rlo, rhi, ridx) = (self.val(lo)?, self.val(hi)?, self.val(idx)?);
        let byte_idx = self.perm32_byte_indices(ridx, 7);
        let t_lo = self.new_q();
        self.emit(Inst::Tbl {
            rd: t_lo,
            rn: rlo,
            rm: byte_idx,
        });
        let v16 = self.new_q();
        self.emit(Inst::Movi8 { rd: v16, imm: 16 });
        let hi_idx = self.v3(V3Op::Sub, 0, byte_idx, v16);
        let t_hi = self.new_q();
        self.emit(Inst::Tbl {
            rd: t_hi,
            rn: rhi,
            rm: hi_idx,
        });
        Ok(self.vlog(VLog::Orr, t_lo, t_hi))
    }

    /// SSE2 integer and bitwise vector ops.
    fn vbin(&mut self, op: VOp, a: Value, b: Value) -> Result<Reg, Error> {
        if a == b
            && matches!(
                op,
                VOp::Xor | VOp::AndNot | VOp::Sub(_) | VOp::SubSat { .. }
            )
        {
            return Ok(self.movi(0, true));
        }
        if op == VOp::Or
            && self.fold[a.0 as usize]
            && self.fold[b.0 as usize]
            && self.vreg[a.0 as usize].is_none()
            && self.vreg[b.0 as usize].is_none()
            && let Some((m, y, x)) = match (self.f.op(a), self.f.op(b)) {
                (Op::VBin(VOp::AndNot, m1, x), Op::VBin(VOp::And, m2, y))
                | (Op::VBin(VOp::And, m2, y), Op::VBin(VOp::AndNot, m1, x))
                    if m1 == m2 =>
                {
                    Some((m1, y, x))
                }
                _ => None,
            }
        {
            let rm = self.copy_q(m)?;
            let ry = self.val(y)?;
            let rx = self.val(x)?;
            self.emit(Inst::Bsl {
                rd: rm,
                rn: ry,
                rm: rx,
            });
            return Ok(rm);
        }
        let (ra, rb) = (self.val(a)?, self.val(b)?);
        Ok(match op {
            VOp::And => self.vlog(VLog::And, ra, rb),
            VOp::AndNot => self.vlog(VLog::Bic, rb, ra),
            VOp::Or => self.vlog(VLog::Orr, ra, rb),
            VOp::Xor => self.vlog(VLog::Eor, ra, rb),
            VOp::Add(e) => self.v3(V3Op::Add, e, ra, rb),
            VOp::Sub(e) => self.v3(V3Op::Sub, e, ra, rb),
            VOp::AddSat { signed, esz } => {
                self.v3(if signed { V3Op::Sqadd } else { V3Op::Uqadd }, esz, ra, rb)
            }
            VOp::SubSat { signed, esz } => {
                self.v3(if signed { V3Op::Sqsub } else { V3Op::Uqsub }, esz, ra, rb)
            }
            VOp::CmpEq(e) => self.v3(V3Op::Cmeq, e, ra, rb),
            VOp::CmpGt(e) => self.v3(V3Op::Cmgt, e, ra, rb),
            VOp::MulLo(e) => self.v3(V3Op::Mul, e, ra, rb),
            VOp::MulHi { signed } => {
                let lo = self.mull(signed, 1, false, ra, rb);
                let hi = self.mull(signed, 1, true, ra, rb);
                self.v3(V3Op::Uzp2, 1, lo, hi)
            }
            VOp::MulUDq => {
                let x = self.v2(V2Op::Xtn, 2, false, ra);
                let y = self.v2(V2Op::Xtn, 2, false, rb);
                self.mull(false, 2, false, x, y)
            }
            VOp::MAddWd => {
                let lo = self.mull(true, 1, false, ra, rb);
                let hi = self.mull(true, 1, true, ra, rb);
                self.v3(V3Op::Addp, 2, lo, hi)
            }
            VOp::SadBw => {
                let t = self.v3(V3Op::Uabd, 0, ra, rb);
                let t = self.v2(V2Op::Uaddlp, 0, true, t);
                let t = self.v2(V2Op::Uaddlp, 1, true, t);
                self.v2(V2Op::Uaddlp, 2, true, t)
            }
            VOp::Avg(e) => self.v3(V3Op::Urhadd, e, ra, rb),
            VOp::Min { signed, esz } => {
                self.v3(if signed { V3Op::Smin } else { V3Op::Umin }, esz, ra, rb)
            }
            VOp::Max { signed, esz } => {
                self.v3(if signed { V3Op::Smax } else { V3Op::Umax }, esz, ra, rb)
            }
            VOp::UnpackLo(e) => self.v3(V3Op::Zip1, e, ra, rb),
            VOp::UnpackHi(e) => self.v3(V3Op::Zip2, e, ra, rb),
            VOp::PackSs(e) | VOp::PackUs(e) => {
                let op = if matches!(op, VOp::PackSs(_)) {
                    V2Op::Sqxtn
                } else {
                    V2Op::Sqxtun
                };
                let d = self.v2(op, e - 1, false, ra);
                self.emit(Inst::V2 {
                    op,
                    esz: e - 1,
                    q: true,
                    rd: d,
                    rn: rb,
                });
                d
            }
            VOp::Shufb => {
                // TBL gives 0 for indices ≥ 16; `& 0x8f` keeps bit 7 for that.
                // Reuse loop-preheader hoisted `rb & 0x8f` when `rb` is an invariant XMM
                // or a hoisted read-only/frame mask load.
                let idx = if self.in_loop_active
                    && let Some(r) = self.loop_hoist_shufb_mask(b).or_else(|| {
                        if let Op::GetXmm(x) = self.f.op(b) {
                            self.loop_shufb_mask(x)
                        } else {
                            None
                        }
                    }) {
                    r
                } else {
                    let m = self.new_q();
                    self.emit(Inst::Movi8 { rd: m, imm: 0x8f });
                    self.vlog(VLog::And, rb, m)
                };
                let d = self.new_q();
                self.emit(Inst::Tbl {
                    rd: d,
                    rn: ra,
                    rm: idx,
                });
                d
            }
            VOp::HAdd(e) => self.v3(V3Op::Addp, e, ra, rb),
            VOp::HSub(e) => {
                let ev = self.v3(V3Op::Uzp1, e, ra, rb);
                let od = self.v3(V3Op::Uzp2, e, ra, rb);
                self.v3(V3Op::Sub, e, ev, od)
            }
            VOp::HAddSw => {
                let ev = self.v3(V3Op::Uzp1, 1, ra, rb);
                let od = self.v3(V3Op::Uzp2, 1, ra, rb);
                self.v3(V3Op::Sqadd, 1, ev, od)
            }
            VOp::HSubSw => {
                let ev = self.v3(V3Op::Uzp1, 1, ra, rb);
                let od = self.v3(V3Op::Uzp2, 1, ra, rb);
                self.v3(V3Op::Sqsub, 1, ev, od)
            }
            VOp::Abs(e) => self.v2(V2Op::Abs, e, true, ra),
            VOp::Sign(e) => {
                let pos = self.v2(V2Op::Cmgt0, e, true, rb);
                let neg = self.v2(V2Op::Cmlt0, e, true, rb);
                let na = self.v2(V2Op::Neg, e, true, ra);
                let keep = self.vlog(VLog::And, ra, pos);
                let flip = self.vlog(VLog::And, na, neg);
                self.vlog(VLog::Orr, keep, flip)
            }
            VOp::MulHrsw => {
                // `((s16 * s16) + 0x4000) >> 15` low 16 bits == `rshrn #15` on the 32-bit
                // signed product (even for `-32768 * -32768 = 0x4000_0000 -> 0x8000`).
                let lo = self.mull(true, 1, false, ra, rb);
                let hi = self.mull(true, 1, true, ra, rb);
                let d = self.new_q();
                self.emit(Inst::VShift {
                    op: VSh::Rshrn,
                    esz: 1,
                    q: false,
                    rd: d,
                    rn: lo,
                    amt: 15,
                });
                self.emit(Inst::VShift {
                    op: VSh::Rshrn,
                    esz: 1,
                    q: true,
                    rd: d,
                    rn: hi,
                    amt: 15,
                });
                d
            }
            VOp::MulSDq => {
                let x = self.v2(V2Op::Xtn, 2, false, ra);
                let y = self.v2(V2Op::Xtn, 2, false, rb);
                self.mull(true, 2, false, x, y)
            }
            VOp::MAddUbsw => {
                let mut half = |op: VSh, q: bool, r: Reg| {
                    let d = self.new_q();
                    self.emit(Inst::VShift {
                        op,
                        esz: 0,
                        q,
                        rd: d,
                        rn: r,
                        amt: 0,
                    });
                    d
                };
                let (al, ah) = (half(VSh::Ushll, false, ra), half(VSh::Ushll, true, ra));
                let (bl, bh) = (half(VSh::Sshll, false, rb), half(VSh::Sshll, true, rb));
                // |u8 × s8| ≤ 32640: each product fits in 16 bits.
                let pl = self.v3(V3Op::Mul, 1, al, bl);
                let ph = self.v3(V3Op::Mul, 1, ah, bh);
                let ev = self.v3(V3Op::Uzp1, 1, pl, ph);
                let od = self.v3(V3Op::Uzp2, 1, pl, ph);
                self.v3(V3Op::Sqadd, 1, ev, od)
            }
            VOp::Shift(kind, esz) => {
                // Count = min(b's low 64 bits, lane width) without touching NZCV:
                // saturate u64 → u32, unsigned-min with `bits`, negate for right
                // shifts, broadcast byte 0 to every lane for USHL/SSHL.
                let bits = 8u8 << esz;
                let s = self.v2(V2Op::Uqxtn, 2, false, rb);
                let lim = self.new_q();
                self.emit(Inst::Movi32 { rd: lim, imm: bits });
                let mut m = self.v3(V3Op::Umin, 2, s, lim);
                if kind != VShift::Shl {
                    m = self.v2(V2Op::Neg, 0, true, m);
                }
                let t = self.new_q();
                self.emit(Inst::DupElem {
                    esz: 0,
                    rd: t,
                    rn: m,
                    si: 0,
                });
                let op = if kind == VShift::Ashr {
                    V3Op::Sshl
                } else {
                    V3Op::Ushl
                };
                self.v3(op, esz, ra, t)
            }
            VOp::ShiftVar(kind, esz) => {
                if esz == 2 {
                    let lim = self.new_q();
                    self.emit(Inst::Movi32 { rd: lim, imm: 32 });
                    let mut c = self.v3(V3Op::Umin, 2, rb, lim);
                    if kind != VShift::Shl {
                        c = self.v2(V2Op::Neg, 2, true, c);
                    }
                    let op = if kind == VShift::Ashr {
                        V3Op::Sshl
                    } else {
                        V3Op::Ushl
                    };
                    self.v3(op, 2, ra, c)
                } else {
                    // 64-bit per-lane unsigned shift count: >= 64 yields 0 (or sign-fill for Ashr).
                    let k63 = self.mov_const(63, Sz::X);
                    let lim63 = self.new_q();
                    self.emit(Inst::DupGpr {
                        esz: 3,
                        rd: lim63,
                        rn: k63,
                    });
                    let over = self.v3(V3Op::Cmhi, 3, rb, lim63);
                    if kind == VShift::Ashr {
                        let k64 = self.mov_const(64, Sz::X);
                        let lim64 = self.new_q();
                        self.emit(Inst::DupGpr {
                            esz: 3,
                            rd: lim64,
                            rn: k64,
                        });
                        self.emit(Inst::Bsl {
                            rd: over,
                            rn: lim64,
                            rm: rb,
                        });
                        let s = self.v2(V2Op::Neg, 3, true, over);
                        self.v3(V3Op::Sshl, 3, ra, s)
                    } else {
                        let sh = if kind == VShift::Lshr {
                            self.v2(V2Op::Neg, 3, true, rb)
                        } else {
                            rb
                        };
                        let r = self.v3(V3Op::Ushl, 3, ra, sh);
                        self.vlog(VLog::Bic, r, over)
                    }
                }
            }
            VOp::PermilPs => {
                let byte_idx = self.perm32_byte_indices(rb, 3);
                let d = self.new_q();
                self.emit(Inst::Tbl {
                    rd: d,
                    rn: ra,
                    rm: byte_idx,
                });
                d
            }
            VOp::PermilPd => {
                let t = self.vshift(VSh::Shl, 3, rb, 62);
                let mask = self.vshift(VSh::Sshr, 3, t, 63);
                let l0 = self.new_q();
                self.emit(Inst::DupElem {
                    esz: 3,
                    rd: l0,
                    rn: ra,
                    si: 0,
                });
                let l1 = self.new_q();
                self.emit(Inst::DupElem {
                    esz: 3,
                    rd: l1,
                    rn: ra,
                    si: 1,
                });
                self.emit(Inst::Bsl {
                    rd: mask,
                    rn: l1,
                    rm: l0,
                });
                mask
            }
            VOp::AesEnc => {
                self.need(self.feat.aes, "AES (FEAT_AES)")?;
                // ARM64 `aese` XORs BEFORE ShiftRows/SubBytes; x86 `AESENC` XORs AFTER MixColumns.
                // Starting from 0 makes `aese d, ra` compute SubBytes(ShiftRows(0 ^ ra)) without
                // clobbering `ra`.
                let d = self.movi(0, true);
                self.emit(Inst::Aese { rd: d, rn: ra });
                let m = self.new_q();
                self.emit(Inst::Aesmc { rd: m, rn: d });
                self.vlog(VLog::Eor, m, rb)
            }
            VOp::AesEncLast => {
                self.need(self.feat.aes, "AES (FEAT_AES)")?;
                let d = self.movi(0, true);
                self.emit(Inst::Aese { rd: d, rn: ra });
                self.vlog(VLog::Eor, d, rb)
            }
            VOp::AesDec => {
                self.need(self.feat.aes, "AES (FEAT_AES)")?;
                let d = self.movi(0, true);
                self.emit(Inst::Aesd { rd: d, rn: ra });
                let m = self.new_q();
                self.emit(Inst::Aesimc { rd: m, rn: d });
                self.vlog(VLog::Eor, m, rb)
            }
            VOp::AesDecLast => {
                self.need(self.feat.aes, "AES (FEAT_AES)")?;
                let d = self.movi(0, true);
                self.emit(Inst::Aesd { rd: d, rn: ra });
                self.vlog(VLog::Eor, d, rb)
            }
            VOp::AesImc => {
                self.need(self.feat.aes, "AES (FEAT_AES)")?;
                let d = self.new_q();
                self.emit(Inst::Aesimc { rd: d, rn: ra });
                d
            }
            VOp::AesKeyGenAssist(imm) => {
                self.need(self.feat.aes, "AES (FEAT_AES)")?;
                // `t = SubBytes(ShiftRows(ra))`. Undo ShiftRows, select words X1 and X3,
                // and produce `[SubWord(X1), RotWord(SubWord(X1)), SubWord(X3), RotWord(SubWord(X3))]`
                // in one `tbl`:
                //   lo = [4, 1, 14, 11,  1, 14, 11, 4]  = 0x040b_0e01_0b0e_0104
                //   hi = [12, 9, 6, 3,   9, 6, 3, 12]   = lo ^ 0x0808_0808_0808_0808
                let t = self.movi(0, true);
                self.emit(Inst::Aese { rd: t, rn: ra });
                let k_lo = self.mov_const(0x040b_0e01_0b0e_0104, Sz::X);
                let k_hi = self.new_v();
                self.emit(Inst::LogImm {
                    op: LogOp::Eor,
                    sz: Sz::X,
                    rd: k_hi,
                    rn: k_lo,
                    imm: 0x0808_0808_0808_0808,
                });
                let idx = self.new_q();
                self.emit(Inst::FmovToV {
                    sz: Sz::X,
                    rd: idx,
                    rn: k_lo,
                });
                self.emit(Inst::InsGpr {
                    esz: 3,
                    rd: idx,
                    di: 1,
                    rn: k_hi,
                });
                let shuf = self.new_q();
                self.emit(Inst::Tbl {
                    rd: shuf,
                    rn: t,
                    rm: idx,
                });
                if imm == 0 {
                    shuf
                } else {
                    let rcon = self.mov_const(u64::from(imm) << 32, Sz::X);
                    let vrcon = self.new_q();
                    self.emit(Inst::DupGpr {
                        esz: 3,
                        rd: vrcon,
                        rn: rcon,
                    });
                    self.vlog(VLog::Eor, shuf, vrcon)
                }
            }
            VOp::Pclmul(sel) => {
                self.need(self.feat.pmull, "PMULL (FEAT_PMULL)")?;
                match sel {
                    0x00 => {
                        let d = self.new_q();
                        self.emit(Inst::Pmull {
                            rd: d,
                            rn: ra,
                            rm: rb,
                        });
                        d
                    }
                    0x11 => {
                        let d = self.new_q();
                        self.emit(Inst::Pmull2 {
                            rd: d,
                            rn: ra,
                            rm: rb,
                        });
                        d
                    }
                    0x01 => {
                        let ta = self.new_q();
                        self.emit(Inst::Ext {
                            rd: ta,
                            rn: ra,
                            rm: ra,
                            idx: 8,
                        });
                        let d = self.new_q();
                        self.emit(Inst::Pmull {
                            rd: d,
                            rn: ta,
                            rm: rb,
                        });
                        d
                    }
                    0x10 => {
                        let tb = self.new_q();
                        self.emit(Inst::Ext {
                            rd: tb,
                            rn: rb,
                            rm: rb,
                            idx: 8,
                        });
                        let d = self.new_q();
                        self.emit(Inst::Pmull {
                            rd: d,
                            rn: ra,
                            rm: tb,
                        });
                        d
                    }
                    _ => return Err(Error::Internal(format!("invalid Pclmul selector {sel:#x}"))),
                }
            }
            VOp::Sha1Rnds4(func) => {
                self.need(self.feat.sha, "SHA (FEAT_SHA1/FEAT_SHA256)")?;
                // x86 SHA1RNDS4 stores [D, C, B, A] and [W3, W2, W1, W0+E0];
                // ARMv8 SHA1{C,P,M} expects [A, B, C, D], Sn = E0 (0 here since E0 is
                // already folded into W0), and Vm = [W0+E0+K, W1+K, W2+K, W3+K].
                let k_val = match func {
                    0 => 0x5A82_7999u64,
                    1 => 0x6ED9_EBA1u64,
                    2 => 0x8F1B_BCDCu64,
                    3 => 0xCA62_C1D6u64,
                    _ => return Err(Error::Internal(format!("invalid Sha1Rnds4 func {func}"))),
                };
                let d = self.rev_lanes32(ra);
                let w = self.rev_lanes32(rb);
                let k_gpr = self.mov_const(k_val, Sz::W);
                let k_vec = self.new_q();
                self.emit(Inst::DupGpr {
                    esz: 2,
                    rd: k_vec,
                    rn: k_gpr,
                });
                let wk = self.v3(V3Op::Add, 2, w, k_vec);
                let zero = self.movi(0, true);
                match func {
                    0 => self.emit(Inst::Sha1c {
                        rd: d,
                        rn: zero,
                        rm: wk,
                    }),
                    1 | 3 => self.emit(Inst::Sha1p {
                        rd: d,
                        rn: zero,
                        rm: wk,
                    }),
                    2 => self.emit(Inst::Sha1m {
                        rd: d,
                        rn: zero,
                        rm: wk,
                    }),
                    _ => unreachable!(),
                }
                self.rev_lanes32(d)
            }
            VOp::Sha1NextE => {
                self.need(self.feat.sha, "SHA (FEAT_SHA1/FEAT_SHA256)")?;
                // Put ra[127:96] into lane 0, rotate left by 30 via SHA1H (zeroing upper
                // 96 bits), rotate lane 0 into lane 3 via EXT #4, and add to rb.
                let top = self.new_q();
                self.emit(Inst::Ext {
                    rd: top,
                    rn: ra,
                    rm: ra,
                    idx: 12,
                });
                let rot = self.new_q();
                self.emit(Inst::Sha1h { rd: rot, rn: top });
                let hi = self.new_q();
                self.emit(Inst::Ext {
                    rd: hi,
                    rn: rot,
                    rm: rot,
                    idx: 4,
                });
                self.v3(V3Op::Add, 2, rb, hi)
            }
            VOp::Sha1Msg1 => {
                self.need(self.feat.sha, "SHA (FEAT_SHA1/FEAT_SHA256)")?;
                // ra = [W3, W2, W1, W0], rb = [W7, W6, W5, W4].
                // ext(rb, ra, #8) = [W5, W4, W3, W2]; eor gives [W5^W3, W4^W2, W3^W1, W2^W0].
                let shifted = self.new_q();
                self.emit(Inst::Ext {
                    rd: shifted,
                    rn: rb,
                    rm: ra,
                    idx: 8,
                });
                self.vlog(VLog::Eor, ra, shifted)
            }
            VOp::Sha1Msg2 => {
                self.need(self.feat.sha, "SHA (FEAT_SHA1/FEAT_SHA256)")?;
                // Reverse 32-bit lanes to ARMv8 order, apply SHA1SU1, and reverse back.
                let d = self.rev_lanes32(ra);
                let s = self.rev_lanes32(rb);
                self.emit(Inst::Sha1su1 { rd: d, rn: s });
                self.rev_lanes32(d)
            }
            VOp::Sha256Msg1 => {
                self.need(self.feat.sha, "SHA (FEAT_SHA1/FEAT_SHA256)")?;
                // x86 SHA256MSG1 lane order [W0, W1, W2, W3] matches ARMv8 SHA256SU0 directly.
                let d = self.vlog(VLog::Orr, ra, ra);
                self.emit(Inst::Sha256su0 { rd: d, rn: rb });
                d
            }
            VOp::Sha256Msg2 => {
                self.need(self.feat.sha, "SHA (FEAT_SHA1/FEAT_SHA256)")?;
                // SHA256SU1 adds [rn[1], rn[2], rn[3], rm[0]] in addition to sigma1(rm[2..=3]).
                // Passing rn = 0 and rm = [0, 0, rb[2], rb[3]] zeroes that extra addend.
                let zero = self.movi(0, true);
                let z = self.v3(V3Op::Zip2, 3, zero, rb);
                let d = self.vlog(VLog::Orr, ra, ra);
                self.emit(Inst::Sha256su1 {
                    rd: d,
                    rn: zero,
                    rm: z,
                });
                d
            }
        })
    }

    /// Reverse the four 32-bit lanes of a 128-bit vector: `[x0, x1, x2, x3]` -> `[x3, x2, x1, x0]`.
    fn rev_lanes32(&mut self, r: Reg) -> Reg {
        let t = self.v2(V2Op::Rev64, 2, true, r);
        let out = self.new_q();
        self.emit(Inst::Ext {
            rd: out,
            rn: t,
            rm: t,
            idx: 8,
        });
        out
    }

    /// Lower x86 `SHA256RNDS2 dst, src, <xmm0>` to ARMv8 `SHA256H` + `SHA256H2`.
    /// `dst = [H0, G0, D0, C0]`, `src = [F0, E0, B0, A0]`, `wk = [WK0, WK1, _, _]`.
    /// Repacks into `abcd = [A0, B0, C0, D0]` and `efgh = [E0, F0, G0, H0]`, runs
    /// 4-round `SHA256H`/`SHA256H2` (whose upper 64 bits hold `[A2, B2]` and `[E2, F2]`
    /// independent of `wk[2..=3]`), and repacks `[F2, E2, B2, A2]`.
    fn vsha256rnds2(&mut self, dst: Value, src: Value, wk: Value) -> Result<Reg, Error> {
        self.need(self.feat.sha, "SHA (FEAT_SHA1/FEAT_SHA256)")?;
        let rdst = self.val(dst)?;
        let rsrc = self.val(src)?;
        let rwk = self.val(wk)?;
        let src_r = self.v2(V2Op::Rev64, 2, true, rsrc);
        let dst_r = self.v2(V2Op::Rev64, 2, true, rdst);
        let abcd = self.v3(V3Op::Zip2, 3, src_r, dst_r);
        let efgh = self.v3(V3Op::Zip1, 3, src_r, dst_r);
        let abcd_out = self.vlog(VLog::Orr, abcd, abcd);
        self.emit(Inst::Sha256h {
            rd: abcd_out,
            rn: efgh,
            rm: rwk,
        });
        self.emit(Inst::Sha256h2 {
            rd: efgh,
            rn: abcd,
            rm: rwk,
        });
        let out_r = self.v3(V3Op::Zip2, 3, efgh, abcd_out);
        Ok(self.v2(V2Op::Rev64, 2, true, out_r))
    }

    fn mull(&mut self, signed: bool, esz: u8, q: bool, rn: Reg, rm: Reg) -> Reg {
        let d = self.new_q();
        self.emit(Inst::MulL {
            signed,
            esz,
            q,
            rd: d,
            rn,
            rm,
        });
        d
    }

    /// PSLL/PSRL/PSRA by an immediate.
    fn vshift_imm(&mut self, kind: VShift, esz: u8, a: Value, amt: u8) -> Result<Reg, Error> {
        let ra = self.val(a)?;
        let bits = 8u8 << esz;
        Ok(match (kind, amt) {
            (_, 0) => ra,
            (VShift::Ashr, n) => self.vshift(VSh::Sshr, esz, ra, n.min(bits)),
            (_, n) if n >= bits => self.movi(0, true),
            (VShift::Shl, n) => self.vshift(VSh::Shl, esz, ra, n),
            (VShift::Lshr, n) => self.vshift(VSh::Ushr, esz, ra, n),
        })
    }

    /// Lane `i` = lane `sel[i]` of `a ‖ b`. Recognises identity, wider-lane
    /// shuffles, DUP, EXT, ZIP/UZP/TRN, REV32, and REV64 (alone or over a
    /// 64-bit half shuffle), falling back to DUP/copy + INS per moved lane.
    /// If `v` is a single-lane broadcast of element size `esz` (`2` or `3`),
    /// return `(source_vec, lane)` so `FMulElem` can consume the source directly.
    fn broadcast_lane_src(&self, v: Value, esz: u8) -> Option<(Value, u8)> {
        let n = 16u8 >> esz;
        match self.f.op(v) {
            Op::VShuffle { esz: e2, a, b, sel } if e2 == esz => {
                let s0 = if a == b { sel[0] % n } else { sel[0] };
                if (1..n as usize).all(|i| (if a == b { sel[i] % n } else { sel[i] }) == s0) {
                    Some(if s0 < n { (a, s0) } else { (b, s0 - n) })
                } else {
                    None
                }
            }
            Op::VBroadcast { esz: e2, a } if e2 == esz && self.f.ty(a) == Ty::V128 => Some((a, 0)),
            _ => None,
        }
    }

    fn is_vzero(&self, v: Value) -> bool {
        matches!(self.f.op(v), Op::VFromInt(k) if self.konst(k) == Some(0))
    }

    fn shuffle(&mut self, esz: u8, a: Value, b: Value, sel: [u8; 8]) -> Result<Reg, Error> {
        let n = 16u8 >> esz;
        let ra = self.val(a)?;
        // With a == b, lane k of b is lane k of a.
        let mut sbuf = [0u8; 8];
        for i in 0..n as usize {
            sbuf[i] = if a == b { sel[i] % n } else { sel[i] };
        }
        let sel = &sbuf[..n as usize];
        if (0..n).all(|i| sel[i as usize] == i) {
            return Ok(ra);
        }
        // Fast zero-mask shuffles (`dpps $0x7f`/`$0x3f`, `dppd $0x13`) without
        // materializing a zero vector (`movi #0`).
        if a != b && self.is_vzero(b) {
            if (esz == 2 && sel == [0, 1, 4, 4]) || (esz == 3 && sel == [0, 2]) {
                let d = self.new_q();
                self.emit(Inst::FmovD { rd: d, rn: ra });
                return Ok(d);
            }
            let in_a = (0..n).filter(|&i| sel[i as usize] == i).count();
            if in_a + 1 == n as usize
                && let Some(zi) = (0..n).find(|&i| sel[i as usize] >= n)
            {
                let d = self.copy_q(a)?;
                self.emit(Inst::InsGpr {
                    esz,
                    rd: d,
                    di: zi,
                    rn: ZR,
                });
                return Ok(d);
            }
        }
        let rb = self.val(b)?;
        if (0..n).all(|i| sel[i as usize] == n + i) {
            return Ok(rb);
        }
        // Adjacent aligned pairs: widen element size (e.g. shufps 0x44 → zip1.2d).
        if esz < 3
            && sel
                .as_chunks::<2>()
                .0
                .iter()
                .all(|p| p[0] & 1 == 0 && p[1] == p[0] + 1)
        {
            let mut wide = [0u8; 8];
            for (k, p) in sel.as_chunks::<2>().0.iter().enumerate() {
                wide[k] = p[0] / 2;
            }
            return self.shuffle(esz + 1, a, b, wide);
        }
        let src = |s: u8| if s < n { (ra, s) } else { (rb, s - n) };
        if sel.iter().all(|&s| s == sel[0]) {
            let (rn, si) = src(sel[0]);
            let d = self.new_q();
            self.emit(Inst::DupElem { esz, rd: d, rn, si });
            return Ok(d);
        }
        // Single-source REV32 (reverses elements within each 32-bit word).
        if esz < 2 {
            let w = 4u8 >> esz;
            for (base, rx) in [(0u8, ra), (n, rb)] {
                if (0..n)
                    .all(|i| sel[i as usize] == base + (i & !(w - 1)) + (w - 1 - (i & (w - 1))))
                {
                    return Ok(self.v2(V2Op::Rev32, esz, true, rx));
                }
            }
        }
        let pairs: &[(u8, Reg, u8, Reg)] = if a == b {
            &[(0, ra, 0, ra)]
        } else {
            &[
                (0, ra, 0, ra),
                (n, rb, n, rb),
                (0, ra, n, rb),
                (n, rb, 0, ra),
            ]
        };
        // EXT: lanes j, j+1, … of x ‖ y.
        for &(x, rx, y, ry) in pairs {
            if let Some(j) = (1..n).find(|&j| {
                (0..n).all(|i| {
                    let want = if j + i < n { x + j + i } else { y + j + i - n };
                    sel[i as usize] == want
                })
            }) {
                let d = self.new_q();
                self.emit(Inst::Ext {
                    rd: d,
                    rn: rx,
                    rm: ry,
                    idx: j << esz,
                });
                return Ok(d);
            }
        }
        // Single-instruction NEON permutes (ZIP1/2, UZP1/2, TRN1/2).
        let half = n / 2;
        for &(x, rx, y, ry) in pairs {
            for op in [
                V3Op::Zip1,
                V3Op::Zip2,
                V3Op::Uzp1,
                V3Op::Uzp2,
                V3Op::Trn1,
                V3Op::Trn2,
            ] {
                let ok = (0..n).all(|i| {
                    let want = match op {
                        V3Op::Zip1 => {
                            if i & 1 == 0 {
                                x + i / 2
                            } else {
                                y + i / 2
                            }
                        }
                        V3Op::Zip2 => {
                            if i & 1 == 0 {
                                x + half + i / 2
                            } else {
                                y + half + i / 2
                            }
                        }
                        V3Op::Uzp1 => {
                            if i < half {
                                x + 2 * i
                            } else {
                                y + 2 * (i - half)
                            }
                        }
                        V3Op::Uzp2 => {
                            if i < half {
                                x + 2 * i + 1
                            } else {
                                y + 2 * (i - half) + 1
                            }
                        }
                        V3Op::Trn1 => {
                            if i & 1 == 0 {
                                x + i
                            } else {
                                y + i - 1
                            }
                        }
                        V3Op::Trn2 => {
                            if i & 1 == 0 {
                                x + i + 1
                            } else {
                                y + i
                            }
                        }
                        _ => unreachable!(),
                    };
                    sel[i as usize] == want
                });
                if ok {
                    return Ok(self.v3(op, esz, rx, ry));
                }
            }
        }
        // Reversed 64-bit halves: shuffle the two 64-bit halves, then REV64
        // (hits shufps 0xB1 → 1 rev64, shufps/pshufd 0x1B → ext + rev64).
        if esz < 3 {
            let h = 8u8 >> esz;
            let mut halves = [0u8; 8];
            let ok = (0..2usize).all(|k| {
                let base = sel[k * h as usize + h as usize - 1];
                if !base.is_multiple_of(h) {
                    return false;
                }
                let m =
                    (0..h as usize).all(|i| sel[k * h as usize + i] == base + (h - 1 - i as u8));
                if m {
                    halves[k] = base / h;
                }
                m
            });
            if ok {
                let t = self.shuffle(3, a, b, halves)?;
                return Ok(self.v2(V2Op::Rev64, esz, true, t));
            }
        }
        let in_a = (0..n).filter(|&i| sel[i as usize] == i).count();
        let in_b = (0..n).filter(|&i| sel[i as usize] == n + i).count();
        // Check whether a 2-instruction `ext`/`zip`/`uzp`/`trn` + 1×`ins` beats
        // `copy_q + k×ins` (covers 2-source `shufps`/`blendps` and 3D cross-products).
        let mut best_ext: Option<(u8, Reg, u8, Reg, u8, usize)> = None;
        for &(x, rx, y, ry) in pairs {
            for j in 1..n {
                let hits = (0..n)
                    .filter(|&i| {
                        let want = if j + i < n { x + j + i } else { y + j + i - n };
                        sel[i as usize] == want
                    })
                    .count();
                if hits > in_a.max(in_b) && best_ext.is_none_or(|t| hits > t.5) {
                    best_ext = Some((x, rx, y, ry, j, hits));
                }
            }
        }
        if best_ext.is_none_or(|t| t.5 < (n - 1) as usize) && in_a.max(in_b) < (n - 1) as usize {
            for &(x, rx, y, ry) in pairs {
                for op in [
                    V3Op::Zip1,
                    V3Op::Zip2,
                    V3Op::Uzp1,
                    V3Op::Uzp2,
                    V3Op::Trn1,
                    V3Op::Trn2,
                ] {
                    let mut miss = u8::MAX;
                    let mut misses = 0u8;
                    for i in 0..n {
                        let want = match op {
                            V3Op::Zip1 => {
                                if i & 1 == 0 {
                                    x + i / 2
                                } else {
                                    y + i / 2
                                }
                            }
                            V3Op::Zip2 => {
                                if i & 1 == 0 {
                                    x + half + i / 2
                                } else {
                                    y + half + i / 2
                                }
                            }
                            V3Op::Uzp1 => {
                                if i < half {
                                    x + 2 * i
                                } else {
                                    y + 2 * (i - half)
                                }
                            }
                            V3Op::Uzp2 => {
                                if i < half {
                                    x + 2 * i + 1
                                } else {
                                    y + 2 * (i - half) + 1
                                }
                            }
                            V3Op::Trn1 => {
                                if i & 1 == 0 {
                                    x + i
                                } else {
                                    y + i - 1
                                }
                            }
                            V3Op::Trn2 => {
                                if i & 1 == 0 {
                                    x + i + 1
                                } else {
                                    y + i
                                }
                            }
                            _ => unreachable!(),
                        };
                        if sel[i as usize] != want {
                            miss = i;
                            misses += 1;
                            if misses > 1 {
                                break;
                            }
                        }
                    }
                    if misses == 1 {
                        let d = self.v3(op, esz, rx, ry);
                        let (rn, si) = src(sel[miss as usize]);
                        self.emit(Inst::InsElem {
                            esz,
                            rd: d,
                            di: miss,
                            rn,
                            si,
                        });
                        return Ok(d);
                    }
                }
            }
        }
        let (d, fixed, ext_cfg) = if let Some((x, rx, y, ry, j, _)) = best_ext {
            let d = self.new_q();
            self.emit(Inst::Ext {
                rd: d,
                rn: rx,
                rm: ry,
                idx: j << esz,
            });
            (d, u8::MAX, Some((x, y, j)))
        } else if in_a == 0 && in_b == 0 {
            let (rn, si) = src(sel[0]);
            let d = self.new_q();
            self.emit(Inst::DupElem { esz, rd: d, rn, si });
            (d, sel[0], None)
        } else if in_b > in_a {
            (self.copy_q(b)?, u8::MAX, None)
        } else {
            (self.copy_q(a)?, u8::MAX, None)
        };
        let base_b = ext_cfg.is_none() && in_b > in_a;
        for i in 0..n {
            let s = sel[i as usize];
            let placed = if let Some((x, y, j)) = ext_cfg {
                let want = if j + i < n { x + j + i } else { y + j + i - n };
                s == want
            } else if fixed != u8::MAX {
                s == fixed
            } else if base_b {
                s == n + i
            } else {
                s == i
            };
            if placed {
                continue;
            }
            let (rn, si) = src(s);
            self.emit(Inst::InsElem {
                esz,
                rd: d,
                di: i,
                rn,
                si,
            });
        }
        Ok(d)
    }

    /// PMOVMSKB (`esz` 0), MOVMSKPS (2), MOVMSKPD (3): gather the sign bits
    /// with USHR + USRA, then one byte from each half.
    fn movmask(&mut self, esz: u8, a: Value) -> Result<Reg, Error> {
        let ra = self.val(a)?;
        let bits = 8u8 << esz;
        let t = self.vshift(VSh::Ushr, esz, ra, bits - 1);
        // Each step packs the upper half's bits right above the lower's.
        let (mut e, mut packed) = (esz, 1u8);
        while e < 3 {
            let half = 8u8 << e;
            e += 1;
            self.emit(Inst::VShift {
                op: VSh::Usra,
                esz: e,
                q: true,
                rd: t,
                rn: t,
                amt: half - packed,
            });
            packed *= 2;
        }
        if esz == 0 {
            // Pack byte 8 into byte 1 inside NEON, then one 16-bit `umov` (1 domain hop).
            self.emit(Inst::InsElem {
                esz: 0,
                rd: t,
                di: 1,
                rn: t,
                si: 8,
            });
            let d = self.new_v();
            self.emit(Inst::Umov {
                esz: 1,
                rd: d,
                rn: t,
                si: 0,
            });
            return Ok(d);
        }
        let lo = self.new_v();
        self.emit(Inst::Umov {
            esz: 0,
            rd: lo,
            rn: t,
            si: 0,
        });
        let hi = self.new_v();
        self.emit(Inst::Umov {
            esz: 0,
            rd: hi,
            rn: t,
            si: 8,
        });
        let d = self.new_v();
        self.alu_to(AluOp::Orr, Sz::W, d, lo, hi, Shift::Lsl, 8 >> esz);
        Ok(d)
    }

    fn cvt_v(&mut self, kind: CvtV, a: Value) -> Result<Reg, Error> {
        let ra = self.val(a)?;
        let to_int = |l: &mut Self, esz: u8, trunc: bool, r: Reg| {
            let op = if trunc {
                V2Op::Frint32z
            } else {
                V2Op::Frint32x
            };
            let t = l.v2(op, esz, true, r);
            l.v2(V2Op::Fcvtzs, esz, true, t)
        };
        Ok(match kind {
            CvtV::DqToPs => self.v2(V2Op::Scvtf, 2, true, ra),
            CvtV::PsToDq { trunc } => to_int(self, 2, trunc, ra),
            CvtV::DqToPd => {
                let d = self.new_q();
                self.emit(Inst::VShift {
                    op: VSh::Sshll,
                    esz: 2,
                    q: false,
                    rd: d,
                    rn: ra,
                    amt: 0,
                });
                self.v2(V2Op::Scvtf, 3, true, d)
            }
            CvtV::PdToDq { trunc } => {
                let t = to_int(self, 3, trunc, ra);
                self.v2(V2Op::Xtn, 2, false, t)
            }
            CvtV::PsToPd => self.v2(V2Op::Fcvtl, 3, false, ra),
            CvtV::PdToPs => self.v2(V2Op::Fcvtn, 2, false, ra),
            CvtV::PhToPsLo | CvtV::PhToPsHi => {
                // Intel SDM: VCVTPH2PS ignores MXCSR.DAZ and MXCSR.FTZ.
                let hi = kind == CvtV::PhToPsHi;
                let old_fpcr = self.new_v();
                self.emit(Inst::MrsFp {
                    reg: FpReg::Fpcr,
                    rd: old_fpcr,
                });
                let flush_mask = self.mov_const(fpenv::FZ | fpenv::FZ16 | fpenv::FIZ, Sz::W);
                let flush_bits = self.alu(AluOp::And, Sz::W, old_fpcr, flush_mask);
                let skip_set = self.label();
                self.emit(Inst::Cbz {
                    nz: false,
                    sz: Sz::W,
                    rt: flush_bits,
                    target: skip_set,
                });
                self.out.push(MInst::SkipBegin);
                let clean = self.alu(AluOp::Bic, Sz::W, old_fpcr, flush_mask);
                self.emit(Inst::MsrFp {
                    reg: FpReg::Fpcr,
                    rn: clean,
                });
                self.out.push(MInst::SkipEnd);
                self.out.push(MInst::Label(skip_set));
                let d = self.v2(V2Op::Fcvtl, 2, hi, ra);
                let skip_rst = self.label();
                self.emit(Inst::Cbz {
                    nz: false,
                    sz: Sz::W,
                    rt: flush_bits,
                    target: skip_rst,
                });
                self.out.push(MInst::SkipBegin);
                self.emit(Inst::MsrFp {
                    reg: FpReg::Fpcr,
                    rn: old_fpcr,
                });
                self.out.push(MInst::SkipEnd);
                self.out.push(MInst::Label(skip_rst));
                d
            }
        })
    }

    /// A fresh vector register holding a copy of `v` (an operand some
    /// instruction merges into).
    fn copy_q(&mut self, v: Value) -> Result<Reg, Error> {
        let r = self.val(v)?;
        let d = self.new_q();
        self.emit(Inst::VLogic {
            op: VLog::Orr,
            rd: d,
            rn: r,
            rm: r,
        });
        Ok(d)
    }

    fn movi(&mut self, imm: u64, q: bool) -> Reg {
        let d = self.new_q();
        self.emit(Inst::Movi { rd: d, imm, q });
        d
    }

    fn v3(&mut self, op: V3Op, esz: u8, rn: Reg, rm: Reg) -> Reg {
        let d = self.new_q();
        self.emit(Inst::V3 {
            op,
            esz,
            rd: d,
            rn,
            rm,
        });
        d
    }

    pub(super) fn v2(&mut self, op: V2Op, esz: u8, q: bool, rn: Reg) -> Reg {
        let d = self.new_q();
        self.emit(Inst::V2 {
            op,
            esz,
            q,
            rd: d,
            rn,
        });
        d
    }

    fn vlog(&mut self, op: VLog, rn: Reg, rm: Reg) -> Reg {
        let d = self.new_q();
        self.emit(Inst::VLogic { op, rd: d, rn, rm });
        d
    }

    fn vshift(&mut self, op: VSh, esz: u8, rn: Reg, amt: u8) -> Reg {
        let d = self.new_q();
        self.emit(Inst::VShift {
            op,
            esz,
            q: true,
            rd: d,
            rn,
            amt,
        });
        d
    }

    /// CMPSS/CMPPS: all-ones lanes where `a pred b`. Scalar: the other
    /// lanes of `a` (scalar FCMxx with FPCR.NEP keeps them from `rm`).
    /// FCMEQ is quiet (EQ, NEQ, ORD, UNORD); FCMGE/FCMGT signal on a QNaN
    /// (LT, LE, NLT, NLE), as x86 does.
    fn fcmp_mask(
        &mut self,
        v: Value,
        pred: u8,
        esz: u8,
        scalar: bool,
        a: Value,
        b: Value,
    ) -> Result<Reg, Error> {
        let (ra, rb) = (self.val(a)?, self.val(b)?);
        let cmp = |l: &mut Self, op: V3Op, rn: Reg, rm: Reg| {
            let d = l.new_q();
            l.emit(if scalar {
                Inst::FcmScalar {
                    op,
                    esz,
                    rd: d,
                    rn,
                    rm,
                }
            } else {
                Inst::V3 {
                    op,
                    esz,
                    rd: d,
                    rn,
                    rm,
                }
            });
            d
        };
        let self_ord = |l: &mut Self, val: Value, r: Reg| {
            let key = (val.0, esz, scalar);
            if let Some(&(_, cached)) = l.fcmp_self_eq.iter().find(|&&(k, _)| k == key) {
                return cached;
            }
            let d = cmp(l, V3Op::Fcmeq, r, r);
            l.fcmp_self_eq.push((key, d));
            d
        };
        // Lane-0 mask for scalar negation (with AFP/NEP).
        let lane0 = if esz == 2 { 0xffff_ffff } else { u64::MAX };
        if pred >= 8 {
            // Extended AVX predicates 8..=31 (exact ordered/unordered + quiet/signaling).
            let q_ord = |l: &mut Self| {
                let ta = self_ord(l, a, ra);
                let tb = self_ord(l, b, rb);
                l.vlog(VLog::And, ta, tb)
            };
            let q_lt = |l: &mut Self, x: Reg, y: Reg| {
                let ord = q_ord(l);
                let sx = l.vlog(VLog::And, x, ord);
                let sy = l.vlog(VLog::And, y, ord);
                cmp(l, V3Op::Fcmgt, sy, sx)
            };
            let q_le = |l: &mut Self, x: Reg, y: Reg| {
                let ord = q_ord(l);
                let sx = l.vlog(VLog::And, x, ord);
                let sy = l.vlog(VLog::And, y, ord);
                let le = cmp(l, V3Op::Fcmge, sy, sx);
                l.vlog(VLog::And, le, ord)
            };
            let res = match pred & 31 {
                8 => {
                    // EQ_UQ: (a == b) || NaN (quiet)
                    let eq = cmp(self, V3Op::Fcmeq, ra, rb);
                    let ord = q_ord(self);
                    let unord = self.v2(V2Op::Not, 0, true, ord);
                    self.vlog(VLog::Orr, eq, unord)
                }
                9 => {
                    // NGE_US: !(a >= b) (signaling)
                    let ge = cmp(self, V3Op::Fcmge, ra, rb);
                    self.v2(V2Op::Not, 0, true, ge)
                }
                10 => {
                    // NGT_US: !(a > b) (signaling)
                    let gt = cmp(self, V3Op::Fcmgt, ra, rb);
                    self.v2(V2Op::Not, 0, true, gt)
                }
                11 => {
                    // FALSE_OQ (quiet: still signals on SNaN)
                    let _ = cmp(self, V3Op::Fcmeq, ra, rb);
                    self.movi(0, true)
                }
                12 => {
                    // NEQ_OQ: (a != b) && !NaN (quiet)
                    let eq = cmp(self, V3Op::Fcmeq, ra, rb);
                    let ord = q_ord(self);
                    self.vlog(VLog::Bic, ord, eq)
                }
                13 => cmp(self, V3Op::Fcmge, ra, rb), // GE_OS
                14 => cmp(self, V3Op::Fcmgt, ra, rb), // GT_OS
                15 => {
                    // TRUE_UQ (quiet: still signals on SNaN)
                    let _ = cmp(self, V3Op::Fcmeq, ra, rb);
                    self.movi(u64::MAX, true)
                }
                16 => {
                    // EQ_OS (signaling)
                    let _ = cmp(self, V3Op::Fcmge, ra, rb);
                    cmp(self, V3Op::Fcmeq, ra, rb)
                }
                17 => q_lt(self, ra, rb), // LT_OQ
                18 => q_le(self, ra, rb), // LE_OQ
                19 => {
                    // UNORD_S (signaling)
                    let _ = cmp(self, V3Op::Fcmge, ra, rb);
                    let ord = q_ord(self);
                    self.v2(V2Op::Not, 0, true, ord)
                }
                20 => {
                    // NEQ_US (signaling)
                    let _ = cmp(self, V3Op::Fcmge, ra, rb);
                    let eq = cmp(self, V3Op::Fcmeq, ra, rb);
                    self.v2(V2Op::Not, 0, true, eq)
                }
                21 => {
                    // NLT_UQ (quiet)
                    let lt = q_lt(self, ra, rb);
                    self.v2(V2Op::Not, 0, true, lt)
                }
                22 => {
                    // NLE_UQ (quiet)
                    let le = q_le(self, ra, rb);
                    self.v2(V2Op::Not, 0, true, le)
                }
                23 => {
                    // ORD_S (signaling)
                    let _ = cmp(self, V3Op::Fcmge, ra, rb);
                    q_ord(self)
                }
                24 => {
                    // EQ_US (signaling)
                    let _ = cmp(self, V3Op::Fcmge, ra, rb);
                    let eq = cmp(self, V3Op::Fcmeq, ra, rb);
                    let ord = q_ord(self);
                    let unord = self.v2(V2Op::Not, 0, true, ord);
                    self.vlog(VLog::Orr, eq, unord)
                }
                25 => {
                    // NGE_UQ: !(b <= a) (quiet)
                    let ge = q_le(self, rb, ra);
                    self.v2(V2Op::Not, 0, true, ge)
                }
                26 => {
                    // NGT_UQ: !(b < a) (quiet)
                    let gt = q_lt(self, rb, ra);
                    self.v2(V2Op::Not, 0, true, gt)
                }
                27 => {
                    // FALSE_OS (signaling)
                    let _ = cmp(self, V3Op::Fcmge, ra, rb);
                    self.movi(0, true)
                }
                28 => {
                    // NEQ_OS (signaling)
                    let _ = cmp(self, V3Op::Fcmge, ra, rb);
                    let eq = cmp(self, V3Op::Fcmeq, ra, rb);
                    let ord = q_ord(self);
                    self.vlog(VLog::Bic, ord, eq)
                }
                29 => q_le(self, rb, ra), // GE_OQ
                30 => q_lt(self, rb, ra), // GT_OQ
                _ => {
                    // 31: TRUE_US (signaling)
                    let _ = cmp(self, V3Op::Fcmge, ra, rb);
                    self.movi(u64::MAX, true)
                }
            };
            return if scalar {
                if self.skip_upper_lane(v, esz) {
                    Ok(res)
                } else if self.upper_zero(a, esz) {
                    let k = self.movi(lane0, false);
                    Ok(self.vlog(VLog::And, res, k))
                } else {
                    let d = self.copy_upper_base(a, esz)?;
                    self.emit(Inst::InsLane0 {
                        esz,
                        rd: d,
                        rn: res,
                    });
                    Ok(d)
                }
            } else {
                Ok(res)
            };
        }
        let keep_lanes = scalar && self.feat.afp;
        let t = match pred & 3 {
            0 => cmp(self, V3Op::Fcmeq, rb, ra),
            1 => cmp(self, V3Op::Fcmgt, rb, ra),
            2 => cmp(self, V3Op::Fcmge, rb, ra),
            _ => {
                // ORD: (a == a) & (b == b).
                let ta = self_ord(self, a, ra);
                let tb = self_ord(self, b, rb);
                if keep_lanes {
                    let k = self.movi(lane0, false);
                    let u = self.vlog(VLog::Bic, k, tb);
                    self.vlog(VLog::Bic, ta, u)
                } else {
                    self.vlog(VLog::And, ta, tb)
                }
            }
        };
        // UNORD/NEQ/NLT/NLE (and ORD's inverse): flip the computed lanes.
        let neg = (pred & 3 == 3) != (pred >= 4);
        let dead_or_def = scalar && self.skip_upper_lane(v, esz);
        let uz_a = scalar && !self.feat.afp && self.upper_zero(a, esz);
        let skip_ins = dead_or_def || uz_a;
        let res = match (neg, keep_lanes || (uz_a && !dead_or_def)) {
            (false, _) => t,
            (true, true) => {
                let k = self.movi(lane0, false);
                self.vlog(VLog::Eor, t, k)
            }
            (true, false) => self.v2(V2Op::Not, 0, true, t),
        };
        if scalar && !self.feat.afp && !skip_ins {
            let d = self.copy_upper_base(a, esz)?;
            self.emit(Inst::InsLane0 {
                esz,
                rd: d,
                rn: res,
            });
            Ok(d)
        } else {
            Ok(res)
        }
    }

    /// Software MXCSR.DE: detect a denormal input
    /// when a computed lane has no higher-priority exception, unless DAZ is
    /// set. With `store`, ORs DE into `CpuState.mxcsr`; otherwise returns the
    /// `0`/`2` flag register for [`Self::fcheck_xm`]. Integer SIMD only, so it
    /// raises no floating-point exceptions itself.
    fn denorm(
        &mut self,
        kind: Denorm,
        esz: u8,
        scalar: bool,
        a: Value,
        b: Value,
        store: bool,
    ) -> Result<Option<Reg>, Error> {
        let (ra, rb) = (self.val(a)?, self.val(b)?);
        let bits = 8u8 << esz;
        let ones = self.movi(u64::MAX, true);
        // Without the sign: t = x << 1; denormal ⟺ t - 1 < 2^(mantissa+1) - 1.
        let kd = self.vshift(VSh::Ushr, esz, ones, if esz == 2 { 8 } else { 11 });
        let denormal = |l: &mut Self, t: Reg, k: Reg| {
            let u = l.v3(V3Op::Add, esz, t, ones);
            l.v3(V3Op::Cmhi, esz, k, u)
        };
        let mask = match kind {
            Denorm::Sqrt => {
                // Positive denormals only: x - 1 < 2^mantissa - 1 (sign clear).
                let k = self.vshift(VSh::Ushr, esz, ones, if esz == 2 { 9 } else { 12 });
                denormal(self, ra, k)
            }
            Denorm::One => {
                let ta = self.vshift(VSh::Shl, esz, ra, 1);
                denormal(self, ta, kd)
            }
            Denorm::Two | Denorm::Div => {
                let ta = self.vshift(VSh::Shl, esz, ra, 1);
                let tb = self.vshift(VSh::Shl, esz, rb, 1);
                let da = denormal(self, ta, kd);
                let db = denormal(self, tb, kd);
                let mut m = self.vlog(VLog::Orr, da, db);
                // NaN ⟺ t > all-ones exponent << (mantissa + 1).
                let kn = self.vshift(VSh::Shl, esz, ones, bits - if esz == 2 { 8 } else { 11 });
                let na = self.v3(V3Op::Cmhi, esz, ta, kn);
                let nb = self.v3(V3Op::Cmhi, esz, tb, kn);
                let n = self.vlog(VLog::Orr, na, nb);
                m = self.vlog(VLog::Bic, m, n);
                if kind == Denorm::Div {
                    let z = self.v2(V2Op::Cmeq0, esz, true, tb);
                    m = self.vlog(VLog::Bic, m, z);
                }
                m
            }
        };
        let lanes = if scalar {
            mask
        } else {
            self.v2(V2Op::Umaxv, 2, true, mask)
        };
        let w = self.new_v();
        self.emit(Inst::FmovFromV {
            sz: Sz::W,
            rd: w,
            rn: lanes,
        });
        let de = self.logimm(LogOp::And, Sz::W, w, 2);
        let m = self.new_v();
        self.emit(Inst::Ld {
            sz: MSz::W,
            rt: m,
            rn: Reg::P(STATE),
            off: state::MXCSR as i32,
            acq: false,
        });
        // DAZ (bit 6) shifted onto DE (bit 1) clears it.
        let de2 = self.new_v();
        self.alu_to(AluOp::Bic, Sz::W, de2, de, m, Shift::Lsr, 5);
        if store {
            let m2 = self.alu(AluOp::Orr, Sz::W, m, de2);
            self.emit(Inst::St {
                sz: MSz::W,
                rt: m2,
                rn: Reg::P(STATE),
                off: state::MXCSR as i32,
                rel: false,
            });
            Ok(None)
        } else {
            Ok(Some(de2))
        }
    }

    /// Single-rounding FMA3 lowering: scalar `fmadd`/`fmsub`/`fnmadd`/`fnmsub`
    /// and packed `fmla`/`fmls` (+ `fneg`/`bsl` for `msub`/`nmsub`/`maddsub`/`msubadd`).
    #[allow(clippy::too_many_arguments)]
    fn ffma(
        &mut self,
        v: Value,
        op: FmaOp,
        esz: u8,
        scalar: bool,
        base: Value,
        x: Value,
        y: Value,
        z: Value,
    ) -> Result<Reg, Error> {
        if scalar {
            let (rx, ry, rz) = (self.val(x)?, self.val(y)?, self.val(z)?);
            let aop = match op {
                FmaOp::Madd => FMulAddOp::Fmadd,
                FmaOp::Msub => FMulAddOp::Fnmsub,
                FmaOp::Nmadd => FMulAddOp::Fmsub,
                FmaOp::Nmsub => FMulAddOp::Fnmadd,
                FmaOp::MaddSub | FmaOp::MsubAdd => {
                    return Err(Error::Internal("scalar maddsub/msubadd".into()));
                }
            };
            let t = self.new_q();
            self.emit(Inst::FMulAdd {
                op: aop,
                esz,
                rd: t,
                rn: rx,
                rm: ry,
                ra: rz,
            });
            // With FPCR.NEP=1 (`afp`), ARM64 FMADD copies upper lanes from `ra` (`z`),
            // NOT `rn`; without `afp`, upper lanes are zeroed.
            let upper_ok = if self.feat.afp {
                base == z
                    || (self.upper_zero(base, esz) && self.upper_zero(z, esz))
                    || self.dead_upper_lane(v, esz)
            } else {
                self.upper_zero(base, esz) || self.skip_upper_lane(v, esz)
            };
            if upper_ok {
                Ok(t)
            } else {
                let d = self.copy_upper_base(base, esz)?;
                self.emit(Inst::InsLane0 { esz, rd: d, rn: t });
                Ok(d)
            }
        } else {
            // Bit-exact `fmla`/`fmls vd.{4s,2d}, vn.{4s,2d}, vm.{s,d}[lane]` ONLY
            // when `y` is a single-lane broadcast (`x` stays `rn` for exact x86
            // dual-NaN payload order!).
            let rx = self.val(x)?;
            let y_elem = if matches!(esz, 2 | 3)
                && let Some((src, lane)) = self.broadcast_lane_src(y, esz)
            {
                Some((self.val(src)?, lane))
            } else {
                None
            };
            let ry = if y_elem.is_none() {
                Some(self.val(y)?)
            } else {
                None
            };
            let emit_fmla = |l: &mut Self, sub: bool, rd: Reg| {
                if let Some((rsrc, lane)) = y_elem {
                    l.emit(Inst::VFmlaElem {
                        sub,
                        esz,
                        rd,
                        rn: rx,
                        rm: rsrc,
                        lane,
                    });
                } else {
                    l.emit(Inst::VFmla {
                        sub,
                        esz,
                        rd,
                        rn: rx,
                        rm: ry.unwrap(),
                    });
                }
            };
            match op {
                FmaOp::Madd | FmaOp::Nmadd => {
                    let d = self.copy_q(z)?;
                    emit_fmla(self, op == FmaOp::Nmadd, d);
                    Ok(d)
                }
                FmaOp::Msub | FmaOp::Nmsub => {
                    let rz = self.val(z)?;
                    let d = self.v2(V2Op::Fneg, esz, true, rz);
                    emit_fmla(self, op == FmaOp::Nmsub, d);
                    Ok(d)
                }
                FmaOp::MaddSub | FmaOp::MsubAdd => {
                    let rz = self.val(z)?;
                    let nz = self.v2(V2Op::Fneg, esz, true, rz);
                    // Even lanes = all-1s, odd lanes = all-0s.
                    let mask = if esz == 2 {
                        self.movi(0x0000_0000_ffff_ffff, true)
                    } else {
                        self.movi(u64::MAX, false)
                    };
                    let (even, odd) = if op == FmaOp::MaddSub {
                        (nz, rz)
                    } else {
                        (rz, nz)
                    };
                    self.emit(Inst::Bsl {
                        rd: mask,
                        rn: even,
                        rm: odd,
                    });
                    emit_fmla(self, false, mask);
                    Ok(mask)
                }
            }
        }
    }

    /// F16C `vcvtps2ph`: convert 4 f32 lanes in `lo` (and optionally 4 in `hi`) to
    /// IEEE-754 binary16, honoring MXCSR DAZ (`FIZ`) on f32 inputs, ignoring FTZ
    /// (`FZ`/`FZ16`) on f16 outputs, and applying `imm8` rounding override.
    fn fcvt_ps2ph(&mut self, imm: u8, lo: Value, hi: Option<Value>) -> Result<Reg, Error> {
        let rlo = self.val(lo)?;
        let rhi = match hi {
            Some(h) => Some(self.val(h)?),
            None => None,
        };
        let old_fpcr = self.new_v();
        self.emit(Inst::MrsFp {
            reg: FpReg::Fpcr,
            rd: old_fpcr,
        });
        let clear_mask = if imm & 4 != 0 {
            fpenv::FZ | fpenv::FZ16
        } else {
            fpenv::FZ | fpenv::FZ16 | (3u64 << 22)
        };
        let km = self.mov_const(clear_mask, Sz::W);
        let mut new_fpcr = self.alu(AluOp::Bic, Sz::W, old_fpcr, km);
        if imm & 4 == 0 {
            let rmode = [0u64, 2 << 22, 1 << 22, 3 << 22][(imm & 3) as usize];
            if rmode != 0 {
                let kr = self.mov_const(rmode, Sz::W);
                new_fpcr = self.alu(AluOp::Orr, Sz::W, new_fpcr, kr);
            }
        }
        let diff = self.alu(AluOp::Eor, Sz::W, old_fpcr, new_fpcr);
        let skip_set = self.label();
        self.emit(Inst::Cbz {
            nz: false,
            sz: Sz::W,
            rt: diff,
            target: skip_set,
        });
        self.out.push(MInst::SkipBegin);
        self.emit(Inst::MsrFp {
            reg: FpReg::Fpcr,
            rn: new_fpcr,
        });
        self.out.push(MInst::SkipEnd);
        self.out.push(MInst::Label(skip_set));
        let d = self.v2(V2Op::Fcvtn, 1, false, rlo);
        if let Some(rh) = rhi {
            self.emit(Inst::V2 {
                op: V2Op::Fcvtn,
                esz: 1,
                q: true,
                rd: d,
                rn: rh,
            });
        }
        let skip_rst = self.label();
        self.emit(Inst::Cbz {
            nz: false,
            sz: Sz::W,
            rt: diff,
            target: skip_rst,
        });
        self.out.push(MInst::SkipBegin);
        self.emit(Inst::MsrFp {
            reg: FpReg::Fpcr,
            rn: old_fpcr,
        });
        self.out.push(MInst::SkipEnd);
        self.out.push(MInst::Label(skip_rst));
        Ok(d)
    }

    /// 3-operand software MXCSR.DE for FMA3 (`a * b + c`).
    fn denorm3(
        &mut self,
        op: FmaOp,
        esz: u8,
        scalar: bool,
        [a, b, c]: [Value; 3],
        store: bool,
    ) -> Result<Option<Reg>, Error> {
        let (ra, rb, rc) = (self.val(a)?, self.val(b)?, self.val(c)?);
        let bits = 8u8 << esz;
        let ones = self.movi(u64::MAX, true);
        let kd = self.vshift(VSh::Ushr, esz, ones, if esz == 2 { 8 } else { 11 });
        let denormal = |l: &mut Self, t: Reg, k: Reg| {
            let u = l.v3(V3Op::Add, esz, t, ones);
            l.v3(V3Op::Cmhi, esz, k, u)
        };
        let ta = self.vshift(VSh::Shl, esz, ra, 1);
        let tb = self.vshift(VSh::Shl, esz, rb, 1);
        let tc = self.vshift(VSh::Shl, esz, rc, 1);
        let da = denormal(self, ta, kd);
        let db = denormal(self, tb, kd);
        let dc = denormal(self, tc, kd);
        let dab = self.vlog(VLog::Orr, da, db);
        let mut m = self.vlog(VLog::Orr, dab, dc);
        // Suppress DE on lanes with higher-priority IE: any NaN, 0 * Inf, or Inf - Inf.
        let kn = self.vshift(VSh::Shl, esz, ones, bits - if esz == 2 { 8 } else { 11 });
        let na = self.v3(V3Op::Cmhi, esz, ta, kn);
        let nb = self.v3(V3Op::Cmhi, esz, tb, kn);
        let nc = self.v3(V3Op::Cmhi, esz, tc, kn);
        let nab = self.vlog(VLog::Orr, na, nb);
        let n = self.vlog(VLog::Orr, nab, nc);
        let za = self.v2(V2Op::Cmeq0, esz, true, ta);
        let zb = self.v2(V2Op::Cmeq0, esz, true, tb);
        let infa = self.v3(V3Op::Cmeq, esz, ta, kn);
        let infb = self.v3(V3Op::Cmeq, esz, tb, kn);
        let infc = self.v3(V3Op::Cmeq, esz, tc, kn);
        let z0 = self.vlog(VLog::And, za, infb);
        let z1 = self.vlog(VLog::And, zb, infa);
        let zi = self.vlog(VLog::Orr, z0, z1);
        // Inf - Inf: (infa | infb) & infc with opposite effective signs of (±a*b) and (±c).
        let infab = self.vlog(VLog::Orr, infa, infb);
        let inf_both = self.vlog(VLog::And, infab, infc);
        let sab = self.vlog(VLog::Eor, ra, rb);
        let mut sgn = self.vlog(VLog::Eor, sab, rc);
        match op {
            FmaOp::Madd | FmaOp::Nmsub => {}
            FmaOp::Msub | FmaOp::Nmadd => sgn = self.vlog(VLog::Eor, sgn, ones),
            FmaOp::MaddSub | FmaOp::MsubAdd => {
                let even = if esz == 2 {
                    self.movi(0x0000_0000_ffff_ffff, true)
                } else {
                    self.movi(u64::MAX, false)
                };
                let flip = if op == FmaOp::MaddSub {
                    even
                } else {
                    self.vlog(VLog::Eor, even, ones)
                };
                sgn = self.vlog(VLog::Eor, sgn, flip);
            }
        }
        let opp = self.v2(V2Op::Cmlt0, esz, true, sgn);
        let inf_ie = self.vlog(VLog::And, inf_both, opp);
        let ie0 = self.vlog(VLog::Orr, n, zi);
        let ie = self.vlog(VLog::Orr, ie0, inf_ie);
        m = self.vlog(VLog::Bic, m, ie);
        let lanes = if scalar {
            m
        } else {
            self.v2(V2Op::Umaxv, 2, true, m)
        };
        let w = self.new_v();
        self.emit(Inst::FmovFromV {
            sz: Sz::W,
            rd: w,
            rn: lanes,
        });
        let de = self.logimm(LogOp::And, Sz::W, w, 2);
        let mx = self.new_v();
        self.emit(Inst::Ld {
            sz: MSz::W,
            rt: mx,
            rn: Reg::P(STATE),
            off: state::MXCSR as i32,
            acq: false,
        });
        let de2 = self.new_v();
        self.alu_to(AluOp::Bic, Sz::W, de2, de, mx, Shift::Lsr, 5);
        if store {
            let m2 = self.alu(AluOp::Orr, Sz::W, mx, de2);
            self.emit(Inst::St {
                sz: MSz::W,
                rt: m2,
                rn: Reg::P(STATE),
                off: state::MXCSR as i32,
                rel: false,
            });
            Ok(None)
        } else {
            Ok(Some(de2))
        }
    }

    /// `r & imm` (W register), using `LogImm` when encodable and `mov` + `and` otherwise.
    fn and_const_w(&mut self, r: Reg, imm: u64) -> Reg {
        if bitmask(imm, Sz::W).is_some() {
            self.and_imm(r, imm)
        } else {
            let k = self.mov_const(imm, Sz::W);
            self.alu(AluOp::And, Sz::W, r, k)
        }
    }

    /// True when a cold-only `Op::GetX87Ioc` (`!self.hot_live[v]`) can be skipped
    /// on the hot path and materialised on demand inside its cold consumer(s):
    /// no instruction writes `X87Ctrl::Fsw`/`X87LeaveFp`, and no x87 FP op runs
    /// between `v` and any snapshot/exit reading `v` (directly or transitively).
    fn can_defer_ioc(&self, v: Value) -> bool {
        let f = self.f;
        let n = f.insts.len();
        if f.insts
            .iter()
            .any(|i| matches!(i.op, Op::SetX87Ctrl(X87Ctrl::Fsw, _) | Op::X87LeaveFp))
        {
            return false;
        }
        let mut tainted = alloc::vec![false; n];
        tainted[v.0 as usize] = true;
        let mut def_bi = None;
        let mut def_pos = 0usize;
        for (bi, b) in f.blocks.iter().enumerate() {
            for (pos, &u) in b.insts.iter().enumerate() {
                if u == v {
                    def_bi = Some(bi);
                    def_pos = pos;
                }
                if f.insts[u.0 as usize]
                    .op
                    .args()
                    .any(|a| tainted[a.0 as usize])
                {
                    tainted[u.0 as usize] = true;
                }
            }
        }
        let Some(bi) = def_bi else {
            return false;
        };
        // Collect `GuestPc`s in `bi` after `v` before the first x87 FP op, and
        // (if `bi` reached its terminator without an x87 FP op) in direct
        // successors before their first x87 FP op.
        let mut safe_pcs: Vec<u64> = Vec::new();
        let mut hit_fp = false;
        let scan_tail = |insts: &[Value], safe_pcs: &mut Vec<u64>| -> bool {
            let mut saw_fp = false;
            for &u in insts {
                match f.insts[u.0 as usize].op {
                    Op::GuestPc(pc) => {
                        if !saw_fp {
                            safe_pcs.push(pc);
                        }
                    }
                    op if Self::needs_x87_fp(op)
                        && !matches!(op, Op::X87Cmp { .. } | Op::X87CmpCond { .. }) =>
                    {
                        saw_fp = true;
                    }
                    _ => {}
                }
            }
            saw_fp
        };
        hit_fp |= scan_tail(&f.blocks[bi].insts[def_pos + 1..], &mut safe_pcs);
        if !hit_fp && let Some(t) = &f.blocks[bi].term {
            for succ in t.succs() {
                let si = succ.0 as usize;
                if si < f.blocks.len() {
                    let _ = scan_tail(&f.blocks[si].insts, &mut safe_pcs);
                }
            }
        }
        let st_uses = |st: &ExitState| {
            st.gpr.iter().flatten().any(|u| tainted[u.0 as usize])
                || st.xmm.iter().flatten().any(|u| tainted[u.0 as usize])
                || st.ymm_hi.iter().flatten().any(|u| tainted[u.0 as usize])
                || st.flags.is_some_and(|u| tainted[u.0 as usize])
        };
        let xs_uses = |xs: &X87Snapshot| {
            xs.fsw.is_some_and(|u| tainted[u.0 as usize])
                || xs.ftw.is_some_and(|u| tainted[u.0 as usize])
                || xs.fip.is_some_and(|u| tainted[u.0 as usize])
                || xs.mmx_mask.is_some_and(|u| tainted[u.0 as usize])
                || xs.st.iter().any(|&(_, u)| tainted[u.0 as usize])
        };
        if !f
            .snapshots
            .iter()
            .all(|(pc, st)| !st_uses(st) || safe_pcs.contains(pc))
        {
            return false;
        }
        if !f
            .x87_snapshots
            .iter()
            .all(|(pc, xs)| !xs_uses(xs) || safe_pcs.contains(pc))
        {
            return false;
        }
        // Any exit reading `v` must be a direct successor of `bi` (before any x87 FP op).
        if hit_fp {
            for b in &f.blocks {
                if let Some(Term::Exit { state, .. }) = &b.term
                    && st_uses(state)
                {
                    return false;
                }
            }
        }
        true
    }

    /// Enter hoisted x87 FP mode (once across a contiguous run of x87 ops):
    /// save hardware `FPCR`/`FPSR` and switch `FPCR` to `x87_fcw.RC` with
    /// `FTZ=0, DAZ=0` (keeping `AH` on AFP hosts; omitting `NEP` in loops so
    /// scalar `d` ops never suffer false WAW dependencies on `vd[127:64]`).
    pub(super) fn enter_x87_fp(&mut self) {
        if self.pure_x87 || self.x87_fp.is_some() {
            return;
        }
        let old_fpcr = self.new_v();
        self.emit(Inst::MrsFp {
            reg: FpReg::Fpcr,
            rd: old_fpcr,
        });
        let old_fpsr = self.new_v();
        self.emit(Inst::MrsFp {
            reg: FpReg::Fpsr,
            rd: old_fpsr,
        });
        // Clear hardware FPSR.IOC (bit 0) only if SSE left it set, so `cur_fpsr & 1`
        // on exit reflects only x87 invalid operations (0 `msr` overhead when IOC == 0).
        let old_ioc = self.logimm(LogOp::And, Sz::W, old_fpsr, 1);
        let skip_ioc = self.label();
        self.emit(Inst::Cbz {
            nz: false,
            sz: Sz::W,
            rt: old_ioc,
            target: skip_ioc,
        });
        self.out.push(MInst::SkipBegin);
        let clr_fpsr = self.logimm(LogOp::And, Sz::X, old_fpsr, !1u64);
        self.emit(Inst::MsrFp {
            reg: FpReg::Fpsr,
            rn: clr_fpsr,
        });
        self.out.push(MInst::SkipEnd);
        self.out.push(MInst::Label(skip_ioc));
        // Clear FPCR.NEP (keep AH only): x87 ops are 64-bit scalars that never
        // preserve upper XMM lanes, and NEP=1 turns every `fdiv`/`fmul`/`scvtf`
        // into a read-modify-write of `vd[127:64]` that serializes iterations.
        let base_fpcr = if self.feat.afp {
            self.mov_const(fpenv::AH, Sz::W)
        } else {
            ZR
        };
        let fcw = self.new_v();
        self.emit(Inst::Ld {
            sz: MSz::H,
            rt: fcw,
            rn: Reg::P(STATE),
            off: state::X87_FCW as i32,
            acq: false,
        });
        // x87 FCW.RC bits [11:10] -> ARM FPCR.RMode [23:22] (swapped):
        // `rbit` moves FCW bits 10/11 to 21/20, `ubfx` takes them as bits
        // 1/0 (RC0, RC1), the shifted `orr` puts them at 23/22.
        let rev = self.new_v();
        self.emit(Inst::Unary {
            op: Un1::Rbit,
            sz: Sz::W,
            rd: rev,
            rn: fcw,
        });
        let rc = self.ubfx(Sz::W, rev, 20, 2);
        let new_fpcr = self.new_v();
        self.alu_to(AluOp::Orr, Sz::W, new_fpcr, base_fpcr, rc, Shift::Lsl, 22);
        let diff = self.alu(AluOp::Eor, Sz::X, old_fpcr, new_fpcr);
        let skip_set = self.label();
        self.emit(Inst::Cbz {
            nz: false,
            sz: Sz::X,
            rt: diff,
            target: skip_set,
        });
        self.out.push(MInst::SkipBegin);
        self.emit(Inst::MsrFp {
            reg: FpReg::Fpcr,
            rn: new_fpcr,
        });
        self.out.push(MInst::SkipEnd);
        self.out.push(MInst::Label(skip_set));
        // Pack `(old_fpsr << 32) | ((diff == 0) << 31) | old_fpcr` into one GPR
        // without clobbering NZCV (`FPCR[63:27]` and `FPSR[63:32]` are RES0):
        // `clz(diff) == 64` iff `diff == 0` (`(clz(diff) & 64) << 25` sets bit 31).
        let lz = self.new_v();
        self.emit(Inst::Unary {
            op: Un1::Clz,
            sz: Sz::X,
            rd: lz,
            rn: diff,
        });
        let unchanged_b6 = self.logimm(LogOp::And, Sz::X, lz, 64);
        let tagged_fpcr = self.new_v();
        self.alu_to(
            AluOp::Orr,
            Sz::X,
            tagged_fpcr,
            old_fpcr,
            unchanged_b6,
            Shift::Lsl,
            25,
        );
        let saved = self.new_v();
        self.alu_to(
            AluOp::Orr,
            Sz::X,
            saved,
            tagged_fpcr,
            old_fpsr,
            Shift::Lsl,
            32,
        );
        self.x87_fp = Some(X87FpEnv { saved });
    }

    /// True if no instruction since `out[pos]` can have changed `NZCV` on this path.
    /// Also across the entry of a cold stub the branch alone reaches
    /// (`TrapBegin`/`SideExitBegin` + its label) and a skipped `msr` (as in
    /// `leave_x87_fp`), so an x87 side exit reuses the hot compare.
    fn nzcv_intact_since(&self, pos: usize) -> bool {
        pos <= self.out.len()
            && self.out[pos..].iter().enumerate().all(|(k, m)| match m {
                MInst::I(i) => !i.sets_nzcv(),
                MInst::GuestPc(_)
                | MInst::FaultPoint(_)
                | MInst::ParMove(..)
                | MInst::SkipBegin
                | MInst::SkipEnd
                | MInst::TrapBegin
                | MInst::SideExitBegin => true,
                MInst::Label(_) => {
                    k > 0
                        && matches!(
                            self.out[pos + k - 1],
                            MInst::SkipEnd | MInst::TrapBegin | MInst::SideExitBegin
                        )
                }
                _ => false,
            })
    }

    /// `NZCV = fcmp(a, b, signal)` (x87 FP mode must be active unless `NZCV` already holds it).
    fn x87_fcmp(&mut self, a: Value, b: Value, signal: bool) -> Result<(), Error> {
        if let Some((pa, pb, psig, pos)) = self.x87_fcmp
            && pa == a
            && pb == b
            && (psig || !signal)
            && self.nzcv_intact_since(pos)
        {
            return Ok(());
        }
        let (qa, qb) = (self.val_d(a)?, self.val_d(b)?);
        self.emit(Inst::Fcmp {
            esz: 3,
            signal,
            rn: qa,
            rm: qb,
        });
        self.x87_fcmp = Some((a, b, signal, self.out.len()));
        Ok(())
    }

    /// `X87Cmp`: RFLAGS-format `C3/C2/C0` bits (`0x00` gt, `0x01` lt, `0x40` eq, `0x45` unordered).
    fn lower_x87_cmp(&mut self, v: Value, a: Value, b: Value, signal: bool) -> Result<(), Error> {
        self.x87_fcmp(a, b, signal)?;
        let lt = self.cset(Cond::Mi);
        let k_eq = self.mov_const(0x40, Sz::W);
        let r1 = self.new_v();
        self.emit(Inst::Csel {
            op: CsOp::Csel,
            sz: Sz::W,
            rd: r1,
            rn: k_eq,
            rm: lt,
            cond: Cond::Eq,
        });
        let k_un = self.mov_const(0x45, Sz::W);
        let r2 = self.new_v();
        self.emit(Inst::Csel {
            op: CsOp::Csel,
            sz: Sz::W,
            rd: r2,
            rn: k_un,
            rm: r1,
            cond: Cond::Vs,
        });
        self.set(v, r2, true);
        Ok(())
    }

    /// `X87Cmp` lowered on demand (cold stubs): in x87 FP mode just for the compare.
    fn lower_x87_cmp_on_demand(
        &mut self,
        v: Value,
        a: Value,
        b: Value,
        signal: bool,
    ) -> Result<Reg, Error> {
        // `NZCV` still holds this compare (a side exit's branch): no x87 mode.
        if matches!(self.x87_fcmp, Some((pa, pb, psig, pos))
            if pa == a && pb == b && (psig || !signal) && self.nzcv_intact_since(pos))
        {
            self.lower_x87_cmp(v, a, b, signal)?;
            return self.vreg[v.0 as usize]
                .ok_or_else(|| Error::Internal(format!("{v} unlowered")));
        }
        let had = self.x87_fp.is_some();
        self.enter_x87_fp();
        self.lower_x87_cmp(v, a, b, signal)?;
        if !had {
            self.leave_x87_fp();
        }
        self.vreg[v.0 as usize].ok_or_else(|| Error::Internal(format!("{v} unlowered")))
    }

    /// The ARM condition after `fcmp a, b` that holds exactly for x87 class set
    /// `set` (bit 0 gt, 1 lt, 2 eq, 3 unordered), if one does.
    pub(super) fn x87_set_cond(set: u8) -> Option<Cond> {
        Some(match set {
            0b0001 => Cond::Gt,
            0b0010 => Cond::Mi,
            0b0100 => Cond::Eq,
            0b1000 => Cond::Vs,
            0b0101 => Cond::Ge,
            0b1010 => Cond::Lt,
            0b1001 => Cond::Hi,
            0b0110 => Cond::Ls,
            0b0111 => Cond::Vc,
            0b1011 => Cond::Ne,
            0b1101 => Cond::Pl,
            0b1110 => Cond::Le,
            _ => return None,
        })
    }

    /// Condition for `X87CmpCond { a, b, set, signal }`, reusing a live `fcmp`.
    fn x87_cmp_cond(&mut self, a: Value, b: Value, set: u8, signal: bool) -> Result<Cond, Error> {
        let had = self.x87_fp.is_some();
        let live = matches!(self.x87_fcmp, Some((pa, pb, psig, pos))
            if pa == a && pb == b && (psig || !signal) && self.nzcv_intact_since(pos));
        let entered = !live && !had;
        if entered {
            self.enter_x87_fp();
        }
        self.x87_fcmp(a, b, signal)?;
        let c = match Self::x87_set_cond(set) {
            Some(c) => c,
            None => {
                // The two sets no single condition covers: {eq, un} and {gt, lt}.
                let (c1, c2) = if set == 0b1100 {
                    (Cond::Eq, Cond::Vs)
                } else {
                    (Cond::Gt, Cond::Mi)
                };
                let d1 = self.cset(c1);
                let d = self.new_v();
                // d = c2 ? 1 : d1
                self.emit(Inst::Csel {
                    op: CsOp::Csinc,
                    sz: Sz::W,
                    rd: d,
                    rn: d1,
                    rm: ZR,
                    cond: c2.invert(),
                });
                if entered {
                    self.leave_x87_fp();
                }
                self.emit(Inst::AddImm {
                    op: AddOp::Subs,
                    sz: Sz::W,
                    rd: ZR,
                    rn: d,
                    imm12: 0,
                    lsl12: false,
                });
                return Ok(Cond::Ne);
            }
        };
        if entered {
            // `leave_x87_fp` only writes FPCR/FPSR: NZCV keeps the compare.
            self.leave_x87_fp();
        }
        Ok(c)
    }

    /// Leave hoisted x87 FP mode if active, restoring SSE `FPCR` and `FPSR`.
    /// `FPSR` is written only when the x87 run changed it (`mrs; eor; cbz`):
    /// its sticky flags usually match the SSE ones already (an inexact x87
    /// op sets `IXC`, which `MXCSR.PE` mostly holds), and `msr fpsr`
    /// serializes. Either way `FPSR` ends equal to `old_fpsr`, bit for bit.
    /// No instruction here sets `NZCV`.
    pub(super) fn leave_x87_fp(&mut self) {
        let Some(env) = self.x87_fp.take() else {
            return;
        };
        let skip_rst = self.label();
        self.emit(Inst::Tbz {
            nz: true,
            rt: env.saved,
            bit: 31,
            target: skip_rst,
        });
        self.out.push(MInst::SkipBegin);
        let old_fpcr = self.ubfx(Sz::X, env.saved, 0, 31);
        self.emit(Inst::MsrFp {
            reg: FpReg::Fpcr,
            rn: old_fpcr,
        });
        self.out.push(MInst::SkipEnd);
        self.out.push(MInst::Label(skip_rst));
        let old_fpsr = self.ubfx(Sz::X, env.saved, 32, 32);
        let cur_fpsr = self.new_v();
        self.emit(Inst::MrsFp {
            reg: FpReg::Fpsr,
            rd: cur_fpsr,
        });
        let fpsr_diff = self.alu(AluOp::Eor, Sz::X, cur_fpsr, old_fpsr);
        let skip_fpsr = self.label();
        self.emit(Inst::Cbz {
            nz: false,
            sz: Sz::X,
            rt: fpsr_diff,
            target: skip_fpsr,
        });
        self.out.push(MInst::SkipBegin);
        self.emit(Inst::MsrFp {
            reg: FpReg::Fpsr,
            rn: old_fpsr,
        });
        self.out.push(MInst::SkipEnd);
        self.out.push(MInst::Label(skip_fpsr));
        // Fold sticky x87 invalid-operation flag (`cur_fpsr.IOC`, bit 0) into `CpuState.x87_fsw`.
        // Guarded outside `skip_fpsr` because `cur_fpsr == old_fpsr` when SSE already had IOC=1
        // and x87 also raised IOC=1 after `enter_x87_fp` cleared bit 0.
        let ioc = self.logimm(LogOp::And, Sz::W, cur_fpsr, 1);
        let skip_ie = self.label();
        self.emit(Inst::Cbz {
            nz: false,
            sz: Sz::W,
            rt: ioc,
            target: skip_ie,
        });
        self.out.push(MInst::SkipBegin);
        let fsw_cur = self.new_v();
        self.emit(Inst::Ld {
            sz: MSz::H,
            rt: fsw_cur,
            rn: Reg::P(STATE),
            off: state::X87_FSW as i32,
            acq: false,
        });
        let fsw_ie = self.logimm(LogOp::Orr, Sz::W, fsw_cur, 1);
        self.emit(Inst::St {
            sz: MSz::H,
            rt: fsw_ie,
            rn: Reg::P(STATE),
            off: state::X87_FSW as i32,
            rel: false,
        });
        self.out.push(MInst::SkipEnd);
        self.out.push(MInst::Label(skip_ie));
    }

    /// Return a NEON `d` register holding the 64-bit `f64` value `v`.
    pub(super) fn val_d(&mut self, v: Value) -> Result<Reg, Error> {
        if let Some(qd) = self.x87_dreg[v.0 as usize] {
            return Ok(qd);
        }
        let rv = self.val(v)?;
        let qd = self.new_q();
        self.emit(Inst::FmovToV {
            sz: Sz::X,
            rd: qd,
            rn: rv,
        });
        self.set_x87_dreg(v, qd);
        Ok(qd)
    }

    /// A `Plain` or `TsoSplit` `I32`/`I64` guest load (may load straight into a SIMD&FP register).
    fn plain_scalar_load(&self, a: Value) -> bool {
        matches!(
            self.f.op(a),
            Op::Load {
                ord: Ordering::Plain | Ordering::TsoSplit,
                ..
            }
        ) && matches!(self.f.ty(a), Ty::I32 | Ty::I64)
    }

    /// `VFromInt`: zero-extend scalar `I32`/`I64` `a` into lane 0 of a `V128`.
    fn lower_vfromint(&mut self, v: Value, a: Value) -> Result<Reg, Error> {
        // `ldr s/d` already zeroed the upper lanes.
        if let Some(q) = self.x87_dreg[a.0 as usize]
            && matches!(self.f.op(a), Op::Load { .. })
        {
            self.set(v, q, false);
            return Ok(q);
        }
        if self.konst(a) == Some(0) {
            let d = self.movi(0, true);
            self.set(v, d, false);
            return Ok(d);
        }
        let ra = self.val(a)?;
        let d = self.new_q();
        self.emit(Inst::FmovToV {
            sz: sz_of(self.f.ty(a)),
            rd: d,
            rn: ra,
        });
        self.set(v, d, false);
        Ok(d)
    }

    /// `VToInt`: lane 0 of `a` (`I32`/`I64`) into a GPR.
    fn lower_vtoint(&mut self, v: Value, a: Value, ty: Ty) -> Result<Reg, Error> {
        let ra = self.val(a)?;
        let d = self.new_v();
        self.emit(Inst::FmovFromV {
            sz: sz_of(ty),
            rd: d,
            rn: ra,
        });
        self.set(v, d, true);
        Ok(d)
    }

    /// The SIMD&FP register (and whether it is an `s` store) a `Plain` store of
    /// `x` can write with `str s/d`: a folded `VToInt`, a folded `fst m32`
    /// truncation, or an `I64` x87 value living only in a `d` register.
    fn fp_store_src(&mut self, x: Value) -> Result<Option<(Reg, bool)>, Error> {
        let xi = x.0 as usize;
        if self.vreg[xi].is_some() {
            return Ok(None);
        }
        Ok(match self.f.op(x) {
            Op::VToInt(a) if self.fold[xi] => Some((self.val(a)?, self.f.ty(x) == Ty::I32)),
            Op::Cast(Cast::Trunc, y) if self.fold[xi] => {
                self.x87_dreg[y.0 as usize].map(|q| (q, true))
            }
            _ if matches!(self.f.ty(x), Ty::I32 | Ty::I64) => {
                self.x87_dreg[xi].map(|q| (q, self.f.ty(x) == Ty::I32))
            }
            _ => None,
        })
    }

    /// True when `idx` is already masked to `[0, 7]`.
    fn x87_idx_masked(&self, idx: Value) -> bool {
        match self.f.op(idx) {
            Op::Bin(BinOp::And, a, b) => self
                .konst(a)
                .or_else(|| self.konst(b))
                .is_some_and(|c| c <= 7),
            _ => false,
        }
    }

    /// Base register and offset for `CpuState.x87_st[idx & 7]`.
    fn x87_st_addr(&mut self, idx: Value) -> Result<(Reg, i32), Error> {
        if let Some(k) = self.konst(idx) {
            Ok((Reg::P(STATE), (state::X87_ST + 8 * (k as u32 & 7)) as i32))
        } else {
            let ri = self.val(idx)?;
            let masked = if self.x87_idx_masked(idx) {
                ri
            } else {
                self.logimm(LogOp::And, Sz::X, ri, 7)
            };
            let ptr = self.new_v();
            self.alu_to(AluOp::Add, Sz::X, ptr, Reg::P(STATE), masked, Shift::Lsl, 3);
            Ok((ptr, state::X87_ST as i32))
        }
    }

    /// Store `x` (`Ty::I64`) into `CpuState.x87_st[idx & 7]`, using `StD`
    /// directly when `x` lives in a NEON `d` register without a GPR copy.
    fn emit_set_x87_st(&mut self, idx: Value, x: Value) -> Result<(), Error> {
        let (rn, off) = self.x87_st_addr(idx)?;
        if self.vreg[x.0 as usize].is_none()
            && let Some(qd) = self.x87_dreg[x.0 as usize]
        {
            self.emit(Inst::StD { rt: qd, rn, off });
        } else {
            let rx = self.val(x)?;
            self.emit(Inst::St {
                sz: MSz::X,
                rt: rx,
                rn,
                off,
                rel: false,
            });
        }
        Ok(())
    }

    /// Flush dirty cached x87 state inside a cold fault stub (I3 exactness).
    fn flush_x87_snapshot(&mut self, xs: &X87Snapshot) -> Result<(), Error> {
        for &(idx, x) in &xs.st {
            self.emit_set_x87_st(idx, x)?;
        }
        if let Some(ftw) = xs.ftw {
            let r = self.val(ftw)?;
            self.emit(Inst::St {
                sz: MSz::H,
                rt: r,
                rn: Reg::P(STATE),
                off: state::X87_FTW as i32,
                rel: false,
            });
        }
        if let Some(mmx_mask) = xs.mmx_mask {
            let r = self.val(mmx_mask)?;
            self.emit(Inst::St {
                sz: MSz::H,
                rt: r,
                rn: Reg::P(STATE),
                off: state::X87_MMX_MASK as i32,
                rel: false,
            });
        }
        if let Some(fip) = xs.fip {
            let r = self.val(fip)?;
            self.emit(Inst::St {
                sz: MSz::X,
                rt: r,
                rn: Reg::P(STATE),
                off: state::X87_FIP as i32,
                rel: false,
            });
        }
        if let Some(fsw) = xs.fsw {
            let r = self.val(fsw)?;
            self.emit(Inst::St {
                sz: MSz::H,
                rt: r,
                rn: Reg::P(STATE),
                off: state::X87_FSW as i32,
                rel: false,
            });
        }
        Ok(())
    }

    /// `#XM` check: convert FPSR (+ optional software DE) to MXCSR status bits;
    /// if any flag was raised, apply SDM exception priority, fold into
    /// `CpuState.mxcsr`, and clear FPSR so subsequent ops see only their own
    /// exceptions. Returns `exc & unmasked` (non-zero triggers `#XM`).
    fn fcheck_xm(
        &mut self,
        v: Value,
        unmasked: u8,
        scalar: bool,
        de: Option<Value>,
    ) -> Result<(), Error> {
        let fpsr = self.new_v();
        self.emit(Inst::MrsFp {
            reg: FpReg::Fpsr,
            rd: fpsr,
        });
        let ioc = self.and_imm(fpsr, 1);
        let rest = self.and_imm(fpsr, 0x1e);
        let mut exc = self.new_v();
        self.alu_to(AluOp::Orr, Sz::W, exc, ioc, rest, Shift::Lsl, 1);
        if let Some(dv) = de {
            let rd = self.val(dv)?;
            if rd != ZR {
                exc = self.alu(AluOp::Orr, Sz::W, exc, rd);
            }
        }
        // The skip block below runs `Subs`; save live NZCV before branching
        // so any register allocated for it dominates the join at `done`.
        self.save_live_nzcv();
        let done = self.label();
        self.emit(Inst::Cbz {
            nz: false,
            sz: Sz::W,
            rt: exc,
            target: done,
        });
        self.out.push(MInst::SkipBegin);
        let mut fold = exc;
        // SDM priority: an unmasked pre-computation exception (IE/DE/ZE)
        // prevents post-computation flags (OE/UE/PE) from being reported.
        let pre = unmasked & 0x07;
        if pre != 0 {
            let p = self.and_const_w(fold, pre as u64);
            let only_pre = self.and_imm(fold, 0x07);
            self.emit(Inst::AddImm {
                op: AddOp::Subs,
                sz: Sz::W,
                rd: ZR,
                rn: p,
                imm12: 0,
                lsl12: false,
            });
            let next = self.new_v();
            self.emit(Inst::Csel {
                op: CsOp::Csel,
                sz: Sz::W,
                rd: next,
                rn: only_pre,
                rm: fold,
                cond: Cond::Ne,
            });
            fold = next;
        }
        // Scalar unmasked OE/UE suppresses PE on the same instruction.
        let ou = unmasked & 0x18;
        if scalar && ou != 0 {
            let q = self.and_const_w(fold, ou as u64);
            let no_pe = self.and_imm(fold, 0x1f);
            self.emit(Inst::AddImm {
                op: AddOp::Subs,
                sz: Sz::W,
                rd: ZR,
                rn: q,
                imm12: 0,
                lsl12: false,
            });
            let next = self.new_v();
            self.emit(Inst::Csel {
                op: CsOp::Csel,
                sz: Sz::W,
                rd: next,
                rn: no_pe,
                rm: fold,
                cond: Cond::Ne,
            });
            fold = next;
        }
        let m = self.new_v();
        self.emit(Inst::Ld {
            sz: MSz::W,
            rt: m,
            rn: Reg::P(STATE),
            off: state::MXCSR as i32,
            acq: false,
        });
        let m2 = self.alu(AluOp::Orr, Sz::W, m, fold);
        self.emit(Inst::St {
            sz: MSz::W,
            rt: m2,
            rn: Reg::P(STATE),
            off: state::MXCSR as i32,
            rel: false,
        });
        self.emit(Inst::MsrFp {
            reg: FpReg::Fpsr,
            rn: ZR,
        });
        self.out.push(MInst::SkipEnd);
        self.out.push(MInst::Label(done));
        let trap = self.and_const_w(exc, unmasked as u64);
        self.set(v, trap, true);
        Ok(())
    }

    /// A register usable where 31 would mean SP (ZR becomes a real zero).
    pub fn not_zr(&mut self, r: Reg) -> Reg {
        if r == ZR {
            let d = self.new_v();
            self.emit(Inst::MovWide {
                op: MovOp::Z,
                sz: Sz::X,
                rd: d,
                imm16: 0,
                hw: 0,
            });
            d
        } else {
            r
        }
    }

    /// Split a large displacement `|disp| <= 16 MiB` into `(+/- hi12 << 12) + lo`
    /// where `hi12 in 1..4096` and `off_fits(lo, bytes, plain)`.
    fn split_hi12_lo(disp: i64, bytes: u32, plain: bool) -> Option<(bool, u16, i32)> {
        if !(-0x100_0000i64..=0x100_0000i64).contains(&disp) {
            return None;
        }
        // 1. Nearest multiple of 4096 (covers `[-256, 255]` around any `hi << 12`
        //    for both TSO `ldapur`/`stlur` and `Plain` unaligned offsets).
        let hi_near = (disp + 256).div_euclid(4096);
        if hi_near != 0 && hi_near.unsigned_abs() < 4096 {
            let lo = disp - hi_near * 4096;
            if off_fits(lo, bytes, plain) {
                return Some((hi_near < 0, hi_near.unsigned_abs() as u16, lo as i32));
            }
        }
        // 2. Floor multiple of 4096 (covers all aligned `[0, 4095]` remainders
        //    for `Plain` loads/stores, both positive and negative).
        if plain {
            let hi_floor = disp.div_euclid(4096);
            if hi_floor != 0 && hi_floor.unsigned_abs() < 4096 {
                let lo = disp - hi_floor * 4096;
                if off_fits(lo, bytes, plain) {
                    return Some((hi_floor < 0, hi_floor.unsigned_abs() as u16, lo as i32));
                }
            }
        }
        None
    }

    /// Base register and offset for a guest access of `bytes` bytes, folding
    /// chained 64-bit constant adds/subs into the offset. Every access takes a
    /// signed 9-bit offset; `plain` ones (`ldr`/`str`, never `ldapur`/`stlur`)
    /// also a scaled unsigned 12-bit one. For single-use large displacements up
    /// to ±16 MiB that split into `hi12 << 12 + lo`, emits `add/sub xT, xBase, #hi12, lsl #12`
    /// and returns `(xT, lo)` (2 insns vs `movz; movk; add; ldr` = 4 insns, always
    /// returning a fresh GPR `xT != PReg::SP` for `SA0` safety). With
    /// [`CompileOpts::wrap_guard`] an i386 `zext32(x + d)` takes `[x, #d]` too
    /// ([`Self::guarded32`]).
    fn addr_mode(&mut self, addr: Value, bytes: u32, plain: bool) -> Result<(Reg, i32), Error> {
        if let Some(m) = self.guarded32(addr, bytes, plain)? {
            return Ok(m);
        }
        let mut base = addr;
        let mut off = 0i64;
        while self.f.ty(base) == Ty::I64 {
            let (x, next) = match self.f.op(base) {
                Op::Bin(BinOp::Add, x, c) if let Some(k) = self.konst(c) => {
                    (x, off.wrapping_add(k as i64))
                }
                Op::Bin(BinOp::Add, c, x) if let Some(k) = self.konst(c) => {
                    (x, off.wrapping_add(k as i64))
                }
                Op::Bin(BinOp::Sub, x, c) if let Some(k) = self.konst(c) => {
                    (x, off.wrapping_sub(k as i64))
                }
                _ => break,
            };
            if !off_fits(next, bytes, plain) {
                break;
            }
            base = x;
            off = next;
        }
        // Try splitting a remaining single-use non-imm12 displacement up to ±16 MiB
        // into `add/sub xT, xBase, #hi12, lsl #12` + `[xT, #lo]`, unless `base`
        // was already hoisted into the loop preheader (`addr LICM`).
        let hoisted_in_loop = self.in_loop_active
            && self
                .loop_info
                .as_ref()
                .is_some_and(|li| li.hoist_vals.contains(&base));
        if !hoisted_in_loop
            && self.f.ty(base) == Ty::I64
            && self.uses[base.0 as usize] == 1
            && !self.narrow32[base.0 as usize]
            && self.flags_of[base.0 as usize].is_none()
            && self.carry[base.0 as usize].is_none()
        {
            let mut sbase = base;
            let mut soff = off;
            let mut stepped = false;
            while self.f.ty(sbase) == Ty::I64
                && self.uses[sbase.0 as usize] == 1
                && !self.narrow32[sbase.0 as usize]
                && self.flags_of[sbase.0 as usize].is_none()
                && self.carry[sbase.0 as usize].is_none()
            {
                let (x, next) = match self.f.op(sbase) {
                    Op::Bin(BinOp::Add, x, c) if let Some(k) = self.konst(c) => {
                        (x, soff.wrapping_add(k as i64))
                    }
                    Op::Bin(BinOp::Add, c, x) if let Some(k) = self.konst(c) => {
                        (x, soff.wrapping_add(k as i64))
                    }
                    Op::Bin(BinOp::Sub, x, c) if let Some(k) = self.konst(c) => {
                        (x, soff.wrapping_sub(k as i64))
                    }
                    _ => break,
                };
                sbase = x;
                soff = next;
                stepped = true;
            }
            if stepped
                && !off_fits(soff, bytes, plain)
                && imm12(soff.unsigned_abs()).is_none()
                && let Some((sub, hi12, lo)) = Self::split_hi12_lo(soff, bytes, plain)
            {
                let rn = if self.cur_sp_matches(sbase) {
                    Reg::P(PReg::SP)
                } else {
                    let r = self.val(sbase)?;
                    self.not_zr(r)
                };
                let d = self.new_v();
                self.emit(Inst::AddImm {
                    op: if sub { AddOp::Sub } else { AddOp::Add },
                    sz: Sz::X,
                    rd: d,
                    rn,
                    imm12: hi12,
                    lsl12: true,
                });
                return Ok((d, lo));
            }
        }
        let r = self.val(base)?;
        Ok((self.not_zr(r), off as i32))
    }

    /// Iterate the hot operands of `v`, substituting the folded base `(x, gb)`
    /// for `Load`/`Store` addresses guaranteed to fold inside `addr_mode` so
    /// chained constant-delta `Add`/`Sub` address/stack updates stay off the hot
    /// path (and materialise on demand inside cold `FaultBegin..FaultEnd` stubs).
    fn for_each_hot_arg(&self, v: Value, mut f_cb: impl FnMut(Value)) {
        let op = self.f.op(v);
        match op {
            Op::Load { addr, ord, .. } => {
                let ty = self.f.ty(v);
                let is_v128 = ty == Ty::V128;
                let bytes = if is_v128 { 16 } else { ty.bits() / 8 };
                if let Some((base, gb)) = self.folded_addr_base(v, addr, bytes, ord, is_v128) {
                    f_cb(base);
                    if let Some(c) = gb {
                        f_cb(c);
                    }
                    return;
                }
            }
            Op::Store {
                addr, v: val, ord, ..
            } => {
                let ty = self.f.ty(val);
                let is_v128 = ty == Ty::V128;
                let bytes = if is_v128 { 16 } else { ty.bits() / 8 };
                if let Some((base, gb)) = self.folded_addr_base(v, addr, bytes, ord, is_v128) {
                    f_cb(base);
                    if let Some(c) = gb {
                        f_cb(c);
                    }
                    f_cb(val);
                    return;
                }
            }
            _ => {}
        }
        op.for_each_arg(f_cb);
    }

    fn folded_addr_base(
        &self,
        v: Value,
        addr: Value,
        bytes: u32,
        ord: Ordering,
        is_v128: bool,
    ) -> Option<(Value, Option<Value>)> {
        if self.f.unwindless_gapped.binary_search(&v).is_ok() {
            return None;
        }
        let plain = match ord {
            Ordering::Plain | Ordering::TsoSplit => true,
            Ordering::Tso if !is_v128 && self.feat.lrcpc2 => false,
            _ => return None,
        };
        if is_v128 && ord != Ordering::Plain {
            return None;
        }
        if self.f.x86 {
            if !(self.wrap_guard || self.wrap_guard_ends) {
                return None;
            }
            let (x, d, gb_val) = self.decompose_32(addr, false)?;
            if !off_fits(d, bytes, plain) {
                return None;
            }
            if self.wrap_guard {
                if d < -256 || d + i64::from(bytes) > crate::WRAP_GUARD as i64 {
                    return None;
                }
            } else {
                let neg_ok = d >= -256 && d + i64::from(bytes) <= 0;
                let dom_ok = self
                    .folded_32_dom
                    .get(v.0 as usize)
                    .copied()
                    .unwrap_or(false)
                    && d >= -256
                    && d + i64::from(bytes) <= 0xfe00;
                if !(neg_ok || dom_ok) {
                    return None;
                }
            }
            if self.f.ty(x) != Ty::I64 || !self.below4g[x.0 as usize] {
                return None;
            }
            return Some((x, gb_val));
        }
        let mut base = addr;
        let mut off = 0i64;
        while self.f.ty(base) == Ty::I64 {
            let (x, next) = match self.f.op(base) {
                Op::Bin(BinOp::Add, x, c) if let Some(k) = self.konst(c) => {
                    (x, off.wrapping_add(k as i64))
                }
                Op::Bin(BinOp::Add, c, x) if let Some(k) = self.konst(c) => {
                    (x, off.wrapping_add(k as i64))
                }
                Op::Bin(BinOp::Sub, x, c) if let Some(k) = self.konst(c) => {
                    (x, off.wrapping_sub(k as i64))
                }
                _ => break,
            };
            if !off_fits(next, bytes, plain) {
                break;
            }
            base = x;
            off = next;
        }
        (base != addr).then_some((base, None))
    }

    /// Decompose a `Mode::X86` guest address into `(base, signed_disp, guest_base_val)`
    /// where `base` is an `I64` SSA value whose 32-bit wrapped offset is `signed_disp`.
    /// When `allow_bare` is true, also accepts an unwrapped `below_4g` base with `d = 0`
    /// (plus optional 64-bit constant `Add`/`Sub` delta from `anchor_addresses`).
    fn decompose_32(&self, addr: Value, allow_bare: bool) -> Option<(Value, i64, Option<Value>)> {
        let gb = self.f.guest_base;
        let (inner, gb_val) = match self.f.op(addr) {
            _ if gb == 0 => (addr, None),
            Op::Bin(BinOp::Add, z, c) if self.konst(c) == Some(gb) => (z, Some(c)),
            _ => return None,
        };
        if let Op::Cast(Cast::Zext, t) = self.f.op(inner)
            && self.f.ty(t) == Ty::I32
        {
            // `d` = the 32-bit displacement, signed. Peel chained constant Add/Sub
            // steps both outside (`I32`) and inside (`I64`) `Trunc`, keeping any
            // intermediate `below_4g` anchor if peeling further would lose it.
            let mut cur = t;
            let mut d_u32 = 0u32;
            for _ in 0..16 {
                match self.f.op(cur) {
                    Op::Bin(BinOp::Add, a, c) if let Some(k) = self.konst(c) => {
                        d_u32 = d_u32.wrapping_add(k as u32);
                        cur = a;
                    }
                    Op::Bin(BinOp::Add, c, a) if let Some(k) = self.konst(c) => {
                        d_u32 = d_u32.wrapping_add(k as u32);
                        cur = a;
                    }
                    Op::Bin(BinOp::Sub, a, c) if let Some(k) = self.konst(c) => {
                        d_u32 = d_u32.wrapping_sub(k as u32);
                        cur = a;
                    }
                    _ => break,
                }
            }
            if let Op::Cast(Cast::Trunc, mut x) = self.f.op(cur)
                && self.f.ty(x) == Ty::I64
            {
                for _ in 0..4 {
                    let (next, delta) = match self.f.op(x) {
                        Op::Bin(BinOp::Add, a, c) if let Some(k) = self.konst(c) => (a, k as u32),
                        Op::Bin(BinOp::Add, c, a) if let Some(k) = self.konst(c) => (a, k as u32),
                        Op::Bin(BinOp::Sub, a, c) if let Some(k) = self.konst(c) => {
                            (a, (k as u32).wrapping_neg())
                        }
                        _ => break,
                    };
                    let cur_ok = self.narrow32[x.0 as usize] || self.below4g[x.0 as usize];
                    let next_ok = self.narrow32[next.0 as usize] || self.below4g[next.0 as usize];
                    if cur_ok && !next_ok {
                        break;
                    }
                    d_u32 = d_u32.wrapping_add(delta);
                    x = next;
                }
                return Some((x, i64::from(d_u32 as i32), gb_val));
            }
        }
        if allow_bare && self.f.ty(inner) == Ty::I64 {
            let mut x = inner;
            let mut d = 0i64;
            for _ in 0..4 {
                if self.narrow32[x.0 as usize] || self.below4g[x.0 as usize] {
                    return Some((x, d, gb_val));
                }
                match self.f.op(x) {
                    Op::Bin(BinOp::Add, a, c) if let Some(k) = self.konst(c) => {
                        d = d.wrapping_add(k as i64);
                        x = a;
                    }
                    Op::Bin(BinOp::Add, c, a) if let Some(k) = self.konst(c) => {
                        d = d.wrapping_add(k as i64);
                        x = a;
                    }
                    Op::Bin(BinOp::Sub, a, c) if let Some(k) = self.konst(c) => {
                        d = d.wrapping_sub(k as i64);
                        x = a;
                    }
                    _ => break,
                }
            }
            if self.narrow32[x.0 as usize] || self.below4g[x.0 as usize] {
                return Some((x, d, gb_val));
            }
        }
        None
    }

    /// Record that an unconditional guest access at `addr` just succeeded on the
    /// current path under `wrap_guard_ends`: since `[0, WRAP_GUARD)` and
    /// `[2³² − WRAP_GUARD, 2³²)` are unmapped, a non-faulting access at
    /// `zext32(x + d0)` with `-256 <= d0 <= 0x7FFF` proves
    /// `0x8000 <= x <= 0xFFFF_00FF`, so later dominated `[x + d]` accesses with
    /// `-256 <= d` and `d + bytes <= 0xFE00` cannot wrap 32 bits in either direction.
    fn note_safe_32(&mut self, addr: Value) {
        let Some((x, d0, _)) = self.decompose_32(addr, true) else {
            return;
        };
        if !(-256..=0x7fff).contains(&d0) {
            return;
        }
        let idx = x.0 as usize;
        if !(self.narrow32[idx] || self.below4g[idx]) || self.proven_safe_32[idx] {
            return;
        }
        if self.undo_active {
            self.undo_safe32.push(x.0);
        }
        self.proven_safe_32[idx] = true;
    }

    /// i386 `[x + d]` without the 32-bit wrap: the address is
    /// `zext32(x + d)` (+ `guest_base`) and `x`'s register is below 2³², so
    /// the access can take `[x, #d]` (`[x + guest_base, #d]`), the 64-bit
    /// sum. Under `wrap_guard` (`[guest_base + 2³², + WRAP_GUARD)` guarded),
    /// `-256 ≤ d` and `d + bytes ≤ WRAP_GUARD` both fault on wrap with identical
    /// mod-2³² fault address. Under `wrap_guard_ends` (`2³²` occupied, both
    /// ends `[0, WRAP_GUARD)` and `[2³² − WRAP_GUARD, 2³²)` unmapped/guarded),
    /// negative displacements (`-256 ≤ d`, `d + bytes ≤ 0`) and dominated
    /// displacements (`proven_safe_32[x]`, `-256 ≤ d`, `d + bytes ≤ 0xFE00`)
    /// fold without ever touching `2³²`.
    fn guarded32(
        &mut self,
        addr: Value,
        bytes: u32,
        plain: bool,
    ) -> Result<Option<(Reg, i32)>, Error> {
        if !(self.f.x86 && (self.wrap_guard || self.wrap_guard_ends)) {
            return Ok(None);
        }
        let Some((x, d, gb_val)) = self.decompose_32(addr, false) else {
            return Ok(None);
        };
        if !off_fits(d, bytes, plain) {
            return Ok(None);
        }
        if self.wrap_guard {
            if d < -256 || d + i64::from(bytes) > crate::WRAP_GUARD as i64 {
                return Ok(None);
            }
        } else {
            // `wrap_guard_ends`: `[0, WRAP_GUARD)` and `[2³² − WRAP_GUARD, 2³²)`
            // are unmapped (and `[guest_base − 256, guest_base)` is inaccessible),
            // while `2³²` itself may be occupied (Wine ARM64 WoW64).
            // - Negative offsets (`-256 <= d`, `d + bytes <= 0`) never reach `2³²`.
            // - Dominated bases (`proven_safe_32[x]`) lie in `[0x8000, 0xFFFF_00FF]`,
            //   so `-256 <= d && d + bytes <= 0xFE00` never wraps in either direction.
            let neg_ok = d >= -256 && d + i64::from(bytes) <= 0;
            let dom_ok =
                self.proven_safe_32[x.0 as usize] && d >= -256 && d + i64::from(bytes) <= 0xfe00;
            if !(neg_ok || dom_ok) {
                return Ok(None);
            }
        }
        let Some(rx) = self.below_4g(x)? else {
            return Ok(None);
        };
        let rn = match gb_val {
            None => rx,
            Some(c) => {
                let rg = self.val(c)?;
                self.alu(AluOp::Add, Sz::X, rx, rg)
            }
        };
        Ok(Some((self.not_zr(rn), d as i32)))
    }

    /// `x`'s register if it provably holds a value below 2³² (all 64 bits):
    /// a W-register add/sub ([`Self::narrow32`]) or a value
    /// [`Self::below_4g_values`] proved.
    fn below_4g(&mut self, x: Value) -> Result<Option<Reg>, Error> {
        if self.f.ty(x) != Ty::I64 || !(self.narrow32[x.0 as usize] || self.below4g[x.0 as usize]) {
            return Ok(None);
        }
        Ok(Some(self.val(x)?))
    }

    /// Mark the I64 values below 2³²: an i386 guest register's entry value
    /// (the runtime keeps them zero-extended; `difffuzz x86-sdm` checks it
    /// after every case, as `frontend::Tr::upper_zero` relies on), a
    /// zero-extension from ≤ 32 bits, a constant below 2³², a byte/word
    /// insert into such a value, an AND with one, a select of two, and a
    /// block parameter every incoming argument of which is one (greatest
    /// fixpoint: loops carry 32-bit registers around).
    fn below_4g_values(&mut self) {
        let f = self.f;
        let lt = &mut self.below4g;
        let n = f.insts.len();
        for (i, slot) in lt.iter_mut().enumerate().take(n) {
            let v = Value(i as u32);
            if f.ty(v) != Ty::I64 {
                continue;
            }
            *slot = match f.op(v) {
                // Optimistic: cleared below unless every incoming value is.
                Op::Param(..) => true,
                Op::GetReg(Gpr(r)) => r != 4,
                Op::ReadHost(HostReg::FsBase) => true,
                Op::Cast(Cast::Zext, y) => f.ty(y).bits() <= 32,
                Op::Const(c) => c >> 32 == 0,
                _ => false,
            };
        }
        loop {
            let mut changed = false;
            for i in 0..n {
                let v = Value(i as u32);
                if f.ty(v) != Ty::I64 {
                    continue;
                }
                let now = match f.op(v) {
                    Op::Insert { base, v: x, lsb } => {
                        f.ty(x).bits() + u32::from(lsb) <= 32 && lt[base.0 as usize]
                    }
                    Op::Bin(BinOp::And, a, b) => lt[a.0 as usize] || lt[b.0 as usize],
                    Op::Bin(BinOp::Or | BinOp::Xor, a, b) => lt[a.0 as usize] && lt[b.0 as usize],
                    Op::Bin(BinOp::Lshr, a, b) => {
                        lt[a.0 as usize] || matches!(f.op(b), Op::Const(k) if (k & 63) >= 32)
                    }
                    Op::Bin(BinOp::Udiv, a, _) => lt[a.0 as usize],
                    Op::Bin(BinOp::Urem, a, b) => {
                        lt[a.0 as usize]
                            || matches!(f.op(b), Op::Const(k) if k != 0 && (k >> 32) == 0)
                    }
                    Op::Select(_, a, b) => lt[a.0 as usize] && lt[b.0 as usize],
                    _ => continue,
                };
                if lt[i] != now {
                    lt[i] = now;
                    changed = true;
                }
            }
            for b in &f.blocks {
                if let Some(Term::Br(t, args)) = &b.term {
                    let ps = &f.blocks[t.0 as usize].params;
                    for (&a, &p) in args.iter().zip(ps) {
                        if lt[p.0 as usize] && !lt[a.0 as usize] {
                            lt[p.0 as usize] = false;
                            changed = true;
                        }
                    }
                }
            }
            if !changed {
                break;
            }
        }
    }

    fn lower_un(&mut self, v: Value, op: UnOp, a: Value, ty: Ty) -> Result<(), Error> {
        let ra = self.val(a)?;
        let sz = sz_of(ty);
        let d = match op {
            UnOp::Neg => self.alu(AluOp::Sub, sz, ZR, ra),
            UnOp::Not => self.alu(AluOp::Orn, sz, ZR, ra),
            UnOp::Bswap | UnOp::Clz | UnOp::Rbit => {
                let d = self.new_v();
                self.emit(Inst::Unary {
                    op: match op {
                        UnOp::Bswap => Un1::Rev,
                        UnOp::Clz => Un1::Clz,
                        _ => Un1::Rbit,
                    },
                    sz,
                    rd: d,
                    rn: ra,
                });
                d
            }
            UnOp::Popcnt => {
                // `fmov s/d` zeroes upper bits; `cnt.8b` + `addv b` sums all bytes
                // (range 0..=64) and clears bits [127:8]; `fmov w, s` zero-extends.
                let t = self.new_q();
                self.emit(Inst::FmovToV { sz, rd: t, rn: ra });
                let c = self.v2(V2Op::Cnt, 0, false, t);
                let s = self.v2(V2Op::Addv, 0, false, c);
                let d = self.new_v();
                self.emit(Inst::FmovFromV {
                    sz: Sz::W,
                    rd: d,
                    rn: s,
                });
                d
            }
        };
        self.set(v, d, matches!(ty, Ty::I32 | Ty::I64));
        Ok(())
    }

    fn lower_extr(&mut self, v: Value, hi: Value, lo: Value, lsb: u8, ty: Ty) -> Result<(), Error> {
        let rhi = self.val(hi)?;
        let rlo = self.val(lo)?;
        let d = self.new_v();
        self.emit(Inst::Extr {
            sz: sz_of(ty),
            rd: d,
            rn: rhi,
            rm: rlo,
            lsb,
        });
        self.set(v, d, true);
        Ok(())
    }

    fn lower_extract(&mut self, v: Value, a: Value, lsb: u8, ty: Ty) -> Result<(), Error> {
        let ra = self.val(a)?;
        let d = self.ubfx(sz_of(self.f.ty(a)), ra, lsb as u32, ty.bits());
        self.set(v, d, true);
        Ok(())
    }

    fn lower_insert(
        &mut self,
        v: Value,
        base: Value,
        x: Value,
        lsb: u8,
        ty: Ty,
    ) -> Result<(), Error> {
        let rb = self.val(base)?;
        let rx = self.val(x)?;
        let sz = sz_of(ty);
        let d = self.new_v();
        self.alu_to(AluOp::Orr, sz, d, ZR, rb, Shift::Lsl, 0);
        let w = self.f.ty(x).bits();
        self.emit(Inst::Bitfield {
            op: BfOp::Bfm,
            sz,
            rd: d,
            rn: rx,
            immr: ((ty.bits() - lsb as u32) % ty.bits()) as u8,
            imms: (w - 1) as u8,
        });
        self.set(
            v,
            d,
            matches!(ty, Ty::I32 | Ty::I64) && self.zx[base.0 as usize],
        );
        Ok(())
    }

    fn cast(&mut self, v: Value, c: Cast, a: Value, ty: Ty) -> Result<(), Error> {
        let from = self.f.ty(a);
        match c {
            Cast::Trunc => {
                if ty == Ty::I8
                    && self.fold[a.0 as usize]
                    && self.vreg[a.0 as usize].is_none()
                    && let Op::Insert { v: ins, lsb: 0, .. } = self.f.op(a)
                {
                    let r = self.val(ins)?;
                    let z = self.zx[ins.0 as usize];
                    self.set(v, r, z);
                    return Ok(());
                }
                let r = self.val(a)?;
                let a_zx = self.zx[a.0 as usize];
                let trunc_zx = r == ZR
                    || (ty == Ty::I32
                        && (self.narrow32[a.0 as usize] || self.below4g[a.0 as usize]))
                    || (a_zx
                        && match self.f.op(a) {
                            Op::Cast(Cast::Zext, inner) => self.f.ty(inner).bits() <= ty.bits(),
                            Op::Bin(BinOp::And, x, y) => self
                                .konst(x)
                                .or_else(|| self.konst(y))
                                .is_some_and(|c| c <= ty.mask()),
                            Op::Bin(BinOp::Lshr, _, k) if matches!(from, Ty::I32 | Ty::I64) => {
                                self.konst(k).is_some_and(|s| {
                                    s < from.bits() as u64
                                        && from.bits() as u64 - s <= ty.bits() as u64
                                })
                            }
                            _ => false,
                        });
                self.set(v, r, trunc_zx);
            }
            Cast::Zext => {
                if from == Ty::B1 && self.vreg[a.0 as usize].is_none() {
                    let cond = self.cond_of(a)?;
                    let d = self.cset(cond);
                    self.set(v, d, true);
                    return Ok(());
                }
                let r = self.val(a)?;
                if self.zx[a.0 as usize] || r == ZR || from == Ty::B1 {
                    self.set(v, r, true);
                    return Ok(());
                }
                let d = self.zext64(a)?;
                self.set(v, d, true);
            }
            Cast::Sext => {
                if self.sext_load[a.0 as usize] == Some(sz_of(ty)) {
                    let r = self.val(a)?;
                    self.set(v, r, true);
                    return Ok(());
                }
                let r = self.val(a)?;
                if r == ZR {
                    self.set(v, r, true);
                    return Ok(());
                }
                let d = self.new_v();
                self.emit(Inst::Bitfield {
                    op: BfOp::Sbfm,
                    sz: sz_of(ty),
                    rd: d,
                    rn: r,
                    immr: 0,
                    imms: (from.bits() - 1) as u8,
                });
                self.set(v, d, matches!(ty, Ty::I32 | Ty::I64));
            }
        }
        Ok(())
    }

    /// ADC/SBB as one ADCS/SBCS: C must be CF (ADC) or !CF (SBB) first.
    fn adc(
        &mut self,
        v: Value,
        sub: bool,
        t: Value,
        c: Value,
        fl: Option<Value>,
    ) -> Result<(), Error> {
        let Op::Bin(_, a, b) = self.f.op(t) else {
            return Err(Error::Internal(format!("{t}: not an add/sub")));
        };
        let sz = sz_of(self.f.ty(v));
        let (ra, rb) = (self.val(a)?, self.val(b)?);
        let pre = self.pre_store_carry(fl, ra, b)?;
        match (self.cond_of(c)?, sub) {
            (Cond::Hs, false) | (Cond::Lo, true) => {}
            (Cond::Lo, false) | (Cond::Hs, true) => self.emit(Inst::Cfinv),
            (cond, _) => {
                let w = self.cset(cond);
                // C = (w >= 1) for ADC, (0 >= w) for SBB.
                if sub {
                    self.alu_to(AluOp::Subs, Sz::W, ZR, ZR, w, Shift::Lsl, 0);
                } else {
                    self.emit(Inst::AddImm {
                        op: AddOp::Subs,
                        sz: Sz::W,
                        rd: ZR,
                        rn: w,
                        imm12: 1,
                        lsl12: false,
                    });
                }
            }
        }
        let d = self.new_v();
        self.emit(Inst::Carry {
            op: match (sub, fl.is_some()) {
                (false, false) => CarryOp::Adc,
                (false, true) => CarryOp::Adcs,
                (true, false) => CarryOp::Sbc,
                (true, true) => CarryOp::Sbcs,
            },
            sz,
            rd: d,
            rn: ra,
            rm: rb,
        });
        self.finish_arith(v, d, fl, sub, true, pre)
    }

    /// Integer binary op. `setf`: may set NZCV for a flags value fed by it.
    fn bin(&mut self, v: Value, op: BinOp, a: Value, b: Value, setf: bool) -> Result<(), Error> {
        if let Some((c, fl)) = self.carry[v.0 as usize] {
            return self.adc(v, op == BinOp::Sub, a, c, fl);
        }
        // A folded `shl` on the left of an `add` (see `shl_fold_uses`): commute so
        // it becomes the shifted operand, `add wD, wTable, wIdx, lsl #2`.
        let is_folded_shl =
            |s: Value| self.fold[s.0 as usize] && matches!(self.f.op(s), Op::Bin(BinOp::Shl, ..));
        let (a, b) = if op == BinOp::Add && is_folded_shl(a) && !is_folded_shl(b) {
            (b, a)
        } else {
            (a, b)
        };
        let narrow = self.narrow32[v.0 as usize];
        let ty = self.f.ty(v);
        let sz = if narrow { Sz::W } else { sz_of(ty) };
        let bits = if narrow { 32 } else { ty.bits() };
        let full = matches!(ty, Ty::I32 | Ty::I64);
        let fl = if setf {
            self.flags_of[v.0 as usize]
        } else {
            None
        };
        let kb = self
            .konst(b)
            .map(|c| if narrow { c & 0xffff_ffff } else { c });
        // `And(Lshr(x, k), (1<<w)-1)` -> single `ubfx` (must run BEFORE `self.val(a)` so folded `a` isn't materialized!).
        if op == BinOp::And
            && fl.is_none()
            && self.fold[a.0 as usize]
            && self.vreg[a.0 as usize].is_none()
            && let Some(mask) = kb
            && mask > 0
            && (mask & mask.wrapping_add(1)) == 0
            && let Op::Bin(BinOp::Lshr, x, k) = self.f.op(a)
            && let Some(sh) = self.konst(k)
            && sh < bits as u64
            && sh + mask.trailing_ones() as u64 <= bits as u64
        {
            let rx = self.val(x)?;
            let d = self.new_v();
            self.emit(Inst::Bitfield {
                op: BfOp::Ubfm,
                sz,
                rd: d,
                rn: rx,
                immr: sh as u8,
                imms: (sh as u32 + mask.trailing_ones() - 1) as u8,
            });
            self.set(v, d, true);
            return Ok(());
        }
        // Commute a folded shifted left operand onto `b` for `And`/`Or`/`Xor` before `self.val(a)`.
        let is_folded_log_shift = |s: Value| {
            self.fold[s.0 as usize]
                && self.vreg[s.0 as usize].is_none()
                && matches!(
                    self.f.op(s),
                    Op::Bin(
                        BinOp::Shl | BinOp::Lshr | BinOp::Ashr | BinOp::Rotr,
                        _,
                        k
                    ) if self.konst(k).is_some_and(|c| c > 0 && c < bits as u64)
                )
        };
        let (a, b, kb) = if matches!(op, BinOp::And | BinOp::Or | BinOp::Xor)
            && kb.is_none()
            && is_folded_log_shift(a)
            && !is_folded_log_shift(b)
        {
            (
                b,
                a,
                self.konst(a)
                    .map(|c| if narrow { c & 0xffff_ffff } else { c }),
            )
        } else {
            (a, b, kb)
        };
        // `and (zext y), mask` with the mask inside y's width: AND y directly
        // (the extension becomes dead and the allocator drops it).
        let ra = match (op, kb, self.f.op(a)) {
            (BinOp::And, Some(c), Op::Cast(Cast::Zext, y))
                if self.f.ty(y).is_int() && c & !self.f.ty(y).mask() == 0 =>
            {
                self.val(y)?
            }
            _ => self.val(a)?,
        };
        match op {
            BinOp::Add | BinOp::Sub => {
                // Fuse single-use `Mul` into `madd` / `msub`, or folded `zext(cond)` into `cinc` / `csetm`.
                if fl.is_none() && !narrow && matches!(ty, Ty::I32 | Ty::I64) {
                    let zext_cond = |z: Value| -> Option<Value> {
                        if self.fold[z.0 as usize]
                            && self.vreg[z.0 as usize].is_none()
                            && let Op::Cast(Cast::Zext, c) = self.f.op(z)
                        {
                            Some(c)
                        } else {
                            None
                        }
                    };
                    if op == BinOp::Add
                        && let Some(c) = zext_cond(b)
                    {
                        let cond = self.cond_of(c)?;
                        let d = self.new_v();
                        self.emit(Inst::Csel {
                            op: CsOp::Csinc,
                            sz,
                            rd: d,
                            rn: ra,
                            rm: ra,
                            cond: cond.invert(),
                        });
                        self.set(v, d, true);
                        return Ok(());
                    }
                    if op == BinOp::Add
                        && let Some(c) = zext_cond(a)
                    {
                        let rb = self.val(b)?;
                        let cond = self.cond_of(c)?;
                        let d = self.new_v();
                        self.emit(Inst::Csel {
                            op: CsOp::Csinc,
                            sz,
                            rd: d,
                            rn: rb,
                            rm: rb,
                            cond: cond.invert(),
                        });
                        self.set(v, d, true);
                        return Ok(());
                    }
                    if op == BinOp::Sub
                        && self.konst(a) == Some(0)
                        && let Some(c) = zext_cond(b)
                    {
                        let cond = self.cond_of(c)?;
                        let d = self.new_v();
                        self.emit(Inst::Csel {
                            op: CsOp::Csinv,
                            sz,
                            rd: d,
                            rn: ZR,
                            rm: ZR,
                            cond: cond.invert(),
                        });
                        self.set(v, d, true);
                        return Ok(());
                    }
                    let mul_args = |m: Value| -> Option<(Value, Value)> {
                        if self.fold[m.0 as usize]
                            && self.vreg[m.0 as usize].is_none()
                            && let Op::Bin(BinOp::Mul, x, y) = self.f.op(m)
                        {
                            Some((x, y))
                        } else {
                            None
                        }
                    };
                    if op == BinOp::Add
                        && let Some((x, y)) = mul_args(a)
                    {
                        let (rx, ry, rc) = (self.val(x)?, self.val(y)?, self.val(b)?);
                        let d = self.new_v();
                        self.emit(Inst::MulAdd {
                            sub: false,
                            sz,
                            rd: d,
                            rn: rx,
                            rm: ry,
                            ra: rc,
                        });
                        self.set(v, d, full);
                        return Ok(());
                    }
                    if let Some((x, y)) = mul_args(b) {
                        let (rx, ry) = (self.val(x)?, self.val(y)?);
                        let d = self.new_v();
                        self.emit(Inst::MulAdd {
                            sub: op == BinOp::Sub,
                            sz,
                            rd: d,
                            rn: rx,
                            rm: ry,
                            ra,
                        });
                        self.set(v, d, full);
                        return Ok(());
                    }
                }
                let sub = op == BinOp::Sub;
                let pre = self.pre_store(fl, ra, b, sub)?;
                // Only the flags need the result: compute into ZR unless a hot exit reads PF/AF from it.
                let only_flags = fl.is_some()
                    && self.hot_uses[v.0 as usize] == 1
                    && !fl.is_some_and(|f| self.needs_result[f.0 as usize]);
                // If only a merged flag (e.g. CF after `lock xadd; dec rcx`) needs `fl`
                // and nothing consumes `fl` directly, let `ensure_nzcv` materialise it on demand.
                if only_flags
                    && let Some(f) = fl
                    && !self.exit_flags[f.0 as usize]
                    && !self.hot_direct_flag[f.0 as usize]
                {
                    return Ok(());
                }
                let d = if only_flags { ZR } else { self.new_v() };
                // Non-flag `RSP +/- small_off` relative to live hardware `SP` uses `SP` directly,
                // letting `ra.rs` delete an otherwise-dead `mov x, sp` for `GetReg(RSP)`.
                if fl.is_none()
                    && !self.f.x86
                    && !self.sp_gapped
                    && sz == Sz::X
                    && d != ZR
                    && let Some(cur) = self.cur_sp
                    && let Some(c) = kb
                    && (c <= 4096 || c.wrapping_neg() <= 4096)
                {
                    let off = if sub {
                        (c as i64).wrapping_neg()
                    } else {
                        c as i64
                    };
                    if let Some(delta) = self.sp_delta(SpState::Val(a, off), cur)
                        && let Some((imm, lsl12)) =
                            u64::try_from(delta.unsigned_abs()).ok().and_then(imm12)
                    {
                        self.emit(Inst::AddImm {
                            op: if delta < 0 { AddOp::Sub } else { AddOp::Add },
                            sz: Sz::X,
                            rd: d,
                            rn: Reg::P(PReg::SP),
                            imm12: imm,
                            lsl12,
                        });
                        self.set(v, d, true);
                        return Ok(());
                    }
                }
                let sp_rn = (sz == Sz::X && self.cur_sp_matches(a)).then_some(Reg::P(PReg::SP));
                let rn_imm = sp_rn.unwrap_or(ra);
                let arith = |s: bool, sub: bool| match (s, sub) {
                    (false, false) => AluOp::Add,
                    (false, true) => AluOp::Sub,
                    (true, false) => AluOp::Adds,
                    (true, true) => AluOp::Subs,
                };
                let imm = kb.and_then(|c| {
                    if rn_imm == ZR {
                        return None;
                    }
                    if let Some(i) = imm12(c) {
                        return Some((i, sub, sub));
                    }
                    // Flip add/sub for a negative constant: exact for both non-flag ops
                    // and 32/64-bit flag-setting ops (`adds rd, ra, -k` == `subs rd, ra, #k`
                    // in Form::Add; `subs rd, ra, -k` == `adds rd, ra, #k` in Form::Sub,
                    // exact N/Z/C/V for all `1 <= k <= 0xfff000 < 2^(bits-1)`).
                    let neg = sext(c, bits).wrapping_neg()
                        & if bits == 64 { u64::MAX } else { 0xffff_ffff };
                    if fl.is_none() || (full && c != 0) {
                        imm12(neg).map(|i| (i, !sub, sub))
                    } else {
                        None
                    }
                });
                if let Some(((i, lsl12), emit_sub, flag_sub)) = imm {
                    let op = match (fl.is_some(), emit_sub) {
                        (false, false) => AddOp::Add,
                        (false, true) => AddOp::Sub,
                        (true, false) => AddOp::Adds,
                        (true, true) => AddOp::Subs,
                    };
                    let rd = if d == ZR && !fl.is_some() {
                        self.new_v()
                    } else {
                        d
                    };
                    self.emit(Inst::AddImm {
                        op,
                        sz,
                        rd,
                        rn: rn_imm,
                        imm12: i,
                        lsl12,
                    });
                    self.finish_arith(v, rd, fl, flag_sub, full, pre)?;
                    return Ok(());
                }
                // Fold a constant left shift into the operand (address arithmetic).
                let (rm, amt) = match self.f.op(b) {
                    Op::Bin(BinOp::Shl, x, k)
                        if self.fold[b.0 as usize]
                            && self.vreg[b.0 as usize].is_none()
                            && let Some(k) = self.konst(k)
                            && k < bits as u64 =>
                    {
                        (self.val(x)?, k as u8)
                    }
                    _ => (self.val(b)?, 0),
                };
                self.alu_to(arith(fl.is_some(), sub), sz, d, ra, rm, Shift::Lsl, amt);
                self.finish_arith(v, d, fl, sub, full, pre)
            }
            BinOp::And | BinOp::Or | BinOp::Xor => {
                let same = self.same_val(a, b);
                let logic_fl = if op == BinOp::And || (matches!(op, BinOp::Xor | BinOp::Or) && same)
                {
                    fl
                } else {
                    None
                };
                if logic_fl.is_none() {
                    if (op == BinOp::Xor && same) || (op == BinOp::And && kb == Some(0)) {
                        self.set(v, ZR, true);
                        return Ok(());
                    }
                    if ((matches!(op, BinOp::And | BinOp::Or) && same)
                        || (matches!(op, BinOp::Or | BinOp::Xor) && kb == Some(0)))
                        && (self.zx[a.0 as usize] || !full)
                    {
                        self.set(v, ra, self.zx[a.0 as usize]);
                        return Ok(());
                    }
                }
                let d = self.new_v();
                if logic_fl.is_some() && op == BinOp::Xor && same {
                    self.alu_to(AluOp::Ands, sz, d, ZR, ZR, Shift::Lsl, 0);
                } else if logic_fl.is_some() && op == BinOp::Or && same {
                    self.alu_to(AluOp::Ands, sz, d, ra, ra, Shift::Lsl, 0);
                } else {
                    let (lop, aop) = match op {
                        BinOp::And if logic_fl.is_some() => (LogOp::Ands, AluOp::Ands),
                        BinOp::And => (LogOp::And, AluOp::And),
                        BinOp::Or => (LogOp::Orr, AluOp::Orr),
                        _ => (LogOp::Eor, AluOp::Eor),
                    };
                    let match_folded_shift = |l: &Self, s: Value| -> Option<(Value, Shift, u8)> {
                        if !l.fold[s.0 as usize] || l.vreg[s.0 as usize].is_some() {
                            return None;
                        }
                        if let Op::Bin(sop, x, k) = l.f.op(s)
                            && let Some(amt) = l.konst(k)
                            && amt > 0
                            && amt < bits as u64
                        {
                            let sh = match sop {
                                BinOp::Shl => Shift::Lsl,
                                BinOp::Lshr => Shift::Lsr,
                                BinOp::Ashr => Shift::Asr,
                                BinOp::Rotr => Shift::Ror,
                                _ => return None,
                            };
                            return Some((x, sh, amt as u8));
                        }
                        None
                    };
                    match kb.filter(|&c| bitmask(c, sz).is_some() && ra != ZR) {
                        Some(c) => self.emit(Inst::LogImm {
                            op: lop,
                            sz,
                            rd: d,
                            rn: ra,
                            imm: c,
                        }),
                        None => {
                            if let Some((x, sh, amt)) = match_folded_shift(self, b) {
                                let rx = self.val(x)?;
                                self.alu_to(aop, sz, d, ra, rx, sh, amt);
                            } else if let Some((x, sh, amt)) = match_folded_shift(self, a) {
                                let rx = self.val(x)?;
                                let rb = self.val(b)?;
                                self.alu_to(aop, sz, d, rb, rx, sh, amt);
                            } else if op == BinOp::And
                                && let Op::Un(UnOp::Not, y) = self.f.op(b)
                            {
                                let ry = self.val(y)?;
                                let bic = if logic_fl.is_some() {
                                    AluOp::Bics
                                } else {
                                    AluOp::Bic
                                };
                                self.alu_to(bic, sz, d, ra, ry, Shift::Lsl, 0);
                            } else {
                                let rb = self.val(b)?;
                                self.alu_to(aop, sz, d, ra, rb, Shift::Lsl, 0);
                            }
                        }
                    }
                }
                let z = full
                    || (op == BinOp::And && (self.zx[a.0 as usize] || self.zx[b.0 as usize]))
                    || (self.zx[a.0 as usize] && self.zx[b.0 as usize]);
                self.set(v, d, z);
                if let Some(f) = logic_fl {
                    self.nzcv = Some((f, Form::Add));
                    if self.eager_flags[f.0 as usize] {
                        self.store_pf(d);
                        self.mark_stored(f);
                    }
                }
                Ok(())
            }
            BinOp::Shl | BinOp::Lshr | BinOp::Ashr => self.shift(v, op, a, b, ty),
            BinOp::Rotl | BinOp::Rotr => self.rotate(v, op, a, b, ty),
            BinOp::Mul => {
                let rb = self.val(b)?;
                let d = self.new_v();
                self.emit(Inst::MulAdd {
                    sub: false,
                    sz,
                    rd: d,
                    rn: ra,
                    rm: rb,
                    ra: ZR,
                });
                self.set(v, d, full);
                Ok(())
            }
            BinOp::Umulh | BinOp::Smulh => {
                let rb = self.val(b)?;
                let d = self.new_v();
                self.emit(Inst::MulHi {
                    signed: op == BinOp::Smulh,
                    rd: d,
                    rn: ra,
                    rm: rb,
                });
                self.set(v, d, true);
                Ok(())
            }
            BinOp::Udiv | BinOp::Sdiv | BinOp::Urem | BinOp::Srem => {
                let signed = matches!(op, BinOp::Sdiv | BinOp::Srem);
                let na = self.widen32(a, signed)?;
                let nb = self.widen32(b, signed)?;
                let q = self.new_v();
                self.emit(Inst::Div {
                    signed,
                    sz,
                    rd: q,
                    rn: na,
                    rm: nb,
                });
                let d = if matches!(op, BinOp::Urem | BinOp::Srem) {
                    let r = self.new_v();
                    self.emit(Inst::MulAdd {
                        sub: true,
                        sz,
                        rd: r,
                        rn: q,
                        rm: nb,
                        ra: na,
                    });
                    r
                } else {
                    q
                };
                self.set(v, d, full);
                Ok(())
            }
        }
    }

    /// Before an ADDS/SUBS whose flags every reachable exit stores: prepare
    /// AF computation without extending `a`'s live range past the ALU op.
    fn pre_store(
        &mut self,
        fl: Option<Value>,
        ra: Reg,
        b: Value,
        sub: bool,
    ) -> Result<Option<PreAf>, Error> {
        match fl {
            Some(f) if self.eager_flags[f.0 as usize] => {
                if let Some(c) = self.konst(b) {
                    if (c & 0xf) == 0 {
                        return Ok(Some(PreAf::Zero));
                    }
                    if (c & 0xf) == 8 {
                        return Ok(Some(PreAf::HalfNibble { sub }));
                    }
                    if (c & 0x10) == 0 {
                        return Ok(Some(PreAf::Xor(ra)));
                    }
                    return Ok(Some(PreAf::Xor(self.logimm(LogOp::Eor, Sz::X, ra, 0x10))));
                }
                Ok(Some(PreAf::Xor(self.eor_val(ra, b)?)))
            }
            _ => Ok(None),
        }
    }

    /// Before an ADCS/SBCS whose flags every reachable exit stores: compute
    /// `a ^ b` (or constant bit-4 fold) so `a` dies at `adcs`/`sbcs`.
    /// Never uses `Zero`/`HalfNibble` since carry-in may be 1.
    fn pre_store_carry(
        &mut self,
        fl: Option<Value>,
        ra: Reg,
        b: Value,
    ) -> Result<Option<PreAf>, Error> {
        match fl {
            Some(f) if self.eager_flags[f.0 as usize] => {
                if let Some(c) = self.konst(b) {
                    if (c & 0x10) == 0 {
                        return Ok(Some(PreAf::Xor(ra)));
                    }
                    return Ok(Some(PreAf::Xor(self.logimm(LogOp::Eor, Sz::X, ra, 0x10))));
                }
                Ok(Some(PreAf::Xor(self.eor_val(ra, b)?)))
            }
            _ => Ok(None),
        }
    }

    fn finish_arith(
        &mut self,
        v: Value,
        d: Reg,
        fl: Option<Value>,
        sub: bool,
        full: bool,
        pre: Option<PreAf>,
    ) -> Result<(), Error> {
        if d != ZR {
            self.set(v, d, full);
        }
        if let Some(f) = fl {
            self.nzcv = Some((f, if sub { Form::Sub } else { Form::Add }));
            if let Some(x) = pre {
                self.store_pf(d);
                match x {
                    PreAf::Zero => self.store_byte(ZR, state::AF),
                    PreAf::HalfNibble { sub: false } => {
                        let t = self.new_v();
                        self.alu_to(AluOp::Orn, Sz::W, t, ZR, d, Shift::Lsl, 1);
                        self.store_byte(t, state::AF);
                    }
                    PreAf::HalfNibble { sub: true } => {
                        let t = if d == ZR { ZR } else { self.lsl_w(d, 1) };
                        self.store_byte(t, state::AF);
                    }
                    PreAf::Xor(x) => {
                        let t = if x == d {
                            ZR
                        } else if x == ZR {
                            d
                        } else {
                            self.alu(AluOp::Eor, Sz::X, x, d)
                        };
                        self.store_byte(t, state::AF);
                    }
                }
                self.mark_stored(f);
            }
            if sub && self.eager_flags[f.0 as usize] && !self.needs_sub_form[f.0 as usize] {
                self.emit(Inst::Cfinv);
                self.nzcv = Some((f, Form::Add));
            }
        }
        Ok(())
    }

    /// `r ^ b`, with `b` as an immediate when it encodes as one.
    pub fn eor_val(&mut self, r: Reg, b: Value) -> Result<Reg, Error> {
        if let Some(c) = self.konst(b)
            && bitmask(c, Sz::X).is_some()
        {
            return Ok(self.logimm(LogOp::Eor, Sz::X, r, c));
        }
        let rb = self.val(b)?;
        Ok(self.alu(AluOp::Eor, Sz::X, r, rb))
    }

    pub(super) fn and_imm(&mut self, r: Reg, imm: u64) -> Reg {
        let d = self.new_v();
        self.emit(Inst::LogImm {
            op: LogOp::And,
            sz: Sz::W,
            rd: d,
            rn: r,
            imm,
        });
        d
    }

    pub fn store_byte(&mut self, r: Reg, off: u32) {
        self.emit(Inst::St {
            sz: MSz::B,
            rt: r,
            rn: Reg::P(STATE),
            off: off as i32,
            rel: false,
        });
    }

    pub fn store_pf(&mut self, r: Reg) {
        self.store_byte(r, state::PF);
    }

    fn shift(&mut self, v: Value, op: BinOp, a: Value, b: Value, ty: Ty) -> Result<(), Error> {
        let bits = ty.bits();
        let full = bits >= 32;
        let sz = sz_of(ty);
        if let Some(k) = self.konst(b) {
            let k = k as u32;
            // Fold `Ashr/Lshr(Shl(x, k1), k2)` -> `sbfx`/`sbfiz`/`ubfx`/`ubfiz`
            // and `Shl(And(x, (1<<w)-1), k)` -> `ubfiz`.
            if full
                && k > 0
                && k < bits
                && self.fold[a.0 as usize]
                && self.vreg[a.0 as usize].is_none()
            {
                match (op, self.f.op(a)) {
                    (BinOp::Ashr | BinOp::Lshr, Op::Bin(BinOp::Shl, x, k1))
                        if let Some(c1) = self.konst(k1).filter(|&c| c > 0 && c < bits as u64) =>
                    {
                        let k1 = c1 as u32;
                        let rx = self.val(x)?;
                        let d = self.new_v();
                        let bop = if op == BinOp::Ashr {
                            BfOp::Sbfm
                        } else {
                            BfOp::Ubfm
                        };
                        let (immr, imms) = if k >= k1 {
                            (k - k1, bits - 1 - k1)
                        } else {
                            (bits - (k1 - k), bits - 1 - k1)
                        };
                        self.emit(Inst::Bitfield {
                            op: bop,
                            sz,
                            rd: d,
                            rn: rx,
                            immr: immr as u8,
                            imms: imms as u8,
                        });
                        self.set(v, d, true);
                        return Ok(());
                    }
                    (BinOp::Shl, Op::Bin(BinOp::And, x, m))
                        if let Some(mask) = self
                            .konst(m)
                            .filter(|&m| m > 0 && (m & m.wrapping_add(1)) == 0) =>
                    {
                        let w = mask.trailing_ones().min(bits - k);
                        let rx = self.val(x)?;
                        let d = self.new_v();
                        self.emit(Inst::Bitfield {
                            op: BfOp::Ubfm,
                            sz,
                            rd: d,
                            rn: rx,
                            immr: (bits - k) as u8,
                            imms: (w - 1) as u8,
                        });
                        self.set(v, d, true);
                        return Ok(());
                    }
                    _ => {}
                }
            }
            let ra = self.val(a)?;
            if k == 0 {
                let z = self.zx[a.0 as usize];
                self.set(v, ra, z);
                return Ok(());
            }
            if k >= bits && op != BinOp::Ashr {
                self.set(v, ZR, true);
                return Ok(());
            }
            let w = if full { bits } else { 32 };
            let d = self.new_v();
            let (bop, immr, imms, zx) = match op {
                BinOp::Shl => (BfOp::Ubfm, (w - k) % w, w - 1 - k, bits == 32 || bits == 64),
                BinOp::Lshr => (BfOp::Ubfm, k, bits - 1, true),
                _ => {
                    let kk = k.min(bits - 1);
                    (BfOp::Sbfm, kk, bits - 1, bits == 64)
                }
            };
            self.emit(Inst::Bitfield {
                op: bop,
                sz,
                rd: d,
                rn: ra,
                immr: immr as u8,
                imms: imms as u8,
            });
            self.set(v, d, zx);
            return Ok(());
        }
        let rb = if full
            && self.fold[b.0 as usize]
            && self.vreg[b.0 as usize].is_none()
            && let Op::Bin(BinOp::And, cnt, m) = self.f.op(b)
            && self.konst(m) == Some((bits - 1) as u64)
        {
            self.val(cnt)?
        } else {
            self.val(b)?
        };
        let (ra, sop, zx) = match op {
            BinOp::Shl => (self.val(a)?, Shift::Lsl, full),
            BinOp::Lshr => (self.widen32(a, false)?, Shift::Lsr, true),
            _ => (self.widen32(a, true)?, Shift::Asr, bits == 64),
        };
        let d = self.new_v();
        self.emit(Inst::ShiftV {
            op: sop,
            sz,
            rd: d,
            rn: ra,
            rm: rb,
        });
        self.set(v, d, zx && (full || op == BinOp::Lshr));
        Ok(())
    }

    fn rotate(&mut self, v: Value, op: BinOp, a: Value, b: Value, ty: Ty) -> Result<(), Error> {
        let bits = ty.bits();
        let sz = sz_of(ty);
        // Narrow rotates: replicate the value across 32 bits, rotate the W register.
        let ra = if bits < 32 {
            let mut t = self.widen32(a, false)?;
            if t == ZR {
                self.set(v, ZR, true);
                return Ok(());
            }
            let mut w = bits;
            while w < 32 {
                let d = self.new_v();
                self.alu_to(AluOp::Orr, Sz::W, d, t, t, Shift::Lsl, w as u8);
                t = d;
                w *= 2;
            }
            t
        } else {
            self.val(a)?
        };
        let d = self.new_v();
        if let Some(k) = self.konst(b) {
            let k = (k % bits as u64) as u32;
            let right = if op == BinOp::Rotr {
                k
            } else {
                (bits - k) % bits
            };
            if right == 0 && bits >= 32 {
                let z = self.zx[a.0 as usize];
                self.set(v, ra, z);
                return Ok(());
            }
            self.emit(Inst::Extr {
                sz,
                rd: d,
                rn: ra,
                rm: ra,
                lsb: right as u8,
            });
        } else {
            let mut rb = self.val(b)?;
            if op == BinOp::Rotl {
                rb = self.alu(AluOp::Sub, Sz::W, ZR, rb);
            }
            self.emit(Inst::ShiftV {
                op: Shift::Ror,
                sz,
                rd: d,
                rn: ra,
                rm: rb,
            });
        }
        self.set(v, d, bits >= 32);
        Ok(())
    }

    /// Branch to `target` when `c` holds.
    fn branch_if(&mut self, c: Value, target: Label) -> Result<(), Error> {
        self.branch_cond(c, target, true, true)
    }

    /// Branch to a cold out-of-line stub (`TrapBegin..TrapEnd`): never uses ±32 KiB `tbz`/`tbnz`.
    fn branch_if_cold(&mut self, c: Value, target: Label) -> Result<(), Error> {
        self.branch_cond(c, target, true, false)
    }

    /// Branch to `target` unless `c` holds. A test against zero (or a
    /// boolean already in a register) becomes `cbz`/`cbnz`, which leaves
    /// NZCV alone; anything else is `b.cond`.
    pub(super) fn branch_unless(&mut self, c: Value, target: Label) -> Result<(), Error> {
        self.branch_cond(c, target, false, true)
    }

    /// Branch to a cold out-of-line stub (`TrapBegin..TrapEnd`) unless `c` holds:
    /// never uses ±32 KiB `tbz`/`tbnz`.
    fn branch_unless_cold(&mut self, c: Value, target: Label) -> Result<(), Error> {
        self.branch_cond(c, target, false, false)
    }

    fn branch_cond(
        &mut self,
        c: Value,
        target: Label,
        on_true: bool,
        hot_target: bool,
    ) -> Result<(), Error> {
        let can_tbz = hot_target && self.f.insts.len() < 2048;
        if self.vreg[c.0 as usize].is_none() {
            // `FlagOp::PTest` branch (`ptest`/`vptest` + `jz/jnz/jc/jnc`):
            // evaluate ONLY the queried vector via `umaxv.4s; fmov w; cbz/cbnz` (3 insns, 0 NZCV!).
            if let Op::Cond(fl, cc) = self.f.op(c)
                && matches!(cc, Cc::E | Cc::Ne | Cc::B | Cc::Ae)
            {
                let fl_src = if matches!(cc, Cc::E | Cc::Ne) {
                    self.src(fl, crate::ir::Flag::Zf)
                } else {
                    self.src(fl, crate::ir::Flag::Cf)
                };
                if let Op::Flags {
                    op: FlagOp::PTest,
                    a,
                    b,
                    ..
                } = self.f.op(fl_src)
                {
                    let vec = if matches!(cc, Cc::E | Cc::Ne) { a } else { b };
                    let want_zero = matches!(cc, Cc::E | Cc::B);
                    let jump_if_zero = want_zero == on_true;
                    if self.is_zero_v128(vec) {
                        if jump_if_zero {
                            self.emit(Inst::B(target));
                        }
                        return Ok(());
                    }
                    let rv = self.val(vec)?;
                    let red = self.v2(V2Op::Umaxv, 2, true, rv);
                    let w = self.new_v();
                    self.emit(Inst::FmovFromV {
                        sz: Sz::W,
                        rd: w,
                        rn: red,
                    });
                    self.emit(Inst::Cbz {
                        nz: !jump_if_zero,
                        sz: Sz::W,
                        rt: w,
                        target,
                    });
                    return Ok(());
                }
            }
            // Fast `VMovMask` zero / all-ones branch (`umaxv` / `uminv`), `tbz`/`cbz`,
            // `cmp r, 0`, `js`/`jns` -> `tbnz`/`tbz`, and `FlagOp::Raw` (`bt`/`bsf`/`tzcnt`/`popcnt`)
            // directly from hot-only `Flags` or `Icmp(_, 0)`.
            if let Op::Cond(fl, cc) = self.f.op(c)
                && self.hot_uses[fl.0 as usize] == 1
                && !self.exit_flags[fl.0 as usize]
            {
                let fl_src = match cc {
                    Cc::E | Cc::Ne => self.src(fl, crate::ir::Flag::Zf),
                    Cc::B | Cc::Ae => self.src(fl, crate::ir::Flag::Cf),
                    Cc::S | Cc::Ns => self.src(fl, crate::ir::Flag::Sf),
                    _ => fl,
                };
                // `FlagOp::Raw` unpack (`bt #k; jc/jnc`, `bsf`/`bsr`/`tzcnt`/`lzcnt`/`popcnt`/`blsr` + `jz/jnz/jc/jnc`).
                if matches!(cc, Cc::E | Cc::Ne | Cc::B | Cc::Ae)
                    && let Op::Flags {
                        op: FlagOp::Raw,
                        a: raw,
                        ..
                    } = self.f.op(fl_src)
                {
                    let want_one = matches!(cc, Cc::E | Cc::B);
                    let bit_b1 = if matches!(cc, Cc::E | Cc::Ne) {
                        // ZF lives at bit 6: `Shl(Cast(Zext, b1), 6)` or `Or(Shl(Cast(Zext, b1), 6), _)`.
                        let peel_shl6 = |v: Value| match self.f.op(v) {
                            Op::Bin(BinOp::Shl, x, k) if self.konst(k) == Some(6) => {
                                match self.f.op(x) {
                                    Op::Cast(Cast::Zext, b1) if self.f.ty(b1) == Ty::B1 => Some(b1),
                                    _ => None,
                                }
                            }
                            _ => None,
                        };
                        peel_shl6(raw).or_else(|| match self.f.op(raw) {
                            Op::Bin(BinOp::Or, l, r) => peel_shl6(l).or_else(|| peel_shl6(r)),
                            _ => None,
                        })
                    } else {
                        // CF lives at bit 0: `Cast(Zext, b1)` or `Or(_, Cast(Zext, b1))`.
                        let peel_cf = |v: Value| match self.f.op(v) {
                            Op::Cast(Cast::Zext, b1) if self.f.ty(b1) == Ty::B1 => Some(b1),
                            _ => None,
                        };
                        peel_cf(raw).or_else(|| match self.f.op(raw) {
                            Op::Bin(BinOp::Or, l, r) => peel_cf(l).or_else(|| peel_cf(r)),
                            _ => None,
                        })
                    };
                    if let Some(b1) = bit_b1 {
                        return self.branch_cond(b1, target, want_one == on_true, hot_target);
                    }
                    // `bt r, #k; jc/jnc` when `raw = [Zext](And(Lshr(x, k), 1))` or `[Zext](And(x, 1))`.
                    if can_tbz && matches!(cc, Cc::B | Cc::Ae) {
                        let unwrapped = match self.f.op(raw) {
                            Op::Cast(Cast::Trunc | Cast::Zext, inner) => inner,
                            _ => raw,
                        };
                        let bit_src = match self.f.op(unwrapped) {
                            Op::Bin(BinOp::And, inner, m) if self.konst(m) == Some(1) => {
                                match self.f.op(inner) {
                                    Op::Bin(BinOp::Lshr, x, k)
                                        if let Some(sh) = self.konst(k)
                                            && sh < self.f.ty(x).bits() as u64 =>
                                    {
                                        Some((x, sh as u8))
                                    }
                                    _ => Some((inner, 0)),
                                }
                            }
                            _ => None,
                        };
                        if let Some((x, bit)) = bit_src {
                            let rt = self.val(x)?;
                            self.emit(Inst::Tbz {
                                nz: want_one == on_true,
                                rt,
                                bit,
                                target,
                            });
                            return Ok(());
                        }
                    }
                }
                // `js`/`jns` on an already-computed value -> `tbnz`/`tbz #(bits-1)` (0 NZCV clobber).
                if can_tbz
                    && matches!(cc, Cc::S | Cc::Ns)
                    && self.nzcv.map(|(f, _)| f) != Some(fl_src)
                    && let Op::Flags {
                        op: FlagOp::Logic | FlagOp::Add | FlagOp::Sub,
                        r,
                        ..
                    } = self.f.op(fl_src)
                    && self.flags_of[r.0 as usize] != Some(fl_src)
                    && !self.fold[r.0 as usize]
                {
                    let rt = self.val(r)?;
                    let bit = (self.f.ty(r).bits() - 1) as u8;
                    self.emit(Inst::Tbz {
                        nz: (cc == Cc::S) == on_true,
                        rt,
                        bit,
                        target,
                    });
                    return Ok(());
                }
                if matches!(cc, Cc::E | Cc::Ne) {
                    let nonzero = cc == Cc::Ne;
                    match self.f.op(fl_src) {
                        Op::Flags {
                            op: FlagOp::Logic,
                            r,
                            ..
                        } => {
                            if self.uses[fl.0 as usize] == 1
                                && self.fold[r.0 as usize]
                                && self.vreg[r.0 as usize].is_none()
                                && let Some((esz, hi, _)) = self.match_vmovmask_chain(r)
                            {
                                return self.emit_vmovmask_branch(
                                    r,
                                    esz,
                                    hi,
                                    false,
                                    nonzero == on_true,
                                    target,
                                    can_tbz,
                                );
                            }
                            if can_tbz
                                && self.uses[fl.0 as usize] == 1
                                && self.fold[r.0 as usize]
                                && self.vreg[r.0 as usize].is_none()
                                && let Op::Bin(BinOp::And, x, k) = self.f.op(r)
                                && let Some(mask) = self.konst(k)
                                && mask.is_power_of_two()
                                && mask.trailing_zeros() < self.f.ty(x).bits()
                            {
                                let rt = self.val(x)?;
                                self.emit(Inst::Tbz {
                                    nz: nonzero == on_true,
                                    rt,
                                    bit: mask.trailing_zeros() as u8,
                                    target,
                                });
                                return Ok(());
                            }
                            // `test reg, reg; jz/jnz` -> single `cbz`/`cbnz` when NZCV doesn't
                            // already hold `fl_src` and `r` wasn't fused into `ands`.
                            let rty = self.f.ty(r);
                            let can_cbz = matches!(rty, Ty::I32 | Ty::I64) || self.zx[r.0 as usize];
                            if can_cbz
                                && !self.fold[r.0 as usize]
                                && self.nzcv.map(|(f, _)| f) != Some(fl_src)
                                && self.flags_of[r.0 as usize] != Some(fl_src)
                            {
                                let rt = self.val(r)?;
                                self.emit(Inst::Cbz {
                                    nz: nonzero == on_true,
                                    sz: sz_of(rty),
                                    rt,
                                    target,
                                });
                                return Ok(());
                            }
                        }
                        Op::Flags {
                            op: FlagOp::Add,
                            a: m,
                            b: k1,
                            r,
                        } if self.uses[fl.0 as usize] == 1
                            && self.fold[r.0 as usize]
                            && self.fold[m.0 as usize]
                            && self.vreg[m.0 as usize].is_none()
                            && self.konst(k1) == Some(1)
                            && let Some((0, Some(hi), _)) = self.match_vmovmask_chain(m) =>
                        {
                            // `incl m; je/jne`: `m + 1 == 0` iff all 32 bytes have bit 7 == 1.
                            return self.emit_vmovmask_branch(
                                m,
                                0,
                                Some(hi),
                                true,
                                !nonzero == on_true,
                                target,
                                can_tbz,
                            );
                        }
                        Op::Flags {
                            op: FlagOp::Sub,
                            a: m,
                            b: k,
                            r,
                        } => {
                            if self.uses[fl.0 as usize] == 1
                                && self.fold[r.0 as usize]
                                && self.fold[m.0 as usize]
                                && self.vreg[m.0 as usize].is_none()
                                && let Some((esz, hi, _)) = self.match_vmovmask_chain(m)
                                && matches!(
                                    (esz, hi.is_some(), self.konst(k)),
                                    (0, false, Some(0xffff))
                                        | (2, false, Some(0xf))
                                        | (2, true, Some(0xff))
                                )
                            {
                                // `cmp m, #0xffff/#0xf/#0xff; je/jne`: all sign bits == 1.
                                return self.emit_vmovmask_branch(
                                    m,
                                    esz,
                                    hi,
                                    true,
                                    !nonzero == on_true,
                                    target,
                                    can_tbz,
                                );
                            }
                            // `cmp m, 0; je/jne` -> `cbz`/`cbnz` when NZCV doesn't already hold `fl_src`.
                            let mty = self.f.ty(m);
                            let can_cbz = matches!(mty, Ty::I32 | Ty::I64) || self.zx[m.0 as usize];
                            if can_cbz
                                && self.konst(k) == Some(0)
                                && self.nzcv.map(|(f, _)| f) != Some(fl_src)
                                && self.flags_of[r.0 as usize] != Some(fl_src)
                            {
                                let rt = self.val(m)?;
                                self.emit(Inst::Cbz {
                                    nz: nonzero == on_true,
                                    sz: sz_of(mty),
                                    rt,
                                    target,
                                });
                                return Ok(());
                            }
                        }
                        _ => {}
                    }
                }
            }
            if let Op::Icmp(cc @ (IntCc::Eq | IntCc::Ne), a, b) = self.f.op(c) {
                let r = match (self.f.op(a), self.f.op(b)) {
                    (_, Op::Const(0)) => Some(a),
                    (Op::Const(0), _) => Some(b),
                    _ => None,
                };
                if let Some(r) = r
                    && self.fold[r.0 as usize]
                    && self.vreg[r.0 as usize].is_none()
                {
                    let nonzero = cc == IntCc::Ne;
                    if let Some((esz, hi, _)) = self.match_vmovmask_chain(r) {
                        return self.emit_vmovmask_branch(
                            r,
                            esz,
                            hi,
                            false,
                            nonzero == on_true,
                            target,
                            can_tbz,
                        );
                    }
                    if can_tbz
                        && let Op::Bin(BinOp::And, x, k) = self.f.op(r)
                        && let Some(mask) = self.konst(k)
                        && mask.is_power_of_two()
                        && mask.trailing_zeros() < self.f.ty(x).bits()
                    {
                        let rt = self.val(x)?;
                        self.emit(Inst::Tbz {
                            nz: nonzero == on_true,
                            rt,
                            bit: mask.trailing_zeros() as u8,
                            target,
                        });
                        return Ok(());
                    }
                }
            }
        }
        let zero_test = match self.f.op(c) {
            _ if self.vreg[c.0 as usize].is_some() => Some((c, true)),
            Op::Icmp(cc @ (IntCc::Eq | IntCc::Ne), a, b)
                if matches!(self.f.ty(a), Ty::I32 | Ty::I64) =>
            {
                match (self.f.op(a), self.f.op(b)) {
                    (_, Op::Const(0)) => Some((a, cc == IntCc::Ne)),
                    (Op::Const(0), _) => Some((b, cc == IntCc::Ne)),
                    _ => None,
                }
            }
            _ => None,
        };
        if let Some((x, holds_if_nonzero)) = zero_test {
            let rt = self.val(x)?;
            let sz = if x == c { Sz::W } else { sz_of(self.f.ty(x)) };
            self.emit(Inst::Cbz {
                nz: holds_if_nonzero == on_true,
                sz,
                rt,
                target,
            });
            return Ok(());
        }
        // Cortex-X3 (`!flagm2`): avoid 6-insn `mrs/msr nzcv` emulation of `axflag`
        // for `comiss`/`ucomiss` + `je`/`jne` (`ZF = Z | V` on raw `fcmp(e)`).
        if !self.feat.flagm2
            && self.vreg[c.0 as usize].is_none()
            && let Op::Cond(fl, cc @ (Cc::E | Cc::Ne)) = self.f.op(c)
        {
            let s = self.src(fl, crate::ir::Flag::Zf);
            if matches!(
                self.f.op(s),
                Op::Flags {
                    op: FlagOp::FCmp { .. } | FlagOp::FCmpCold { .. },
                    ..
                }
            ) && self.nzcv != Some((s, Form::Sub))
            {
                self.fcmp(s)?;
                let want_zf = (cc == Cc::E) == on_true;
                if want_zf {
                    self.emit(Inst::Bcond(Cond::Eq, target));
                    self.emit(Inst::Bcond(Cond::Vs, target));
                } else {
                    let skip = self.label();
                    self.emit(Inst::Bcond(Cond::Eq, skip));
                    self.emit(Inst::Bcond(Cond::Vc, target));
                    self.out.push(MInst::Label(skip));
                }
                return Ok(());
            }
        }
        let cc = self.cond_of(c)?;
        self.emit(Inst::Bcond(if on_true { cc } else { cc.invert() }, target));
        Ok(())
    }

    /// ARM condition for a boolean value, fusing single-use `cond`/`icmp`.
    pub fn cond_of(&mut self, c: Value) -> Result<Cond, Error> {
        if self.vreg[c.0 as usize].is_none() {
            match self.f.op(c) {
                Op::Cond(fl, cc) => return self.cond_flags(fl, cc),
                Op::Icmp(cc, a, b) => return self.icmp(cc, a, b),
                Op::X87CmpCond { a, b, set, signal } => {
                    return self.x87_cmp_cond(a, b, set, signal);
                }
                _ => {}
            }
        }
        let r = self.val(c)?;
        let rn = self.not_zr(r);
        self.emit(Inst::AddImm {
            op: AddOp::Subs,
            sz: Sz::W,
            rd: ZR,
            rn,
            imm12: 0,
            lsl12: false,
        });
        Ok(Cond::Ne)
    }

    fn icmp(&mut self, cc: IntCc, a: Value, b: Value) -> Result<Cond, Error> {
        let signed = matches!(cc, IntCc::Slt | IntCc::Sle | IntCc::Sgt | IntCc::Sge);
        let ty = self.f.ty(a);
        let ra = self.widen32(a, signed)?;
        let sz = sz_of(ty);
        let kb = self.konst(b).map(|c| c & ty.mask());
        if let Some((i, lsl12)) = kb
            .and_then(imm12)
            .filter(|_| ra != ZR && (ty.bits() >= 32 || !signed))
        {
            self.emit(Inst::AddImm {
                op: AddOp::Subs,
                sz,
                rd: ZR,
                rn: ra,
                imm12: i,
                lsl12,
            });
        } else if ty.bits() >= 32
            && ra != ZR
            && let Some(c) = kb.filter(|&c| c != 0)
            && let Some((i, lsl12)) = imm12(c.wrapping_neg() & ty.mask())
        {
            // `cmp ra, -k` == `cmn ra, #k`: exact N/Z/C/V for `1 <= k <= 0xfff000 < 2^(bits-1)`.
            self.emit(Inst::AddImm {
                op: AddOp::Adds,
                sz,
                rd: ZR,
                rn: ra,
                imm12: i,
                lsl12,
            });
        } else {
            let rb = self.widen32(b, signed)?;
            self.alu_to(AluOp::Subs, sz, ZR, ra, rb, Shift::Lsl, 0);
        }
        Ok(match cc {
            IntCc::Eq => Cond::Eq,
            IntCc::Ne => Cond::Ne,
            IntCc::Ult => Cond::Lo,
            IntCc::Ule => Cond::Ls,
            IntCc::Ugt => Cond::Hi,
            IntCc::Uge => Cond::Hs,
            IntCc::Slt => Cond::Lt,
            IntCc::Sle => Cond::Le,
            IntCc::Sgt => Cond::Gt,
            IntCc::Sge => Cond::Ge,
        })
    }

    // ---- exits ----

    fn exit(
        &mut self,
        b: Block,
        kind: ExitKind,
        state: &ExitState,
        x87: Option<&X87Snapshot>,
    ) -> Result<(), Error> {
        let saved_cold = self.in_loop_cold_exit;
        if self.loop_info.is_some() {
            self.in_loop_cold_exit = true;
        }
        if self.in_loop_active {
            self.flush_loop_x87_to_post()?;
        }
        // A side exit's cached x87 state, written back before `leave_x87_fp` folds `FPSR.IOC`.
        if let Some(xs) = x87 {
            self.flush_x87_snapshot(xs)?;
        }
        self.leave_x87_fp();
        let needs_cold_recon = self.in_loop_active && self.needs_deferred_flag_fixup(state);
        if self.in_loop_active && !needs_cold_recon {
            self.flush_loop_fuel();
        }
        let jt_idx = self.f.jump_tables.iter().position(|jt| jt.block == b);
        if let Some(jt_idx) = jt_idx {
            let idx_val = self.f.jump_tables[jt_idx].idx;
            self.write_back(state, Some((SCRATCH0, idx_val)), None)?;
            if needs_cold_recon {
                // `finish_loop_exit_cold` clobbers `x16`/`x17`; preserve the
                // jump-table index in volatile `x14` across it (0 NZCV clobber).
                self.alu_to(
                    AluOp::Orr,
                    Sz::X,
                    Reg::P(PReg::x(14)),
                    ZR,
                    Reg::P(SCRATCH0),
                    Shift::Lsl,
                    0,
                );
                self.finish_loop_exit_cold(state);
                self.alu_to(
                    AluOp::Orr,
                    Sz::X,
                    Reg::P(SCRATCH0),
                    ZR,
                    Reg::P(PReg::x(14)),
                    Shift::Lsl,
                    0,
                );
            }
            self.in_loop_cold_exit = saved_cold;
            return self.exit_tail_jump_table(jt_idx);
        }
        let ic_reg = if self.indirect_ic { SCRATCH1 } else { SCRATCH0 };
        let (target, ret) = match kind {
            ExitKind::Indirect(t) => (Some((ic_reg, t)), None),
            ExitKind::Ret(t) => (Some((SCRATCH0, t)), None),
            ExitKind::CallDirect { ret, .. } => {
                (None, if self.no_ras_push { None } else { Some(ret) })
            }
            ExitKind::CallIndirect { target, ret, .. } => (
                Some((if self.no_ras_push { SCRATCH0 } else { ic_reg }, target)),
                if self.no_ras_push { None } else { Some(ret) },
            ),
            ExitKind::Direct { .. } | ExitKind::Trap { .. } | ExitKind::RepString { .. } => {
                (None, None)
            }
        };
        self.write_back(state, target, ret)?;
        if needs_cold_recon {
            if let Some((treg, _)) = target {
                // `finish_loop_exit_cold` clobbers `x16`/`x17`; preserve `target`
                // in volatile `x14` (`ret` is in `x15`, untouched by cold recon).
                self.alu_to(
                    AluOp::Orr,
                    Sz::X,
                    Reg::P(PReg::x(14)),
                    ZR,
                    Reg::P(treg),
                    Shift::Lsl,
                    0,
                );
                self.finish_loop_exit_cold(state);
                self.alu_to(
                    AluOp::Orr,
                    Sz::X,
                    Reg::P(treg),
                    ZR,
                    Reg::P(PReg::x(14)),
                    Shift::Lsl,
                    0,
                );
            } else {
                self.finish_loop_exit_cold(state);
            }
        }
        self.in_loop_cold_exit = saved_cold;
        // Only fixed registers from here on: every guest value is in its home.
        self.exit_tail(kind)
    }

    /// Lower a static RO jump-table exit (`B1a`):
    /// - Hot (12 B): `adr lr, .Ljtab_cold; add lr, lr, x16, lsl #2; br lr`
    ///   (plus a `fuel_poll` check on `x17` only if `fuel_poll` is enabled and
    ///   any case targets `<= f.pc`).
    /// - Cold (4 B/case): `.Ljtab_cold: b .Lstub_0; b .Lstub_1; ...` where each
    ///   slot is a standard `ExitSite` linked directly by `cache.rs::link()`.
    fn exit_tail_jump_table(&mut self, jt_idx: usize) -> Result<(), Error> {
        let idx_val = self.f.jump_tables[jt_idx].idx;
        let bits = self.f.ty(idx_val).bits();
        if bits < 64 {
            self.emit(Inst::Bitfield {
                op: BfOp::Ubfm,
                sz: Sz::X,
                rd: Reg::P(SCRATCH0),
                rn: Reg::P(SCRATCH0),
                immr: 0,
                imms: bits as u8 - 1,
            });
        }
        let has_backedge = self.fuel_poll
            && self.f.jump_tables[jt_idx]
                .targets
                .iter()
                .any(|&g| g <= self.f.pc);
        if has_backedge {
            let timeout = self.label();
            let x17 = Reg::P(SCRATCH1);
            let st = Reg::P(STATE);
            self.emit(Inst::Ld {
                sz: MSz::X,
                rt: x17,
                rn: st,
                off: state::FUEL as i32,
                acq: false,
            });
            self.emit(Inst::Cbz {
                nz: false,
                sz: Sz::X,
                rt: x17,
                target: timeout,
            });
            self.emit(Inst::AddImm {
                op: AddOp::Sub,
                sz: Sz::X,
                rd: x17,
                rn: x17,
                imm12: 1,
                lsl12: false,
            });
            self.emit(Inst::St {
                sz: MSz::X,
                rt: x17,
                rn: st,
                off: state::FUEL as i32,
                rel: false,
            });
            self.stubs.push(MInst::Label(timeout));
            Self::emit_shared_trap(
                &mut self.stubs,
                &mut self.trap_glue_label,
                &mut self.trap_reason_labels,
                &mut self.trap_reason_len,
                &mut self.labels,
                self.f.pc,
                Reason::Timeout,
            );
        }
        let jtab = self.label();
        let lr = Reg::P(PReg::LR);
        self.emit(Inst::Adr {
            rd: lr,
            target: jtab,
        });
        self.alu_to(AluOp::Add, Sz::X, lr, lr, Reg::P(SCRATCH0), Shift::Lsl, 2);
        self.emit(Inst::Br(lr));

        self.stubs.push(MInst::Label(jtab));
        let n = self.f.jump_tables[jt_idx].targets.len();
        // Deduplicate cold `ExitSite` / `direct_stub` pairs per unique target RIP:
        // the first entry for a unique target hosts the patchable `ExitSite`
        // (`b .Lstub_u`), and duplicate cases branch straight to that slot so
        // linking/unlinking patches one site for all aliases.
        let mut seen: Vec<(u64, Label)> = Vec::new();
        for i in 0..n {
            let target = self.f.jump_tables[jt_idx].targets[i];
            if let Some(&(_, site)) = seen.iter().find(|&&(t, _)| t == target) {
                self.stubs.push(MInst::I(Inst::B(site)));
            } else {
                let site = self.label();
                let stub = self.label();
                self.stubs.push(MInst::Label(site));
                self.stubs.push(MInst::I(Inst::B(stub)));
                self.exits.push((site, target));
                self.direct_stubs.push((stub, site, target, false));
                seen.push((target, site));
            }
        }
        Ok(())
    }

    /// The register of an i386 call's return address when its 32-bit twin
    /// already holds it: `frontend::i386::x86_call` pushes `Const(I32, ret)`
    /// and gives the exit `Const(I64, ret)`; once the push built the first in
    /// a W register (zero-extended: [`Self::zx`]), the exit's `x15` takes that
    /// register instead of building the constant again (`mov`+`movk`).
    fn ret_twin(&self, r: Value) -> Option<Reg> {
        if !self.f.x86 || self.vreg[r.0 as usize].is_some() {
            return None;
        }
        let Op::Const(c) = self.f.op(r) else {
            return None;
        };
        if self.f.ty(r) != Ty::I64 || c >> 32 != 0 || c <= 0xffff {
            return None;
        }
        // The frontend builds the twin before `ret`: search back from it.
        let r = r.0 as usize;
        self.f.insts[..r]
            .iter()
            .enumerate()
            .rev()
            .find_map(|(t, ins)| {
                (ins.ty == Ty::I32 && matches!(ins.op, Op::Const(k) if k == c) && self.zx[t])
                    .then(|| self.vreg[t])
                    .flatten()
            })
    }

    /// Guest flags, RSP, GPRs and XMMs (plus `target` in `SCRATCH0`/`SCRATCH1`,
    /// `x15` = `ret`) to their edge homes.
    pub(super) fn write_back(
        &mut self,
        state: &ExitState,
        target: Option<(PReg, Value)>,
        ret: Option<Value>,
    ) -> Result<(), Error> {
        // Materialise any deferred cold-only GPR/target/ret computations (e.g.
        // `setcc`/`icmp`) BEFORE `flags_edge` sets final `NZCV`, so they cannot
        // clobber `NZCV` afterward.
        let need_pre = |l: &Self, v: Value| {
            l.vreg[v.0 as usize].is_none() && !matches!(l.f.op(v), Op::Const(_))
        };
        for &g in state.gpr.iter().flatten() {
            if need_pre(self, g) {
                self.val(g)?;
            }
        }
        for &x in state.xmm.iter().flatten() {
            if need_pre(self, x) {
                self.val(x)?;
            }
        }
        if let Some((_, t)) = target
            && need_pre(self, t)
        {
            self.val(t)?;
        }
        if let Some(r) = ret
            && need_pre(self, r)
        {
            self.val(r)?;
        }
        if let Some(fl) = state.flags {
            self.flags_edge_for_demand(fl, state.flags_live)?;
        }
        self.write_back_regs(state, target, ret)
    }

    /// Unwrap chained non-flag 64-bit constant adds/subs on RSP into `(base, off)`
    /// while `|off|` encodes as an `AddImm` immediate.
    fn rsp_base_off(&self, mut v: Value) -> (Value, i64) {
        let mut off = 0i64;
        while self.f.ty(v) == Ty::I64 && self.flags_of[v.0 as usize].is_none() {
            let (x, next) = match self.f.op(v) {
                Op::Bin(BinOp::Add, x, c) if let Some(k) = self.konst(c) => {
                    (x, off.wrapping_add(k as i64))
                }
                Op::Bin(BinOp::Sub, x, c) if let Some(k) = self.konst(c) => {
                    (x, off.wrapping_sub(k as i64))
                }
                _ => break,
            };
            if imm12(next.unsigned_abs()).is_none() {
                break;
            }
            v = x;
            off = next;
        }
        (v, off)
    }

    /// Canonical `(base, off)` description of an `ExitState`'s `RSP` slot.
    pub(super) fn canonical_rsp(&self, rsp: Option<Value>) -> SpState {
        let Some(v) = rsp else {
            return SpState::Entry;
        };
        let (base, off) = self.rsp_base_off(v);
        if self.f.op(base) == Op::GetReg(Gpr::RSP) && off == 0 {
            SpState::Entry
        } else {
            SpState::Val(base, off)
        }
    }

    /// Small constant offset (`|total| <= 4096`) from a common base value (or
    /// `None` for entry `RSP`), looking through flag-setting adds/subs too.
    fn sp_origin(&self, sp: SpState) -> Option<(Option<Value>, i128)> {
        const MAX_LAG: i128 = 4096;
        let (mut v, mut total) = match sp {
            SpState::Entry => return Some((None, 0)),
            SpState::Val(base, off) => {
                let off = off as i128;
                if off.abs() > MAX_LAG {
                    return None;
                }
                (base, off)
            }
        };
        while self.f.ty(v) == Ty::I64 {
            let small = |k: u64| -> Option<i128> {
                if k <= MAX_LAG as u64 {
                    Some(k as i128)
                } else if k.wrapping_neg() <= MAX_LAG as u64 {
                    Some(-(k.wrapping_neg() as i128))
                } else {
                    None
                }
            };
            let (x, delta) = match self.f.op(v) {
                Op::Bin(BinOp::Add, x, c) if let Some(k) = self.konst(c).and_then(small) => (x, k),
                Op::Bin(BinOp::Sub, x, c) if let Some(k) = self.konst(c).and_then(small) => (x, -k),
                _ => break,
            };
            let next = total + delta;
            if next.abs() > MAX_LAG {
                break;
            }
            v = x;
            total = next;
        }
        let root = if self.f.op(v) == Op::GetReg(Gpr::RSP) {
            None
        } else {
            Some(v)
        };
        Some((root, total))
    }

    /// `want - cur` when both share a common base within 4 KiB (or `Some(0)` if identical).
    pub(super) fn sp_delta(&self, want: SpState, cur: SpState) -> Option<i128> {
        if want == cur {
            return Some(0);
        }
        let (rw, ow) = self.sp_origin(want)?;
        let (rc, oc) = self.sp_origin(cur)?;
        (rw == rc).then_some(ow - oc)
    }

    /// Enforce invariant I2 before a faulting guest access: hardware `SP` must
    /// be `<= guest RSP`, with increment lag at most 4 KiB.
    fn sync_sp_for_fault(&mut self, want: SpState) -> Result<(), Error> {
        if let Some(cur) = self.cur_sp
            && matches!(self.sp_delta(want, cur), Some(0..=4096))
        {
            return Ok(());
        }
        self.emit_sp(want)
    }

    /// True when hardware `SP` currently holds exact value `a` (not gapped, 64-bit).
    /// Safe ONLY as the `Rn` operand of ALU `AddImm`/`AddsImm`/`SubImm`/`SubsImm`
    /// (never memory bases due to `SA0`, never when `sp_gapped`).
    pub(super) fn cur_sp_matches(&self, a: Value) -> bool {
        !self.f.x86
            && !self.sp_gapped
            && self
                .cur_sp
                .is_some_and(|cur| self.sp_delta(SpState::Val(a, 0), cur) == Some(0))
    }

    /// Materialise hardware `SP` for `Op::SyncSp(a)`, coalescing consecutive
    /// constant decrements within the current block into a single `sub sp, sp, #total`
    /// while preserving I2 (`0 <= guest_RSP - host_SP <= 4096`) and stopping before
    /// any live flag-setting `Add`/`Sub` on `RSP` (so `sp_rn` still fires) or any
    /// `unwindless_gapped` / `GetReg(RSP)` / `Fence` op.
    fn lower_sync_sp(&mut self, a: Value, rest: &[Value]) -> Result<(), Error> {
        let want = self.canonical_rsp(Some(a));
        if let Some(cur) = self.cur_sp
            && matches!(self.sp_delta(want, cur), Some(0..=4096))
        {
            return Ok(());
        }
        if !self.f.x86
            && !self.sp_gapped
            && let Some(cur) = self.cur_sp
            && let Some(d0) = self.sp_delta(want, cur)
            && d0 < 0
            && -d0 <= 4096
            && imm12((-d0) as u64).is_some()
        {
            let mut best = want;
            let mut best_delta = d0;
            let mut next_snap = self.snap;
            let mut saw_access = false;
            let mut min_snap_rel = i128::MAX;
            let mut max_snap_rel = i128::MIN;
            for &u in rest {
                if self.f.unwindless_gapped.binary_search(&u).is_ok() {
                    break;
                }
                let op = self.f.op(u);
                match op {
                    Op::GuestPc(pc) => {
                        next_snap = self.f.snapshots.iter().position(|(p, _)| *p == pc);
                    }
                    Op::GetReg(Gpr::RSP) | Op::Fence(_) => break,
                    Op::SyncSp(next_a) => {
                        let next_want = self.canonical_rsp(Some(next_a));
                        let Some(nd) = self.sp_delta(next_want, cur) else {
                            break;
                        };
                        if nd > best_delta {
                            break;
                        }
                        if nd < best_delta {
                            let drop = -nd;
                            if drop > 4096 || imm12(drop as u64).is_none() {
                                break;
                            }
                            let base_ready = match next_want {
                                SpState::Entry => true,
                                SpState::Val(b, _) => self.vreg[b.0 as usize].is_some(),
                            };
                            if !base_ready {
                                break;
                            }
                            if saw_access && (min_snap_rel - nd < 0 || max_snap_rel - nd > 4096) {
                                break;
                            }
                            best = next_want;
                            best_delta = nd;
                        }
                    }
                    Op::Bin(BinOp::Add | BinOp::Sub, lhs, _)
                        if self.flags_of[u.0 as usize].is_some()
                            && self.sp_delta(SpState::Val(lhs, 0), cur).is_some() =>
                    {
                        break;
                    }
                    Op::Flags {
                        op: FlagOp::Add | FlagOp::Sub,
                        a: lhs,
                        ..
                    } if self.hot_live[u.0 as usize]
                        && self.sp_delta(SpState::Val(lhs, 0), cur).is_some() =>
                    {
                        break;
                    }
                    _ if op.is_access() => {
                        if let Some(si) = next_snap {
                            let s_want =
                                self.canonical_rsp(self.f.snapshots[si].1.gpr[Gpr::RSP.0 as usize]);
                            let Some(s_rel) = self.sp_delta(s_want, cur) else {
                                break;
                            };
                            saw_access = true;
                            min_snap_rel = min_snap_rel.min(s_rel);
                            max_snap_rel = max_snap_rel.max(s_rel);
                        }
                    }
                    _ => {}
                }
            }
            return self.emit_sp(best);
        }
        self.emit_sp(want)
    }

    /// Emit an `SP` update so hardware `SP` holds `want`, if it does not already.
    pub(super) fn emit_sp(&mut self, want: SpState) -> Result<(), Error> {
        if let Some(cur) = self.cur_sp
            && let Some(delta) = self.sp_delta(want, cur)
        {
            if delta == 0 {
                return Ok(());
            }
            if !self.f.x86
                && let Some((imm, lsl12)) = u64::try_from(delta.unsigned_abs()).ok().and_then(imm12)
            {
                self.emit(Inst::AddImm {
                    op: if delta < 0 { AddOp::Sub } else { AddOp::Add },
                    sz: Sz::X,
                    rd: Reg::P(PReg::SP),
                    rn: Reg::P(PReg::SP),
                    imm12: imm,
                    lsl12,
                });
                self.cur_sp = Some(want);
                return Ok(());
            }
        }
        match want {
            SpState::Entry => {
                let v = self
                    .entry_rsp
                    .ok_or_else(|| Error::Internal("missing entry RSP for SP restore".into()))?;
                let r = self.val(v)?;
                let r = self.not_zr(r);
                self.emit(Inst::AddImm {
                    op: AddOp::Add,
                    sz: Sz::X,
                    rd: Reg::P(PReg::SP),
                    rn: r,
                    imm12: 0,
                    lsl12: false,
                });
            }
            SpState::Val(base, off) => {
                let r = self.val(base)?;
                let r = self.not_zr(r);
                let (imm12, lsl12) = imm12(off.unsigned_abs()).unwrap_or((0, false));
                self.emit(Inst::AddImm {
                    op: if off < 0 { AddOp::Sub } else { AddOp::Add },
                    sz: Sz::X,
                    rd: Reg::P(PReg::SP),
                    rn: r,
                    imm12,
                    lsl12,
                });
            }
        }
        self.cur_sp = Some(want);
        Ok(())
    }

    /// Guest RSP, GPRs and XMMs (plus `x16` = `target`, `x15` = `ret`) to
    /// their edge homes. Does not touch NZCV.
    fn write_back_regs(
        &mut self,
        state: &ExitState,
        target: Option<(PReg, Value)>,
        ret: Option<Value>,
    ) -> Result<(), Error> {
        let want = self.canonical_rsp(state.gpr[Gpr::RSP.0 as usize]);
        self.emit_sp(want)?;
        // Flush modified YMM high halves (and unwritten loop-pinned YMM homes) to
        // CpuState.ymm_hi BEFORE ParMove overwrites guest XMM homes (0 insts when unused).
        // At most 16 YMM + 15 GPR + 16 XMM homes.
        let mut unwritten = [PReg::ZR; 48];
        let mut n_unwritten = 0;
        // Zero halves (VEX.128 writes, `vzeroupper`/`vzeroall`) go last, lazily.
        let mut zeros = 0u16;
        let mut iter_gt0_zeros = 0u16;
        let mut dirty = false;
        let loop_zero_mask = if self.in_loop_active {
            self.loop_info.as_ref().map_or(0, |li| li.ymm_zero_mask)
        } else {
            0
        };
        for (i, &y) in state.ymm_hi.iter().enumerate() {
            let idx = i as u8;
            let loop_home = self.loop_ymm_home(idx);
            match y {
                Some(yv) => {
                    if loop_home.is_none() && self.f.op(yv) == Op::GetYmmHi(idx) {
                        continue;
                    }
                    if self.is_zero_v128(yv) {
                        zeros |= 1 << i;
                        continue;
                    }
                    let ry = self.val(yv)?;
                    self.emit(Inst::StQ {
                        rt: ry,
                        rn: Reg::P(STATE),
                        off: (state::YMM_HI + 16 * i as u32) as i32,
                    });
                    dirty = true;
                }
                None => {
                    if self.in_loop_active
                        && let Some(home) = loop_home
                    {
                        self.emit(Inst::StQ {
                            rt: Reg::P(home),
                            rn: Reg::P(STATE),
                            off: (state::YMM_HI + 16 * i as u32) as i32,
                        });
                        dirty = true;
                        {
                            unwritten[n_unwritten] = home;
                            n_unwritten += 1;
                        }
                    } else if loop_zero_mask & (1 << i) != 0 {
                        iter_gt0_zeros |= 1 << i;
                    }
                }
            }
        }
        if dirty {
            self.ymm_dirty();
        }
        if zeros != 0 {
            self.zero_ymm_hi(zeros, !dirty);
        }
        if iter_gt0_zeros != 0 {
            self.emit_loop_iter_gt0_zero_ymm(iter_gt0_zeros, !dirty, Some(state))?;
        }
        let mut moves = [(PReg::ZR, ZR); 44];
        let mut n_moves = 0usize;
        for (i, &g) in state.gpr.iter().enumerate() {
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
        for (i, &x) in state.xmm.iter().enumerate() {
            match x {
                Some(x) => {
                    if !self.is_post_restored_upper(x)
                        && let Some((esz, src)) = self.deferred_upper[x.0 as usize]
                    {
                        let rx = self.val(x)?;
                        let rs = self.upper_src_reg(src);
                        let d = self.new_q();
                        self.emit(Inst::VLogic {
                            op: VLog::Orr,
                            rd: d,
                            rn: rs,
                            rm: rs,
                        });
                        self.emit(Inst::InsLane0 { esz, rd: d, rn: rx });
                        moves[n_moves] = (PReg::v(i as u8), d);
                        n_moves += 1;
                    } else {
                        moves[n_moves] = (PReg::v(i as u8), self.val(x)?);
                        n_moves += 1;
                    }
                }
                None => {
                    if let Some((esz, save_v)) = self.loop_saved_scalar_xmm(i as u8) {
                        let home = PReg::v(i as u8);
                        let d = self.new_q();
                        self.emit(Inst::VLogic {
                            op: VLog::Orr,
                            rd: d,
                            rn: save_v,
                            rm: save_v,
                        });
                        let ins_at = self.out.len();
                        self.reserve_home(home, ins_at);
                        self.emit(Inst::InsLane0 {
                            esz,
                            rd: d,
                            rn: Reg::P(home),
                        });
                        moves[n_moves] = (home, d);
                        n_moves += 1;
                    } else if !super::dead_xmm(self.f, i) {
                        unwritten[n_unwritten] = PReg::v(i as u8);
                        n_unwritten += 1;
                    }
                }
            }
        }
        if let Some((reg, t)) = target {
            moves[n_moves] = (reg, self.val(t)?);
            n_moves += 1;
        }
        if let Some(r) = ret {
            let rr = match self.ret_twin(r) {
                Some(t) => t,
                None => self.val(r)?,
            };
            moves[n_moves] = (PReg::x(15), rr);
            n_moves += 1;
        }
        // x87 homes (`Mode::X86`): written slots move in, the rest must hold
        // their entry value, unless `CpuState` holds them (reloaded below).
        if self.f.x86 && !self.x87_mem {
            for (p, &x) in state.x87.iter().enumerate() {
                let home = x87_home(p as u8);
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
        // Unwritten homes must still hold the entry value at this ParMove.
        let at = self.out.len();
        for &home in &unwritten[..n_unwritten] {
            self.reserve_home(home, at);
        }
        self.push_par_move(&moves[..n_moves]);
        if self.x87_mem {
            let base = if matches!(target, Some((r, _)) if r == SCRATCH0) {
                SCRATCH1
            } else {
                SCRATCH0
            };
            self.x87_homes_mem(false, base);
        }
        Ok(())
    }

    /// Regions with a dynamic `TOP` that touch `CpuState.x87_st` (`x87_mem`):
    /// store the x87 homes there on entry (`store`), load them back at every
    /// exit, so `CpuState` is the only copy in between and the homes are
    /// scratch. Fixed registers only: no allocated value is live here.
    /// `base_reg` must not alias a live exit `target` register (`SCRATCH0` or
    /// `SCRATCH1`) written by `ParMove`.
    pub(super) fn x87_homes_mem(&mut self, store: bool, base_reg: PReg) {
        let base = Reg::P(base_reg);
        self.out.push(MInst::I(Inst::AddImm {
            op: AddOp::Add,
            sz: Sz::X,
            rd: base,
            rn: Reg::P(STATE),
            imm12: state::X87_ST as u16,
            lsl12: false,
        }));
        for k in 0..4u8 {
            let (d1, d2, off) = (8 + 2 * k, 9 + 2 * k, 16 * k as i16);
            self.out.push(MInst::I(if store {
                Inst::StpD {
                    d1,
                    d2,
                    rn: base,
                    off,
                }
            } else {
                Inst::LdpD {
                    d1,
                    d2,
                    rn: base,
                    off,
                }
            }));
        }
    }

    /// `Func::x87_guard`: trap with `X87TopMiss` unless `CpuState.x87_fsw`'s
    /// `TOP` is `Func::x87_top`. First code of the region (before any guest
    /// state changes); flag-free, `x16` only.
    pub(super) fn emit_x87_top_guard(&mut self) {
        let Some(top) = self.f.x87_top.filter(|_| self.f.x87_guard) else {
            return;
        };
        let r = Reg::P(SCRATCH0);
        let miss = self.label();
        self.out.push(MInst::I(Inst::Ld {
            sz: MSz::H,
            rt: r,
            rn: Reg::P(STATE),
            off: state::X87_FSW as i32,
            acq: false,
        }));
        self.out.push(MInst::I(Inst::Bitfield {
            op: BfOp::Ubfm,
            sz: Sz::W,
            rd: r,
            rn: r,
            immr: 11,
            imms: 13,
        }));
        if top != 0 {
            self.out.push(MInst::I(Inst::AddImm {
                op: AddOp::Sub,
                sz: Sz::W,
                rd: r,
                rn: r,
                imm12: top as u16,
                lsl12: false,
            }));
        }
        self.out.push(MInst::I(Inst::Cbz {
            nz: true,
            sz: Sz::W,
            rt: r,
            target: miss,
        }));
        self.stubs.push(MInst::Label(miss));
        push_trap(&mut self.stubs, self.f.pc, Reason::X87TopMiss);
    }

    /// `Func::ebp_stack_guard` (Windows WoW64 / `immutable_teb` only): trap
    /// with [`Reason::EbpNotStack`] unless `FS_BASE_REG != 0`,
    /// `TEB32.StackLimit <= ESP`, and guest `EBP` places every guarded `[ebp±k]`
    /// access strictly inside `[ESP + max_esp_up, TEB32.StackBase)` with zero
    /// 32-bit wraparound. Runs at region entry (or loop preheader) before any
    /// guest state mutation; 100% flag-free (`NZCV` untouched), using only
    /// `x16`/`x17`.
    pub(super) fn emit_ebp_stack_guard(&mut self) {
        let Some(g) = self.f.ebp_stack_guard else {
            return;
        };
        let x16 = Reg::P(SCRATCH0);
        let x17 = Reg::P(SCRATCH1);
        let x_esp = Reg::P(HOMES[crate::state::X86_ESP]);
        let x_ebp = Reg::P(HOMES[5]);
        let miss = self.label();

        let emit_sub_pos = |out: &mut Vec<MInst>, r: Reg, mut delta: u32| {
            while delta > 0 {
                let step = delta.min(4095) as u16;
                out.push(MInst::I(Inst::AddImm {
                    op: AddOp::Sub,
                    sz: Sz::X,
                    rd: r,
                    rn: r,
                    imm12: step,
                    lsl12: false,
                }));
                delta -= u32::from(step);
            }
        };

        debug_assert!(g.min_off <= 0 && g.max_end >= 0 && g.max_esp_up >= 0);
        let need_lo = (i64::from(g.max_esp_up) - i64::from(g.min_off)) as u32;
        let max_end = g.max_end as u32;

        // Windows WoW64 TEB32 check: require `FS_BASE_REG != 0`,
        // `TEB32.StackLimit ([fs + 8]) <= x_esp` (rejects custom coroutine
        // stacks placed below a heap object sitting below `StackBase`),
        // `x_ebp + max_end <= TEB32.StackBase ([fs + 4])`, and
        // `x_ebp + min_off >= x_esp + max_esp_up`.
        let fs = Reg::P(FS_BASE_REG);
        self.out.push(MInst::I(Inst::Cbz {
            nz: false,
            sz: Sz::X,
            rt: fs,
            target: miss,
        }));
        if self.f.guest_base == 0 {
            // Load both `TEB32.StackBase` (`w16`) and `TEB32.StackLimit` (`w17`)
            // in one pair load (zero-extended to 64 bits).
            self.out.push(MInst::I(Inst::LdpW {
                rt: x16,
                rt2: x17,
                rn: fs,
                off: 4,
            }));
            // `x17 = x_esp - StackLimit` (bit 63 == 0 iff `StackLimit <= x_esp`).
            self.out.push(MInst::I(Inst::Alu {
                op: AluOp::Sub,
                sz: Sz::X,
                rd: x17,
                rn: x_esp,
                rm: x17,
                shift: Shift::Lsl,
                amt: 0,
            }));
            // `x16 = StackBase - x_ebp - max_end` (bit 63 == 0 iff `x_ebp + max_end <= StackBase`).
            self.out.push(MInst::I(Inst::Alu {
                op: AluOp::Sub,
                sz: Sz::X,
                rd: x16,
                rn: x16,
                rm: x_ebp,
                shift: Shift::Lsl,
                amt: 0,
            }));
            emit_sub_pos(&mut self.out, x16, max_end);
            self.out.push(MInst::I(Inst::Alu {
                op: AluOp::Orr,
                sz: Sz::X,
                rd: x17,
                rn: x17,
                rm: x16,
                shift: Shift::Lsl,
                amt: 0,
            }));
            // `x16 = (x_ebp - x_esp) - (max_esp_up - min_off)` (bit 63 == 0 iff
            // `x_ebp + min_off >= x_esp + max_esp_up`).
            self.out.push(MInst::I(Inst::Alu {
                op: AluOp::Sub,
                sz: Sz::X,
                rd: x16,
                rn: x_ebp,
                rm: x_esp,
                shift: Shift::Lsl,
                amt: 0,
            }));
            emit_sub_pos(&mut self.out, x16, need_lo);
        } else {
            // `x17 = (x_ebp - x_esp) - (max_esp_up - min_off)`.
            self.out.push(MInst::I(Inst::Alu {
                op: AluOp::Sub,
                sz: Sz::X,
                rd: x17,
                rn: x_ebp,
                rm: x_esp,
                shift: Shift::Lsl,
                amt: 0,
            }));
            emit_sub_pos(&mut self.out, x17, need_lo);
            for insn in mov_imm_seq(x16, ZR, self.f.guest_base, Sz::X) {
                self.out.push(MInst::I(insn));
            }
            self.out.push(MInst::I(Inst::Alu {
                op: AluOp::Add,
                sz: Sz::X,
                rd: x16,
                rn: x16,
                rm: fs,
                shift: Shift::Lsl,
                amt: 0,
            }));
            self.out.push(MInst::I(Inst::Ld {
                sz: MSz::W,
                rt: x16,
                rn: x16,
                off: 8,
                acq: false,
            }));
            self.out.push(MInst::I(Inst::Alu {
                op: AluOp::Sub,
                sz: Sz::X,
                rd: x16,
                rn: x_esp,
                rm: x16,
                shift: Shift::Lsl,
                amt: 0,
            }));
            self.out.push(MInst::I(Inst::Alu {
                op: AluOp::Orr,
                sz: Sz::X,
                rd: x17,
                rn: x17,
                rm: x16,
                shift: Shift::Lsl,
                amt: 0,
            }));
            for insn in mov_imm_seq(x16, ZR, self.f.guest_base, Sz::X) {
                self.out.push(MInst::I(insn));
            }
            self.out.push(MInst::I(Inst::Alu {
                op: AluOp::Add,
                sz: Sz::X,
                rd: x16,
                rn: x16,
                rm: fs,
                shift: Shift::Lsl,
                amt: 0,
            }));
            self.out.push(MInst::I(Inst::Ld {
                sz: MSz::W,
                rt: x16,
                rn: x16,
                off: 4,
                acq: false,
            }));
            // `x16 = StackBase - x_ebp - max_end`.
            self.out.push(MInst::I(Inst::Alu {
                op: AluOp::Sub,
                sz: Sz::X,
                rd: x16,
                rn: x16,
                rm: x_ebp,
                shift: Shift::Lsl,
                amt: 0,
            }));
            emit_sub_pos(&mut self.out, x16, max_end);
        }
        self.out.push(MInst::I(Inst::Alu {
            op: AluOp::Orr,
            sz: Sz::X,
            rd: x16,
            rn: x16,
            rm: x17,
            shift: Shift::Lsl,
            amt: 0,
        }));
        // Use `and + cbnz` (±1 MiB range) rather than `tbnz` (±32 KiB) so the
        // cold trap stub reaches across the full 1 MiB hot/cold arena window.
        self.out.push(MInst::I(Inst::LogImm {
            op: LogOp::And,
            sz: Sz::X,
            rd: x16,
            rn: x16,
            imm: 1u64 << 63,
        }));
        self.out.push(MInst::I(Inst::Cbz {
            nz: true,
            sz: Sz::X,
            rt: x16,
            target: miss,
        }));
        self.stubs.push(MInst::Label(miss));
        push_trap(&mut self.stubs, self.f.pc, Reason::EbpNotStack);
    }

    fn exit_glue(&mut self) -> Label {
        match self.exit_glue_label {
            Some(l) => l,
            None => {
                let l = self.label();
                self.exit_glue_label = Some(l);
                l
            }
        }
    }

    fn ras_push_glue(&mut self) -> Label {
        match self.ras_push_glue_label {
            Some(l) => l,
            None => {
                let l = self.label();
                self.ras_push_glue_label = Some(l);
                l
            }
        }
    }

    fn ret_glue(&mut self) -> Label {
        match self.ret_glue_label {
            Some(l) => l,
            None => {
                let l = self.label();
                self.ret_glue_label = Some(l);
                l
            }
        }
    }

    fn emit_shared_trap(
        out: &mut Vec<MInst>,
        glue: &mut Option<Label>,
        reason_labels: &mut [(Reason, Label); 8],
        reason_len: &mut usize,
        labels: &mut u32,
        pc: u64,
        reason: Reason,
    ) {
        for i in mov_imm_seq(Reg::P(SCRATCH0), ZR, pc, Sz::X) {
            out.push(MInst::I(i));
        }
        if let Some(&(_, rl)) = reason_labels[..*reason_len]
            .iter()
            .find(|&&(r, _)| r == reason)
        {
            out.push(MInst::I(Inst::B(rl)));
            return;
        }
        if *reason_len < reason_labels.len() {
            let rl = Label(*labels);
            *labels += 1;
            reason_labels[*reason_len] = (reason, rl);
            *reason_len += 1;
            out.push(MInst::Label(rl));
        }
        out.push(MInst::I(Inst::MovWide {
            op: MovOp::Z,
            sz: Sz::X,
            rd: Reg::P(SCRATCH1),
            imm16: reason as u16,
            hw: 0,
        }));
        match *glue {
            Some(l) => out.push(MInst::I(Inst::B(l))),
            None => {
                let l = Label(*labels);
                *labels += 1;
                *glue = Some(l);
                out.push(MInst::Label(l));
                push_glue(out, state::GLUE_TRAP);
            }
        }
    }

    /// Emit collected direct-exit and continuation stubs into `self.stubs`,
    /// grouping direct exits that share the same guest `target` so the
    /// target-address `mov`/`movk` sequence and `GLUE_EXIT` tail are emitted once.
    #[inline(never)]
    fn emit_collected_stubs(&mut self) {
        let has_any = !self.direct_stubs.is_empty() || !self.cont_stubs.is_empty();
        if has_any {
            let exit_lbl = self.exit_glue();
            let direct = core::mem::take(&mut self.direct_stubs);
            // One group per distinct target, in order of first appearance.
            for (first, &(_, _, target, _)) in direct.iter().enumerate() {
                if direct[..first].iter().any(|d| d.2 == target) {
                    continue;
                }
                let tail = self.label();
                let list = || direct[first..].iter().filter(|d| d.2 == target);
                let last_idx = list().count() - 1;
                for (idx, &(stub, site, _, _)) in list().enumerate() {
                    self.stubs.push(MInst::Label(stub));
                    self.stubs.push(MInst::I(Inst::Adr {
                        rd: Reg::P(SCRATCH1),
                        target: site,
                    }));
                    if idx != last_idx {
                        self.stubs.push(MInst::I(Inst::B(tail)));
                    }
                }
                self.stubs.push(MInst::Label(tail));
                for i in mov_imm_seq(Reg::P(SCRATCH0), ZR, target, Sz::X) {
                    self.stubs.push(MInst::I(i));
                }
                self.stubs.push(MInst::I(Inst::B(exit_lbl)));
            }
            self.direct_stubs = direct;
            for &(stub, cont) in &self.cont_stubs {
                self.stubs.push(MInst::Label(stub));
                self.stubs.push(MInst::I(Inst::Adr {
                    rd: Reg::P(SCRATCH1),
                    target: cont,
                }));
                self.stubs.push(MInst::I(Inst::B(exit_lbl)));
            }
        }
        if let Some(lbl) = self.exit_glue_label {
            if matches!(self.stubs.last(), Some(MInst::I(Inst::B(t))) if *t == lbl) {
                self.stubs.pop();
            }
            self.stubs.push(MInst::Label(lbl));
            push_glue(&mut self.stubs, state::GLUE_EXIT);
        }
        if let Some(lbl) = self.ras_push_glue_label {
            self.stubs.push(MInst::Label(lbl));
            self.stubs.push(MInst::I(Inst::Ld {
                sz: MSz::X,
                rt: Reg::P(SCRATCH0),
                rn: Reg::P(STATE),
                off: state::GLUE_RAS_PUSH as i32,
                acq: false,
            }));
            self.stubs.push(MInst::I(Inst::Br(Reg::P(SCRATCH0))));
        }
        if let Some(lbl) = self.ret_glue_label {
            self.stubs.push(MInst::Label(lbl));
            push_glue(&mut self.stubs, state::GLUE_RET);
        }
    }

    pub(super) fn exit_tail(&mut self, kind: ExitKind) -> Result<(), Error> {
        match kind {
            ExitKind::Direct { target, backedge } => {
                if backedge && self.fuel_poll {
                    let timeout = self.label();
                    self.fuel_check(timeout);
                    self.stubs.push(MInst::Label(timeout));
                    Self::emit_shared_trap(
                        &mut self.stubs,
                        &mut self.trap_glue_label,
                        &mut self.trap_reason_labels,
                        &mut self.trap_reason_len,
                        &mut self.labels,
                        target,
                        Reason::Timeout,
                    );
                }
                let site = self.label();
                let stub = self.label();
                self.out.push(MInst::Label(site));
                self.emit(Inst::B(stub));
                self.exits.push((site, target));
                self.direct_stubs.push((stub, site, target, !backedge));
            }
            ExitKind::Indirect(_) => {
                if self.indirect_ic && self.inline_l1 {
                    let lit = self.label();
                    let branch = self.label();
                    let slow = self.label();
                    let miss = self.label();
                    let x10 = Reg::P(PReg::x(10));
                    // Hot IC check (20 B): CMODX gate `nop` at `branch - 16`
                    // (patched `NOP -> B .Ll1_fast` when promoted to polymorphic),
                    // followed by the 16 B monomorphic check. Cold `slow:` and
                    // `ic_l1_cold` live in `self.stubs`.
                    self.emit(Inst::Nop);
                    self.emit(Inst::LdrLit {
                        rd: x10,
                        target: lit,
                    });
                    self.alu_to(
                        AluOp::Eor,
                        Sz::X,
                        Reg::P(SCRATCH0),
                        Reg::P(SCRATCH1),
                        x10,
                        Shift::Lsl,
                        0,
                    );
                    self.emit(Inst::Cbz {
                        nz: true,
                        sz: Sz::X,
                        rt: Reg::P(SCRATCH0),
                        target: miss,
                    });
                    self.out.push(MInst::Label(branch));
                    self.emit(Inst::B(slow));
                    self.ic_sites.push((lit, branch, slow, IcKind::Jump));
                    self.emit_ic_slow_cold(slow);
                    self.ic_l1_cold(miss, slow, false);
                    return Ok(());
                } else if self.indirect_ic {
                    let lit = self.label();
                    let branch = self.label();
                    let slow = self.label();
                    self.emit(Inst::LdrLit {
                        rd: Reg::P(SCRATCH0),
                        target: lit,
                    });
                    self.alu_to(
                        AluOp::Eor,
                        Sz::X,
                        Reg::P(SCRATCH0),
                        Reg::P(SCRATCH1),
                        Reg::P(SCRATCH0),
                        Shift::Lsl,
                        0,
                    );
                    self.emit(Inst::Cbz {
                        nz: true,
                        sz: Sz::X,
                        rt: Reg::P(SCRATCH0),
                        target: slow,
                    });
                    self.out.push(MInst::Label(branch));
                    self.emit(Inst::B(slow));
                    self.ic_sites.push((lit, branch, slow, IcKind::Jump));
                    self.emit_ic_slow_cold(slow);
                    return Ok(());
                } else if self.inline_l1 {
                    let slow = self.label();
                    let hit = self.label();
                    let way1 = self.label();
                    l1_probe(
                        &mut self.out,
                        &mut self.stubs,
                        SCRATCH0,
                        self.fuel_poll,
                        slow,
                        hit,
                        way1,
                    );
                    self.stubs.push(MInst::Label(slow));
                    self.stubs.push(MInst::I(Inst::MovWide {
                        op: MovOp::Z,
                        sz: Sz::X,
                        rd: Reg::P(SCRATCH1),
                        imm16: 0,
                        hw: 0,
                    }));
                    let lbl = self.exit_glue();
                    self.stubs.push(MInst::I(Inst::B(lbl)));
                    return Ok(());
                }
                self.out.push(MInst::I(Inst::MovWide {
                    op: MovOp::Z,
                    sz: Sz::X,
                    rd: Reg::P(SCRATCH1),
                    imm16: 0,
                    hw: 0,
                }));
                if self.has_stub_exits {
                    let lbl = self.exit_glue();
                    self.emit(Inst::B(lbl));
                } else {
                    push_glue(&mut self.out, state::GLUE_EXIT);
                }
            }
            ExitKind::CallDirect {
                target,
                ret_pc,
                backedge,
                ..
            } => {
                if backedge && self.fuel_poll {
                    let timeout = self.label();
                    self.fuel_check(timeout);
                    self.stubs.push(MInst::Label(timeout));
                    Self::emit_shared_trap(
                        &mut self.stubs,
                        &mut self.trap_glue_label,
                        &mut self.trap_reason_labels,
                        &mut self.trap_reason_len,
                        &mut self.labels,
                        target,
                        Reason::Timeout,
                    );
                }
                if self.no_ras_push {
                    let site = self.label();
                    let stub = self.label();
                    self.out.push(MInst::Label(site));
                    self.emit(Inst::B(stub));
                    self.exits.push((site, target));
                    self.direct_stubs.push((stub, site, target, false));
                } else {
                    let site = self.label();
                    let cont = self.label();
                    let stub = self.label();
                    let cont_stub = self.label();
                    // Push `{x15 ^ (ras_epoch << 48), &cont}` onto the thread's RAS:
                    // inline (4 flag-free instructions, no `blr`/`ret` pair), or
                    // through `GLUE_RAS_PUSH`, which the dispatcher points at a
                    // no-op for Checked regions (§4.1, §3.4).
                    if self.inline_ras_push {
                        self.inline_ras_push(cont);
                    } else if self.indirect_ic {
                        // Compact 1-insn hot `bl .Lras_push_stub` (`16 -> 12 B` hot):
                        // cold tail-call preserves `lr = &site` for Checked/unpatched
                        // fallback, and `cache.rs::patch_direct_ras` retargets `bl`
                        // directly to `glue.ras_push`/island.
                        let lbl = self.ras_push_glue();
                        self.emit(Inst::Bl(lbl));
                    } else {
                        self.emit(Inst::Ld {
                            sz: MSz::X,
                            rt: Reg::P(SCRATCH0),
                            rn: Reg::P(STATE),
                            off: state::GLUE_RAS_PUSH as i32,
                            acq: false,
                        });
                        self.emit(Inst::Blr(Reg::P(SCRATCH0)));
                    }
                    self.out.push(MInst::Label(site));
                    self.emit(Inst::Bl(stub));
                    self.exits.push((site, target));
                    self.out.push(MInst::Label(cont));
                    self.emit(Inst::B(cont_stub));
                    self.exits.push((cont, ret_pc));
                    self.direct_stubs.push((stub, site, target, false));
                    // `glue_ret` only lands at `cont` with `x16 == ret_pc`.
                    self.cont_stubs.push((cont_stub, cont));
                }
            }
            ExitKind::CallIndirect { ret_pc, .. } => {
                if self.no_ras_push {
                    self.out.push(MInst::I(Inst::MovWide {
                        op: MovOp::Z,
                        sz: Sz::X,
                        rd: Reg::P(SCRATCH1),
                        imm16: 0,
                        hw: 0,
                    }));
                    if self.has_stub_exits {
                        let lbl = self.exit_glue();
                        self.emit(Inst::B(lbl));
                    } else {
                        push_glue(&mut self.out, state::GLUE_EXIT);
                    }
                } else if self.indirect_ic && self.inline_l1 {
                    // `x17 = target`, `x15 = ret_pc`: push to pinned `x23 = RAS_SP`
                    // with post-indexed `stp` (guard-page protected), keep `lit` in
                    // `x10` for the hot inline 2-way L1 probe (pinned `x24 = L1_PTR`).
                    let cont = self.label();
                    let cont_stub = self.label();
                    let after_cont = self.label();
                    let lit = self.label();
                    let branch = self.label();
                    let slow = self.label();
                    let miss = self.label();
                    let x9 = Reg::P(PReg::x(9));
                    let x10 = Reg::P(PReg::x(10));
                    let x15 = Reg::P(PReg::x(15));
                    let x16 = Reg::P(SCRATCH0);
                    let x17 = Reg::P(SCRATCH1);
                    let lr = Reg::P(PReg::LR);
                    self.emit(Inst::Bl(after_cont));
                    self.out.push(MInst::Label(cont));
                    self.emit(Inst::B(cont_stub));
                    self.exits.push((cont, ret_pc));
                    self.cont_stubs.push((cont_stub, cont));
                    self.out.push(MInst::Label(after_cont));
                    self.emit(Inst::LdrLit {
                        rd: x10,
                        target: lit,
                    });
                    self.emit(Inst::Ld {
                        sz: MSz::X,
                        rt: x9,
                        rn: Reg::P(STATE),
                        off: state::RAS_EPOCH as i32,
                        acq: false,
                    });
                    self.alu_to(AluOp::Eor, Sz::X, x16, x17, x10, Shift::Lsl, 0);
                    self.alu_to(AluOp::Eor, Sz::X, x9, x15, x9, Shift::Lsl, 48);
                    self.emit(Inst::StpXPost {
                        rt: x9,
                        rt2: lr,
                        rn: Reg::P(RAS_SP_REG),
                        off: 16,
                    });
                    self.emit(Inst::Cbz {
                        nz: true,
                        sz: Sz::X,
                        rt: x16,
                        target: miss,
                    });
                    self.out.push(MInst::Label(branch));
                    self.emit(Inst::B(slow));
                    self.ic_sites.push((lit, branch, slow, IcKind::Call));
                    self.emit_ic_slow_cold(slow);
                    self.ic_l1_cold(miss, slow, true);
                } else if self.indirect_ic {
                    // `x17 = target`, `x15 = ret_pc`; `bl after_cont` sets `x30 = &cont`
                    // AND primes the CPU hardware RSB with `&cont` (0 `blr`, 0 `ret`).
                    let cont = self.label();
                    let cont_stub = self.label();
                    let after_cont = self.label();
                    let lit = self.label();
                    let branch = self.label();
                    let slow = self.label();
                    let x9 = Reg::P(PReg::x(9));
                    let x15 = Reg::P(PReg::x(15));
                    let x16 = Reg::P(SCRATCH0);
                    let x17 = Reg::P(SCRATCH1);
                    let lr = Reg::P(PReg::LR);
                    self.emit(Inst::Bl(after_cont));
                    self.out.push(MInst::Label(cont));
                    self.emit(Inst::B(cont_stub));
                    self.exits.push((cont, ret_pc));
                    self.cont_stubs.push((cont_stub, cont));
                    self.out.push(MInst::Label(after_cont));
                    self.emit(Inst::LdrLit {
                        rd: x16,
                        target: lit,
                    });
                    self.emit(Inst::Ld {
                        sz: MSz::X,
                        rt: x9,
                        rn: Reg::P(STATE),
                        off: state::RAS_EPOCH as i32,
                        acq: false,
                    });
                    self.alu_to(AluOp::Eor, Sz::X, x16, x17, x16, Shift::Lsl, 0);
                    self.alu_to(AluOp::Eor, Sz::X, x9, x15, x9, Shift::Lsl, 48);
                    self.emit(Inst::StpXPost {
                        rt: x9,
                        rt2: lr,
                        rn: Reg::P(RAS_SP_REG),
                        off: 16,
                    });
                    self.emit(Inst::Cbz {
                        nz: true,
                        sz: Sz::X,
                        rt: x16,
                        target: slow,
                    });
                    self.out.push(MInst::Label(branch));
                    self.emit(Inst::B(slow));
                    self.ic_sites.push((lit, branch, slow, IcKind::Call));
                    self.emit_ic_slow_cold(slow);
                } else if self.inline_l1 {
                    // `x16 = target`, `x15 = ret_pc`: `bl after_cont` sets `x30 = &cont`
                    // and primes the CPU hardware RSB with `&cont`.
                    let cont = self.label();
                    let cont_stub = self.label();
                    let after_cont = self.label();
                    let slow = self.label();
                    let hit = self.label();
                    let way1 = self.label();
                    let x9 = Reg::P(PReg::x(9));
                    let x15 = Reg::P(PReg::x(15));
                    let lr = Reg::P(PReg::LR);
                    self.emit(Inst::Bl(after_cont));
                    self.out.push(MInst::Label(cont));
                    self.emit(Inst::B(cont_stub));
                    self.exits.push((cont, ret_pc));
                    self.cont_stubs.push((cont_stub, cont));
                    self.out.push(MInst::Label(after_cont));
                    self.emit(Inst::Ld {
                        sz: MSz::X,
                        rt: x9,
                        rn: Reg::P(STATE),
                        off: state::RAS_EPOCH as i32,
                        acq: false,
                    });
                    self.alu_to(AluOp::Eor, Sz::X, x9, x15, x9, Shift::Lsl, 48);
                    self.emit(Inst::StpXPost {
                        rt: x9,
                        rt2: lr,
                        rn: Reg::P(RAS_SP_REG),
                        off: 16,
                    });
                    l1_probe(
                        &mut self.out,
                        &mut self.stubs,
                        SCRATCH0,
                        self.fuel_poll,
                        slow,
                        hit,
                        way1,
                    );
                    let exit_lbl = self.exit_glue();
                    self.stubs.push(MInst::Label(slow));
                    self.stubs.push(MInst::I(Inst::MovWide {
                        op: MovOp::Z,
                        sz: Sz::X,
                        rd: Reg::P(SCRATCH1),
                        imm16: 0,
                        hw: 0,
                    }));
                    self.stubs.push(MInst::I(Inst::B(exit_lbl)));
                } else {
                    // `x16 = target`, `x15 = ret_pc`; `blr` puts `&cont` in `x30`.
                    self.emit(Inst::Ld {
                        sz: MSz::X,
                        rt: Reg::P(PReg::LR),
                        rn: Reg::P(STATE),
                        off: state::GLUE_CALL as i32,
                        acq: false,
                    });
                    self.emit(Inst::Blr(Reg::P(PReg::LR)));
                    let cont = self.label();
                    let cont_stub = self.label();
                    self.out.push(MInst::Label(cont));
                    self.emit(Inst::B(cont_stub));
                    self.exits.push((cont, ret_pc));
                    self.cont_stubs.push((cont_stub, cont));
                }
            }
            ExitKind::Ret(_) => {
                if self.inline_ras_ret {
                    self.inline_ras_ret();
                } else if self.indirect_ic {
                    // Compact 1-insn hot `b .Lret_stub` (`8 -> 4 B` hot):
                    // `cache.rs::patch_direct_ras` scans `c.relocs` and patches
                    // directly to `b glue.ret`/island.
                    let lbl = self.ret_glue();
                    self.emit(Inst::B(lbl));
                } else {
                    push_glue(&mut self.out, state::GLUE_RET);
                }
            }
            ExitKind::Trap { kind, pc } => {
                let reason = match kind {
                    TrapKind::Divide => Reason::Divide,
                    TrapKind::Overflow => Reason::Overflow,
                    TrapKind::InvalidOpcode => Reason::InvalidOpcode,
                    TrapKind::Protection => Reason::Protection,
                    TrapKind::Privileged => Reason::Privileged,
                    TrapKind::Breakpoint => Reason::Breakpoint,
                    TrapKind::SimdFp => Reason::SimdFp,
                    TrapKind::X87Assist => Reason::X87Assist,
                    TrapKind::X87AssistOp(op) => {
                        // The write-back is done: every guest value is home, `x16` is free.
                        self.emit(Inst::MovWide {
                            op: MovOp::Z,
                            sz: Sz::W,
                            rd: Reg::P(SCRATCH0),
                            imm16: op,
                            hw: 0,
                        });
                        self.emit(Inst::St {
                            sz: MSz::H,
                            rt: Reg::P(SCRATCH0),
                            rn: Reg::P(STATE),
                            off: state::X87_ASSIST_OP as i32,
                            rel: false,
                        });
                        Reason::X87Assist
                    }
                    TrapKind::Wow64Syscall => Reason::Wow64Syscall,
                    TrapKind::Wow64UnixCall => Reason::Wow64UnixCall,
                    TrapKind::Syscall => Reason::Syscall,
                    TrapKind::LinuxInt80 => Reason::LinuxInt80,
                    TrapKind::LinuxSysenter => Reason::LinuxSysenter,
                    TrapKind::SingleStep => Reason::SingleStep,
                    TrapKind::Dispatch => Reason::Exit,
                };
                Self::emit_shared_trap(
                    &mut self.out,
                    &mut self.trap_glue_label,
                    &mut self.trap_reason_labels,
                    &mut self.trap_reason_len,
                    &mut self.labels,
                    pc,
                    reason,
                );
            }
            ExitKind::RepString {
                op,
                ty,
                ord,
                pc,
                next_ip,
                gapped,
            } => {
                self.rep_string(op, ty, ord, pc, next_ip, gapped)?;
            }
        }
        Ok(())
    }

    /// Bounded inline ARM64 loop for `REP MOVS{b,w,d,q}` / `REP STOS{b,w,d,q}`.
    /// Every guest register (including live `x0=RCX`, `x25=RSI`, `x26=RDI`, `x8=RAX`,
    /// `sp=RSP`, NZCV, PF, AF) is already in its architectural home from `write_back`.
    /// Only scratch registers (`x9`, `x10`, `x16`, `x17`) and the dead NEON registers
    /// `v28..v31` (guest XMM lives in `v0..v15`; the exit has written everything back)
    /// are touched; `NZCV` is never modified; pointers and `RCX` advance only after
    /// each element (or whole aligned chunk) succeeds (`I3`).
    ///
    /// Tiers, tried in order when `DF == 0` and the ordering is not `TsoSplit`:
    /// 1. 64-byte chunks (`4 x ldr q` then `4 x str q`) at 64-byte-aligned pointers;
    /// 2. 16-byte chunks at 16-byte-aligned pointers;
    /// 3. `rep movsb`/`rep stosb` only: 8-byte `ldapur`/`stlur` (`Plain`: `ldr`/`str`)
    ///    at 8-byte-aligned pointers;
    /// 4. the general element loop (any width, `DF`, overlap, unaligned, tails).
    ///
    /// Why the bulk tiers are exact:
    /// - A chunk is aligned to its own size, so it sits inside one page. If its first
    ///   access succeeds the rest cannot fault, and a faulting chunk wrote nothing:
    ///   `RSI`/`RDI`/`RCX` still name the first element of the chunk, which is the
    ///   element the scalar loop would have faulted on (`I3`).
    /// - For `movs` both pointers are chunk-aligned, so they are equal (all loads
    ///   precede all stores: exact) or at least one chunk apart (the chunk being stored
    ///   never overlaps the chunk just loaded, and later chunks see earlier stores in
    ///   the same order as the element loop).
    /// - Intel SDM Vol. 3A §8.2.3.9: fast-string operation may reorder and widen its
    ///   own accesses, but orders everything before the instruction ahead of it and
    ///   everything after it behind it. With a non-`Plain` ordering one `dmb ish` is
    ///   emitted on entry to the bulk tiers and one on every exit from them (and in
    ///   the cold fault stub); inside the tiers the accesses are plain `ldr q`/`str q`.
    fn rep_string(
        &mut self,
        op: RepStringOp,
        ty: Ty,
        ord: Ordering,
        pc: u64,
        next_ip: u64,
        gapped: bool,
    ) -> Result<(), Error> {
        if let RepStringOp::Cmps { repne } | RepStringOp::Scas { repne } = op {
            return self.rep_string_cmp(
                matches!(op, RepStringOp::Cmps { .. }),
                repne,
                ord,
                pc,
                next_ip,
                gapped,
            );
        }
        let chunk: u16 = if self.fuel_poll { 256 } else { 4096 };
        let size = (ty.bits() / 8) as u16;
        let shift = (size.trailing_zeros() + 1) as u8;
        let sz = msz(ty);
        let rax = Reg::P(HOMES[0]);
        let rcx = Reg::P(HOMES[1]);
        let rsi = Reg::P(HOMES[6]);
        let rdi = Reg::P(HOMES[7]);
        let x9 = Reg::P(PReg::x(9));
        let x10 = Reg::P(PReg::x(10));
        let x16 = Reg::P(SCRATCH0);
        let x17 = Reg::P(SCRATCH1);

        let loop_lbl = self.label();
        let backedge = self.label();
        let done = self.label();
        let done_nogap = if gapped { self.label() } else { done };
        let fault_lbl = self.label();

        // 1. RCX == 0 -> done immediately.
        self.emit(Inst::Cbz {
            nz: false,
            sz: Sz::X,
            rt: rcx,
            target: done_nogap,
        });
        if gapped {
            self.sp_gap(AddOp::Sub, UNWINDLESS_SP_GAP);
        }
        // 2. Load DF (0 or 1) into w9; x16 = size - (df << (log2(size) + 1)) = ±size.
        self.emit(Inst::Ld {
            sz: MSz::B,
            rt: x9,
            rn: Reg::P(STATE),
            off: state::DF as i32,
            acq: false,
        });
        self.emit(Inst::MovWide {
            op: MovOp::Z,
            sz: Sz::X,
            rd: x17,
            imm16: size,
            hw: 0,
        });
        self.emit(Inst::Alu {
            op: AluOp::Sub,
            sz: Sz::X,
            rd: x16,
            rn: x17,
            rm: x9,
            shift: Shift::Lsl,
            amt: shift,
        });
        // 3. Bounded chunk counter in x17 (polls fuel/xpwl/doorbell every `chunk` iters).
        self.emit(Inst::MovWide {
            op: MovOp::Z,
            sz: Sz::X,
            rd: x17,
            imm16: chunk,
            hw: 0,
        });

        let emit_ld = |l: &mut Self, sz: MSz, rt: Reg, rn: Reg| {
            l.out.push(MInst::FaultPoint(fault_lbl));
            match ord {
                Ordering::Plain => l.emit(Inst::Ld {
                    sz,
                    rt,
                    rn,
                    off: 0,
                    acq: false,
                }),
                Ordering::TsoSplit => {
                    l.emit(Inst::Ld {
                        sz,
                        rt,
                        rn,
                        off: 0,
                        acq: false,
                    });
                    l.emit(Inst::Dmb(Barrier::IshLd));
                }
                _ if !l.feat.lrcpc2 => l.emit(Inst::LdAcq {
                    sz,
                    rt,
                    rn,
                    rcpc: l.feat.lrcpc,
                }),
                _ => l.emit(Inst::Ld {
                    sz,
                    rt,
                    rn,
                    off: 0,
                    acq: true,
                }),
            }
        };
        let emit_st = |l: &mut Self, sz: MSz, rt: Reg, rn: Reg| match ord {
            Ordering::Plain => {
                l.out.push(MInst::FaultPoint(fault_lbl));
                l.emit(Inst::St {
                    sz,
                    rt,
                    rn,
                    off: 0,
                    rel: false,
                });
            }
            Ordering::TsoSplit => {
                l.emit(Inst::Dmb(Barrier::IshSt));
                l.out.push(MInst::FaultPoint(fault_lbl));
                l.emit(Inst::St {
                    sz,
                    rt,
                    rn,
                    off: 0,
                    rel: false,
                });
            }
            _ if !l.feat.lrcpc2 => {
                l.out.push(MInst::FaultPoint(fault_lbl));
                l.emit(Inst::StRel { sz, rt, rn });
            }
            _ => {
                l.out.push(MInst::FaultPoint(fault_lbl));
                l.emit(Inst::St {
                    sz,
                    rt,
                    rn,
                    off: 0,
                    rel: true,
                });
            }
        };

        // 4. Bulk tiers (`DF == 0`): 64-byte then 16-byte NEON chunks — both aligned
        //    (zero per-iteration page checks) and unaligned (overlap + 4 KiB page-safe
        //    checks with a 16-byte scalar bridge across page boundaries). Works even
        //    for `TsoSplit` because `ldr q`/`str q` never alignment-fault.
        //    `w9` still holds DF here.
        let eight_lbl = self.label();
        let bulk = true;
        // TSO needs LRCPC2's `ldapur`/`stlur`; `Plain` uses plain `ldr x`/`str x`.
        let eight = ord != Ordering::TsoSplit
            && ty == Ty::I8
            && (self.feat.lrcpc2 || ord == Ordering::Plain);
        // Where the bulk tiers hand over: the 8-byte loop or the element loop.
        let scalar_lbl = if eight { eight_lbl } else { loop_lbl };
        // Bracket the bulk tiers with full barriers unless the accesses are `Plain`.
        let fence = ord != Ordering::Plain;
        if bulk {
            let e64 = 64 / size;
            let e16 = 16 / size;
            let k64 = e64.trailing_zeros() as u8;
            let k16 = e16.trailing_zeros() as u8;
            let x11 = Reg::P(PReg::x(11));
            let try16 = self.label();
            let loop64 = self.label();
            let mid16 = self.label();
            let loop16 = self.label();
            let unaligned_entry = self.label();
            let unaligned_reenter = self.label();
            let unaligned_try16 = self.label();
            let unaligned_loop64 = self.label();
            let unaligned_mid16 = self.label();
            let unaligned_loop16 = self.label();
            let unaligned_bridge = self.label();
            let unaligned_bridge_loop = self.label();
            let exhaust = self.label();
            let tail = self.label();
            let v28 = Reg::P(PReg::v(28));
            // `x9 = rcx >> k` (nonzero iff RCX holds at least `1 << k` elements).
            let rcx_shr = |l: &mut Self, k: u8| {
                l.emit(Inst::Bitfield {
                    op: BfOp::Ubfm,
                    sz: Sz::X,
                    rd: x9,
                    rn: rcx,
                    immr: k,
                    imms: 63,
                });
            };
            let add_imm = |l: &mut Self, op: AddOp, r: Reg, imm12: u16| {
                l.emit(Inst::AddImm {
                    op,
                    sz: Sz::X,
                    rd: r,
                    rn: r,
                    imm12,
                    lsl12: false,
                });
            };
            let cbz = |l: &mut Self, nz: bool, rt: Reg, target: Label| {
                l.emit(Inst::Cbz {
                    nz,
                    sz: Sz::X,
                    rt,
                    target,
                });
            };
            // Check 4 KiB page safety for a chunk of `chunk_bytes` (64 or 16) at `rdi`
            // (and `rsi` for `Movs`): jumps to `fail` if any byte crosses a 4 KiB boundary.
            // Leaves NZCV untouched.
            let check_page_safe = |l: &mut Self, chunk_bytes: u16, fail: Label| {
                let extra = chunk_bytes - 1;
                l.emit(Inst::LogImm {
                    op: LogOp::And,
                    sz: Sz::X,
                    rd: x9,
                    rn: rdi,
                    imm: 4095,
                });
                l.emit(Inst::AddImm {
                    op: AddOp::Add,
                    sz: Sz::X,
                    rd: x9,
                    rn: x9,
                    imm12: extra,
                    lsl12: false,
                });
                if op == RepStringOp::Movs {
                    l.emit(Inst::LogImm {
                        op: LogOp::And,
                        sz: Sz::X,
                        rd: x10,
                        rn: rsi,
                        imm: 4095,
                    });
                    l.emit(Inst::AddImm {
                        op: AddOp::Add,
                        sz: Sz::X,
                        rd: x10,
                        rn: x10,
                        imm12: extra,
                        lsl12: false,
                    });
                    l.emit(Inst::Alu {
                        op: AluOp::Orr,
                        sz: Sz::X,
                        rd: x9,
                        rn: x9,
                        rm: x10,
                        shift: Shift::Lsl,
                        amt: 0,
                    });
                }
                l.emit(Inst::LogImm {
                    op: LogOp::And,
                    sz: Sz::X,
                    rd: x9,
                    rn: x9,
                    imm: 4096,
                });
                cbz(l, true, x9, fail);
            };
            // DF != 0 -> element loop.
            self.emit(Inst::Cbz {
                nz: true,
                sz: Sz::W,
                rt: x9,
                target: loop_lbl,
            });
            // x10 = rsi | rdi (movs) or rdi (stos): the pointers that must be aligned.
            let align_src = if op == RepStringOp::Movs {
                self.emit(Inst::Alu {
                    op: AluOp::Orr,
                    sz: Sz::X,
                    rd: x10,
                    rn: rsi,
                    rm: rdi,
                    shift: Shift::Lsl,
                    amt: 0,
                });
                x10
            } else {
                rdi
            };
            for (mask, target) in [(15u64, unaligned_entry), (63, try16)] {
                self.emit(Inst::LogImm {
                    op: LogOp::And,
                    sz: Sz::X,
                    rd: x9,
                    rn: align_src,
                    imm: mask,
                });
                cbz(self, true, x9, target);
            }
            // 64-byte aligned tier: needs RCX >= 64 / size.
            rcx_shr(self, k64);
            cbz(self, false, x9, try16);
            if fence {
                // `REP STOS` performs stores only: `dmb ishst` orders all prior stores
                // ahead of the plain NEON stores (prior acquire loads already ordered).
                self.emit(Inst::Dmb(if op == RepStringOp::Stos {
                    Barrier::IshSt
                } else {
                    Barrier::Ish
                }));
            }
            if op == RepStringOp::Stos {
                self.emit(Inst::DupGpr {
                    esz: size.trailing_zeros() as u8,
                    rd: v28,
                    rn: rax,
                });
            }
            // Branchless, flag-free `x11 = min(rcx >> k64, x17)`; charge `x17` up front.
            // (If any load/store faults, `fault_lbl` never inspects `x11`/`x17`.)
            self.emit(Inst::Alu {
                op: AluOp::Sub,
                sz: Sz::X,
                rd: x11,
                rn: x9,
                rm: x17,
                shift: Shift::Lsl,
                amt: 0,
            });
            self.emit(Inst::Alu {
                op: AluOp::And,
                sz: Sz::X,
                rd: x11,
                rn: x11,
                rm: x11,
                shift: Shift::Asr,
                amt: 63,
            });
            self.emit(Inst::Alu {
                op: AluOp::Add,
                sz: Sz::X,
                rd: x11,
                rn: x17,
                rm: x11,
                shift: Shift::Lsl,
                amt: 0,
            });
            self.emit(Inst::Alu {
                op: AluOp::Sub,
                sz: Sz::X,
                rd: x17,
                rn: x17,
                rm: x11,
                shift: Shift::Lsl,
                amt: 0,
            });
            self.out.push(MInst::Label(loop64));
            let q = |i: u8| Reg::P(PReg::v(28 + i));
            match op {
                RepStringOp::Movs => {
                    self.out.push(MInst::FaultPoint(fault_lbl));
                    self.emit(Inst::LdpQ {
                        rt: q(0),
                        rt2: q(1),
                        rn: rsi,
                        off: 0,
                    });
                    self.out.push(MInst::FaultPoint(fault_lbl));
                    self.emit(Inst::LdpQ {
                        rt: q(2),
                        rt2: q(3),
                        rn: rsi,
                        off: 32,
                    });
                    self.out.push(MInst::FaultPoint(fault_lbl));
                    self.emit(Inst::StpQ {
                        rt: q(0),
                        rt2: q(1),
                        rn: rdi,
                        off: 0,
                    });
                    self.out.push(MInst::FaultPoint(fault_lbl));
                    self.emit(Inst::StpQ {
                        rt: q(2),
                        rt2: q(3),
                        rn: rdi,
                        off: 32,
                    });
                    add_imm(self, AddOp::Add, rsi, 64);
                }
                RepStringOp::Stos => {
                    self.out.push(MInst::FaultPoint(fault_lbl));
                    self.emit(Inst::StpQ {
                        rt: v28,
                        rt2: v28,
                        rn: rdi,
                        off: 0,
                    });
                    self.out.push(MInst::FaultPoint(fault_lbl));
                    self.emit(Inst::StpQ {
                        rt: v28,
                        rt2: v28,
                        rn: rdi,
                        off: 32,
                    });
                }
                RepStringOp::Cmps { .. } | RepStringOp::Scas { .. } => unreachable!(),
            }
            add_imm(self, AddOp::Add, rdi, 64);
            add_imm(self, AddOp::Sub, rcx, e64);
            add_imm(self, AddOp::Sub, x11, 1);
            cbz(self, true, x11, loop64);
            cbz(self, false, x17, exhaust);
            // 64-byte tier done (inside the barriers): 16-byte tier for what is left.
            self.out.push(MInst::Label(mid16));
            rcx_shr(self, k16);
            cbz(self, false, x9, tail);
            self.emit(Inst::B(loop16));
            // 16-byte aligned tier entry (pointers are 16-byte aligned, 64-byte tier skipped).
            self.out.push(MInst::Label(try16));
            rcx_shr(self, k16);
            cbz(self, false, x9, scalar_lbl);
            if fence {
                // `REP STOS` performs stores only: `dmb ishst` orders all prior stores
                // ahead of the plain NEON stores (prior acquire loads already ordered).
                self.emit(Inst::Dmb(if op == RepStringOp::Stos {
                    Barrier::IshSt
                } else {
                    Barrier::Ish
                }));
            }
            if op == RepStringOp::Stos {
                self.emit(Inst::DupGpr {
                    esz: size.trailing_zeros() as u8,
                    rd: v28,
                    rn: rax,
                });
            }
            self.out.push(MInst::Label(loop16));
            if op == RepStringOp::Movs {
                self.out.push(MInst::FaultPoint(fault_lbl));
                self.emit(Inst::LdQ {
                    rt: v28,
                    rn: rsi,
                    off: 0,
                });
            }
            self.out.push(MInst::FaultPoint(fault_lbl));
            self.emit(Inst::StQ {
                rt: v28,
                rn: rdi,
                off: 0,
            });
            if op == RepStringOp::Movs {
                add_imm(self, AddOp::Add, rsi, 16);
            }
            add_imm(self, AddOp::Add, rdi, 16);
            add_imm(self, AddOp::Sub, rcx, e16);
            rcx_shr(self, k16);
            cbz(self, false, x9, tail);
            add_imm(self, AddOp::Sub, x17, 1);
            cbz(self, true, x17, loop16);
            self.emit(Inst::B(exhaust));

            // Unaligned page-safe NEON tiers (`DF == 0`, `(rsi | rdi) & 15 != 0`).
            // Exact I3: every 64B/16B access is verified to sit inside a single 4 KiB page;
            // at page boundaries a 16-byte scalar bridge crosses safely then re-enters NEON.
            self.out.push(MInst::Label(unaligned_entry));
            rcx_shr(self, k16);
            cbz(self, false, x9, scalar_lbl);
            if op == RepStringOp::Movs {
                // Reject forward overlap `0 <= rdi - rsi < 16` (unsigned) without touching NZCV.
                self.emit(Inst::Alu {
                    op: AluOp::Sub,
                    sz: Sz::X,
                    rd: x10,
                    rn: rdi,
                    rm: rsi,
                    shift: Shift::Lsl,
                    amt: 0,
                });
                self.emit(Inst::Bitfield {
                    op: BfOp::Ubfm,
                    sz: Sz::X,
                    rd: x9,
                    rn: x10,
                    immr: 4,
                    imms: 63,
                });
                cbz(self, false, x9, scalar_lbl);
            } else {
                self.emit(Inst::DupGpr {
                    esz: size.trailing_zeros() as u8,
                    rd: v28,
                    rn: rax,
                });
            }
            self.out.push(MInst::Label(unaligned_reenter));
            // Check 64B eligibility: RCX >= e64, (Movs: rdi - rsi >= 64), and 4 KiB page-safe.
            rcx_shr(self, k64);
            cbz(self, false, x9, unaligned_try16);
            if op == RepStringOp::Movs {
                self.emit(Inst::Alu {
                    op: AluOp::Sub,
                    sz: Sz::X,
                    rd: x10,
                    rn: rdi,
                    rm: rsi,
                    shift: Shift::Lsl,
                    amt: 0,
                });
                self.emit(Inst::Bitfield {
                    op: BfOp::Ubfm,
                    sz: Sz::X,
                    rd: x9,
                    rn: x10,
                    immr: 6,
                    imms: 63,
                });
                cbz(self, false, x9, unaligned_try16);
            }
            // Precompute exact flag-free burst count `x11 = min(page_safe_64(rdi[,rsi]), rcx >> k64, x17)`:
            // every iteration in the burst stays strictly inside the current 4 KiB page(s)
            // with zero per-iteration page-boundary checks.
            let emit_min = |l: &mut Self, dst: Reg, a: Reg, b: Reg, tmp: Reg| {
                // `dst = min(a, b)` for small non-negative signed values without clobbering NZCV.
                l.emit(Inst::Alu {
                    op: AluOp::Sub,
                    sz: Sz::X,
                    rd: tmp,
                    rn: a,
                    rm: b,
                    shift: Shift::Lsl,
                    amt: 0,
                });
                l.emit(Inst::Alu {
                    op: AluOp::And,
                    sz: Sz::X,
                    rd: tmp,
                    rn: tmp,
                    rm: tmp,
                    shift: Shift::Asr,
                    amt: 63,
                });
                l.emit(Inst::Alu {
                    op: AluOp::Add,
                    sz: Sz::X,
                    rd: dst,
                    rn: b,
                    rm: tmp,
                    shift: Shift::Lsl,
                    amt: 0,
                });
            };
            // x11 = (4096 - (rdi & 4095)) >> 6
            self.emit(Inst::LogImm {
                op: LogOp::And,
                sz: Sz::X,
                rd: x10,
                rn: rdi,
                imm: 4095,
            });
            self.emit(Inst::MovWide {
                op: MovOp::Z,
                sz: Sz::X,
                rd: x11,
                imm16: 4096,
                hw: 0,
            });
            self.emit(Inst::Alu {
                op: AluOp::Sub,
                sz: Sz::X,
                rd: x11,
                rn: x11,
                rm: x10,
                shift: Shift::Lsl,
                amt: 0,
            });
            self.emit(Inst::Bitfield {
                op: BfOp::Ubfm,
                sz: Sz::X,
                rd: x11,
                rn: x11,
                immr: 6,
                imms: 63,
            });
            if op == RepStringOp::Movs {
                // x10 = (4096 - (rsi & 4095)) >> 6; x11 = min(x11, x10)
                self.emit(Inst::LogImm {
                    op: LogOp::And,
                    sz: Sz::X,
                    rd: x9,
                    rn: rsi,
                    imm: 4095,
                });
                self.emit(Inst::MovWide {
                    op: MovOp::Z,
                    sz: Sz::X,
                    rd: x10,
                    imm16: 4096,
                    hw: 0,
                });
                self.emit(Inst::Alu {
                    op: AluOp::Sub,
                    sz: Sz::X,
                    rd: x10,
                    rn: x10,
                    rm: x9,
                    shift: Shift::Lsl,
                    amt: 0,
                });
                self.emit(Inst::Bitfield {
                    op: BfOp::Ubfm,
                    sz: Sz::X,
                    rd: x10,
                    rn: x10,
                    immr: 6,
                    imms: 63,
                });
                emit_min(self, x11, x11, x10, x9);
            }
            cbz(self, false, x11, unaligned_try16);
            rcx_shr(self, k64);
            emit_min(self, x11, x11, x9, x10);
            emit_min(self, x11, x11, x17, x10);
            self.emit(Inst::Alu {
                op: AluOp::Sub,
                sz: Sz::X,
                rd: x17,
                rn: x17,
                rm: x11,
                shift: Shift::Lsl,
                amt: 0,
            });
            if fence {
                self.emit(Inst::Dmb(if op == RepStringOp::Stos {
                    Barrier::IshSt
                } else {
                    Barrier::Ish
                }));
            }
            self.out.push(MInst::Label(unaligned_loop64));
            match op {
                RepStringOp::Movs => {
                    self.out.push(MInst::FaultPoint(fault_lbl));
                    self.emit(Inst::LdpQ {
                        rt: q(0),
                        rt2: q(1),
                        rn: rsi,
                        off: 0,
                    });
                    self.out.push(MInst::FaultPoint(fault_lbl));
                    self.emit(Inst::LdpQ {
                        rt: q(2),
                        rt2: q(3),
                        rn: rsi,
                        off: 32,
                    });
                    self.out.push(MInst::FaultPoint(fault_lbl));
                    self.emit(Inst::StpQ {
                        rt: q(0),
                        rt2: q(1),
                        rn: rdi,
                        off: 0,
                    });
                    self.out.push(MInst::FaultPoint(fault_lbl));
                    self.emit(Inst::StpQ {
                        rt: q(2),
                        rt2: q(3),
                        rn: rdi,
                        off: 32,
                    });
                    add_imm(self, AddOp::Add, rsi, 64);
                }
                RepStringOp::Stos => {
                    self.out.push(MInst::FaultPoint(fault_lbl));
                    self.emit(Inst::StpQ {
                        rt: v28,
                        rt2: v28,
                        rn: rdi,
                        off: 0,
                    });
                    self.out.push(MInst::FaultPoint(fault_lbl));
                    self.emit(Inst::StpQ {
                        rt: v28,
                        rt2: v28,
                        rn: rdi,
                        off: 32,
                    });
                }
                RepStringOp::Cmps { .. } | RepStringOp::Scas { .. } => unreachable!(),
            }
            add_imm(self, AddOp::Add, rdi, 64);
            add_imm(self, AddOp::Sub, rcx, e64);
            add_imm(self, AddOp::Sub, x11, 1);
            cbz(self, true, x11, unaligned_loop64);
            cbz(self, false, x17, exhaust);
            // 64B unaligned done (inside fence): try 16B unaligned before crossing page or tail.
            self.out.push(MInst::Label(unaligned_mid16));
            rcx_shr(self, k16);
            cbz(self, false, x9, tail);
            check_page_safe(self, 16, unaligned_bridge);
            self.emit(Inst::B(unaligned_loop16));
            // 16B unaligned entry (outside fence).
            self.out.push(MInst::Label(unaligned_try16));
            rcx_shr(self, k16);
            cbz(self, false, x9, scalar_lbl);
            check_page_safe(self, 16, unaligned_bridge_loop);
            if fence {
                self.emit(Inst::Dmb(if op == RepStringOp::Stos {
                    Barrier::IshSt
                } else {
                    Barrier::Ish
                }));
            }
            self.out.push(MInst::Label(unaligned_loop16));
            if op == RepStringOp::Movs {
                self.out.push(MInst::FaultPoint(fault_lbl));
                self.emit(Inst::LdQ {
                    rt: v28,
                    rn: rsi,
                    off: 0,
                });
            }
            self.out.push(MInst::FaultPoint(fault_lbl));
            self.emit(Inst::StQ {
                rt: v28,
                rn: rdi,
                off: 0,
            });
            if op == RepStringOp::Movs {
                add_imm(self, AddOp::Add, rsi, 16);
            }
            add_imm(self, AddOp::Add, rdi, 16);
            add_imm(self, AddOp::Sub, rcx, e16);
            add_imm(self, AddOp::Sub, x17, 1);
            cbz(self, false, x17, exhaust);
            rcx_shr(self, k16);
            cbz(self, false, x9, tail);
            check_page_safe(self, 16, unaligned_bridge);
            self.emit(Inst::B(unaligned_loop16));
            // Page-boundary scalar bridge: close NEON fence, copy `e16` elements (16 bytes)
            // element-by-element so the page boundary is crossed with exact I3, then re-enter NEON.
            let exit_barrier = if op == RepStringOp::Stos {
                Barrier::IshSt
            } else {
                Barrier::Ish
            };
            self.out.push(MInst::Label(unaligned_bridge));
            if fence {
                self.emit(Inst::Dmb(exit_barrier));
            }
            self.out.push(MInst::Label(unaligned_bridge_loop));
            self.emit(Inst::MovWide {
                op: MovOp::Z,
                sz: Sz::X,
                rd: x11,
                imm16: e16,
                hw: 0,
            });
            let bridge_step = self.label();
            self.out.push(MInst::Label(bridge_step));
            match op {
                RepStringOp::Movs => {
                    emit_ld(self, sz, x9, rsi);
                    emit_st(self, sz, x9, rdi);
                    add_imm(self, AddOp::Add, rsi, size);
                }
                RepStringOp::Stos => {
                    emit_st(self, sz, rax, rdi);
                }
                RepStringOp::Cmps { .. } | RepStringOp::Scas { .. } => unreachable!(),
            }
            add_imm(self, AddOp::Add, rdi, size);
            add_imm(self, AddOp::Sub, rcx, 1);
            cbz(self, false, rcx, done);
            add_imm(self, AddOp::Sub, x11, 1);
            cbz(self, true, x11, bridge_step);
            add_imm(self, AddOp::Sub, x17, 1);
            cbz(self, false, x17, backedge);
            self.emit(Inst::B(unaligned_reenter));
            // Chunk budget spent with RCX >= one chunk: fence, poll fuel, back-edge.
            self.out.push(MInst::Label(exhaust));
            if fence {
                self.emit(Inst::Dmb(exit_barrier));
            }
            self.emit(Inst::B(backedge));
            // Fewer than 16 bytes left: fence, then finish with the scalar tiers.
            self.out.push(MInst::Label(tail));
            if fence {
                self.emit(Inst::Dmb(exit_barrier));
            }
            cbz(self, false, rcx, done);
        }

        // 4b. 8-byte aligned tier for `rep movsb` / `rep stosb` when DF == 0 (the bulk
        //    tiers branched away for DF == 1), pointers are 8B-aligned (so no 4 KiB page
        //    crossing, no 16B LSE2 crossing, and for movsb (rdi - rsi) is a multiple of 8
        //    so no forward partial overlap!), and RCX >= 8.
        if eight {
            let qloop = self.label();
            let tail_check = self.label();
            self.out.push(MInst::Label(eight_lbl));
            // Alignment check: `(rdi & 7) == 0` (stosb) or `((rsi | rdi) & 7) == 0` (movsb).
            let align_src = if op == RepStringOp::Movs {
                self.emit(Inst::Alu {
                    op: AluOp::Orr,
                    sz: Sz::X,
                    rd: x9,
                    rn: rsi,
                    rm: rdi,
                    shift: Shift::Lsl,
                    amt: 0,
                });
                x9
            } else {
                rdi
            };
            self.emit(Inst::LogImm {
                op: LogOp::And,
                sz: Sz::X,
                rd: x9,
                rn: align_src,
                imm: 7,
            });
            self.emit(Inst::Cbz {
                nz: true,
                sz: Sz::X,
                rt: x9,
                target: loop_lbl,
            });
            // RCX < 8 -> byte loop (`lsr x9, x0, #3; cbz x9, loop_lbl`).
            self.emit(Inst::Bitfield {
                op: BfOp::Ubfm,
                sz: Sz::X,
                rd: x9,
                rn: rcx,
                immr: 3,
                imms: 63,
            });
            self.emit(Inst::Cbz {
                nz: false,
                sz: Sz::X,
                rt: x9,
                target: loop_lbl,
            });
            if op == RepStringOp::Stos {
                // Replicate AL across all 8 bytes of x9.
                self.emit(Inst::LogImm {
                    op: LogOp::And,
                    sz: Sz::X,
                    rd: x9,
                    rn: rax,
                    imm: 0xff,
                });
                for s in [8u8, 16, 32] {
                    self.emit(Inst::Alu {
                        op: AluOp::Orr,
                        sz: Sz::X,
                        rd: x9,
                        rn: x9,
                        rm: x9,
                        shift: Shift::Lsl,
                        amt: s,
                    });
                }
            }
            self.out.push(MInst::Label(qloop));
            match op {
                RepStringOp::Movs => {
                    emit_ld(self, MSz::X, x9, rsi);
                    emit_st(self, MSz::X, x9, rdi);
                    self.emit(Inst::AddImm {
                        op: AddOp::Add,
                        sz: Sz::X,
                        rd: rsi,
                        rn: rsi,
                        imm12: 8,
                        lsl12: false,
                    });
                    self.emit(Inst::AddImm {
                        op: AddOp::Add,
                        sz: Sz::X,
                        rd: rdi,
                        rn: rdi,
                        imm12: 8,
                        lsl12: false,
                    });
                }
                RepStringOp::Stos => {
                    emit_st(self, MSz::X, x9, rdi);
                    self.emit(Inst::AddImm {
                        op: AddOp::Add,
                        sz: Sz::X,
                        rd: rdi,
                        rn: rdi,
                        imm12: 8,
                        lsl12: false,
                    });
                }
                RepStringOp::Cmps { .. } | RepStringOp::Scas { .. } => unreachable!(),
            }
            self.emit(Inst::AddImm {
                op: AddOp::Sub,
                sz: Sz::X,
                rd: rcx,
                rn: rcx,
                imm12: 8,
                lsl12: false,
            });
            self.emit(Inst::Bitfield {
                op: BfOp::Ubfm,
                sz: Sz::X,
                rd: x10,
                rn: rcx,
                immr: 3,
                imms: 63,
            });
            self.emit(Inst::Cbz {
                nz: false,
                sz: Sz::X,
                rt: x10,
                target: tail_check,
            });
            self.emit(Inst::AddImm {
                op: AddOp::Sub,
                sz: Sz::X,
                rd: x17,
                rn: x17,
                imm12: 1,
                lsl12: false,
            });
            self.emit(Inst::Cbz {
                nz: true,
                sz: Sz::X,
                rt: x17,
                target: qloop,
            });
            self.emit(Inst::B(backedge));
            self.out.push(MInst::Label(tail_check));
            self.emit(Inst::Cbz {
                nz: false,
                sz: Sz::X,
                rt: rcx,
                target: done,
            });
        }

        // 5. General element loop (all widths, DF=0/1, overlap, unaligned, tail bytes).
        self.out.push(MInst::Label(loop_lbl));
        match op {
            RepStringOp::Movs => {
                emit_ld(self, sz, x9, rsi);
                emit_st(self, sz, x9, rdi);
                self.emit(Inst::Alu {
                    op: AluOp::Add,
                    sz: Sz::X,
                    rd: rsi,
                    rn: rsi,
                    rm: x16,
                    shift: Shift::Lsl,
                    amt: 0,
                });
                self.emit(Inst::Alu {
                    op: AluOp::Add,
                    sz: Sz::X,
                    rd: rdi,
                    rn: rdi,
                    rm: x16,
                    shift: Shift::Lsl,
                    amt: 0,
                });
            }
            RepStringOp::Stos => {
                emit_st(self, sz, rax, rdi);
                self.emit(Inst::Alu {
                    op: AluOp::Add,
                    sz: Sz::X,
                    rd: rdi,
                    rn: rdi,
                    rm: x16,
                    shift: Shift::Lsl,
                    amt: 0,
                });
            }
            RepStringOp::Cmps { .. } | RepStringOp::Scas { .. } => unreachable!(),
        }
        self.emit(Inst::AddImm {
            op: AddOp::Sub,
            sz: Sz::X,
            rd: rcx,
            rn: rcx,
            imm12: 1,
            lsl12: false,
        });
        self.emit(Inst::Cbz {
            nz: false,
            sz: Sz::X,
            rt: rcx,
            target: done,
        });
        self.emit(Inst::AddImm {
            op: AddOp::Sub,
            sz: Sz::X,
            rd: x17,
            rn: x17,
            imm12: 1,
            lsl12: false,
        });
        self.emit(Inst::Cbz {
            nz: true,
            sz: Sz::X,
            rt: x17,
            target: loop_lbl,
        });

        // 6. Chunk exhausted with RCX > 0: poll fuel and back-edge to `pc`.
        self.out.push(MInst::Label(backedge));
        if gapped {
            self.sp_gap(AddOp::Add, UNWINDLESS_SP_GAP);
        }
        self.exit_tail(ExitKind::Direct {
            target: pc,
            backedge: true,
        })?;

        // 7. Completion (RCX == 0): direct exit to `next_ip`.
        self.out.push(MInst::Label(done));
        if gapped {
            self.sp_gap(AddOp::Add, UNWINDLESS_SP_GAP);
            self.out.push(MInst::Label(done_nogap));
        }
        self.exit_tail(ExitKind::Direct {
            target: next_ip,
            backedge: false,
        })?;

        // 8. Cold fault stub: every guest register (including live RCX/RSI/RDI) is home.
        self.out.push(MInst::FaultBegin);
        self.out.push(MInst::Label(fault_lbl));
        if gapped {
            self.sp_gap(AddOp::Add, UNWINDLESS_SP_GAP);
        }
        if fence {
            // A fault inside the bulk tiers skips their exit barrier.
            self.emit(Inst::Dmb(Barrier::Ish));
        }
        push_trap(&mut self.out, pc, Reason::Access);
        self.out.push(MInst::FaultEnd);
        Ok(())
    }

    /// Inline bounded `REPE`/`REPNE` `CMPSB`/`SCASB` with a 16-byte NEON bulk tier
    /// (`DF == 0`, 4 KiB page-safe with 1-byte page-crossing bridge, leaving >= 1 byte
    /// for the scalar tail so final flags are exact) and 100% `I3`-exact fault recovery
    /// on both byte 0 (entry flags untouched) and byte `k > 0` (byte `k - 1` flags).
    fn rep_string_cmp(
        &mut self,
        is_cmps: bool,
        repne: bool,
        ord: Ordering,
        pc: u64,
        next_ip: u64,
        gapped: bool,
    ) -> Result<(), Error> {
        let chunk: u16 = if self.fuel_poll { 256 } else { 4096 };
        let rax = Reg::P(HOMES[0]);
        let rcx = Reg::P(HOMES[1]);
        let rsi = Reg::P(HOMES[6]);
        let rdi = Reg::P(HOMES[7]);
        let x9 = Reg::P(PReg::x(9));
        let x10 = Reg::P(PReg::x(10));
        let x11 = Reg::P(PReg::x(11));
        let x12 = Reg::P(PReg::x(12));
        let x13 = Reg::P(PReg::x(13));
        let x14 = Reg::P(PReg::x(14));
        let x16 = Reg::P(SCRATCH0);
        let x17 = Reg::P(SCRATCH1);
        let v28 = Reg::P(PReg::v(28));
        let v29 = Reg::P(PReg::v(29));
        let v30 = Reg::P(PReg::v(30));

        let bulk_try = self.label();
        let bulk_loop = self.label();
        let bulk_mismatch = self.label();
        let bulk_yield = self.label();
        let bridge_one = self.label();
        let scalar_loop = self.label();
        let finish_flags_done = self.label();
        let finish_flags_yield = self.label();
        let backedge = self.label();
        let done = self.label();
        let done_nogap = if gapped { self.label() } else { done };
        let fault_lbl = self.label();
        let fault_iter0 = self.label();
        let fence = ord != Ordering::Plain;

        // 1. RCX == 0: no memory access, zero flags touched.
        self.emit(Inst::Cbz {
            nz: false,
            sz: Sz::X,
            rt: rcx,
            target: done_nogap,
        });
        if gapped {
            self.sp_gap(AddOp::Sub, UNWINDLESS_SP_GAP);
        }
        // Save entry RCX in x13 so `fault_lbl` distinguishes byte 0 from byte `k > 0`.
        self.emit(Inst::Alu {
            op: AluOp::Orr,
            sz: Sz::X,
            rd: x13,
            rn: ZR,
            rm: rcx,
            shift: Shift::Lsl,
            amt: 0,
        });
        // Load DF (0/1) -> w9; x16 = 1 - (df << 1) = ±1; x17 = chunk budget.
        self.emit(Inst::Ld {
            sz: MSz::B,
            rt: x9,
            rn: Reg::P(STATE),
            off: state::DF as i32,
            acq: false,
        });
        self.emit(Inst::MovWide {
            op: MovOp::Z,
            sz: Sz::X,
            rd: x17,
            imm16: 1,
            hw: 0,
        });
        self.emit(Inst::Alu {
            op: AluOp::Sub,
            sz: Sz::X,
            rd: x16,
            rn: x17,
            rm: x9,
            shift: Shift::Lsl,
            amt: 1,
        });
        self.emit(Inst::MovWide {
            op: MovOp::Z,
            sz: Sz::X,
            rd: x17,
            imm16: chunk,
            hw: 0,
        });
        // DF != 0 -> scalar loop.
        self.emit(Inst::Cbz {
            nz: true,
            sz: Sz::W,
            rt: x9,
            target: scalar_loop,
        });

        // Helper: flag-free unsigned min(a, b) into `dst` using `tmp` (`a, b <= 2^62`).
        let emit_min_flagfree = |l: &mut Self, dst: Reg, a: Reg, b: Reg, tmp: Reg| {
            l.emit(Inst::Alu {
                op: AluOp::Sub,
                sz: Sz::X,
                rd: tmp,
                rn: a,
                rm: b,
                shift: Shift::Lsl,
                amt: 0,
            });
            l.emit(Inst::Alu {
                op: AluOp::And,
                sz: Sz::X,
                rd: tmp,
                rn: tmp,
                rm: tmp,
                shift: Shift::Asr,
                amt: 63,
            });
            l.emit(Inst::Alu {
                op: AluOp::Add,
                sz: Sz::X,
                rd: dst,
                rn: b,
                rm: tmp,
                shift: Shift::Lsl,
                amt: 0,
            });
        };
        let emit_ld_byte = |l: &mut Self, rt: Reg, rn: Reg| {
            l.out.push(MInst::FaultPoint(fault_lbl));
            match ord {
                Ordering::Plain => l.emit(Inst::Ld {
                    sz: MSz::B,
                    rt,
                    rn,
                    off: 0,
                    acq: false,
                }),
                Ordering::TsoSplit => {
                    l.emit(Inst::Ld {
                        sz: MSz::B,
                        rt,
                        rn,
                        off: 0,
                        acq: false,
                    });
                    l.emit(Inst::Dmb(Barrier::IshLd));
                }
                _ if !l.feat.lrcpc2 => l.emit(Inst::LdAcq {
                    sz: MSz::B,
                    rt,
                    rn,
                    rcpc: l.feat.lrcpc,
                }),
                _ => l.emit(Inst::Ld {
                    sz: MSz::B,
                    rt,
                    rn,
                    off: 0,
                    acq: true,
                }),
            }
        };
        let emit_sub8_flags = |l: &mut Self, wa: Reg, wb: Reg| {
            l.emit(Inst::Alu {
                op: AluOp::Sub,
                sz: Sz::W,
                rd: x11,
                rn: wa,
                rm: wb,
                shift: Shift::Lsl,
                amt: 0,
            });
            l.emit(Inst::St {
                sz: MSz::B,
                rt: x11,
                rn: Reg::P(STATE),
                off: state::PF as i32,
                rel: false,
            });
            l.emit(Inst::Alu {
                op: AluOp::Eor,
                sz: Sz::W,
                rd: x12,
                rn: wa,
                rm: wb,
                shift: Shift::Lsl,
                amt: 0,
            });
            l.emit(Inst::Alu {
                op: AluOp::Eor,
                sz: Sz::W,
                rd: x12,
                rn: x12,
                rm: x11,
                shift: Shift::Lsl,
                amt: 0,
            });
            l.emit(Inst::St {
                sz: MSz::B,
                rt: x12,
                rn: Reg::P(STATE),
                off: state::AF as i32,
                rel: false,
            });
            l.emit(Inst::Bitfield {
                op: BfOp::Ubfm,
                sz: Sz::W,
                rd: x11,
                rn: wa,
                immr: 8,
                imms: 7,
            });
            l.emit(Inst::Alu {
                op: AluOp::Subs,
                sz: Sz::W,
                rd: ZR,
                rn: x11,
                rm: wb,
                shift: Shift::Lsl,
                amt: 24,
            });
            l.emit(Inst::Cfinv);
        };

        // 2. Bulk 16B NEON tier (`DF == 0`, leaves >= 1 byte for scalar tail).
        if !is_cmps {
            self.emit(Inst::DupGpr {
                esz: 0,
                rd: v28,
                rn: rax,
            });
        }
        self.out.push(MInst::Label(bulk_try));
        // `x9 = (rcx - 1) >> 4`: max 16B chunks keeping `rcx >= 1` for scalar tail.
        self.emit(Inst::AddImm {
            op: AddOp::Sub,
            sz: Sz::X,
            rd: x9,
            rn: rcx,
            imm12: 1,
            lsl12: false,
        });
        self.emit(Inst::Bitfield {
            op: BfOp::Ubfm,
            sz: Sz::X,
            rd: x9,
            rn: x9,
            immr: 4,
            imms: 63,
        });
        self.emit(Inst::Cbz {
            nz: false,
            sz: Sz::X,
            rt: x9,
            target: scalar_loop,
        });
        // `x10 = (4096 - (rdi & 4095)) >> 4`: safe 16B chunks in `rdi`'s current 4 KiB page.
        self.emit(Inst::LogImm {
            op: LogOp::And,
            sz: Sz::X,
            rd: x10,
            rn: rdi,
            imm: 4095,
        });
        self.emit(Inst::MovWide {
            op: MovOp::Z,
            sz: Sz::X,
            rd: x14,
            imm16: 4096,
            hw: 0,
        });
        self.emit(Inst::Alu {
            op: AluOp::Sub,
            sz: Sz::X,
            rd: x10,
            rn: x14,
            rm: x10,
            shift: Shift::Lsl,
            amt: 0,
        });
        self.emit(Inst::Bitfield {
            op: BfOp::Ubfm,
            sz: Sz::X,
            rd: x10,
            rn: x10,
            immr: 4,
            imms: 63,
        });
        if is_cmps {
            self.emit(Inst::LogImm {
                op: LogOp::And,
                sz: Sz::X,
                rd: x12,
                rn: rsi,
                imm: 4095,
            });
            self.emit(Inst::Alu {
                op: AluOp::Sub,
                sz: Sz::X,
                rd: x12,
                rn: x14,
                rm: x12,
                shift: Shift::Lsl,
                amt: 0,
            });
            self.emit(Inst::Bitfield {
                op: BfOp::Ubfm,
                sz: Sz::X,
                rd: x12,
                rn: x12,
                immr: 4,
                imms: 63,
            });
            emit_min_flagfree(self, x10, x10, x12, x11);
        }
        // Page boundary within 16B -> bridge 1 scalar byte, then re-enter bulk!
        self.emit(Inst::Cbz {
            nz: false,
            sz: Sz::X,
            rt: x10,
            target: bridge_one,
        });
        // `x11 = min(min(x9, x10), x17)` (clamped to chunk budget; `x9` fits <= 2^60, `x10 <= 256`).
        emit_min_flagfree(self, x11, x9, x10, x12);
        emit_min_flagfree(self, x11, x11, x17, x12);
        self.emit(Inst::Alu {
            op: AluOp::Sub,
            sz: Sz::X,
            rd: x17,
            rn: x17,
            rm: x11,
            shift: Shift::Lsl,
            amt: 0,
        });
        if fence {
            // Entry requires full `dmb ish` so prior `LOCK` RMWs (`swpal`/`casal`,
            // which emit no trailing `dmb ish`) are ordered before plain `ldr q` loads.
            self.emit(Inst::Dmb(Barrier::Ish));
        }
        self.out.push(MInst::Label(bulk_loop));
        if is_cmps {
            self.out.push(MInst::FaultPoint(fault_lbl));
            self.emit(Inst::LdQ {
                rt: v28,
                rn: rsi,
                off: 0,
            });
        }
        self.out.push(MInst::FaultPoint(fault_lbl));
        self.emit(Inst::LdQ {
            rt: v29,
            rn: rdi,
            off: 0,
        });
        self.emit(Inst::V3 {
            op: V3Op::Cmeq,
            esz: 0,
            rd: v30,
            rn: v28,
            rm: v29,
        });
        self.emit(Inst::V2 {
            op: if repne { V2Op::Umaxv } else { V2Op::Uminv },
            esz: 0,
            q: true,
            rd: v30,
            rn: v30,
        });
        self.emit(Inst::FmovFromV {
            sz: Sz::W,
            rd: x9,
            rn: v30,
        });
        self.emit(Inst::Cbz {
            nz: repne,
            sz: Sz::W,
            rt: x9,
            target: bulk_mismatch,
        });
        if is_cmps {
            self.emit(Inst::AddImm {
                op: AddOp::Add,
                sz: Sz::X,
                rd: rsi,
                rn: rsi,
                imm12: 16,
                lsl12: false,
            });
        }
        self.emit(Inst::AddImm {
            op: AddOp::Add,
            sz: Sz::X,
            rd: rdi,
            rn: rdi,
            imm12: 16,
            lsl12: false,
        });
        self.emit(Inst::AddImm {
            op: AddOp::Sub,
            sz: Sz::X,
            rd: rcx,
            rn: rcx,
            imm12: 16,
            lsl12: false,
        });
        self.emit(Inst::AddImm {
            op: AddOp::Sub,
            sz: Sz::X,
            rd: x11,
            rn: x11,
            imm12: 1,
            lsl12: false,
        });
        self.emit(Inst::Cbz {
            nz: true,
            sz: Sz::X,
            rt: x11,
            target: bulk_loop,
        });
        if fence {
            self.emit(Inst::Dmb(Barrier::IshLd));
        }
        self.emit(Inst::Cbz {
            nz: false,
            sz: Sz::X,
            rt: x17,
            target: bulk_yield,
        });
        self.emit(Inst::B(bulk_try));

        // 2b. Single-byte page-crossing bridge (`DF == 0`, `rcx >= 17`, `x17 > 0`).
        self.out.push(MInst::Label(bridge_one));
        if is_cmps {
            emit_ld_byte(self, x9, rsi);
        } else {
            self.emit(Inst::Bitfield {
                op: BfOp::Ubfm,
                sz: Sz::W,
                rd: x9,
                rn: rax,
                immr: 0,
                imms: 7,
            });
        }
        emit_ld_byte(self, x10, rdi);
        if is_cmps {
            self.emit(Inst::AddImm {
                op: AddOp::Add,
                sz: Sz::X,
                rd: rsi,
                rn: rsi,
                imm12: 1,
                lsl12: false,
            });
        }
        self.emit(Inst::AddImm {
            op: AddOp::Add,
            sz: Sz::X,
            rd: rdi,
            rn: rdi,
            imm12: 1,
            lsl12: false,
        });
        self.emit(Inst::AddImm {
            op: AddOp::Sub,
            sz: Sz::X,
            rd: rcx,
            rn: rcx,
            imm12: 1,
            lsl12: false,
        });
        self.emit(Inst::Alu {
            op: AluOp::Eor,
            sz: Sz::W,
            rd: x11,
            rn: x9,
            rm: x10,
            shift: Shift::Lsl,
            amt: 0,
        });
        self.emit(Inst::Cbz {
            nz: !repne,
            sz: Sz::W,
            rt: x11,
            target: finish_flags_done,
        });
        self.emit(Inst::AddImm {
            op: AddOp::Sub,
            sz: Sz::X,
            rd: x17,
            rn: x17,
            imm12: 1,
            lsl12: false,
        });
        self.emit(Inst::Cbz {
            nz: false,
            sz: Sz::X,
            rt: x17,
            target: finish_flags_yield,
        });
        self.emit(Inst::B(bulk_try));

        // 2c. Bulk chunk exhausted (`x17 == 0`, `rcx >= 1`): set last-byte flags and yield.
        self.out.push(MInst::Label(bulk_yield));
        if !repne {
            // Every bulk byte matched: exact flags of `x - x` (`ZF=1, PF=even(0), AF=0`).
            self.emit(Inst::MovWide {
                op: MovOp::Z,
                sz: Sz::X,
                rd: x11,
                imm16: 0x4000,
                hw: 1,
            });
            self.emit(Inst::MsrNzcv { rn: x11 });
            self.emit(Inst::St {
                sz: MSz::B,
                rt: ZR,
                rn: Reg::P(STATE),
                off: state::PF as i32,
                rel: false,
            });
            self.emit(Inst::St {
                sz: MSz::B,
                rt: ZR,
                rn: Reg::P(STATE),
                off: state::AF as i32,
                rel: false,
            });
            self.emit(Inst::B(backedge));
        } else {
            if is_cmps {
                self.emit(Inst::Ld {
                    sz: MSz::B,
                    rt: x9,
                    rn: rsi,
                    off: -1,
                    acq: false,
                });
            } else {
                self.emit(Inst::Bitfield {
                    op: BfOp::Ubfm,
                    sz: Sz::W,
                    rd: x9,
                    rn: rax,
                    immr: 0,
                    imms: 7,
                });
            }
            self.emit(Inst::Ld {
                sz: MSz::B,
                rt: x10,
                rn: rdi,
                off: -1,
                acq: false,
            });
            self.emit(Inst::B(finish_flags_yield));
        }

        // 2d. Mismatch (or match for REPNE) inside the current 16B vector: finish in scalar loop.
        self.out.push(MInst::Label(bulk_mismatch));
        if fence {
            self.emit(Inst::Dmb(Barrier::IshLd));
        }
        // Guarantee at least 16 scalar iterations so the mismatch in this 16B completes without yield.
        self.emit(Inst::AddImm {
            op: AddOp::Add,
            sz: Sz::X,
            rd: x17,
            rn: x17,
            imm12: 16,
            lsl12: false,
        });

        // 3. Scalar byte loop (handles `< 17` tail, mismatch inside 16B, and `DF == 1`).
        self.out.push(MInst::Label(scalar_loop));
        if is_cmps {
            emit_ld_byte(self, x9, rsi);
        } else {
            self.emit(Inst::Bitfield {
                op: BfOp::Ubfm,
                sz: Sz::W,
                rd: x9,
                rn: rax,
                immr: 0,
                imms: 7,
            });
        }
        emit_ld_byte(self, x10, rdi);
        if is_cmps {
            self.emit(Inst::Alu {
                op: AluOp::Add,
                sz: Sz::X,
                rd: rsi,
                rn: rsi,
                rm: x16,
                shift: Shift::Lsl,
                amt: 0,
            });
        }
        self.emit(Inst::Alu {
            op: AluOp::Add,
            sz: Sz::X,
            rd: rdi,
            rn: rdi,
            rm: x16,
            shift: Shift::Lsl,
            amt: 0,
        });
        self.emit(Inst::AddImm {
            op: AddOp::Sub,
            sz: Sz::X,
            rd: rcx,
            rn: rcx,
            imm12: 1,
            lsl12: false,
        });
        self.emit(Inst::Alu {
            op: AluOp::Eor,
            sz: Sz::W,
            rd: x11,
            rn: x9,
            rm: x10,
            shift: Shift::Lsl,
            amt: 0,
        });
        self.emit(Inst::Cbz {
            nz: !repne,
            sz: Sz::W,
            rt: x11,
            target: finish_flags_done,
        });
        self.emit(Inst::Cbz {
            nz: false,
            sz: Sz::X,
            rt: rcx,
            target: finish_flags_done,
        });
        self.emit(Inst::AddImm {
            op: AddOp::Sub,
            sz: Sz::X,
            rd: x17,
            rn: x17,
            imm12: 1,
            lsl12: false,
        });
        self.emit(Inst::Cbz {
            nz: true,
            sz: Sz::X,
            rt: x17,
            target: scalar_loop,
        });

        // 4. Write exact 8-bit `SUB w9, w10` flags for yield or completion.
        self.out.push(MInst::Label(finish_flags_yield));
        emit_sub8_flags(self, x9, x10);
        self.out.push(MInst::Label(backedge));
        if gapped {
            self.sp_gap(AddOp::Add, UNWINDLESS_SP_GAP);
        }
        self.exit_tail(ExitKind::Direct {
            target: pc,
            backedge: true,
        })?;

        self.out.push(MInst::Label(finish_flags_done));
        emit_sub8_flags(self, x9, x10);
        self.out.push(MInst::Label(done));
        if gapped {
            self.sp_gap(AddOp::Add, UNWINDLESS_SP_GAP);
            self.out.push(MInst::Label(done_nogap));
        }
        self.exit_tail(ExitKind::Direct {
            target: next_ip,
            backedge: false,
        })?;

        // 5. Cold `I3`-exact fault stub: byte 0 keeps entry flags untouched; byte `k > 0`
        //    sets exact flags from byte `k - 1` before trapping with `Reason::Access`.
        self.out.push(MInst::FaultBegin);
        self.out.push(MInst::Label(fault_lbl));
        if gapped {
            self.sp_gap(AddOp::Add, UNWINDLESS_SP_GAP);
        }
        if fence {
            self.emit(Inst::Dmb(Barrier::IshLd));
        }
        self.emit(Inst::Alu {
            op: AluOp::Eor,
            sz: Sz::X,
            rd: x11,
            rn: rcx,
            rm: x13,
            shift: Shift::Lsl,
            amt: 0,
        });
        self.emit(Inst::Cbz {
            nz: false,
            sz: Sz::X,
            rt: x11,
            target: fault_iter0,
        });
        if !repne {
            self.emit(Inst::MovWide {
                op: MovOp::Z,
                sz: Sz::X,
                rd: x11,
                imm16: 0x4000,
                hw: 1,
            });
            self.emit(Inst::MsrNzcv { rn: x11 });
            self.emit(Inst::St {
                sz: MSz::B,
                rt: ZR,
                rn: Reg::P(STATE),
                off: state::PF as i32,
                rel: false,
            });
            self.emit(Inst::St {
                sz: MSz::B,
                rt: ZR,
                rn: Reg::P(STATE),
                off: state::AF as i32,
                rel: false,
            });
        } else {
            if is_cmps {
                self.emit(Inst::Alu {
                    op: AluOp::Sub,
                    sz: Sz::X,
                    rd: x11,
                    rn: rsi,
                    rm: x16,
                    shift: Shift::Lsl,
                    amt: 0,
                });
                self.emit(Inst::Ld {
                    sz: MSz::B,
                    rt: x9,
                    rn: x11,
                    off: 0,
                    acq: false,
                });
            } else {
                self.emit(Inst::Bitfield {
                    op: BfOp::Ubfm,
                    sz: Sz::W,
                    rd: x9,
                    rn: rax,
                    immr: 0,
                    imms: 7,
                });
            }
            self.emit(Inst::Alu {
                op: AluOp::Sub,
                sz: Sz::X,
                rd: x11,
                rn: rdi,
                rm: x16,
                shift: Shift::Lsl,
                amt: 0,
            });
            self.emit(Inst::Ld {
                sz: MSz::B,
                rt: x10,
                rn: x11,
                off: 0,
                acq: false,
            });
            emit_sub8_flags(self, x9, x10);
        }
        self.out.push(MInst::Label(fault_iter0));
        push_trap(&mut self.out, pc, Reason::Access);
        self.out.push(MInst::FaultEnd);
        Ok(())
    }

    /// Scale host counter `cnt` at `freq` Hz to 1 GHz (`cpuid::TSC_HZ`)
    /// without `udiv` on 19.2 MHz (Snapdragon), 24 MHz (Apple Silicon), and
    /// 1 GHz hosts, falling back out-of-line to exact general scaling.
    /// Preserves `NZCV` and defines no vregs inside branches.
    fn scale_tsc(&mut self, cnt: Value, freq: Value) -> Result<Reg, Error> {
        const _: () = assert!(crate::cpuid::TSC_HZ == 1_000_000_000);
        let rc = self.val(cnt)?;
        let rf = self.val(freq)?;
        let x16 = Reg::P(SCRATCH0);
        let x17 = Reg::P(SCRATCH1);
        let check_24m = self.label();
        let slow = self.label();
        let general = self.label();
        let done = self.label();

        // Touch both `rf` and `rc` before the first branch so RA keeps both live
        // in registers across every branch with zero spills.
        for i in mov_imm_seq(x16, ZR, 19_200_000, Sz::X) {
            self.emit(i);
        }
        self.alu_to(AluOp::Eor, Sz::X, x16, rf, x16, Shift::Lsl, 0);
        self.emit(Inst::Bitfield {
            op: BfOp::Ubfm,
            sz: Sz::X,
            rd: x17,
            rn: rc,
            immr: 2,
            imms: 63,
        });
        self.emit(Inst::Cbz {
            nz: true,
            sz: Sz::X,
            rt: x16,
            target: check_24m,
        });

        // 19.2 MHz (Snapdragon): floor(cnt * 625 / 12) = 52 * cnt + umulh(cnt >> 2, 0x5555...5556).
        self.emit(Inst::LogImm {
            op: LogOp::Orr,
            sz: Sz::X,
            rd: x16,
            rn: ZR,
            imm: 0x5555_5555_5555_5555,
        });
        self.emit(Inst::AddImm {
            op: AddOp::Add,
            sz: Sz::X,
            rd: x16,
            rn: x16,
            imm12: 1,
            lsl12: false,
        });
        self.emit(Inst::MulHi {
            signed: false,
            rd: x17,
            rn: x17,
            rm: x16,
        });
        self.alu_to(AluOp::Add, Sz::X, x16, rc, rc, Shift::Lsl, 1);
        self.alu_to(AluOp::Add, Sz::X, x16, rc, x16, Shift::Lsl, 2);
        self.alu_to(AluOp::Add, Sz::X, x16, x17, x16, Shift::Lsl, 2);

        // Cold out-of-line: 24 MHz (Apple Silicon), 1 GHz identity, and general
        // `q*1e9 + (r*1e9)/freq`. Keeps the 19.2 MHz hot path fall-through (0 taken branches).
        self.out.push(MInst::TrapBegin);
        self.out.push(MInst::Label(check_24m));
        for i in mov_imm_seq(x16, ZR, 24_000_000, Sz::X) {
            self.emit(i);
        }
        self.alu_to(AluOp::Eor, Sz::X, x16, rf, x16, Shift::Lsl, 0);
        self.emit(Inst::Cbz {
            nz: true,
            sz: Sz::X,
            rt: x16,
            target: slow,
        });
        self.emit(Inst::LogImm {
            op: LogOp::Orr,
            sz: Sz::X,
            rd: x17,
            rn: ZR,
            imm: 0xaaaa_aaaa_aaaa_aaaa,
        });
        self.emit(Inst::AddImm {
            op: AddOp::Add,
            sz: Sz::X,
            rd: x17,
            rn: x17,
            imm12: 1,
            lsl12: false,
        });
        self.emit(Inst::MulHi {
            signed: false,
            rd: x17,
            rn: rc,
            rm: x17,
        });
        self.alu_to(AluOp::Add, Sz::X, x16, rc, rc, Shift::Lsl, 2);
        self.alu_to(AluOp::Add, Sz::X, x16, rc, x16, Shift::Lsl, 3);
        self.alu_to(AluOp::Add, Sz::X, x16, x16, x17, Shift::Lsl, 0);
        self.emit(Inst::B(done));

        self.out.push(MInst::Label(slow));
        for i in mov_imm_seq(x16, ZR, 1_000_000_000, Sz::X) {
            self.emit(i);
        }
        self.alu_to(AluOp::Eor, Sz::X, x17, rf, x16, Shift::Lsl, 0);
        self.emit(Inst::Cbz {
            nz: true,
            sz: Sz::X,
            rt: x17,
            target: general,
        });
        self.alu_to(AluOp::Orr, Sz::X, x16, ZR, rc, Shift::Lsl, 0);
        self.emit(Inst::B(done));

        self.out.push(MInst::Label(general));
        self.emit(Inst::Div {
            signed: false,
            sz: Sz::X,
            rd: x17,
            rn: rc,
            rm: rf,
        });
        self.emit(Inst::MulAdd {
            sub: true,
            sz: Sz::X,
            rd: x16,
            rn: x17,
            rm: rf,
            ra: rc,
        });
        // Multiply x16 (r) by 1_000_000_000 = 5^9 * 2^9 in place.
        for _ in 0..9 {
            self.alu_to(AluOp::Add, Sz::X, x16, x16, x16, Shift::Lsl, 2);
        }
        self.emit(Inst::Bitfield {
            op: BfOp::Ubfm,
            sz: Sz::X,
            rd: x16,
            rn: x16,
            immr: 55,
            imms: 54,
        });
        self.emit(Inst::Div {
            signed: false,
            sz: Sz::X,
            rd: x16,
            rn: x16,
            rm: rf,
        });
        // Multiply x17 (q) by 1_000_000_000 = 5^9 * 2^9 in place.
        for _ in 0..9 {
            self.alu_to(AluOp::Add, Sz::X, x17, x17, x17, Shift::Lsl, 2);
        }
        self.emit(Inst::Bitfield {
            op: BfOp::Ubfm,
            sz: Sz::X,
            rd: x17,
            rn: x17,
            immr: 55,
            imms: 54,
        });
        self.alu_to(AluOp::Add, Sz::X, x16, x17, x16, Shift::Lsl, 0);
        self.emit(Inst::B(done));
        self.out.push(MInst::TrapEnd);

        self.out.push(MInst::Label(done));
        let d = self.new_v();
        self.alu_to(AluOp::Orr, Sz::X, d, ZR, x16, Shift::Lsl, 0);
        Ok(d)
    }

    /// Back-edge poll: leave through `timeout` when the fuel is gone.
    /// Cold IC-miss stub at `miss` for `Options.inline_l1_indirect`: entered
    /// with `x16 = lit ^ target`, `x17 = target`. A cold site (`lit == 0`)
    /// goes to `slow` (the runtime's miss stub, which patches the IC); a
    /// patched or disabled site probes the L1 inline and only falls back to
    /// `slow` on a miss. Flag-free; `slow`'s `mov x16, x17` re-derives x16.
    /// Inline `glue::ras_push` for a direct CALL (`Options.inline_ras`):
    /// `x15` = guest return PC; pushes `{x15 ^ (ras_epoch << 48), &cont}` onto
    /// the pinned guard-page RAS stack (`x23 = RAS_SP_REG`). 4 instructions,
    /// zero `NZCV` clobber; overflow past slot 1023 traps on `guard_hi`.
    fn inline_ras_push(&mut self, cont: Label) {
        let (x9, x10) = (Reg::P(PReg::x(9)), Reg::P(PReg::x(10)));
        self.emit(Inst::Ld {
            sz: MSz::X,
            rt: x9,
            rn: Reg::P(STATE),
            off: state::RAS_EPOCH as i32,
            acq: false,
        });
        self.emit(Inst::Adr {
            rd: x10,
            target: cont,
        });
        self.alu_to(
            AluOp::Eor,
            Sz::X,
            x9,
            Reg::P(PReg::x(15)),
            x9,
            Shift::Lsl,
            48,
        );
        self.emit(Inst::StpXPost {
            rt: x9,
            rt2: x10,
            rn: Reg::P(RAS_SP_REG),
            off: 16,
        });
    }

    /// Inline `glue::ret` fast path (`Options.inline_ras`), `x16` = guest
    /// return target, `x23` = pinned `RAS_SP`. Reads `[x23, #-16]` without
    /// writeback (slot 0 holds sentinel `{RAS_EMPTY, glue.ret_empty_stub}` so
    /// an empty RAS misses cleanly without faulting and even a non-canonical
    /// `u64::MAX` return at `epoch == 0` routes to `ret_empty_stub`), checks
    /// `POLL == 0 && tag == expected` in one branch, optionally decrements
    /// `FUEL`, commits `sub x23, x23, #16`, and executes `ret x30`.
    /// 9 insns (36 B) on both `Mode::X86` and `Mode::X64` (+4 if `fuel_poll`).
    fn inline_ras_ret(&mut self) {
        let (x9, x10, x11) = (Reg::P(PReg::x(9)), Reg::P(PReg::x(10)), Reg::P(PReg::x(11)));
        let ras = Reg::P(RAS_SP_REG);
        let lr = Reg::P(PReg::LR);
        let st = Reg::P(STATE);
        let ld = |rt: Reg, off: u32| Inst::Ld {
            sz: MSz::X,
            rt,
            rn: Reg::P(STATE),
            off: off as i32,
            acq: false,
        };
        let slow = self.label();
        self.emit(ld(x9, state::POLL));
        self.emit(ld(x10, state::RAS_EPOCH));
        self.emit(Inst::LdpX {
            rt: x11,
            rt2: lr,
            rn: ras,
            off: -16,
        });
        self.alu_to(
            AluOp::Eor,
            Sz::X,
            x10,
            Reg::P(SCRATCH0),
            x10,
            Shift::Lsl,
            48,
        );
        self.alu_to(AluOp::Eor, Sz::X, x11, x11, x10, Shift::Lsl, 0);
        self.alu_to(AluOp::Orr, Sz::X, x9, x9, x11, Shift::Lsl, 0);
        self.emit(Inst::Cbz {
            nz: true,
            sz: Sz::X,
            rt: x9,
            target: slow,
        });
        if self.fuel_poll {
            self.emit(ld(x10, state::FUEL));
            self.emit(Inst::Cbz {
                nz: false,
                sz: Sz::X,
                rt: x10,
                target: slow,
            });
            self.emit(Inst::AddImm {
                op: AddOp::Sub,
                sz: Sz::X,
                rd: x10,
                rn: x10,
                imm12: 1,
                lsl12: false,
            });
            self.emit(Inst::St {
                sz: MSz::X,
                rt: x10,
                rn: st,
                off: state::FUEL as i32,
                rel: false,
            });
        }
        self.emit(Inst::AddImm {
            op: AddOp::Sub,
            sz: Sz::X,
            rd: ras,
            rn: ras,
            imm12: 16,
            lsl12: false,
        });
        self.emit(Inst::Ret(lr));
        self.stubs.push(MInst::Label(slow));
        push_glue(&mut self.stubs, state::GLUE_RET);
    }

    /// Cold IC slow path at `slow` in `self.stubs`: preserves the exact
    /// `mov x16, x17; movz x17, #0` signature required by `cache.rs::lay_out`.
    fn emit_ic_slow_cold(&mut self, slow: Label) {
        let x16 = Reg::P(SCRATCH0);
        let x17 = Reg::P(SCRATCH1);
        let lbl = self.exit_glue();
        self.stubs.push(MInst::Label(slow));
        self.stubs.push(MInst::I(Inst::Alu {
            op: AluOp::Orr,
            sz: Sz::X,
            rd: x16,
            rn: ZR,
            rm: x17,
            shift: Shift::Lsl,
            amt: 0,
        }));
        self.stubs.push(MInst::I(Inst::MovWide {
            op: MovOp::Z,
            sz: Sz::X,
            rd: x17,
            imm16: 0,
            hw: 0,
        }));
        self.stubs.push(MInst::I(Inst::B(lbl)));
    }

    /// Cold inline 2-way L1 probe emitted in `self.stubs` for combined
    /// `indirect_ic && inline_l1` (adaptive self-bypassing IC):
    /// - `.Lmiss: b .Lslow` (CMODX-patched on polymorphic promotion to `nop`
    ///   for `Jump`, or `b .Ll1_fast` (+16) for `Call` because the hot path
    ///   already pushed RAS).
    /// - `.Lcold_call_poly` (`Call` only, at `miss + 4`): pushes
    ///   `{x15 ^ (ras_epoch << 48), lr = &.Lcont}` onto pinned `x23` when the
    ///   hot gate `bl .Lafter_cont` has been patched to `bl .Lcold_call_poly`.
    /// - `.Ll1_fast` (`miss + 4` for `Jump`, `miss + 16` for `Call`):
    ///   `mov x16, x17; <2-way L1 probe>`.
    fn ic_l1_cold(&mut self, miss: Label, slow: Label, is_call: bool) {
        let x9 = Reg::P(PReg::x(9));
        let x15 = Reg::P(PReg::x(15));
        let x16 = Reg::P(SCRATCH0);
        let x17 = Reg::P(SCRATCH1);
        let lr = Reg::P(PReg::LR);
        let hit = self.label();
        let way1 = self.label();
        self.stubs.push(MInst::Label(miss));
        self.stubs.push(MInst::I(Inst::B(slow)));
        if is_call {
            self.stubs.push(MInst::I(Inst::Ld {
                sz: MSz::X,
                rt: x9,
                rn: Reg::P(STATE),
                off: state::RAS_EPOCH as i32,
                acq: false,
            }));
            self.stubs.push(MInst::I(Inst::Alu {
                op: AluOp::Eor,
                sz: Sz::X,
                rd: x9,
                rn: x15,
                rm: x9,
                shift: Shift::Lsl,
                amt: 48,
            }));
            self.stubs.push(MInst::I(Inst::StpXPost {
                rt: x9,
                rt2: lr,
                rn: Reg::P(RAS_SP_REG),
                off: 16,
            }));
        }
        self.stubs.push(MInst::I(Inst::Alu {
            op: AluOp::Orr,
            sz: Sz::X,
            rd: x16,
            rn: ZR,
            rm: x17,
            shift: Shift::Lsl,
            amt: 0,
        }));
        self.way1_buf.clear();
        l1_probe(
            &mut self.stubs,
            &mut self.way1_buf,
            SCRATCH1,
            self.fuel_poll,
            slow,
            hit,
            way1,
        );
        self.stubs.extend_from_slice(&self.way1_buf);
    }

    fn fuel_check(&mut self, timeout: Label) {
        let x16 = Reg::P(SCRATCH0);
        let st = Reg::P(STATE);
        self.emit(Inst::Ld {
            sz: MSz::X,
            rt: x16,
            rn: st,
            off: state::FUEL as i32,
            acq: false,
        });
        self.emit(Inst::Cbz {
            nz: false,
            sz: Sz::X,
            rt: x16,
            target: timeout,
        });
        self.emit(Inst::AddImm {
            op: AddOp::Sub,
            sz: Sz::X,
            rd: x16,
            rn: x16,
            imm12: 1,
            lsl12: false,
        });
        self.emit(Inst::St {
            sz: MSz::X,
            rt: x16,
            rn: st,
            off: state::FUEL as i32,
            rel: false,
        });
    }
}
