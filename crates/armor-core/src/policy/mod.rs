//! Memory-ordering policy: the only place that changes an access's
//! [`Ordering`]. Lowering picks instructions from the class, never the policy.
//!
//! `Policy::Strict` (default) keeps every guest access `Tso`. `Policy::Proven`
//! relaxes only accesses backed by an airtight static proof (fresh local stack
//! below `entry_rsp` before any escape, or loads from read-only memory ranges)
//! or explicit metadata/user ranges, recording the [`Provenance`] of every
//! relaxed access in `f.provenance` (docs/ARCHITECTURE.md, "Memory ordering").

use crate::ir::{
    BinOp, Block, Cast, Cc, ExitKind, Fence, Flag, FlagOp, Func, Gpr, HostReg, IntCc, JumpTable,
    Op, Ordering, Term, Ty, Value,
};
use alloc::vec::Vec;

/// Proof id: non-atomic access lies strictly inside stack space freshly
/// allocated within this region (`[cur_rsp, entry_rsp)`) before any escape.
pub const PROOF_LOCAL_STACK: u32 = 1;

/// Proof id: load from a known constant / RIP-relative address whose full
/// span `[addr, addr + size)` lies inside a read-only memory range (e.g. PE
/// `.rdata` with `IMAGE_SCN_MEM_WRITE == 0`).
pub const PROOF_READONLY_PAGE: u32 = 2;

/// Proof id: every memory access of the guest instruction hits an exact,
/// non-escaping slot of its own function frame (`[rsp_min, entry_rsp)`),
/// proven by the whole-function `.pdata` escape analysis (`armor-pdata`).
pub const PROOF_FRAME_SLOT: u32 = 3;

/// Proof id: like [`PROOF_FRAME_SLOT`], but through a frame-derived pointer
/// with an unknown offset (array index, loop pointer) in a function whose
/// whole frame never escapes; relies on pointer provenance (`armor-pdata`).
pub const PROOF_FRAME_DERIVED: u32 = 4;

/// Proof id: non-temporal store (`MOVNTI`/`MOVNTQ`/`MOVNTPS`/`MOVNTPD`/
/// `MOVNTDQ`/`VMOVNTPS`/`VMOVNTPD`/`VMOVNTDQ`), weakly ordered on x86 until
/// `SFENCE`/`MFENCE`/`LOCK` (Intel SDM Vol. 3A §12.10.2).
pub const PROOF_NONTEMPORAL: u32 = 5;

/// Proof id: process has a single OS thread and no shared writable mapping
/// (`Options::single_thread` under `Policy::Proven`); runtime synchronously
/// flushes all `PROOF_SINGLE_THREAD` code before any 2nd thread enters
/// translated code and never persists it to `.armorcache`.
pub const PROOF_SINGLE_THREAD: u32 = 6;

/// Proof id: host hardware TSO (`Options::hw_tso` under `Policy::Proven`,
/// e.g. `PR_SET_MEM_MODEL_TSO` / Apple Silicon TSO) orders plain `ldr`/`str`
/// in hardware while atomics and `MFENCE` stay ordered.
pub const PROOF_HW_TSO: u32 = 7;

/// Proof id: load from an immutable Windows TEB header field
/// (`fs:[0x18/0x20/0x24/0x30]` in `Mode::X86`, `gs:[0x30/0x40/0x48/0x60]` in
/// `Mode::X64`), enabled only on Windows runtimes (`Options::immutable_teb`).
pub const PROOF_IMMUTABLE_TEB: u32 = 8;

/// Maximum magnitude of tracked 64-bit `entry_rsp` offsets (1 GiB) to stay well
/// away from 64-bit address wraparound.
const MAX_RSP_OFF: i64 = 1 << 30;

/// Maximum magnitude of tracked 32-bit `entry_esp` offsets (1 MiB, matching the
/// default Win32 thread stack reserve) so 32-bit wraparound cannot forge a
/// stack offset inside `[cur_esp, entry_esp)`.
const MAX_ESP_OFF: i64 = 1 << 20;

/// Tracked offset from entry stack pointer (`entry_rsp` in `Mode::X64` or
/// `entry_esp` in `Mode::X86`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum SpTrack {
    /// Exact architectural pointer (`I64` in `Mode::X64`; `I32` or zero-extended
    /// `I64` in `Mode::X86`) equal to `entry_sp + off` (mod 2^32 in `Mode::X86`).
    Guest(i64),
    /// `Mode::X86` only: intermediate `I64` inside `Tr::ea` whose low 32 bits equal
    /// `(entry_esp + off) mod 2^32` before `Trunc(I32)`. Never accepted directly as
    /// a memory address; promotes to `Guest(off)` only upon `Trunc(I32)`.
    Mod32(i64),
    /// `Mode::X86` with `guest_base != 0` only: host address equal to
    /// `guest_base + ((entry_esp + off) mod 2^32)`.
    Host(i64),
}

/// Half-open `[start, end)` guest address range (`start < end`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AddrRange {
    pub start: u64,
    pub end: u64,
}

impl AddrRange {
    pub const fn new(start: u64, end: u64) -> Self {
        Self { start, end }
    }

    pub const fn contains(self, addr: u64) -> bool {
        self.start < self.end && addr >= self.start && addr < self.end
    }

    pub const fn contains_span(self, addr: u64, size: u64) -> bool {
        if self.start >= self.end || addr < self.start {
            return false;
        }
        match addr.checked_add(size) {
            Some(end) => end <= self.end,
            None => false,
        }
    }
}

/// External metadata and memory-map hints supplied to [`Policy::Proven`].
///
/// Each slice must be sorted ascending by `start` with non-overlapping ranges.
/// Empty slices incur zero allocations and zero lookups.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PolicyHints<'a> {
    /// Guest virtual address ranges known read-only (e.g. PE `.rdata` with
    /// `IMAGE_SCN_MEM_WRITE == 0`).
    pub readonly_ranges: &'a [AddrRange],
    /// Guest code-PC ranges from PE `/volatileMetadata` marked non-volatile.
    pub metadata_ranges: &'a [AddrRange],
    /// Guest code PCs `/volatileMetadata` lists as volatile accesses inside
    /// its ranges (one-byte ranges, the holes in `metadata_ranges`). Their
    /// accesses keep TSO and get fences: a load fence before a listed load and
    /// a store fence after a listed store (`ldapr` orders only later accesses,
    /// `stlr` only earlier ones). Empty whenever
    /// `metadata_ranges` is, so nothing relaxes without its fences.
    pub volatile_ranges: &'a [AddrRange],
    /// Guest code-PC ranges marked private by the user / per-game override.
    pub user_ranges: &'a [AddrRange],
    /// Guest code-PC ranges whose instructions only touch exact private frame
    /// slots (`PROOF_FRAME_SLOT`, from `armor-pdata`).
    pub frame_ranges: &'a [AddrRange],
    /// Guest code-PC ranges whose instructions only touch the private frame
    /// through frame-derived pointers (`PROOF_FRAME_DERIVED`, from `armor-pdata`).
    pub frame_derived_ranges: &'a [AddrRange],
    /// Guest code-PC ranges of an x64 image that no `.pdata` function covers:
    /// code outside the x64 ABI (DRM and packer VMs) that may keep live data
    /// below RSP. Their scalar `Tso` accesses become [`Ordering::TsoChecked`]
    /// ([`fault_free_unwindless`]).
    pub no_unwind_ranges: &'a [AddrRange],
}

impl PolicyHints<'_> {
    pub const EMPTY: PolicyHints<'static> = PolicyHints {
        readonly_ranges: &[],
        metadata_ranges: &[],
        volatile_ranges: &[],
        user_ranges: &[],
        frame_ranges: &[],
        frame_derived_ranges: &[],
        no_unwind_ranges: &[],
    };
}

/// Why an access may skip TSO ordering (docs/ARCHITECTURE.md, "Memory ordering").
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Provenance {
    /// The address is in a range a game-metadata rule marks private.
    MetadataRange { start: u64, end: u64 },
    /// The address is in a range the user (or a per-game fix) marks private.
    UserRange { start: u64, end: u64 },
    /// A static proof (e.g. thread-private stack slot), by proof id.
    Proof(u32),
    /// Opt-in vector-TSO relaxation (`Options::relax_vector_tso`, matching
    /// `FEX_VECTORTSOENABLED=0`): non-atomic 128/256-bit vector load/store, or
    /// x87/XMM/MM scalar data load/store (`fp`), relaxed to `Ordering::Plain`
    /// under `Policy::Proven`.
    VectorRelaxed,
    /// Opt-in `MOVS`/`STOS` (`REP` and non-`REP`) relaxation (`Options::relax_memcpy_tso`,
    /// matching `FEX_MEMCPYSETTSOENABLED=0`) under `Policy::Proven`.
    MemcpyRelaxed,
    /// Opt-in stack relaxation (`Options::relax_stack_tso`, FEX's
    /// `IsNonTSOReg`): a non-atomic access in [`Func::stack_accesses`]
    /// (RSP/ESP base or index, `push`/`pop`/`call`/`ret`, ...) under
    /// `Policy::Proven`. No proof: another thread may share the slot.
    StackRelaxed,
    /// No reason: the litmus negative control (`Policy::UnsoundPlain`).
    Unsound,
}

/// One relaxed access: the IR value, the guest instruction it belongs to and why.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Relaxed {
    pub value: Value,
    pub pc: u64,
    pub why: Provenance,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Policy {
    /// x86 TSO for every guest access.
    #[default]
    Strict,
    /// Relax only accesses backed by a static proof (`PROOF_LOCAL_STACK`,
    /// `PROOF_READONLY_PAGE`) or an explicit metadata/user range in
    /// [`PolicyHints`]. Atomics and explicit fences are never relaxed.
    Proven,
    /// Every plain load/store relaxed, with no proof: WRONG for real guests.
    /// Only the litmus negative control uses it, to show the harness can see
    /// the reorderings `Strict` prevents. Atomics and fences are unchanged.
    UnsoundPlain,
}

/// Set every guest access's ordering class using [`PolicyHints::EMPTY`] and
/// record, in `f.provenance`, why each relaxed one may be relaxed.
pub fn apply(f: &mut Func, p: Policy) {
    apply_with_hints(f, p, &PolicyHints::EMPTY);
}

/// Set every guest access's ordering class using `hints` and record, in
/// `f.provenance`, why each relaxed one may be relaxed.
pub fn apply_with_hints(f: &mut Func, p: Policy, hints: &PolicyHints<'_>) {
    apply_with_opts_in(f, p, hints, Relax::NONE, &mut Scratch::default());
}

/// Opt-in FEX-style relaxations, effective only under [`Policy::Proven`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Relax {
    /// `Options::relax_vector_tso`: vector and x87/XMM/MM data accesses.
    pub vector_tso: bool,
    /// `Options::relax_memcpy_tso`: `MOVS`/`STOS` (`REP` and non-`REP`).
    pub memcpy_tso: bool,
    /// `Options::relax_stack_tso`: [`Func::stack_accesses`].
    pub stack_tso: bool,
    /// `Options::single_thread`: dynamic single-thread TSO bypass (`ST-TSO`).
    pub single_thread: bool,
    /// `Options::hw_tso`: host hardware TSO active on every thread.
    pub hw_tso: bool,
    /// `Options::immutable_teb`: Windows TEB immutable header fields.
    pub immutable_teb: bool,
    /// `Options::ebp_stack_guard`: runtime stack-bounds-guarded `[ebp±k]` `StackRelaxed`.
    pub ebp_stack_guard: bool,
    /// `Options::in_region_loops`: allows 1-access guarded `[ebp±k]` loops.
    pub in_region_loops: bool,
}

impl Relax {
    pub const NONE: Relax = Relax {
        vector_tso: false,
        memcpy_tso: false,
        stack_tso: false,
        single_thread: false,
        hw_tso: false,
        immutable_teb: false,
        ebp_stack_guard: false,
        in_region_loops: false,
    };
}

/// [`apply_with_hints`] with opt-in vector-TSO relaxation (`relax_vector_tso`).
pub fn apply_with_opts(f: &mut Func, p: Policy, hints: &PolicyHints<'_>, relax_vector_tso: bool) {
    let relax = Relax {
        vector_tso: relax_vector_tso,
        ..Relax::NONE
    };
    apply_with_opts_in(f, p, hints, relax, &mut Scratch::default());
}

/// [`apply_with_hints`] with every opt-in relaxation in `relax`.
pub fn apply_with_relax(f: &mut Func, p: Policy, hints: &PolicyHints<'_>, relax: Relax) {
    apply_with_opts_in(f, p, hints, relax, &mut Scratch::default());
}

type BlockBounds = [Option<(Value, u64, u64)>; 4];

/// Buffers the policy pass reuses across compiles (part of [`crate::Scratch`]).
#[derive(Default)]
pub struct Scratch {
    const_val: Vec<Option<u64>>,
    addr_range: Vec<Option<(u64, u64)>>,
    block_bound: Vec<BlockBounds>,
    sp_track: Vec<Option<SpTrack>>,
    teb_off: Vec<Option<i64>>,
    rsp_taint: Vec<bool>,
    preds: Vec<u32>,
    entry: Vec<Option<(Option<i64>, bool, u64)>>,
    jt_buf: Vec<u8>,
}

impl core::fmt::Debug for Scratch {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.write_str("policy::Scratch")
    }
}

/// `vec![x; n]` in `v`'s buffer.
fn filled<T: Clone>(v: &mut Vec<T>, n: usize, x: T) -> Vec<T> {
    let mut v = core::mem::take(v);
    v.clear();
    v.resize(n, x);
    v
}

/// [`apply_with_hints`] in `s`'s buffers.
pub fn apply_with_hints_in(f: &mut Func, p: Policy, hints: &PolicyHints<'_>, s: &mut Scratch) {
    apply_with_opts_in(f, p, hints, Relax::NONE, s);
}

/// [`apply_with_hints_in`] with the opt-in relaxations in `relax`.
#[inline(never)]
pub fn apply_with_opts_in(
    f: &mut Func,
    p: Policy,
    hints: &PolicyHints<'_>,
    relax: Relax,
    s: &mut Scratch,
) {
    f.ro_ranges.clear();
    match p {
        Policy::Strict => {
            set_uniform(f, Ordering::Tso, None);
        }
        Policy::UnsoundPlain => {
            set_uniform(f, Ordering::Plain, Some(Provenance::Unsound));
        }
        Policy::Proven => {
            apply_proven(f, hints, relax, s);
        }
    }
}

fn set_uniform(f: &mut Func, ord: Ordering, why: Option<Provenance>) {
    let mut prov = core::mem::take(&mut f.provenance);
    prov.clear();
    let mut pc = f.pc;
    for b in 0..f.blocks.len() {
        for k in 0..f.blocks[b].insts.len() {
            let v = f.blocks[b].insts[k];
            match &mut f.insts[v.0 as usize].op {
                Op::GuestPc(p) => pc = *p,
                Op::Load { ord: o, .. }
                | Op::Store { ord: o, .. }
                | Op::MaskMovQ { ord: o, .. }
                | Op::Store256 { ord: o, .. }
                | Op::CondLoad { ord: o, .. }
                | Op::VMaskStore { ord: o, .. } => {
                    *o = ord;
                    if let Some(why) = why {
                        prov.push(Relaxed { value: v, pc, why });
                    }
                }
                _ => {}
            }
        }
        if let Some(Term::Exit {
            kind: ExitKind::RepString { ord: o, pc: p, .. },
            ..
        }) = &mut f.blocks[b].term
        {
            *o = ord;
            if let Some(why) = why {
                prov.push(Relaxed {
                    value: Value(0),
                    pc: *p,
                    why,
                });
            }
        }
    }
    f.provenance = prov;
    f.ebp_stack_guard = None;
}

fn find_range(ranges: &[AddrRange], addr: u64, size: u64) -> Option<AddrRange> {
    if ranges.is_empty() {
        return None;
    }
    let idx = ranges.partition_point(|r| r.start <= addr);
    if idx == 0 {
        return None;
    }
    let r = ranges[idx - 1];
    r.contains_span(addr, size).then_some(r)
}

fn bounded_sp_add(base: i64, delta: i64, limit: i64) -> Option<i64> {
    let next = base.checked_add(delta)?;
    (next.abs() <= limit).then_some(next)
}

fn bounded_sp_sub(base: i64, delta: i64, limit: i64) -> Option<i64> {
    let next = base.checked_sub(delta)?;
    (next.abs() <= limit).then_some(next)
}

/// Interpret a constant operand as a bounded signed 32-bit offset for `Mode::X86`.
fn x86_signed_delta(c: u64) -> Option<i64> {
    let d = (c as i32) as i64;
    (d.abs() <= MAX_ESP_OFF).then_some(d)
}

fn sext_const(c: u64, from: Ty, to: Ty) -> u64 {
    let sh = 64 - from.bits();
    let s = ((c << sh) as i64) >> sh;
    (s as u64) & to.mask()
}

fn intersect_range(base: Option<(u64, u64)>, lo: u64, hi: u64) -> Option<(u64, u64)> {
    match base {
        Some((bl, bh)) => {
            let nl = bl.max(lo);
            let nh = bh.min(hi);
            (nl <= nh).then_some((nl, nh))
        }
        None => (lo <= hi).then_some((lo, hi)),
    }
}

fn push_block_bound(bb: &mut BlockBounds, v: Value, lo: u64, hi: u64) {
    for slot in bb.iter_mut() {
        if let Some((sv, slo, shi)) = slot
            && *sv == v
        {
            *slo = (*slo).max(lo);
            *shi = (*shi).min(hi);
            return;
        }
    }
    for slot in bb.iter_mut() {
        if slot.is_none() {
            *slot = Some((v, lo, hi));
            return;
        }
    }
    bb[0] = Some((v, lo, hi));
}

fn range_in_block(
    f: &Func,
    v: Value,
    bi: usize,
    const_val: &[Option<u64>],
    ar: &[Option<(u64, u64)>],
    bb: &[BlockBounds],
    depth: u8,
) -> Option<(u64, u64)> {
    let mut r = ar[v.0 as usize];
    let v_op = f.insts[v.0 as usize].op;
    let v_ty = f.insts[v.0 as usize].ty;
    for slot in bb[bi].into_iter().flatten() {
        let s_op = f.insts[slot.0.0 as usize].op;
        let s_ty = f.insts[slot.0.0 as usize].ty;
        let eq_val = slot.0 == v
            || (s_ty == v_ty && s_op == v_op && matches!(v_op, Op::Cast(..)))
            || match (v_op, s_op) {
                // `And(x, mask)` equals `Zext(Trunc(x, ty))` when `mask == ty.mask()`.
                (Op::Bin(BinOp::And, a, b), Op::Cast(Cast::Trunc, inner)) => {
                    let m = s_ty.mask();
                    (a == inner && const_val[b.0 as usize] == Some(m))
                        || (b == inner && const_val[a.0 as usize] == Some(m))
                }
                _ => false,
            };
        if eq_val {
            r = intersect_range(r, slot.1, slot.2);
        }
    }
    if depth > 0 {
        match v_op {
            Op::Cast(Cast::Zext, inner) if f.insts[inner.0 as usize].ty.bits() <= 32 => {
                if let Some((lo, hi)) = range_in_block(f, inner, bi, const_val, ar, bb, depth - 1)
                    && hi <= f.insts[inner.0 as usize].ty.mask()
                {
                    r = intersect_range(r, lo, hi);
                }
            }
            Op::Cast(Cast::Sext, inner)
                if f.insts[inner.0 as usize].ty.is_int()
                    && f.insts[inner.0 as usize].ty.bits() <= 64 =>
            {
                let bits = f.insts[inner.0 as usize].ty.bits();
                if let Some((lo, hi)) = range_in_block(f, inner, bi, const_val, ar, bb, depth - 1)
                    && hi < (1u64 << (bits - 1))
                {
                    r = intersect_range(r, lo, hi);
                }
            }
            Op::Cast(Cast::Trunc, inner) => {
                let mask = v_ty.mask();
                if let Some((lo, hi)) = range_in_block(f, inner, bi, const_val, ar, bb, depth - 1)
                    && hi <= mask
                {
                    r = intersect_range(r, lo, hi);
                }
            }
            _ => {}
        }
    }
    r
}

fn unwrap_flag_src(f: &Func, mut fl: Value, flag: Flag) -> Value {
    for _ in 0..8 {
        match f.insts[fl.0 as usize].op {
            Op::FlagsMerge { mask, new, old } => {
                fl = if mask.has(flag) { new } else { old };
            }
            _ => break,
        }
    }
    fl
}

fn propagate_edge_bounds(
    f: &Func,
    bi: usize,
    const_val: &[Option<u64>],
    addr_range: &[Option<(u64, u64)>],
    preds: &[u32],
    block_bound: &mut [BlockBounds],
) {
    let nb = f.blocks.len();
    let cur_bb = block_bound[bi];
    let apply_refined =
        |target_bb: &mut BlockBounds, cur_bb: &BlockBounds, rv: Value, lo: u64, hi: u64| {
            push_block_bound(target_bb, rv, lo, hi);
            match f.insts[rv.0 as usize].op {
                Op::Cast(Cast::Zext, inner) => {
                    push_block_bound(target_bb, inner, lo, hi);
                }
                Op::Cast(Cast::Trunc, inner) => {
                    let mut r = addr_range[inner.0 as usize];
                    for slot in cur_bb.iter().flatten() {
                        if slot.0 == inner {
                            r = intersect_range(r, slot.1, slot.2);
                        }
                    }
                    if r.is_some_and(|(_, h)| h <= f.insts[rv.0 as usize].ty.mask()) {
                        push_block_bound(target_bb, inner, lo, hi);
                    }
                }
                _ => {}
            }
        };
    match &f.blocks[bi].term {
        Some(Term::Br(t, args)) => {
            let ti = t.0 as usize;
            if ti > bi && ti < nb && preds[ti] == 1 && args.is_empty() {
                block_bound[ti] = cur_bb;
            }
        }
        Some(Term::BrIf { cond, then, els }) => {
            let (ti, ei) = (then.0 as usize, els.0 as usize);
            if ti > bi && ti < nb && preds[ti] == 1 {
                block_bound[ti] = cur_bb;
            }
            if ei > bi && ei < nb && preds[ei] == 1 {
                block_bound[ei] = cur_bb;
            }
            let cmp_info: Option<(Value, Value, IntCc)> = match f.insts[cond.0 as usize].op {
                Op::Icmp(
                    icc @ (IntCc::Eq
                    | IntCc::Ne
                    | IntCc::Ult
                    | IntCc::Ule
                    | IntCc::Ugt
                    | IntCc::Uge),
                    a,
                    b,
                ) => Some((a, b, icc)),
                Op::Cond(fl, cc) => {
                    let icc = match cc {
                        Cc::E => Some(IntCc::Eq),
                        Cc::Ne => Some(IntCc::Ne),
                        Cc::B => Some(IntCc::Ult),
                        Cc::Be => Some(IntCc::Ule),
                        Cc::A => Some(IntCc::Ugt),
                        Cc::Ae => Some(IntCc::Uge),
                        _ => None,
                    };
                    icc.and_then(|icc| {
                        let s = match cc {
                            Cc::E | Cc::Ne => unwrap_flag_src(f, fl, Flag::Zf),
                            Cc::B | Cc::Ae => unwrap_flag_src(f, fl, Flag::Cf),
                            _ => {
                                let sc = unwrap_flag_src(f, fl, Flag::Cf);
                                let sz = unwrap_flag_src(f, fl, Flag::Zf);
                                if sc != sz {
                                    return None;
                                }
                                sc
                            }
                        };
                        match f.insts[s.0 as usize].op {
                            Op::Flags {
                                op: FlagOp::Sub,
                                a,
                                b,
                                ..
                            } => Some((a, b, icc)),
                            _ => None,
                        }
                    })
                }
                _ => None,
            };
            if let Some((a, b, icc)) = cmp_info {
                let mask = f.insts[a.0 as usize].ty.mask();
                let ca = const_val[a.0 as usize].map(|c| c & mask);
                let cb = const_val[b.0 as usize].map(|c| c & mask);
                for (target_bi, want_true) in [(ti, true), (ei, false)] {
                    if target_bi <= bi || target_bi >= nb || preds[target_bi] != 1 {
                        continue;
                    }
                    let eff = if want_true {
                        icc
                    } else {
                        match icc {
                            IntCc::Eq => IntCc::Ne,
                            IntCc::Ne => IntCc::Eq,
                            IntCc::Ult => IntCc::Uge,
                            IntCc::Ule => IntCc::Ugt,
                            IntCc::Ugt => IntCc::Ule,
                            IntCc::Uge => IntCc::Ult,
                            _ => continue,
                        }
                    };
                    let refined = match (eff, ca, cb) {
                        (IntCc::Eq, None, Some(k)) => Some((a, k, k)),
                        (IntCc::Eq, Some(k), None) => Some((b, k, k)),
                        (IntCc::Ule, None, Some(k)) => Some((a, 0, k)),
                        (IntCc::Ult, None, Some(k)) if k > 0 => Some((a, 0, k - 1)),
                        (IntCc::Uge, Some(k), None) => Some((b, 0, k)),
                        (IntCc::Ugt, Some(k), None) if k > 0 => Some((b, 0, k - 1)),
                        _ => None,
                    };
                    if let Some((rv, lo, hi)) = refined {
                        let mut next_bb = block_bound[target_bi];
                        apply_refined(&mut next_bb, &cur_bb, rv, lo, hi);
                        block_bound[target_bi] = next_bb;
                    }
                }
            }
        }
        _ => {}
    }
}

fn apply_proven(f: &mut Func, hints: &PolicyHints<'_>, relax: Relax, s: &mut Scratch) {
    let n = f.insts.len();
    let nb = f.blocks.len();
    let x86 = f.x86;
    let guest_base = if x86 { f.guest_base } else { 0 };
    let sp_gpr = if x86 {
        Gpr(crate::state::X86_ESP as u8)
    } else {
        Gpr::RSP
    };
    let mut const_val: Vec<Option<u64>> = filled(&mut s.const_val, n, None);
    let track_ro = !hints.readonly_ranges.is_empty();
    let mut addr_range: Vec<Option<(u64, u64)>> = if track_ro {
        filled(&mut s.addr_range, n, None)
    } else {
        core::mem::take(&mut s.addr_range)
    };
    let mut block_bound: Vec<BlockBounds> = if track_ro {
        filled(&mut s.block_bound, nb, [None; 4])
    } else {
        core::mem::take(&mut s.block_bound)
    };
    let mut sp_track: Vec<Option<SpTrack>> = filled(&mut s.sp_track, n, None);
    let mut teb_off: Vec<Option<i64>> = if relax.immutable_teb {
        filled(&mut s.teb_off, n, None)
    } else {
        core::mem::take(&mut s.teb_off)
    };
    let mut rsp_taint: Vec<bool> = filled(&mut s.rsp_taint, n, false);

    // Count predecessors so single-predecessor continuations inherit stack
    // provenance directly and diamond merges intersect unescaped local stacks.
    let mut preds = filled(&mut s.preds, nb, 0u32);
    for b in &f.blocks {
        if let Some(t) = &b.term {
            for s in t.succs() {
                if (s.0 as usize) < nb {
                    preds[s.0 as usize] += 1;
                }
            }
        }
    }

    // Per-block incoming state: (cur_sp_off, rsp_escaped, pc).
    let mut entry: Vec<Option<(Option<i64>, bool, u64)>> = filled(&mut s.entry, nb, None);
    if nb > 0 {
        entry[0] = Some((Some(0), false, f.pc));
    }

    let guest_sp_off = |t: Option<SpTrack>| match t {
        Some(SpTrack::Guest(o)) => Some(o),
        _ => None,
    };

    // Pass 1 (pure SSA): compute known constants, exact entry stack offsets,
    // and conservative SP taint across all instructions before escape/order pass.
    for bi in 0..nb {
        if !f.blocks[bi].params.is_empty() {
            for (pi, &p) in f.blocks[bi].params.iter().enumerate() {
                // Propagate `rsp_taint` across join params (OR of incoming `Term::Br` args;
                // conservatively tainted if any predecessor is not a forward `Term::Br`).
                let mut seen_br = 0u32;
                let mut tainted = false;
                let mut acc: Option<(u64, u64)> = None;
                let mut ro_ok = track_ro;
                for pred in 0..bi {
                    if let Some(Term::Br(t, args)) = &f.blocks[pred].term
                        && t.0 as usize == bi
                    {
                        seen_br += 1;
                        let Some(&a) = args.get(pi) else {
                            tainted = true;
                            ro_ok = false;
                            break;
                        };
                        if rsp_taint[a.0 as usize] {
                            tainted = true;
                        }
                        if ro_ok {
                            if let Some((la, ha)) =
                                range_in_block(f, a, pred, &const_val, &addr_range, &block_bound, 4)
                            {
                                acc = Some(match acc {
                                    None => (la, ha),
                                    Some((cl, ch)) => (cl.min(la), ch.max(ha)),
                                });
                            } else {
                                ro_ok = false;
                            }
                        }
                    }
                }
                if tainted || seen_br != preds[bi] {
                    rsp_taint[p.0 as usize] = true;
                }
                if ro_ok && seen_br == preds[bi] && seen_br > 0 {
                    addr_range[p.0 as usize] = acc;
                }
            }
        }
        for k in 0..f.blocks[bi].insts.len() {
            let v = f.blocks[bi].insts[k];
            let vi = v.0 as usize;
            let ty = f.insts[vi].ty;
            let op = f.insts[vi].op;

            match op {
                Op::Const(c) => {
                    const_val[vi] = Some(c);
                    if track_ro {
                        addr_range[vi] = Some((c, c));
                    }
                }
                Op::GetReg(g) if g == sp_gpr => {
                    sp_track[vi] = Some(SpTrack::Guest(0));
                    rsp_taint[vi] = true;
                }
                Op::ReadHost(r)
                    if relax.immutable_teb
                        && ((x86 && r == HostReg::FsBase) || (!x86 && r == HostReg::GsBase)) =>
                {
                    teb_off[vi] = Some(0);
                }
                Op::Bin(BinOp::Add, a, b) => {
                    let (ai, bi_) = (a.0 as usize, b.0 as usize);
                    if let (Some(ca), Some(cb)) = (const_val[ai], const_val[bi_]) {
                        const_val[vi] = Some(ca.wrapping_add(cb) & ty.mask());
                    }
                    if track_ro
                        && let (Some((la, ha)), Some((lb, hb))) = (
                            range_in_block(f, a, bi, &const_val, &addr_range, &block_bound, 4),
                            range_in_block(f, b, bi, &const_val, &addr_range, &block_bound, 4),
                        )
                        && let Some(hi) = ha.checked_add(hb)
                        && hi <= ty.mask()
                    {
                        addr_range[vi] = Some((la + lb, hi));
                    }
                    if !x86 {
                        if ty == Ty::I64 {
                            if let (Some(SpTrack::Guest(oa)), Some(cb)) =
                                (sp_track[ai], const_val[bi_])
                            {
                                sp_track[vi] =
                                    bounded_sp_add(oa, cb as i64, MAX_RSP_OFF).map(SpTrack::Guest);
                            } else if let (Some(ca), Some(SpTrack::Guest(ob))) =
                                (const_val[ai], sp_track[bi_])
                            {
                                sp_track[vi] =
                                    bounded_sp_add(ob, ca as i64, MAX_RSP_OFF).map(SpTrack::Guest);
                            }
                        }
                    } else if ty == Ty::I32 {
                        let pair =
                            match (sp_track[ai], const_val[bi_], const_val[ai], sp_track[bi_]) {
                                (Some(SpTrack::Guest(o)), Some(c), _, _) => Some((o, c)),
                                (_, _, Some(c), Some(SpTrack::Guest(o))) => Some((o, c)),
                                _ => None,
                            };
                        if let Some((o, c)) = pair
                            && let Some(d) = x86_signed_delta(c)
                        {
                            sp_track[vi] = bounded_sp_add(o, d, MAX_ESP_OFF).map(SpTrack::Guest);
                        }
                    } else if ty == Ty::I64 {
                        let pair =
                            match (sp_track[ai], const_val[bi_], const_val[ai], sp_track[bi_]) {
                                (Some(t), Some(c), _, _) => Some((t, c)),
                                (_, _, Some(c), Some(t)) => Some((t, c)),
                                _ => None,
                            };
                        if let Some((t, c)) = pair {
                            sp_track[vi] = match t {
                                SpTrack::Guest(o) if guest_base != 0 && c == guest_base => {
                                    Some(SpTrack::Host(o))
                                }
                                SpTrack::Host(o) if c <= MAX_ESP_OFF as u64 => {
                                    bounded_sp_add(o, c as i64, MAX_ESP_OFF).map(SpTrack::Host)
                                }
                                SpTrack::Guest(o) if c <= MAX_ESP_OFF as u64 => {
                                    bounded_sp_add(o, c as i64, MAX_ESP_OFF).map(SpTrack::Guest)
                                }
                                SpTrack::Guest(o) | SpTrack::Mod32(o) => x86_signed_delta(c)
                                    .and_then(|d| bounded_sp_add(o, d, MAX_ESP_OFF))
                                    .map(SpTrack::Mod32),
                                SpTrack::Host(_) => None,
                            };
                        }
                    }
                    if relax.immutable_teb && matches!(ty, Ty::I32 | Ty::I64) {
                        let pair = match (teb_off[ai], const_val[bi_], const_val[ai], teb_off[bi_])
                        {
                            (Some(o), Some(c), _, _) => Some((o, c)),
                            (_, _, Some(c), Some(o)) => Some((o, c)),
                            _ => None,
                        };
                        if let Some((o, c)) = pair {
                            if x86 && guest_base != 0 && c == guest_base {
                                teb_off[vi] = Some(o);
                            } else if c <= 0x100 {
                                teb_off[vi] = o
                                    .checked_add(c as i64)
                                    .filter(|&d| (0..=0x100).contains(&d));
                            }
                        }
                    }
                    rsp_taint[vi] = rsp_taint[ai] || rsp_taint[bi_];
                }
                Op::Bin(BinOp::Sub, a, b) => {
                    let (ai, bi_) = (a.0 as usize, b.0 as usize);
                    if let (Some(ca), Some(cb)) = (const_val[ai], const_val[bi_]) {
                        const_val[vi] = Some(ca.wrapping_sub(cb) & ty.mask());
                    }
                    if track_ro {
                        if let Some(c) = const_val[vi] {
                            addr_range[vi] = Some((c, c));
                        } else if let (Some((la, ha)), Some((lb, hb))) = (
                            range_in_block(f, a, bi, &const_val, &addr_range, &block_bound, 4),
                            range_in_block(f, b, bi, &const_val, &addr_range, &block_bound, 4),
                        ) && la >= hb
                        {
                            addr_range[vi] = Some((la - hb, ha - lb));
                        }
                    }
                    if !x86 {
                        if ty == Ty::I64
                            && let (Some(SpTrack::Guest(oa)), Some(cb)) =
                                (sp_track[ai], const_val[bi_])
                        {
                            sp_track[vi] =
                                bounded_sp_sub(oa, cb as i64, MAX_RSP_OFF).map(SpTrack::Guest);
                        }
                    } else if ty == Ty::I32 {
                        if let (Some(SpTrack::Guest(oa)), Some(cb)) = (sp_track[ai], const_val[bi_])
                            && let Some(d) = x86_signed_delta(cb)
                        {
                            sp_track[vi] = bounded_sp_sub(oa, d, MAX_ESP_OFF).map(SpTrack::Guest);
                        }
                    } else if ty == Ty::I64
                        && let (Some(SpTrack::Guest(oa) | SpTrack::Mod32(oa)), Some(cb)) =
                            (sp_track[ai], const_val[bi_])
                        && let Some(d) = x86_signed_delta(cb)
                    {
                        sp_track[vi] = bounded_sp_sub(oa, d, MAX_ESP_OFF).map(SpTrack::Mod32);
                    }
                    rsp_taint[vi] = rsp_taint[ai] || rsp_taint[bi_];
                }
                Op::Bin(BinOp::And, a, b) => {
                    let (ai, bi_) = (a.0 as usize, b.0 as usize);
                    if let (Some(ca), Some(cb)) = (const_val[ai], const_val[bi_]) {
                        const_val[vi] = Some((ca & cb) & ty.mask());
                    }
                    if track_ro {
                        let ra = range_in_block(f, a, bi, &const_val, &addr_range, &block_bound, 4);
                        let rb = range_in_block(f, b, bi, &const_val, &addr_range, &block_bound, 4);
                        let bound = match (const_val[ai], const_val[bi_], ra, rb) {
                            (Some(ca), Some(cb), _, _) => {
                                Some(((ca & cb) & ty.mask(), (ca & cb) & ty.mask()))
                            }
                            (_, Some(m), Some((_, ha)), _) => Some((0, (m & ty.mask()).min(ha))),
                            (Some(m), _, _, Some((_, hb))) => Some((0, (m & ty.mask()).min(hb))),
                            (_, Some(m), _, _) | (Some(m), _, _, _) => Some((0, m & ty.mask())),
                            _ => None,
                        };
                        addr_range[vi] = bound;
                    }
                    rsp_taint[vi] = rsp_taint[ai] || rsp_taint[bi_];
                }
                Op::Bin(BinOp::Shl, a, b) => {
                    let (ai, bi_) = (a.0 as usize, b.0 as usize);
                    if track_ro
                        && let (Some((la, ha)), Some(sh)) = (
                            range_in_block(f, a, bi, &const_val, &addr_range, &block_bound, 4),
                            const_val[bi_],
                        )
                        && sh < u64::from(ty.bits())
                        && ha <= (ty.mask() >> sh)
                    {
                        addr_range[vi] = Some((la << sh, ha << sh));
                    }
                    rsp_taint[vi] = rsp_taint[ai] || rsp_taint[bi_];
                }
                Op::Bin(BinOp::Lshr, a, b) => {
                    let (ai, bi_) = (a.0 as usize, b.0 as usize);
                    if track_ro
                        && let (Some((la, ha)), Some(sh)) = (
                            range_in_block(f, a, bi, &const_val, &addr_range, &block_bound, 4),
                            const_val[bi_],
                        )
                        && sh < u64::from(ty.bits())
                    {
                        addr_range[vi] = Some((la >> sh, ha >> sh));
                    }
                    rsp_taint[vi] = rsp_taint[ai] || rsp_taint[bi_];
                }
                Op::Bin(BinOp::Mul, a, b) => {
                    let (ai, bi_) = (a.0 as usize, b.0 as usize);
                    if let (Some(ca), Some(cb)) = (const_val[ai], const_val[bi_]) {
                        const_val[vi] = Some(ca.wrapping_mul(cb) & ty.mask());
                    }
                    if track_ro
                        && let (Some((la, ha)), Some((lb, hb))) = (
                            range_in_block(f, a, bi, &const_val, &addr_range, &block_bound, 4),
                            range_in_block(f, b, bi, &const_val, &addr_range, &block_bound, 4),
                        )
                        && let Some(hi) = ha.checked_mul(hb)
                        && hi <= ty.mask()
                    {
                        addr_range[vi] = Some((la.saturating_mul(lb), hi));
                    }
                    rsp_taint[vi] = rsp_taint[ai] || rsp_taint[bi_];
                }
                Op::Bin(BinOp::Or, a, b) => {
                    let (ai, bi_) = (a.0 as usize, b.0 as usize);
                    if let (Some(ca), Some(cb)) = (const_val[ai], const_val[bi_]) {
                        const_val[vi] = Some((ca | cb) & ty.mask());
                    }
                    if track_ro
                        && let (Some((la, ha)), Some((lb, hb))) = (
                            range_in_block(f, a, bi, &const_val, &addr_range, &block_bound, 4),
                            range_in_block(f, b, bi, &const_val, &addr_range, &block_bound, 4),
                        )
                    {
                        // For all non-negative integers x, y: max(x, y) <= (x | y) <= x + y.
                        let hi = ha.saturating_add(hb).min(ty.mask());
                        addr_range[vi] = Some((la.max(lb), hi));
                    }
                    rsp_taint[vi] = rsp_taint[ai] || rsp_taint[bi_];
                }
                Op::Select(_, a, b) => {
                    let (ai, bi_) = (a.0 as usize, b.0 as usize);
                    if track_ro
                        && let (Some((la, ha)), Some((lb, hb))) = (
                            range_in_block(f, a, bi, &const_val, &addr_range, &block_bound, 4),
                            range_in_block(f, b, bi, &const_val, &addr_range, &block_bound, 4),
                        )
                    {
                        addr_range[vi] = Some((la.min(lb), ha.max(hb)));
                    }
                    rsp_taint[vi] = rsp_taint[ai] || rsp_taint[bi_];
                }
                Op::Cast(c, a) => {
                    let ai = a.0 as usize;
                    let from = f.insts[ai].ty;
                    if let Some(ca) = const_val[ai] {
                        const_val[vi] = Some(match c {
                            Cast::Zext => ca & from.mask(),
                            Cast::Sext => sext_const(ca, from, ty),
                            Cast::Trunc => ca & ty.mask(),
                        });
                    }
                    if track_ro {
                        let ra = range_in_block(f, a, bi, &const_val, &addr_range, &block_bound, 4);
                        addr_range[vi] = match c {
                            Cast::Zext if from.bits() <= 32 => match ra {
                                Some((la, ha)) if ha <= from.mask() => Some((la, ha)),
                                _ => Some((0, from.mask())),
                            },
                            Cast::Trunc => match ra {
                                Some((la, ha)) if ha <= ty.mask() => Some((la, ha)),
                                _ if ty.bits() <= 32 => Some((0, ty.mask())),
                                _ => None,
                            },
                            Cast::Sext => match (const_val[vi], ra) {
                                (Some(v), _) => Some((v, v)),
                                (None, Some((la, ha)))
                                    if from.is_int()
                                        && from.bits() <= 64
                                        && ha < (1u64 << (from.bits() - 1)) =>
                                {
                                    Some((la, ha))
                                }
                                _ => None,
                            },
                            _ => None,
                        };
                    }
                    if x86 {
                        sp_track[vi] = match (c, from, ty, sp_track[ai]) {
                            (
                                Cast::Trunc,
                                Ty::I64,
                                Ty::I32,
                                Some(SpTrack::Guest(o) | SpTrack::Mod32(o)),
                            ) => Some(SpTrack::Guest(o)),
                            (Cast::Zext, Ty::I32, Ty::I64, Some(SpTrack::Guest(o))) => {
                                Some(SpTrack::Guest(o))
                            }
                            _ => None,
                        };
                    }
                    if relax.immutable_teb
                        && x86
                        && matches!(
                            (c, from, ty),
                            (Cast::Trunc, Ty::I64, Ty::I32) | (Cast::Zext, Ty::I32, Ty::I64)
                        )
                        && let Some(o) = teb_off[ai]
                        && (0..=0x100).contains(&o)
                    {
                        teb_off[vi] = Some(o);
                    }
                    rsp_taint[vi] = rsp_taint[ai];
                }
                Op::Load { addr, .. } => {
                    // Windows TEB.Self (`gs:[0x30]` on x64, `fs:[0x18]` on x86) returns
                    // the thread's own immutable TEB pointer (`teb_off = 0`), enabling
                    // `NtCurrentTeb()->Peb` / `UniqueThread` to prove `PROOF_IMMUTABLE_TEB`.
                    if relax.immutable_teb {
                        let self_off = if x86 { 0x18 } else { 0x30 };
                        let want_ty = if x86 { Ty::I32 } else { Ty::I64 };
                        if ty == want_ty && teb_off[addr.0 as usize] == Some(self_off) {
                            teb_off[vi] = Some(0);
                        }
                    }
                }
                Op::Store { .. }
                | Op::MaskMovQ { .. }
                | Op::Store256 { .. }
                | Op::CondLoad { .. }
                | Op::VMaskProbe { .. }
                | Op::VMaskStore { .. }
                | Op::Rmw { .. }
                | Op::Cas { .. }
                | Op::Cas128 { .. }
                | Op::Fence(_)
                | Op::GuestPc(_)
                | Op::SyncSp(_)
                | Op::Flags { .. }
                | Op::FlagsMerge { .. }
                | Op::FlagsSel { .. }
                | Op::Cond(..)
                | Op::FlagsBits(..)
                | Op::Icmp(..)
                | Op::FDenorm { .. }
                | Op::FDenorm3 { .. }
                | Op::FCheckXm { .. }
                | Op::X87Cmp { .. }
                | Op::X87CmpCond { .. }
                | Op::GetX87Ioc
                | Op::X87LeaveFp => {}
                _ => {
                    rsp_taint[vi] = op.args().any(|a| rsp_taint[a.0 as usize]);
                }
            }
        }
        // Refine unsigned bounds on single-predecessor `BrIf` edges (e.g. switch jump tables).
        if track_ro {
            propagate_edge_bounds(f, bi, &const_val, &addr_range, &preds, &mut block_bound);
        }
    }

    debug_assert!(f.stack_accesses.is_sorted());
    debug_assert!(f.ebp_accesses.is_sorted());
    debug_assert!(f.memcpy_accesses.is_sorted());
    debug_assert!(f.nontemporal_stores.is_sorted());
    f.ebp_sp_relaxed = false;
    // Pass 2: track active SP bounds, escapes, and classify every guest access.
    let mut prov = core::mem::take(&mut f.provenance);
    prov.clear();
    // Listed `/volatileMetadata` accesses that stay TSO (no allocation unless
    // `hints.volatile_ranges` lists one here).
    let mut fenced: Vec<Listed> = Vec::new();
    // Track how many predecessors have merged into each block so diamond merges
    // inherit `PROOF_LOCAL_STACK` iff every predecessor stayed unescaped with `cur_sp < 0`.
    let mut seen_preds = [0u32; 64];
    let mut seen_preds_heap: Vec<u32> = Vec::new();
    let seen_preds: &mut [u32] = if nb <= seen_preds.len() {
        &mut seen_preds[..nb]
    } else {
        seen_preds_heap.resize(nb, 0);
        &mut seen_preds_heap
    };
    if nb > 0 {
        seen_preds[0] = preds[0];
    }
    for bi in 0..nb {
        let (init_sp, mut rsp_escaped, mut pc) = if bi == 0 || seen_preds[bi] == preds[bi] {
            entry[bi].unwrap_or((None, true, f.pc))
        } else {
            (None, true, f.pc)
        };
        let mut cur_load_sp = init_sp;
        let mut cur_store_sp = init_sp;
        for k in 0..f.blocks[bi].insts.len() {
            let v = f.blocks[bi].insts[k];
            let vi = v.0 as usize;
            let ty = f.insts[vi].ty;
            let op = f.insts[vi].op;

            // Update PC, current SP bounds, and escape state.
            match op {
                Op::GuestPc(p) => {
                    pc = p;
                    let pre = if let Some(snap) = f.snapshot(p) {
                        match snap.gpr[sp_gpr.0 as usize] {
                            None => Some(0),
                            Some(r) => guest_sp_off(sp_track[r.0 as usize]),
                        }
                    } else {
                        cur_store_sp
                    };
                    let post = if x86
                        && let Some(&(_, after)) =
                            f.x86_esp_after.iter().find(|&&(epc, _)| epc == p)
                    {
                        guest_sp_off(sp_track[after.0 as usize])
                    } else {
                        pre
                    };
                    cur_load_sp = pre;
                    cur_store_sp = post;
                }
                Op::SyncSp(nrsp) => {
                    let s = guest_sp_off(sp_track[nrsp.0 as usize]);
                    cur_load_sp = s;
                    cur_store_sp = s;
                }
                Op::Store { v: val, .. } | Op::SetX87St { v: val, .. } => {
                    if rsp_taint[val.0 as usize] {
                        rsp_escaped = true;
                    }
                }
                Op::MaskMovQ { data, .. } | Op::VMaskStore { data, .. } => {
                    if rsp_taint[data.0 as usize] {
                        rsp_escaped = true;
                    }
                }
                Op::Store256 { lo, hi, .. } => {
                    if rsp_taint[lo.0 as usize] || rsp_taint[hi.0 as usize] {
                        rsp_escaped = true;
                    }
                }
                Op::Rmw { .. } | Op::Cas { .. } | Op::Cas128 { .. } | Op::SetX87Assist { .. } => {
                    rsp_escaped = true;
                }
                _ => {}
            }

            // Classify non-atomic memory accesses. Atomics and fences are never relaxed.
            // `is_vector`: V128/256-bit data or x87/XMM/MM scalar data (`fp`), the
            // accesses FEX's `VectorTSOEnabled=0` relaxes (never x87 control words).
            let access = match op {
                Op::Load { addr, fp, .. } => {
                    Some((addr, (ty.bits() / 8) as i64, true, fp || ty == Ty::V128))
                }
                Op::CondLoad { addr, .. } => Some((addr, (ty.bits() / 8) as i64, true, false)),
                Op::Store {
                    addr, v: val, fp, ..
                } => {
                    let vty = f.insts[val.0 as usize].ty;
                    Some((addr, (vty.bits() / 8) as i64, false, fp || vty == Ty::V128))
                }
                Op::MaskMovQ { addr, .. } => Some((addr, 8, false, false)),
                Op::Store256 { addr, .. } => Some((addr, 32, false, true)),
                Op::VMaskStore { addr, .. } => Some((addr, 16, false, false)),
                _ => None,
            };
            if let Some((addr, size, is_load, is_vector)) = access {
                let cur_sp = if is_load { cur_load_sp } else { cur_store_sp };
                let addr_sp_off = match sp_track[addr.0 as usize] {
                    Some(SpTrack::Host(o)) if guest_base != 0 => Some(o),
                    Some(SpTrack::Guest(o)) if guest_base == 0 => Some(o),
                    _ => None,
                };
                let local_stack = !rsp_escaped
                    && size > 0
                    && cur_sp.is_some_and(|cur| {
                        cur < 0
                            && addr_sp_off.is_some_and(|off| {
                                off >= cur && off.checked_add(size).is_some_and(|end| end <= 0)
                            })
                    });
                let readonly_span = if track_ro && is_load && size > 0 {
                    range_in_block(f, addr, bi, &const_val, &addr_range, &block_bound, 4).and_then(
                        |(lo, hi)| {
                            let glo = lo.checked_sub(guest_base)?;
                            let ghi = hi.checked_sub(guest_base)?;
                            let span = (ghi - glo).checked_add(size as u64)?;
                            find_range(hints.readonly_ranges, glo, span)?;
                            Some(AddrRange::new(glo, glo.saturating_add(span)))
                        },
                    )
                } else {
                    None
                };
                let listed = !hints.volatile_ranges.is_empty()
                    && find_range(hints.volatile_ranges, pc, 1).is_some();
                // Windows `KUSER_SHARED_DATA` (`0x7ffe_0000..0x7ffe_1000`) is
                // updated asynchronously by the kernel/wineserver using a
                // seqlock (`High1Time`/`LowPart`/`High2Time`): keep it ordered
                // even in single-thread mode so 1-thread Wine apps never tear.
                let is_kuser_shared = const_val[addr.0 as usize]
                    .and_then(|c| c.checked_sub(guest_base))
                    .is_some_and(|ga| (0x7ffe_0000..0x7ffe_1000).contains(&ga));
                let immutable_teb = relax.immutable_teb
                    && is_load
                    && size > 0
                    && teb_off[addr.0 as usize].is_some_and(|off| {
                        let Some(end) = off.checked_add(size) else {
                            return false;
                        };
                        if x86 {
                            matches!(
                                (off, end),
                                (0x18..=0x1b, 0x19..=0x1c)
                                    | (0x20..=0x23, 0x21..=0x24)
                                    | (0x24..=0x27, 0x25..=0x28)
                                    | (0x30..=0x33, 0x31..=0x34)
                            )
                        } else {
                            matches!(
                                (off, end),
                                (0x30..=0x37, 0x31..=0x38)
                                    | (0x40..=0x47, 0x41..=0x48)
                                    | (0x48..=0x4f, 0x49..=0x50)
                                    | (0x60..=0x67, 0x61..=0x68)
                            )
                        }
                    });
                let why = if let Some(ro_span) = readonly_span {
                    if !f.ro_ranges.contains(&ro_span) {
                        f.ro_ranges.push(ro_span);
                    }
                    Some(Provenance::Proof(PROOF_READONLY_PAGE))
                } else if immutable_teb {
                    Some(Provenance::Proof(PROOF_IMMUTABLE_TEB))
                } else if relax.single_thread && !is_kuser_shared {
                    Some(Provenance::Proof(PROOF_SINGLE_THREAD))
                } else if local_stack {
                    Some(Provenance::Proof(PROOF_LOCAL_STACK))
                } else if !is_load && !listed && f.nontemporal_stores.binary_search(&v).is_ok() {
                    Some(Provenance::Proof(PROOF_NONTEMPORAL))
                } else if find_range(hints.frame_ranges, pc, 1).is_some() {
                    Some(Provenance::Proof(PROOF_FRAME_SLOT))
                } else if find_range(hints.frame_derived_ranges, pc, 1).is_some() {
                    Some(Provenance::Proof(PROOF_FRAME_DERIVED))
                } else if let Some(r) = find_range(hints.metadata_ranges, pc, 1) {
                    Some(Provenance::MetadataRange {
                        start: r.start,
                        end: r.end,
                    })
                } else if let Some(r) = find_range(hints.user_ranges, pc, 1) {
                    Some(Provenance::UserRange {
                        start: r.start,
                        end: r.end,
                    })
                } else if relax.stack_tso && !listed && f.stack_accesses.binary_search(&v).is_ok() {
                    // FEX keeps a listed access TSO whatever its class.
                    Some(Provenance::StackRelaxed)
                } else if x86
                    && relax.stack_tso
                    && relax.ebp_stack_guard
                    && !listed
                    && f.ebp_accesses.binary_search(&v).is_ok()
                    && match sp_track[addr.0 as usize] {
                        Some(SpTrack::Host(_)) if guest_base != 0 => true,
                        Some(SpTrack::Guest(_)) if guest_base == 0 => true,
                        _ => false,
                    }
                {
                    // Prologue `[ebp±k]` after `mov ebp, esp`: `EBP` is proven
                    // SP-derived in-region, so it relaxes with zero runtime guard.
                    f.ebp_sp_relaxed = true;
                    Some(Provenance::StackRelaxed)
                } else if relax.memcpy_tso && !listed && f.memcpy_accesses.binary_search(&v).is_ok()
                {
                    // FEX keeps a listed access TSO whatever its class.
                    Some(Provenance::MemcpyRelaxed)
                } else if relax.vector_tso && is_vector && !listed {
                    // FEX keeps a listed access TSO whatever its class.
                    Some(Provenance::VectorRelaxed)
                } else if relax.hw_tso {
                    Some(Provenance::Proof(PROOF_HW_TSO))
                } else {
                    None
                };
                let new_ord = if let Some(why) = why {
                    prov.push(Relaxed { value: v, pc, why });
                    Ordering::Plain
                } else {
                    if listed && !relax.single_thread && !relax.hw_tso {
                        fenced.push(Listed {
                            block: bi as u32,
                            at: k as u32,
                            pc,
                            load: is_load,
                        });
                    }
                    Ordering::Tso
                };
                match &mut f.insts[vi].op {
                    Op::Load { ord, .. }
                    | Op::Store { ord, .. }
                    | Op::MaskMovQ { ord, .. }
                    | Op::Store256 { ord, .. }
                    | Op::CondLoad { ord, .. }
                    | Op::VMaskStore { ord, .. } => {
                        *ord = new_ord;
                    }
                    _ => {}
                }
            }
        }

        // Propagate stack state across edges (including diamond merges where every
        // incoming arm kept `rsp_escaped == false` and `cur_store_sp < 0`), and
        // classify RepString.
        let mut prop_edge = |ti: usize| {
            if ti <= bi || ti >= nb {
                return;
            }
            seen_preds[ti] += 1;
            entry[ti] = Some(match entry[ti] {
                None => (cur_store_sp, rsp_escaped, pc),
                Some((e_sp, e_esc, _)) => {
                    let merged_esc = e_esc || rsp_escaped;
                    let merged_sp = match (e_sp, cur_store_sp) {
                        (Some(a), Some(b)) if !merged_esc => Some(a.max(b)),
                        _ => None,
                    };
                    (merged_sp, merged_esc, pc)
                }
            });
        };
        match &mut f.blocks[bi].term {
            Some(Term::Br(t, _)) => prop_edge(t.0 as usize),
            Some(Term::BrIf { then, els, .. }) => {
                prop_edge(then.0 as usize);
                prop_edge(els.0 as usize);
            }
            Some(Term::Exit {
                kind: ExitKind::RepString { ord, pc: p, .. },
                ..
            }) => {
                let why = if relax.single_thread {
                    Some(Provenance::Proof(PROOF_SINGLE_THREAD))
                } else if let Some(r) = find_range(hints.metadata_ranges, *p, 1) {
                    Some(Provenance::MetadataRange {
                        start: r.start,
                        end: r.end,
                    })
                } else if let Some(r) = find_range(hints.user_ranges, *p, 1) {
                    Some(Provenance::UserRange {
                        start: r.start,
                        end: r.end,
                    })
                } else if relax.memcpy_tso {
                    Some(Provenance::MemcpyRelaxed)
                } else if relax.hw_tso {
                    Some(Provenance::Proof(PROOF_HW_TSO))
                } else {
                    None
                };
                if let Some(why) = why {
                    *ord = Ordering::Plain;
                    prov.push(Relaxed {
                        value: Value(0),
                        pc: *p,
                        why,
                    });
                } else {
                    *ord = Ordering::Tso;
                }
            }
            _ => {}
        }
    }
    f.provenance = prov;
    f.ebp_stack_guard = None;
    if x86
        && relax.stack_tso
        && relax.ebp_stack_guard
        && relax.immutable_teb
        && !relax.single_thread
        && !relax.hw_tso
    {
        apply_ebp_stack_guard(f, hints, &const_val, &sp_track, &preds, relax);
    }
    fence_listed(f, &fenced);
    let jt_buf = core::mem::take(&mut s.jt_buf);
    *s = Scratch {
        const_val,
        addr_range,
        block_bound,
        sp_track,
        teb_off,
        rsp_taint,
        preds,
        entry,
        jt_buf,
    };
}

/// Relax entry-`EBP` 32-bit `[ebp±k]` accesses (`Func::ebp_accesses`) to
/// `Ordering::Plain` (`StackRelaxed`) behind a flag-free, wrap-proof runtime
/// stack-bounds guard (`Func::ebp_stack_guard`).
///
/// - Only syntactic `[ebp±k]` operands (`Func::ebp_accesses`) backed by entry
///   `GetReg(EBP)` are candidates, so `lea eax, [ebp-k]; mov [eax], ...` keeps
///   `[eax]` strictly `Tso` while `[ebp±k]` in the same region relaxes.
/// - Prologues (`push ebp; mov ebp, esp`) are already relaxed with zero guard
///   in Pass 2 via `sp_track`.
/// - Epilogues (`...; leave; ret` / `pop ebp; ret`) qualify because pre-`leave`
///   `[ebp±k]` accesses use untouched `GetReg(EBP)` and post-`leave` accesses do
///   not; loop back-edges that mutate `EBP` (e.g. FPO `add ebp, 4`) stay
///   strictly disqualified.
fn apply_ebp_stack_guard(
    f: &mut Func,
    hints: &PolicyHints<'_>,
    const_val: &[Option<u64>],
    sp_track: &[Option<SpTrack>],
    preds: &[u32],
    relax: Relax,
) {
    if f.ebp_accesses.is_empty() {
        return;
    }
    const MAX_EBP_OFF: i64 = 4096;
    const EBP: Gpr = Gpr(5);
    let guest_sp_off = |t: Option<SpTrack>| match t {
        Some(SpTrack::Guest(o)) => Some(o),
        _ => None,
    };
    let n = f.insts.len();
    let nb = f.blocks.len();
    let guest_base = f.guest_base;
    let rbp_idx = EBP.0 as usize;
    let sp_idx = crate::state::X86_ESP;

    // 1. Disqualify if any atomic/fence exists, or if a loop back-edge mutates
    //    `EBP` (e.g. FPO `add ebp, 4`) or moves `ESP` away from entry. Also
    //    compute `in_loop[bi]` (blocks that can reach a back-edge to `f.pc`) so
    //    post-loop `[ebp±k]` loads alone never pay for a loop preheader guard.
    let mut in_loop = alloc::vec![false; nb];
    let mut saw_get_ebp = false;
    for (bi, b) in f.blocks.iter().enumerate() {
        for &v in &b.insts {
            match f.op(v) {
                Op::GetReg(EBP) => saw_get_ebp = true,
                Op::Rmw { .. } | Op::Cas { .. } | Op::Cas128 { .. } | Op::Fence(_) => return,
                _ => {}
            }
        }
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
            in_loop[bi] = true;
            if let Some(v) = state.gpr[rbp_idx]
                && f.op(v) != Op::GetReg(EBP)
            {
                return;
            }
            if let Some(sv) = state.gpr[sp_idx]
                && guest_sp_off(sp_track[sv.0 as usize]) != Some(0)
            {
                return;
            }
        }
    }
    if !saw_get_ebp {
        return;
    }
    for bi in (0..nb).rev() {
        if in_loop[bi] {
            continue;
        }
        let reaches = match &f.blocks[bi].term {
            Some(Term::Br(t, _)) => (t.0 as usize) < nb && in_loop[t.0 as usize],
            Some(Term::BrIf { then, els, .. }) => {
                ((then.0 as usize) < nb && in_loop[then.0 as usize])
                    || ((els.0 as usize) < nb && in_loop[els.0 as usize])
            }
            _ => false,
        };
        if reaches {
            in_loop[bi] = true;
        }
    }

    // 2. Track affine entry-`GetReg(EBP) + const` values (mirroring `sp_track`).
    //    Any `[ebp±k]` after `pop ebp`/`leave`/`mov ebp, ...` derives from the
    //    new `EBP` value (not `GetReg(EBP)`), so `ebp_track` stays `None` (`Tso`).
    let mut ebp_track: Vec<Option<SpTrack>> = alloc::vec![None; n];
    for b in &f.blocks {
        for &v in &b.insts {
            let vi = v.0 as usize;
            let ty = f.insts[vi].ty;
            match f.insts[vi].op {
                Op::GetReg(EBP) => {
                    ebp_track[vi] = Some(SpTrack::Guest(0));
                }
                Op::Bin(BinOp::Add, a, b) => {
                    let (ai, bi_) = (a.0 as usize, b.0 as usize);
                    if ty == Ty::I32 {
                        let pair =
                            match (ebp_track[ai], const_val[bi_], const_val[ai], ebp_track[bi_]) {
                                (Some(SpTrack::Guest(o)), Some(c), _, _) => Some((o, c)),
                                (_, _, Some(c), Some(SpTrack::Guest(o))) => Some((o, c)),
                                _ => None,
                            };
                        if let Some((o, c)) = pair
                            && let Some(d) = x86_signed_delta(c)
                        {
                            ebp_track[vi] = bounded_sp_add(o, d, MAX_EBP_OFF).map(SpTrack::Guest);
                        }
                    } else if ty == Ty::I64 {
                        let pair =
                            match (ebp_track[ai], const_val[bi_], const_val[ai], ebp_track[bi_]) {
                                (Some(t), Some(c), _, _) => Some((t, c)),
                                (_, _, Some(c), Some(t)) => Some((t, c)),
                                _ => None,
                            };
                        if let Some((t, c)) = pair {
                            ebp_track[vi] = match t {
                                SpTrack::Guest(o) if guest_base != 0 && c == guest_base => {
                                    Some(SpTrack::Host(o))
                                }
                                SpTrack::Host(o) if c <= MAX_EBP_OFF as u64 => {
                                    bounded_sp_add(o, c as i64, MAX_EBP_OFF).map(SpTrack::Host)
                                }
                                SpTrack::Guest(o) if c <= MAX_EBP_OFF as u64 => {
                                    bounded_sp_add(o, c as i64, MAX_EBP_OFF).map(SpTrack::Guest)
                                }
                                SpTrack::Guest(o) | SpTrack::Mod32(o) => x86_signed_delta(c)
                                    .and_then(|d| bounded_sp_add(o, d, MAX_EBP_OFF))
                                    .map(SpTrack::Mod32),
                                SpTrack::Host(_) => None,
                            };
                        }
                    }
                }
                Op::Bin(BinOp::Sub, a, b) => {
                    let (ai, bi_) = (a.0 as usize, b.0 as usize);
                    if ty == Ty::I32 {
                        if let (Some(SpTrack::Guest(oa)), Some(cb)) =
                            (ebp_track[ai], const_val[bi_])
                            && let Some(d) = x86_signed_delta(cb)
                        {
                            ebp_track[vi] = bounded_sp_sub(oa, d, MAX_EBP_OFF).map(SpTrack::Guest);
                        }
                    } else if ty == Ty::I64
                        && let (Some(SpTrack::Guest(oa) | SpTrack::Mod32(oa)), Some(cb)) =
                            (ebp_track[ai], const_val[bi_])
                        && let Some(d) = x86_signed_delta(cb)
                    {
                        ebp_track[vi] = bounded_sp_sub(oa, d, MAX_EBP_OFF).map(SpTrack::Mod32);
                    }
                }
                Op::Cast(c, a) => {
                    let ai = a.0 as usize;
                    let from = f.insts[ai].ty;
                    ebp_track[vi] = match (c, from, ty, ebp_track[ai]) {
                        (
                            Cast::Trunc,
                            Ty::I64,
                            Ty::I32,
                            Some(SpTrack::Guest(o) | SpTrack::Mod32(o)),
                        ) => Some(SpTrack::Guest(o)),
                        (Cast::Zext, Ty::I32, Ty::I64, Some(SpTrack::Guest(o))) => {
                            Some(SpTrack::Guest(o))
                        }
                        _ => None,
                    };
                }
                _ => {}
            }
        }
    }

    // 3. Track exact upper bound on guest `ESP` (`esp_entry`) across all paths
    //    and collect candidate `[ebp±k]` TSO accesses in `Func::ebp_accesses`.
    let mut esp_entry: Vec<Option<i64>> = alloc::vec![None; nb];
    let mut esp_seen: Vec<u32> = alloc::vec![0; nb];
    let mut pc_entry: Vec<u64> = alloc::vec![f.pc; nb];
    if nb > 0 {
        esp_entry[0] = Some(0);
        esp_seen[0] = preds[0];
    }
    let mut cands: Vec<(Value, u64, bool, bool)> = Vec::new();
    let mut min_off: i64 = 0;
    let mut max_end: i64 = 0;
    let mut max_esp_up: i64 = 0;
    for bi in 0..nb {
        let mut cur_load_sp = if bi == 0 || esp_seen[bi] == preds[bi] {
            esp_entry[bi]
        } else {
            None
        };
        let mut cur_store_sp = cur_load_sp;
        let mut pc = pc_entry[bi];
        for &v in &f.blocks[bi].insts {
            let vi = v.0 as usize;
            let ty = f.insts[vi].ty;
            let op = f.insts[vi].op;
            match op {
                Op::GuestPc(p) => {
                    pc = p;
                    let pre = if let Some(snap) = f.snapshot(p) {
                        match snap.gpr[sp_idx] {
                            None => Some(0),
                            Some(r) => guest_sp_off(sp_track[r.0 as usize]),
                        }
                    } else {
                        cur_store_sp
                    };
                    let post = if let Some(&(_, after)) =
                        f.x86_esp_after.iter().find(|&&(epc, _)| epc == p)
                    {
                        guest_sp_off(sp_track[after.0 as usize])
                    } else {
                        pre
                    };
                    cur_load_sp = pre;
                    cur_store_sp = post;
                }
                Op::SyncSp(nrsp) => {
                    let s = guest_sp_off(sp_track[nrsp.0 as usize]);
                    cur_load_sp = s;
                    cur_store_sp = s;
                }
                _ => {}
            }
            let access = match op {
                Op::Load { addr, ord, .. } => Some((addr, (ty.bits() / 8) as i64, true, ord)),
                Op::CondLoad { addr, ord, .. } => Some((addr, (ty.bits() / 8) as i64, true, ord)),
                Op::Store {
                    addr, v: val, ord, ..
                } => Some((
                    addr,
                    (f.insts[val.0 as usize].ty.bits() / 8) as i64,
                    false,
                    ord,
                )),
                Op::MaskMovQ { addr, ord, .. } => Some((addr, 8, false, ord)),
                Op::Store256 { addr, ord, .. } => Some((addr, 32, false, ord)),
                Op::VMaskStore { addr, ord, .. } => Some((addr, 16, false, ord)),
                _ => None,
            };
            if let Some((addr, size, is_load, ord)) = access
                && ord == Ordering::Tso
                && size > 0
                && f.ebp_accesses.binary_search(&v).is_ok()
            {
                let off_opt = match ebp_track[addr.0 as usize] {
                    Some(SpTrack::Host(o)) if guest_base != 0 => Some(o),
                    Some(SpTrack::Guest(o)) if guest_base == 0 => Some(o),
                    _ => None,
                };
                if let Some(off) = off_opt {
                    let listed = !hints.volatile_ranges.is_empty()
                        && find_range(hints.volatile_ranges, pc, 1).is_some();
                    if listed {
                        continue;
                    }
                    let Some(cur_sp) = (if is_load { cur_load_sp } else { cur_store_sp }) else {
                        return;
                    };
                    let end = match off.checked_add(size) {
                        Some(e)
                            if (-MAX_EBP_OFF..=MAX_EBP_OFF).contains(&off)
                                && (-MAX_EBP_OFF..=MAX_EBP_OFF).contains(&e) =>
                        {
                            e
                        }
                        _ => return,
                    };
                    if cur_sp > MAX_EBP_OFF {
                        return;
                    }
                    min_off = min_off.min(off);
                    max_end = max_end.max(end);
                    max_esp_up = max_esp_up.max(cur_sp.max(0));
                    cands.push((v, pc, !is_load, in_loop[bi]));
                }
            }
        }
        let mut prop = |ti: usize| {
            if ti <= bi || ti >= nb {
                return;
            }
            if esp_seen[ti] == 0 {
                esp_entry[ti] = cur_store_sp;
                pc_entry[ti] = pc;
            } else {
                esp_entry[ti] = match (esp_entry[ti], cur_store_sp) {
                    (Some(a), Some(b)) => Some(a.max(b)),
                    _ => None,
                };
            }
            esp_seen[ti] += 1;
        };
        match &f.blocks[bi].term {
            Some(Term::Br(t, _)) => prop(t.0 as usize),
            Some(Term::BrIf { then, els, .. }) => {
                prop(then.0 as usize);
                prop(els.0 as usize);
            }
            _ => {}
        }
    }

    let any_store = cands.iter().any(|&(_, _, is_store, _)| is_store);
    let any_in_loop = cands.iter().any(|&(_, _, _, in_l)| in_l);
    let profitable = any_store || (relax.in_region_loops && any_in_loop) || cands.len() >= 3;
    if !profitable {
        return;
    }
    f.ebp_stack_guard = Some(crate::ir::EbpStackGuard {
        min_off: min_off as i32,
        max_end: max_end as i32,
        max_esp_up: max_esp_up as i32,
    });
    for (v, pc, _, _) in cands {
        match &mut f.insts[v.0 as usize].op {
            Op::Load { ord, .. }
            | Op::Store { ord, .. }
            | Op::CondLoad { ord, .. }
            | Op::MaskMovQ { ord, .. }
            | Op::Store256 { ord, .. }
            | Op::VMaskStore { ord, .. } => {
                *ord = Ordering::Plain;
            }
            _ => {}
        }
        f.provenance.push(Relaxed {
            value: v,
            pc,
            why: Provenance::StackRelaxed,
        });
    }
}

/// Static read-only jump-table detection (`B1a`): after IR optimization, scan
/// `ExitKind::Indirect(target)` exits fed by a `PROOF_READONLY_PAGE` plain load
/// of affine address `table_base + idx * stride` (`stride ∈ {4, 8}`,
/// `0 <= idx <= K_max`, `1 <= N <= 512`, `unique_targets <= 64`,
/// `total_exits + unique_targets <= 384`), read the `N` entries via `read_ro`,
/// validate canonical targets, record `[table_base, table_end)` in
/// `f.ro_ranges`, and populate `f.jump_tables`.
#[inline(never)]
pub fn detect_jump_tables(
    f: &mut Func,
    hints: &PolicyHints<'_>,
    read_ro: Option<crate::ReadRoFn<'_>>,
    s: &mut Scratch,
) {
    const MAX_JT_CASES: u64 = 512;
    const MAX_JT_UNIQUE: usize = 64;
    const MAX_TOTAL_EXITS: usize = 384;
    f.jump_tables.clear();
    let Some(read_ro) = read_ro else {
        return;
    };
    if hints.readonly_ranges.is_empty()
        || !f
            .provenance
            .iter()
            .any(|r| r.why == Provenance::Proof(PROOF_READONLY_PAGE))
        || !f.blocks.iter().any(|b| {
            matches!(
                b.term,
                Some(Term::Exit {
                    kind: ExitKind::Indirect(_),
                    ..
                })
            )
        })
    {
        return;
    }

    let n = f.insts.len();
    let nb = f.blocks.len();
    let x86 = f.x86;
    let guest_base = if x86 { f.guest_base } else { 0 };

    let mut const_val: Vec<Option<u64>> = filled(&mut s.const_val, n, None);
    let mut addr_range: Vec<Option<(u64, u64)>> = filled(&mut s.addr_range, n, None);
    let mut block_bound: Vec<BlockBounds> = filled(&mut s.block_bound, nb, [None; 4]);
    let mut preds = filled(&mut s.preds, nb, 0u32);
    for b in &f.blocks {
        if let Some(t) = &b.term {
            for succ in t.succs() {
                if (succ.0 as usize) < nb {
                    preds[succ.0 as usize] += 1;
                }
            }
        }
    }

    for bi in 0..nb {
        if !f.blocks[bi].params.is_empty() {
            for (pi, &p) in f.blocks[bi].params.iter().enumerate() {
                let mut seen_br = 0u32;
                let mut acc: Option<(u64, u64)> = None;
                let mut ro_ok = true;
                for pred in 0..bi {
                    if let Some(Term::Br(t, args)) = &f.blocks[pred].term
                        && t.0 as usize == bi
                    {
                        seen_br += 1;
                        let Some(&a) = args.get(pi) else {
                            ro_ok = false;
                            break;
                        };
                        if let Some((la, ha)) =
                            range_in_block(f, a, pred, &const_val, &addr_range, &block_bound, 4)
                        {
                            acc = Some(match acc {
                                None => (la, ha),
                                Some((cl, ch)) => (cl.min(la), ch.max(ha)),
                            });
                        } else {
                            ro_ok = false;
                        }
                    }
                }
                if ro_ok && seen_br > 0 && seen_br == preds[bi] {
                    addr_range[p.0 as usize] = acc;
                }
            }
        }
        for &v in &f.blocks[bi].insts {
            let vi = v.0 as usize;
            let ty = f.insts[vi].ty;
            match f.insts[vi].op {
                Op::Const(c) => {
                    const_val[vi] = Some(c);
                    addr_range[vi] = Some((c, c));
                }
                Op::Bin(BinOp::Add, a, b) => {
                    let (ai, bi_) = (a.0 as usize, b.0 as usize);
                    if let (Some(ca), Some(cb)) = (const_val[ai], const_val[bi_]) {
                        const_val[vi] = Some(ca.wrapping_add(cb) & ty.mask());
                    }
                    if let (Some((la, ha)), Some((lb, hb))) = (
                        range_in_block(f, a, bi, &const_val, &addr_range, &block_bound, 4),
                        range_in_block(f, b, bi, &const_val, &addr_range, &block_bound, 4),
                    ) && let Some(hi) = ha.checked_add(hb)
                        && hi <= ty.mask()
                    {
                        addr_range[vi] = Some((la + lb, hi));
                    }
                }
                Op::Bin(BinOp::Sub, a, b) => {
                    let (ai, bi_) = (a.0 as usize, b.0 as usize);
                    if let (Some(ca), Some(cb)) = (const_val[ai], const_val[bi_]) {
                        const_val[vi] = Some(ca.wrapping_sub(cb) & ty.mask());
                    }
                    if let Some(c) = const_val[vi] {
                        addr_range[vi] = Some((c, c));
                    } else if let (Some((la, ha)), Some((lb, hb))) = (
                        range_in_block(f, a, bi, &const_val, &addr_range, &block_bound, 4),
                        range_in_block(f, b, bi, &const_val, &addr_range, &block_bound, 4),
                    ) && la >= hb
                    {
                        addr_range[vi] = Some((la - hb, ha - lb));
                    }
                }
                Op::Bin(BinOp::And, a, b) => {
                    let (ai, bi_) = (a.0 as usize, b.0 as usize);
                    if let (Some(ca), Some(cb)) = (const_val[ai], const_val[bi_]) {
                        const_val[vi] = Some((ca & cb) & ty.mask());
                    }
                    let ra = range_in_block(f, a, bi, &const_val, &addr_range, &block_bound, 4);
                    let rb = range_in_block(f, b, bi, &const_val, &addr_range, &block_bound, 4);
                    addr_range[vi] = match (const_val[ai], const_val[bi_], ra, rb) {
                        (Some(ca), Some(cb), _, _) => {
                            Some(((ca & cb) & ty.mask(), (ca & cb) & ty.mask()))
                        }
                        (_, Some(m), Some((_, ha)), _) => Some((0, (m & ty.mask()).min(ha))),
                        (Some(m), _, _, Some((_, hb))) => Some((0, (m & ty.mask()).min(hb))),
                        (_, Some(m), _, _) | (Some(m), _, _, _) => Some((0, m & ty.mask())),
                        _ => None,
                    };
                }
                Op::Bin(BinOp::Shl, a, b) => {
                    let (ai, bi_) = (a.0 as usize, b.0 as usize);
                    if let (Some(ca), Some(sh)) = (const_val[ai], const_val[bi_])
                        && sh < u64::from(ty.bits())
                    {
                        const_val[vi] = Some(ca.wrapping_shl(sh as u32) & ty.mask());
                    }
                    if let (Some((la, ha)), Some(sh)) = (
                        range_in_block(f, a, bi, &const_val, &addr_range, &block_bound, 4),
                        const_val[bi_],
                    ) && sh < u64::from(ty.bits())
                        && ha <= (ty.mask() >> sh)
                    {
                        addr_range[vi] = Some((la << sh, ha << sh));
                    }
                }
                Op::Bin(BinOp::Lshr, a, b) => {
                    let (ai, bi_) = (a.0 as usize, b.0 as usize);
                    if let (Some(ca), Some(sh)) = (const_val[ai], const_val[bi_])
                        && sh < u64::from(ty.bits())
                    {
                        const_val[vi] = Some((ca & ty.mask()) >> sh);
                    }
                    if let (Some((la, ha)), Some(sh)) = (
                        range_in_block(f, a, bi, &const_val, &addr_range, &block_bound, 4),
                        const_val[bi_],
                    ) && sh < u64::from(ty.bits())
                    {
                        addr_range[vi] = Some((la >> sh, ha >> sh));
                    }
                }
                Op::Bin(BinOp::Mul, a, b) => {
                    let (ai, bi_) = (a.0 as usize, b.0 as usize);
                    if let (Some(ca), Some(cb)) = (const_val[ai], const_val[bi_]) {
                        const_val[vi] = Some(ca.wrapping_mul(cb) & ty.mask());
                    }
                    if let (Some((la, ha)), Some((lb, hb))) = (
                        range_in_block(f, a, bi, &const_val, &addr_range, &block_bound, 4),
                        range_in_block(f, b, bi, &const_val, &addr_range, &block_bound, 4),
                    ) && let Some(hi) = ha.checked_mul(hb)
                        && hi <= ty.mask()
                    {
                        addr_range[vi] = Some((la.saturating_mul(lb), hi));
                    }
                }
                Op::Bin(BinOp::Or, a, b) => {
                    let (ai, bi_) = (a.0 as usize, b.0 as usize);
                    if let (Some(ca), Some(cb)) = (const_val[ai], const_val[bi_]) {
                        const_val[vi] = Some((ca | cb) & ty.mask());
                    }
                    if let (Some((la, ha)), Some((lb, hb))) = (
                        range_in_block(f, a, bi, &const_val, &addr_range, &block_bound, 4),
                        range_in_block(f, b, bi, &const_val, &addr_range, &block_bound, 4),
                    ) {
                        let hi = ha.saturating_add(hb).min(ty.mask());
                        addr_range[vi] = Some((la.max(lb), hi));
                    }
                }
                Op::Select(_, a, b) => {
                    if let (Some((la, ha)), Some((lb, hb))) = (
                        range_in_block(f, a, bi, &const_val, &addr_range, &block_bound, 4),
                        range_in_block(f, b, bi, &const_val, &addr_range, &block_bound, 4),
                    ) {
                        addr_range[vi] = Some((la.min(lb), ha.max(hb)));
                    }
                }
                Op::Cast(c, a) => {
                    let ai = a.0 as usize;
                    let from = f.insts[ai].ty;
                    if let Some(ca) = const_val[ai] {
                        const_val[vi] = Some(match c {
                            Cast::Zext => ca & from.mask(),
                            Cast::Sext => sext_const(ca, from, ty),
                            Cast::Trunc => ca & ty.mask(),
                        });
                    }
                    let ra = range_in_block(f, a, bi, &const_val, &addr_range, &block_bound, 4);
                    addr_range[vi] = match c {
                        Cast::Zext if from.bits() <= 32 => match ra {
                            Some((la, ha)) if ha <= from.mask() => Some((la, ha)),
                            _ => Some((0, from.mask())),
                        },
                        Cast::Trunc => match ra {
                            Some((la, ha)) if ha <= ty.mask() => Some((la, ha)),
                            _ if ty.bits() <= 32 => Some((0, ty.mask())),
                            _ => None,
                        },
                        Cast::Sext => match (const_val[vi], ra) {
                            (Some(v), _) => Some((v, v)),
                            (None, Some((la, ha)))
                                if from.is_int()
                                    && from.bits() <= 64
                                    && ha < (1u64 << (from.bits() - 1)) =>
                            {
                                Some((la, ha))
                            }
                            _ => None,
                        },
                        _ => None,
                    };
                }
                _ => {}
            }
        }
        propagate_edge_bounds(f, bi, &const_val, &addr_range, &preds, &mut block_bound);
    }

    let mut cur_exits = 0usize;
    for b in &f.blocks {
        if let Some(Term::Exit { kind, .. }) = &b.term {
            cur_exits += match *kind {
                ExitKind::Direct { .. } | ExitKind::CallIndirect { .. } => 1,
                ExitKind::CallDirect { .. } | ExitKind::RepString { .. } => 2,
                ExitKind::Indirect(_) | ExitKind::Ret(_) | ExitKind::Trap { .. } => 0,
            };
        }
    }

    #[derive(Clone, Copy)]
    enum JtTarget {
        Abs32(Value),
        Load64(Value),
        Rel32Sext(Value, u64),
        Rel32Zext(Value, u64),
    }

    type AffineAddr = (u64, Option<(Value, u64)>, bool);

    fn extract_affine(
        f: &Func,
        const_val: &[Option<u64>],
        v: Value,
        depth: u8,
    ) -> Option<AffineAddr> {
        if depth == 0 {
            return None;
        }
        if let Some(c) = const_val[v.0 as usize] {
            return Some((c, None, false));
        }
        match f.insts[v.0 as usize].op {
            Op::Bin(BinOp::Shl, a, k) => {
                let sh = const_val[k.0 as usize]?;
                if matches!(sh, 2 | 3) {
                    Some((0, Some((a, 1u64 << sh)), false))
                } else {
                    None
                }
            }
            Op::Bin(BinOp::Mul, a, b) => {
                if let Some(s) = const_val[b.0 as usize]
                    && matches!(s, 4 | 8)
                {
                    Some((0, Some((a, s)), false))
                } else if let Some(s) = const_val[a.0 as usize]
                    && matches!(s, 4 | 8)
                {
                    Some((0, Some((b, s)), false))
                } else {
                    None
                }
            }
            Op::Bin(BinOp::Add, a, b) => {
                let (c, other) = if let Some(ca) = const_val[a.0 as usize] {
                    (ca, b)
                } else {
                    let cb = const_val[b.0 as usize]?;
                    (cb, a)
                };
                let (b0, term, t32) = extract_affine(f, const_val, other, depth - 1)?;
                let sum = if f.insts[v.0 as usize].ty == Ty::I32 {
                    b0.wrapping_add(c) & 0xffff_ffff
                } else {
                    b0.wrapping_add(c)
                };
                Some((sum, term, t32 || f.insts[v.0 as usize].ty == Ty::I32))
            }
            Op::Cast(Cast::Zext, inner)
                if f.insts[v.0 as usize].ty == Ty::I64
                    && f.insts[inner.0 as usize].ty == Ty::I32 =>
            {
                let src = match f.insts[inner.0 as usize].op {
                    Op::Cast(Cast::Trunc, x) if f.insts[x.0 as usize].ty == Ty::I64 => x,
                    _ => inner,
                };
                let (b0, term, _) = extract_affine(f, const_val, src, depth - 1)?;
                Some((b0 & 0xffff_ffff, term, true))
            }
            _ => None,
        }
    }

    let mut buf = core::mem::take(&mut s.jt_buf);
    for bi in 0..nb {
        let Some(Term::Exit {
            kind: ExitKind::Indirect(mut target),
            ..
        }) = f.blocks[bi].term
        else {
            continue;
        };
        // Unwrap redundant `Zext(Trunc(x, I32), I64)` around an x86-32 abs32 target.
        if x86
            && let Op::Cast(Cast::Zext, t32) = f.insts[target.0 as usize].op
            && f.insts[t32.0 as usize].ty == Ty::I32
            && let Op::Cast(Cast::Trunc, inner) = f.insts[t32.0 as usize].op
            && let Op::Cast(Cast::Zext, l) = f.insts[inner.0 as usize].op
            && f.insts[l.0 as usize].ty == Ty::I32
        {
            target = inner;
        }
        let jt_target = match f.insts[target.0 as usize].op {
            Op::Load { .. } if f.insts[target.0 as usize].ty == Ty::I64 => {
                Some(JtTarget::Load64(target))
            }
            Op::Cast(Cast::Zext, l)
                if f.insts[l.0 as usize].ty == Ty::I32
                    && matches!(f.insts[l.0 as usize].op, Op::Load { .. }) =>
            {
                Some(JtTarget::Abs32(l))
            }
            Op::Bin(BinOp::Add, a, b) if f.insts[target.0 as usize].ty == Ty::I64 => {
                let pair = if let Some(c) = const_val[a.0 as usize] {
                    Some((c, b))
                } else {
                    const_val[b.0 as usize].map(|c| (c, a))
                };
                pair.and_then(|(base2, other)| match f.insts[other.0 as usize].op {
                    Op::Cast(Cast::Sext, l)
                        if f.insts[l.0 as usize].ty == Ty::I32
                            && matches!(f.insts[l.0 as usize].op, Op::Load { .. }) =>
                    {
                        Some(JtTarget::Rel32Sext(l, base2))
                    }
                    Op::Cast(Cast::Zext, l)
                        if f.insts[l.0 as usize].ty == Ty::I32
                            && matches!(f.insts[l.0 as usize].op, Op::Load { .. }) =>
                    {
                        Some(JtTarget::Rel32Zext(l, base2))
                    }
                    _ => None,
                })
            }
            _ => None,
        };
        let Some(jt_target) = jt_target else {
            continue;
        };
        let (load_v, want_stride) = match jt_target {
            JtTarget::Abs32(l) | JtTarget::Rel32Sext(l, _) | JtTarget::Rel32Zext(l, _) => (l, 4u64),
            JtTarget::Load64(l) => (l, 8u64),
        };
        let Op::Load {
            addr,
            ord: Ordering::Plain,
            ..
        } = f.insts[load_v.0 as usize].op
        else {
            continue;
        };
        if !f
            .provenance
            .iter()
            .any(|r| r.value == load_v && r.why == Provenance::Proof(PROOF_READONLY_PAGE))
        {
            continue;
        }
        let Some((host_base, Some((idx, stride)), trunc32)) =
            extract_affine(f, &const_val, addr, 8)
        else {
            continue;
        };
        if stride != want_stride {
            continue;
        }
        let Some(table_base) = host_base.checked_sub(guest_base) else {
            continue;
        };
        let Some((_, k_max)) = range_in_block(f, idx, bi, &const_val, &addr_range, &block_bound, 4)
        else {
            continue;
        };
        if k_max >= MAX_JT_CASES {
            continue;
        }
        let cases = (k_max + 1) as usize;
        let byte_len = (cases as u64) * stride;
        let Some(table_end) = table_base.checked_add(byte_len) else {
            continue;
        };
        if (x86 || trunc32) && table_end > (1u64 << 32) {
            continue;
        }
        if find_range(hints.readonly_ranges, table_base, byte_len).is_none() {
            continue;
        }
        if buf.len() < byte_len as usize {
            buf.resize(byte_len as usize, 0);
        }
        let slice = &mut buf[..byte_len as usize];
        if !read_ro(table_base, slice) {
            continue;
        }
        let mut targets = Vec::with_capacity(cases);
        let mut unique = Vec::new();
        let mut ok = true;
        for i in 0..cases {
            let off = i * (stride as usize);
            let g = match jt_target {
                JtTarget::Abs32(_) => {
                    u32::from_le_bytes(slice[off..off + 4].try_into().unwrap()) as u64
                }
                JtTarget::Load64(_) => u64::from_le_bytes(slice[off..off + 8].try_into().unwrap()),
                JtTarget::Rel32Sext(_, base2) => {
                    let rel = i32::from_le_bytes(slice[off..off + 4].try_into().unwrap()) as i64;
                    base2.wrapping_add(rel as u64)
                }
                JtTarget::Rel32Zext(_, base2) => {
                    let rel = u32::from_le_bytes(slice[off..off + 4].try_into().unwrap()) as u64;
                    base2.wrapping_add(rel)
                }
            };
            let canonical = if x86 {
                g < (1u64 << 32)
            } else {
                ((g as i64) << 16 >> 16) as u64 == g
            };
            if !canonical {
                ok = false;
                break;
            }
            if !unique.contains(&g) {
                if unique.len() >= MAX_JT_UNIQUE {
                    ok = false;
                    break;
                }
                unique.push(g);
            }
            targets.push(g);
        }
        if !ok || cur_exits + unique.len() > MAX_TOTAL_EXITS {
            continue;
        }
        let table_range = AddrRange::new(table_base, table_end);
        if !f.ro_ranges.contains(&table_range) {
            f.ro_ranges.push(table_range);
        }
        f.jump_tables.push(JumpTable {
            block: Block(bi as u32),
            load: load_v,
            idx,
            targets,
            table_range,
        });
        cur_exits += unique.len();
    }

    s.jt_buf = buf;
    s.const_val = const_val;
    s.addr_range = addr_range;
    s.block_bound = block_bound;
    s.preds = preds;
}

/// A listed `/volatileMetadata` access kept `Tso` (see [`fence_listed`]).
#[derive(Clone, Copy, Debug)]
struct Listed {
    block: u32,
    /// Index in the block's `insts`.
    at: u32,
    pc: u64,
    load: bool,
}

/// FEX patch 0002 (`ForceEnabledFenced`) for the listed accesses in `fenced`
/// (ascending block, index): per guest instruction, a load fence before its
/// first listed load and a store fence after its last listed store. Inside
/// a relaxed range that restores x86's order between a listed access and the
/// plain ones around it: an earlier load can't complete after a listed load
/// (`ldapr` orders only later accesses) and a later store can't become
/// visible before a listed store (`stlr` orders only earlier ones). Atomics
/// stay as they are (sequentially consistent already); `REP` string ops are
/// not fenced, as in FEX.
fn fence_listed(f: &mut Func, fenced: &[Listed]) {
    let mut i = 0;
    while i < fenced.len() {
        let block = fenced[i].block;
        let mut j = i;
        while j < fenced.len() && fenced[j].block == block {
            j += 1;
        }
        // `(index, fence before it?)`: before = load fence, after = store fence.
        let mut marks: Vec<(u32, bool)> = Vec::new();
        let group = &fenced[i..j];
        let mut g = 0;
        while g < group.len() {
            let pc = group[g].pc;
            let mut h = g;
            while h < group.len() && group[h].pc == pc {
                h += 1;
            }
            let ins = &group[g..h];
            if let Some(first_load) = ins.iter().find(|a| a.load) {
                marks.push((first_load.at, true));
            }
            if let Some(last_store) = ins.iter().rev().find(|a| !a.load) {
                marks.push((last_store.at, false));
            }
            g = h;
        }
        let old = core::mem::take(&mut f.blocks[block as usize].insts);
        let mut insts = Vec::with_capacity(old.len() + marks.len());
        for (k, &v) in old.iter().enumerate() {
            let k = k as u32;
            if marks.contains(&(k, true)) {
                insts.push(f.make(Op::Fence(Fence::Load), Ty::Unit));
            }
            insts.push(v);
            if marks.contains(&(k, false)) {
                insts.push(f.make(Op::Fence(Fence::Store), Ty::Unit));
            }
        }
        f.blocks[block as usize].insts = insts;
        i = j;
    }
}

/// Give every `Tso` access whose address is known to be misaligned
/// [`Ordering::TsoSplit`] up front, the form [`split`] gives it after a fault.
/// Known: a translation-time constant (RIP-relative and `moffs` operands), or
/// in 64-bit mode RSP plus constants, taking RSP as 8-byte aligned: entry RSP
/// and its copies, and the base of any [`Func::stack_accesses`] operand (RSP
/// may have come from memory, `mov rsp, [rsp]`). Splitting is correct at any
/// address, so a wrong guess only costs a barrier (or the old fault).
///
/// A misaligned acquire/release (`ldapr`/`ldapur`/`stlr`/`stlur`) takes an
/// alignment fault on its first run (runtime spec §5.4). In ARM64EC guest
/// RSP is the hardware SP, so Wine delivers that fault on the guest stack:
/// its ARM64 and x64 exception frames overwrite about 0x610 bytes below RSP
/// that x86 code may still be using. Denuvo (Jurassic World Evolution 2)
/// keeps a key at `[rsp-0x548]` across a misaligned
/// `mov rbx, [rip-0x910176]` (and, under `Policy::Strict`,
/// `xor rdi, [rsp-0x5dc]`) and crashed on reading it back. FEX keeps
/// guest RSP in `x23` and SP on its emulator stack, so its faults never
/// touch the guest stack
/// (`FEXCore/Source/Interface/Core/ArchHelpers/Arm64Emitter.cpp:123-124`).
pub fn split_const(f: &mut Func) {
    split_const_for(f, false);
}

/// [`split_const`], with `FEAT_LSE2` 16-byte single-copy granule awareness:
/// on `lse2` hosts `ldapur`/`stlur` never fault unless an access crosses a
/// 16-byte boundary, so only split known granule-crossing addresses (exact
/// `mod 16` for constants/shifts; `mod 8` when trusting 8-byte-aligned x64 RSP).
pub fn split_const_for(f: &mut Func, lse2: bool) {
    for bi in 0..f.blocks.len() {
        for k in 0..f.blocks[bi].insts.len() {
            let v = f.blocks[bi].insts[k];
            let (addr, bytes) = match f.insts[v.0 as usize].op {
                Op::Load {
                    addr,
                    ord: Ordering::Tso,
                    ..
                }
                | Op::CondLoad {
                    addr,
                    ord: Ordering::Tso,
                    ..
                } => (addr, f.ty(v).bits() / 8),
                Op::Store {
                    addr,
                    v: x,
                    ord: Ordering::Tso,
                    ..
                } => (addr, f.ty(x).bits() / 8),
                _ => continue,
            };
            // Bytes never misalign; V128 lowering checks 16-byte alignment itself.
            if !(2..=8).contains(&bytes) {
                continue;
            }
            let crosses = if lse2 {
                let mut g0 = 0u8;
                if let Some(r16) = low_bits_mod(f, addr, 8, &mut g0, false, 15) {
                    r16 + u64::from(bytes) > 16
                } else {
                    let mut guess = u8::from(!f.x86 && f.stack_accesses.binary_search(&v).is_ok());
                    low_bits(f, addr, 8, &mut guess, true)
                        .is_some_and(|r8| r8 + u64::from(bytes) > 8)
                }
            } else {
                let mut guess = u8::from(!f.x86 && f.stack_accesses.binary_search(&v).is_ok());
                low_bits(f, addr, 8, &mut guess, true).is_some_and(|r| r % u64::from(bytes) != 0)
            };
            if crosses {
                match &mut f.insts[v.0 as usize].op {
                    Op::Load { ord, .. } | Op::CondLoad { ord, .. } | Op::Store { ord, .. } => {
                        *ord = Ordering::TsoSplit
                    }
                    _ => unreachable!(),
                }
            }
        }
    }
}

/// For guest code in `ranges`: give every scalar `Tso` access whose address
/// isn't proven naturally aligned [`Ordering::TsoChecked`] (a conditional
/// load: [`Ordering::TsoSplit`]), so it never takes an alignment fault, and
/// list every store and atomic that isn't a stack access in
/// [`Func::unwindless_gapped`]: a store may hit a code page the SMC tracker
/// holds read-only (Denuvo rewrites its own code byte by byte), and a
/// misaligned LSE atomic has no fault-free form, so lowering moves SP down by
/// a gap around them and their faults' frames land below it.
///
/// `ranges` are code no `.pdata` function covers. The x64 ABI makes the
/// stack below RSP volatile, so code with unwind data keeps nothing there;
/// code without it may: Denuvo's VM (Jurassic World Evolution 2) stores at
/// `rsp - r10` (`mov rdi, rsp; sub rdi, r10; stosq`) and reads it back. In
/// ARM64EC guest RSP is the hardware SP, so a misaligned `ldapur`/`stlur`
/// there faults and Wine writes about 3 KiB of exception frames below RSP
/// (runtime spec §5.4, D2): Denuvo then loaded a clobbered pointer, and the
/// unwind of that access violation recursed until the thread's stack ran
/// out. [`split_const`] only covers addresses known at translation time;
/// these come from registers. FEX keeps SP on its emulator stack, so its
/// faults never touch the guest stack
/// (`FEXCore/Source/Interface/Core/ArchHelpers/Arm64Emitter.cpp:123-124`).
pub fn fault_free_unwindless(f: &mut Func, ranges: &[AddrRange]) {
    fault_free_unwindless_for(f, ranges, false);
}

/// [`fault_free_unwindless`], skipping runtime alignment checks on `FEAT_LSE2`
/// hosts whenever a proof bounds the access inside one 16-byte granule.
pub fn fault_free_unwindless_for(f: &mut Func, ranges: &[AddrRange], lse2: bool) {
    if ranges.is_empty() {
        return;
    }
    let nb = f.blocks.len();
    let mut stack = [false; 64];
    let mut heap = Vec::new();
    let entry_on: &mut [bool] = if nb <= stack.len() {
        &mut stack[..nb]
    } else {
        heap.resize(nb, false);
        &mut heap
    };
    for bi in 0..nb {
        let mut on = entry_on[bi];
        for k in 0..f.blocks[bi].insts.len() {
            let v = f.blocks[bi].insts[k];
            let (addr, bytes) = match f.insts[v.0 as usize].op {
                Op::GuestPc(pc) => {
                    on = find_range(ranges, pc, 1).is_some();
                    continue;
                }
                Op::Rmw { .. } | Op::Cas { .. } | Op::Cas128 { .. } => {
                    if on {
                        f.unwindless_gapped.push(v);
                    }
                    continue;
                }
                Op::Store256 { .. } | Op::MaskMovQ { .. } | Op::VMaskProbe { .. } => {
                    if on && f.stack_accesses.binary_search(&v).is_err() {
                        f.unwindless_gapped.push(v);
                    }
                    continue;
                }
                Op::VMaskStore { ord, esz, .. } => {
                    if on {
                        if ord == Ordering::Tso
                            && esz > 0
                            && let Op::VMaskStore { ord, .. } = &mut f.insts[v.0 as usize].op
                        {
                            *ord = Ordering::TsoSplit;
                        }
                        if f.stack_accesses.binary_search(&v).is_err() {
                            f.unwindless_gapped.push(v);
                        }
                    }
                    continue;
                }
                Op::Load {
                    addr,
                    ord: Ordering::Tso,
                    ..
                } => (addr, f.ty(v).bits() / 8),
                Op::CondLoad {
                    addr,
                    ord: Ordering::Tso,
                    ..
                } => (addr, f.ty(v).bits() / 8),
                Op::Store { addr, v: x, .. } => (addr, f.ty(x).bits() / 8),
                _ => continue,
            };
            if !on {
                continue;
            }
            let store = matches!(f.insts[v.0 as usize].op, Op::Store { .. });
            if store && f.stack_accesses.binary_search(&v).is_err() {
                f.unwindless_gapped.push(v);
            }
            // Bytes never misalign; V128 lowering checks 16-byte alignment itself.
            if !(2..=8).contains(&bytes) {
                continue;
            }
            // Only a proof skips the check: no guesses about RSP, which this
            // code moves freely (`mov rsp, [rsp]`, 4-mod-8 frames).
            let mut guess = 0;
            let safe = if lse2 {
                low_bits_mod(f, addr, 8, &mut guess, false, 15)
                    .is_some_and(|r16| r16 + u64::from(bytes) <= 16)
                    || low_bits(f, addr, 8, &mut guess, false)
                        .is_some_and(|r8| r8 + u64::from(bytes) <= 8)
            } else {
                low_bits(f, addr, 8, &mut guess, false).is_some_and(|r| r % u64::from(bytes) == 0)
            };
            if safe {
                continue;
            }
            match &mut f.insts[v.0 as usize].op {
                Op::Load { ord, .. } | Op::Store { ord, .. } if *ord == Ordering::Tso => {
                    *ord = Ordering::TsoChecked
                }
                Op::Store { .. } => {}
                Op::CondLoad { ord, .. } => *ord = Ordering::TsoSplit,
                _ => unreachable!(),
            }
        }
        if let Some(Term::Exit {
            kind: ExitKind::RepString {
                ord, pc, gapped, ..
            },
            ..
        }) = &mut f.blocks[bi].term
            && find_range(ranges, *pc, 1).is_some()
        {
            if *ord == Ordering::Tso {
                *ord = Ordering::TsoSplit;
            }
            *gapped = true;
        }
        // Propagate `on` to forward continuation blocks created mid-instruction
        // (e.g. `side_exit` alignment checks in `movaps`/`movntdq`/`vmovntdq`).
        // Guest branch targets begin with `Op::GuestPc`, which overwrites `on`.
        match f.blocks[bi].term {
            Some(Term::Br(t, _)) => {
                let ti = t.0 as usize;
                if ti > bi && ti < nb {
                    entry_on[ti] |= on;
                }
            }
            Some(Term::BrIf { then, els, .. }) => {
                for s in [then, els] {
                    let si = s.0 as usize;
                    if si > bi && si < nb {
                        entry_on[si] |= on;
                    }
                }
            }
            _ => {}
        }
    }
    f.unwindless_gapped.sort_unstable();
    f.unwindless_gapped.dedup();
}

/// `v mod 8` when the IR shows it: constants, and (when `trust_rsp` in 64-bit
/// mode) entry RSP taken as 8-byte aligned, through adds, subtracts and left
/// shifts. `guess` unknown leaves (a stack access's RSP) count as aligned too.
fn low_bits(f: &Func, v: Value, depth: u8, guess: &mut u8, trust_rsp: bool) -> Option<u64> {
    low_bits_mod(f, v, depth, guess, trust_rsp, 7)
}

fn low_bits_mod(
    f: &Func,
    v: Value,
    depth: u8,
    guess: &mut u8,
    trust_rsp: bool,
    mask: u64,
) -> Option<u64> {
    let sh_zero = (mask + 1).trailing_zeros() as u64;
    let sub = |x: Value, g: &mut u8| {
        if depth == 0 {
            None
        } else {
            low_bits_mod(f, x, depth - 1, g, trust_rsp, mask)
        }
    };
    let known = match f.insts[v.0 as usize].op {
        Op::Const(k) => Some(k & mask),
        Op::GetReg(Gpr::RSP) if trust_rsp && !f.x86 && mask <= 7 => Some(0),
        Op::Bin(BinOp::Add, a, b) => sub(a, guess)
            .zip(sub(b, guess))
            .map(|(x, y)| (x + y) & mask),
        Op::Bin(BinOp::Sub, a, b) => sub(a, guess)
            .zip(sub(b, guess))
            .map(|(x, y)| x.wrapping_sub(y) & mask),
        Op::Bin(BinOp::Shl, a, k) => match f.insts[k.0 as usize].op {
            Op::Const(k) if k >= sh_zero => Some(0),
            Op::Const(k) => sub(a, guess).map(|x| (x << k) & mask),
            _ => None,
        },
        _ => None,
    };
    known.or_else(|| {
        (*guess > 0).then(|| {
            *guess -= 1;
            0
        })
    })
}

/// Give the accesses of the guest instructions `split` selects
/// [`Ordering::TsoSplit`] (runtime spec §5.4: they crossed 16 bytes before).
/// With `checked` (LSE2 hosts, where `ldapur`/`stlur` fault only across 16
/// bytes) their 2–8 byte scalar loads and stores become
/// [`Ordering::TsoChecked`] instead: `ldapur`/`stlur` while they stay inside
/// a 16-byte granule, the split form only when they cross again. A site
/// marked once otherwise paid a `dmb` on every run, aligned or not.
pub fn split(f: &mut Func, split: &dyn Fn(u64) -> bool, checked: bool) {
    let nb = f.blocks.len();
    let mut stack = [false; 64];
    let mut heap = Vec::new();
    let entry_on: &mut [bool] = if nb <= stack.len() {
        &mut stack[..nb]
    } else {
        heap.resize(nb, false);
        &mut heap
    };
    for bi in 0..nb {
        let mut on = entry_on[bi];
        for k in 0..f.blocks[bi].insts.len() {
            let v = f.blocks[bi].insts[k];
            let scalar = match f.insts[v.0 as usize].op {
                Op::Load { .. } => (2..=8).contains(&(f.ty(v).bits() / 8)),
                Op::Store { v: x, .. } => (2..=8).contains(&(f.ty(x).bits() / 8)),
                _ => false,
            };
            match &mut f.insts[v.0 as usize].op {
                Op::GuestPc(pc) => on = split(*pc),
                Op::Load { ord, .. } | Op::Store { ord, .. }
                    if on && checked && scalar && *ord == Ordering::Tso =>
                {
                    *ord = Ordering::TsoChecked
                }
                Op::Load { ord, .. }
                | Op::Store { ord, .. }
                | Op::MaskMovQ { ord, .. }
                | Op::Store256 { ord, .. }
                | Op::CondLoad { ord, .. }
                | Op::VMaskStore { ord, .. }
                    if on && *ord == Ordering::Tso =>
                {
                    *ord = Ordering::TsoSplit
                }
                _ => {}
            }
        }
        if let Some(Term::Exit {
            kind: ExitKind::RepString { ord, pc, .. },
            ..
        }) = &mut f.blocks[bi].term
            && split(*pc)
            && *ord == Ordering::Tso
        {
            *ord = Ordering::TsoSplit;
        }
        match f.blocks[bi].term {
            Some(Term::Br(t, _)) => {
                let ti = t.0 as usize;
                if ti > bi && ti < nb {
                    entry_on[ti] |= on;
                }
            }
            Some(Term::BrIf { then, els, .. }) => {
                for s in [then, els] {
                    let si = s.0 as usize;
                    if si > bi && si < nb {
                        entry_on[si] |= on;
                    }
                }
            }
            _ => {}
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::frontend::build;
    use crate::{Options, translate_with, translate_with_hints};

    /// (ldapur-family loads, stlur-family stores, `dmb ishld`s) in `code`.
    fn census(code: &[u8]) -> (usize, usize, usize) {
        let words = code
            .as_chunks::<4>()
            .0
            .iter()
            .map(|w| u32::from_le_bytes(*w));
        let mut n = (0, 0, 0);
        for w in words {
            if w & 0x3f20_0c00 == 0x1900_0000 {
                match (w >> 22) & 3 {
                    0 => n.1 += 1,
                    1 => n.0 += 1,
                    _ => {}
                }
            }
            n.2 += usize::from(w == 0xd503_39bf);
        }
        n
    }

    fn apply_proven_ir(code: &[u8], pc: u64, hints: &PolicyHints<'_>) -> Func {
        let mut f = build(code, pc, 64).unwrap();
        apply_with_hints(&mut f, Policy::Proven, hints);
        crate::ir::verify::verify(&f).unwrap();
        f
    }

    fn access_ords(f: &Func) -> Vec<(u64, Ordering)> {
        let mut out = Vec::new();
        let mut pc = f.pc;
        for b in &f.blocks {
            for &v in &b.insts {
                match f.op(v) {
                    Op::GuestPc(p) => pc = p,
                    Op::Load { ord, .. }
                    | Op::Store { ord, .. }
                    | Op::MaskMovQ { ord, .. }
                    | Op::Store256 { ord, .. } => out.push((pc, ord)),
                    _ => {}
                }
            }
            if let Some(Term::Exit {
                kind: ExitKind::RepString { ord, pc: p, .. },
                ..
            }) = &b.term
            {
                out.push((*p, *ord));
            }
        }
        out
    }

    #[test]
    fn split_instructions_use_plain_accesses_and_barriers() {
        // mov rax, [rbx]; mov [rcx], rax; ret
        let code = [0x48, 0x8b, 0x03, 0x48, 0x89, 0x01, 0xc3];
        // Without LSE2 a marked site is `ldur; dmb ishld` on every run.
        let opts = Options {
            features: crate::Features {
                lse2: false,
                ..crate::Features::default()
            },
            ..Options::default()
        };
        let all = translate_with(&code, 0x1000, &opts, &|_| false).unwrap();
        let (ld, st, dmb) = census(&all.code);
        assert!(ld >= 1 && st >= 1, "ldapur {ld} stlur {st}");
        let split = translate_with(&code, 0x1000, &opts, &|pc| pc == 0x1000).unwrap();
        let (ld2, st2, dmb2) = census(&split.code);
        assert_eq!((ld2, st2), (ld - 1, st), "only the load at 0x1000 changes");
        assert_eq!(dmb2, dmb + 1);
        let f = |split: &dyn Fn(u64) -> bool, lse2: bool| {
            let mut f = build(&code, 0x1000, 64).unwrap();
            apply(&mut f, Policy::Strict);
            super::split(&mut f, split, lse2);
            access_ords(&f)
        };
        assert_eq!(
            f(&|pc| pc == 0x1000, false),
            [
                (0x1000, Ordering::TsoSplit),
                (0x1003, Ordering::Tso),
                (0x1006, Ordering::Tso)
            ]
        );
        // With LSE2 its scalar accesses are `TsoChecked`: `ldapur`/`stlur`
        // unless they cross 16 bytes again, then `ldur; dmb ishld` out of line.
        assert_eq!(
            f(&|_| true, true),
            [
                (0x1000, Ordering::TsoChecked),
                (0x1003, Ordering::TsoChecked),
                (0x1006, Ordering::TsoChecked)
            ]
        );
        let opts = Options::default();
        assert!(opts.features.lse2);
        let all = translate_with(&code, 0x1000, &opts, &|_| false).unwrap();
        let (ld, st, dmb) = census(&all.code);
        let split = translate_with(&code, 0x1000, &opts, &|pc| pc == 0x1000).unwrap();
        let (ld2, st2, dmb2) = census(&split.code);
        assert_eq!(
            (ld2, st2),
            (ld - 1, st),
            "known-unaligned site splits branchlessly"
        );
        assert_eq!(dmb2, dmb + 1, "plus the inline ldr; dmb ishld");
    }

    /// `JWE2.exe+0x945D988` (Denuvo): `mov rbx, [rip-0x910176]` reads 8 bytes
    /// at `…819`, across a 16-byte line. As `ldapur` it took an alignment
    /// fault, and Wine's exception frames for that fault overwrote the key
    /// Denuvo kept at `[rsp-0x548]`. A constant address that isn't naturally
    /// aligned gets the split form up front (no `ldapur`/`stlur`, a barrier);
    /// aligned ones and byte accesses keep acquire/release.
    #[test]
    fn misaligned_constant_addresses_split_up_front() {
        let opts = Options::default();
        let at = |code: &[u8]| {
            let mut c = code.to_vec();
            c.push(0xc3); // ret
            census(&translate_with(&c, 0x1000, &opts, &|_| false).unwrap().code)
        };
        let (ld0, st0, dmb0) = at(&[]);
        // mov rbx, [rip+0x812]: 0x1007 + 0x812 = 0x1819, 8 bytes across 0x1820.
        assert_eq!(
            at(&[0x48, 0x8b, 0x1d, 0x12, 0x08, 0, 0]),
            (ld0, st0, dmb0 + 1)
        );
        // mov rbx, [rip+0x809]: 0x1810, aligned.
        assert_eq!(
            at(&[0x48, 0x8b, 0x1d, 0x09, 0x08, 0, 0]),
            (ld0 + 1, st0, dmb0)
        );
        // movsxd r9, dword [rip+0x80b]: 0x1812, inside a 16-byte granule (2+4 <= 16):
        // keeps `ldapursw` (0 `dmb`) on LSE2 (`opts`), splits on `!lse2`; 0x181e (14+4 > 16) splits on both.
        assert_eq!(at(&[0x4c, 0x63, 0x0d, 0x0b, 0x08, 0, 0]), (ld0, st0, dmb0));
        assert_eq!(
            at(&[0x4c, 0x63, 0x0d, 0x17, 0x08, 0, 0]),
            (ld0, st0, dmb0 + 1)
        );
        let no_lse2 = Options {
            features: crate::Features {
                lse2: false,
                ..crate::Features::MODERN
            },
            ..Options::default()
        };
        let c_no_lse2 = [0x4c, 0x63, 0x0d, 0x0b, 0x08, 0, 0, 0xc3];
        let (_, _, dmb_no_lse2) = census(
            &translate_with(&c_no_lse2, 0x1000, &no_lse2, &|_| false)
                .unwrap()
                .code,
        );
        assert_eq!(dmb_no_lse2, dmb0 + 1);
        // mov [rip+0x812], rbx: split store; mov [rip+0x809], rbx keeps stlur.
        let (ld, st, _) = at(&[0x48, 0x89, 0x1d, 0x12, 0x08, 0, 0]);
        assert_eq!((ld, st), (ld0, st0));
        let (ld, st, _) = at(&[0x48, 0x89, 0x1d, 0x09, 0x08, 0, 0]);
        assert_eq!((ld, st), (ld0, st0 + 1));
        // mov al, [rip+0x80c]: a byte is never misaligned.
        assert_eq!(at(&[0x8a, 0x05, 0x0c, 0x08, 0, 0]), (ld0 + 1, st0, dmb0));
        // Strict keeps stack accesses Tso. xor rdi, [rsp-0x5dc] (JWE2
        // +0x945DA89): RSP taken as 8-aligned, so 4 off; mov rax, [rsp+8] keeps ldapur.
        assert_eq!(
            at(&[0x48, 0x33, 0xbc, 0x24, 0x24, 0xfa, 0xff, 0xff]),
            (ld0, st0, dmb0 + 1)
        );
        assert_eq!(at(&[0x48, 0x8b, 0x44, 0x24, 0x08]), (ld0 + 1, st0, dmb0));
        // push rax; mov [rsp+4], ebx: still tracked across the push.
        let (_, st, _) = at(&[0x50, 0x89, 0x5c, 0x24, 0x04]);
        assert_eq!(st, st0 + 2, "push stlur + aligned 4-byte stlur");
        let (_, st, _) = at(&[0x50, 0x48, 0x89, 0x5c, 0x24, 0x04]);
        assert_eq!(st, st0 + 1, "push stlur; the 8-byte store at +4 is split");
        // mov rsp, [rsp]; xor rdi, [rsp-0x5dc] (JWE2 +0x945DAC6..): RSP from
        // memory, still taken as aligned. mov rax, [rsp+rcx*8+8] keeps ldapur.
        let (ld, _, dmb) = at(&[
            0x48, 0x8b, 0x24, 0x24, 0x48, 0x33, 0xbc, 0x24, 0x24, 0xfa, 0xff, 0xff,
        ]);
        assert_eq!((ld, dmb), (ld0 + 1, dmb0 + 1));
        assert_eq!(at(&[0x48, 0x8b, 0x44, 0xcc, 0x08]), (ld0 + 1, st0, dmb0));
    }

    /// Code no `.pdata` function covers gets fault-free TSO for scalar
    /// accesses through registers (Denuvo's VM in Jurassic World Evolution 2,
    /// `+0x15AAC26B`: `mov rdi, rsp; sub rdi, r10; stosq`), while proven
    /// alignment, bytes and code outside the ranges keep `Tso`.
    #[test]
    fn unwindless_code_gets_fault_free_tso() {
        #[rustfmt::skip]
        let code = [
            0x48, 0x8b, 0x19,             // 0x1000: mov rbx, [rcx]
            0x89, 0x42, 0x04,             // 0x1003: mov [rdx+4], eax
            0x8a, 0x01,                   // 0x1006: mov al, [rcx]
            0x48, 0x8b, 0x05, 0xf1, 0x0f, 0, 0, // 0x1008: mov rax, [rip+0xff1] = 0x2000
            0x48, 0x89, 0xe7,             // 0x100f: mov rdi, rsp
            0x4c, 0x29, 0xd7,             // 0x1012: sub rdi, r10
            0x48, 0xab,                   // 0x1015: stosq
            0x4c, 0x8b, 0x21,             // 0x1017: mov r12, [rcx] (outside the range)
        ];
        let ords = |ranges: &[AddrRange]| {
            let mut f = build(&code, 0x1000, 64).unwrap();
            apply_with_hints(&mut f, Policy::Proven, &PolicyHints::EMPTY);
            split_const(&mut f);
            fault_free_unwindless(&mut f, ranges);
            crate::ir::verify::verify(&f).unwrap();
            access_ords(&f)
        };
        let tso_only = ords(&[]);
        assert!(
            tso_only.iter().all(|&(_, o)| o == Ordering::Tso),
            "{tso_only:?}"
        );
        let got = ords(&[AddrRange::new(0x1000, 0x1017)]);
        assert_eq!(
            got,
            [
                (0x1000, Ordering::TsoChecked),
                (0x1003, Ordering::TsoChecked),
                (0x1006, Ordering::Tso),
                (0x1008, Ordering::Tso),
                (0x1015, Ordering::TsoChecked),
                (0x1017, Ordering::Tso),
            ]
        );
    }

    /// Stores and atomics of code without unwind info run with the SP gap:
    /// Denuvo's byte-wise code rewrite (`mov [r14], r8b`, JWE2 `+0x1065AC4E`,
    /// an SMC write fault each), `xchg [rax-0x574], rcx` (`rax = rsp | k`,
    /// `+0x13BD843A`) and an aligned `lock xadd`. Loads, stack stores and code
    /// outside the ranges don't.
    #[test]
    fn unwindless_stores_and_atomics_get_the_sp_gap() {
        #[rustfmt::skip]
        let code = [
            0x45, 0x88, 0x06,                         // 0x1000: mov [r14], r8b
            0x48, 0x87, 0x88, 0x8c, 0xfa, 0xff, 0xff, // 0x1003: xchg [rax-0x574], rcx
            0xf0, 0x48, 0x0f, 0xc1, 0x05, 0xe8, 0x0f, 0, 0, // 0x100a: lock xadd [rip+0xfe8], rax = 0x2000
            0x48, 0x8b, 0x19,                         // 0x1013: mov rbx, [rcx]
            0x48, 0x89, 0x44, 0x24, 0x08,             // 0x1016: mov [rsp+8], rax
            0x48, 0x87, 0x0a,                         // 0x101b: xchg [rdx], rcx (outside)
        ];
        let gapped = |policy: Policy, ranges: &[AddrRange]| {
            let mut f = build(&code, 0x1000, 64).unwrap();
            apply_with_hints(&mut f, policy, &PolicyHints::EMPTY);
            fault_free_unwindless(&mut f, ranges);
            let mut pcs = Vec::new();
            let mut pc = f.pc;
            for b in &f.blocks {
                for &v in &b.insts {
                    match f.op(v) {
                        Op::GuestPc(p) => pc = p,
                        _ if f.unwindless_gapped.binary_search(&v).is_ok() => pcs.push(pc),
                        _ => {}
                    }
                }
            }
            pcs
        };
        let r = [AddrRange::new(0x1000, 0x101b)];
        assert!(gapped(Policy::Proven, &[]).is_empty());
        assert_eq!(gapped(Policy::Proven, &r), [0x1000, 0x1003, 0x100a]);
        // Strict keeps `[rsp+8]` Tso, still a stack access: no gap.
        assert_eq!(gapped(Policy::Strict, &r), [0x1000, 0x1003, 0x100a]);
    }

    /// A `TsoChecked` load is `ldapur` behind a `cbnz` on the low address
    /// bits, with the split form (`ldur; dmb ishld`) out of line; a store is
    /// `stlur`, with `dmb ishst; stur` out of line.
    #[test]
    fn unwindless_accesses_lower_to_checked_acquire_release() {
        let opts = Options::default();
        let at = |code: &[u8], ranges: &[AddrRange]| {
            let mut c = code.to_vec();
            c.push(0xc3); // ret
            let hints = PolicyHints {
                no_unwind_ranges: ranges,
                ..PolicyHints::EMPTY
            };
            let out = translate_with_hints(&c, 0x1000, &opts, &|_| false, &hints)
                .unwrap()
                .code;
            let cbnz = out
                .as_chunks::<4>()
                .0
                .iter()
                .filter(|w| u32::from_le_bytes(**w) & 0x7f00_0000 == 0x3500_0000)
                .count();
            let dmb_ishst = out
                .as_chunks::<4>()
                .0
                .iter()
                .filter(|w| u32::from_le_bytes(**w) == 0xd503_3abf)
                .count();
            (census(&out), cbnz, dmb_ishst)
        };
        let all = [AddrRange::new(0x1000, 0x2000)];
        let ((ld0, st0, ldmb0), cb0, dmb0) = at(&[], &[]);
        let ((uld0, ust0, uldmb0), ucb0, udmb0) = at(&[], &all);
        // `ret` reads `[rsp]`, which is not assumed 8-aligned in unwindless code.
        assert_eq!(
            (uld0, ust0, uldmb0, ucb0, udmb0),
            (ld0, st0, ldmb0 + 1, cb0 + 1, dmb0)
        );
        // mov rbx, [rcx]
        let load = [0x48, 0x8b, 0x19];
        assert_eq!(at(&load, &[]), ((ld0 + 1, st0, ldmb0), cb0, dmb0));
        assert_eq!(
            at(&load, &all),
            ((uld0 + 1, ust0, uldmb0 + 1), ucb0 + 1, udmb0)
        );
        // mov [rdx+4], eax
        let store = [0x89, 0x42, 0x04];
        assert_eq!(at(&store, &[]), ((ld0, st0 + 1, ldmb0), cb0, dmb0));
        assert_eq!(
            at(&store, &all),
            ((uld0, ust0 + 1, uldmb0), ucb0 + 1, udmb0 + 1)
        );
        // xchg [rax-0x574], rcx: `sub sp, sp, #2, lsl #12` before the swap,
        // `add` after it and at the start of its recovery stub.
        let gaps = |code: &[u8], ranges: &[AddrRange]| {
            let mut c = code.to_vec();
            c.push(0xc3);
            let hints = PolicyHints {
                no_unwind_ranges: ranges,
                ..PolicyHints::EMPTY
            };
            let out = translate_with_hints(&c, 0x1000, &opts, &|_| false, &hints)
                .unwrap()
                .code;
            let n = |word: u32| {
                out.as_chunks::<4>()
                    .0
                    .iter()
                    .filter(|w| u32::from_le_bytes(**w) == word)
                    .count()
            };
            (n(0xd140_0bff), n(0x9140_0bff))
        };
        let xchg = [0x48, 0x87, 0x88, 0x8c, 0xfa, 0xff, 0xff];
        assert_eq!(gaps(&xchg, &[]), (0, 0));
        assert_eq!(gaps(&xchg, &all), (1, 2));
        // mov [r14], r8b: a byte store (an SMC write fault each) gets it too.
        let byte_store = [0x45, 0x88, 0x06];
        assert_eq!(gaps(&byte_store, &[]), (0, 0));
        assert_eq!(gaps(&byte_store, &all), (1, 2));
        assert_eq!(gaps(&store, &all), (1, 2));
        assert_eq!(gaps(&load, &all), (0, 0));
        // Two contiguous byte stores with unchanged RSP coalesce to 1 sub sp
        // (shared fault stub tail holds 1 add sp + 1 hot add sp).
        let two_same_rsp = [0x45, 0x88, 0x06, 0x45, 0x88, 0x4e, 0x01];
        assert_eq!(gaps(&two_same_rsp, &all), (1, 2));
        // Two byte stores separated by `sub rsp, 0x1000` must NOT coalesce across the RSP change.
        let two_sub_rsp = [
            0x45, 0x88, 0x06, // mov [r14], r8b
            0x48, 0x81, 0xec, 0x00, 0x10, 0x00, 0x00, // sub rsp, 0x1000
            0x45, 0x88, 0x4e, 0x01, // mov [r14+1], r9b
        ];
        assert_eq!(gaps(&two_sub_rsp, &all).0, 2);
    }

    #[test]
    fn proven_local_stack_relaxes_fresh_frame_and_records_provenance() {
        // sub rsp, 0x20; mov [rsp+8], rax; lea rdx, [rsp+0x10]; mov [rdx], rbx;
        // mov rcx, [rsp+8]; push rsi; pop rdi; add rsp, 0x20
        #[rustfmt::skip]
        let code = [
            0x48, 0x83, 0xec, 0x20,       // 0x1000: sub rsp, 0x20
            0x48, 0x89, 0x44, 0x24, 0x08, // 0x1004: mov [rsp+8], rax      (off -0x18)
            0x48, 0x8d, 0x54, 0x24, 0x10, // 0x1009: lea rdx, [rsp+0x10]   (off -0x10)
            0x48, 0x89, 0x1a,             // 0x100e: mov [rdx], rbx        (off -0x10)
            0x48, 0x8b, 0x4c, 0x24, 0x08, // 0x1011: mov rcx, [rsp+8]      (off -0x18)
            0x56,                         // 0x1016: push rsi              (off -0x28)
            0x5f,                         // 0x1017: pop rdi               (off -0x28)
            0x48, 0x83, 0xc4, 0x20,       // 0x1018: add rsp, 0x20
        ];
        let f = apply_proven_ir(&code, 0x1000, &PolicyHints::EMPTY);
        let ords = access_ords(&f);
        assert_eq!(
            ords,
            [
                (0x1004, Ordering::Plain),
                (0x100e, Ordering::Plain),
                (0x1011, Ordering::Plain),
                (0x1016, Ordering::Plain),
                (0x1017, Ordering::Plain),
            ]
        );
        assert_eq!(f.provenance.len(), 5);
        assert!(
            f.provenance
                .iter()
                .all(|r| r.why == Provenance::Proof(PROOF_LOCAL_STACK))
        );

        // Compiled under Strict: all TSO; under Proven: 0 ldapur/stlur!
        let strict = translate_with_hints(
            &code,
            0x1000,
            &Options::default(),
            &|_| false,
            &PolicyHints::EMPTY,
        )
        .unwrap();
        assert!(strict.relaxed.is_empty());
        let (ld_s, st_s, _) = census(&strict.code);
        assert!(ld_s >= 2 && st_s >= 3);

        let proven = translate_with_hints(
            &code,
            0x1000,
            &Options {
                policy: Policy::Proven,
                ..Options::default()
            },
            &|_| false,
            &PolicyHints::EMPTY,
        )
        .unwrap();
        let (ld_p, st_p, _) = census(&proven.code);
        assert_eq!((ld_p, st_p), (0, 0), "local stack must emit plain ldr/str");
    }

    #[test]
    fn proven_rejects_caller_frame_straddle_below_rsp_and_escapes() {
        // 1. Caller frame [rsp+8] (>= entry_rsp) and straddling entry_rsp stay Tso.
        #[rustfmt::skip]
        let caller_and_straddle = [
            0x48, 0x89, 0x44, 0x24, 0x08,       // 0x1000: mov [rsp+8], rax   (>= entry_rsp -> Tso)
            0x48, 0x83, 0xec, 0x08,             // 0x1005: sub rsp, 8         (cur = -8)
            0xf3, 0x0f, 0x7f, 0x04, 0x24,       // 0x1009: movdqu [rsp], xmm0 ([-8, +8) straddles 0 -> Tso)
            0x48, 0x89, 0x44, 0x24, 0xf8,       // 0x100e: mov [rsp-8], rax   (-16 < cur -8 -> Tso)
            0x48, 0x89, 0x04, 0x24,             // 0x1013: mov [rsp], rax     ([-8, 0) -> Plain!)
            0x48, 0x83, 0xc4, 0x08,             // 0x1017: add rsp, 8         (cur = 0)
            0x48, 0x89, 0x44, 0x24, 0xf8,       // 0x101b: mov [rsp-8], rax   (cur = 0 -> Tso)
        ];
        let f = apply_proven_ir(&caller_and_straddle, 0x1000, &PolicyHints::EMPTY);
        assert_eq!(
            access_ords(&f),
            [
                (0x1000, Ordering::Tso),
                (0x1009, Ordering::Tso),
                (0x100e, Ordering::Tso),
                (0x1013, Ordering::Plain),
                (0x101b, Ordering::Tso),
            ]
        );

        // 2. Storing an rsp-derived pointer to memory escapes RSP: that store and
        //    every subsequent stack access stay Tso.
        #[rustfmt::skip]
        let escape_via_store = [
            0x48, 0x83, 0xec, 0x20,       // 0x1000: sub rsp, 0x20
            0x48, 0x89, 0x44, 0x24, 0x08, // 0x1004: mov [rsp+8], rax  (before escape -> Plain)
            0x48, 0x8d, 0x54, 0x24, 0x08, // 0x1009: lea rdx, [rsp+8]  (rsp-tainted!)
            0x48, 0x89, 0x13,             // 0x100e: mov [rbx], rdx    (ESCAPES -> Tso)
            0x48, 0x89, 0x4c, 0x24, 0x10, // 0x1011: mov [rsp+16], rcx (after escape -> Tso!)
            0x48, 0x8b, 0x44, 0x24, 0x08, // 0x1016: mov rax, [rsp+8]  (after escape -> Tso!)
        ];
        let f2 = apply_proven_ir(&escape_via_store, 0x1000, &PolicyHints::EMPTY);
        assert_eq!(
            access_ords(&f2),
            [
                (0x1004, Ordering::Plain),
                (0x100e, Ordering::Tso),
                (0x1011, Ordering::Tso),
                (0x1016, Ordering::Tso),
            ]
        );

        // 3. `push rsp` itself stores rsp to memory -> escapes immediately.
        #[rustfmt::skip]
        let push_rsp_escape = [
            0x54,                         // 0x1000: push rsp          (escapes -> Tso)
            0x48, 0x83, 0xec, 0x10,       // 0x1001: sub rsp, 0x10
            0x48, 0x89, 0x04, 0x24,       // 0x1005: mov [rsp], rax    (after escape -> Tso)
        ];
        let f3 = apply_proven_ir(&push_rsp_escape, 0x1000, &PolicyHints::EMPTY);
        assert_eq!(
            access_ords(&f3),
            [(0x1000, Ordering::Tso), (0x1005, Ordering::Tso)]
        );

        // 4. RMW on local stack escapes and stays atomic; subsequent stack access stays Tso.
        #[rustfmt::skip]
        let rmw_escape = [
            0x48, 0x83, 0xec, 0x10,             // 0x1000: sub rsp, 0x10
            0x48, 0x89, 0x04, 0x24,             // 0x1004: mov [rsp], rax          (before -> Plain)
            0xf0, 0x48, 0x01, 0x04, 0x24,       // 0x1008: lock add [rsp], rax     (Rmw -> escape!)
            0x48, 0x8b, 0x44, 0x24, 0x08,       // 0x100d: mov rax, [rsp+8]        (after -> Tso!)
        ];
        let f4 = apply_proven_ir(&rmw_escape, 0x1000, &PolicyHints::EMPTY);
        assert_eq!(
            access_ords(&f4),
            [(0x1004, Ordering::Plain), (0x100d, Ordering::Tso)]
        );
    }

    #[test]
    fn proven_readonly_metadata_and_user_ranges_and_atomic_preservation() {
        // RIP-relative loads into .rdata [0x2000, 0x2010), boundary straddle at 0x200c,
        // store to .rdata (must NOT get PROOF_READONLY_PAGE), and LEA+offset into .rdata.
        // pc = 0x1000:
        //   0x1000 (7B): mov rax, [rip + 0xff9]  -> addr = 0x1007 + 0xff9 = 0x2000 (8B in [0x2000, 0x2010))
        //   0x1007 (7B): mov rax, [rip + 0xffb]  -> addr = 0x100e + 0xffb = 0x2009 (8B -> 0x2011 > 0x2010!)
        //   0x100e (7B): mov [rip + 0xfeb], rax  -> addr = 0x1015 + 0xfeb = 0x2000 (STORE -> Tso!)
        //   0x1015 (7B): lea rdx, [rip + 0xfe4]  -> rdx = 0x101c + 0xfe4 = 0x2000
        //   0x101c (4B): mov ecx, [rdx + 8]      -> addr = 0x2008 (4B in [0x2000, 0x2010))
        #[rustfmt::skip]
        let code = [
            0x48, 0x8b, 0x05, 0xf9, 0x0f, 0x00, 0x00, // 0x1000
            0x48, 0x8b, 0x05, 0xfb, 0x0f, 0x00, 0x00, // 0x1007
            0x48, 0x89, 0x05, 0xeb, 0x0f, 0x00, 0x00, // 0x100e
            0x48, 0x8d, 0x15, 0xe4, 0x0f, 0x00, 0x00, // 0x1015
            0x8b, 0x4a, 0x08,                         // 0x101c
        ];
        let ro = [AddrRange::new(0x2000, 0x2010)];
        let hints = PolicyHints {
            readonly_ranges: &ro,
            ..PolicyHints::EMPTY
        };
        let f = apply_proven_ir(&code, 0x1000, &hints);
        assert_eq!(
            access_ords(&f),
            [
                (0x1000, Ordering::Plain),
                (0x1007, Ordering::Tso),
                (0x100e, Ordering::Tso),
                (0x101c, Ordering::Plain),
            ]
        );
        let got: Vec<(u64, Provenance)> = f.provenance.iter().map(|r| (r.pc, r.why)).collect();
        assert_eq!(
            got,
            [
                (0x1000, Provenance::Proof(PROOF_READONLY_PAGE)),
                (0x101c, Provenance::Proof(PROOF_READONLY_PAGE)),
            ]
        );

        // MetadataRange, UserRange, RepString, and atomics/fences NEVER relaxed.
        #[rustfmt::skip]
        let mixed = [
            0x48, 0x8b, 0x03,             // 0x3000: mov rax, [rbx]          (metadata)
            0x48, 0x89, 0x01,             // 0x3003: mov [rcx], rax          (user)
            0xf0, 0x48, 0x01, 0x03,       // 0x3006: lock add [rbx], rax     (atomic: NEVER relaxed)
            0x0f, 0xae, 0xf0,             // 0x300a: mfence                  (fence: NEVER relaxed)
            0x48, 0x8b, 0x13,             // 0x300d: mov rdx, [rbx]          (outside -> Tso)
            0xf3, 0xa4,                   // 0x3010: rep movsb               (metadata -> Plain)
        ];
        let meta = [
            AddrRange::new(0x3000, 0x3003),
            AddrRange::new(0x3010, 0x3012),
        ];
        let user = [AddrRange::new(0x3003, 0x300d)];
        let hints2 = PolicyHints {
            metadata_ranges: &meta,
            user_ranges: &user,
            ..PolicyHints::EMPTY
        };
        let f2 = apply_proven_ir(&mixed, 0x3000, &hints2);
        assert_eq!(
            access_ords(&f2),
            [
                (0x3000, Ordering::Plain),
                (0x3003, Ordering::Plain),
                (0x300d, Ordering::Tso),
                (0x3010, Ordering::Plain),
            ]
        );
        let got2: Vec<(u64, Provenance)> = f2.provenance.iter().map(|r| (r.pc, r.why)).collect();
        assert_eq!(
            got2,
            [
                (
                    0x3000,
                    Provenance::MetadataRange {
                        start: 0x3000,
                        end: 0x3003
                    }
                ),
                (
                    0x3003,
                    Provenance::UserRange {
                        start: 0x3003,
                        end: 0x300d
                    }
                ),
                (
                    0x3010,
                    Provenance::MetadataRange {
                        start: 0x3010,
                        end: 0x3012
                    }
                ),
            ]
        );
        // Verify atomic Rmw, Cas, Cas128, and Fence remain untouched in the IR.
        assert!(f2.insts.iter().any(|i| matches!(i.op, Op::Rmw { .. })));
        assert!(f2.insts.iter().any(|i| matches!(i.op, Op::Fence(_))));

        // Also test Cas and Cas128 inside a UserRange: never relaxed or recorded in provenance.
        #[rustfmt::skip]
        let atomics = [
            0xf0, 0x48, 0x0f, 0xb1, 0x0b, // 0x4000: lock cmpxchg [rbx], rcx
            0xf0, 0x48, 0x0f, 0xc7, 0x0b, // 0x4005: lock cmpxchg16b [rbx]
            0x0f, 0xae, 0xf0,             // 0x400a: mfence
        ];
        let all_user = [AddrRange::new(0x4000, 0x4020)];
        let f3 = apply_proven_ir(
            &atomics,
            0x4000,
            &PolicyHints {
                user_ranges: &all_user,
                ..PolicyHints::EMPTY
            },
        );
        assert!(f3.provenance.is_empty());
        assert!(f3.insts.iter().any(|i| matches!(i.op, Op::Cas { .. })));
        assert!(f3.insts.iter().any(|i| matches!(i.op, Op::Cas128 { .. })));
        assert!(f3.insts.iter().any(|i| matches!(i.op, Op::Fence(_))));
    }

    #[test]
    fn proven_frame_ranges_relax_listed_pcs_only_and_never_atomics() {
        // A loop-header region (rsp unchanged, so PROOF_LOCAL_STACK can't fire):
        #[rustfmt::skip]
        let code = [
            0x48, 0x8b, 0x44, 0x24, 0x20,       // 0x1000: mov rax, [rsp+0x20]  (frame slot)
            0xf2, 0x0f, 0x10, 0x47, 0xe0,       // 0x1005: movsd xmm0, [rdi-0x20] (frame derived)
            0xf0, 0x48, 0x01, 0x44, 0x24, 0x28, // 0x100a: lock add [rsp+0x28], rax (atomic)
            0x48, 0x89, 0x03,                   // 0x1010: mov [rbx], rax   (not listed)
        ];
        let slot = [
            AddrRange::new(0x1000, 0x1005),
            AddrRange::new(0x100a, 0x1010),
        ];
        let derived = [AddrRange::new(0x1005, 0x100a)];
        let f = apply_proven_ir(
            &code,
            0x1000,
            &PolicyHints {
                frame_ranges: &slot,
                frame_derived_ranges: &derived,
                ..PolicyHints::EMPTY
            },
        );
        assert_eq!(
            access_ords(&f),
            [
                (0x1000, Ordering::Plain),
                (0x1005, Ordering::Plain),
                (0x1010, Ordering::Tso),
            ]
        );
        let got: Vec<(u64, Provenance)> = f.provenance.iter().map(|r| (r.pc, r.why)).collect();
        assert_eq!(
            got,
            [
                (0x1000, Provenance::Proof(PROOF_FRAME_SLOT)),
                (0x1005, Provenance::Proof(PROOF_FRAME_DERIVED)),
            ]
        );
        assert!(f.insts.iter().any(|i| matches!(i.op, Op::Rmw { .. })));
    }

    #[test]
    fn proven_resets_stack_at_merge_block_but_relaxes_arms_and_readonly() {
        // Multi-block diamond:
        //   0x1000: sub rsp, 0x20
        //   0x1004: test eax, eax
        //   0x1006: je else (+10 -> 0x1012)
        //   then (0x1008):
        //     0x1008: mov [rsp+8], rbx      (local stack in arm -> Plain!)
        //     0x100d: lea rdx, [rsp+8]      (escapes in then arm only)
        //     0x1012: mov [rcx], rdx        (escape store -> Tso)
        //     0x1015: jmp merge (+5 -> 0x101c)
        //   else (0x1017):
        //     0x1017: mov [rsp+8], rcx      (else didn't escape -> Plain!)
        //   merge (0x101c):
        //     0x101c: mov rax, [rsp+8]      (merge resets stack provenance -> Tso!)
        //     0x1021: mov rdx, [rip+0xfd8]  (0x1028 + 0xfd8 = 0x2000 in .rdata -> Plain!)
        #[rustfmt::skip]
        let code = [
            0x48, 0x83, 0xec, 0x20,                   // 0x1000 (4)
            0x85, 0xc0,                               // 0x1004 (2)
            0x74, 0x0f,                               // 0x1006 (2): je 0x1017 (+15)
            // then (0x1008):
            0x48, 0x89, 0x5c, 0x24, 0x08,             // 0x1008 (5): mov [rsp+8], rbx
            0x48, 0x8d, 0x54, 0x24, 0x08,             // 0x100d (5): lea rdx, [rsp+8]
            0x48, 0x89, 0x11,                         // 0x1012 (3): mov [rcx], rdx
            0xeb, 0x05,                               // 0x1015 (2): jmp 0x101c (+5)
            // else (0x1017):
            0x48, 0x89, 0x4c, 0x24, 0x08,             // 0x1017 (5): mov [rsp+8], rcx
            // merge (0x101c):
            0x48, 0x8b, 0x44, 0x24, 0x08,             // 0x101c (5): mov rax, [rsp+8]
            0x48, 0x8b, 0x15, 0xd8, 0x0f, 0x00, 0x00, // 0x1021 (7): mov rdx, [0x2000]
        ];
        let ro = [AddrRange::new(0x2000, 0x2010)];
        let f = apply_proven_ir(
            &code,
            0x1000,
            &PolicyHints {
                readonly_ranges: &ro,
                ..PolicyHints::EMPTY
            },
        );
        assert!(f.blocks.len() >= 4, "expected multi-block diamond");
        assert_eq!(
            access_ords(&f),
            [
                (0x1008, Ordering::Plain),
                (0x1012, Ordering::Tso),
                (0x1017, Ordering::Plain),
                (0x101c, Ordering::Tso),
                (0x1021, Ordering::Plain),
            ]
        );
    }

    fn apply_proven_i386(code: &[u8], pc: u64, guest_base: u64, hints: &PolicyHints<'_>) -> Func {
        let mut f = crate::frontend::build_cfg(
            code,
            pc,
            64,
            crate::frontend::Cfg {
                x86: true,
                guest_base,
                ..crate::frontend::Cfg::default()
            },
        )
        .unwrap();
        apply_with_hints(&mut f, Policy::Proven, hints);
        crate::ir::verify::verify(&f).unwrap();
        f
    }

    #[test]
    fn proven_i386_local_stack_relaxes_esp_and_ebp_locals_and_rejects_caller_frame() {
        // Classic 32-bit cdecl/stdcall prologue + local slots + caller arg + leave:
        //   0x1000: push ebp               ([-4, 0)     -> Plain)
        //   0x1001: mov ebp, esp           (ebp = -4)
        //   0x1003: sub esp, 0x10          (cur = -0x14)
        //   0x1006: mov [ebp-4], eax       ([-8, -4)    -> Plain)
        //   0x1009: mov [esp+4], ebx       ([-0x10, -c) -> Plain)
        //   0x100d: lea edx, [esp+8]       (edx = -0xc)
        //   0x1011: mov [edx], ecx         ([-0xc, -8)  -> Plain)
        //   0x1013: push esi               ([-0x18,-14) -> Plain)
        //   0x1014: pop edi                ([-0x18,-14) -> Plain)
        //   0x1015: mov eax, [ebp+8]       ([+4, +8)    -> Tso: caller arg!)
        //   0x1018: leave                  ([-4, 0)     -> Plain; esp = 0)
        //   0x1019: mov ecx, [esp]         ([0, +4)     -> Tso: return addr!)
        #[rustfmt::skip]
        let code = [
            0x55,                         // 0x1000: push ebp
            0x89, 0xe5,                   // 0x1001: mov ebp, esp
            0x83, 0xec, 0x10,             // 0x1003: sub esp, 0x10
            0x89, 0x45, 0xfc,             // 0x1006: mov [ebp-4], eax
            0x89, 0x5c, 0x24, 0x04,       // 0x1009: mov [esp+4], ebx
            0x8d, 0x54, 0x24, 0x08,       // 0x100d: lea edx, [esp+8]
            0x89, 0x0a,                   // 0x1011: mov [edx], ecx
            0x56,                         // 0x1013: push esi
            0x5f,                         // 0x1014: pop edi
            0x8b, 0x45, 0x08,             // 0x1015: mov eax, [ebp+8]
            0xc9,                         // 0x1018: leave
            0x8b, 0x0c, 0x24,             // 0x1019: mov ecx, [esp]
        ];
        for guest_base in [0u64, 0x90_0000_0000] {
            let f = apply_proven_i386(&code, 0x1000, guest_base, &PolicyHints::EMPTY);
            assert_eq!(
                access_ords(&f),
                [
                    (0x1000, Ordering::Plain),
                    (0x1006, Ordering::Plain),
                    (0x1009, Ordering::Plain),
                    (0x1011, Ordering::Plain),
                    (0x1013, Ordering::Plain),
                    (0x1014, Ordering::Plain),
                    (0x1015, Ordering::Tso),
                    (0x1018, Ordering::Plain),
                    (0x1019, Ordering::Tso),
                ],
                "guest_base={guest_base:#x}"
            );
            assert_eq!(f.provenance.len(), 7);
            assert!(
                f.provenance
                    .iter()
                    .all(|r| r.why == Provenance::Proof(PROOF_LOCAL_STACK))
            );

            // Compiled code: only the 2 caller-frame loads use ldapur; 0 stlur!
            let proven = translate_with_hints(
                &code,
                0x1000,
                &Options {
                    mode: crate::Mode::X86,
                    guest_base,
                    policy: Policy::Proven,
                    ..Options::default()
                },
                &|_| false,
                &PolicyHints::EMPTY,
            )
            .unwrap();
            let (ld_p, st_p, _) = census(&proven.code);
            assert_eq!(
                (ld_p, st_p),
                (2, 0),
                "guest_base={guest_base:#x}: only caller-frame loads should stay TSO"
            );
        }
    }

    #[test]
    fn proven_i386_rejects_32bit_wrap_bounds_and_escapes() {
        for guest_base in [0u64, 0x90_0000_0000] {
            // 1. Huge `sub esp, 0x8000_0000` (32-bit wrap) and `sub esp, 0x200000` (> 1 MiB) stay Tso.
            #[rustfmt::skip]
            let wrap_sub = [
                0x81, 0xec, 0x00, 0x00, 0x00, 0x80, // 0x1000: sub esp, 0x80000000
                0x89, 0x04, 0x24,                   // 0x1006: mov [esp], eax -> Tso
            ];
            let f = apply_proven_i386(&wrap_sub, 0x1000, guest_base, &PolicyHints::EMPTY);
            assert_eq!(access_ords(&f), [(0x1006, Ordering::Tso)]);

            #[rustfmt::skip]
            let big_sub = [
                0x81, 0xec, 0x00, 0x00, 0x20, 0x00, // 0x1000: sub esp, 0x200000 (> 1 MiB)
                0x89, 0x04, 0x24,                   // 0x1006: mov [esp], eax -> Tso
            ];
            let f = apply_proven_i386(&big_sub, 0x1000, guest_base, &PolicyHints::EMPTY);
            assert_eq!(access_ords(&f), [(0x1006, Ordering::Tso)]);

            // 2. Modular 32-bit address wrap back into [cur_esp, entry_esp) via huge LEAs stays Tso.
            #[rustfmt::skip]
            let wrap_lea = [
                0x83, 0xec, 0x20,                         // 0x1000: sub esp, 0x20
                0x8d, 0x84, 0x24, 0x00, 0x00, 0x00, 0x40, // 0x1003: lea eax, [esp+0x40000000]
                0x8d, 0x80, 0x00, 0x00, 0x00, 0x40,       // 0x100a: lea eax, [eax+0x40000000]
                0x8d, 0x80, 0x08, 0x00, 0x00, 0x80,       // 0x1010: lea eax, [eax+0x80000008]
                0x89, 0x18,                               // 0x1016: mov [eax], ebx -> Tso!
            ];
            let f = apply_proven_i386(&wrap_lea, 0x1000, guest_base, &PolicyHints::EMPTY);
            assert_eq!(access_ords(&f), [(0x1016, Ordering::Tso)]);

            // 3. Straddle entry_esp, below cur_esp, FS override, partial 16-bit SP, and pop [esp-4].
            #[rustfmt::skip]
            let bounds = [
                0x83, 0xec, 0x20,             // 0x1000: sub esp, 0x20 (cur = -0x20)
                0x89, 0x44, 0x24, 0x1e,       // 0x1003: mov [esp+0x1e], eax ([-2, +2) straddle -> Tso)
                0x89, 0x44, 0x24, 0xfc,       // 0x1007: mov [esp-4], eax (below cur -> Tso)
                0x64, 0x8b, 0x04, 0x24,       // 0x100b: mov eax, fs:[esp] (FS base -> Tso)
                0x89, 0x44, 0x24, 0x1c,       // 0x100f: mov [esp+0x1c], eax ([-4, 0) -> Plain)
                0x8f, 0x44, 0x24, 0xfc,       // 0x1013: pop dword [esp-4] (load [-0x20,-0x1c) Plain; store below new cur=-0x1c -> Tso!)
                0x66, 0x83, 0xec, 0x04,       // 0x1017: sub sp, 4 (16-bit partial SP -> unknown)
                0x89, 0x04, 0x24,             // 0x101b: mov [esp], eax -> Tso
            ];
            let f = apply_proven_i386(&bounds, 0x1000, guest_base, &PolicyHints::EMPTY);
            assert_eq!(
                access_ords(&f),
                [
                    (0x1003, Ordering::Tso),
                    (0x1007, Ordering::Tso),
                    (0x100b, Ordering::Tso),
                    (0x100f, Ordering::Plain),
                    (0x1013, Ordering::Plain),
                    (0x1013, Ordering::Tso),
                    (0x101b, Ordering::Tso),
                ],
                "bounds guest_base={guest_base:#x}"
            );

            // 4. Escapes: storing derived stack pointer, `push esp`, and `lock add [esp]`.
            #[rustfmt::skip]
            let escape_store = [
                0x83, 0xec, 0x20,             // 0x1000: sub esp, 0x20
                0x89, 0x44, 0x24, 0x04,       // 0x1003: mov [esp+4], eax  (before escape -> Plain)
                0x8d, 0x54, 0x24, 0x04,       // 0x1007: lea edx, [esp+4]
                0x89, 0x13,                   // 0x100b: mov [ebx], edx    (escape -> Tso)
                0x89, 0x4c, 0x24, 0x08,       // 0x100d: mov [esp+8], ecx  (after escape -> Tso)
                0x8b, 0x44, 0x24, 0x04,       // 0x1011: mov eax, [esp+4]  (after escape -> Tso)
            ];
            let f = apply_proven_i386(&escape_store, 0x1000, guest_base, &PolicyHints::EMPTY);
            assert_eq!(
                access_ords(&f),
                [
                    (0x1003, Ordering::Plain),
                    (0x100b, Ordering::Tso),
                    (0x100d, Ordering::Tso),
                    (0x1011, Ordering::Tso),
                ]
            );

            #[rustfmt::skip]
            let push_esp = [
                0x54,                   // 0x1000: push esp (escapes immediately -> Tso)
                0x83, 0xec, 0x10,       // 0x1001: sub esp, 0x10
                0x89, 0x04, 0x24,       // 0x1004: mov [esp], eax -> Tso
            ];
            let f = apply_proven_i386(&push_esp, 0x1000, guest_base, &PolicyHints::EMPTY);
            assert_eq!(
                access_ords(&f),
                [(0x1000, Ordering::Tso), (0x1004, Ordering::Tso)]
            );

            #[rustfmt::skip]
            let rmw_esp = [
                0x83, 0xec, 0x10,             // 0x1000: sub esp, 0x10
                0x89, 0x04, 0x24,             // 0x1003: mov [esp], eax       (before -> Plain)
                0xf0, 0x01, 0x04, 0x24,       // 0x1006: lock add [esp], eax  (Rmw -> escape)
                0x8b, 0x44, 0x24, 0x04,       // 0x100a: mov eax, [esp+4]     (after -> Tso)
            ];
            let f = apply_proven_i386(&rmw_esp, 0x1000, guest_base, &PolicyHints::EMPTY);
            assert_eq!(
                access_ords(&f),
                [(0x1003, Ordering::Plain), (0x100a, Ordering::Tso)]
            );
        }
    }

    #[test]
    fn proven_does_not_relax_bt_mem_reg_on_stack() {
        // x64: sub rsp, 0x20; bt [rsp+8], rax; bts [rsp+8], ecx; btr word [rsp+4], dx;
        // btc [rsp], rbx; bt dword [rsp+8], 3 (imm8 stays inside [rsp+8, rsp+12) -> Plain).
        #[rustfmt::skip]
        let x64_code = [
            0x48, 0x83, 0xec, 0x20,             // 0x1000: sub rsp, 0x20
            0x48, 0x0f, 0xa3, 0x44, 0x24, 0x08, // 0x1004: bt qword [rsp+8], rax   (load -> Tso)
            0x0f, 0xab, 0x4c, 0x24, 0x08,       // 0x100a: bts dword [rsp+8], ecx  (load+store -> Tso)
            0x66, 0x0f, 0xb3, 0x54, 0x24, 0x04, // 0x100f: btr word [rsp+4], dx    (load+store -> Tso)
            0x48, 0x0f, 0xbb, 0x1c, 0x24,       // 0x1015: btc qword [rsp], rbx    (load+store -> Tso)
            0x0f, 0xba, 0x64, 0x24, 0x08, 0x03, // 0x101a: bt dword [rsp+8], 3     (imm8 -> Plain)
        ];
        let f = apply_proven_ir(&x64_code, 0x1000, &PolicyHints::EMPTY);
        assert_eq!(
            access_ords(&f),
            [
                (0x1004, Ordering::Tso),
                (0x100a, Ordering::Tso),
                (0x100a, Ordering::Tso),
                (0x100f, Ordering::Tso),
                (0x100f, Ordering::Tso),
                (0x1015, Ordering::Tso),
                (0x1015, Ordering::Tso),
                (0x101a, Ordering::Plain),
            ]
        );
        assert_eq!(f.provenance.len(), 1);
        assert_eq!(f.provenance[0].pc, 0x101a);
        assert_eq!(f.provenance[0].why, Provenance::Proof(PROOF_LOCAL_STACK));

        // Mode::X86 (with and without guest_base): L4D2 `bts [esp], eax` / `bt [esp], eax`
        // and `btr`/`btc` with register offsets must never be relaxed as PROOF_LOCAL_STACK.
        #[rustfmt::skip]
        let x86_code = [
            0x83, 0xec, 0x20,                   // 0x1000: sub esp, 0x20
            0x0f, 0xa3, 0x04, 0x24,             // 0x1003: bt dword [esp], eax     (load -> Tso)
            0x0f, 0xab, 0x04, 0x24,             // 0x1007: bts dword [esp], eax    (load+store -> Tso)
            0x66, 0x0f, 0xb3, 0x4c, 0x24, 0x04, // 0x100b: btr word [esp+4], cx    (load+store -> Tso)
            0x0f, 0xbb, 0x54, 0x24, 0x08,       // 0x1011: btc dword [esp+8], edx  (load+store -> Tso)
            0x0f, 0xba, 0x64, 0x24, 0x08, 0x03, // 0x1016: bt dword [esp+8], 3     (imm8 -> Plain)
        ];
        for guest_base in [0u64, 0x90_0000_0000] {
            let f = apply_proven_i386(&x86_code, 0x1000, guest_base, &PolicyHints::EMPTY);
            assert_eq!(
                access_ords(&f),
                [
                    (0x1003, Ordering::Tso),
                    (0x1007, Ordering::Tso),
                    (0x1007, Ordering::Tso),
                    (0x100b, Ordering::Tso),
                    (0x100b, Ordering::Tso),
                    (0x1011, Ordering::Tso),
                    (0x1011, Ordering::Tso),
                    (0x1016, Ordering::Plain),
                ],
                "x86 guest_base={guest_base:#x}"
            );
            assert_eq!(f.provenance.len(), 1);
            assert_eq!(f.provenance[0].pc, 0x1016);
            assert_eq!(f.provenance[0].why, Provenance::Proof(PROOF_LOCAL_STACK));
        }
    }

    #[test]
    fn relax_vector_tso_only_relaxes_non_atomic_vectors_under_proven() {
        // Non-proven 128-bit vector loads/stores mixed with scalar int/float loads/stores,
        // atomics, fence, and rep movsb.
        #[rustfmt::skip]
        let code = [
            0x0f, 0x10, 0x03,             // 0x1000: movups xmm0, [rbx]       (V128 load)
            0x0f, 0x11, 0x01,             // 0x1003: movups [rcx], xmm0       (V128 store)
            0x8b, 0x03,                   // 0x1006: mov eax, [rbx]           (I32 load)
            0x89, 0x01,                   // 0x1008: mov [rcx], eax           (I32 store)
            0x48, 0x8b, 0x03,             // 0x100a: mov rax, [rbx]           (I64 load)
            0x48, 0x89, 0x01,             // 0x100d: mov [rcx], rax           (I64 store)
            0xf3, 0x0f, 0x10, 0x0b,       // 0x1010: movss xmm1, [rbx]        (F32 -> I32 load)
            0xf3, 0x0f, 0x11, 0x09,       // 0x1014: movss [rcx], xmm1        (F32 -> I32 store)
            0xf2, 0x0f, 0x10, 0x13,       // 0x1018: movsd xmm2, [rbx]        (F64 -> I64 load)
            0xf2, 0x0f, 0x11, 0x11,       // 0x101c: movsd [rcx], xmm2        (F64 -> I64 store)
            0xf0, 0x48, 0x0f, 0xc1, 0x03, // 0x1020: lock xadd [rbx], rax     (atomic RMW)
            0xf0, 0x48, 0x0f, 0xb1, 0x13, // 0x1025: lock cmpxchg [rbx], rdx  (atomic CAS)
            0x0f, 0xae, 0xf0,             // 0x102a: mfence                   (fence)
            0xf3, 0xa4,                   // 0x102d: rep movsb                (RepString)
        ];

        // 1. Policy::Proven + relax_vector_tso = false: every non-proven access stays Tso.
        let mut f_default = build(&code, 0x1000, 64).unwrap();
        apply_with_opts(&mut f_default, Policy::Proven, &PolicyHints::EMPTY, false);
        crate::ir::verify::verify(&f_default).unwrap();
        assert!(
            access_ords(&f_default)
                .iter()
                .all(|&(_, ord)| ord == Ordering::Tso),
            "default Proven must keep non-proven V128 and scalar accesses Tso"
        );
        assert!(f_default.provenance.is_empty());

        // 2. Policy::Proven + relax_vector_tso = true: V128 and XMM scalar (movss/movsd)
        //    load/store relax; GPR scalars (I32/I64), atomics, fence, and rep movsb stay Tso!
        let mut f_relaxed = build(&code, 0x1000, 64).unwrap();
        apply_with_opts(&mut f_relaxed, Policy::Proven, &PolicyHints::EMPTY, true);
        crate::ir::verify::verify(&f_relaxed).unwrap();
        assert_eq!(
            access_ords(&f_relaxed),
            [
                (0x1000, Ordering::Plain),
                (0x1003, Ordering::Plain),
                (0x1006, Ordering::Tso),
                (0x1008, Ordering::Tso),
                (0x100a, Ordering::Tso),
                (0x100d, Ordering::Tso),
                (0x1010, Ordering::Plain),
                (0x1014, Ordering::Plain),
                (0x1018, Ordering::Plain),
                (0x101c, Ordering::Plain),
                (0x102d, Ordering::Tso),
            ]
        );
        let prov: Vec<(u64, Provenance)> =
            f_relaxed.provenance.iter().map(|r| (r.pc, r.why)).collect();
        assert_eq!(
            prov,
            [0x1000, 0x1003, 0x1010, 0x1014, 0x1018, 0x101c]
                .map(|pc| (pc, Provenance::VectorRelaxed))
        );
        // Atomics and fence remain intact in IR.
        let mut saw_rmw = false;
        let mut saw_cas = false;
        let mut saw_fence = false;
        for b in &f_relaxed.blocks {
            for &v in &b.insts {
                match f_relaxed.op(v) {
                    Op::Rmw { .. } => saw_rmw = true,
                    Op::Cas { .. } => saw_cas = true,
                    Op::Fence(_) => saw_fence = true,
                    _ => {}
                }
            }
        }
        assert!(saw_rmw && saw_cas && saw_fence);

        // 3. Policy::Strict + relax_vector_tso = true: strict ALWAYS wins (V128 stays Tso).
        let mut f_strict = build(&code, 0x1000, 64).unwrap();
        apply_with_opts(&mut f_strict, Policy::Strict, &PolicyHints::EMPTY, true);
        crate::ir::verify::verify(&f_strict).unwrap();
        assert!(
            access_ords(&f_strict)
                .iter()
                .all(|&(_, ord)| ord == Ordering::Tso),
            "Policy::Strict must never relax V128 even when relax_vector_tso=true"
        );
        assert!(f_strict.provenance.is_empty());

        // 4. End-to-end codegen check: V128 movups load+store drops all ldapur/stlur/dmb ishld
        //    under Proven + relax_vector_tso=true, while Strict + relax_vector_tso=true keeps them.
        let v128_pair = [0x0f, 0x10, 0x03, 0x0f, 0x11, 0x01, 0xc3];
        let c_proven_off = translate_with_hints(
            &v128_pair,
            0x2000,
            &Options {
                policy: Policy::Proven,
                relax_vector_tso: false,
                ..Options::default()
            },
            &|_| false,
            &PolicyHints::EMPTY,
        )
        .unwrap();
        let c_proven_on = translate_with_hints(
            &v128_pair,
            0x2000,
            &Options {
                policy: Policy::Proven,
                relax_vector_tso: true,
                ..Options::default()
            },
            &|_| false,
            &PolicyHints::EMPTY,
        )
        .unwrap();
        let c_strict_on = translate_with_hints(
            &v128_pair,
            0x2000,
            &Options {
                policy: Policy::Strict,
                relax_vector_tso: true,
                ..Options::default()
            },
            &|_| false,
            &PolicyHints::EMPTY,
        )
        .unwrap();
        let (ld_off, st_off, dmb_off) = census(&c_proven_off.code);
        let (ld_on, st_on, dmb_on) = census(&c_proven_on.code);
        let (ld_s, st_s, dmb_s) = census(&c_strict_on.code);
        assert!(
            st_off >= 2 && dmb_off >= 1,
            "strict-vec should emit stlur + dmb ishld: st={st_off} dmb={dmb_off}"
        );
        // `ret` pops the 64-bit return address with a scalar `ldapur` (must stay TSO),
        // while `movups` load+store emit plain `ldr q`/`str q` with zero `stlur`/`dmb ishld`.
        assert_eq!(
            (ld_on, st_on, dmb_on),
            (ld_off, 0, 0),
            "relaxed V128 load+store should keep ret's scalar ldapur and drop all stlur/dmb ishld"
        );
        assert_eq!(
            (ld_s, st_s, dmb_s),
            (ld_off, st_off, dmb_off),
            "Strict + relax_vector_tso=true must match strict V128 TSO"
        );

        // 4b. AVX 256-bit `vmovups ymm0, [rbx]; vmovups [rcx], ymm0` relaxes symmetrically
        //     under Proven + relax_vector_tso=true (and stays Tso when false or Strict).
        let avx_pair = [0xc5, 0xfc, 0x10, 0x03, 0xc5, 0xfc, 0x11, 0x01];
        let mut f_avx = crate::frontend::build_cfg(
            &avx_pair,
            0x2100,
            64,
            crate::frontend::Cfg {
                avx: true,
                ..crate::frontend::Cfg::default()
            },
        )
        .unwrap();
        apply_with_opts(&mut f_avx, Policy::Proven, &PolicyHints::EMPTY, true);
        assert_eq!(
            access_ords(&f_avx),
            [
                (0x2100, Ordering::Plain),
                (0x2100, Ordering::Plain),
                (0x2104, Ordering::Plain),
            ]
        );
        assert!(
            f_avx
                .provenance
                .iter()
                .all(|r| r.why == Provenance::VectorRelaxed)
        );

        // 5. Stronger static proof (PROOF_LOCAL_STACK) takes precedence over VectorRelaxed.
        #[rustfmt::skip]
        let stack_vec = [
            0x48, 0x83, 0xec, 0x20,       // 0x3000: sub rsp, 0x20
            0x0f, 0x11, 0x04, 0x24,       // 0x3004: movups [rsp], xmm0 (local stack -> PROOF_LOCAL_STACK)
            0x0f, 0x10, 0x03,             // 0x3008: movups xmm0, [rbx] (shared -> VectorRelaxed)
        ];
        let mut f_stack = build(&stack_vec, 0x3000, 64).unwrap();
        apply_with_opts(&mut f_stack, Policy::Proven, &PolicyHints::EMPTY, true);
        let got: Vec<(u64, Provenance)> =
            f_stack.provenance.iter().map(|r| (r.pc, r.why)).collect();
        assert_eq!(
            got,
            [
                (0x3004, Provenance::Proof(PROOF_LOCAL_STACK)),
                (0x3008, Provenance::VectorRelaxed),
            ]
        );
    }

    /// x87 and SSE/AVX/MMX scalar data accesses (IR `fp`), and x87 control words.
    #[rustfmt::skip]
    const FP_MIX: &[u8] = &[
        0xd9, 0x03,                   // 0x1000: fld dword [rbx]        (fp load)
        0xdd, 0x03,                   // 0x1002: fld qword [rbx]        (fp load)
        0xdc, 0x03,                   // 0x1004: fadd qword [rbx]       (fp load)
        0xd8, 0x0b,                   // 0x1006: fmul dword [rbx]       (fp load)
        0xdd, 0x19,                   // 0x1008: fstp qword [rcx]       (fp store)
        0xd9, 0x19,                   // 0x100a: fstp dword [rcx]       (fp store)
        0xd9, 0x2b,                   // 0x100c: fldcw [rbx]            (control: Tso)
        0xd9, 0x39,                   // 0x100e: fnstcw [rcx]           (control: Tso)
        0xdd, 0x39,                   // 0x1010: fnstsw [rcx]           (control: Tso)
        0xdb, 0x03,                   // 0x1012: fild dword [rbx]       (integer: Tso)
        0xf3, 0x0f, 0x58, 0x03,       // 0x1014: addss xmm0, [rbx]      (fp load)
        0xf2, 0x0f, 0x59, 0x03,       // 0x1018: mulsd xmm0, [rbx]      (fp load)
        0x66, 0x0f, 0x6e, 0x03,       // 0x101c: movd xmm0, [rbx]       (fp load)
        0x66, 0x0f, 0xd6, 0x01,       // 0x1020: movq [rcx], xmm0       (fp store)
        0x0f, 0x13, 0x01,             // 0x1024: movlps [rcx], xmm0     (fp store)
        0x0f, 0x6f, 0x0b,             // 0x1027: movq mm1, [rbx]        (fp load)
        0x0f, 0x7f, 0x09,             // 0x102a: movq [rcx], mm1        (fp store)
        0xf3, 0x0f, 0x2a, 0x03,       // 0x102d: cvtsi2ss xmm0, [rbx]   (integer source: Tso)
        0xdb, 0x2b,                   // 0x1031: fld tword [rbx]        (2 fp loads; ends region)
    ];
    const FP_MIX_FP_PCS: [u64; 14] = [
        0x1000, 0x1002, 0x1004, 0x1006, 0x1008, 0x100a, 0x1014, 0x1018, 0x101c, 0x1020, 0x1024,
        0x1027, 0x102a, 0x1031,
    ];

    fn fp_mix_ords(p: Policy, relax: Relax) -> Func {
        let mut f = build(FP_MIX, 0x1000, 64).unwrap();
        apply_with_relax(&mut f, p, &PolicyHints::EMPTY, relax);
        crate::ir::verify::verify(&f).unwrap();
        f
    }

    const ALL: Relax = Relax {
        vector_tso: true,
        memcpy_tso: true,
        stack_tso: false,
        ..Relax::NONE
    };

    #[test]
    fn relax_vector_tso_relaxes_x87_and_scalar_fp_data_but_never_control_words() {
        // Proven + relax: exactly the FP data accesses relax, as VectorRelaxed.
        let f = fp_mix_ords(Policy::Proven, ALL);
        let ords = access_ords(&f);
        for &(pc, ord) in &ords {
            let fp = FP_MIX_FP_PCS.contains(&pc);
            assert_eq!(
                ord,
                if fp { Ordering::Plain } else { Ordering::Tso },
                "pc {pc:#x}"
            );
        }
        assert!(
            ords.iter().any(|&(pc, _)| pc == 0x100c),
            "fldcw is a load: {ords:x?}"
        );
        assert!(ords.iter().any(|&(pc, _)| pc == 0x1012), "fild is a load");
        assert!(
            ords.iter().any(|&(pc, _)| pc == 0x102d),
            "cvtsi2ss is a load"
        );
        assert_eq!(ords.iter().filter(|o| o.0 == 0x1031).count(), 2, "fld m80");
        assert!(
            f.provenance
                .iter()
                .all(|r| r.why == Provenance::VectorRelaxed)
        );
        assert_eq!(
            f.provenance.len(),
            ords.iter().filter(|o| o.1 == Ordering::Plain).count()
        );

        // Proven without vector relaxation (memcpy only): every FP access stays Tso.
        let f = fp_mix_ords(
            Policy::Proven,
            Relax {
                memcpy_tso: true,
                ..Relax::NONE
            },
        );
        assert!(access_ords(&f).iter().all(|o| o.1 == Ordering::Tso));
        assert!(f.provenance.is_empty());

        // ...unless a frame proof covers the pc (stronger provenance wins).
        let frame = [AddrRange::new(0x1000, 0x1002)];
        let mut f = build(FP_MIX, 0x1000, 64).unwrap();
        apply_with_relax(
            &mut f,
            Policy::Proven,
            &PolicyHints {
                frame_ranges: &frame,
                ..PolicyHints::EMPTY
            },
            Relax::NONE,
        );
        let got: Vec<(u64, Provenance)> = f.provenance.iter().map(|r| (r.pc, r.why)).collect();
        assert_eq!(got, [(0x1000, Provenance::Proof(PROOF_FRAME_SLOT))]);

        // Strict + every relaxation: all Tso, no provenance.
        let f = fp_mix_ords(Policy::Strict, ALL);
        assert!(access_ords(&f).iter().all(|o| o.1 == Ordering::Tso));
        assert!(f.provenance.is_empty());
    }

    #[test]
    fn relax_vector_tso_compiles_fp_data_to_plain_ldr_str() {
        // fld qword [rbx]; fadd qword [rbx+8]; fstp qword [rcx];
        // movss xmm0, [rbx]; mulss xmm0, [rbx+4]; movss [rcx+4], xmm0
        #[rustfmt::skip]
        let code = [
            0xdd, 0x03,
            0xdc, 0x43, 0x08,
            0xdd, 0x19,
            0xf3, 0x0f, 0x10, 0x03,
            0xf3, 0x0f, 0x59, 0x43, 0x04,
            0xf3, 0x0f, 0x11, 0x41, 0x04,
        ];
        let compile = |policy, relax_vector_tso| {
            translate_with_hints(
                &code,
                0x1000,
                &Options {
                    policy,
                    relax_vector_tso,
                    relax_memcpy_tso: true,
                    ..Options::default()
                },
                &|_| false,
                &PolicyHints::EMPTY,
            )
            .unwrap()
        };
        let strict = compile(Policy::Strict, true);
        let off = compile(Policy::Proven, false);
        let on = compile(Policy::Proven, true);
        let (ld_s, st_s, _) = census(&strict.code);
        assert!(ld_s >= 4 && st_s >= 2, "strict: ldapur {ld_s} stlur {st_s}");
        assert_eq!(census(&off.code), census(&strict.code));
        assert!(strict.relaxed.is_empty() && off.relaxed.is_empty());
        let (ld, st, dmb) = census(&on.code);
        assert_eq!(
            (ld, st, dmb),
            (0, 0, 0),
            "relaxed FP data: plain ldr/str only"
        );
        assert_eq!(on.relaxed.len(), 6);
        // Hot code (before the first fault stub; shared stubs vary in size).
        let main = |c: &crate::backend::Compiled| {
            c.faults
                .iter()
                .map(|f| f.1)
                .min()
                .unwrap_or(c.code.len() as u32)
        };
        assert!(main(&on) <= main(&off));
    }

    #[test]
    fn relax_memcpy_tso_relaxes_rep_string_under_proven_only() {
        // rep movsb; (new region) rep stosq
        for (code, pc) in [
            ([0xf3, 0xa4, 0x90], 0x1000u64),
            ([0xf3, 0x48, 0xab], 0x2000),
        ] {
            let ord_of = |p: Policy, relax: Relax| {
                let mut f = build(&code, pc, 64).unwrap();
                apply_with_relax(&mut f, p, &PolicyHints::EMPTY, relax);
                let o = access_ords(&f);
                assert_eq!(o.len(), 1, "{o:?}");
                (
                    o[0].1,
                    f.provenance.iter().map(|r| r.why).collect::<Vec<_>>(),
                )
            };
            assert_eq!(ord_of(Policy::Strict, ALL), (Ordering::Tso, alloc::vec![]));
            assert_eq!(
                ord_of(
                    Policy::Proven,
                    Relax {
                        vector_tso: true,
                        ..Relax::NONE
                    }
                ),
                (Ordering::Tso, alloc::vec![])
            );
            assert_eq!(
                ord_of(Policy::Proven, ALL),
                (Ordering::Plain, alloc::vec![Provenance::MemcpyRelaxed])
            );

            // Codegen: no dmb ish / ldapur / stlur in the relaxed loop.
            let compile = |policy, relax_memcpy_tso| {
                translate_with_hints(
                    &code,
                    pc,
                    &Options {
                        policy,
                        relax_vector_tso: true,
                        relax_memcpy_tso,
                        ..Options::default()
                    },
                    &|_| false,
                    &PolicyHints::EMPTY,
                )
                .unwrap()
            };
            let dmb_ish = |c: &[u8]| {
                c.as_chunks::<4>()
                    .0
                    .iter()
                    .filter(|w| u32::from_le_bytes(**w) == 0xd503_3bbf)
                    .count()
            };
            let strict = compile(Policy::Strict, true);
            let tso = compile(Policy::Proven, false);
            let plain = compile(Policy::Proven, true);
            assert!(dmb_ish(&strict.code) >= 1 && census(&strict.code).1 >= 1);
            assert_eq!(strict.code, tso.code);
            assert_eq!(dmb_ish(&plain.code), 0);
            let (ld, st, dmb) = census(&plain.code);
            assert_eq!((ld, st, dmb), (0, 0, 0));
            assert_eq!(plain.relaxed.len(), 1);
            assert_eq!(plain.relaxed[0].why, Provenance::MemcpyRelaxed);
        }
    }

    #[test]
    fn relax_memcpy_tso_relaxes_non_rep_movs_and_stos_under_proven_only() {
        // Non-REP movsb (0xa4), movsw (0x66 0xa5), movsd (0xa5), stosd (0xab), stosb (0xaa)
        for (code, pc, expected_accesses) in [
            (&[0xa4, 0x90][..], 0x1000u64, 2usize), // movsb; nop (load + store)
            (&[0x66, 0xa5, 0x90][..], 0x2000, 2),   // movsw; nop (load + store)
            (&[0xa5, 0x90][..], 0x3000, 2),         // movsd; nop (load + store)
            (&[0xab, 0x90][..], 0x4000, 1),         // stosd; nop (store)
            (&[0xaa, 0x90][..], 0x5000, 1),         // stosb; nop (store)
        ] {
            for mode in [crate::Mode::X86, crate::Mode::X64] {
                let compile = |policy, relax_memcpy_tso| {
                    translate_with_hints(
                        code,
                        pc,
                        &Options {
                            mode,
                            policy,
                            relax_memcpy_tso,
                            ..Options::default()
                        },
                        &|_| false,
                        &PolicyHints::EMPTY,
                    )
                    .unwrap()
                };
                let strict = compile(Policy::Strict, true);
                let no_relax = compile(Policy::Proven, false);
                let relaxed = compile(Policy::Proven, true);
                assert!(strict.relaxed.is_empty(), "{mode:?} strict");
                assert!(no_relax.relaxed.is_empty(), "{mode:?} no_relax");
                assert_eq!(strict.code, no_relax.code, "{mode:?} strict == no_relax");
                let (sld, sst, _) = census(&strict.code);
                assert_eq!(sld + sst, expected_accesses, "{mode:?} strict census");
                let (rld, rst, rdmb) = census(&relaxed.code);
                assert_eq!((rld, rst, rdmb), (0, 0, 0), "{mode:?} relaxed census");
                let memcpy_provs: Vec<_> = relaxed
                    .relaxed
                    .iter()
                    .filter(|r| r.why == Provenance::MemcpyRelaxed)
                    .collect();
                assert_eq!(
                    memcpy_provs.len(),
                    expected_accesses,
                    "{mode:?}: {memcpy_provs:?}"
                );
            }
        }
        // cmpsb (0xa6), scasb (0xae), lodsb (0xac) MUST stay TSO even with relax_memcpy_tso=true.
        for (code, pc) in [
            (&[0xa6, 0x90][..], 0x6000u64),
            (&[0xae, 0x90][..], 0x7000),
            (&[0xac, 0x90][..], 0x8000),
        ] {
            let compiled = translate_with_hints(
                code,
                pc,
                &Options {
                    policy: Policy::Proven,
                    relax_memcpy_tso: true,
                    ..Options::default()
                },
                &|_| false,
                &PolicyHints::EMPTY,
            )
            .unwrap();
            assert!(
                compiled.relaxed.is_empty(),
                "pc={pc:#x}: {:?}",
                compiled.relaxed
            );
            let (ld, st, _) = census(&compiled.code);
            assert!(ld + st >= 1, "pc={pc:#x} expected TSO accesses");
        }
    }

    const STACK: Relax = Relax {
        vector_tso: false,
        memcpy_tso: false,
        stack_tso: true,
        ..Relax::NONE
    };

    /// `Op::Rmw` / `Op::Cas` count: `lock`ed and `xchg` accesses.
    fn atomics(f: &Func) -> usize {
        f.blocks
            .iter()
            .flat_map(|b| &b.insts)
            .filter(|&&v| matches!(f.op(v), Op::Rmw { .. } | Op::Cas { .. }))
            .count()
    }

    /// FEX `IsNonTSOReg` parity (`ARMOR_STACK_TSO=0`): exactly the RSP-based
    /// operands and `push`/`pop`/`call` relax; heap accesses, a copy of RSP
    /// in another register, `bt*` memory forms and atomics keep their order.
    #[test]
    fn relax_stack_tso_relaxes_rsp_operands_and_push_pop_call_only() {
        #[rustfmt::skip]
        let code = [
            0x48, 0x89, 0x23,                   // 0x1000: mov [rbx], rsp          heap (RSP escapes)
            0x48, 0x8b, 0x44, 0x24, 0x08,       // 0x1003: mov rax, [rsp+8]        stack
            0x48, 0x89, 0x44, 0x24, 0x10,       // 0x1008: mov [rsp+0x10], rax     stack
            0x51,                               // 0x100d: push rcx                stack
            0x5a,                               // 0x100e: pop rdx                 stack
            0x48, 0x8b, 0x30,                   // 0x100f: mov rsi, [rax]          heap
            0x48, 0x89, 0xe7,                   // 0x1012: mov rdi, rsp
            0x48, 0x89, 0x07,                   // 0x1015: mov [rdi], rax          RDI-based: TSO
            0x48, 0x8b, 0x04, 0xcc,             // 0x1018: mov rax, [rsp+rcx*8]    stack (SIB base)
            0xf0, 0x48, 0x83, 0x04, 0x24, 0x00, // 0x101c: lock add qword [rsp], 0 atomic
            0x48, 0x87, 0x04, 0x24,             // 0x1022: xchg [rsp], rax         atomic
            0x0f, 0xab, 0x04, 0x24,             // 0x1026: bts [rsp], eax          TSO (FEX too)
            0xff, 0x74, 0x24, 0x08,             // 0x102a: push qword [rsp+8]      stack, stack
            0xff, 0x33,                         // 0x102e: push qword [rbx]        heap, stack
            0x8f, 0x03,                         // 0x1030: pop qword [rbx]         stack, heap
            0xf2, 0x0f, 0x10, 0x44, 0x24, 0x08, // 0x1032: movsd xmm0, [rsp+8]     stack (fp)
            0xe8, 0x00, 0x00, 0x00, 0x00,       // 0x1038: call 0x103d             stack
        ];
        let (t, p) = (Ordering::Tso, Ordering::Plain);
        let relaxed = [
            (0x1000, t),
            (0x1003, p),
            (0x1008, p),
            (0x100d, p),
            (0x100e, p),
            (0x100f, t),
            (0x1015, t),
            (0x1018, p),
            (0x1026, t),
            (0x1026, t),
            (0x102a, p),
            (0x102a, p),
            (0x102e, t),
            (0x102e, p),
            (0x1030, p),
            (0x1030, t),
            (0x1032, p),
            (0x1038, p),
        ];
        let run = |pol: Policy, relax: Relax| {
            let mut f = build(&code, 0x1000, 64).unwrap();
            apply_with_relax(&mut f, pol, &PolicyHints::EMPTY, relax);
            crate::ir::verify::verify(&f).unwrap();
            f
        };
        let on = run(Policy::Proven, STACK);
        assert_eq!(access_ords(&on), relaxed, "{on}");
        assert_eq!(atomics(&on), 2, "lock add / xchg stay atomic");
        assert!(
            on.provenance
                .iter()
                .all(|r| r.why == Provenance::StackRelaxed)
        );
        assert_eq!(
            on.provenance.len(),
            relaxed.iter().filter(|r| r.1 == p).count()
        );
        // Default (off) and Strict: every access stays TSO, as before.
        for f in [run(Policy::Proven, Relax::NONE), run(Policy::Strict, STACK)] {
            assert!(access_ords(&f).iter().all(|r| r.1 == t), "{f}");
            assert_eq!(atomics(&f), 2);
            assert!(f.provenance.is_empty());
        }
        // Other relaxations leave the stack alone.
        let vec = run(Policy::Proven, ALL);
        assert!(
            vec.provenance
                .iter()
                .all(|r| r.why != Provenance::StackRelaxed)
        );
        // `ret` and `leave` pop through RSP/RBP: stack.
        for code in [&[0x5a, 0xc3][..], &[0xc9, 0xc3][..]] {
            let mut f = build(code, 0x2000, 64).unwrap();
            apply_with_relax(&mut f, Policy::Proven, &PolicyHints::EMPTY, STACK);
            let o = access_ords(&f);
            assert_eq!(o.len(), 2, "{f}");
            assert!(o.iter().all(|r| r.1 == p), "{f}");
        }
    }

    /// `Mode::X86` (WoW64), with and without `guest_base`: ESP operands,
    /// `push`/`pop`/`pushad`/`popad`/`pushfd`/`popfd`/`enter`/`leave`/`ret`
    /// and x87 data relax; heap and `lock` accesses do not.
    #[test]
    fn relax_stack_tso_i386_covers_implicit_stack_ops() {
        #[rustfmt::skip]
        let code = [
            0x89, 0x23,                   // 0x1000: mov [ebx], esp      heap (ESP escapes)
            0x8b, 0x44, 0x24, 0x08,       // 0x1002: mov eax, [esp+8]    stack
            0x89, 0x44, 0x24, 0x0c,       // 0x1006: mov [esp+0xc], eax  stack
            0x51,                         // 0x100a: push ecx            stack
            0x5a,                         // 0x100b: pop edx             stack
            0x8b, 0x30,                   // 0x100c: mov esi, [eax]      heap
            0x60,                         // 0x100e: pushad              8 stack stores
            0x61,                         // 0x100f: popad               7 stack loads
            0x9c,                         // 0x1010: pushfd              stack
            0x9d,                         // 0x1011: popfd               stack
            0xc8, 0x10, 0x00, 0x00,       // 0x1012: enter 0x10, 0       stack
            0xc9,                         // 0x1016: leave               stack
            0xf0, 0x83, 0x04, 0x24, 0x00, // 0x1017: lock add [esp], 0   atomic
            0xd9, 0x1c, 0x24,             // 0x101c: fstp dword [esp]    stack (x87 data)
            0xc3,                         // 0x101f: ret                 stack
        ];
        for guest_base in [0u64, 0x90_0000_0000] {
            let run = |relax: Relax| {
                let mut f = crate::frontend::build_cfg(
                    &code,
                    0x1000,
                    64,
                    crate::frontend::Cfg {
                        x86: true,
                        guest_base,
                        ..crate::frontend::Cfg::default()
                    },
                )
                .unwrap();
                apply_with_relax(&mut f, Policy::Proven, &PolicyHints::EMPTY, relax);
                crate::ir::verify::verify(&f).unwrap();
                f
            };
            let f = run(STACK);
            let ords = access_ords(&f);
            let heap = [0x1000, 0x100c];
            // 2 heap + 25 stack: 2 operands, push, pop, 8 + 7 pushad/popad,
            // pushfd, popfd, enter, leave, fstp, ret.
            assert_eq!(ords.len(), 27, "{f}");
            for &(pc, o) in &ords {
                let want = if heap.contains(&pc) {
                    Ordering::Tso
                } else {
                    Ordering::Plain
                };
                assert_eq!(o, want, "guest_base={guest_base:#x} pc {pc:#x}\n{f}");
            }
            assert_eq!(atomics(&f), 1, "lock add stays atomic");
            let off = run(Relax::NONE);
            assert!(access_ords(&off).iter().all(|r| r.1 == Ordering::Tso));
        }
    }

    /// The codegen side: with `relax_stack_tso` the stack accesses become
    /// plain `ldr`/`str` and only the heap ones keep `ldapur`/`stlur`;
    /// without it (default) the code is byte-identical to before.
    #[test]
    fn relax_stack_tso_codegen_keeps_heap_ordered() {
        // Every acquire/release load and store: LDAPUR/STLUR, LDAPR, LDAR, STLR.
        let acq_rel = |code: &[u8]| {
            let mut n = (0, 0);
            for w in code
                .as_chunks::<4>()
                .0
                .iter()
                .map(|w| u32::from_le_bytes(*w))
            {
                if w & 0x3f20_0c00 == 0x1900_0000 {
                    match (w >> 22) & 3 {
                        0 => n.1 += 1,
                        1 => n.0 += 1,
                        _ => {}
                    }
                }
                if w & 0x3fff_fc00 == 0x38bf_c000 || w & 0x3fff_fc00 == 0x08df_fc00 {
                    n.0 += 1;
                }
                if w & 0x3fff_fc00 == 0x089f_fc00 {
                    n.1 += 1;
                }
            }
            n
        };
        #[rustfmt::skip]
        let x64 = [
            0x48, 0x89, 0x23,             // mov [rbx], rsp       heap store
            0x48, 0x8b, 0x44, 0x24, 0x08, // mov rax, [rsp+8]     stack load
            0x48, 0x89, 0x44, 0x24, 0x10, // mov [rsp+0x10], rax  stack store
            0x48, 0x8b, 0x4b, 0x08,       // mov rcx, [rbx+8]     heap load
            0x48, 0x89, 0x4b, 0x10,       // mov [rbx+0x10], rcx  heap store
            0x50,                         // push rax             stack store
            0x5a,                         // pop rdx              stack load
            0xc3,                         // ret                  stack load
        ];
        #[rustfmt::skip]
        let x86 = [
            0x89, 0x23,                   // mov [ebx], esp       heap store
            0x8b, 0x44, 0x24, 0x08,       // mov eax, [esp+8]     stack load
            0x89, 0x44, 0x24, 0x0c,       // mov [esp+0xc], eax   stack store
            0x8b, 0x4b, 0x08,             // mov ecx, [ebx+8]     heap load
            0x89, 0x4b, 0x10,             // mov [ebx+0x10], ecx  heap store
            0x50,                         // push eax             stack store
            0x5a,                         // pop edx              stack load
            0xc3,                         // ret                  stack load
        ];
        for (code, mode) in [(&x64[..], crate::Mode::X64), (&x86[..], crate::Mode::X86)] {
            let compile = |policy, relax_stack_tso| {
                translate_with_hints(
                    code,
                    0x1000,
                    &Options {
                        mode,
                        policy,
                        relax_stack_tso,
                        ..Options::default()
                    },
                    &|_| false,
                    &PolicyHints::EMPTY,
                )
                .unwrap()
            };
            let strict = compile(Policy::Strict, true);
            let tso = compile(Policy::Proven, false);
            let plain = compile(Policy::Proven, true);
            assert_eq!(strict.code, compile(Policy::Strict, false).code, "{mode:?}");
            assert!(
                tso.relaxed.is_empty(),
                "{mode:?}: RSP escaped, nothing proven"
            );
            // Everything TSO; `tso_forward` hands the `push`'s value to the
            // `pop` (no ordered load between them: x86 store forwarding).
            assert_eq!(acq_rel(&tso.code), (3, 4), "{mode:?}: everything TSO");
            let no_fwd = translate_with_hints(
                code,
                0x1000,
                &Options {
                    mode,
                    policy: Policy::Proven,
                    tso_forward: false,
                    ..Options::default()
                },
                &|_| false,
                &PolicyHints::EMPTY,
            )
            .unwrap();
            assert_eq!(acq_rel(&no_fwd.code), (4, 4), "{mode:?}: no forwarding");
            assert_eq!(acq_rel(&plain.code), (1, 2), "{mode:?}: heap only");
            // 5 stack accesses; opt forwards the plain `push` to the `pop`.
            assert_eq!(plain.relaxed.len(), 4, "{mode:?}");
            assert!(
                plain
                    .relaxed
                    .iter()
                    .all(|r| r.why == Provenance::StackRelaxed)
            );
        }
    }

    /// `(pc, op)` for every access and fence, in block order.
    fn access_and_fence_ops(f: &Func) -> Vec<(u64, Op)> {
        let mut out = Vec::new();
        let mut pc = f.pc;
        for b in &f.blocks {
            for &v in &b.insts {
                match f.op(v) {
                    Op::GuestPc(p) => pc = p,
                    op @ (Op::Load { .. } | Op::Store { .. } | Op::Fence(_) | Op::Rmw { .. }) => {
                        out.push((pc, op))
                    }
                    _ => {}
                }
            }
        }
        out
    }

    /// Volatile-metadata semantics: inside a `/volatileMetadata` range,
    /// unlisted accesses relax and listed (volatile) ones keep TSO with a load
    /// fence before each listed load and a store fence after each listed
    /// store, so a seqlock or lock-free queue keeps x86's load->load and
    /// store->store order against the relaxed accesses around it.
    #[test]
    fn listed_volatile_accesses_in_metadata_ranges_are_fenced() {
        use crate::ir::Fence;
        #[rustfmt::skip]
        let code = [
            0x48, 0x8b, 0x03,             // 0x4000: mov rax, [rbx]      unlisted
            0x48, 0x8b, 0x11,             // 0x4003: mov rdx, [rcx]      listed load
            0x48, 0x89, 0x01,             // 0x4006: mov [rcx], rax      listed store
            0x48, 0x89, 0x13,             // 0x4009: mov [rbx], rdx      unlisted
            0x48, 0x01, 0x01,             // 0x400c: add [rcx], rax      listed load + store
            0xf0, 0x48, 0x01, 0x01,       // 0x400f: lock add [rcx], rax listed atomic
        ];
        // As `hints::parse_volatile_metadata` builds them: the code range minus
        // one-byte holes at the listed RVAs, and the holes themselves.
        let meta = [
            AddrRange::new(0x4000, 0x4003),
            AddrRange::new(0x4004, 0x4006),
            AddrRange::new(0x4007, 0x400c),
            AddrRange::new(0x400d, 0x400f),
            AddrRange::new(0x4010, 0x4013),
        ];
        let listed = [
            AddrRange::new(0x4003, 0x4004),
            AddrRange::new(0x4006, 0x4007),
            AddrRange::new(0x400c, 0x400d),
            AddrRange::new(0x400f, 0x4010),
        ];
        let hints = PolicyHints {
            metadata_ranges: &meta,
            volatile_ranges: &listed,
            ..PolicyHints::EMPTY
        };
        let f = apply_proven_ir(&code, 0x4000, &hints);
        let got: Vec<(u64, &str)> = access_and_fence_ops(&f)
            .into_iter()
            .map(|(pc, op)| {
                let what = match op {
                    Op::Fence(Fence::Load) => "fence.ld",
                    Op::Fence(Fence::Store) => "fence.st",
                    Op::Fence(Fence::Full) => "fence",
                    Op::Load {
                        ord: Ordering::Plain,
                        ..
                    } => "ld.plain",
                    Op::Load {
                        ord: Ordering::Tso, ..
                    } => "ld.tso",
                    Op::Store {
                        ord: Ordering::Plain,
                        ..
                    } => "st.plain",
                    Op::Store {
                        ord: Ordering::Tso, ..
                    } => "st.tso",
                    Op::Rmw { .. } => "rmw",
                    _ => "?",
                };
                (pc, what)
            })
            .collect();
        assert_eq!(
            got,
            [
                (0x4000, "ld.plain"),
                (0x4003, "fence.ld"),
                (0x4003, "ld.tso"),
                (0x4006, "st.tso"),
                (0x4006, "fence.st"),
                (0x4009, "st.plain"),
                (0x400c, "fence.ld"),
                (0x400c, "ld.tso"),
                (0x400c, "st.tso"),
                (0x400c, "fence.st"),
                (0x400f, "rmw"),
            ],
            "{f}"
        );

        // Without the listed set (`/volatileMetadata` off, or a parse that
        // found no listed accesses) nothing is fenced.
        let off = PolicyHints {
            metadata_ranges: &meta,
            ..PolicyHints::EMPTY
        };
        let f = apply_proven_ir(&code, 0x4000, &off);
        assert!(
            !access_and_fence_ops(&f)
                .iter()
                .any(|(_, op)| matches!(op, Op::Fence(_))),
            "{f}"
        );
        // Strict never consults hints: no relaxation, no extra fences.
        let mut fs = build(&code, 0x4000, 64).unwrap();
        apply_with_hints(&mut fs, Policy::Strict, &hints);
        assert!(
            !access_and_fence_ops(&fs)
                .iter()
                .any(|(_, op)| matches!(op, Op::Fence(_))),
            "{fs}"
        );
    }

    /// FEX keeps a listed access TSO whatever its class (`IsTSOEnabled` with
    /// `ForceEnabledFenced`): vector relaxation must not drop it to `Plain`.
    #[test]
    fn listed_vector_access_stays_tso_under_vector_relaxation() {
        #[rustfmt::skip]
        let code = [
            0x0f, 0x10, 0x03,             // 0x5000: movups xmm0, [rbx]  unlisted
            0x0f, 0x10, 0x09,             // 0x5003: movups xmm1, [rcx]  listed
        ];
        let meta = [
            AddrRange::new(0x5000, 0x5003),
            AddrRange::new(0x5004, 0x5006),
        ];
        let listed = [AddrRange::new(0x5003, 0x5004)];
        let mut f = build(&code, 0x5000, 64).unwrap();
        apply_with_relax(
            &mut f,
            Policy::Proven,
            &PolicyHints {
                metadata_ranges: &meta,
                volatile_ranges: &listed,
                ..PolicyHints::EMPTY
            },
            Relax {
                vector_tso: true,
                ..Relax::NONE
            },
        );
        crate::ir::verify::verify(&f).unwrap();
        let ords = access_ords(&f);
        assert!(
            ords.iter()
                .any(|&(pc, o)| pc == 0x5000 && o == Ordering::Plain),
            "{f}"
        );
        assert!(
            ords.iter()
                .filter(|&&(pc, _)| pc == 0x5003)
                .all(|&(_, o)| o == Ordering::Tso),
            "{f}"
        );
        assert!(
            access_and_fence_ops(&f)
                .iter()
                .any(|(pc, op)| *pc == 0x5003 && matches!(op, Op::Fence(crate::ir::Fence::Load))),
            "{f}"
        );
    }

    /// The machine code: a `dmb ishld` before each listed load-acquire and a
    /// `dmb ishst` after each listed store-release, none without the list.
    #[test]
    fn listed_volatile_accesses_compile_to_dmb_ishld_and_dmb_ishst() {
        const DMB_ISHLD: u32 = 0xd503_39bf;
        const DMB_ISHST: u32 = 0xd503_3abf;
        #[rustfmt::skip]
        let code = [
            0x48, 0x8b, 0x03,             // 0x6000: mov rax, [rbx]      unlisted (seqlock data)
            0x48, 0x8b, 0x51, 0x08,       // 0x6003: mov rdx, [rcx+8]    listed load (sequence)
            0x48, 0x89, 0x01,             // 0x6007: mov [rcx], rax      listed store (sequence)
            0x48, 0x89, 0x13,             // 0x600a: mov [rbx], rdx      unlisted (seqlock data)
        ];
        let meta = [
            AddrRange::new(0x6000, 0x6003),
            AddrRange::new(0x6004, 0x6007),
            AddrRange::new(0x6008, 0x600d),
        ];
        let listed = [
            AddrRange::new(0x6003, 0x6004),
            AddrRange::new(0x6007, 0x6008),
        ];
        let opts = Options {
            policy: Policy::Proven,
            ..Options::default()
        };
        let words = |hints: &PolicyHints<'_>| -> Vec<u32> {
            let c = translate_with_hints(&code, 0x6000, &opts, &|_| false, hints).unwrap();
            c.code
                .as_chunks::<4>()
                .0
                .iter()
                .map(|w| u32::from_le_bytes(*w))
                .collect()
        };
        let fenced = words(&PolicyHints {
            metadata_ranges: &meta,
            volatile_ranges: &listed,
            ..PolicyHints::EMPTY
        });
        let count = |w: &[u32], x: u32| w.iter().filter(|&&y| y == x).count();
        assert_eq!(count(&fenced, DMB_ISHLD), 1, "{fenced:08x?}");
        assert_eq!(count(&fenced, DMB_ISHST), 1, "{fenced:08x?}");
        let unfenced = words(&PolicyHints {
            metadata_ranges: &meta,
            ..PolicyHints::EMPTY
        });
        assert_eq!(count(&unfenced, DMB_ISHLD), 0);
        assert_eq!(count(&unfenced, DMB_ISHST), 0);
        // With llvm-mc: the fence sits right before the load-acquire and right
        // after the store-release (no other memory access in between).
        if let Some(lines) = crate::backend::a64::tests::disassemble(&fenced) {
            let mem = |l: &alloc::string::String| {
                let m = l.split_whitespace().next().unwrap_or("");
                (m.starts_with("ld") || m.starts_with("st")) && !m.starts_with("stp") || m == "dmb"
            };
            let accesses: Vec<&alloc::string::String> = lines.iter().filter(|l| mem(l)).collect();
            let ld = accesses.iter().position(|l| l.contains("ishld")).unwrap();
            let st = accesses.iter().position(|l| l.contains("ishst")).unwrap();
            let next = accesses[ld + 1].split_whitespace().next().unwrap();
            let prev = accesses[st - 1].split_whitespace().next().unwrap();
            assert!(
                next.starts_with("ldap") || next.starts_with("ldar"),
                "{lines:#?}"
            );
            assert!(prev.starts_with("stl"), "{lines:#?}");
        }
    }

    #[test]
    fn nontemporal_stores_relax_only_under_proven() {
        // movnti [rbx], eax; movntdq [rcx], xmm0; mov [rdx], eax
        #[rustfmt::skip]
        let code = [
            0x0f, 0xc3, 0x03,       // 0x7000: movnti [rbx], eax
            0x66, 0x0f, 0xe7, 0x01, // 0x7003: movntdq [rcx], xmm0
            0x89, 0x02,             // 0x7007: mov [rdx], eax
        ];
        let mut strict = build(&code, 0x7000, 64).unwrap();
        apply(&mut strict, Policy::Strict);
        assert!(strict.provenance.is_empty());
        assert!(
            access_ords(&strict)
                .iter()
                .all(|&(_, o)| o == Ordering::Tso)
        );

        let proven = apply_proven_ir(&code, 0x7000, &PolicyHints::EMPTY);
        let ords = access_ords(&proven);
        assert_eq!(
            ords,
            [
                (0x7000, Ordering::Plain),
                (0x7003, Ordering::Plain),
                (0x7007, Ordering::Tso),
            ]
        );
        assert_eq!(proven.provenance.len(), 2);
        assert!(
            proven
                .provenance
                .iter()
                .all(|r| r.why == Provenance::Proof(PROOF_NONTEMPORAL))
        );
    }

    #[test]
    fn bounded_index_rdata_lut_load_relaxes_under_proven() {
        // lea rcx, [rip + 0x1000] (= 0x9007); and eax, 0xff; mov edx, [rcx + rax*4]; mov esi, [rcx + rbx*4]
        #[rustfmt::skip]
        let code = [
            0x48, 0x8d, 0x0d, 0x00, 0x10, 0x00, 0x00, // 0x8000: lea rcx, [rip+0x1000] -> 0x9007
            0x25, 0xff, 0x00, 0x00, 0x00,             // 0x8007: and eax, 0xff
            0x8b, 0x14, 0x81,                         // 0x800c: mov edx, [rcx + rax*4] (bounded [0x9007, 0x9407))
            0x8b, 0x34, 0x99,                         // 0x800f: mov esi, [rcx + rbx*4] (unbounded)
        ];
        // Table covers full [0x9007, 0x9407): first load relaxes, second stays Tso.
        let ro_fit = [AddrRange::new(0x9000, 0x9407)];
        let f = apply_proven_ir(
            &code,
            0x8000,
            &PolicyHints {
                readonly_ranges: &ro_fit,
                ..PolicyHints::EMPTY
            },
        );
        assert_eq!(
            access_ords(&f),
            [(0x800c, Ordering::Plain), (0x800f, Ordering::Tso)]
        );
        assert_eq!(f.provenance.len(), 1);
        assert_eq!(f.provenance[0].why, Provenance::Proof(PROOF_READONLY_PAGE));

        // 1 byte too short ([0x9000, 0x9406)): must stay Tso.
        let ro_short = [AddrRange::new(0x9000, 0x9406)];
        let f_short = apply_proven_ir(
            &code,
            0x8000,
            &PolicyHints {
                readonly_ranges: &ro_short,
                ..PolicyHints::EMPTY
            },
        );
        assert_eq!(
            access_ords(&f_short),
            [(0x800c, Ordering::Tso), (0x800f, Ordering::Tso)]
        );
    }

    #[test]
    fn single_thread_and_hw_tso_relax_only_under_proven() {
        // mov rax, [rbx]; mov [rcx], rax; lock add [rdx], eax; mov eax, [0x7ffe0008]
        #[rustfmt::skip]
        let code = [
            0x48, 0x8b, 0x03,                               // 0x9000: mov rax, [rbx]
            0x48, 0x89, 0x01,                               // 0x9003: mov [rcx], rax
            0xf0, 0x01, 0x02,                               // 0x9006: lock add [rdx], eax
            0x8b, 0x04, 0x25, 0x08, 0x00, 0xfe, 0x7f,       // 0x9009: mov eax, [0x7ffe0008] (KUSER_SHARED_DATA)
        ];
        // Strict ignores both single_thread and hw_tso completely.
        let mut strict = build(&code, 0x9000, 64).unwrap();
        apply_with_relax(
            &mut strict,
            Policy::Strict,
            &PolicyHints::EMPTY,
            Relax {
                single_thread: true,
                hw_tso: true,
                ..Relax::NONE
            },
        );
        assert!(strict.provenance.is_empty());
        assert!(
            access_ords(&strict)
                .iter()
                .all(|&(_, o)| o == Ordering::Tso)
        );

        // Proven + single_thread: relaxes normal accesses with PROOF_SINGLE_THREAD,
        // keeps KUSER_SHARED_DATA ordered (and atomics untouched).
        let mut st = build(&code, 0x9000, 64).unwrap();
        apply_with_relax(
            &mut st,
            Policy::Proven,
            &PolicyHints::EMPTY,
            Relax {
                single_thread: true,
                ..Relax::NONE
            },
        );
        assert_eq!(
            access_ords(&st),
            [
                (0x9000, Ordering::Plain),
                (0x9003, Ordering::Plain),
                (0x9009, Ordering::Tso),
            ]
        );
        assert!(
            st.provenance
                .iter()
                .all(|r| r.why == Provenance::Proof(PROOF_SINGLE_THREAD))
        );

        // Proven + hw_tso: relaxes all non-atomic accesses (incl. KUSER_SHARED_DATA,
        // which HW TSO orders natively) with PROOF_HW_TSO.
        let mut hw = build(&code, 0x9000, 64).unwrap();
        apply_with_relax(
            &mut hw,
            Policy::Proven,
            &PolicyHints::EMPTY,
            Relax {
                hw_tso: true,
                ..Relax::NONE
            },
        );
        assert_eq!(
            access_ords(&hw),
            [
                (0x9000, Ordering::Plain),
                (0x9003, Ordering::Plain),
                (0x9009, Ordering::Plain),
            ]
        );
        assert!(
            hw.provenance
                .iter()
                .all(|r| r.why == Provenance::Proof(PROOF_HW_TSO))
        );
    }

    #[test]
    fn unwindless_gap_covers_nontemporal_and_vmeta_relaxed_stores() {
        // movnti [rcx], eax; movntdq [rdx], xmm0; vmovntdq [r8], ymm1; mov [r9], rax
        #[rustfmt::skip]
        let code = [
            0x0f, 0xc3, 0x01,                   // 0xa000: movnti [rcx], eax
            0x66, 0x0f, 0xe7, 0x02,             // 0xa003: movntdq [rdx], xmm0
            0xc4, 0xc1, 0x7d, 0xe7, 0x08,       // 0xa007: vmovntdq [r8], ymm1
            0x49, 0x89, 0x01,                   // 0xa00c: mov [r9], rax (vmeta-relaxed Plain)
        ];
        let meta = [AddrRange::new(0xa000, 0xa020)];
        let no_unwind = [AddrRange::new(0xa000, 0xa020)];
        let hints = PolicyHints {
            metadata_ranges: &meta,
            no_unwind_ranges: &no_unwind,
            ..PolicyHints::EMPTY
        };
        let mut f =
            crate::frontend::build_full(&code, 0xa000, 64, false, crate::MXCSR_ALL_MASKED, true)
                .unwrap();
        apply_with_hints(&mut f, Policy::Proven, &hints);
        fault_free_unwindless(&mut f, hints.no_unwind_ranges);

        // Every store relaxed to Plain (PROOF_NONTEMPORAL or MetadataRange)
        // must STILL be present in `unwindless_gapped` so Wine's exception frame
        // lands below `UNWINDLESS_SP_GAP` on SMC/AV faults.
        let mut store_vals = Vec::new();
        for b in &f.blocks {
            for &v in &b.insts {
                if matches!(
                    f.op(v),
                    Op::Store {
                        ord: Ordering::Plain,
                        ..
                    } | Op::Store256 {
                        ord: Ordering::Plain,
                        ..
                    }
                ) {
                    store_vals.push(v);
                }
            }
        }
        assert_eq!(store_vals.len(), 4);
        for v in store_vals {
            assert!(
                f.unwindless_gapped.binary_search(&v).is_ok(),
                "relaxed store {v:?} missing from unwindless_gapped"
            );
        }
    }

    #[test]
    fn rdata_lut_interval_rejects_32_and_64_bit_wrap() {
        // 64-bit wrap: `and eax, 0xff; mov ecx, [rax + 0xffff_ffff_ffff_ff80]`
        // `base + 0xff` overflows u64 -> must NOT be proven inside readonly_ranges.
        let ro64 = [
            AddrRange::new(0x0, 0x1000),
            AddrRange::new(0xffff_ffff_ffff_f000, u64::MAX),
        ];
        let hints64 = PolicyHints {
            readonly_ranges: &ro64,
            ..PolicyHints::EMPTY
        };
        // mov rax, 0xffff_ffff_ffff_ff80; and edx, 0xff; mov eax, [rax + rdx]
        #[rustfmt::skip]
        let code64 = [
            0x48, 0xb8, 0x80, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff,
            0x81, 0xe2, 0xff, 0x00, 0x00, 0x00,
            0x8b, 0x04, 0x10,
        ];
        let mut f64 = build(&code64, 0xb000, 64).unwrap();
        apply_with_hints(&mut f64, Policy::Proven, &hints64);
        assert_eq!(access_ords(&f64), [(0xb010, Ordering::Tso)]);

        // 32-bit wrap: `and edx, 0xff; mov eax, [edx*4 + 0xffff_ff00]` wraps mod 2^32.
        let ro32 = [
            AddrRange::new(0x0, 0x1000),
            AddrRange::new(0xffff_f000, 0x1_0000_0000),
        ];
        let hints32 = PolicyHints {
            readonly_ranges: &ro32,
            ..PolicyHints::EMPTY
        };
        #[rustfmt::skip]
        let code32 = [
            0x81, 0xe2, 0xff, 0x00, 0x00, 0x00,             // and edx, 0xff
            0x8b, 0x04, 0x95, 0x00, 0xff, 0xff, 0xff,       // mov eax, [edx*4 + 0xffffff00]
        ];
        let cfg32 = crate::frontend::Cfg {
            x86: true,
            cpu_count: 1,
            ..crate::frontend::Cfg::default()
        };
        let mut f32 = crate::frontend::build_cfg(&code32, 0x401000, 64, cfg32).unwrap();
        apply_with_hints(&mut f32, Policy::Proven, &hints32);
        assert_eq!(access_ords(&f32), [(0x401006, Ordering::Tso)]);
    }

    #[test]
    fn immutable_teb_relaxes_only_fixed_windows_teb_header_loads() {
        // 32-bit: fs:[0x18] (self), fs:[0x30] (PEB) relax; fs:[0x00] (SEH), fs:[0x34] (LastError)
        // and store to fs:[0x18] MUST stay Tso.
        #[rustfmt::skip]
        let code32 = [
            0x64, 0xa1, 0x18, 0x00, 0x00, 0x00, // 0x401000: mov eax, fs:[0x18]
            0x64, 0x8b, 0x0d, 0x30, 0x00, 0x00, 0x00, // 0x401006: mov ecx, fs:[0x30]
            0x64, 0x8b, 0x15, 0x00, 0x00, 0x00, 0x00, // 0x40100d: mov edx, fs:[0x00]
            0x64, 0x8b, 0x1d, 0x34, 0x00, 0x00, 0x00, // 0x401014: mov ebx, fs:[0x34]
            0x64, 0xa3, 0x18, 0x00, 0x00, 0x00, // 0x40101b: mov fs:[0x18], eax
        ];
        let cfg32 = crate::frontend::Cfg {
            x86: true,
            cpu_count: 1,
            ..crate::frontend::Cfg::default()
        };
        let mut f32 = crate::frontend::build_cfg(&code32, 0x401000, 64, cfg32).unwrap();
        apply_with_relax(
            &mut f32,
            Policy::Proven,
            &PolicyHints::EMPTY,
            Relax {
                immutable_teb: true,
                ..Relax::NONE
            },
        );
        assert_eq!(
            access_ords(&f32),
            [
                (0x401000, Ordering::Plain),
                (0x401006, Ordering::Plain),
                (0x40100d, Ordering::Tso),
                (0x401014, Ordering::Tso),
                (0x40101b, Ordering::Tso),
            ]
        );
        assert!(
            f32.provenance
                .iter()
                .all(|r| r.why == Provenance::Proof(PROOF_IMMUTABLE_TEB))
        );
        // With `immutable_teb: false` (default / Linux), all stay Tso.
        let mut f32_off = crate::frontend::build_cfg(&code32, 0x401000, 64, cfg32).unwrap();
        apply_with_hints(&mut f32_off, Policy::Proven, &PolicyHints::EMPTY);
        assert!(
            access_ords(&f32_off)
                .iter()
                .all(|&(_, o)| o == Ordering::Tso)
        );
    }

    #[test]
    fn brif_unsigned_bounds_prove_switch_jump_table_readonly() {
        // cmp rax, 7; ja default; mov ecx, [0x410000 + rax*4]
        #[rustfmt::skip]
        let code = [
            0x48, 0x83, 0xf8, 0x07,                   // 0x401000: cmp rax, 7
            0x77, 0x08,                               // 0x401004: ja +8 (0x40100e)
            0x8b, 0x0c, 0x85, 0x00, 0x00, 0x41, 0x00, // 0x401006: mov ecx, [rax*4 + 0x410000]
            0x90,                                     // 0x40100d: nop
            0x31, 0xc9,                               // 0x40100e: xor ecx, ecx
        ];
        let ro_fit = [AddrRange::new(0x410000, 0x410020)]; // exactly 8 * 4 = 32 bytes
        let ro_short = [AddrRange::new(0x410000, 0x41001c)]; // 28 bytes: too short for idx=7!
        let mut f_fit =
            crate::frontend::build_cfg(&code, 0x401000, 64, crate::frontend::Cfg::default())
                .unwrap();
        apply_with_hints(
            &mut f_fit,
            Policy::Proven,
            &PolicyHints {
                readonly_ranges: &ro_fit,
                ..PolicyHints::EMPTY
            },
        );
        assert_eq!(access_ords(&f_fit), [(0x401006, Ordering::Plain)]);

        let mut f_short =
            crate::frontend::build_cfg(&code, 0x401000, 64, crate::frontend::Cfg::default())
                .unwrap();
        apply_with_hints(
            &mut f_short,
            Policy::Proven,
            &PolicyHints {
                readonly_ranges: &ro_short,
                ..PolicyHints::EMPTY
            },
        );
        assert_eq!(access_ords(&f_short), [(0x401006, Ordering::Tso)]);
    }

    #[test]
    fn wave4_teb_self_diamond_stack_and_readonly_intervals() {
        // 1. Windows x64 `mov rax, gs:[0x30]; mov rcx, [rax+0x60]` (NtCurrentTeb()->Peb):
        //    both loads prove `PROOF_IMMUTABLE_TEB`.
        #[rustfmt::skip]
        let teb_self = [
            0x65, 0x48, 0x8b, 0x04, 0x25, 0x30, 0x00, 0x00, 0x00, // mov rax, gs:[0x30]
            0x48, 0x8b, 0x48, 0x60,                               // mov rcx, [rax+0x60]
        ];
        let mut f = build(&teb_self, 0x1000, 64).unwrap();
        apply_with_relax(
            &mut f,
            Policy::Proven,
            &PolicyHints::EMPTY,
            Relax {
                immutable_teb: true,
                ..Relax::NONE
            },
        );
        assert_eq!(
            f.provenance
                .iter()
                .filter(|r| r.why == Provenance::Proof(PROOF_IMMUTABLE_TEB))
                .count(),
            2
        );

        // 2. Diamond merge where NEITHER arm escapes preserves `PROOF_LOCAL_STACK`.
        #[rustfmt::skip]
        let diamond_clean = [
            0x48, 0x83, 0xec, 0x20,       // sub rsp, 0x20
            0x85, 0xc0,                   // test eax, eax
            0x74, 0x07,                   // je else
            0x48, 0x89, 0x5c, 0x24, 0x08, // mov [rsp+8], rbx
            0xeb, 0x05,                   // jmp merge
            0x48, 0x89, 0x4c, 0x24, 0x08, // mov [rsp+8], rcx
            0x48, 0x8b, 0x44, 0x24, 0x08, // merge: mov rax, [rsp+8]
        ];
        let f2 = apply_proven_ir(&diamond_clean, 0x1000, &PolicyHints::EMPTY);
        assert!(
            access_ords(&f2).iter().all(|&(_, o)| o == Ordering::Plain),
            "clean diamond merge must keep PROOF_LOCAL_STACK: {:?}",
            access_ords(&f2)
        );

        // 3. `PROOF_READONLY_PAGE` through `and` + `imul` + `cdqe` (`Sext` non-negative) + `add`.
        #[rustfmt::skip]
        let ro_mul = [
            0x83, 0xe0, 0x07,                               // 0x1000 (3): and eax, 7 -> [0, 7]
            0x6b, 0xc0, 0x0c,                               // 0x1003 (3): imul eax, eax, 12 -> [0, 84]
            0x48, 0x63, 0xc0,                               // 0x1006 (3): movsxd rax, eax -> [0, 84]
            0x48, 0x8d, 0x0d, 0xf0, 0x0f, 0x00, 0x00,       // 0x1009 (7): lea rcx, [0x2000]
            0x8b, 0x44, 0x01, 0x04,                         // 0x1010 (4): mov eax, [rcx+rax+4] -> [0x2004, 0x2058]
        ];
        let ro = [AddrRange::new(0x2000, 0x2100)];
        let f3 = apply_proven_ir(
            &ro_mul,
            0x1000,
            &PolicyHints {
                readonly_ranges: &ro,
                ..PolicyHints::EMPTY
            },
        );
        assert_eq!(access_ords(&f3), [(0x1010, Ordering::Plain)]);
    }

    #[test]
    fn ebp_stack_guard_policy_matrix_and_disqualifiers() {
        let run = |code: &[u8], policy: Policy, relax: Relax, hints: &PolicyHints<'_>| {
            let mut f = crate::frontend::build_cfg(
                code,
                0x1000,
                64,
                crate::frontend::Cfg {
                    x86: true,
                    ..crate::frontend::Cfg::default()
                },
            )
            .unwrap();
            apply_with_relax(&mut f, policy, hints, relax);
            f
        };
        let on = Relax {
            stack_tso: true,
            ebp_stack_guard: true,
            immutable_teb: true,
            in_region_loops: true,
            ..Relax::NONE
        };

        // 1. Qualifying region with 2 `[ebp±k]` accesses + `add esp, 8` before second access:
        #[rustfmt::skip]
        let ok = [
            0x8b, 0x45, 0x08,       // mov eax, [ebp+8]
            0x83, 0xc4, 0x08,       // add esp, 8
            0x89, 0x45, 0xf0,       // mov [ebp-0x10], eax
        ];
        let f = run(&ok, Policy::Proven, on, &PolicyHints::EMPTY);
        let g = f.ebp_stack_guard.expect("expected ebp_stack_guard");
        assert_eq!(g.min_off, -16);
        assert_eq!(g.max_end, 12);
        assert_eq!(g.max_esp_up, 8);
        assert!(access_ords(&f).iter().all(|&(_, o)| o == Ordering::Plain));
        assert!(
            f.provenance
                .iter()
                .all(|r| r.why == Provenance::StackRelaxed)
        );
        // Without `immutable_teb` (Linux i386), guarded entry-EBP stays strictly OFF.
        let f_no_teb = run(
            &ok,
            Policy::Proven,
            Relax {
                immutable_teb: false,
                ..on
            },
            &PolicyHints::EMPTY,
        );
        assert!(f_no_teb.ebp_stack_guard.is_none());
        assert!(
            access_ords(&f_no_teb)
                .iter()
                .all(|&(_, o)| o == Ordering::Tso)
        );

        // 2. Policy::Strict and relax.stack_tso == false MUST stay Tso:
        let f_strict = run(&ok, Policy::Strict, on, &PolicyHints::EMPTY);
        assert!(f_strict.ebp_stack_guard.is_none());
        assert!(
            access_ords(&f_strict)
                .iter()
                .all(|&(_, o)| o == Ordering::Tso)
        );
        let f_nostack = run(
            &ok,
            Policy::Proven,
            Relax {
                stack_tso: false,
                ..on
            },
            &PolicyHints::EMPTY,
        );
        assert!(f_nostack.ebp_stack_guard.is_none());
        assert!(
            access_ords(&f_nostack)
                .iter()
                .all(|&(_, o)| o == Ordering::Tso)
        );

        // 3. Static disqualifiers: FPO loop mutating EBP (`add ebp, 4; ...; jnz`),
        //    `lock add`, `mfence`, non-constant `add esp, ebx`, and single non-loop
        //    `[ebp+8]` load MUST NOT set `ebp_stack_guard`.
        #[rustfmt::skip]
        let bad_cases: &[(&str, &[u8])] = &[
            ("hot5_add_ebp_loop", &[0x83, 0xc5, 0x04, 0x8b, 0x45, 0x00, 0x49, 0x75, 0xf8]),
            ("lock_add", &[0x8b, 0x45, 0x08, 0xf0, 0x01, 0x06, 0x89, 0x45, 0xfc]),
            ("mfence", &[0x8b, 0x45, 0x08, 0x0f, 0xae, 0xf0, 0x89, 0x45, 0xfc]),
            ("non_const_esp", &[0x01, 0xdc, 0x8b, 0x45, 0x08, 0x89, 0x45, 0xfc]),
            ("single_non_loop_load", &[0x8b, 0x45, 0x08]),
        ];
        for &(name, bytes) in bad_cases {
            let fb = run(bytes, Policy::Proven, on, &PolicyHints::EMPTY);
            assert!(
                fb.ebp_stack_guard.is_none(),
                "{name} should disqualify ebp_stack_guard"
            );
            assert!(
                access_ords(&fb).iter().all(|&(_, o)| o == Ordering::Tso),
                "{name} must keep accesses Tso"
            );
        }

        // 4. Prologue (`push ebp; mov ebp, esp; sub esp, 0x20; mov [ebp-4], eax; mov ecx, [ebp+8]`):
        //    relaxed via `sp_track` with ZERO runtime guard (`ebp_stack_guard == None`)!
        #[rustfmt::skip]
        let prologue = [
            0x55,                   // push ebp
            0x89, 0xe5,             // mov ebp, esp
            0x83, 0xec, 0x20,       // sub esp, 0x20
            0x89, 0x45, 0xfc,       // mov [ebp-4], eax
            0x8b, 0x4d, 0x08,       // mov ecx, [ebp+8]
        ];
        let fp = run(&prologue, Policy::Proven, on, &PolicyHints::EMPTY);
        assert!(
            fp.ebp_stack_guard.is_none(),
            "prologue should relax via sp_track with no runtime guard"
        );
        assert!(fp.ebp_sp_relaxed);
        assert!(access_ords(&fp).iter().all(|&(_, o)| o == Ordering::Plain));
        let fp_strict = run(&prologue, Policy::Strict, on, &PolicyHints::EMPTY);
        assert!(!fp_strict.ebp_sp_relaxed);
        assert!(
            access_ords(&fp_strict)
                .iter()
                .all(|&(_, o)| o == Ordering::Tso)
        );
        let fp_nostack = run(
            &prologue,
            Policy::Proven,
            Relax {
                stack_tso: false,
                ..on
            },
            &PolicyHints::EMPTY,
        );
        assert!(!fp_nostack.ebp_sp_relaxed);
        assert!(
            !fp_nostack
                .provenance
                .iter()
                .any(|r| r.why == Provenance::StackRelaxed)
        );
        // `[ebp+8]` is above `entry_esp` (cannot be `PROOF_LOCAL_STACK`), so it stays `Tso`.
        assert_eq!(access_ords(&fp_nostack).last().unwrap().1, Ordering::Tso);

        // 5. Epilogue (`mov eax, [ebp-4]; mov [ebp-8], eax; leave; ret`):
        //    pre-`leave` `[ebp-4]`/`[ebp-8]` relax behind guard; `leave`/`ret` unaffected.
        #[rustfmt::skip]
        let epilogue = [
            0x8b, 0x45, 0xfc,       // mov eax, [ebp-4]
            0x89, 0x45, 0xf8,       // mov [ebp-8], eax
            0xc9,                   // leave
            0xc3,                   // ret
        ];
        let fe = run(&epilogue, Policy::Proven, on, &PolicyHints::EMPTY);
        let ge = fe
            .ebp_stack_guard
            .expect("epilogue must set ebp_stack_guard");
        assert_eq!(ge.min_off, -8);
        assert_eq!(ge.max_end, 0);
        assert_eq!(ge.max_esp_up, 0);
        assert!(access_ords(&fe).iter().all(|&(_, o)| o == Ordering::Plain));

        // 6. `lea eax, [ebp-0x10]; mov [eax], ecx; mov edx, [ebp-0x14]; mov [ebp-0x18], edx`:
        //    direct `[ebp-0x14]`/`[ebp-0x18]` relax behind guard while `[eax]` stays STRICTLY `Tso`!
        #[rustfmt::skip]
        let lea_case = [
            0x8d, 0x45, 0xf0,       // 0x1000: lea eax, [ebp-0x10]
            0x89, 0x08,             // 0x1003: mov [eax], ecx       (MUST stay Tso!)
            0x8b, 0x55, 0xec,       // 0x1005: mov edx, [ebp-0x14]  (Plain)
            0x89, 0x55, 0xe8,       // 0x1008: mov [ebp-0x18], edx  (Plain)
        ];
        let fl_lea = run(&lea_case, Policy::Proven, on, &PolicyHints::EMPTY);
        let gl = fl_lea
            .ebp_stack_guard
            .expect("lea region must guard direct [ebp±k]");
        assert_eq!(gl.min_off, -0x18);
        assert_eq!(gl.max_end, 0);
        assert_eq!(
            access_ords(&fl_lea),
            [
                (0x1003, Ordering::Tso),
                (0x1005, Ordering::Plain),
                (0x1008, Ordering::Plain),
            ]
        );

        // 7. Single non-loop `[ebp-4]` store qualifies; single load does not (checked above).
        let single_store = [0x89, 0x45, 0xfc]; // mov [ebp-4], eax
        let fs = run(&single_store, Policy::Proven, on, &PolicyHints::EMPTY);
        assert!(fs.ebp_stack_guard.is_some());
        assert_eq!(access_ords(&fs), [(0x1000, Ordering::Plain)]);

        // 8. Loop with 1 `[ebp+8]` access INSIDE the loop qualifies when `in_region_loops` is on,
        //    while a post-loop `[ebp+8]` load (not inside the loop) does NOT pay for a guard!
        #[rustfmt::skip]
        let loop1 = [
            0x03, 0x45, 0x08, // add eax, [ebp+8]
            0x49,             // dec ecx
            0x75, 0xfa,       // jnz -6
        ];
        let fl = run(&loop1, Policy::Proven, on, &PolicyHints::EMPTY);
        assert!(fl.ebp_stack_guard.is_some());
        assert_eq!(access_ords(&fl), [(0x1000, Ordering::Plain)]);

        #[rustfmt::skip]
        let post_loop_load = [
            0x49,             // 0x1000: dec ecx
            0x75, 0xfd,       // 0x1001: jnz 0x1000 (loop back-edge)
            0x8b, 0x45, 0x08, // 0x1003: mov eax, [ebp+8] (post-loop only!)
        ];
        let fpl = run(&post_loop_load, Policy::Proven, on, &PolicyHints::EMPTY);
        assert!(
            fpl.ebp_stack_guard.is_none(),
            "single post-loop [ebp+8] load must not emit ebp_stack_guard"
        );
        assert_eq!(access_ords(&fpl), [(0x1003, Ordering::Tso)]);

        // 8b. Non-loop load-only regions require >= 3 `[ebp±k]` loads (2 loads stay TSO).
        #[rustfmt::skip]
        let two_loads = [
            0x8b, 0x45, 0x08, // mov eax, [ebp+8]
            0x03, 0x45, 0x0c, // add eax, [ebp+12]
        ];
        let f2 = run(&two_loads, Policy::Proven, on, &PolicyHints::EMPTY);
        assert!(f2.ebp_stack_guard.is_none());
        #[rustfmt::skip]
        let three_loads = [
            0x8b, 0x45, 0x08, // mov eax, [ebp+8]
            0x03, 0x45, 0x0c, // add eax, [ebp+12]
            0x03, 0x45, 0x10, // add eax, [ebp+16]
        ];
        let f3 = run(&three_loads, Policy::Proven, on, &PolicyHints::EMPTY);
        assert!(f3.ebp_stack_guard.is_some());
        assert!(access_ords(&f3).iter().all(|&(_, o)| o == Ordering::Plain));

        // 9. Listed `/volatileMetadata` access stays Tso while non-listed store relaxes.
        let vol = [AddrRange::new(0x1000, 0x1003)];
        let fv = run(
            &ok,
            Policy::Proven,
            on,
            &PolicyHints {
                volatile_ranges: &vol,
                ..PolicyHints::EMPTY
            },
        );
        assert!(fv.ebp_stack_guard.is_some());
        assert_eq!(
            access_ords(&fv),
            [(0x1000, Ordering::Tso), (0x1006, Ordering::Plain)]
        );
    }
}
