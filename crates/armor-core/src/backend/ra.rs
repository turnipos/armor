//! Tier 0 register allocation, one forward pass. Guest entry values start
//! pinned in their ARM64EC homes; every other virtual register gets a free
//! physical register at its definition (its exit home when free) and frees
//! it after its last use. When none is free, the value whose next use is
//! furthest away goes to a spill slot in the `CpuState` and is reloaded at
//! its next use. Side-exit code is allocated on a saved copy of the state,
//! since the main trace never runs it.

use super::a64::{AddOp, AluOp, Inst, Kind, Label, MSz, PReg, Shift, Sz, VLog};
use super::lower::Lowered;
use super::{MInst, Reg, SCRATCH0, SCRATCH1, STATE};
use crate::Error;
use crate::state::{SPILL, SPILL_SLOTS, VSPILL, VSPILL_SLOTS};
use alloc::boxed::Box;
use alloc::format;
use alloc::vec::Vec;

/// Nesting tag for `SideExit`/`Trap`/`Fault`/`Skip` regions in [`allocate_loop`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum StubKind {
    SideExit,
    Trap,
    Fault,
    Skip,
}

/// Allocated code.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) enum AInst {
    I(Inst<PReg>),
    Label(Label),
    GuestPc(u64),
    /// The next instruction is a guest access; its stub is at the label.
    Fault(Label),
}

/// Allocation order: scratch-only registers first, then guest homes.
/// `x23` (`RAS_SP_REG`) is pinned across regions (`x24` is free scratch).
const POOL: [u8; 26] = [
    9, 10, 11, 12, 13, 14, 15, 6, 7, 30, 24, 0, 1, 2, 3, 4, 5, 8, 19, 20, 21, 22, 25, 26, 27, 29,
];
/// `Mode::X86` GPR pool: omits `x20` (`FS_BASE_REG`, pinned to `CpuState.seg_base[0]`).
const POOL_X86: [u8; 25] = [
    9, 10, 11, 12, 13, 14, 15, 6, 7, 30, 24, 0, 1, 2, 3, 4, 5, 8, 19, 21, 22, 25, 26, 27, 29,
];
/// SIMD&FP: v16–v30 first, then the XMM homes v0–v15 (v31 is move scratch).
const VPOOL: [u8; 31] = [
    80, 81, 82, 83, 84, 85, 86, 87, 88, 89, 90, 91, 92, 93, 94, 64, 65, 66, 67, 68, 69, 70, 71, 72,
    73, 74, 75, 76, 77, 78, 79,
];
const VSCRATCH: PReg = PReg(95);
const NREGS: usize = 96;

/// A short inline list (an instruction's registers: `Inst::map` visits at
/// most 4), so the per-instruction loops never touch the heap.
#[derive(Clone, Copy)]
struct Few<T: Copy, const N: usize> {
    v: [T; N],
    n: usize,
}

impl<T: Copy + PartialEq, const N: usize> Few<T, N> {
    fn new(fill: T) -> Self {
        Few { v: [fill; N], n: 0 }
    }

    fn push(&mut self, x: T) {
        self.v[self.n] = x;
        self.n += 1;
    }

    fn retain(&mut self, mut keep: impl FnMut(&T) -> bool) {
        let mut k = 0;
        for j in 0..self.n {
            if keep(&self.v[j]) {
                self.v[k] = self.v[j];
                k += 1;
            }
        }
        self.n = k;
    }
}

impl<T: Copy, const N: usize> core::ops::Deref for Few<T, N> {
    type Target = [T];
    fn deref(&self) -> &[T] {
        &self.v[..self.n]
    }
}

/// An instruction's virtual registers in visit order: the ones it reads
/// (`Use` and `UseDef`), the ones it only writes (`Def`), and the
/// read-written ones (`UseDef`).
fn operands(inst: &Inst<Reg>) -> (Few<u32, 4>, Few<u32, 4>, Few<u32, 4>) {
    let (mut us, mut defs, mut usedefs) = (Few::new(0), Few::new(0), Few::new(0));
    inst.visit_regs(&mut |r, k| {
        if let Reg::V(v) = r {
            match k {
                Kind::Use => us.push(v),
                Kind::Def => defs.push(v),
                Kind::UseDef => {
                    us.push(v);
                    usedefs.push(v);
                }
            }
        }
    });
    (us, defs, usedefs)
}

/// Use positions of every vreg, ascending and unique, in one flat array
/// (`start[v]..start[v] + len[v]`).
#[derive(Default)]
struct Uses {
    start: Vec<u32>,
    len: Vec<u32>,
    pos: Vec<u32>,
}

impl Uses {
    /// From `(vreg, position)` pairs recorded in descending position order,
    /// in `self`'s buffers.
    fn build(&mut self, n: usize, raw: &[(u32, u32)]) {
        let mut start = filled(&mut self.start, n + 1, 0u32);
        for &(v, _) in raw {
            start[v as usize + 1] += 1;
        }
        for v in 0..n {
            start[v + 1] += start[v];
        }
        let mut len = filled(&mut self.len, n, 0u32);
        let mut pos = filled(&mut self.pos, raw.len(), 0u32);
        for &(v, i) in raw.iter().rev() {
            let (s, l) = (start[v as usize] as usize, len[v as usize] as usize);
            if l > 0 && pos[s + l - 1] == i {
                continue;
            }
            pos[s + l] = i;
            len[v as usize] += 1;
        }
        start.truncate(n);
        *self = Uses { start, len, pos };
    }

    fn of(&self, v: u32) -> &[u32] {
        let s = self.start[v as usize] as usize;
        &self.pos[s..s + self.len[v as usize] as usize]
    }
}

#[derive(Clone)]
struct State {
    loc: Vec<Option<PReg>>,
    occ: [Option<u32>; NREGS],
    /// Bitmasks of occupied registers (`occ_gpr` bit `p` for GPR `p < 32`,
    /// `occ_vec` bit `p - 64` for SIMD&FP `64 <= p < 96`).
    occ_gpr: u32,
    occ_vec: u32,
    /// The spill slot holds the vreg's current value.
    stored: Vec<bool>,
    /// Bit per vreg: `loc` or `stored` is set (kept by [`State::sync`]), so
    /// the scans after side exits and skip blocks visit only those vregs.
    held: Vec<u64>,
}

impl State {
    /// An empty state (buffers filled per compile).
    fn new() -> State {
        State {
            loc: Vec::new(),
            occ: [None; NREGS],
            occ_gpr: 0,
            occ_vec: 0,
            stored: Vec::new(),
            held: Vec::new(),
        }
    }

    #[inline]
    fn set_occ(&mut self, p: PReg, v: u32) {
        self.occ[p.0 as usize] = Some(v);
        if p.0 < 32 {
            self.occ_gpr |= 1u32 << p.0;
        } else if p.0 >= 64 {
            self.occ_vec |= 1u32 << (p.0 - 64);
        }
    }

    #[inline]
    fn clear_occ(&mut self, p: PReg) {
        self.occ[p.0 as usize] = None;
        if p.0 < 32 {
            self.occ_gpr &= !(1u32 << p.0);
        } else if p.0 >= 64 {
            self.occ_vec &= !(1u32 << (p.0 - 64));
        }
    }

    #[inline]
    fn clear_all_occ(&mut self) {
        self.occ.fill(None);
        self.occ_gpr = 0;
        self.occ_vec = 0;
    }

    /// `self = src`, reusing `self`'s buffers.
    fn copy_from(&mut self, src: &State) {
        self.loc.clone_from(&src.loc);
        self.occ = src.occ;
        self.occ_gpr = src.occ_gpr;
        self.occ_vec = src.occ_vec;
        self.stored.clone_from(&src.stored);
        self.held.clone_from(&src.held);
    }

    /// Update `v`'s [`State::held`] bit after a write to its `loc` or `stored`.
    fn sync(&mut self, v: usize) {
        let bit = 1u64 << (v % 64);
        if self.loc[v].is_some() || self.stored[v] {
            self.held[v / 64] |= bit;
        } else {
            self.held[v / 64] &= !bit;
        }
    }

    /// Recompute every [`State::held`] bit.
    fn rebuild_held(&mut self) {
        let n = self.loc.len();
        self.held.clear();
        self.held.resize(n.div_ceil(64), 0);
        for v in 0..n {
            if self.loc[v].is_some() || self.stored[v] {
                self.held[v / 64] |= 1u64 << (v % 64);
            }
        }
    }

    /// Debug builds: [`State::held`] matches `loc` and `stored`.
    fn check_held(&self) {
        if cfg!(debug_assertions) {
            for v in 0..self.loc.len() {
                debug_assert_eq!(
                    self.held[v / 64] >> (v % 64) & 1 == 1,
                    self.loc[v].is_some() || self.stored[v],
                    "held bit of v{v}"
                );
            }
        }
    }
}

struct Alloc {
    st: State,
    slot: Vec<Option<u16>>,
    next_slot: u16,
    next_vslot: u16,
    vec: Vec<bool>,
    /// Use positions of each vreg, ascending (built lazily from `raw_uses`
    /// only on spill or multi-block cross-arm `dies_at`).
    uses: Uses,
    uses_built: bool,
    /// Last use position of each vreg (`u32::MAX` = unused), populated in the
    /// backward pass so spill-free single-trace compiles skip `Uses::build`.
    last_use: Vec<u32>,
    raw_uses: Vec<(u32, u32)>,
    hint: Vec<Option<PReg>>,
    /// Exit-home hint from non-fault exits only (guards faulting-load home reuse).
    hot_hint: Vec<Option<PReg>>,
    out: Vec<AInst>,
    /// Per register: an exit at this code index (or later) still needs the
    /// guest value in it, so nothing else may take it before then.
    reserved_until: Vec<Option<usize>>,
    /// Bitmasks of registers that have any entry in `reserved_until`.
    ever_res_gpr: u32,
    ever_res_vec: u32,
    /// Spill stores and reloads emitted.
    spills: u32,
    /// Spill stores and reloads on the hot preheader / in-loop path (excluding cold
    /// trap/fault stubs and post-loop blocks).
    hot_loop_spills: u32,
    /// True while allocating hot preheader or hot in-loop instructions.
    hot_loop_active: bool,
    /// Per RA block: end index (exclusive) in `low.code`.
    block_ends: Vec<usize>,
    /// Per RA block: start index in `low.code`.
    block_starts: Vec<usize>,
    /// Words per block row in `live_in`, `live_out`, and `is_param_of` (`n.div_ceil(64)`).
    live_words: usize,
    /// Flat bitset (`nrb * live_words`): vregs live-in to each block (empty in single-trace mode).
    live_in: Vec<u64>,
    /// Flat bitset (`nrb * live_words`): outer vregs live-out of each block (empty in single-trace mode).
    live_out: Vec<u64>,
    /// Flat bitset (`nrb * live_words`): whether vreg `v` is a block param of each block.
    is_param_of: Vec<u64>,
    /// Per RA block: number of incoming edges.
    block_preds: Vec<u32>,
    /// Every `Edge` move from a vreg: (target RA block, param, source).
    edge_srcs: Vec<(u32, u32, u32)>,
    /// Physical registers holding preheader-invariant values (locked while inside the loop).
    locked: [bool; NREGS],
    /// Per RA block: true when inside an in-region loop body.
    in_loop_ra: Vec<bool>,
    /// True while allocating inside a loop body block (enforces `locked`).
    lock_active: bool,
    /// True in 32-bit `Mode::X86` (`x20` pinned to `FS_BASE_REG`, excluded from GPR pool).
    x86: bool,
    /// [`Alloc::alloc_edge`]'s lists, kept across edges and compiles.
    edge_bufs: EdgeBufs,
}

/// Per-edge lists of [`Alloc::alloc_edge`].
#[derive(Default)]
struct EdgeBufs {
    outer_live: Vec<u32>,
    live_params: Vec<(u32, Reg)>,
    transfers: Vec<(u32, Reg)>,
    par_moves: Vec<(PReg, PReg)>,
    loads: Vec<(PReg, u16)>,
}

fn spill_off(s: u16) -> i32 {
    (SPILL + 8 * s as u32) as i32
}

fn vspill_off(s: u16) -> i32 {
    (VSPILL + 16 * s as u32) as i32
}

/// Store or load a spill slot of the register's class.
fn slot_access(p: PReg, s: u16, load: bool) -> Inst<PReg> {
    match (p.is_vec(), load) {
        (true, true) => Inst::LdQ {
            rt: p,
            rn: STATE,
            off: vspill_off(s),
        },
        (true, false) => Inst::StQ {
            rt: p,
            rn: STATE,
            off: vspill_off(s),
        },
        (false, true) => Inst::Ld {
            sz: MSz::X,
            rt: p,
            rn: STATE,
            off: spill_off(s),
            acq: false,
        },
        (false, false) => Inst::St {
            sz: MSz::X,
            rt: p,
            rn: STATE,
            off: spill_off(s),
            rel: false,
        },
    }
}

impl Alloc {
    /// An allocator with empty buffers (filled per compile in [`allocate_loop`]).
    /// Out of line: its 1 KiB of arrays must stay out of `allocate_loop`'s frame.
    #[cold]
    #[inline(never)]
    fn empty() -> Box<Alloc> {
        Box::new(Alloc::new_empty())
    }

    fn new_empty() -> Alloc {
        Alloc {
            st: State::new(),
            slot: Vec::new(),
            next_slot: 0,
            next_vslot: 0,
            vec: Vec::new(),
            uses: Uses::default(),
            uses_built: false,
            last_use: Vec::new(),
            raw_uses: Vec::new(),
            hint: Vec::new(),
            hot_hint: Vec::new(),
            out: Vec::new(),
            reserved_until: Vec::new(),
            ever_res_gpr: 0,
            ever_res_vec: 0,
            spills: 0,
            hot_loop_spills: 0,
            hot_loop_active: false,
            block_ends: Vec::new(),
            block_starts: Vec::new(),
            live_words: 0,
            live_in: Vec::new(),
            live_out: Vec::new(),
            is_param_of: Vec::new(),
            block_preds: Vec::new(),
            edge_srcs: Vec::new(),
            locked: [false; NREGS],
            in_loop_ra: Vec::new(),
            lock_active: false,
            x86: false,
            edge_bufs: EdgeBufs::default(),
        }
    }

    #[inline]
    fn gpr_pool(&self) -> &'static [u8] {
        if self.x86 { &POOL_X86 } else { &POOL }
    }

    #[inline]
    fn ensure_uses(&mut self) {
        if !self.uses_built {
            self.uses.build(self.last_use.len(), &self.raw_uses);
            self.uses_built = true;
        }
    }

    fn next_use(&self, v: u32, i: usize) -> usize {
        debug_assert!(self.uses_built);
        let u = self.uses.of(v);
        u.get(u.partition_point(|&x| x as usize <= i))
            .map_or(usize::MAX, |&x| x as usize)
    }

    #[inline]
    fn bit_in(bits: &[u64], words: usize, rb: usize, v: usize) -> bool {
        (bits[rb * words + (v >> 6)] >> (v & 63)) & 1 != 0
    }

    /// True if `v` has no further uses on any path after instruction `i` in `cur_rb`.
    fn dies_at(&mut self, v: u32, i: usize, cur_rb: usize) -> bool {
        if !self.live_out.is_empty()
            && Self::bit_in(&self.live_out, self.live_words, cur_rb, v as usize)
        {
            return false;
        }
        let end = self.block_ends[cur_rb];
        let l = self.last_use[v as usize];
        if l == u32::MAX || l as usize <= i {
            return true;
        }
        if (l as usize) < end {
            return false;
        }
        self.ensure_uses();
        let u = self.uses.of(v);
        let next = u.get(u.partition_point(|&x| x as usize <= i)).copied();
        next.is_none_or(|x| x as usize >= end)
    }

    /// Free every value in a register with no use after `i` (after a side
    /// exit or skip block). A value only in its slot has nothing to free.
    fn free_dead(&mut self, i: usize, cur_rb: usize) {
        self.st.check_held();
        for k in 0..self.st.held.len() {
            // A copy: freeing `v` clears only its own bit.
            let mut w = self.st.held[k];
            while w != 0 {
                let v = (k * 64) as u32 + w.trailing_zeros();
                w &= w - 1;
                if self.st.loc[v as usize].is_some() && self.dies_at(v, i, cur_rb) {
                    self.free(v);
                }
            }
        }
    }

    fn record_spill(&mut self, n: u32) {
        self.spills += n;
        if self.hot_loop_active {
            self.hot_loop_spills += n;
        }
    }

    fn alloc_slot(&mut self, v: u32) -> Result<u16, Error> {
        if let Some(s) = self.slot[v as usize] {
            return Ok(s);
        }
        let (next, max) = if self.vec[v as usize] {
            (&mut self.next_vslot, VSPILL_SLOTS)
        } else {
            (&mut self.next_slot, SPILL_SLOTS)
        };
        if *next as usize >= max {
            return Err(Error::RegAlloc);
        }
        let s = *next;
        *next += 1;
        self.slot[v as usize] = Some(s);
        Ok(s)
    }

    /// Reconcile register allocation state across an internal CFG edge into `to_rb`,
    /// binding `to_rb`'s live block params from `moves` without clobbering NZCV.
    #[inline(never)]
    fn alloc_edge(
        &mut self,
        to_rb: usize,
        moves: &[(u32, Reg)],
        block_entry: &mut [Option<Box<State>>],
        saved: &mut Saved,
    ) -> Result<(), Error> {
        let n = self.st.loc.len();
        let mut bufs = core::mem::take(&mut self.edge_bufs);
        let r = self.alloc_edge_in(to_rb, moves, block_entry, n, &mut bufs, saved);
        self.edge_bufs = bufs;
        r
    }

    /// [`Alloc::alloc_edge`] in `b`'s buffers.
    fn alloc_edge_in(
        &mut self,
        to_rb: usize,
        moves: &[(u32, Reg)],
        block_entry: &mut [Option<Box<State>>],
        n: usize,
        b: &mut EdgeBufs,
        saved: &mut Saved,
    ) -> Result<(), Error> {
        let outer_live = &mut b.outer_live;
        outer_live.clear();
        let row = to_rb * self.live_words;
        for w in 0..self.live_words {
            let mut bits = self.live_in[row + w] & !self.is_param_of[row + w];
            while bits != 0 {
                let v = (w << 6) as u32 + bits.trailing_zeros();
                bits &= bits - 1;
                if (v as usize) < n {
                    outer_live.push(v);
                }
            }
        }
        let live_params = &mut b.live_params;
        live_params.clear();
        live_params.extend(
            moves.iter().copied().filter(|&(pv, _)| {
                Self::bit_in(&self.live_in, self.live_words, to_rb, pv as usize)
            }),
        );

        // First incoming edge defines `block_entry[to_rb]`.
        if block_entry[to_rb].is_none() {
            let mut target = saved.take_empty(n);
            let is_merge = self.block_preds[to_rb] > 1;
            for &w in outer_live.iter() {
                let wi = w as usize;
                if let Some(p) = self.st.loc[wi] {
                    target.loc[wi] = Some(p);
                    target.set_occ(p, w);
                    // On merge blocks, never assume another predecessor already stored `w`.
                    target.stored[wi] = if is_merge { false } else { self.st.stored[wi] };
                } else if self.st.stored[wi] {
                    target.stored[wi] = true;
                } else {
                    return Err(Error::Internal(format!(
                        "v{w} live-in to block {to_rb} without location"
                    )));
                }
            }
            let to_start = self.block_starts[to_rb];
            let gpr_pool = self.gpr_pool();
            // Assign hinted params first so unhinted params never steal a hinted home.
            for want_hinted in [true, false] {
                for &(pv, src) in live_params.iter() {
                    let h = self.hint[pv as usize];
                    if h.is_some() != want_hinted {
                        continue;
                    }
                    let base: &[u8] = if self.vec[pv as usize] {
                        &VPOOL
                    } else {
                        gpr_pool
                    };
                    let avail = |p: PReg, tgt: &State, until: &[Option<usize>]| {
                        base.contains(&p.0)
                            && tgt.occ[p.0 as usize].is_none()
                            && until[p.0 as usize].is_none_or(|u| u < to_start)
                    };
                    let src_p = match src {
                        Reg::V(sv) => self.st.loc[sv as usize],
                        Reg::P(_) => None,
                    };
                    let chosen = if let Some(p) = src_p
                        && avail(p, &target, &self.reserved_until)
                        && (h.is_none() || h == Some(p))
                    {
                        Some(p)
                    } else if let Some(hp) = h
                        && avail(hp, &target, &self.reserved_until)
                    {
                        Some(hp)
                    } else if let Some(p) = src_p
                        && avail(p, &target, &self.reserved_until)
                    {
                        Some(p)
                    } else {
                        base.iter()
                            .copied()
                            .map(PReg)
                            .find(|&p| avail(p, &target, &self.reserved_until))
                    };
                    if let Some(p) = chosen {
                        target.loc[pv as usize] = Some(p);
                        target.set_occ(p, pv);
                        target.stored[pv as usize] = false;
                    } else {
                        self.alloc_slot(pv)?;
                        target.loc[pv as usize] = None;
                        target.stored[pv as usize] = true;
                    }
                }
            }
            // The other edges' sources not allocated yet (constants, values
            // computed in the other arm) aim for the param homes this edge chose.
            for &(t, pv, sv) in &self.edge_srcs {
                if t as usize == to_rb
                    && self.hint[sv as usize].is_none()
                    && self.st.loc[sv as usize].is_none()
                    && !self.st.stored[sv as usize]
                    && let Some(p) = target.loc[pv as usize]
                {
                    self.hint[sv as usize] = Some(p);
                }
            }
            target.rebuild_held();
            block_entry[to_rb] = Some(target);
        }

        // Reconcile current `self.st` to `target = block_entry[to_rb]`.
        let target = block_entry[to_rb].as_ref().unwrap();
        let transfers = &mut b.transfers;
        transfers.clear();
        transfers.extend(outer_live.iter().map(|&w| (w, Reg::V(w))));
        transfers.extend_from_slice(live_params);

        // 1. Store any values that `target` expects in spill slots (BEFORE parallel moves
        //    overwrite source registers).
        for &(dw, src) in transfers.iter() {
            if target.loc[dw as usize].is_some() {
                continue;
            }
            let ds = self.slot[dw as usize].ok_or_else(|| {
                Error::Internal(format!("v{dw} expected in spill slot without slot"))
            })?;
            match src {
                Reg::V(sv) if sv == dw && self.st.stored[dw as usize] => {}
                Reg::P(sp) => {
                    self.out.push(AInst::I(slot_access(sp, ds, false)));
                    self.record_spill(1);
                }
                Reg::V(sv) => {
                    if let Some(sp) = self.st.loc[sv as usize] {
                        self.out.push(AInst::I(slot_access(sp, ds, false)));
                        self.record_spill(1);
                    } else {
                        let ss = self.slot[sv as usize]
                            .filter(|_| self.st.stored[sv as usize])
                            .ok_or_else(|| {
                                Error::Internal(format!("v{sv} used on edge before definition"))
                            })?;
                        if ss != ds {
                            let scratch = if self.vec[dw as usize] {
                                VSCRATCH
                            } else {
                                SCRATCH1
                            };
                            self.out.push(AInst::I(slot_access(scratch, ss, true)));
                            self.out.push(AInst::I(slot_access(scratch, ds, false)));
                            self.record_spill(2);
                        }
                    }
                }
            }
        }

        // 2. Collect register-to-register parallel moves and spill-to-register reloads.
        let par_moves = &mut b.par_moves;
        par_moves.clear();
        let loads = &mut b.loads;
        loads.clear();
        for &(dw, src) in transfers.iter() {
            let Some(dp) = target.loc[dw as usize] else {
                continue;
            };
            match src {
                Reg::P(sp) => par_moves.push((dp, sp)),
                Reg::V(sv) => {
                    if let Some(sp) = self.st.loc[sv as usize] {
                        par_moves.push((dp, sp));
                    } else {
                        let ss = self.slot[sv as usize]
                            .filter(|_| self.st.stored[sv as usize])
                            .ok_or_else(|| {
                                Error::Internal(format!("v{sv} used on edge before definition"))
                            })?;
                        loads.push((dp, ss));
                    }
                }
            }
        }

        // 3. Emit parallel register moves (never clobbers NZCV or spill slots).
        parallel_move(par_moves, &mut self.out);
        // 4. Reload spilled values into their target registers after all source reads.
        for &(dp, ss) in loads.iter() {
            self.out.push(AInst::I(slot_access(dp, ss, true)));
            self.record_spill(1);
        }
        Ok(())
    }

    fn free(&mut self, v: u32) {
        if let Some(p) = self.st.loc[v as usize]
            && self.st.occ[p.0 as usize] == Some(v)
        {
            self.st.clear_occ(p);
        }
        self.st.loc[v as usize] = None;
        self.st.sync(v as usize);
    }

    /// Check whether a non-vec vreg `v` hinted to `SCRATCH0`/`SCRATCH1` can
    /// live directly in that scratch register from its definition `i` straight
    /// to its final exit `ParMove`, eliminating a trailing `mov x16/x17, xTmp`.
    fn can_use_scratch_hint(
        &self,
        low: &Lowered,
        i: usize,
        cur_rb: usize,
        v: u32,
        h: PReg,
        keep: &[PReg],
    ) -> bool {
        let code = &low.code;
        let par_moves = &low.par_moves;
        if self.vec[v as usize]
            || (h != SCRATCH0 && h != SCRATCH1)
            || self.st.occ[h.0 as usize].is_some()
            || keep.contains(&h)
            || self.reserved_until[h.0 as usize].is_some_and(|u| u >= i)
        {
            return false;
        }
        if !self.live_out.is_empty()
            && Self::bit_in(&self.live_out, self.live_words, cur_rb, v as usize)
        {
            return false;
        }
        let lu = self.last_use[v as usize] as usize;
        if lu == u32::MAX as usize || lu <= i || lu >= code.len() {
            return false;
        }
        let MInst::ParMove(start, len) = code[lu] else {
            return false;
        };
        let moves = &par_moves[start as usize..start as usize + len as usize];
        let other = if h == SCRATCH0 { SCRATCH1 } else { SCRATCH0 };
        if !moves.iter().any(|&(d, s)| d == h && s == Reg::V(v))
            || moves.iter().any(|&(d, _)| d == other)
        {
            return false;
        }
        let mut k = i + 1;
        while k < lu {
            match &code[k] {
                MInst::I(inst) => {
                    if matches!(inst, Inst::Bl(_) | Inst::Blr(_) | Inst::Ret(_)) {
                        return false;
                    }
                    let mut touches_h = false;
                    inst.visit_regs(&mut |r, _| {
                        if r == Reg::P(h) {
                            touches_h = true;
                        }
                    });
                    if touches_h {
                        return false;
                    }
                    k += 1;
                }
                MInst::FaultBegin => {
                    // Precise abort skips directly to the fault stub and never returns
                    // to the hot path; safe if the fault stub does not read `v`.
                    let mut depth = 1u32;
                    k += 1;
                    while k < lu && depth > 0 {
                        match &code[k] {
                            MInst::FaultBegin => depth += 1,
                            MInst::FaultEnd => depth -= 1,
                            MInst::I(inst) => {
                                let mut uses_v = false;
                                inst.visit_regs(&mut |r, _| {
                                    if r == Reg::V(v) {
                                        uses_v = true;
                                    }
                                });
                                if uses_v {
                                    return false;
                                }
                            }
                            MInst::ParMove(s, l) => {
                                let ms = &par_moves[*s as usize..*s as usize + *l as usize];
                                if ms.iter().any(|&(_, src)| src == Reg::V(v)) {
                                    return false;
                                }
                            }
                            _ => {}
                        }
                        k += 1;
                    }
                    if depth != 0 {
                        return false;
                    }
                }
                MInst::FaultPoint(_) | MInst::GuestPc(_) => {
                    k += 1;
                }
                _ => return false,
            }
        }
        true
    }

    /// A free register (the hint when possible), evicting the occupant
    /// with the furthest next use if needed. `keep`: registers in use by
    /// the current instruction.
    fn take(&mut self, i: usize, v: u32, keep: &[PReg]) -> Result<PReg, Error> {
        self.take_with_hint_limit(i, 0, v, keep, i, None)
            .map(|(p, _)| p)
    }

    /// Like [`Alloc::take`], also allowing an exit-home hint whose
    /// `reserved_until` ends before `hint_limit` (used for the `rt` of a
    /// faulting load/atomic whose own immediate fault stub is the last site
    /// reserving that home, since ARM64 precise aborts leave `rt` untouched),
    /// and an optional `prefer` register (used to coalesce dead-source `copy_q`).
    ///
    /// When `h` is occupied by an older value `old_v` whose ONLY remaining uses
    /// lie strictly inside `[i + 1, hint_limit)` (the faulting instruction's own
    /// immediate fault stub!) and `old_v` is not live-out of `cur_rb` nor in
    /// `keep`, returns `(h, Some(old_v))` so `old_v` is restored into `h` for
    /// that immediate fault stub and freed on the hot path.
    fn take_with_hint_limit(
        &mut self,
        i: usize,
        cur_rb: usize,
        v: u32,
        keep: &[PReg],
        hint_limit: usize,
        prefer: Option<PReg>,
    ) -> Result<(PReg, Option<u32>), Error> {
        let base: &[u8] = if self.vec[v as usize] {
            &VPOOL
        } else {
            self.gpr_pool()
        };
        let until = &self.reserved_until;
        let pool = || {
            base.iter()
                .copied()
                .filter(move |&p| until[p as usize].is_none_or(|u| u < i))
        };
        if let Some(h) = self.hint[v as usize]
            && base.contains(&h.0)
            && until[h.0 as usize].is_none_or(|u| u < i)
            && self.st.occ[h.0 as usize].is_none()
        {
            return Ok((h, None));
        }
        if hint_limit > i
            && let Some(h) = self.hot_hint[v as usize]
            && base.contains(&h.0)
            && until[h.0 as usize].is_none_or(|u| u < hint_limit)
            && !keep.contains(&h)
        {
            match self.st.occ[h.0 as usize] {
                None => return Ok((h, None)),
                Some(old_v)
                    if !(self.lock_active && self.locked[h.0 as usize])
                        && (self.live_out.is_empty()
                            || !Self::bit_in(
                                &self.live_out,
                                self.live_words,
                                cur_rb,
                                old_v as usize,
                            ))
                        && self.last_use[old_v as usize] != u32::MAX
                        && (self.last_use[old_v as usize] as usize) < hint_limit =>
                {
                    self.free(old_v);
                    return Ok((h, Some(old_v)));
                }
                _ => {}
            }
        }
        if let Some(p) = prefer
            && base.contains(&p.0)
            && until[p.0 as usize].is_none_or(|u| u < i)
            && self.st.occ[p.0 as usize].is_none()
        {
            return Ok((p, None));
        }
        // Fast O(1) free-register lookup matching exact POOL / POOL_X86 / VPOOL priority order.
        if self.vec[v as usize] {
            let free = !self.st.occ_vec;
            if (self.ever_res_vec & 0x7FFF_0000) == 0 {
                let hi = free & 0x7FFF_0000;
                if hi != 0 {
                    return Ok((PReg(64 + hi.trailing_zeros() as u8), None));
                }
                if self.ever_res_vec == 0 {
                    let lo = free & 0x0000_FFFF;
                    if lo != 0 {
                        return Ok((PReg(64 + lo.trailing_zeros() as u8), None));
                    }
                }
            }
            if let Some(p) = pool().find(|&p| self.st.occ[p as usize].is_none()) {
                return Ok((PReg(p), None));
            }
        } else {
            if (self.ever_res_gpr & 0x0000_FE00) == 0 {
                let s1 = (!self.st.occ_gpr) & 0x0000_FE00;
                if s1 != 0 {
                    return Ok((PReg(s1.trailing_zeros() as u8), None));
                }
            }
            if let Some(p) = pool().find(|&p| self.st.occ[p as usize].is_none()) {
                return Ok((PReg(p), None));
            }
        }
        self.ensure_uses();
        let victim = base
            .iter()
            .copied()
            .filter(|&p| self.reserved_until[p as usize].is_none_or(|u| u < i))
            .map(PReg)
            .filter(|p| !keep.contains(p) && !(self.lock_active && self.locked[p.0 as usize]))
            .max_by_key(|p| self.st.occ[p.0 as usize].map_or(usize::MAX, |v| self.next_use(v, i)))
            .ok_or(Error::RegAlloc)?;
        if let Some(v) = self.st.occ[victim.0 as usize] {
            self.spill(v, victim)?;
        }
        Ok((victim, None))
    }

    fn spill(&mut self, v: u32, p: PReg) -> Result<(), Error> {
        if !self.st.stored[v as usize] {
            let s = match self.slot[v as usize] {
                Some(s) => s,
                None => {
                    let (next, max) = if p.is_vec() {
                        (&mut self.next_vslot, VSPILL_SLOTS)
                    } else {
                        (&mut self.next_slot, SPILL_SLOTS)
                    };
                    if *next as usize >= max {
                        return Err(Error::RegAlloc);
                    }
                    *next += 1;
                    self.slot[v as usize] = Some(*next - 1);
                    *next - 1
                }
            };
            self.out.push(AInst::I(slot_access(p, s, false)));
            self.record_spill(1);
            self.st.stored[v as usize] = true;
        }
        self.st.clear_occ(p);
        self.st.loc[v as usize] = None;
        self.st.sync(v as usize);
        Ok(())
    }

    /// Make sure `v` is in a register (reloading it from its slot).
    fn reload(&mut self, v: u32, i: usize, keep: &[PReg]) -> Result<PReg, Error> {
        if let Some(p) = self.st.loc[v as usize] {
            return Ok(p);
        }
        let s = self.slot[v as usize]
            .filter(|_| self.st.stored[v as usize])
            .ok_or_else(|| Error::Internal(format!("v{v} used before definition")))?;
        let p = self.take(i, v, keep)?;
        self.out.push(AInst::I(slot_access(p, s, true)));
        self.record_spill(1);
        self.st.loc[v as usize] = Some(p);
        self.st.set_occ(p, v);
        self.st.sync(v as usize);
        Ok(p)
    }
}

/// Stack of saved allocation states (side exits, skips), recycling buffers.
#[derive(Default)]
#[allow(clippy::vec_box)] // Boxed on purpose: pops and swaps move pointers, not 800-byte states.
struct Saved {
    // Boxed: a `State` is ~800 bytes and must not land in `allocate_loop`'s
    // frame (`0 __chkstk` on ARM64EC).
    stack: Vec<Box<State>>,
    spare: Vec<Box<State>>,
}

impl Saved {
    #[inline(never)]
    fn push(&mut self, st: &State) {
        let mut s = self.spare.pop().unwrap_or_else(|| Box::new(State::new()));
        s.copy_from(st);
        self.stack.push(s);
    }

    fn pop(&mut self) -> Option<Box<State>> {
        self.stack.pop()
    }

    fn take_empty(&mut self, n: usize) -> Box<State> {
        let mut s = self.spare.pop().unwrap_or_else(|| Box::new(State::new()));
        s.loc.clear();
        s.loc.resize(n, None);
        s.clear_all_occ();
        s.stored.clear();
        s.stored.resize(n, false);
        s.held.clear();
        s
    }

    fn take_pruned(&mut self, st: &State, live: &[u64]) -> Box<State> {
        let mut b = self.spare.pop().unwrap_or_else(|| Box::new(State::new()));
        b.copy_from(st);
        prune_in_place(&mut b, live);
        b
    }

    fn recycle(&mut self, s: Box<State>) {
        self.spare.push(s);
    }
}

/// Prune allocation state `st` to keep only vregs whose bit in `live` is set
/// (in place; big `State` temporaries would push `allocate_loop` past `__chkstk`).
fn prune_in_place(st: &mut State, live: &[u64]) {
    st.clear_all_occ();
    for k in 0..st.held.len() {
        let keep = live.get(k).copied().unwrap_or(0);
        let mut drop_bits = st.held[k] & !keep;
        while drop_bits != 0 {
            let v = (k << 6) + drop_bits.trailing_zeros() as usize;
            drop_bits &= drop_bits - 1;
            st.loc[v] = None;
            st.stored[v] = false;
        }
        let mut kept = st.held[k] & keep;
        st.held[k] = kept;
        while kept != 0 {
            let v = (k << 6) + kept.trailing_zeros() as usize;
            kept &= kept - 1;
            if let Some(p) = st.loc[v] {
                st.set_occ(p, v as u32);
            }
        }
    }
}

/// An empty `Vec` with `v`'s capacity.
fn empty<T>(v: &mut Vec<T>) -> Vec<T> {
    let mut v = core::mem::take(v);
    v.clear();
    v
}

/// `vec![x; n]` in `v`'s buffer.
#[inline(never)]
fn filled<T: Clone>(v: &mut Vec<T>, n: usize, x: T) -> Vec<T> {
    let mut v = empty(v);
    v.resize(n, x);
    v
}

/// Buffers the allocator reuses across compiles (part of [`super::Scratch`]).
#[derive(Default)]
pub(super) struct RaBufs {
    alloc: Option<Box<Alloc>>,
    ir_to_ra: Vec<usize>,
    ra_succs: Vec<Vec<usize>>,
    ra_preds: Vec<Vec<usize>>,
    loop_work: Vec<usize>,
    pin_home: Vec<Option<PReg>>,
    hint_prio: Vec<u8>,
    hot_hint_prio: Vec<u8>,
    dead: Vec<bool>,
    raw_uses: Vec<(u32, u32)>,
    live: Vec<u64>,
    block_entry: Vec<Option<Box<State>>>,
    saved: Saved,
    traps: Vec<AInst>,
    cold: Vec<AInst>,
    stub_stack: Vec<(StubKind, usize, Option<u64>)>,
    pm_regs: Vec<(PReg, PReg)>,
    pm_loads: Vec<(PReg, u16)>,
    out: Vec<AInst>,
}

impl RaBufs {
    /// Take back allocated code nobody needs any more.
    pub(super) fn recycle(&mut self, code: Vec<AInst>) {
        self.out = code;
    }
}

/// Allocated code, the number of spill stores and reloads in it, and where
/// its cold part starts (see [`allocate_loop`]).
#[inline(never)]
pub(super) fn allocate(
    low: &Lowered,
    bufs: &mut RaBufs,
) -> Result<(Vec<AInst>, u32, usize), Error> {
    let (code, spills, _, hot_end) = allocate_loop(low, bufs)?;
    Ok((code, spills, hot_end))
}

/// Allocated code, total spills, hot preheader/in-loop spills (excluding cold
/// trap/fault stubs and post-loop blocks), and the index in the code where
/// the cold part starts: everything after the main trace (out-of-line stubs,
/// side-exit traps, fault-recovery stubs) comes after it.
#[inline(never)]
pub(super) fn allocate_loop(
    low: &Lowered,
    bufs: &mut RaBufs,
) -> Result<(Vec<AInst>, u32, u32, usize), Error> {
    let n = low.nvregs as usize;
    let mut a = bufs.alloc.take().unwrap_or_else(Alloc::empty);
    a.x86 = low.x86;
    let code = &low.code;
    let has_loop = code.iter().any(|m| matches!(m, MInst::LoopHeader));
    let is_multi = has_loop
        || code.iter().any(|m| {
            matches!(
                m,
                MInst::BlockBegin(_) | MInst::Edge { .. } | MInst::Fork { .. }
            )
        });

    // Partition `code` into RA blocks (1 block for single-trace mode; preheader=0,
    // loop header=1 when `has_loop`).
    let mut block_starts: Vec<usize> = empty(&mut a.block_starts);
    block_starts.push(0);
    let mut block_ends: Vec<usize> = empty(&mut a.block_ends);
    let mut max_ir_id = 0u32;
    if is_multi {
        for (i, m) in code.iter().enumerate() {
            match *m {
                MInst::LoopHeader => {
                    block_ends.push(i);
                    block_starts.push(i);
                }
                MInst::BlockBegin(id) => {
                    block_ends.push(i);
                    block_starts.push(i);
                    max_ir_id = max_ir_id.max(id);
                }
                _ => {}
            }
        }
    }
    block_ends.push(code.len());
    let nrb = block_starts.len();
    let mut ir_to_ra: Vec<usize> = filled(&mut bufs.ir_to_ra, max_ir_id as usize + 1, 0);
    if is_multi {
        for (rb, &st) in block_starts.iter().enumerate().skip(1) {
            if let MInst::BlockBegin(id) = code[st] {
                ir_to_ra[id as usize] = rb;
            }
        }
    }

    let mut ra_succs: Vec<Vec<usize>> = core::mem::take(&mut bufs.ra_succs);
    if ra_succs.len() < nrb {
        ra_succs.resize_with(nrb, Vec::new);
    }
    for row in &mut ra_succs[..nrb] {
        row.clear();
    }
    let mut block_preds: Vec<u32> = filled(&mut a.block_preds, nrb, 0);
    let mut edge_srcs = empty(&mut a.edge_srcs);
    let words = n.div_ceil(64);
    let rows = if is_multi { nrb } else { 0 };
    let mut is_param_of: Vec<u64> = filled(&mut a.is_param_of, rows * words, 0u64);
    if has_loop {
        ra_succs[0].push(1);
        block_preds[1] += 1;
        for &(v, _) in &low.pinned {
            let vi = v as usize;
            is_param_of[words + (vi >> 6)] |= 1u64 << (vi & 63);
        }
    }
    if is_multi {
        for rb in 0..nrb {
            for m in &code[block_starts[rb]..block_ends[rb]] {
                match m {
                    MInst::Edge { to, start, len } => {
                        let moves =
                            &low.edge_moves[*start as usize..*start as usize + *len as usize];
                        let to_rb = ir_to_ra[*to as usize];
                        ra_succs[rb].push(to_rb);
                        block_preds[to_rb] += 1;
                        for &(pv, src) in moves {
                            let pi = pv as usize;
                            is_param_of[to_rb * words + (pi >> 6)] |= 1u64 << (pi & 63);
                            if let Reg::V(sv) = src {
                                edge_srcs.push((to_rb as u32, pv, sv));
                            }
                        }
                    }
                    MInst::Fork { targets } => {
                        for &t in targets {
                            let to_rb = ir_to_ra[t as usize];
                            ra_succs[rb].push(to_rb);
                            block_preds[to_rb] += 1;
                        }
                    }
                    MInst::LoopBack if has_loop && !ra_succs[rb].contains(&1) => {
                        ra_succs[rb].push(1);
                        block_preds[1] += 1;
                    }
                    _ => {}
                }
            }
        }
    }

    let mut in_loop_ra = filled(&mut a.in_loop_ra, nrb, false);
    if has_loop {
        let mut ra_preds = core::mem::take(&mut bufs.ra_preds);
        if ra_preds.len() < nrb {
            ra_preds.resize_with(nrb, Vec::new);
        }
        for row in &mut ra_preds[..nrb] {
            row.clear();
        }
        for (rb, succs) in ra_succs[..nrb].iter().enumerate() {
            for &s in succs {
                ra_preds[s].push(rb);
            }
        }
        let mut work = empty(&mut bufs.loop_work);
        for rb in 1..nrb {
            if code[block_starts[rb]..block_ends[rb]]
                .iter()
                .any(|m| matches!(m, MInst::LoopBack))
            {
                work.push(rb);
            }
        }
        while let Some(rb) = work.pop() {
            if rb == 0 || core::mem::replace(&mut in_loop_ra[rb], true) {
                continue;
            }
            for &p in &ra_preds[rb] {
                if p >= 1 && !in_loop_ra[p] {
                    work.push(p);
                }
            }
        }
        bufs.ra_preds = ra_preds;
        bufs.loop_work = work;
    }

    // Backward pass: dead pure instructions, CFG liveness, use positions, exit-home hints.
    let mut dead = core::mem::take(&mut bufs.dead);
    // (vreg, position) of every use, in descending position order.
    let mut raw_uses: Vec<(u32, u32)> = empty(&mut bufs.raw_uses);
    let mut last_use: Vec<u32> = empty(&mut a.last_use);
    let mut hint: Vec<Option<PReg>> = empty(&mut a.hint);
    let mut hot_hint: Vec<Option<PReg>> = empty(&mut a.hot_hint);
    let mut hint_prio: Vec<u8> = empty(&mut bufs.hint_prio);
    let mut hot_hint_prio: Vec<u8> = empty(&mut bufs.hot_hint_prio);
    let mut live_in: Vec<u64> = filled(&mut a.live_in, rows * words, 0u64);
    let mut live_out: Vec<u64> = filled(&mut a.live_out, rows * words, 0u64);

    // For in-region loops, the pass repeats until block liveness reaches a
    // fixed point (2 passes: the back-edge feeds the header's live-in back
    // into the latch), so preheader-invariant values stay live across every
    // loop block and back-edge. Only the last pass's dead marks, uses and
    // hints count: it saw the final live-ins.
    let mut live = core::mem::take(&mut bufs.live);
    loop {
        let mut changed = false;
        let mut in_fault = 0u32;
        let mut in_trap = 0u32;
        dead.clear();
        dead.resize(code.len(), false);
        raw_uses.clear();
        last_use.clear();
        last_use.resize(n, u32::MAX);
        hint.clear();
        hint.resize(n, None);
        hot_hint.clear();
        hot_hint.resize(n, None);
        hint_prio.clear();
        hint_prio.resize(n, 0);
        hot_hint_prio.clear();
        hot_hint_prio.resize(n, 0);
        for rb in (0..nrb).rev() {
            let is_loop_rb = in_loop_ra[rb];
            live.clear();
            live.resize(words, 0u64);
            if is_multi {
                for &s in &ra_succs[rb] {
                    let s_row = s * words;
                    for w in 0..words {
                        live[w] |= live_in[s_row + w] & !is_param_of[s_row + w];
                    }
                }
                let out_row = rb * words;
                live_out[out_row..out_row + words].copy_from_slice(&live);
            }
            for i in (block_starts[rb]..block_ends[rb]).rev() {
                match &code[i] {
                    MInst::FaultEnd => in_fault += 1,
                    MInst::FaultBegin => in_fault = in_fault.saturating_sub(1),
                    MInst::TrapEnd => in_trap += 1,
                    MInst::TrapBegin => in_trap = in_trap.saturating_sub(1),
                    MInst::I(inst) => {
                        // Read and written (`usedefs`): stays live above.
                        let (us, kills, usedefs) = operands(inst);
                        if inst.is_pure()
                            && !(kills.is_empty() && usedefs.is_empty())
                            && kills.iter().chain(usedefs.iter()).all(|&d| {
                                let di = d as usize;
                                (live[di >> 6] >> (di & 63)) & 1 == 0
                            })
                        {
                            dead[i] = true;
                            continue;
                        }
                        // Propagate exit/backedge home hints backward through pure copies.
                        let copy_pair = match *inst {
                            Inst::VLogic {
                                op: VLog::Orr,
                                rd: Reg::V(d),
                                rn: Reg::V(s),
                                rm: Reg::V(s2),
                            } if s == s2 => Some((d, s)),
                            Inst::Alu {
                                op: AluOp::Orr,
                                sz: Sz::X,
                                rd: Reg::V(d),
                                rn: Reg::P(PReg::ZR),
                                rm: Reg::V(s),
                                amt: 0,
                                ..
                            }
                            | Inst::AddImm {
                                op: AddOp::Add,
                                sz: Sz::X,
                                rd: Reg::V(d),
                                rn: Reg::V(s),
                                imm12: 0,
                                ..
                            } => Some((d, s)),
                            _ => None,
                        };
                        if let Some((d, s)) = copy_pair {
                            let (di, si) = (d as usize, s as usize);
                            if let Some(h) = hint[di]
                                && hint_prio[di] > hint_prio[si]
                            {
                                hint[si] = Some(h);
                                hint_prio[si] = hint_prio[di];
                            }
                            if let Some(h) = hot_hint[di]
                                && hot_hint_prio[di] > hot_hint_prio[si]
                            {
                                hot_hint[si] = Some(h);
                                hot_hint_prio[si] = hot_hint_prio[di];
                            }
                        }
                        for &d in kills.iter() {
                            let di = d as usize;
                            live[di >> 6] &= !(1u64 << (di & 63));
                        }
                        for &u in us.iter() {
                            let ui = u as usize;
                            live[ui >> 6] |= 1u64 << (ui & 63);
                            if last_use[ui] == u32::MAX {
                                last_use[ui] = i as u32;
                            }
                            raw_uses.push((u, i as u32));
                        }
                    }
                    MInst::ParMove(start, len) => {
                        let moves =
                            &low.par_moves[*start as usize..*start as usize + *len as usize];
                        // Strict priority: hot loop backedge (3) > hot exit (2) > cold fault/trap (1).
                        let prio = if in_fault > 0 || in_trap > 0 {
                            1u8
                        } else if is_loop_rb {
                            3u8
                        } else {
                            2u8
                        };
                        for &(dst, src) in moves {
                            if let Reg::V(v) = src {
                                let vi = v as usize;
                                live[vi >> 6] |= 1u64 << (vi & 63);
                                if last_use[vi] == u32::MAX {
                                    last_use[vi] = i as u32;
                                }
                                raw_uses.push((v, i as u32));
                                if prio > hint_prio[vi] {
                                    hint[vi] = Some(dst);
                                    hint_prio[vi] = prio;
                                }
                                if in_fault == 0 && prio > hot_hint_prio[vi] {
                                    hot_hint[vi] = Some(dst);
                                    hot_hint_prio[vi] = prio;
                                }
                            }
                        }
                    }
                    MInst::Edge { to, start, len } => {
                        let moves =
                            &low.edge_moves[*start as usize..*start as usize + *len as usize];
                        let to_rb = ir_to_ra[*to as usize];
                        for &(pv, src) in moves {
                            if Alloc::bit_in(&live_in, words, to_rb, pv as usize)
                                && let Reg::V(v) = src
                            {
                                let vi = v as usize;
                                live[vi >> 6] |= 1u64 << (vi & 63);
                                if last_use[vi] == u32::MAX {
                                    last_use[vi] = i as u32;
                                }
                                raw_uses.push((v, i as u32));
                                if let Some(h) = hint[pv as usize]
                                    && hint_prio[pv as usize] > hint_prio[vi]
                                {
                                    hint[vi] = Some(h);
                                    hint_prio[vi] = hint_prio[pv as usize];
                                }
                                if in_fault == 0
                                    && let Some(h) = hot_hint[pv as usize]
                                    && hot_hint_prio[pv as usize] > hot_hint_prio[vi]
                                {
                                    hot_hint[vi] = Some(h);
                                    hot_hint_prio[vi] = hot_hint_prio[pv as usize];
                                }
                            }
                        }
                    }
                    MInst::LoopDec { trip, .. } => {
                        let ti = *trip as usize;
                        live[ti >> 6] |= 1u64 << (ti & 63);
                        if last_use[ti] == u32::MAX {
                            last_use[ti] = i as u32;
                        }
                        raw_uses.push((*trip, i as u32));
                    }
                    _ => {}
                }
            }
            if is_multi {
                let in_row = rb * words;
                if live_in[in_row..in_row + words] != live[..] {
                    live_in[in_row..in_row + words].copy_from_slice(&live);
                    changed = true;
                }
            }
        }
        if !has_loop || !changed {
            break;
        }
    }
    bufs.live = live;
    bufs.hint_prio = hint_prio;
    bufs.hot_hint_prio = hot_hint_prio;

    // Fallback hints for block params that didn't reach a ParMove exit directly:
    // if an incoming edge passes a pinned guest home (e.g. skip edge of `if`),
    // prefer that home for the param and its sibling edges to keep skip edges empty.
    if is_multi && !low.pinned.is_empty() {
        let mut pin_home = filled(&mut bufs.pin_home, n, None);
        for &(v, p) in &low.pinned {
            pin_home[v as usize] = Some(p);
        }
        for m in code {
            if let MInst::Edge { start, len, .. } = m {
                let moves = &low.edge_moves[*start as usize..*start as usize + *len as usize];
                for &(pv, src) in moves {
                    if hint[pv as usize].is_none()
                        && let Reg::V(sv) = src
                        && let Some(p) = pin_home[sv as usize]
                    {
                        hint[pv as usize] = Some(p);
                    }
                }
            }
        }
        for m in code.iter().rev() {
            if let MInst::Edge { start, len, .. } = m {
                let moves = &low.edge_moves[*start as usize..*start as usize + *len as usize];
                for &(pv, src) in moves {
                    if let Reg::V(sv) = src
                        && let Some(h) = hint[pv as usize]
                    {
                        hint[sv as usize].get_or_insert(h);
                    }
                }
            }
        }
        bufs.pin_home = pin_home;
    }

    a.uses_built = false;
    a.last_use = last_use;
    a.raw_uses = raw_uses;
    a.st.loc = filled(&mut a.st.loc, n, None);
    a.st.clear_all_occ();
    a.st.stored = filled(&mut a.st.stored, n, false);
    a.st.held = filled(&mut a.st.held, n.div_ceil(64), 0);
    a.slot = filled(&mut a.slot, n, None);
    a.next_slot = 0;
    a.next_vslot = 0;
    a.vec.clone_from(&low.vec);
    a.hint = hint;
    a.hot_hint = hot_hint;
    a.out = empty(&mut bufs.out);
    a.out.reserve(code.len());
    a.reserved_until = filled(&mut a.reserved_until, NREGS, None);
    a.ever_res_gpr = 0;
    a.ever_res_vec = 0;
    a.spills = 0;
    a.hot_loop_spills = 0;
    a.hot_loop_active = has_loop;
    a.block_ends = block_ends;
    a.block_starts = block_starts;
    a.live_words = words;
    a.live_in = live_in;
    a.live_out = live_out;
    a.is_param_of = is_param_of;
    a.block_preds = block_preds;
    a.edge_srcs = edge_srcs;
    a.locked.fill(false);
    a.in_loop_ra = in_loop_ra;
    a.lock_active = false;
    for &(p, at) in &low.reserved {
        a.reserved_until[p.0 as usize] = Some(at);
        if p.0 < 32 {
            a.ever_res_gpr |= 1u32 << p.0;
        } else if p.0 >= 64 {
            a.ever_res_vec |= 1u32 << (p.0 - 64);
        }
    }
    if !has_loop {
        for &(v, p) in &low.pinned {
            if a.last_use[v as usize] != u32::MAX {
                a.st.loc[v as usize] = Some(p);
                a.st.set_occ(p, v);
                a.st.sync(v as usize);
            }
        }
    }
    let mut saved = core::mem::take(&mut bufs.saved);
    while let Some(st) = saved.pop() {
        saved.recycle(st);
    }
    let mut block_entry: Vec<Option<Box<State>>> = core::mem::take(&mut bufs.block_entry);
    for st in block_entry.drain(..).flatten() {
        saved.recycle(st);
    }
    block_entry.resize_with(nrb, || None);
    let mut cur_rb = 0usize;
    // Side-exit traps go after exit stubs; fault-recovery stubs go last.
    // A single LIFO stack supports nested `Trap`/`Fault`/`SideExit`/`Skip`
    // regions (e.g. a `TsoChecked` load/store inside a sunk cold branch arm).
    let mut traps: Vec<AInst> = empty(&mut bufs.traps);
    let mut cold: Vec<AInst> = empty(&mut bufs.cold);
    let mut stub_stack: Vec<(StubKind, usize, Option<u64>)> = empty(&mut bufs.stub_stack);
    let mut cur_guest_pc: Option<u64> = None;
    let mut last_trap_pc: Option<u64> = None;
    let mut regs: Vec<(PReg, PReg)> = empty(&mut bufs.pm_regs);
    let mut loads: Vec<(PReg, u16)> = empty(&mut bufs.pm_loads);
    let mut cold_depth = 0u32;
    let mut in_hot_loop = has_loop;
    let mut in_loop_body = false;
    let mut fault = None;
    let mut fault_clobbered: Option<(u32, PReg, u32)> = None;
    let mut hot_end = None;
    for (i, m) in code.iter().enumerate() {
        if i == low.cold_at {
            hot_end = Some(a.out.len());
        }
        match m {
            MInst::I(inst) if !dead[i] => {
                let (us, defs, usedefs) = operands(inst);
                // Operands into registers.
                let mut keep: Few<PReg, 16> = Few::new(PReg::ZR);
                for &u in us.iter() {
                    if let Some(p) = a.st.loc[u as usize] {
                        keep.push(p);
                    }
                }
                for &u in us.iter() {
                    let p = a.reload(u, i, &keep)?;
                    keep.push(p);
                }
                let mut regs: Few<(u32, PReg), 8> = Few::new((0, PReg::ZR));
                for &u in us.iter() {
                    regs.push((u, a.st.loc[u as usize].unwrap_or(PReg::ZR)));
                }
                // Sources die before results are placed, so a result may reuse one.
                for &u in us.iter() {
                    if a.dies_at(u, i, cur_rb) && !usedefs.contains(&u) {
                        a.free(u);
                        keep.retain(|&p| Some(p) != regs.iter().find(|r| r.0 == u).map(|r| r.1));
                    }
                }
                let fault_hint_limit = fault
                    .filter(|_| {
                        matches!(
                            inst,
                            Inst::Ld { .. }
                                | Inst::LdSigned { .. }
                                | Inst::LdReg { .. }
                                | Inst::LdAcq { .. }
                                | Inst::LdQ { .. }
                                | Inst::LdRegQ { .. }
                                | Inst::LdD { .. }
                                | Inst::LdRegD { .. }
                                | Inst::LdS { .. }
                                | Inst::LdRegS { .. }
                                | Inst::Atomic { .. }
                        )
                    })
                    .and_then(|fl| immediate_fault_end(code, i, fl))
                    .unwrap_or(i);
                let copy_prefer = match *inst {
                    Inst::VLogic {
                        op: VLog::Orr,
                        rd: Reg::V(_),
                        rn: Reg::V(s),
                        rm: Reg::V(s2),
                    } if s == s2 => regs.iter().find(|r| r.0 == s).map(|r| r.1),
                    Inst::Alu {
                        op: AluOp::Orr,
                        sz: Sz::X,
                        rd: Reg::V(_),
                        rn: Reg::P(PReg::ZR),
                        rm: Reg::V(s),
                        amt: 0,
                        ..
                    }
                    | Inst::AddImm {
                        op: AddOp::Add,
                        sz: Sz::X,
                        rd: Reg::V(_),
                        rn: Reg::V(s),
                        imm12: 0,
                        ..
                    } => regs.iter().find(|r| r.0 == s).map(|r| r.1),
                    _ => None,
                };
                for &d in defs.iter() {
                    let (p, clob) = if let Some(h) = a.hint[d as usize]
                        && a.can_use_scratch_hint(low, i, cur_rb, d, h, &keep)
                    {
                        (h, None)
                    } else {
                        a.take_with_hint_limit(i, cur_rb, d, &keep, fault_hint_limit, copy_prefer)?
                    };
                    if let Some(old_v) = clob {
                        fault_clobbered = Some((old_v, p, d));
                    }
                    a.st.loc[d as usize] = Some(p);
                    a.st.set_occ(p, d);
                    a.st.stored[d as usize] = false;
                    a.st.sync(d as usize);
                    keep.push(p);
                    regs.push((d, p));
                }
                for &u in usedefs.iter() {
                    a.st.stored[u as usize] = false;
                    a.st.sync(u as usize);
                }
                let mapped = inst.map(&mut |r, _| match r {
                    Reg::P(p) => p,
                    Reg::V(v) => regs.iter().find(|x| x.0 == v).map_or(PReg::ZR, |x| x.1),
                });
                // Results nobody reads, and read-written values at their last use.
                for &d in defs.iter().chain(usedefs.iter()) {
                    if a.dies_at(d, i, cur_rb) {
                        a.free(d);
                    }
                }
                if let Some(l) = fault.take() {
                    a.out.push(AInst::Fault(l));
                }
                if !is_self_move(&mapped) {
                    a.out.push(AInst::I(mapped));
                }
            }
            MInst::I(_) => {}
            MInst::ParMove(start, len) => {
                let moves = &low.par_moves[*start as usize..*start as usize + *len as usize];
                regs.clear();
                loads.clear();
                for &(dst, src) in moves {
                    match src {
                        Reg::P(p) => regs.push((dst, p)),
                        Reg::V(v) => match a.st.loc[v as usize] {
                            Some(p) => regs.push((dst, p)),
                            None => {
                                let s = a.slot[v as usize]
                                    .filter(|_| a.st.stored[v as usize])
                                    .ok_or_else(|| {
                                        Error::Internal(format!("v{v} moved before definition"))
                                    })?;
                                loads.push((dst, s));
                            }
                        },
                    }
                }
                parallel_move(&mut regs, &mut a.out);
                // Spilled values go straight from their slots to their homes.
                for &(dst, s) in &loads {
                    a.out.push(AInst::I(slot_access(dst, s, true)));
                    a.record_spill(1);
                }
                for &(_, src) in moves {
                    if let Reg::V(v) = src
                        && a.dies_at(v, i, cur_rb)
                    {
                        a.free(v);
                    }
                }
            }
            MInst::BlockBegin(id) => {
                cur_rb = ir_to_ra[*id as usize];
                in_hot_loop = a.in_loop_ra[cur_rb];
                in_loop_body = a.in_loop_ra[cur_rb];
                a.lock_active = in_loop_body && cold_depth == 0;
                a.hot_loop_active = in_hot_loop && cold_depth == 0;
                let entry = block_entry[cur_rb].as_deref().ok_or_else(|| {
                    Error::Internal(format!("block b{id} entered without incoming state"))
                })?;
                a.st.copy_from(entry);
            }
            MInst::LoopHeader => {
                if a.hot_loop_spills > 0 {
                    return Err(Error::RegAlloc);
                }
                cur_rb = 1;
                in_hot_loop = a.in_loop_ra[1];
                in_loop_body = a.in_loop_ra[1];
                a.lock_active = in_loop_body && cold_depth == 0;
                a.hot_loop_active = in_hot_loop && cold_depth == 0;
                let hdr_row = a.live_words;
                prune_in_place(&mut a.st, &a.live_in[hdr_row..hdr_row + a.live_words]);
                for w in 0..a.live_words {
                    let mut bits = a.live_in[hdr_row + w] & !a.is_param_of[hdr_row + w];
                    while bits != 0 {
                        let v = (w << 6) + bits.trailing_zeros() as usize;
                        bits &= bits - 1;
                        if v < n {
                            let Some(p) = a.st.loc[v] else {
                                return Err(Error::RegAlloc);
                            };
                            a.locked[p.0 as usize] = true;
                        }
                    }
                }
                for &(v, p) in &low.pinned {
                    if a.last_use[v as usize] != u32::MAX {
                        if a.st.occ[p.0 as usize].is_some() {
                            return Err(Error::RegAlloc);
                        }
                        a.st.loc[v as usize] = Some(p);
                        a.st.set_occ(p, v);
                        a.st.sync(v as usize);
                    }
                }
            }
            MInst::LoopDec { trip, sz, on_zero } => {
                let Some(p) = a.st.loc[*trip as usize] else {
                    return Err(Error::RegAlloc);
                };
                a.out.push(AInst::I(Inst::AddImm {
                    op: AddOp::Sub,
                    sz: *sz,
                    rd: p,
                    rn: p,
                    imm12: 1,
                    lsl12: false,
                }));
                a.out.push(AInst::I(Inst::Cbz {
                    nz: false,
                    sz: *sz,
                    rt: p,
                    target: *on_zero,
                }));
            }
            MInst::LoopBack => {}
            MInst::LoopExit => {
                in_hot_loop = false;
                in_loop_body = false;
                a.hot_loop_active = false;
                a.lock_active = false;
            }
            MInst::Fork { targets } => {
                for &t in targets {
                    let t_rb = ir_to_ra[t as usize];
                    let row = t_rb * a.live_words;
                    block_entry[t_rb] =
                        Some(saved.take_pruned(&a.st, &a.live_in[row..row + a.live_words]));
                }
            }
            MInst::Edge { to, start, len } => {
                let moves = &low.edge_moves[*start as usize..*start as usize + *len as usize];
                let to_rb = ir_to_ra[*to as usize];
                a.alloc_edge(to_rb, moves, &mut block_entry, &mut saved)?;
            }
            MInst::Label(l) => a.out.push(AInst::Label(*l)),
            MInst::GuestPc(pc) => {
                cur_guest_pc = Some(*pc);
                a.out.push(AInst::GuestPc(*pc));
            }
            MInst::FaultPoint(l) => fault = Some(*l),
            MInst::SideExitBegin | MInst::TrapBegin | MInst::FaultBegin => {
                let kind = match *m {
                    MInst::SideExitBegin => StubKind::SideExit,
                    MInst::TrapBegin => {
                        cold_depth += 1;
                        a.hot_loop_active = false;
                        a.lock_active = false;
                        StubKind::Trap
                    }
                    MInst::FaultBegin => {
                        cold_depth += 1;
                        a.hot_loop_active = false;
                        a.lock_active = false;
                        StubKind::Fault
                    }
                    _ => unreachable!(),
                };
                stub_stack.push((kind, a.out.len(), cur_guest_pc));
                saved.push(&a.st);
                if *m == MInst::FaultBegin
                    && let Some((old_v, p, new_d)) = fault_clobbered.take()
                {
                    // On ARM64 precise abort, `p` still holds `old_v` rather than `new_d`.
                    if a.st.loc[new_d as usize] == Some(p) {
                        a.st.loc[new_d as usize] = None;
                        a.st.sync(new_d as usize);
                    }
                    a.st.loc[old_v as usize] = Some(p);
                    a.st.set_occ(p, old_v);
                    a.st.sync(old_v as usize);
                }
            }
            MInst::SideExitEnd | MInst::TrapEnd | MInst::FaultEnd => {
                let (want_kind, err_msg) = match *m {
                    MInst::SideExitEnd => (StubKind::SideExit, "unbalanced side exit"),
                    MInst::TrapEnd => (StubKind::Trap, "unbalanced trap stub"),
                    MInst::FaultEnd => (StubKind::Fault, "unbalanced fault stub"),
                    _ => unreachable!(),
                };
                let (kind, from, saved_pc) = stub_stack
                    .pop()
                    .filter(|&(k, _, _)| k == want_kind)
                    .ok_or_else(|| Error::Internal(err_msg.into()))?;
                cur_guest_pc = saved_pc;
                let mut entry = saved.pop().ok_or_else(|| Error::Internal(err_msg.into()))?;
                core::mem::swap(&mut a.st, &mut *entry);
                saved.recycle(entry);
                if kind == StubKind::Trap {
                    let slice = &a.out[from..];
                    let needs_entry_pc = slice
                        .iter()
                        .find_map(|inst| match inst {
                            AInst::GuestPc(_) => Some(false),
                            AInst::Fault(_) => Some(true),
                            _ => None,
                        })
                        .unwrap_or(false);
                    if needs_entry_pc
                        && let Some(pc) = saved_pc
                        && (traps.is_empty() || last_trap_pc != Some(pc))
                    {
                        traps.push(AInst::GuestPc(pc));
                        last_trap_pc = Some(pc);
                    }
                    if let Some(pc) = slice.iter().rev().find_map(|inst| match *inst {
                        AInst::GuestPc(pc) => Some(pc),
                        _ => None,
                    }) {
                        last_trap_pc = Some(pc);
                    }
                    traps.extend(a.out.drain(from..));
                    cold_depth = cold_depth.saturating_sub(1);
                    a.hot_loop_active = in_hot_loop && cold_depth == 0;
                    a.lock_active = in_loop_body && cold_depth == 0;
                } else if kind == StubKind::Fault {
                    cold.extend(a.out.drain(from..));
                    cold_depth = cold_depth.saturating_sub(1);
                    a.hot_loop_active = in_hot_loop && cold_depth == 0;
                    a.lock_active = in_loop_body && cold_depth == 0;
                }
                // Values whose last use was inside the side exit are dead now.
                a.free_dead(i, cur_rb);
            }
            MInst::SkipBegin => {
                stub_stack.push((StubKind::Skip, a.out.len(), cur_guest_pc));
                saved.push(&a.st);
            }
            MInst::SkipEnd => {
                let (_, _, saved_pc) = stub_stack
                    .pop()
                    .filter(|&(k, _, _)| k == StubKind::Skip)
                    .ok_or_else(|| Error::Internal("unbalanced skip block".into()))?;
                cur_guest_pc = saved_pc;
                let mut entry = saved
                    .pop()
                    .ok_or_else(|| Error::Internal("unbalanced skip block".into()))?;
                // Reconcile the fallthrough path with the skipped path: reload
                // any live register that was evicted inside the skipped block.
                // A vreg in no register and no slot on either path (no `held`
                // bit) has nothing to reconcile.
                entry.check_held();
                a.st.check_held();
                for k in 0..entry.held.len() {
                    // A copy: the body clears only `v`'s own `entry` bit.
                    let mut w = entry.held[k] | a.st.held[k];
                    while w != 0 {
                        let v = (k * 64) as u32 + w.trailing_zeros();
                        w &= w - 1;
                        if a.dies_at(v, i, cur_rb) {
                            continue;
                        }
                        if let Some(p) = entry.loc[v as usize] {
                            if a.st.loc[v as usize] != Some(p) {
                                let s = a.slot[v as usize]
                                    .filter(|_| a.st.stored[v as usize])
                                    .ok_or_else(|| {
                                        Error::Internal(format!(
                                            "v{v} evicted without spill in skip"
                                        ))
                                    })?;
                                a.out.push(AInst::I(slot_access(p, s, true)));
                                a.record_spill(1);
                            }
                        } else if !entry.stored[v as usize]
                            && (a.st.loc[v as usize].is_some() || a.st.stored[v as usize])
                        {
                            return Err(Error::Internal(format!("v{v} escapes skip block")));
                        }
                        if !a.st.stored[v as usize] {
                            entry.stored[v as usize] = false;
                            entry.sync(v as usize);
                        }
                    }
                }
                core::mem::swap(&mut a.st, &mut *entry);
                saved.recycle(entry);
                a.free_dead(i, cur_rb);
            }
        }
    }
    if !stub_stack.is_empty() {
        return Err(Error::Internal("unclosed stub".into()));
    }
    let hot_end = hot_end.unwrap_or(a.out.len());
    a.out.append(&mut traps);
    a.out.append(&mut cold);
    let out = core::mem::take(&mut a.out);
    let (spills, hot) = (a.spills, a.hot_loop_spills);
    bufs.raw_uses = core::mem::take(&mut a.raw_uses);
    bufs.alloc = Some(a);
    bufs.ir_to_ra = ir_to_ra;
    bufs.ra_succs = ra_succs;
    bufs.dead = dead;
    bufs.saved = saved;
    bufs.block_entry = block_entry;
    bufs.traps = traps;
    bufs.cold = cold;
    bufs.stub_stack = stub_stack;
    bufs.pm_regs = regs;
    bufs.pm_loads = loads;
    Ok((out, spills, hot, hot_end))
}

/// If the faulting instruction at `i` is immediately followed (allowing at most
/// one `Dmb` between them) by its own `FaultBegin; Label(fl) .. FaultEnd`,
/// return the index of `FaultEnd`.
fn immediate_fault_end(code: &[MInst], i: usize, fl: Label) -> Option<usize> {
    let mut k = i + 1;
    if matches!(code.get(k), Some(MInst::I(Inst::Dmb(_)))) {
        k += 1;
    }
    if code.get(k) != Some(&MInst::FaultBegin) || code.get(k + 1) != Some(&MInst::Label(fl)) {
        return None;
    }
    let mut depth = 1u32;
    for (j, m) in code.iter().enumerate().skip(k + 2) {
        match *m {
            MInst::FaultBegin => depth += 1,
            MInst::FaultEnd => {
                depth -= 1;
                if depth == 0 {
                    return Some(j);
                }
            }
            _ => {}
        }
    }
    None
}

fn mov(d: PReg, s: PReg) -> Inst<PReg> {
    if d.is_vec() {
        return Inst::VLogic {
            op: VLog::Orr,
            rd: d,
            rn: s,
            rm: s,
        };
    }
    Inst::Alu {
        op: AluOp::Orr,
        sz: Sz::X,
        rd: d,
        rn: PReg::ZR,
        rm: s,
        shift: Shift::Lsl,
        amt: 0,
    }
}

fn is_self_move(i: &Inst<PReg>) -> bool {
    match *i {
        Inst::Alu {
            op: AluOp::Orr,
            sz: Sz::X,
            rd,
            rn: PReg::ZR,
            rm,
            amt: 0,
            ..
        } => rd == rm,
        Inst::AddImm {
            op: AddOp::Add,
            sz: Sz::X,
            rd,
            rn,
            imm12: 0,
            ..
        } => rd == rn,
        Inst::VLogic {
            op: VLog::Orr,
            rd,
            rn,
            rm,
        } => rd == rn && rn == rm,
        _ => false,
    }
}

/// Emit moves so every `dst` gets its `src` value at once (x17 breaks cycles,
/// or x16 when x17 itself is a destination such as `indirect_ic` target RIP).
fn parallel_move(pending: &mut Vec<(PReg, PReg)>, out: &mut Vec<AInst>) {
    let gpr_scratch = if pending.iter().any(|&(d, _)| d == SCRATCH1) {
        SCRATCH0
    } else {
        SCRATCH1
    };
    pending.retain(|&(d, s)| d != s);
    while !pending.is_empty() {
        let ready = (0..pending.len()).find(|&k| {
            let d = pending[k].0;
            !pending.iter().any(|&(_, s)| s == d)
        });
        match ready {
            Some(k) => {
                let (d, s) = pending.remove(k);
                out.push(AInst::I(mov(d, s)));
            }
            None => {
                let d = pending[0].0;
                let scratch = if d.is_vec() { VSCRATCH } else { gpr_scratch };
                out.push(AInst::I(mov(scratch, d)));
                for m in pending.iter_mut() {
                    if m.1 == d {
                        m.1 = scratch;
                    }
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn run(moves: &[(u8, u8)]) {
        let mut regs: [u64; 96] = core::array::from_fn(|i| 100 + i as u64);
        regs[31] = 0;
        let want: Vec<(usize, u64)> = moves
            .iter()
            .map(|&(d, s)| (d as usize, regs[s as usize]))
            .collect();
        let mut pm: Vec<(PReg, PReg)> = moves.iter().map(|&(d, s)| (PReg(d), PReg(s))).collect();
        let mut out = Vec::new();
        parallel_move(&mut pm, &mut out);
        for a in out {
            match a {
                AInst::I(Inst::Alu { rd, rm, .. }) | AInst::I(Inst::VLogic { rd, rm, .. }) => {
                    regs[rd.0 as usize] = regs[rm.0 as usize]
                }
                _ => {}
            }
        }
        for (d, v) in want {
            assert_eq!(regs[d], v, "{moves:?}");
        }
    }

    #[test]
    fn parallel_moves_handle_cycles_and_fanout() {
        run(&[(1, 2), (2, 1)]);
        run(&[(1, 2), (2, 3), (3, 1)]);
        run(&[(1, 2), (3, 2), (2, 4)]);
        run(&[(8, 0), (0, 8), (1, 31), (27, 27)]);
        run(&[(64, 65), (65, 64), (80, 64)]);
        // Targeting x17 alongside a GPR swap cycle must break cycles with x16.
        run(&[(17, 0), (8, 0), (0, 8)]);
    }

    #[test]
    fn skip_block_reloads_evicted_live_registers() {
        use super::super::a64::MovOp;
        // Fill every GPR in POOL (27 regs), then define 3 more inside a skip
        // block so live outer values must be spilled and reconciled before the
        // skip label.
        let mut code = Vec::new();
        let mut nv = 0u32;
        let mk_const = |code: &mut Vec<MInst>, nv: &mut u32, imm: u16| {
            let v = *nv;
            *nv += 1;
            code.push(MInst::I(Inst::MovWide {
                op: MovOp::Z,
                sz: Sz::X,
                rd: Reg::V(v),
                imm16: imm,
                hw: 0,
            }));
            v
        };
        let outer: Vec<u32> = (0..POOL.len() as u16)
            .map(|k| mk_const(&mut code, &mut nv, k))
            .collect();
        let skip = Label(0);
        code.push(MInst::I(Inst::Cbz {
            nz: false,
            sz: Sz::X,
            rt: Reg::V(outer[0]),
            target: skip,
        }));
        code.push(MInst::SkipBegin);
        let inner: Vec<u32> = (0..3)
            .map(|k| mk_const(&mut code, &mut nv, 100 + k))
            .collect();
        // Keep all 3 inner values live together so 3 outer registers must evict.
        for &v in &inner {
            code.push(MInst::I(Inst::St {
                sz: MSz::X,
                rt: Reg::V(v),
                rn: Reg::P(STATE),
                off: 0,
                rel: false,
            }));
        }
        code.push(MInst::SkipEnd);
        code.push(MInst::Label(skip));
        // Use every outer value after the skip label.
        for &v in &outer {
            code.push(MInst::I(Inst::St {
                sz: MSz::X,
                rt: Reg::V(v),
                rn: Reg::P(STATE),
                off: 0,
                rel: false,
            }));
        }
        let cold_at = code.len();
        let low = Lowered {
            code,
            par_moves: Vec::new(),
            edge_moves: Vec::new(),
            nvregs: nv,
            pinned: Vec::new(),
            labels: 1,
            exits: Vec::new(),
            direct_stubs: Vec::new(),
            cold_direct_side_exits: Vec::new(),
            ic_sites: Vec::new(),
            vec: alloc::vec![false; nv as usize],
            reserved: Vec::new(),
            x86: false,
            is_loop: false,
            counted_chunk: false,
            counted_chunk_exit_flags: false,
            pure_x87: false,
            x87_sync: false,
            skip_l1_poll: false,
            unaligned_fallback: None,
            cold_at,
        };
        let (out, spills, _) = allocate(&low, &mut RaBufs::default()).unwrap();
        assert!(spills >= 6, "expected spills and reconciles, got {spills}");
        let skip_pos = out
            .iter()
            .position(|a| *a == AInst::Label(skip))
            .expect("skip label");
        // Every spill load before `skip:` must reload into a register used after `skip:`.
        let reloads_before_skip = out[..skip_pos]
            .iter()
            .filter(|a| matches!(a, AInst::I(Inst::Ld { rn, .. }) if *rn == STATE))
            .count();
        assert_eq!(reloads_before_skip, 3, "{out:?}");
    }

    #[test]
    fn nested_trap_fault_side_exit_stubs_drain_lifo_and_reject_mismatch() {
        let mk = |code: Vec<MInst>, cold_at: usize| Lowered {
            code,
            par_moves: Vec::new(),
            edge_moves: Vec::new(),
            nvregs: 0,
            pinned: Vec::new(),
            labels: 4,
            exits: Vec::new(),
            direct_stubs: Vec::new(),
            cold_direct_side_exits: Vec::new(),
            ic_sites: Vec::new(),
            vec: Vec::new(),
            reserved: Vec::new(),
            x86: false,
            is_loop: false,
            counted_chunk: false,
            counted_chunk_exit_flags: false,
            pure_x87: false,
            x87_sync: false,
            skip_l1_poll: false,
            unaligned_fallback: None,
            cold_at,
        };
        let nop = MInst::I(Inst::Nop);
        let l0 = Label(0);
        let l1 = Label(1);
        let l2 = Label(2);
        let l3 = Label(3);
        // Outer Trap containing nested Trap, nested Fault, and nested SideExit.
        let nested = alloc::vec![
            nop,
            MInst::TrapBegin,
            MInst::Label(l0),
            MInst::TrapBegin,
            MInst::Label(l1),
            nop,
            MInst::TrapEnd,
            MInst::FaultBegin,
            MInst::Label(l2),
            nop,
            MInst::FaultEnd,
            MInst::SideExitBegin,
            MInst::Label(l3),
            nop,
            MInst::SideExitEnd,
            MInst::TrapEnd,
            nop,
        ];
        let cold_at = nested.len();
        let (out, _, hot_end) = allocate(&mk(nested, cold_at), &mut RaBufs::default()).unwrap();
        // Hot part keeps only the 2 outer `nop`s; `traps` holds inner `l1` then
        // outer `l0`+`l3`; `cold` holds `l2` last.
        assert_eq!(hot_end, 2, "{out:?}");
        let pos = |l: Label| out.iter().position(|a| *a == AInst::Label(l)).unwrap();
        assert!(pos(l1) >= hot_end && pos(l0) > pos(l1) && pos(l3) > pos(l0) && pos(l2) > pos(l3));

        // Mismatched nesting (`TrapBegin .. FaultEnd`) must fail cleanly.
        let bad = alloc::vec![MInst::TrapBegin, nop, MInst::FaultEnd];
        assert!(matches!(
            allocate(&mk(bad, 3), &mut RaBufs::default()),
            Err(Error::Internal(_))
        ));
    }
}
