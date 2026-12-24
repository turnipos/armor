//! x87 FPU instruction translation (64-bit `f64` reduced-precision model).
//!
//! Control/status, stack, load/store, arithmetic, comparison, and conditional
//! move instructions lower inline to IR, caching `TOP`-relative stack slots,
//! `FSW` updates, and `FTW` tags across consecutive x87 instructions inside a
//! region (`X87Cache`). Dirty cached state is flushed before exits, side exits,
//! `X87Assist`, `FXSAVE`, and MMX ops, and captured into `Func::x87_snapshots`
//! for exact `I3` recovery inside cold fault stubs.
//!
//! Transcendentals, scaling, and binary80 loads (`fld m80fp`) exit via
//! [`TrapKind::X87Assist`] to [`crate::x87::assist`]; `fprem` only outside its
//! inline integer fast path ([`Tr::x87_fprem`]).
//!
//! Invariant I3: every guest memory operand (`Op::Load` / `Op::Store`) runs
//! before any x87 state mutation (`x87_st`, `x87_fcw`, `x87_fsw`, `x87_ftw`).

use super::{Checkpoint, Flow, Tr, unsupported};
use crate::Error;
use crate::ir::{
    BinOp, Block, Cast, Cc, ExitKind, FOp, FlagOp, FlagSet, Func, IntCc, Op, TrapKind, Ty, UnOp,
    Value, X87Ctrl, X87Snapshot, X87UnOp,
};
use crate::state::{X87_FCW_DEFAULT, X87_FTW_EMPTY};
use crate::x87::assist_op;
use alloc::vec::Vec;
use iced_x86::{Instruction, MemorySize, Mnemonic as M, OpKind, Register};

/// Source of fused x87 compare flags (`self.x87_flags`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum X87FlagSrc {
    Sahf,
    Test(u8),
    Fcomi,
}

/// Cached tag state for one `base_top`-relative stack slot `s` (`0..8`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) enum X87Tag {
    /// Unchanged relative to `ftw_base` (or `ftw_all_const` if set).
    #[default]
    Clean,
    /// Constant tag `0b00` (valid).
    Valid,
    /// Constant tag `0b11` (empty).
    Empty,
    /// Dynamic 2-bit tag value (`Ty::I64`, bits `[1:0]`).
    Dyn(Value),
    /// The base tag of another `base_top`-relative slot (`fxch` moved it):
    /// read from `ftw_base` only when written back. Never the slot's own index.
    Slot(u8),
}

impl X87Tag {
    /// `Slot(k)` for slot `s`, or `Clean` when the tag never moved.
    fn slot(k: usize, s: usize) -> X87Tag {
        if k == s {
            X87Tag::Clean
        } else {
            X87Tag::Slot(k as u8)
        }
    }
}

/// `(ftw >> 2 * phys(k)) & 3`: slot `k`'s tag in the base `FTW` (`I64`).
fn base_tag(em: &mut Emitter<'_>, c: &mut X87Cache, k: usize) -> Value {
    if let Some(all) = c.ftw_all_const {
        // `ftw_all_const` implies `base_top_known == Some(0)`.
        return em.konst(Ty::I64, ((all >> (2 * k)) & 3) as u64);
    }
    let ftw = match c.ftw_base {
        Some(v) => v,
        None => {
            let v = em.emit(Op::GetX87Ctrl(X87Ctrl::Ftw), Ty::I16);
            c.ftw_base = Some(v);
            v
        }
    };
    let ftw64 = em.cast(Cast::Zext, ftw, Ty::I64);
    let phys = slot_phys(em, c, k);
    let one = em.konst(Ty::I64, 1);
    let sh = em.bin(BinOp::Shl, phys, one);
    let v = em.bin(BinOp::Lshr, ftw64, sh);
    let k3 = em.konst(Ty::I64, 3);
    em.bin(BinOp::And, v, k3)
}

/// Cached last-instruction pointer (`FIP`) state.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) enum X87Fip {
    #[default]
    Clean,
    Const(u64),
    Dyn(Value),
}

/// Region-level cached x87 state, indexed relative to `base_top`.
#[derive(Clone, Default, PartialEq, Eq)]
pub(super) struct X87Cache {
    /// Cached `x87_fcw` (`Ty::I16`). Writes (`fldcw`/`fninit`) always emit
    /// `SetX87Ctrl(Fcw, v)` immediately so `CpuState.x87_fcw` is never stale.
    pub fcw: Option<Value>,
    /// Base `x87_fsw` (`Ty::I16`), either `GetX87Ctrl(Fsw)` or `Const(0)` after `fninit`.
    pub fsw_base: Option<Value>,
    /// FSW bits cleared relative to `fsw_base` (e.g. `0x0200` C1, `0x80ff` `fnclex`, `0x4700` cmp).
    pub fsw_clear_mask: u16,
    /// Constant FSW bits OR'd into `fsw_base` (e.g. `0x0041` `IE|SF` on `fxch` underflow).
    pub fsw_set_mask: u16,
    /// Dynamic FSW exception bits (`Ty::I64`, subset of `0x00ff`) OR'd into `fsw_base`.
    pub fsw_set_val: Option<Value>,
    /// Latest condition-code bits (`Ty::I64`, in FSW bit positions `[14,10,9,8]`).
    pub fsw_cc: Option<Value>,
    /// True if `fsw_cc` may have bit 9 (C1) set (only after `fxam`).
    pub fsw_cc_has_c1: bool,
    /// True if an x87 FP IR op ran since `fsw_base` was synced, so hardware `FPSR.IOC`
    /// may hold a pending `FSW.IE` bit not yet reflected in `fsw_base`.
    pub fsw_ie_pending: bool,
    /// True if `FNCLEX`/`FNINIT`/`FNSAVE`-reset explicitly cleared `FSW.IE`, so flushing
    /// must overwrite bit 0 (`X87Ctrl::Fsw`) instead of preserving it (`X87Ctrl::FswSticky`).
    pub fsw_overwrite_ie: bool,
    /// Constant `base_top` when known (e.g. `Some(0)` after `fninit`).
    pub base_top_known: Option<u8>,
    /// Cached `base_top = (fsw_base >> 11) & 7` (`Ty::I64`) when `base_top_known` is `None`.
    pub base_top_val: Option<Value>,
    /// Current `TOP` offset mod 8 relative to `base_top`.
    pub top_delta: u8,
    /// True if `x87_fsw` needs to be written back to `CpuState`.
    pub fsw_dirty: bool,
    /// Base `x87_ftw` (`Ty::I16`) read via `GetX87Ctrl(Ftw)`, if loaded.
    pub ftw_base: Option<Value>,
    /// Constant full-word FTW override (e.g. `Some(0xffff)` after `fninit`, with `base_top_known == Some(0)`).
    pub ftw_all_const: Option<u16>,
    /// True if `ftw_base` itself differs from `CpuState.x87_ftw` (a CFG merge parameter).
    pub ftw_dirty: bool,
    /// Tag overrides per `base_top`-relative slot `0..8`.
    pub tag: [X87Tag; 8],
    /// Cached `I64` `f64` bit values per `base_top`-relative slot `0..8`.
    pub st: [Option<Value>; 8],
    /// Dirty flag per `base_top`-relative slot `0..8`.
    pub st_dirty: [bool; 8],
    /// [`Func::x87_top`] regions: current value of physical slot `p` (its home
    /// `v(8 + p)`), `None` = the entry value. Clean `st` slots match it.
    pub home: [Option<Value>; 8],
    /// Cached `x87_fip` (`Ty::I64`), flushed on exit/assist/snapshot.
    pub fip: X87Fip,
    /// Base `x87_mmx_mask` (`Ty::I16`) read via `GetX87Ctrl(MmxMask)`, if loaded.
    pub mmx_base: Option<Value>,
    /// `base_top`-relative slots whose MMX-written bit in `x87_mmx_mask` must be cleared.
    pub mmx_clear_mask: u8,
    /// True if `x87_mmx_mask` must be cleared to 0 (`fninit`/`fnsave`).
    pub mmx_all_zero: bool,
    /// True if `mmx_base` itself differs from `CpuState.x87_mmx_mask` (a CFG merge parameter).
    pub mmx_dirty: bool,
}

impl X87Cache {
    pub(super) fn fsw_needs_flush(&self) -> bool {
        self.fsw_dirty || self.top_delta != 0
    }

    #[inline]
    pub(super) fn is_pristine(&self) -> bool {
        !self.fsw_dirty
            && !self.ftw_dirty
            && !self.mmx_dirty
            && !self.fsw_ie_pending
            && !self.fsw_overwrite_ie
            && !self.mmx_all_zero
            && self.top_delta == 0
            && self.fsw_clear_mask == 0
            && self.fsw_set_mask == 0
            && self.mmx_clear_mask == 0
            && self.fip == X87Fip::Clean
            && self.fcw.is_none()
            && self.fsw_base.is_none()
            && self.fsw_set_val.is_none()
            && self.fsw_cc.is_none()
            && self.base_top_val.is_none()
            && self.ftw_base.is_none()
            && self.ftw_all_const.is_none()
            && self.mmx_base.is_none()
            && self.st == [None; 8]
            && self.st_dirty == [false; 8]
            && self.home == [None; 8]
            && self.tag == [X87Tag::Clean; 8]
    }

    pub(super) fn ftw_needs_flush(&self) -> bool {
        self.ftw_dirty
            || self.ftw_all_const.is_some()
            || self.tag.iter().any(|t| *t != X87Tag::Clean)
    }

    pub(super) fn st_needs_flush(&self) -> bool {
        self.st_dirty.iter().any(|&d| d)
    }

    pub(super) fn fip_needs_flush(&self) -> bool {
        self.fip != X87Fip::Clean
    }

    pub(super) fn mmx_needs_flush(&self) -> bool {
        self.mmx_dirty || self.mmx_all_zero || self.mmx_clear_mask != 0
    }

    pub(super) fn is_dirty(&self) -> bool {
        self.fsw_needs_flush()
            || self.ftw_needs_flush()
            || self.st_needs_flush()
            || self.fip_needs_flush()
            || self.mmx_needs_flush()
    }
}

/// Helper emitter that appends to `b` or inserts at a fixed position inside `b`.
struct Emitter<'a> {
    f: &'a mut Func,
    block: Block,
    insert_at: Option<usize>,
}

impl<'a> Emitter<'a> {
    fn append(f: &'a mut Func, block: Block) -> Self {
        Self {
            f,
            block,
            insert_at: None,
        }
    }

    fn insert(f: &'a mut Func, block: Block, pos: usize) -> Self {
        Self {
            f,
            block,
            insert_at: Some(pos),
        }
    }

    fn emit(&mut self, op: Op, ty: Ty) -> Value {
        let v = self.f.make(op, ty);
        let insts = &mut self.f.blocks[self.block.0 as usize].insts;
        match &mut self.insert_at {
            Some(pos) => {
                insts.insert(*pos, v);
                *pos += 1;
            }
            None => insts.push(v),
        }
        v
    }

    fn konst(&mut self, ty: Ty, c: u64) -> Value {
        self.emit(Op::Const(c & ty.mask()), ty)
    }

    fn bin(&mut self, op: BinOp, a: Value, b: Value) -> Value {
        let ty = self.f.ty(a);
        self.emit(Op::Bin(op, a, b), ty)
    }

    fn cast(&mut self, c: Cast, v: Value, ty: Ty) -> Value {
        if self.f.ty(v) == ty {
            return v;
        }
        self.emit(Op::Cast(c, v), ty)
    }
}

fn ensure_fsw_base(em: &mut Emitter<'_>, c: &mut X87Cache) -> Value {
    if let Some(v) = c.fsw_base {
        return v;
    }
    let v = em.emit(Op::GetX87Ctrl(X87Ctrl::Fsw), Ty::I16);
    c.fsw_base = Some(v);
    v
}

fn ensure_base_top_val(em: &mut Emitter<'_>, c: &mut X87Cache) -> Value {
    if let Some(v) = c.base_top_val {
        return v;
    }
    let fsw = ensure_fsw_base(em, c);
    let fsw64 = em.cast(Cast::Zext, fsw, Ty::I64);
    let k11 = em.konst(Ty::I64, 11);
    let sh = em.bin(BinOp::Lshr, fsw64, k11);
    let k7 = em.konst(Ty::I64, 7);
    let top = em.bin(BinOp::And, sh, k7);
    c.base_top_val = Some(top);
    top
}

/// `c.base_top_known`, noting that the code now depends on it (a pinned
/// region's known `TOP` is the entry assumption the backend checks).
fn known_top(em: &mut Emitter<'_>, c: &X87Cache) -> Option<u8> {
    let bt = c.base_top_known;
    if bt.is_some() && em.f.x87_pinned() {
        em.f.x87_guard = true;
    }
    bt
}

fn slot_phys(em: &mut Emitter<'_>, c: &mut X87Cache, s: usize) -> Value {
    if let Some(bt) = known_top(em, c) {
        return em.konst(Ty::I64, ((bt as usize + s) & 7) as u64);
    }
    let bt = ensure_base_top_val(em, c);
    if s == 0 {
        return bt;
    }
    let ks = em.konst(Ty::I64, s as u64);
    let sum = em.bin(BinOp::Add, bt, ks);
    let k7 = em.konst(Ty::I64, 7);
    em.bin(BinOp::And, sum, k7)
}

/// Materialise the current 16-bit `FSW` value (and `Some(new_top)` when
/// `base_top_known` is `None` and `top_delta != 0`).
fn materialize_fsw(em: &mut Emitter<'_>, c: &mut X87Cache) -> (Value, Option<Value>) {
    let fsw_base = ensure_fsw_base(em, c);
    let mut clear = c.fsw_clear_mask;
    if c.top_delta != 0 {
        clear |= 0x3800;
    }
    if clear == 0
        && c.fsw_cc.is_none()
        && c.fsw_set_mask == 0
        && c.fsw_set_val.is_none()
        && c.top_delta == 0
    {
        return (fsw_base, None);
    }
    let mut cur = em.cast(Cast::Zext, fsw_base, Ty::I64);
    if clear == 0xffff {
        cur = em.konst(Ty::I64, 0);
    } else if clear != 0 {
        // `cur` is already zero-extended from `I16`, so `!(clear as u64)` keeps
        // bits [63:16] == 0 and encodes as a single ARM64 bitmask `and` for any
        // contiguous clear mask (e.g. C1 `0x0200` or TOP `0x3800`).
        let shifted = (clear >> clear.trailing_zeros()) as u32;
        let mask = if (shifted & (shifted + 1)) == 0 {
            !(clear as u64)
        } else {
            (!clear as u64) & 0xffff
        };
        let keep = em.konst(Ty::I64, mask);
        cur = em.bin(BinOp::And, cur, keep);
    }
    if let Some(cc) = c.fsw_cc {
        cur = em.bin(BinOp::Or, cur, cc);
    }
    if c.fsw_set_mask != 0 {
        let sm = em.konst(Ty::I64, c.fsw_set_mask as u64);
        cur = em.bin(BinOp::Or, cur, sm);
    }
    if let Some(sv) = c.fsw_set_val {
        cur = em.bin(BinOp::Or, cur, sv);
    }
    let mut new_top_val = None;
    if c.top_delta != 0 {
        if let Some(bt) = known_top(em, c) {
            let nt = (bt + c.top_delta) & 7;
            let placed = em.konst(Ty::I64, (nt as u64) << 11);
            cur = em.bin(BinOp::Or, cur, placed);
        } else {
            let nt = slot_phys(em, c, c.top_delta as usize);
            new_top_val = Some(nt);
            let k11 = em.konst(Ty::I64, 11);
            let placed = em.bin(BinOp::Shl, nt, k11);
            cur = em.bin(BinOp::Or, cur, placed);
        }
    }
    (em.cast(Cast::Trunc, cur, Ty::I16), new_top_val)
}

/// Materialise the current 16-bit `FTW` value (caller checks `ftw_needs_flush()`).
fn materialize_ftw(em: &mut Emitter<'_>, c: &mut X87Cache) -> Value {
    let mut clear_mask = 0u16;
    let mut set_mask = 0u16;
    let mut dyns: Vec<(usize, Value)> = Vec::new();
    for s in 0..8usize {
        let bits = 3u16 << (2 * s);
        match c.tag[s] {
            X87Tag::Clean => {}
            X87Tag::Valid => clear_mask |= bits,
            X87Tag::Empty => {
                clear_mask |= bits;
                set_mask |= bits;
            }
            X87Tag::Dyn(v) => {
                clear_mask |= bits;
                dyns.push((s, v));
            }
            X87Tag::Slot(k) => {
                clear_mask |= bits;
                let v = base_tag(em, c, k as usize);
                dyns.push((s, v));
            }
        }
    }
    let mut shift_val: Option<Value> = None;
    let mut rot_mask = |em: &mut Emitter<'_>, c: &mut X87Cache, m: u16| -> Value {
        if let Some(bt) = known_top(em, c) {
            let m32 = (m as u32) | ((m as u32) << 16);
            let r = ((m32 << (2 * bt)) >> 16) & 0xffff;
            em.konst(Ty::I64, r as u64)
        } else {
            let sh = match shift_val {
                Some(v) => v,
                None => {
                    let bt = ensure_base_top_val(em, c);
                    let k1 = em.konst(Ty::I64, 1);
                    let s = em.bin(BinOp::Shl, bt, k1);
                    shift_val = Some(s);
                    s
                }
            };
            let m32 = em.konst(Ty::I64, (m as u64) | ((m as u64) << 16));
            let sl = em.bin(BinOp::Shl, m32, sh);
            let k16 = em.konst(Ty::I64, 16);
            em.bin(BinOp::Lshr, sl, k16)
        }
    };
    let mut cur = if let Some(all) = c.ftw_all_const {
        // `ftw_all_const` is only set with `base_top_known == Some(0)`.
        let folded = (all & !clear_mask) | set_mask;
        em.konst(Ty::I64, folded as u64)
    } else if clear_mask == 0xffff {
        if set_mask == 0 {
            em.konst(Ty::I64, 0)
        } else {
            rot_mask(em, c, set_mask)
        }
    } else {
        let ftw = match c.ftw_base {
            Some(v) => v,
            None => {
                let v = em.emit(Op::GetX87Ctrl(X87Ctrl::Ftw), Ty::I16);
                c.ftw_base = Some(v);
                v
            }
        };
        let base = em.cast(Cast::Zext, ftw, Ty::I64);
        if clear_mask == 0 {
            base
        } else if clear_mask == set_mask {
            let sm = rot_mask(em, c, set_mask);
            em.bin(BinOp::Or, base, sm)
        } else {
            let cm = rot_mask(em, c, clear_mask);
            let inv = em.emit(Op::Un(UnOp::Not, cm), Ty::I64);
            let cleared = em.bin(BinOp::And, base, inv);
            if set_mask != 0 {
                let sm = rot_mask(em, c, set_mask);
                em.bin(BinOp::Or, cleared, sm)
            } else {
                cleared
            }
        }
    };
    for (s, tag_val) in dyns {
        let phys = slot_phys(em, c, s);
        let k1 = em.konst(Ty::I64, 1);
        let sh = em.bin(BinOp::Shl, phys, k1);
        let placed = em.bin(BinOp::Shl, tag_val, sh);
        cur = em.bin(BinOp::Or, cur, placed);
    }
    em.cast(Cast::Trunc, cur, Ty::I16)
}

/// Materialise the current 64-bit `FIP` value (`Ty::I64`).
fn materialize_fip(em: &mut Emitter<'_>, c: &X87Cache) -> Value {
    match c.fip {
        X87Fip::Const(ip) => em.konst(Ty::I64, ip),
        X87Fip::Dyn(v) => v,
        X87Fip::Clean => em.emit(Op::GetX87Ctrl(X87Ctrl::Fip), Ty::I64),
    }
}

/// Materialise the current 16-bit `x87_mmx_mask` (`Ty::I16`):
/// low byte `[7:0]` = slots last written by MMX, high byte `[15:8]` = slots last written by x87.
fn materialize_mmx_mask(em: &mut Emitter<'_>, c: &mut X87Cache) -> Value {
    if c.mmx_all_zero {
        // `mmx_all_zero` is only set on `fninit`/`fnsave` (`base_top_known == Some(0)`).
        let hi = if let Some(bt) = known_top(em, c) {
            c.mmx_clear_mask.rotate_left(bt as u32)
        } else {
            c.mmx_clear_mask
        };
        return em.konst(Ty::I16, (hi as u64) << 8);
    }
    if c.mmx_clear_mask == 0xff {
        return em.konst(Ty::I16, 0xff00);
    }
    let base = match c.mmx_base {
        Some(v) => v,
        None => {
            let v = em.emit(Op::GetX87Ctrl(X87Ctrl::MmxMask), Ty::I16);
            c.mmx_base = Some(v);
            v
        }
    };
    if c.mmx_clear_mask == 0 {
        return base;
    }
    let base64 = em.cast(Cast::Zext, base, Ty::I64);
    let next = if let Some(bt) = known_top(em, c) {
        let rot = c.mmx_clear_mask.rotate_left(bt as u32);
        let keep = em.konst(Ty::I64, !(rot as u64) & 0xffff);
        let cleared = em.bin(BinOp::And, base64, keep);
        let set_hi = em.konst(Ty::I64, (rot as u64) << 8);
        em.bin(BinOp::Or, cleared, set_hi)
    } else {
        let bt = ensure_base_top_val(em, c);
        let m16 = em.konst(
            Ty::I64,
            (c.mmx_clear_mask as u64) | ((c.mmx_clear_mask as u64) << 8),
        );
        let sl = em.bin(BinOp::Shl, m16, bt);
        let k8 = em.konst(Ty::I64, 8);
        let rot = em.bin(BinOp::Lshr, sl, k8);
        let inv = em.emit(Op::Un(UnOp::Not, rot), Ty::I64);
        let cleared = em.bin(BinOp::And, base64, inv);
        let set_hi = em.bin(BinOp::Shl, rot, k8);
        em.bin(BinOp::Or, cleared, set_hi)
    };
    em.cast(Cast::Trunc, next, Ty::I16)
}

impl Tr {
    /// Capture dirty cached x87 state at checkpoint `cp` (before a faulting
    /// instruction), inserting any required pure materialisation IR right
    /// before `Op::GuestPc(ins.ip())` in `cp.cur` so it strictly dominates
    /// every access of `ins` and runs before any mutation inside `ins`.
    pub(super) fn x87_snapshot_at(
        &mut self,
        cp: &Checkpoint,
        ins_wrote_fsw: bool,
        ins_wrote_ftw: bool,
    ) -> Option<X87Snapshot> {
        let cp_x87 = cp.x87.as_ref()?;
        if !cp_x87.is_dirty() {
            return None;
        }
        let mut snap_cache = cp_x87.clone();
        let had_fsw = snap_cache.fsw_base.is_some();
        let had_ftw = snap_cache.ftw_base.is_some();
        let had_mmx = snap_cache.mmx_base.is_some();
        let extra = if cp.cur.0 == 0 {
            self.prologue - cp.prologue
        } else {
            0
        };
        let pos = cp.cur_len + extra;
        let mut em = Emitter::insert(&mut self.f, cp.cur, pos);
        let fsw = snap_cache
            .fsw_needs_flush()
            .then(|| materialize_fsw(&mut em, &mut snap_cache).0);
        let ftw = snap_cache
            .ftw_needs_flush()
            .then(|| materialize_ftw(&mut em, &mut snap_cache));
        let fip = snap_cache
            .fip_needs_flush()
            .then(|| materialize_fip(&mut em, &snap_cache));
        let mmx_mask = snap_cache
            .mmx_needs_flush()
            .then(|| materialize_mmx_mask(&mut em, &mut snap_cache));
        let mut st = Vec::new();
        // Pinned: the fault snapshot's `ExitState::x87` carries the slots.
        for s in 0..8usize {
            if snap_cache.st_dirty[s]
                && let Some(val) = snap_cache.st[s]
                && !em.f.x87_pinned()
            {
                let idx = slot_phys(&mut em, &mut snap_cache, s);
                st.push((idx, val));
            }
        }
        // Share freshly-inserted entry control reads with `self.x87` when `ins`
        // didn't write them, so later flushes reuse the same `ldrh`.
        if !had_fsw
            && !ins_wrote_fsw
            && self.x87.fsw_base.is_none()
            && let Some(v) = snap_cache.fsw_base
        {
            self.x87.fsw_base = Some(v);
            if self.x87.base_top_val.is_none() && self.x87.base_top_known.is_none() {
                self.x87.base_top_val = snap_cache.base_top_val;
            }
        }
        if !had_ftw
            && !ins_wrote_ftw
            && self.x87.ftw_base.is_none()
            && self.x87.ftw_all_const.is_none()
            && let Some(v) = snap_cache.ftw_base
        {
            self.x87.ftw_base = Some(v);
        }
        if !had_mmx
            && self.x87.mmx_base.is_none()
            && !self.x87.mmx_all_zero
            && let Some(v) = snap_cache.mmx_base
        {
            self.x87.mmx_base = Some(v);
        }
        let xs = X87Snapshot {
            fsw,
            ftw,
            st,
            fip,
            mmx_mask,
        };
        (!xs.is_empty()).then_some(xs)
    }

    /// Flush all dirty cached x87 state to `CpuState` while keeping the cached
    /// values warm and clean for subsequent instructions on the fallthrough path.
    pub(super) fn x87_flush_keep_clean(&mut self) {
        if !self.x87.is_dirty() {
            return;
        }
        // 1. Flush dirty ST slots using the current `base_top`.
        self.x87_flush_st_only();
        // 2. Flush dirty FTW tags using the current `base_top`.
        if self.x87.ftw_needs_flush() {
            let new_ftw = {
                let mut em = Emitter::append(&mut self.f, self.cur);
                materialize_ftw(&mut em, &mut self.x87)
            };
            self.push(Op::SetX87Ctrl(X87Ctrl::Ftw, new_ftw), Ty::Unit);
            self.x87.ftw_base = Some(new_ftw);
            self.x87.ftw_all_const = None;
            self.x87.ftw_dirty = false;
            self.x87.tag = [X87Tag::Clean; 8];
        }
        // 3. Flush dirty MMX mask using the current `base_top` (before FSW rotates TOP).
        if self.x87.mmx_needs_flush() {
            let new_mmx = {
                let mut em = Emitter::append(&mut self.f, self.cur);
                materialize_mmx_mask(&mut em, &mut self.x87)
            };
            self.push(Op::SetX87Ctrl(X87Ctrl::MmxMask, new_mmx), Ty::Unit);
            self.x87.mmx_base = Some(new_mmx);
            self.x87.mmx_clear_mask = 0;
            self.x87.mmx_all_zero = false;
            self.x87.mmx_dirty = false;
        }
        // 4. Flush dirty FIP.
        if self.x87.fip_needs_flush() {
            let new_fip = {
                let mut em = Emitter::append(&mut self.f, self.cur);
                materialize_fip(&mut em, &self.x87)
            };
            self.push(Op::SetX87Ctrl(X87Ctrl::Fip, new_fip), Ty::Unit);
            self.x87.fip = X87Fip::Clean;
        }
        // 5. Flush dirty FSW (and rotate cached ST slots if `top_delta != 0`).
        if self.x87.fsw_needs_flush() {
            let (new_fsw, new_top_val) = {
                let mut em = Emitter::append(&mut self.f, self.cur);
                materialize_fsw(&mut em, &mut self.x87)
            };
            let ctrl = if self.x87.fsw_overwrite_ie {
                X87Ctrl::Fsw
            } else {
                X87Ctrl::FswSticky
            };
            self.push(Op::SetX87Ctrl(ctrl, new_fsw), Ty::Unit);
            let d = self.x87.top_delta as usize;
            if d != 0 {
                let mut rotated = [None; 8];
                for (k, slot) in rotated.iter_mut().enumerate() {
                    *slot = self.x87.st[(k + d) & 7];
                }
                self.x87.st = rotated;
                if let Some(bt) = &mut self.x87.base_top_known {
                    *bt = (*bt + self.x87.top_delta) & 7;
                } else {
                    self.x87.base_top_val = new_top_val;
                }
                self.x87.top_delta = 0;
            }
            self.x87.fsw_base = Some(new_fsw);
            self.x87.fsw_clear_mask = 0;
            self.x87.fsw_set_mask = 0;
            self.x87.fsw_set_val = None;
            self.x87.fsw_cc = None;
            self.x87.fsw_cc_has_c1 = false;
            self.x87.fsw_overwrite_ie = false;
            self.x87.fsw_dirty = false;
        }
    }

    /// Fold any pending hardware `FPSR.IOC` into `X87Cache` + `CpuState.x87_fsw`
    /// and explicitly leave x87 FP mode so subsequent SSE / `FLDCW` / `FNSAVE`
    /// / `FXSAVE` / MMX ops see the exact `FSW.IE` bit without clobbering it.
    pub(super) fn x87_sync_ie(&mut self) {
        if !self.x87.fsw_ie_pending {
            return;
        }
        let ioc = self.push(Op::GetX87Ioc, Ty::I16);
        let ioc64 = self.cast(Cast::Zext, ioc, Ty::I64);
        self.x87_or_fsw_val(ioc64);
        self.x87.fsw_ie_pending = false;
        self.x87_flush_keep_clean();
        self.push(Op::X87LeaveFp, Ty::Unit);
    }

    /// Flush dirty x87 state, sync any pending `FSW.IE`, and drop all cached values.
    pub(super) fn x87_flush_and_sync_ie(&mut self) {
        self.x87_sync_ie();
        self.x87_flush_and_invalidate();
    }

    /// The dirty cached x87 state as a side exit's write-back payload. Its
    /// materialisation is pure IR appended to the current block (lowered on
    /// demand in the cold exit stub); memory reads it needed are kept in the
    /// cache so the fallthrough never re-reads them.
    #[inline(never)]
    pub(super) fn x87_exit_payload(&mut self) -> X87Snapshot {
        let mut c = self.x87.clone();
        let mut em = Emitter::append(&mut self.f, self.cur);
        let fsw = c
            .fsw_needs_flush()
            .then(|| materialize_fsw(&mut em, &mut c).0);
        let ftw = c
            .ftw_needs_flush()
            .then(|| materialize_ftw(&mut em, &mut c));
        let fip = c.fip_needs_flush().then(|| materialize_fip(&mut em, &c));
        let mmx_mask = c
            .mmx_needs_flush()
            .then(|| materialize_mmx_mask(&mut em, &mut c));
        let mut st = Vec::new();
        // Pinned: the exit's `ExitState::x87` carries the slots.
        for s in 0..8usize {
            if c.st_dirty[s]
                && let Some(val) = c.st[s]
                && !em.f.x87_pinned()
            {
                let idx = slot_phys(&mut em, &mut c, s);
                st.push((idx, val));
            }
        }
        if self.x87.fsw_base.is_none() {
            self.x87.fsw_base = c.fsw_base;
        }
        if self.x87.base_top_known.is_none() && self.x87.base_top_val.is_none() {
            self.x87.base_top_val = c.base_top_val;
        }
        if self.x87.ftw_base.is_none() && self.x87.ftw_all_const.is_none() {
            self.x87.ftw_base = c.ftw_base;
        }
        if self.x87.mmx_base.is_none() && !self.x87.mmx_all_zero {
            self.x87.mmx_base = c.mmx_base;
        }
        X87Snapshot {
            fsw,
            ftw,
            st,
            fip,
            mmx_mask,
        }
    }

    /// Regions that may become in-region loops (an exit back to `f.pc`) keep
    /// the old flush-before-branch form the loop lowering expects: turn every
    /// side-exit payload into stores at the end of its source block. Storing
    /// early is exact: the fallthrough cache stays dirty and every later
    /// flush writes the same or newer values (bases are pinned in the cache).
    #[inline(never)]
    pub(super) fn x87_finish_exits(&mut self) {
        if self.f.x87_exits.is_empty() {
            return;
        }
        let pc = self.f.pc;
        let looped = self.f.blocks.iter().any(|b| {
            matches!(b.term, Some(crate::ir::Term::Exit {
                kind: ExitKind::Direct { target, .. },
                ..
            }) if target == pc)
        });
        if !looped {
            return;
        }
        let exits = core::mem::take(&mut self.f.x87_exits);
        let srcs = core::mem::take(&mut self.x87_exit_srcs);
        for ((_, xs), src) in exits.into_iter().zip(srcs) {
            for (idx, v) in xs.st {
                self.f.push(src, Op::SetX87St { idx, v }, Ty::Unit);
            }
            if let Some(v) = xs.ftw {
                self.f.push(src, Op::SetX87Ctrl(X87Ctrl::Ftw, v), Ty::Unit);
            }
            if let Some(v) = xs.mmx_mask {
                self.f
                    .push(src, Op::SetX87Ctrl(X87Ctrl::MmxMask, v), Ty::Unit);
            }
            if let Some(v) = xs.fip {
                self.f.push(src, Op::SetX87Ctrl(X87Ctrl::Fip, v), Ty::Unit);
            }
            if let Some(v) = xs.fsw {
                self.f
                    .push(src, Op::SetX87Ctrl(X87Ctrl::FswSticky, v), Ty::Unit);
            }
        }
    }

    /// Before an internal CFG edge: in a loop candidate, write x87 state back
    /// and start the successor from memory; otherwise keep it cached.
    pub(super) fn x87_edge(&mut self) {
        if self.x87_loop {
            self.x87_flush_and_invalidate();
        }
    }

    /// One `I64` parameter of `merge` taking `vals[k]` on edge `k`.
    fn x87_merge_param(
        &mut self,
        merge: Block,
        vals: &[Value],
        edge_args: &mut [Vec<Value>],
    ) -> Value {
        let p = self.f.add_param(merge, Ty::I64);
        for (args, &v) in edge_args.iter_mut().zip(vals) {
            args.push(v);
        }
        p
    }

    /// The x87 cache at a CFG join: fields every edge agrees on stay cached,
    /// differing ones become `merge` parameters (computed at the end of each
    /// edge block `edges[k]`), so nothing is written back on the way. Only a
    /// differing `TOP` delta flushes each edge instead.
    #[inline(never)]
    pub(super) fn x87_merge(
        &mut self,
        merge: Block,
        edges: &[Block],
        caches: &mut [X87Cache],
        edge_args: &mut [Vec<Value>],
    ) -> X87Cache {
        let first = caches[0].clone();
        if caches[1..].iter().all(|c| *c == first) {
            return first;
        }
        if caches.iter().any(|c| c.top_delta != first.top_delta) {
            // Pinned homes need one `TOP` after the join.
            self.x87_pin_failed |= self.f.x87_pinned();
            let (cur, keep) = (self.cur, core::mem::take(&mut self.x87));
            for (c, &e) in caches.iter_mut().zip(edges) {
                self.cur = e;
                self.x87 = core::mem::take(c);
                self.x87_flush_keep_clean();
            }
            self.cur = cur;
            self.x87 = keep;
            return X87Cache::default();
        }
        let mut m = X87Cache {
            top_delta: first.top_delta,
            ..X87Cache::default()
        };
        if caches.iter().all(|c| c.fcw == first.fcw) {
            m.fcw = first.fcw;
        }
        // FSW without the pending `TOP` delta (`top_delta` is shared).
        let fsw_key = |c: &X87Cache| {
            (
                c.fsw_base,
                c.fsw_clear_mask,
                c.fsw_set_mask,
                c.fsw_set_val,
                c.fsw_cc,
                c.fsw_cc_has_c1,
                c.fsw_ie_pending,
                c.fsw_overwrite_ie,
                c.fsw_dirty,
            )
        };
        let fsw_eq = caches.iter().all(|c| fsw_key(c) == fsw_key(&first));
        // Only the condition bits differ (compare-and-branch arms): one `cc`
        // parameter; `cc: None` is `0` under the same clear mask.
        let cc_only = caches.iter().all(|c| {
            c.fsw_base == first.fsw_base
                && first.fsw_base.is_some()
                && c.fsw_clear_mask == first.fsw_clear_mask
                && c.fsw_set_mask == first.fsw_set_mask
                && c.fsw_set_val == first.fsw_set_val
                && c.fsw_ie_pending == first.fsw_ie_pending
                && c.fsw_overwrite_ie == first.fsw_overwrite_ie
        });
        if fsw_eq {
            m.fsw_base = first.fsw_base;
            m.fsw_clear_mask = first.fsw_clear_mask;
            m.fsw_set_mask = first.fsw_set_mask;
            m.fsw_set_val = first.fsw_set_val;
            m.fsw_cc = first.fsw_cc;
            m.fsw_cc_has_c1 = first.fsw_cc_has_c1;
            m.fsw_ie_pending = first.fsw_ie_pending;
            m.fsw_overwrite_ie = first.fsw_overwrite_ie;
            m.fsw_dirty = first.fsw_dirty;
        } else if cc_only {
            let mut vals = Vec::with_capacity(caches.len());
            for (c, &e) in caches.iter().zip(edges) {
                vals.push(match c.fsw_cc {
                    Some(v) => v,
                    None => {
                        let mut em = Emitter::append(&mut self.f, e);
                        em.konst(Ty::I64, 0)
                    }
                });
            }
            m.fsw_base = first.fsw_base;
            m.fsw_clear_mask = first.fsw_clear_mask;
            m.fsw_set_mask = first.fsw_set_mask;
            m.fsw_set_val = first.fsw_set_val;
            m.fsw_cc = Some(self.x87_merge_param(merge, &vals, edge_args));
            m.fsw_cc_has_c1 = caches.iter().any(|c| c.fsw_cc_has_c1);
            m.fsw_ie_pending = first.fsw_ie_pending;
            m.fsw_overwrite_ie = first.fsw_overwrite_ie;
            m.fsw_dirty = caches.iter().any(|c| c.fsw_dirty);
        } else {
            let mut vals = Vec::with_capacity(caches.len());
            for (c, &e) in caches.iter_mut().zip(edges) {
                let mut c2 = c.clone();
                c2.top_delta = 0;
                let mut em = Emitter::append(&mut self.f, e);
                let (mut v, _) = materialize_fsw(&mut em, &mut c2);
                if c2.fsw_ie_pending {
                    let ioc = em.emit(Op::GetX87Ioc, Ty::I16);
                    v = em.bin(BinOp::Or, v, ioc);
                }
                vals.push(em.cast(Cast::Zext, v, Ty::I64));
                c.fsw_base = c2.fsw_base;
                if c.base_top_val.is_none() {
                    c.base_top_val = c2.base_top_val;
                }
            }
            let p = self.x87_merge_param(merge, &vals, edge_args);
            let t = self.f.push(merge, Op::Cast(Cast::Trunc, p), Ty::I16);
            m.fsw_base = Some(t);
            m.fsw_dirty = caches.iter().any(|c| c.fsw_dirty || c.fsw_ie_pending);
            m.fsw_overwrite_ie = caches.iter().any(|c| c.fsw_overwrite_ie);
        }
        // `base_top`: shared, or one parameter (TOP of each edge's base FSW).
        let base_eq = caches.iter().all(|c| {
            c.base_top_known == first.base_top_known && c.base_top_val == first.base_top_val
        });
        if base_eq
            && (fsw_eq || cc_only || first.base_top_known.is_some() || first.base_top_val.is_some())
        {
            m.base_top_known = first.base_top_known;
            m.base_top_val = first.base_top_val;
        } else {
            let mut vals = Vec::with_capacity(caches.len());
            for (c, &e) in caches.iter_mut().zip(edges) {
                let mut em = Emitter::append(&mut self.f, e);
                vals.push(slot_phys(&mut em, c, 0));
            }
            m.base_top_val = Some(self.x87_merge_param(merge, &vals, edge_args));
        }
        // FTW: shared base with per-slot tag parameters, or the full
        // materialised word as a parameter.
        let base_key = |c: &X87Cache| (c.ftw_base, c.ftw_all_const, c.ftw_dirty);
        if m.base_top_known == first.base_top_known
            && caches.iter().all(|c| base_key(c) == base_key(&first))
        {
            m.ftw_base = first.ftw_base;
            m.ftw_all_const = first.ftw_all_const;
            m.ftw_dirty = first.ftw_dirty;
            for s in 0..8usize {
                if caches.iter().all(|c| c.tag[s] == first.tag[s]) {
                    m.tag[s] = first.tag[s];
                    continue;
                }
                let mut vals = Vec::with_capacity(caches.len());
                for (c, &e) in caches.iter_mut().zip(edges) {
                    let mut em = Emitter::append(&mut self.f, e);
                    vals.push(match c.tag[s] {
                        X87Tag::Valid => em.konst(Ty::I64, 0),
                        X87Tag::Empty => em.konst(Ty::I64, 3),
                        X87Tag::Dyn(v) => v,
                        X87Tag::Clean => {
                            // A local read: the shared `ftw_base` stays as it is.
                            let mut c2 = c.clone();
                            base_tag(&mut em, &mut c2, s)
                        }
                        X87Tag::Slot(k) => {
                            let mut c2 = c.clone();
                            base_tag(&mut em, &mut c2, k as usize)
                        }
                    });
                }
                m.tag[s] = X87Tag::Dyn(self.x87_merge_param(merge, &vals, edge_args));
            }
        } else {
            let mut vals = Vec::with_capacity(caches.len());
            for (c, &e) in caches.iter_mut().zip(edges) {
                let mut em = Emitter::append(&mut self.f, e);
                let v = if c.ftw_needs_flush() {
                    materialize_ftw(&mut em, c)
                } else if let Some(v) = c.ftw_base {
                    v
                } else {
                    let v = em.emit(Op::GetX87Ctrl(X87Ctrl::Ftw), Ty::I16);
                    c.ftw_base = Some(v);
                    v
                };
                vals.push(em.cast(Cast::Zext, v, Ty::I64));
            }
            let p = self.x87_merge_param(merge, &vals, edge_args);
            let t = self.f.push(merge, Op::Cast(Cast::Trunc, p), Ty::I16);
            m.ftw_base = Some(t);
            m.ftw_dirty = caches.iter().any(|c| c.ftw_needs_flush());
        }
        // Stack slots: shared, clean everywhere (left in memory), or a parameter.
        for s in 0..8usize {
            if caches
                .iter()
                .all(|c| c.st[s] == first.st[s] && c.st_dirty[s] == first.st_dirty[s])
            {
                m.st[s] = first.st[s];
                m.st_dirty[s] = first.st_dirty[s];
                continue;
            }
            if !caches.iter().any(|c| c.st_dirty[s]) {
                continue;
            }
            let mut vals = Vec::with_capacity(caches.len());
            for (c, &e) in caches.iter_mut().zip(edges) {
                let v = match c.st[s] {
                    Some(v) => v,
                    None if self.f.x87_pinned() => {
                        let p = self.x87_phys_in(c, s);
                        match c.home[p] {
                            Some(v) => v,
                            None => self.x87_home_entry(p),
                        }
                    }
                    None => {
                        let mut em = Emitter::append(&mut self.f, e);
                        let phys = slot_phys(&mut em, c, s);
                        em.emit(Op::GetX87St(phys), Ty::I64)
                    }
                };
                vals.push(v);
            }
            m.st[s] = Some(self.x87_merge_param(merge, &vals, edge_args));
            m.st_dirty[s] = true;
        }
        // Pinned homes: shared, or a parameter.
        for p in 0..8usize {
            if caches.iter().all(|c| c.home[p] == first.home[p]) {
                m.home[p] = first.home[p];
                continue;
            }
            let mut vals = Vec::with_capacity(caches.len());
            for c in caches.iter() {
                vals.push(match c.home[p] {
                    Some(v) => v,
                    None => self.x87_home_entry(p),
                });
            }
            m.home[p] = Some(self.x87_merge_param(merge, &vals, edge_args));
        }
        // FIP: shared, or a parameter.
        if caches.iter().all(|c| c.fip == first.fip) {
            m.fip = first.fip;
        } else {
            let mut vals = Vec::with_capacity(caches.len());
            for (c, &e) in caches.iter().zip(edges) {
                let mut em = Emitter::append(&mut self.f, e);
                vals.push(materialize_fip(&mut em, c));
            }
            m.fip = X87Fip::Dyn(self.x87_merge_param(merge, &vals, edge_args));
        }
        // MMX mask: shared, or a parameter.
        let mmx_key = |c: &X87Cache| (c.mmx_base, c.mmx_all_zero, c.mmx_clear_mask, c.mmx_dirty);
        if m.base_top_known == first.base_top_known
            && caches.iter().all(|c| mmx_key(c) == mmx_key(&first))
        {
            m.mmx_base = first.mmx_base;
            m.mmx_all_zero = first.mmx_all_zero;
            m.mmx_clear_mask = first.mmx_clear_mask;
            m.mmx_dirty = first.mmx_dirty;
        } else if caches.iter().any(|c| c.mmx_needs_flush()) {
            let mut vals = Vec::with_capacity(caches.len());
            for (c, &e) in caches.iter_mut().zip(edges) {
                let mut em = Emitter::append(&mut self.f, e);
                let v = materialize_mmx_mask(&mut em, c);
                vals.push(em.cast(Cast::Zext, v, Ty::I64));
            }
            let p = self.x87_merge_param(merge, &vals, edge_args);
            let t = self.f.push(merge, Op::Cast(Cast::Trunc, p), Ty::I16);
            m.mmx_base = Some(t);
            m.mmx_dirty = true;
        }
        m
    }

    /// After `test ah, imm` (`Some(imm)`) or `sahf` (`None`): remember the new
    /// flags when `AH` still holds the `fnstsw ax` of an x87 compare.
    pub(super) fn x87_note_flags(&mut self, test: Option<u8>) {
        self.x87_flags = match (self.x87_sw_ax, self.flags) {
            (Some((ax, a, b, sig)), Some(fl)) if self.regs[0] == Some(ax) => {
                (test.is_none_or(|imm| imm & !0x45 == 0)).then_some((
                    fl,
                    a,
                    b,
                    test.map_or(X87FlagSrc::Sahf, X87FlagSrc::Test),
                    sig,
                ))
            }
            _ => None,
        };
    }

    /// `cc` on flags from [`Tr::x87_note_flags`] or `fcomi`/`fucomi`, as one
    /// `X87CmpCond`: which of the four compare outcomes (gt, lt, eq, unordered:
    /// `AH` = C3·C2·C0 = `0x00`, `0x01`, `0x40`, `0x45`) make `cc` hold.
    pub(super) fn x87_fused_cond(&mut self, cc: Cc) -> Option<Value> {
        let (fl, a, b, src, signal) = self.x87_flags?;
        if self.flags != Some(fl) {
            return None;
        }
        let known = FlagSet(FlagSet::CF.0 | FlagSet::PF.0 | FlagSet::ZF.0);
        if src == X87FlagSrc::Sahf && cc.reads().minus(known).0 != 0 {
            // `sahf` also loads SF (B) and AF (TOP bit), and keeps OF.
            return None;
        }
        let mut set = 0u8;
        for (k, ah) in [0x00u8, 0x01, 0x40, 0x45].into_iter().enumerate() {
            // (CF, PF, ZF, SF, OF)
            let (cf, pf, zf, sf, of) = match src {
                X87FlagSrc::Test(imm) => {
                    let r = ah & imm;
                    (false, r.count_ones() % 2 == 0, r == 0, false, false)
                }
                X87FlagSrc::Sahf | X87FlagSrc::Fcomi => {
                    (ah & 1 != 0, ah & 4 != 0, ah & 0x40 != 0, false, false)
                }
            };
            let holds = match cc.positive() {
                (Cc::O, n) => of != n,
                (Cc::B, n) => cf != n,
                (Cc::E, n) => zf != n,
                (Cc::Be, n) => (cf || zf) != n,
                (Cc::S, n) => sf != n,
                (Cc::P, n) => pf != n,
                (Cc::L, n) => (sf != of) != n,
                (_, n) => (zf || sf != of) != n,
            };
            if holds {
                set |= 1 << k;
            }
        }
        (set != 0 && set != 0xf).then(|| {
            self.x87.fsw_ie_pending = true;
            self.push(Op::X87CmpCond { a, b, set, signal }, Ty::B1)
        })
    }

    /// Flush dirty x87 state and drop all cached values (before MMX / `FXSAVE` / `X87Assist`).
    pub(super) fn x87_flush_and_invalidate(&mut self) {
        self.x87_flush_keep_clean();
        // Pinned: the flush left `TOP` (in memory) at `base_top_known`.
        let top = self.x87.base_top_known;
        self.x87 = self.x87_fresh(top);
    }

    /// Drop cached x87 state without flushing (before `FXRSTOR` overwrites everything).
    pub(super) fn x87_invalidate(&mut self) {
        self.x87 = self.x87_fresh(None);
    }

    /// An empty cache keeping what outlives a flush in a pinned region: the
    /// homes and `TOP` (`top`, when known).
    pub(super) fn x87_fresh(&self, top: Option<u8>) -> X87Cache {
        if !self.f.x87_pinned() {
            return X87Cache::default();
        }
        X87Cache {
            base_top_known: top,
            home: self.x87.home,
            ..X87Cache::default()
        }
    }

    /// Flush only dirty `st` slots (before `fninit` resets `base_top` to 0).
    fn x87_flush_st_only(&mut self) {
        for s in 0..8usize {
            if self.x87.st_dirty[s]
                && let Some(val) = self.x87.st[s]
            {
                if self.f.x87_pinned() {
                    let p = self.x87_phys(s);
                    self.x87.home[p] = Some(val);
                } else {
                    let idx = self.x87_slot_phys(s);
                    self.push(Op::SetX87St { idx, v: val }, Ty::Unit);
                }
                self.x87.st_dirty[s] = false;
            }
        }
    }

    /// Pinned: the physical slot of `base_top`-relative slot `s` in `c`
    /// (a dynamic `TOP` voids the build: [`Tr::x87_pin_failed`]).
    fn x87_phys_in(&mut self, c: &X87Cache, s: usize) -> usize {
        match c.base_top_known {
            Some(bt) => {
                self.f.x87_guard = true;
                (bt as usize + s) & 7
            }
            None => {
                self.x87_pin_failed = true;
                s & 7
            }
        }
    }

    /// [`Tr::x87_phys_in`] on the current cache.
    fn x87_phys(&mut self, s: usize) -> usize {
        let c = core::mem::take(&mut self.x87);
        let p = self.x87_phys_in(&c, s);
        self.x87 = c;
        p
    }

    /// Pinned: physical slot `p` at region entry (an entry read in block 0).
    pub(super) fn x87_home_entry(&mut self, p: usize) -> Value {
        if let Some(v) = self.x87_entry_home[p] {
            return v;
        }
        let v = self.entry(Op::GetX87Home(p as u8), Ty::I64);
        self.x87_entry_home[p] = Some(v);
        v
    }

    /// Physical slot `p` (`I64` bits): its home value when pinned, else a
    /// `CpuState.x87_st[p]` load. Flush the cache first.
    pub(super) fn x87_st_read_phys(&mut self, p: usize) -> Value {
        if self.f.x87_pinned() {
            return match self.x87.home[p] {
                Some(v) => v,
                None => self.x87_home_entry(p),
            };
        }
        let k = self.konst(Ty::I64, p as u64);
        self.push(Op::GetX87St(k), Ty::I64)
    }

    /// Write physical slot `p` (its home when pinned, else `CpuState`).
    /// Flush or invalidate the cache first.
    pub(super) fn x87_st_write_phys(&mut self, p: usize, v: Value) {
        if self.f.x87_pinned() {
            self.x87.home[p] = Some(v);
            return;
        }
        let idx = self.konst(Ty::I64, p as u64);
        self.push(Op::SetX87St { idx, v }, Ty::Unit);
    }

    /// `ST(k)` with `top` = `(fsw >> 11) & 7` read from a flushed `CpuState`:
    /// in a pinned region `TOP` is the known constant instead.
    pub(super) fn x87_st_read_top_rel(&mut self, top: Value, k: u64) -> Value {
        if self.f.x87_pinned() {
            let p = self.x87_phys((k & 7) as usize);
            return self.x87_st_read_phys(p);
        }
        let pk = if k == 0 {
            top
        } else {
            let kk = self.konst(Ty::I64, k);
            let k7 = self.konst(Ty::I64, 7);
            let s = self.bin(BinOp::Add, top, kk);
            self.bin(BinOp::And, s, k7)
        };
        self.push(Op::GetX87St(pk), Ty::I64)
    }

    /// The homes an exit or fault snapshot with cache `c` (default: the
    /// current one) writes: dirty slots over `home`; entry values as `None`.
    pub(super) fn x87_exit_homes(&mut self, c: Option<&X87Cache>) -> [Option<Value>; 8] {
        if !self.f.x87_pinned() {
            return [None; 8];
        }
        let c = c.unwrap_or(&self.x87).clone();
        let mut out = c.home;
        for s in 0..8usize {
            if c.st_dirty[s]
                && let Some(v) = c.st[s]
            {
                let p = self.x87_phys_in(&c, s);
                out[p] = Some(v);
            }
        }
        for (p, h) in out.iter_mut().enumerate() {
            if h.is_some() && *h == self.x87_entry_home[p] {
                *h = None;
            }
        }
        out
    }

    /// Handle `FCMOV*` (dispatched from [`Tr::conditional`] because `iced-x86`
    /// reports an x86 condition code for them).
    pub(super) fn x87_fcmov(&mut self, i: &Instruction, cc: Cc) -> Result<Flow, Error> {
        let src_rel = if i.op_count() >= 2 {
            Self::st_index(i, i.op1_register())?
        } else {
            Self::st_index(i, i.op0_register())?
        };
        let cond = self.cond(cc);
        let s0 = self.x87_slot(0);
        let si = self.x87_slot(src_rel);
        let old0 = self.x87_get_slot(s0);
        let srci = self.x87_get_slot(si);
        let new0 = self.push(Op::Select(cond, srci, old0), Ty::I64);
        self.x87_set_slot(s0, new0);
        // Copy tag from ST(i) to ST(0) when moved.
        if s0 != si {
            let t0 = self.x87_resolved_tag_const(s0);
            let ti = self.x87_resolved_tag_const(si);
            let same_known = matches!((t0, ti), (Some(a), Some(b)) if a == b);
            if !same_known {
                let v0 = self.x87_get_tag_value(s0);
                let vi = self.x87_get_tag_value(si);
                let nt = self.push(Op::Select(cond, vi, v0), Ty::I64);
                self.x87.tag[s0] = X87Tag::Dyn(nt);
            }
        }
        self.x87_clear_c1();
        self.x87_set_fip(i.ip());
        Ok(Flow::Next)
    }

    /// Translate an x87 FPU instruction; returns `Ok(None)` if `m` is not x87.
    pub(super) fn try_x87(&mut self, i: &Instruction, m: M) -> Result<Option<Flow>, Error> {
        let flow = match m {
            M::Wait => Flow::Next,
            M::Fnop => {
                self.x87_set_fip(i.ip());
                Flow::Next
            }
            M::Fnstcw | M::Fstcw => {
                let a = self.addr(i)?;
                let fcw = self.x87_get_fcw();
                self.store(a, fcw);
                Flow::Next
            }
            M::Fldcw => {
                let a = self.addr(i)?;
                let v = self.load(a, Ty::I16);
                self.push(Op::SetX87Ctrl(X87Ctrl::Fcw, v), Ty::Unit);
                self.x87.fcw = Some(v);
                Flow::Next
            }
            M::Fnstsw | M::Fstsw => {
                let mut fsw = {
                    let mut em = Emitter::append(&mut self.f, self.cur);
                    materialize_fsw(&mut em, &mut self.x87).0
                };
                if self.x87.fsw_ie_pending {
                    let ioc = self.push(Op::GetX87Ioc, Ty::I16);
                    fsw = self.bin(BinOp::Or, fsw, ioc);
                } else {
                    // Ensures lazy x87 FP mode flushes pending `FPSR.IOC` before reading `X87_FSW`.
                    self.push(Op::X87LeaveFp, Ty::Unit);
                }
                match i.op0_kind() {
                    OpKind::Register => {
                        self.write_reg(i, i.op0_register(), fsw)?;
                        self.x87_sw_ax = None;
                        if let Some((bits, a, b, sig)) = self.x87_cmp_bits
                            && self.x87.fsw_cc == Some(bits)
                            && !self.x87.fsw_cc_has_c1
                            && let Some(ax) = self.regs[0]
                        {
                            self.x87_sw_ax = Some((ax, a, b, sig));
                        }
                    }
                    OpKind::Memory => {
                        let a = self.addr(i)?;
                        self.store(a, fsw);
                    }
                    _ => return Err(unsupported(i, "fnstsw operand")),
                }
                Flow::Next
            }
            M::Fninit | M::Finit => {
                // Flush dirty ST values before resetting `base_top` to 0.
                self.x87_flush_st_only();
                self.x87.fsw_ie_pending = false;
                let fcw = self.konst(Ty::I16, X87_FCW_DEFAULT as u64);
                let fsw = self.konst(Ty::I16, 0);
                self.push(Op::SetX87Ctrl(X87Ctrl::Fcw, fcw), Ty::Unit);
                self.x87 = X87Cache {
                    fcw: Some(fcw),
                    fsw_base: Some(fsw),
                    base_top_known: Some(0),
                    fsw_dirty: true,
                    fsw_overwrite_ie: true,
                    ftw_all_const: Some(X87_FTW_EMPTY),
                    fip: X87Fip::Const(0),
                    mmx_all_zero: true,
                    ..self.x87_fresh(None)
                };
                Flow::Next
            }
            M::Fnclex | M::Fclex => {
                if self.x87.fsw_ie_pending {
                    self.push(Op::X87LeaveFp, Ty::Unit);
                    self.x87.fsw_ie_pending = false;
                }
                // Clear exception flags (bits 0..=7) and B (bit 15); keep TOP and C0..C3.
                self.x87.fsw_clear_mask |= 0x80ff;
                self.x87.fsw_set_mask &= !0x80ff;
                self.x87.fsw_set_val = None;
                self.x87.fsw_overwrite_ie = true;
                self.x87.fsw_dirty = true;
                Flow::Next
            }
            M::Fnstenv | M::Fstenv => {
                self.x87_fnstenv(i)?;
                Flow::Next
            }
            M::Fldenv => {
                self.x87_fldenv(i)?;
                if self.f.x87_pinned() {
                    // `TOP` now comes from memory: pinned code needs it known,
                    // so the next region starts with it.
                    self.exit(ExitKind::Direct {
                        target: i.next_ip(),
                        backedge: false,
                    });
                    Flow::End
                } else {
                    Flow::Next
                }
            }
            M::Fnsave | M::Fsave => {
                self.x87_fnsave(i)?;
                Flow::Next
            }
            M::Frstor => return self.x87_frstor(i).map(Some),
            // Constants
            M::Fldz => {
                let v = self.konst(Ty::I64, 0.0f64.to_bits());
                self.x87_push(v);
                self.x87_set_fip(i.ip());
                Flow::Next
            }
            M::Fld1 => {
                let v = self.konst(Ty::I64, 1.0f64.to_bits());
                self.x87_push(v);
                self.x87_set_fip(i.ip());
                Flow::Next
            }
            M::Fldpi => {
                let v = self.konst(Ty::I64, core::f64::consts::PI.to_bits());
                self.x87_push(v);
                self.x87_set_fip(i.ip());
                Flow::Next
            }
            M::Fldl2t => {
                let v = self.konst(Ty::I64, core::f64::consts::LOG2_10.to_bits());
                self.x87_push(v);
                self.x87_set_fip(i.ip());
                Flow::Next
            }
            M::Fldl2e => {
                let v = self.konst(Ty::I64, core::f64::consts::LOG2_E.to_bits());
                self.x87_push(v);
                self.x87_set_fip(i.ip());
                Flow::Next
            }
            M::Fldlg2 => {
                let v = self.konst(Ty::I64, core::f64::consts::LOG10_2.to_bits());
                self.x87_push(v);
                self.x87_set_fip(i.ip());
                Flow::Next
            }
            M::Fldln2 => {
                let v = self.konst(Ty::I64, core::f64::consts::LN_2.to_bits());
                self.x87_push(v);
                self.x87_set_fip(i.ip());
                Flow::Next
            }
            // Stack manipulation
            M::Fxch => {
                let rel = match i.op_count() {
                    0 => 1,
                    1 => Self::st_index(i, i.op0_register())?,
                    _ => Self::st_index(i, i.op1_register())?,
                };
                let s0 = self.x87_slot(0);
                let si = self.x87_slot(rel);
                let c0 = self.x87_resolved_tag_const(s0);
                let ci = self.x87_resolved_tag_const(si);
                let known_both_valid = matches!((c0, ci), (Some(a), Some(b)) if a != 3 && b != 3);
                if known_both_valid {
                    if rel != 0 {
                        let v0 = self.x87_get_slot(s0);
                        let vi = self.x87_get_slot(si);
                        self.x87_set_slot(s0, vi);
                        self.x87_set_slot(si, v0);
                        let t0 = self.x87_resolved_tag(s0);
                        let ti = self.x87_resolved_tag(si);
                        self.x87_set_tag(s0, ti);
                        self.x87_set_tag(si, t0);
                    }
                } else {
                    // Intel SDM: if either operand is empty (#IS stack underflow),
                    // replace empty operand(s) with QNaN indefinite, mark both valid,
                    // and set FSW.IE | FSW.SF (0x0041) with C1 = 0.
                    // Keep statically non-empty operands unwrapped so exact `x87_int64`
                    // tracking (`fild qword; fxch; fistp qword`) and `X87Tag::Valid` survive.
                    let qnan = self.konst(Ty::I64, 0xfff8_0000_0000_0000);
                    let k0 = self.konst(Ty::I64, 0);
                    let k3 = self.konst(Ty::I64, 3);
                    let k_is = self.konst(Ty::I64, 0x0041);
                    let v0 = self.x87_get_slot(s0);
                    let t0_orig = self.x87_resolved_tag(s0);
                    let (eff_v0, new_tag0, dyn_empty0) = match c0 {
                        Some(a) if a != 3 => (v0, t0_orig, None),
                        Some(_) => (qnan, X87Tag::Valid, None),
                        None => {
                            let t0_val = self.x87_get_tag_value(s0);
                            let empty0 = self.push(Op::Icmp(IntCc::Eq, t0_val, k3), Ty::B1);
                            let eff = self.push(Op::Select(empty0, qnan, v0), Ty::I64);
                            let nt = self.push(Op::Select(empty0, k0, t0_val), Ty::I64);
                            (eff, X87Tag::Dyn(nt), Some(empty0))
                        }
                    };
                    if rel == 0 {
                        self.x87_set_slot(s0, eff_v0);
                        self.x87_set_tag(s0, new_tag0);
                        if matches!(c0, Some(3)) {
                            self.x87_or_fsw_const(0x0041);
                        } else if let Some(empty0) = dyn_empty0 {
                            let fsw_add = self.push(Op::Select(empty0, k_is, k0), Ty::I64);
                            self.x87_or_fsw_val(fsw_add);
                        }
                    } else {
                        let vi = self.x87_get_slot(si);
                        let ti_orig = self.x87_resolved_tag(si);
                        let (eff_vi, new_tagi, dyn_emptyi) = match ci {
                            Some(b) if b != 3 => (vi, ti_orig, None),
                            Some(_) => (qnan, X87Tag::Valid, None),
                            None => {
                                let ti_val = self.x87_get_tag_value(si);
                                let emptyi = self.push(Op::Icmp(IntCc::Eq, ti_val, k3), Ty::B1);
                                let eff = self.push(Op::Select(emptyi, qnan, vi), Ty::I64);
                                let nt = self.push(Op::Select(emptyi, k0, ti_val), Ty::I64);
                                (eff, X87Tag::Dyn(nt), Some(emptyi))
                            }
                        };
                        self.x87_set_slot(s0, eff_vi);
                        self.x87_set_slot(si, eff_v0);
                        self.x87_set_tag(s0, new_tagi);
                        self.x87_set_tag(si, new_tag0);
                        if matches!(c0, Some(3)) || matches!(ci, Some(3)) {
                            self.x87_or_fsw_const(0x0041);
                        } else {
                            match (dyn_empty0, dyn_emptyi) {
                                (Some(e0), Some(ei)) => {
                                    let fsw_i = self.push(Op::Select(ei, k_is, k0), Ty::I64);
                                    let fsw_add = self.push(Op::Select(e0, k_is, fsw_i), Ty::I64);
                                    self.x87_or_fsw_val(fsw_add);
                                }
                                (Some(e), None) | (None, Some(e)) => {
                                    let fsw_add = self.push(Op::Select(e, k_is, k0), Ty::I64);
                                    self.x87_or_fsw_val(fsw_add);
                                }
                                (None, None) => {}
                            }
                        }
                    }
                }
                self.x87_clear_c1();
                self.x87_set_fip(i.ip());
                Flow::Next
            }
            M::Ffree | M::Ffreep => {
                let rel = Self::st_index(i, i.op0_register())?;
                let s = self.x87_slot(rel);
                self.x87.tag[s] = X87Tag::Empty;
                if m == M::Ffreep {
                    self.x87_pop();
                }
                self.x87_set_fip(i.ip());
                Flow::Next
            }
            M::Fdecstp => {
                self.x87.top_delta = (self.x87.top_delta + 7) & 7;
                self.x87_clear_c1();
                self.x87_set_fip(i.ip());
                Flow::Next
            }
            M::Fincstp => {
                self.x87.top_delta = (self.x87.top_delta + 1) & 7;
                self.x87_clear_c1();
                self.x87_set_fip(i.ip());
                Flow::Next
            }
            // Loads & stores
            M::Fld => return self.x87_fld(i).map(Some),
            M::Fst | M::Fstp => {
                self.x87_fst(i, m == M::Fstp)?;
                Flow::Next
            }
            M::Fbld => return self.x87_fbld(i).map(Some),
            M::Fbstp => {
                self.x87_fbstp(i)?;
                Flow::Next
            }
            M::Fild => {
                let (v, exact) = self.x87_load_int(i)?;
                if i.memory_size() == MemorySize::Int64 {
                    self.x87_int64.push((v, exact));
                }
                self.x87_push(v);
                self.x87_set_fip(i.ip());
                Flow::Next
            }
            M::Fist | M::Fistp | M::Fisttp => {
                self.x87_fist(i, m != M::Fist, m == M::Fisttp)?;
                Flow::Next
            }
            // Arithmetic
            M::Fadd | M::Faddp | M::Fiadd => {
                self.x87_arith(i, FOp::Add, false, m == M::Faddp, m == M::Fiadd)?;
                Flow::Next
            }
            M::Fsub | M::Fsubp | M::Fisub => {
                self.x87_arith(i, FOp::Sub, false, m == M::Fsubp, m == M::Fisub)?;
                Flow::Next
            }
            M::Fsubr | M::Fsubrp | M::Fisubr => {
                self.x87_arith(i, FOp::Sub, true, m == M::Fsubrp, m == M::Fisubr)?;
                Flow::Next
            }
            M::Fmul | M::Fmulp | M::Fimul => {
                self.x87_arith(i, FOp::Mul, false, m == M::Fmulp, m == M::Fimul)?;
                Flow::Next
            }
            M::Fdiv | M::Fdivp | M::Fidiv => {
                self.x87_arith(i, FOp::Div, false, m == M::Fdivp, m == M::Fidiv)?;
                Flow::Next
            }
            M::Fdivr | M::Fdivrp | M::Fidivr => {
                self.x87_arith(i, FOp::Div, true, m == M::Fdivrp, m == M::Fidivr)?;
                Flow::Next
            }
            M::Fchs => {
                let s0 = self.x87_slot(0);
                let v = self.x87_get_slot(s0);
                let r = self.push(
                    Op::X87Un {
                        op: X87UnOp::Neg,
                        a: v,
                    },
                    Ty::I64,
                );
                self.x87_set_slot(s0, r);
                self.x87_clear_c1();
                self.x87_set_fip(i.ip());
                Flow::Next
            }
            M::Fabs => {
                let s0 = self.x87_slot(0);
                let v = self.x87_get_slot(s0);
                let r = self.push(
                    Op::X87Un {
                        op: X87UnOp::Abs,
                        a: v,
                    },
                    Ty::I64,
                );
                self.x87_set_slot(s0, r);
                self.x87_clear_c1();
                self.x87_set_fip(i.ip());
                Flow::Next
            }
            M::Fsqrt | M::Frndint => {
                let s0 = self.x87_slot(0);
                let v = self.x87_get_slot(s0);
                let op = if m == M::Fsqrt {
                    X87UnOp::Sqrt
                } else {
                    X87UnOp::RndInt
                };
                let r = self.push(Op::X87Un { op, a: v }, Ty::I64);
                self.x87.fsw_ie_pending = true;
                self.x87_set_slot(s0, r);
                self.x87_clear_c1();
                self.x87_set_fip(i.ip());
                Flow::Next
            }
            // Compares & tests
            M::Fcom
            | M::Fcomp
            | M::Fcompp
            | M::Fucom
            | M::Fucomp
            | M::Fucompp
            | M::Ficom
            | M::Ficomp => {
                let pops = match m {
                    M::Fcompp | M::Fucompp => 2,
                    M::Fcomp | M::Fucomp | M::Ficomp => 1,
                    _ => 0,
                };
                let is_int = matches!(m, M::Ficom | M::Ficomp);
                let signal = !matches!(m, M::Fucom | M::Fucomp | M::Fucompp);
                self.x87_fcom(i, pops, is_int, signal)?;
                Flow::Next
            }
            M::Fcomi | M::Fcomip | M::Fucomi | M::Fucomip => {
                let pop = matches!(m, M::Fcomip | M::Fucomip);
                let signal = matches!(m, M::Fcomi | M::Fcomip);
                self.x87_fcomi(i, pop, signal)?;
                Flow::Next
            }
            M::Ftst => {
                let s0 = self.x87_slot(0);
                let a = self.x87_get_slot(s0);
                let zero = self.konst(Ty::I64, 0);
                let cc = self.push(
                    Op::X87Cmp {
                        a,
                        b: zero,
                        signal: true,
                    },
                    Ty::I64,
                );
                self.x87.fsw_ie_pending = true;
                self.x87_write_cmp_fsw(cc);
                self.x87_cmp_bits = self.x87.fsw_cc.map(|bits| (bits, a, zero, true));
                self.x87_set_fip(i.ip());
                Flow::Next
            }
            M::Fxam => {
                self.x87_fxam();
                self.x87_set_fip(i.ip());
                Flow::Next
            }
            M::Fcmovb => self.x87_fcmov(i, Cc::B)?,
            M::Fcmove => self.x87_fcmov(i, Cc::E)?,
            M::Fcmovbe => self.x87_fcmov(i, Cc::Be)?,
            M::Fcmovu => self.x87_fcmov(i, Cc::P)?,
            M::Fcmovnb => self.x87_fcmov(i, Cc::Ae)?,
            M::Fcmovne => self.x87_fcmov(i, Cc::Ne)?,
            M::Fcmovnbe => self.x87_fcmov(i, Cc::A)?,
            M::Fcmovnu => self.x87_fcmov(i, Cc::Np)?,
            // Transcendentals & scaling (via `Reason::X87Assist`)
            M::Fsin => self.x87_assist(i, assist_op::FSIN, None, None),
            M::Fcos => self.x87_assist(i, assist_op::FCOS, None, None),
            M::Fsincos => self.x87_assist(i, assist_op::FSINCOS, None, None),
            M::Fptan => self.x87_assist(i, assist_op::FPTAN, None, None),
            M::Fpatan => self.x87_assist(i, assist_op::FPATAN, None, None),
            M::F2xm1 => self.x87_assist(i, assist_op::F2XM1, None, None),
            M::Fyl2x => self.x87_assist(i, assist_op::FYL2X, None, None),
            M::Fyl2xp1 => self.x87_assist(i, assist_op::FYL2XP1, None, None),
            M::Fprem => {
                self.x87_fprem(i);
                Flow::Next
            }
            M::Fprem1 => self.x87_assist(i, assist_op::FPREM1, None, None),
            M::Fscale => self.x87_assist(i, assist_op::FSCALE, None, None),
            M::Fxtract => self.x87_assist(i, assist_op::FXTRACT, None, None),
            _ => return Ok(None),
        };
        Ok(Some(flow))
    }

    // ---- Cache & register helpers ----

    fn st_index(i: &Instruction, r: Register) -> Result<u8, Error> {
        Ok(match r {
            Register::ST0 => 0,
            Register::ST1 => 1,
            Register::ST2 => 2,
            Register::ST3 => 3,
            Register::ST4 => 4,
            Register::ST5 => 5,
            Register::ST6 => 6,
            Register::ST7 => 7,
            _ => return Err(unsupported(i, "non-ST register")),
        })
    }

    fn x87_slot(&self, rel: u8) -> usize {
        ((self.x87.top_delta + rel) & 7) as usize
    }

    fn x87_slot_phys(&mut self, s: usize) -> Value {
        let mut em = Emitter::append(&mut self.f, self.cur);
        slot_phys(&mut em, &mut self.x87, s)
    }

    fn x87_get_fcw(&mut self) -> Value {
        if let Some(v) = self.x87.fcw {
            return v;
        }
        let v = self.push(Op::GetX87Ctrl(X87Ctrl::Fcw), Ty::I16);
        self.x87.fcw = Some(v);
        v
    }

    fn x87_get_slot(&mut self, s: usize) -> Value {
        if let Some(v) = self.x87.st[s] {
            return v;
        }
        let v = if self.f.x87_pinned() {
            let p = self.x87_phys(s);
            self.x87_st_read_phys(p)
        } else {
            let phys = self.x87_slot_phys(s);
            self.push(Op::GetX87St(phys), Ty::I64)
        };
        self.x87.st[s] = Some(v);
        v
    }

    fn x87_set_slot(&mut self, s: usize, v: Value) {
        self.x87.st[s] = Some(v);
        self.x87.st_dirty[s] = true;
        self.x87.mmx_clear_mask |= 1u8 << s;
    }

    fn x87_set_fip(&mut self, ip: u64) {
        self.x87.fip = X87Fip::Const(ip);
    }

    fn x87_or_fsw_const(&mut self, bits: u16) {
        self.x87.fsw_clear_mask &= !bits;
        self.x87.fsw_set_mask |= bits;
        self.x87.fsw_dirty = true;
    }

    fn x87_or_fsw_val(&mut self, bits: Value) {
        self.x87.fsw_set_val = Some(match self.x87.fsw_set_val {
            None => bits,
            Some(prev) => self.bin(BinOp::Or, prev, bits),
        });
        self.x87.fsw_dirty = true;
    }

    fn x87_clear_c1(&mut self) {
        self.x87.fsw_clear_mask |= 0x0200;
        if self.x87.fsw_cc_has_c1 {
            if let Some(cc) = self.x87.fsw_cc {
                let keep = self.konst(Ty::I64, !0x0200u64 & 0xffff);
                self.x87.fsw_cc = Some(self.bin(BinOp::And, cc, keep));
            }
            self.x87.fsw_cc_has_c1 = false;
        }
        self.x87.fsw_dirty = true;
    }

    fn x87_resolved_tag_const(&self, s: usize) -> Option<u64> {
        match self.x87.tag[s] {
            X87Tag::Valid => Some(0),
            X87Tag::Empty => Some(3),
            X87Tag::Dyn(_) => None,
            X87Tag::Clean => self
                .x87
                .ftw_all_const
                .map(|all| ((all >> (2 * s)) & 3) as u64),
            X87Tag::Slot(k) => self
                .x87
                .ftw_all_const
                .map(|all| ((all >> (2 * k)) & 3) as u64),
        }
    }

    fn x87_get_tag_value(&mut self, s: usize) -> Value {
        if let Some(k) = self.x87_resolved_tag_const(s) {
            return self.konst(Ty::I64, k);
        }
        let k = match self.x87.tag[s] {
            X87Tag::Dyn(v) => return v,
            X87Tag::Slot(k) => k as usize,
            _ => s,
        };
        let mut em = Emitter::append(&mut self.f, self.cur);
        base_tag(&mut em, &mut self.x87, k)
    }

    fn x87_resolved_tag(&mut self, s: usize) -> X87Tag {
        match self.x87.tag[s] {
            X87Tag::Valid => X87Tag::Valid,
            X87Tag::Empty => X87Tag::Empty,
            X87Tag::Dyn(v) => X87Tag::Dyn(v),
            t @ (X87Tag::Clean | X87Tag::Slot(_)) => {
                if let Some(k) = self.x87_resolved_tag_const(s) {
                    match k {
                        0 => X87Tag::Valid,
                        3 => X87Tag::Empty,
                        _ => X87Tag::Dyn(self.konst(Ty::I64, k)),
                    }
                } else if let X87Tag::Slot(k) = t {
                    X87Tag::Slot(k)
                } else {
                    X87Tag::Slot(s as u8)
                }
            }
        }
    }

    /// Give slot `s` tag `t` (a `Slot` naming `s` itself is `Clean`).
    fn x87_set_tag(&mut self, s: usize, t: X87Tag) {
        self.x87.tag[s] = match t {
            X87Tag::Slot(k) => X87Tag::slot(k as usize, s),
            t => t,
        };
    }

    fn x87_push(&mut self, val64: Value) {
        self.x87.top_delta = (self.x87.top_delta + 7) & 7;
        self.x87_clear_c1();
        let s = self.x87.top_delta as usize;
        self.x87_set_slot(s, val64);
        self.x87.tag[s] = X87Tag::Valid;
    }

    fn x87_pop(&mut self) {
        let s = self.x87.top_delta as usize;
        self.x87.tag[s] = X87Tag::Empty;
        self.x87.top_delta = (self.x87.top_delta + 1) & 7;
        self.x87.fsw_dirty = true;
    }

    fn x87_assist(
        &mut self,
        i: &Instruction,
        op: u16,
        arg1: Option<Value>,
        arg2: Option<Value>,
    ) -> Flow {
        self.x87_set_fip(i.ip());
        self.x87_flush_and_invalidate();
        let a1 = arg1.unwrap_or_else(|| self.konst(Ty::I64, 0));
        let a2 = arg2.unwrap_or_else(|| self.konst(Ty::I64, 0));
        self.push(
            Op::SetX87Assist {
                op,
                arg1: a1,
                arg2: a2,
            },
            Ty::Unit,
        );
        self.exit(ExitKind::Trap {
            kind: TrapKind::X87Assist,
            pc: i.next_ip(),
        });
        Flow::End
    }

    /// `FPREM` inline for the common case, in integer arithmetic so it raises
    /// no FP exception and doesn't depend on `FPCR`; `fmod` in the MSVC CRT and
    /// glibc is a loop around it.
    ///
    /// With `x = ST(0)`, `y = ST(1)`, exponents `ex`, `ey` and 53-bit
    /// significands `mx`, `my`, the fast path takes `53 <= ey <= 0x7f3` and
    /// `d = ex - ey <= 11`. Then `y` is normal, `x` is finite (`ex <= 0x7fe`),
    /// `mx << d` fits 64 bits, and a nonzero remainder has a normal result
    /// (its exponent is at least `ey - 52`). `d < 0` means `|x| < |y|`, zeros
    /// and subnormals included: the result is `x`, quotient 0. Everything else
    /// (NaN, infinity, `y == 0`, tiny or huge `y`, larger quotients and the
    /// partial reduction with `C2 = 1`) side-exits to [`crate::x87::assist`],
    /// which computes the same function.
    fn x87_fprem(&mut self, i: &Instruction) {
        let i64 = Ty::I64;
        // Both paths complete the instruction: `FIP` first.
        self.x87_set_fip(i.ip());
        let s0 = self.x87_slot(0);
        let s1 = self.x87_slot(1);
        let x = self.x87_get_slot(s0);
        let y = self.x87_get_slot(s1);
        let k0 = self.konst(i64, 0);
        let k12 = self.konst(i64, 12);
        let k52 = self.konst(i64, 52);
        let k63 = self.konst(i64, 63);
        let kexp = self.konst(i64, 0x7ff);
        let ex = self.bin(BinOp::Lshr, x, k52);
        let ex = self.bin(BinOp::And, ex, kexp);
        let ey = self.bin(BinOp::Lshr, y, k52);
        let ey = self.bin(BinOp::And, ey, kexp);
        let d = self.bin(BinOp::Sub, ex, ey);

        // Slow iff bit 63 of the union is set: `ey - 53 < 0`, bit 11 of
        // `ey + 12` (`ey > 0x7f3`), or `d - 12 >= 0`.
        let k53 = self.konst(i64, 53);
        let lo = self.bin(BinOp::Sub, ey, k53);
        let hi = self.bin(BinOp::Add, ey, k12);
        let hi = self.bin(BinOp::Shl, hi, k52);
        let fits = self.bin(BinOp::Sub, d, k12);
        let big = self.push(Op::Un(UnOp::Not, fits), i64);
        let bad = self.bin(BinOp::Or, lo, hi);
        let bad = self.bin(BinOp::Or, bad, big);
        let bad = self.bin(BinOp::Lshr, bad, k63);
        let slow = self.push(Op::Icmp(IntCc::Ne, bad, k0), Ty::B1);
        self.side_exit(
            slow,
            ExitKind::Trap {
                kind: TrapKind::X87AssistOp(assist_op::FPREM),
                pc: i.next_ip(),
            },
        );

        // `q = (mx << d) / my`, `r = (mx << d) % my`. For `d < 0` both are
        // unused; the shift count is masked and `my != 0`, so they are defined.
        let kfrac = self.konst(i64, (1 << 52) - 1);
        let kone = self.konst(i64, 1 << 52);
        let mx = self.bin(BinOp::And, x, kfrac);
        let mx = self.bin(BinOp::Or, mx, kone);
        let my = self.bin(BinOp::And, y, kfrac);
        let my = self.bin(BinOp::Or, my, kone);
        let sh = self.bin(BinOp::And, d, k63);
        let n = self.bin(BinOp::Shl, mx, sh);
        let q = self.bin(BinOp::Udiv, n, my);
        let p = self.bin(BinOp::Mul, q, my);
        let r = self.bin(BinOp::Sub, n, p);

        // Normalise: `r < 2^53`, so `clz(r) - 11` is in `[0, 53]`. The implicit
        // bit of the shifted significand adds 1 to the exponent field.
        let lz = self.push(Op::Un(UnOp::Clz, r), i64);
        let k11 = self.konst(i64, 11);
        let norm = self.bin(BinOp::Sub, lz, k11);
        let sig = self.bin(BinOp::Shl, r, norm);
        let k1 = self.konst(i64, 1);
        let e = self.bin(BinOp::Sub, ey, norm);
        let e = self.bin(BinOp::Sub, e, k1);
        let e = self.bin(BinOp::Shl, e, k52);
        let mag = self.bin(BinOp::Add, e, sig);
        let exact = self.push(Op::Icmp(IntCc::Eq, r, k0), Ty::B1);
        let mag = self.push(Op::Select(exact, k0, mag), i64);
        let ksign = self.konst(i64, 1 << 63);
        let sign = self.bin(BinOp::And, x, ksign);
        let rem = self.bin(BinOp::Or, mag, sign);
        let less = self.push(Op::Icmp(IntCc::Slt, d, k0), Ty::B1);
        let rem = self.push(Op::Select(less, x, rem), i64);
        let neg = self.bin(BinOp::Ashr, d, k63);
        let keep = self.push(Op::Un(UnOp::Not, neg), i64);
        let q = self.bin(BinOp::And, q, keep);

        // C0 (bit 8), C3 (bit 14), C1 (bit 9) = quotient bits 2, 1, 0; C2 = 0.
        let mut cc = k0;
        for (bit, shift) in [(4, 6), (2, 13), (1, 9)] {
            let m = self.konst(i64, bit);
            let b = self.bin(BinOp::And, q, m);
            let k = self.konst(i64, shift);
            let b = self.bin(BinOp::Shl, b, k);
            cc = if cc == k0 {
                b
            } else {
                self.bin(BinOp::Or, cc, b)
            };
        }
        self.x87_set_slot(s0, rem);
        self.x87.fsw_clear_mask |= 0x4700;
        self.x87.fsw_cc = Some(cc);
        self.x87.fsw_cc_has_c1 = true;
        self.x87.fsw_dirty = true;
    }

    /// Exact pure-integer `f64 -> (mantissa64, sign_exp16)` conversion in IR
    /// (zero loss for every finite `f64`, including subnormals).
    /// Ordered to minimise peak GPR pressure (single-use `Icmp`s fused into `Select`,
    /// `sign_hi` computed at the end).
    pub(super) fn x87_f64_to_f80_ir(&mut self, bits: Value) -> (Value, Value) {
        let k63 = self.konst(Ty::I64, 63);
        let k52 = self.konst(Ty::I64, 52);
        let k11 = self.konst(Ty::I64, 11);
        let k0 = self.konst(Ty::I64, 0);
        let k7ff = self.konst(Ty::I64, 0x7ff);
        let frac_mask = self.konst(Ty::I64, 0x000f_ffff_ffff_ffff);
        let bit63 = self.konst(Ty::I64, 1u64 << 63);

        let exp_raw = self.bin(BinOp::Lshr, bits, k52);
        let exp = self.bin(BinOp::And, exp_raw, k7ff);
        let frac = self.bin(BinOp::And, bits, frac_mask);
        let clz = self.push(Op::Un(UnOp::Clz, frac), Ty::I64);

        // 1. Mantissa (`lo`):
        let frac_sh = self.bin(BinOp::Shl, frac, k11);
        let lo_norm = self.bin(BinOp::Or, bit63, frac_sh);
        let clz_m = self.bin(BinOp::And, clz, k63);
        let lo_sub = self.bin(BinOp::Shl, frac, clz_m);
        let frac_is_0_lo = self.push(Op::Icmp(IntCc::Eq, frac, k0), Ty::B1);
        let lo_exp0 = self.push(Op::Select(frac_is_0_lo, k0, lo_sub), Ty::I64);
        let exp_is_0_lo = self.push(Op::Icmp(IntCc::Eq, exp, k0), Ty::B1);
        let lo = self.push(Op::Select(exp_is_0_lo, lo_exp0, lo_norm), Ty::I64);

        // 2. Biased 15-bit exponent + sign (`hi16`):
        let k15360 = self.konst(Ty::I64, 15360);
        let exp_plus = self.bin(BinOp::Add, exp, k15360);
        let k7fff = self.konst(Ty::I64, 0x7fff);
        let exp_is_max = self.push(Op::Icmp(IntCc::Eq, exp, k7ff), Ty::B1);
        let e_norm = self.push(Op::Select(exp_is_max, k7fff, exp_plus), Ty::I64);
        let k15372 = self.konst(Ty::I64, 15372);
        let e_sub = self.bin(BinOp::Sub, k15372, clz);
        let frac_is_0_hi = self.push(Op::Icmp(IntCc::Eq, frac, k0), Ty::B1);
        let e_exp0 = self.push(Op::Select(frac_is_0_hi, k0, e_sub), Ty::I64);
        let exp_is_0_hi = self.push(Op::Icmp(IntCc::Eq, exp, k0), Ty::B1);
        let e80 = self.push(Op::Select(exp_is_0_hi, e_exp0, e_norm), Ty::I64);
        let sign = self.bin(BinOp::Lshr, bits, k63);
        let k15 = self.konst(Ty::I64, 15);
        let sign_hi = self.bin(BinOp::Shl, sign, k15);
        let hi64 = self.bin(BinOp::Or, sign_hi, e80);
        let hi16 = self.cast(Cast::Trunc, hi64, Ty::I16);
        (lo, hi16)
    }

    fn x87_load_fp_f64(&mut self, i: &Instruction) -> Result<Value, Error> {
        let a = self.addr(i)?;
        match i.memory_size() {
            MemorySize::Float32 => {
                let raw = self.load_fp(a, Ty::I32);
                let raw64 = self.cast(Cast::Zext, raw, Ty::I64);
                let v = self.push(
                    Op::X87Un {
                        op: X87UnOp::F32ToF64,
                        a: raw64,
                    },
                    Ty::I64,
                );
                self.x87.fsw_ie_pending = true;
                Ok(v)
            }
            MemorySize::Float64 => Ok(self.load_fp(a, Ty::I64)),
            _ => Err(unsupported(i, "x87 float memory size")),
        }
    }

    fn x87_load_int_f64(&mut self, i: &Instruction) -> Result<Value, Error> {
        Ok(self.x87_load_int(i)?.0)
    }

    /// Load an `m16`/`m32`/`m64` integer operand: `(its f64 bits, the
    /// sign-extended integer)`.
    fn x87_load_int(&mut self, i: &Instruction) -> Result<(Value, Value), Error> {
        let a = self.addr(i)?;
        let ty = match i.memory_size() {
            MemorySize::Int16 => Ty::I16,
            MemorySize::Int32 => Ty::I32,
            MemorySize::Int64 => Ty::I64,
            _ => return Err(unsupported(i, "x87 integer memory size")),
        };
        let raw = self.load(a, ty);
        let s64 = self.cast(Cast::Sext, raw, Ty::I64);
        let f = self.push(
            Op::X87Un {
                op: X87UnOp::I64ToF64,
                a: s64,
            },
            Ty::I64,
        );
        Ok((f, s64))
    }

    /// The exact integer an `fild m64` loaded, if the stack value `v` is still
    /// that load's result (see `Tr::x87_int64`).
    fn x87_int64_of(&self, v: Value) -> Option<Value> {
        self.x87_int64
            .iter()
            .rev()
            .find(|&&(f, _)| f == v)
            .map(|&(_, exact)| exact)
    }

    fn x87_fld(&mut self, i: &Instruction) -> Result<Flow, Error> {
        match i.op0_kind() {
            OpKind::Register => {
                // Read ST(i) BEFORE decrementing TOP (critical for `fld st(0)`!).
                let rel = Self::st_index(i, i.op0_register())?;
                let s = self.x87_slot(rel);
                let v = self.x87_get_slot(s);
                self.x87_push(v);
                self.x87_set_fip(i.ip());
                Ok(Flow::Next)
            }
            OpKind::Memory => match i.memory_size() {
                MemorySize::Float32 | MemorySize::Float64 => {
                    let v = self.x87_load_fp_f64(i)?;
                    self.x87_push(v);
                    self.x87_set_fip(i.ip());
                    Ok(Flow::Next)
                }
                MemorySize::Float80 => {
                    // Load all 10 bytes as FaultPoints BEFORE calling X87Assist.
                    let a = self.addr(i)?;
                    let lo = self.load_fp(a, Ty::I64);
                    let k8 = self.konst(Ty::I64, 8);
                    let a8 = self.bin(BinOp::Add, a, k8);
                    let hi16 = self.load_fp(a8, Ty::I16);
                    let hi = self.cast(Cast::Zext, hi16, Ty::I64);
                    Ok(self.x87_assist(i, assist_op::FLD_F80, Some(lo), Some(hi)))
                }
                _ => Err(unsupported(i, "fld memory size")),
            },
            _ => Err(unsupported(i, "fld operand")),
        }
    }

    /// `FBLD m80bcd`: load all 10 bytes (a fault leaves the x87 state alone), then push the
    /// decoded value through [`assist_op::FBLD`].
    fn x87_fbld(&mut self, i: &Instruction) -> Result<Flow, Error> {
        if i.op0_kind() != OpKind::Memory {
            return Err(unsupported(i, "fbld operand"));
        }
        let a = self.addr(i)?;
        let lo = self.load(a, Ty::I64);
        let k8 = self.konst(Ty::I64, 8);
        let a8 = self.bin(BinOp::Add, a, k8);
        let hi16 = self.load(a8, Ty::I16);
        let hi = self.cast(Cast::Zext, hi16, Ty::I64);
        Ok(self.x87_assist(i, assist_op::FBLD, Some(lo), Some(hi)))
    }

    /// `FBSTP m80bcd`: round `ST(0)` per `FCW.RC` to an integer, store it as 18 packed BCD
    /// digits plus sign (the BCD indefinite `FFFF C000 0000 0000 0000` when it does not fit or
    /// is NaN/Inf), then pop. The pop comes after both stores (I3).
    fn x87_fbstp(&mut self, i: &Instruction) -> Result<(), Error> {
        if i.op0_kind() != OpKind::Memory {
            return Err(unsupported(i, "fbstp operand"));
        }
        let a = self.addr(i)?;
        let s0 = self.x87_slot(0);
        let st0 = self.x87_get_slot(s0);
        // Rounded per FCW.RC; NaN, Inf and anything past 2^63 give i64::MIN.
        let n = self.push(
            Op::X87Un {
                op: X87UnOp::F64ToI64 { trunc: false },
                a: st0,
            },
            Ty::I64,
        );
        self.x87.fsw_ie_pending = true;
        let limit: u64 = 999_999_999_999_999_999;
        let k_lim = self.konst(Ty::I64, limit);
        let k_span = self.konst(Ty::I64, 2 * limit);
        let shifted = self.bin(BinOp::Add, n, k_lim);
        let oob = self.push(Op::Icmp(IntCc::Ugt, shifted, k_span), Ty::B1);
        // |n| (n == i64::MIN only reaches the indefinite arm).
        let k63 = self.konst(Ty::I64, 63);
        let neg = self.bin(BinOp::Ashr, n, k63);
        let x = self.bin(BinOp::Xor, n, neg);
        let mut mag = self.bin(BinOp::Sub, x, neg);
        // 16 low digits, one nibble each.
        let k10 = self.konst(Ty::I64, 10);
        let mut lo = self.konst(Ty::I64, 0);
        for k in 0..16u64 {
            let d = self.bin(BinOp::Urem, mag, k10);
            mag = self.bin(BinOp::Udiv, mag, k10);
            let sh = self.konst(Ty::I64, 4 * k);
            let part = self.bin(BinOp::Shl, d, sh);
            lo = self.bin(BinOp::Or, lo, part);
        }
        // `mag` is now digits 17..16 (0..=99).
        let tens = self.bin(BinOp::Udiv, mag, k10);
        let ones = self.bin(BinOp::Urem, mag, k10);
        let k4 = self.konst(Ty::I64, 4);
        let tens = self.bin(BinOp::Shl, tens, k4);
        let hi_digits = self.bin(BinOp::Or, tens, ones);
        // Sign of ST(0) (also for -0), into byte 9 bit 7.
        let sign = self.bin(BinOp::Lshr, st0, k63);
        let k15 = self.konst(Ty::I64, 15);
        let sign_hi = self.bin(BinOp::Shl, sign, k15);
        let hi = self.bin(BinOp::Or, hi_digits, sign_hi);
        let indef_lo = self.konst(Ty::I64, 0xc000_0000_0000_0000);
        let indef_hi = self.konst(Ty::I64, 0xffff);
        let lo = self.push(Op::Select(oob, indef_lo, lo), Ty::I64);
        let hi = self.push(Op::Select(oob, indef_hi, hi), Ty::I64);
        let hi16 = self.cast(Cast::Trunc, hi, Ty::I16);
        let k8 = self.konst(Ty::I64, 8);
        let a8 = self.bin(BinOp::Add, a, k8);
        self.store(a, lo);
        self.store(a8, hi16);
        let ie = self.cast(Cast::Zext, oob, Ty::I64);
        self.x87_or_fsw_val(ie);
        self.x87_pop();
        self.x87_clear_c1();
        self.x87_set_fip(i.ip());
        Ok(())
    }

    fn x87_fst(&mut self, i: &Instruction, pop: bool) -> Result<(), Error> {
        let s0 = self.x87_slot(0);
        let st0 = self.x87_get_slot(s0);
        match i.op0_kind() {
            OpKind::Register => {
                let rel = Self::st_index(i, i.op0_register())?;
                let sd = self.x87_slot(rel);
                self.x87_set_slot(sd, st0);
                self.x87.tag[sd] = X87Tag::Valid;
            }
            OpKind::Memory => {
                let a = self.addr(i)?;
                match i.memory_size() {
                    MemorySize::Float32 => {
                        let f32_64 = self.push(
                            Op::X87Un {
                                op: X87UnOp::F64ToF32,
                                a: st0,
                            },
                            Ty::I64,
                        );
                        self.x87.fsw_ie_pending = true;
                        let f32_val = self.cast(Cast::Trunc, f32_64, Ty::I32);
                        self.store_fp(a, f32_val);
                    }
                    MemorySize::Float64 => {
                        self.store_fp(a, st0);
                    }
                    MemorySize::Float80 => {
                        let (lo, hi16) = self.x87_f64_to_f80_ir(st0);
                        let k8 = self.konst(Ty::I64, 8);
                        let a8 = self.bin(BinOp::Add, a, k8);
                        self.store_fp(a, lo);
                        self.store_fp(a8, hi16);
                    }
                    _ => return Err(unsupported(i, "fst memory size")),
                }
            }
            _ => return Err(unsupported(i, "fst operand")),
        }
        // Pop and clear C1 only AFTER all memory stores have completed (I3).
        if pop {
            self.x87_pop();
        }
        self.x87_clear_c1();
        self.x87_set_fip(i.ip());
        Ok(())
    }

    fn x87_fist(&mut self, i: &Instruction, pop: bool, trunc: bool) -> Result<(), Error> {
        let a = self.addr(i)?;
        let s0 = self.x87_slot(0);
        let st0 = self.x87_get_slot(s0);
        let mut oob16: Option<Value> = None;
        match i.memory_size() {
            MemorySize::Int16 => {
                let i32_64 = self.push(
                    Op::X87Un {
                        op: X87UnOp::F64ToI32 { trunc },
                        a: st0,
                    },
                    Ty::I64,
                );
                self.x87.fsw_ie_pending = true;
                let v32 = self.cast(Cast::Trunc, i32_64, Ty::I32);
                let bias = self.konst(Ty::I32, 0x8000);
                let shifted = self.bin(BinOp::Add, v32, bias);
                let max_u16 = self.konst(Ty::I32, 0xffff);
                let oob = self.push(Op::Icmp(IntCc::Ugt, shifted, max_u16), Ty::B1);
                let indef = self.konst(Ty::I32, 0x8000);
                let clamped = self.push(Op::Select(oob, indef, v32), Ty::I32);
                let v16 = self.cast(Cast::Trunc, clamped, Ty::I16);
                self.store(a, v16);
                oob16 = Some(oob);
            }
            MemorySize::Int32 => {
                let i32_64 = self.push(
                    Op::X87Un {
                        op: X87UnOp::F64ToI32 { trunc },
                        a: st0,
                    },
                    Ty::I64,
                );
                self.x87.fsw_ie_pending = true;
                let v32 = self.cast(Cast::Trunc, i32_64, Ty::I32);
                self.store(a, v32);
            }
            MemorySize::Int64 => {
                // `fild m64` → `fistp m64` (copies, `fxch` in between) is
                // exact on x87: store the integer, not its 53-bit `f64`.
                let v64 = match self.x87_int64_of(st0) {
                    Some(exact) => exact,
                    None => {
                        let v = self.push(
                            Op::X87Un {
                                op: X87UnOp::F64ToI64 { trunc },
                                a: st0,
                            },
                            Ty::I64,
                        );
                        self.x87.fsw_ie_pending = true;
                        v
                    }
                };
                self.store(a, v64);
            }
            _ => return Err(unsupported(i, "fist memory size")),
        }
        if let Some(oob) = oob16 {
            let ie = self.cast(Cast::Zext, oob, Ty::I64);
            self.x87_or_fsw_val(ie);
        }
        if pop {
            self.x87_pop();
        }
        self.x87_clear_c1();
        self.x87_set_fip(i.ip());
        Ok(())
    }

    fn x87_arith(
        &mut self,
        i: &Instruction,
        op: FOp,
        rev: bool,
        pop: bool,
        is_int: bool,
    ) -> Result<(), Error> {
        let (dst_rel, lhs_src, rhs_src) = if i.op_count() == 1 && i.op0_kind() == OpKind::Memory {
            // Load memory operand FIRST (FaultPoint before modifying x87).
            let mem = if is_int {
                self.x87_load_int_f64(i)?
            } else {
                self.x87_load_fp_f64(i)?
            };
            let s0 = self.x87_slot(0);
            let st0 = self.x87_get_slot(s0);
            (0u8, st0, mem)
        } else {
            let (dst_rel, src_rel) = match i.op_count() {
                0 => (1u8, 0u8),
                1 => (Self::st_index(i, i.op0_register())?, 0u8),
                _ => (
                    Self::st_index(i, i.op0_register())?,
                    Self::st_index(i, i.op1_register())?,
                ),
            };
            let sd = self.x87_slot(dst_rel);
            let ss = self.x87_slot(src_rel);
            let vd = self.x87_get_slot(sd);
            let vs = self.x87_get_slot(ss);
            (dst_rel, vd, vs)
        };
        let (a, b) = if rev {
            (rhs_src, lhs_src)
        } else {
            (lhs_src, rhs_src)
        };
        let res = self.push(Op::X87Bin { op, a, b }, Ty::I64);
        self.x87.fsw_ie_pending = true;
        let sd = self.x87_slot(dst_rel);
        self.x87_set_slot(sd, res);
        self.x87.tag[sd] = X87Tag::Valid;
        if pop {
            self.x87_pop();
        }
        self.x87_clear_c1();
        self.x87_set_fip(i.ip());
        Ok(())
    }

    fn x87_write_cmp_fsw(&mut self, rflags_cc: Value) {
        // RFLAGS bits [6, 2, 0] (ZF, PF, CF) shifted left by 8 map identically to
        // FSW bits [14, 10, 8] (C3, C2, C0), with C1 (bit 9) cleared!
        let k8 = self.konst(Ty::I64, 8);
        let cc_bits = self.bin(BinOp::Shl, rflags_cc, k8);
        self.x87.fsw_clear_mask |= 0x4700;
        self.x87.fsw_cc = Some(cc_bits);
        self.x87.fsw_cc_has_c1 = false;
        self.x87.fsw_dirty = true;
    }

    fn x87_fcom(
        &mut self,
        i: &Instruction,
        pops: u8,
        is_int: bool,
        signal: bool,
    ) -> Result<(), Error> {
        let rhs = if i.op_count() == 1 && i.op0_kind() == OpKind::Memory {
            if is_int {
                self.x87_load_int_f64(i)?
            } else {
                self.x87_load_fp_f64(i)?
            }
        } else {
            let rel = match i.op_count() {
                0 => 1,
                1 => Self::st_index(i, i.op0_register())?,
                _ => Self::st_index(i, i.op1_register())?,
            };
            let sr = self.x87_slot(rel);
            self.x87_get_slot(sr)
        };
        let s0 = self.x87_slot(0);
        let lhs = self.x87_get_slot(s0);
        let cc = self.push(
            Op::X87Cmp {
                a: lhs,
                b: rhs,
                signal,
            },
            Ty::I64,
        );
        self.x87.fsw_ie_pending = true;
        self.x87_write_cmp_fsw(cc);
        self.x87_cmp_bits = self.x87.fsw_cc.map(|bits| (bits, lhs, rhs, signal));
        for _ in 0..pops {
            self.x87_pop();
        }
        self.x87_set_fip(i.ip());
        Ok(())
    }

    fn x87_fcomi(&mut self, i: &Instruction, pop: bool, signal: bool) -> Result<(), Error> {
        let rel = if i.op_count() >= 2 {
            Self::st_index(i, i.op1_register())?
        } else {
            Self::st_index(i, i.op0_register())?
        };
        let s0 = self.x87_slot(0);
        let sr = self.x87_slot(rel);
        let lhs = self.x87_get_slot(s0);
        let rhs = self.x87_get_slot(sr);
        let cc = self.push(
            Op::X87Cmp {
                a: lhs,
                b: rhs,
                signal,
            },
            Ty::I64,
        );
        self.x87.fsw_ie_pending = true;
        let raw = self.flags_op(FlagOp::Raw, cc, cc, cc);
        self.merge(FlagSet::ALL, raw);
        if let Some(fl) = self.flags {
            self.x87_flags = Some((fl, lhs, rhs, X87FlagSrc::Fcomi, signal));
        }
        self.x87_clear_c1();
        if pop {
            self.x87_pop();
        }
        self.x87_set_fip(i.ip());
        Ok(())
    }

    fn x87_fxam(&mut self) {
        let s0 = self.x87_slot(0);
        let tag = self.x87_get_tag_value(s0);
        let bits = self.x87_get_slot(s0);

        let k63 = self.konst(Ty::I64, 63);
        let k52 = self.konst(Ty::I64, 52);
        let k9 = self.konst(Ty::I64, 9);
        let k0 = self.konst(Ty::I64, 0);
        let k3 = self.konst(Ty::I64, 3);
        let k7ff = self.konst(Ty::I64, 0x7ff);
        let frac_mask = self.konst(Ty::I64, 0x000f_ffff_ffff_ffff);

        let sign = self.bin(BinOp::Lshr, bits, k63);
        let c1 = self.bin(BinOp::Shl, sign, k9);
        let exp_raw = self.bin(BinOp::Lshr, bits, k52);
        let exp = self.bin(BinOp::And, exp_raw, k7ff);
        let frac = self.bin(BinOp::And, bits, frac_mask);

        let is_empty = self.push(Op::Icmp(IntCc::Eq, tag, k3), Ty::B1);
        let is_exp0 = self.push(Op::Icmp(IntCc::Eq, exp, k0), Ty::B1);
        let is_expmax = self.push(Op::Icmp(IntCc::Eq, exp, k7ff), Ty::B1);
        let is_frac0 = self.push(Op::Icmp(IntCc::Eq, frac, k0), Ty::B1);

        let cc_normal = self.konst(Ty::I64, 0x0400);
        let cc_zero = self.konst(Ty::I64, 0x4000);
        let cc_denorm = self.konst(Ty::I64, 0x4400);
        let cc_inf = self.konst(Ty::I64, 0x0500);
        let cc_nan = self.konst(Ty::I64, 0x0100);
        let cc_empty = self.konst(Ty::I64, 0x4100);

        let exp0_cc = self.push(Op::Select(is_frac0, cc_zero, cc_denorm), Ty::I64);
        let expmax_cc = self.push(Op::Select(is_frac0, cc_inf, cc_nan), Ty::I64);
        let cc = self.push(Op::Select(is_exp0, exp0_cc, cc_normal), Ty::I64);
        let cc = self.push(Op::Select(is_expmax, expmax_cc, cc), Ty::I64);
        let cc = self.push(Op::Select(is_empty, cc_empty, cc), Ty::I64);
        let full_cc = self.bin(BinOp::Or, cc, c1);

        self.x87.fsw_clear_mask |= 0x4700;
        self.x87.fsw_cc = Some(full_cc);
        self.x87.fsw_cc_has_c1 = true;
        self.x87.fsw_dirty = true;
    }

    fn x87_off(&mut self, base: Value, d: u64) -> Value {
        if d == 0 {
            base
        } else {
            let k = self.konst(Ty::I64, d);
            self.bin(BinOp::Add, base, k)
        }
    }

    /// Store the 28-byte (32-bit protected mode) or 14-byte (16-bit `66h`)
    /// x87 FPU environment header `(fcw, fsw, ftw, fip, zero FDP/opcode)` at `a`.
    fn x87_store_env_bytes(
        &mut self,
        a: Value,
        env28: bool,
        fcw: Value,
        fsw: Value,
        ftw: Value,
        fip: Value,
    ) {
        if env28 {
            let hi_ff = self.konst(Ty::I32, 0xffff_0000);
            let fcw32 = self.cast(Cast::Zext, fcw, Ty::I32);
            let fsw32 = self.cast(Cast::Zext, fsw, Ty::I32);
            let ftw32 = self.cast(Cast::Zext, ftw, Ty::I32);
            let w0 = self.bin(BinOp::Or, fcw32, hi_ff);
            let w1 = self.bin(BinOp::Or, fsw32, hi_ff);
            let w2 = self.bin(BinOp::Or, ftw32, hi_ff);
            let fip32 = self.cast(Cast::Trunc, fip, Ty::I32);
            let z32 = self.konst(Ty::I32, 0);
            self.store(a, w0);
            let p4 = self.x87_off(a, 4);
            self.store(p4, w1);
            let p8 = self.x87_off(a, 8);
            self.store(p8, w2);
            let p12 = self.x87_off(a, 12);
            self.store(p12, fip32);
            let p16 = self.x87_off(a, 16);
            self.store(p16, z32);
            let p20 = self.x87_off(a, 20);
            self.store(p20, z32);
            let p24 = self.x87_off(a, 24);
            self.store(p24, hi_ff);
        } else {
            let fip16 = self.cast(Cast::Trunc, fip, Ty::I16);
            let z16 = self.konst(Ty::I16, 0);
            let z32 = self.konst(Ty::I32, 0);
            self.store(a, fcw);
            let p2 = self.x87_off(a, 2);
            self.store(p2, fsw);
            let p4 = self.x87_off(a, 4);
            self.store(p4, ftw);
            let p6 = self.x87_off(a, 6);
            self.store(p6, fip16);
            let p8 = self.x87_off(a, 8);
            self.store(p8, z16);
            let p10 = self.x87_off(a, 10);
            self.store(p10, z32);
        }
    }

    /// Compute the architectural 16-bit x87 tag word (`FTW`) for `FNSTENV` /
    /// `FNSAVE` from the flushed `x87_ftw` empty bits and live `x87_st[0..8]`
    /// contents (Intel SDM: `0b11` Empty, `0b01` Zero, `0b10` Special
    /// [subnormal/Inf/NaN], `0b00` Valid normal).
    fn x87_classify_ftw(&mut self, raw_ftw: Value) -> Value {
        let raw64 = self.cast(Cast::Zext, raw_ftw, Ty::I64);
        let k3 = self.konst(Ty::I64, 3);
        let k_abs = self.konst(Ty::I64, 0x7fff_ffff_ffff_ffff);
        let k0 = self.konst(Ty::I64, 0);
        let k1 = self.konst(Ty::I64, 1);
        let k2 = self.konst(Ty::I64, 2);
        let k52 = self.konst(Ty::I64, 52);
        let k_exp_max = self.konst(Ty::I64, 0x7ff);
        let mut out = k0;
        for p in 0..8u64 {
            let raw_tag = if p == 0 {
                self.bin(BinOp::And, raw64, k3)
            } else {
                let sh = self.konst(Ty::I64, p * 2);
                let shifted = self.bin(BinOp::Lshr, raw64, sh);
                self.bin(BinOp::And, shifted, k3)
            };
            let bits = self.x87_st_read_phys(p as usize);
            let abs = self.bin(BinOp::And, bits, k_abs);
            let exp = self.bin(BinOp::Lshr, abs, k52);
            let exp_zero = self.push(Op::Icmp(IntCc::Eq, exp, k0), Ty::B1);
            let t_ez = self.push(Op::Select(exp_zero, k2, k0), Ty::I64);
            let exp_max = self.push(Op::Icmp(IntCc::Eq, exp, k_exp_max), Ty::B1);
            let t0 = self.push(Op::Select(exp_max, k2, t_ez), Ty::I64);
            let is_zero = self.push(Op::Icmp(IntCc::Eq, abs, k0), Ty::B1);
            let t1 = self.push(Op::Select(is_zero, k1, t0), Ty::I64);
            let is_empty = self.push(Op::Icmp(IntCc::Eq, raw_tag, k3), Ty::B1);
            let tag = self.push(Op::Select(is_empty, k3, t1), Ty::I64);
            let positioned = if p == 0 {
                tag
            } else {
                let sh = self.konst(Ty::I64, p * 2);
                self.bin(BinOp::Shl, tag, sh)
            };
            out = if p == 0 {
                positioned
            } else {
                self.bin(BinOp::Or, out, positioned)
            };
        }
        self.cast(Cast::Trunc, out, Ty::I16)
    }

    /// `FNSTENV` / `FSTENV`: save 28-byte (or 14-byte) x87 environment, then
    /// mask all x87 exception bits `[5:0]` in `FCW` (`I3`: only after stores).
    fn x87_fnstenv(&mut self, i: &Instruction) -> Result<(), Error> {
        let env28 = match i.memory_size() {
            MemorySize::FpuEnv28 => true,
            MemorySize::FpuEnv14 => false,
            _ => return Err(unsupported(i, "fnstenv memory size")),
        };
        let a = self.addr(i)?;
        // Flush already-completed prior x87 updates (including pending IE) so CpuState
        // matches pre-FNSTENV state and `x87_classify_ftw` observes latest `x87_st[0..8]`.
        self.x87_flush_and_sync_ie();
        let fcw = self.push(Op::GetX87Ctrl(X87Ctrl::Fcw), Ty::I16);
        let fsw = self.push(Op::GetX87Ctrl(X87Ctrl::Fsw), Ty::I16);
        let raw_ftw = self.push(Op::GetX87Ctrl(X87Ctrl::Ftw), Ty::I16);
        let fip = self.push(Op::GetX87Ctrl(X87Ctrl::Fip), Ty::I64);
        let mmx_mask = self.push(Op::GetX87Ctrl(X87Ctrl::MmxMask), Ty::I16);
        let classified = self.x87_classify_ftw(raw_ftw);
        let k00ff = self.konst(Ty::I16, 0x00ff);
        let mmx_lo = self.bin(BinOp::And, mmx_mask, k00ff);
        let z16 = self.konst(Ty::I16, 0);
        let in_mmx = self.push(Op::Icmp(IntCc::Ne, mmx_lo, z16), Ty::B1);
        let ftw = self.push(Op::Select(in_mmx, raw_ftw, classified), Ty::I16);
        self.x87_store_env_bytes(a, env28, fcw, fsw, ftw, fip);
        // SDM: after storing the environment, mask all 6 x87 exceptions in FCW.
        let mask3f = self.konst(Ty::I16, 0x003f);
        let new_fcw = self.bin(BinOp::Or, fcw, mask3f);
        self.push(Op::SetX87Ctrl(X87Ctrl::Fcw, new_fcw), Ty::Unit);
        self.x87.fcw = Some(new_fcw);
        Ok(())
    }

    /// `FLDENV`: load 28-byte (or 14-byte) x87 environment (`FCW`, `FSW`, `FTW`, `FIP`)
    /// without altering `ST(0..7)` contents; all loads run before any state
    /// mutation (`I3`).
    fn x87_fldenv(&mut self, i: &Instruction) -> Result<(), Error> {
        let env28 = match i.memory_size() {
            MemorySize::FpuEnv28 => true,
            MemorySize::FpuEnv14 => false,
            _ => return Err(unsupported(i, "fldenv memory size")),
        };
        let a = self.addr(i)?;
        let (fcw, fsw, ftw, fip) = if env28 {
            let fcw = self.load(a, Ty::I16);
            let p4 = self.x87_off(a, 4);
            let fsw = self.load(p4, Ty::I16);
            let p8 = self.x87_off(a, 8);
            let ftw = self.load(p8, Ty::I16);
            let p12 = self.x87_off(a, 12);
            let fip32 = self.load(p12, Ty::I32);
            let fip = self.cast(Cast::Zext, fip32, Ty::I64);
            let p24 = self.x87_off(a, 24);
            let _end = self.load(p24, Ty::I32);
            (fcw, fsw, ftw, fip)
        } else {
            let fcw = self.load(a, Ty::I16);
            let p2 = self.x87_off(a, 2);
            let fsw = self.load(p2, Ty::I16);
            let p4 = self.x87_off(a, 4);
            let ftw = self.load(p4, Ty::I16);
            let p6 = self.x87_off(a, 6);
            let fip16 = self.load(p6, Ty::I16);
            let fip = self.cast(Cast::Zext, fip16, Ty::I64);
            let p12 = self.x87_off(a, 12);
            let _end = self.load(p12, Ty::I16);
            (fcw, fsw, ftw, fip)
        };
        // Flush any dirty ST values from prior instructions before FSW/TOP changes.
        self.x87_flush_st_only();
        self.x87.fsw_ie_pending = false;
        self.push(Op::SetX87Ctrl(X87Ctrl::Fcw, fcw), Ty::Unit);
        self.push(Op::SetX87Ctrl(X87Ctrl::Fsw, fsw), Ty::Unit);
        self.push(Op::SetX87Ctrl(X87Ctrl::Ftw, ftw), Ty::Unit);
        self.push(Op::SetX87Ctrl(X87Ctrl::Fip, fip), Ty::Unit);
        self.x87 = X87Cache {
            fcw: Some(fcw),
            fsw_base: Some(fsw),
            ftw_base: Some(ftw),
            ..self.x87_fresh(None)
        };
        Ok(())
    }

    /// `FNSAVE` / `FSAVE`: save 108-byte (or 94-byte) x87 environment + 8 × 10-byte
    /// binary80 `ST(0..7)` in logical stack order, then re-initialize x87 state
    /// (`FNINIT`) only after every store succeeds (`I3`).
    fn x87_fnsave(&mut self, i: &Instruction) -> Result<(), Error> {
        let env28 = match i.memory_size() {
            MemorySize::FpuState108 => true,
            MemorySize::FpuState94 => false,
            _ => return Err(unsupported(i, "fnsave memory size")),
        };
        let a = self.addr(i)?;
        // Flush already-completed prior x87 updates (including pending IE) so CpuState
        // matches pre-FNSAVE state, then store env + ST(0..7) without mutating x87 yet.
        self.x87_flush_and_sync_ie();
        let fcw = self.push(Op::GetX87Ctrl(X87Ctrl::Fcw), Ty::I16);
        let fsw = self.push(Op::GetX87Ctrl(X87Ctrl::Fsw), Ty::I16);
        let raw_ftw = self.push(Op::GetX87Ctrl(X87Ctrl::Ftw), Ty::I16);
        let fip = self.push(Op::GetX87Ctrl(X87Ctrl::Fip), Ty::I64);
        let mmx_mask = self.push(Op::GetX87Ctrl(X87Ctrl::MmxMask), Ty::I16);
        let classified = self.x87_classify_ftw(raw_ftw);
        let k00ff = self.konst(Ty::I16, 0x00ff);
        let mmx_lo = self.bin(BinOp::And, mmx_mask, k00ff);
        let z16 = self.konst(Ty::I16, 0);
        let in_mmx = self.push(Op::Icmp(IntCc::Ne, mmx_lo, z16), Ty::B1);
        let ftw = self.push(Op::Select(in_mmx, raw_ftw, classified), Ty::I16);
        self.x87_store_env_bytes(a, env28, fcw, fsw, ftw, fip);
        let fsw64 = self.cast(Cast::Zext, fsw, Ty::I64);
        let mmx64 = self.cast(Cast::Zext, mmx_mask, Ty::I64);
        let k11 = self.konst(Ty::I64, 11);
        let k7 = self.konst(Ty::I64, 7);
        let k1 = self.konst(Ty::I64, 1);
        let k0 = self.konst(Ty::I64, 0);
        let kffff = self.konst(Ty::I16, 0xffff);
        let fsw_top = self.bin(BinOp::Lshr, fsw64, k11);
        let top = self.bin(BinOp::And, fsw_top, k7);
        let st_base = if env28 { 28u64 } else { 14u64 };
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
            let is_mmx = self.push(Op::Icmp(IntCc::Ne, mmx_bit, k0), Ty::B1);
            let lo = self.push(Op::Select(is_mmx, bits, f80_lo), Ty::I64);
            let hi16 = self.push(Op::Select(is_mmx, kffff, f80_hi16), Ty::I16);
            let p_lo = self.x87_off(a, st_base + 10 * k);
            let p_hi = self.x87_off(a, st_base + 10 * k + 8);
            self.store(p_lo, lo);
            self.store(p_hi, hi16);
        }
        // SDM: re-initialize FPU as if FNINIT had run (after all stores succeed!).
        let init_fcw = self.konst(Ty::I16, X87_FCW_DEFAULT as u64);
        let init_fsw = self.konst(Ty::I16, 0);
        self.push(Op::SetX87Ctrl(X87Ctrl::Fcw, init_fcw), Ty::Unit);
        self.x87 = X87Cache {
            fcw: Some(init_fcw),
            fsw_base: Some(init_fsw),
            base_top_known: Some(0),
            fsw_dirty: true,
            fsw_overwrite_ie: true,
            ftw_all_const: Some(X87_FTW_EMPTY),
            fip: X87Fip::Const(0),
            mmx_all_zero: true,
            ..self.x87_fresh(None)
        };
        Ok(())
    }

    /// `FRSTOR`: load 108-byte (or 94-byte) x87 environment + 8 × 10-byte binary80
    /// `ST(0..7)` (all fault points before any state mutation, `I3`), restore
    /// `FCW`/`FSW`/`FTW`/`FIP`, and exit via `X87Assist(FXRSTOR_ST)` to decode `ST(0..7)`.
    fn x87_frstor(&mut self, i: &Instruction) -> Result<Flow, Error> {
        let env28 = match i.memory_size() {
            MemorySize::FpuState108 => true,
            MemorySize::FpuState94 => false,
            _ => return Err(unsupported(i, "frstor memory size")),
        };
        let a = self.addr(i)?;
        let (fcw, fsw, ftw, fip) = if env28 {
            let fcw = self.load(a, Ty::I16);
            let p4 = self.x87_off(a, 4);
            let fsw = self.load(p4, Ty::I16);
            let p8 = self.x87_off(a, 8);
            let ftw = self.load(p8, Ty::I16);
            let p12 = self.x87_off(a, 12);
            let fip32 = self.load(p12, Ty::I32);
            let fip = self.cast(Cast::Zext, fip32, Ty::I64);
            (fcw, fsw, ftw, fip)
        } else {
            let fcw = self.load(a, Ty::I16);
            let p2 = self.x87_off(a, 2);
            let fsw = self.load(p2, Ty::I16);
            let p4 = self.x87_off(a, 4);
            let ftw = self.load(p4, Ty::I16);
            let p6 = self.x87_off(a, 6);
            let fip16 = self.load(p6, Ty::I16);
            let fip = self.cast(Cast::Zext, fip16, Ty::I64);
            (fcw, fsw, ftw, fip)
        };
        let st_base = if env28 { 28u64 } else { 14u64 };
        let mut st_lo = [Value(0); 8];
        let mut hi_pack0 = self.konst(Ty::I64, 0);
        let mut hi_pack1 = self.konst(Ty::I64, 0);
        for (k, slot) in st_lo.iter_mut().enumerate() {
            let p_lo = self.x87_off(a, st_base + 10 * k as u64);
            let p_hi = self.x87_off(a, st_base + 10 * k as u64 + 8);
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
                op: assist_op::FXRSTOR_ST,
                arg1: hi_pack0,
                arg2: hi_pack1,
            },
            Ty::Unit,
        );
        self.exit(ExitKind::Trap {
            kind: TrapKind::X87Assist,
            pc: i.next_ip(),
        });
        Ok(Flow::End)
    }
}
