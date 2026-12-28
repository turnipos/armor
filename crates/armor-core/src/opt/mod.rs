//! Tier 0.5 IR optimisation passes:
//! 1. Dead-code elimination (removes unused values and dead `Op::Flags`).
//! 2. Single linear-time forward pass over each trace/block:
//!    - Constant folding (`Bin`, `Un`, `Cast`, `Extract`, `Insert`, `Icmp`, `Select`).
//!    - Algebraic simplification (identities, redundant `Cast` chains, cancelling
//!      `Add`/`Sub` constants, `Icmp(cc, x, x)`, pure vector identities), keeping
//!      live flag-fused producers intact.
//!    - Bounded local GVN/CSE (TLS bases `FsBase`/`GsBase`, `CounterFreq`,
//!      `Const(0)`, multi-inst constants, address arithmetic, pure ALU/Cast/VOp)
//!      with a guest-instruction window so register pressure never spikes.
//!    - Store-to-load forwarding & redundant load elimination for `Ordering::Plain`
//!      accesses, and with [`Cfg::tso_forward`] for `Tso` ones too, only where
//!      x86-TSO can't tell (never `TsoSplit`/atomics; see [`Cfg::tso_forward`]).
//! 3. Dead fault-snapshot pruning & final DCE.

use crate::ir::{
    BinOp, Cast, Cc, ExitKind, ExitState, FlagOp, Func, Gpr, HostReg, IntCc, Op, Ordering, Term,
    Ty, UnOp, VOp, VShift, Value, X87Snapshot,
};
use crate::policy::{
    PROOF_FRAME_DERIVED, PROOF_FRAME_SLOT, PROOF_LOCAL_STACK, PROOF_READONLY_PAGE, Provenance,
};
use alloc::vec::Vec;

use crate::maps::{FxMap, VecMap};

/// Maximum guest-instruction distance for CSE/forwarding of general scalar values
/// (guards Tier-0 linear-scan register pressure against long live-range extensions).
const GVN_WINDOW: u32 = 16;

/// Tighter guest-instruction window for 128-bit vector CSE.
const VEC_GVN_WINDOW: u32 = 12;

/// Maximum magnitude of canonical base offsets considered non-wrapping for
/// same-base disjointness checks (1 GiB).
const MAX_DISJOINT_OFF: i64 = 1 << 30;

type DomSnapBuf = (FxMap<GvnKey, (Value, u32)>, VecMap<(MemAddr, u8), MemEntry>);

type DomSnap = (
    usize,
    FxMap<GvnKey, (Value, u32)>,
    VecMap<(MemAddr, u8), MemEntry>,
    u32,
);

/// Buffers the optimiser reuses across compiles (part of [`crate::Scratch`]).
#[derive(Default)]
pub struct Scratch {
    br_preds: Vec<Vec<usize>>,
    subst: Vec<Value>,
    live: Vec<bool>,
    work: Vec<u32>,
    flags: [Vec<bool>; 7],
    preds: Vec<u32>,
    dom_children: Vec<u32>,
    unique_pred: Vec<Option<usize>>,
    gvn: Option<FxMap<GvnKey, (Value, u32)>>,
    mem: Option<VecMap<(MemAddr, u8), MemEntry>>,
    dom_snaps: Vec<DomSnap>,
    dom_snap_pool: Vec<DomSnapBuf>,
    active: Vec<u64>,
    dce_keep: Vec<bool>,
    df_preds: Vec<Vec<usize>>,
    df_idom: Vec<usize>,
    df_def_block: Vec<u32>,
    df_hot: Vec<bool>,
    df_to_join: Vec<bool>,
    df_args: Vec<Value>,
    df_seen: Vec<Value>,
    df_leaves: Vec<Value>,
    df_memo: Vec<(Value, Value)>,
    df_zeros: Vec<Value>,
    df_new_insts: Vec<Value>,
    df_groups: Vec<Value>,
    df_sel_of: Vec<u64>,
    df_consts: Vec<Value>,
    anchor_insts: Vec<Value>,
    brif_pred_cnt: Vec<u32>,
    brif_reach: Vec<bool>,
    brif_stack: Vec<usize>,
    brif_remap: Vec<u32>,
}

impl core::fmt::Debug for Scratch {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.write_str("opt::Scratch")
    }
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

/// `[0, n)` as values, in `v`'s buffer.
fn identity(v: &mut Vec<Value>, n: usize) -> Vec<Value> {
    let mut v = empty(v);
    v.extend((0..n as u32).map(Value));
    v
}

/// What the optimiser may do beyond the always-on passes.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Cfg {
    /// Reuse values across `Tso` accesses (`Options::tso_forward` under
    /// `Policy::Proven`). A later load of `[p]` takes the value an earlier
    /// `Tso` load or store of `[p]` (or a proven-private access) holds when,
    /// in between, the thread runs no ordered load, fence or atomic, no store
    /// that may alias `[p]`, and no relaxed load that may alias it. Then
    /// x86-TSO lets the later load run right after the earlier access (stores
    /// only enter the store buffer; plain loads are unordered with later
    /// `ldapur`s), so it sees the same value (store forwarding included). An
    /// ordered load in between could see a newer write that a later load of
    /// `[p]` must see too (MP), so it ends every reuse. Also lets frame-proof
    /// (`PROOF_FRAME_SLOT`/`_DERIVED`) values outlive ordered loads, like
    /// local-stack ones, and folds i386 `zext32(x + d)` addresses to `(x, d)`
    /// so sibling fields are provably disjoint.
    pub tso_forward: bool,
    /// i386 `[x + d]` wrap-guard active (`Options::wrap_guard && Mode::X86`):
    /// allows single-block SSA address anchoring of `zext32(X + C_i)` when
    /// `-256 <= delta && delta + bytes <= WRAP_GUARD`.
    pub wrap_guard: bool,
    /// Two-sided 32-bit ends guard (`Options::wrap_guard_ends && Mode::X86`):
    /// `[0, WRAP_GUARD)` and `[2³² − WRAP_GUARD, 2³²)` are unmapped, so any
    /// executed anchor `a = zext32(X + C_0)` in the same block satisfies
    /// `WRAP_GUARD <= a < 2³² − WRAP_GUARD`, making `a + delta` strictly
    /// non-wrapping in `[0xFF00, 2³² − 1]` for `-256 <= delta` and
    /// `delta + bytes <= WRAP_GUARD`.
    pub wrap_guard_ends: bool,
}

/// Run the Tier 0.5 IR optimization pipeline.
pub fn run(f: &mut Func) {
    run_with(f, &mut Scratch::default());
}

/// [`run`] in `s`'s buffers.
pub fn run_with(f: &mut Func, s: &mut Scratch) {
    run_cfg(f, s, Cfg::default());
}

/// [`run_with`] with the extra passes `cfg` turns on.
#[inline(never)]
pub fn run_cfg(f: &mut Func, s: &mut Scratch, cfg: Cfg) {
    fold_const_cf_merges(f);
    dce_with(f, s);
    let (opt_changed, maybe_anchor) = optimize(f, s, cfg);
    let pruned = prune_snapshots(f, s);
    if opt_changed || pruned {
        dce_with(f, s);
    }
    if fold_trivial_brif(f, s) {
        dce_with(f, s);
    }
    if defer_join_flags(f, s) {
        dce_with(f, s);
    }
    if defer_cold_x87_joins(f, s) {
        dce_with(f, s);
    }
    if maybe_anchor && anchor_addresses(f, s, cfg) {
        dce_with(f, s);
    }
}

/// True when `c` encodes as a single ARM64 `add`/`sub` immediate (`imm12` or `imm12 << 12`).
fn opt_imm12(c: u64) -> bool {
    c < 4096 || (c & 0xfff == 0 && (c >> 12) < 4096)
}

/// True when `off` encodes directly in an ARM64 access of `bytes` bytes
/// (`[-256, 255]` for TSO `ldapur`/`stlur`; also scaled `[0, 4095 * bytes]`
/// for `Plain` `ldr`/`str`).
fn anchor_off_fits(off: i64, bytes: u32, plain: bool) -> bool {
    let b = i64::from(bytes.max(1));
    (-256..256).contains(&off) || (plain && off >= 0 && off % b == 0 && off / b < 4096)
}

/// Decompose a memory access address into `(var, off, wrap32)` for single-block
/// SSA address anchoring:
/// - `!f.x86`: `X + C` (`Some(X)`, `C`, `false`) or pure `Const(C)` (`None`, `C`, `false`).
/// - `f.x86`: pure `Const(C)` (`None`, `C`, `false`), or when `cfg.wrap_guard` is set,
///   `zext32(X + C) [+ guest_base]` (`Some(X)`, `C as i32 as i64`, `true`).
fn parse_anchor_addr(f: &Func, addr: Value, cfg: Cfg) -> Option<(Option<Value>, i64, bool)> {
    if !f.x86 {
        let mut base = addr;
        let mut off = 0i64;
        for _ in 0..8 {
            match f.insts[base.0 as usize].op {
                Op::Const(k) => return Some((None, k.wrapping_add(off as u64) as i64, false)),
                Op::Bin(BinOp::Add, x, c) => {
                    if let Some(k) = konst(f, c) {
                        off = off.wrapping_add(k as i64);
                        base = x;
                    } else if let Some(k) = konst(f, x) {
                        off = off.wrapping_add(k as i64);
                        base = c;
                    } else {
                        break;
                    }
                }
                Op::Bin(BinOp::Sub, x, c) => {
                    if let Some(k) = konst(f, c) {
                        off = off.wrapping_sub(k as i64);
                        base = x;
                    } else {
                        break;
                    }
                }
                _ => break,
            }
        }
        return Some((Some(base), off, false));
    }

    // `Mode::X86`: pure constant addresses are exact without `wrap_guard`.
    if let Some(k) = konst(f, addr) {
        return Some((None, k as i64, false));
    }
    if !(cfg.wrap_guard || cfg.wrap_guard_ends) {
        return None;
    }
    let gb = f.guest_base;
    let inner = match f.insts[addr.0 as usize].op {
        _ if gb == 0 => addr,
        Op::Bin(BinOp::Add, z, c) if konst(f, c) == Some(gb) => z,
        Op::Bin(BinOp::Add, c, z) if konst(f, c) == Some(gb) => z,
        _ => return None,
    };
    let Op::Cast(Cast::Zext, t) = f.insts[inner.0 as usize].op else {
        return None;
    };
    if f.insts[t.0 as usize].ty != Ty::I32 {
        return None;
    }
    let mut cur = t;
    let mut off32 = 0u32;
    for _ in 0..8 {
        match f.insts[cur.0 as usize].op {
            Op::Cast(Cast::Trunc, a) if f.insts[a.0 as usize].ty == Ty::I64 => {
                let mut a_cur = a;
                for _ in 0..8 {
                    match f.insts[a_cur.0 as usize].op {
                        Op::Bin(BinOp::Add, x, c) => {
                            if let Some(k) = konst(f, c) {
                                off32 = off32.wrapping_add(k as u32);
                                a_cur = x;
                            } else if let Some(k) = konst(f, x) {
                                off32 = off32.wrapping_add(k as u32);
                                a_cur = c;
                            } else {
                                break;
                            }
                        }
                        Op::Bin(BinOp::Sub, x, c) => {
                            if let Some(k) = konst(f, c) {
                                off32 = off32.wrapping_sub(k as u32);
                                a_cur = x;
                            } else {
                                break;
                            }
                        }
                        _ => break,
                    }
                }
                return Some((Some(a_cur), i64::from(off32 as i32), true));
            }
            Op::Bin(BinOp::Add, x, c) => {
                if let Some(k) = konst(f, c) {
                    off32 = off32.wrapping_add(k as u32);
                    cur = x;
                } else if let Some(k) = konst(f, x) {
                    off32 = off32.wrapping_add(k as u32);
                    cur = c;
                } else {
                    break;
                }
            }
            Op::Bin(BinOp::Sub, x, c) => {
                if let Some(k) = konst(f, c) {
                    off32 = off32.wrapping_sub(k as u32);
                    cur = x;
                } else {
                    break;
                }
            }
            _ => break,
        }
    }
    Some((Some(cur), i64::from(off32 as i32), true))
}

/// Single-block SSA address anchoring (linear table of `<= 8` anchors):
/// when `>= 2` accesses within [`GVN_WINDOW`] guest instructions share variable
/// term `X` (or constant base) with large offsets `|C_i| >= 256` that do not
/// already fold into the access and `delta = C_i - C_0` fits immediate
/// displacement, rewrite `addr_i` to `anchor + delta` so `addr_mode` folds it
/// into `[xAnchor, #delta]`. In `Mode::X86`, variable-base anchoring is strictly
/// gated on `cfg.wrap_guard || cfg.wrap_guard_ends` and
/// `-256 <= delta && delta + bytes <= WRAP_GUARD`.
fn anchor_addresses(f: &mut Func, s: &mut Scratch, cfg: Cfg) -> bool {
    #[derive(Clone, Copy)]
    struct Anchor {
        var: Option<Value>,
        off: i64,
        wrap32: bool,
        addr: Value,
        guest_idx: u32,
    }

    let mut has_backedge: Option<bool> = None;
    let mut changed = false;
    let mut new_insts = empty(&mut s.anchor_insts);

    for bi in 0..f.blocks.len() {
        let len = f.blocks[bi].insts.len();
        if len < 2 {
            continue;
        }
        let mut anchors = [Anchor {
            var: None,
            off: 0,
            wrap32: false,
            addr: Value(0),
            guest_idx: 0,
        }; 8];
        let mut n_anchors = 0usize;
        let mut guest_idx = 0u32;
        let mut blk_changed = false;
        new_insts.clear();

        for pos in 0..len {
            let v = f.blocks[bi].insts[pos];
            let op = f.insts[v.0 as usize].op;
            if matches!(op, Op::GuestPc(_)) {
                guest_idx += 1;
                if blk_changed {
                    new_insts.push(v);
                }
                continue;
            }
            let access = match op {
                Op::Load { addr, ord, .. }
                    if matches!(ord, Ordering::Plain | Ordering::Tso | Ordering::TsoSplit) =>
                {
                    let ty = f.insts[v.0 as usize].ty;
                    let bytes = if ty == Ty::V128 { 16 } else { ty.bits() / 8 };
                    let plain = ord == Ordering::Plain;
                    Some((addr, bytes, plain, true))
                }
                Op::Store {
                    addr, v: val, ord, ..
                } if matches!(ord, Ordering::Plain | Ordering::Tso | Ordering::TsoSplit) => {
                    let ty = f.insts[val.0 as usize].ty;
                    let bytes = if ty == Ty::V128 { 16 } else { ty.bits() / 8 };
                    let plain = ord == Ordering::Plain;
                    Some((addr, bytes, plain, false))
                }
                _ => None,
            };
            if let Some((addr, bytes, plain, is_load)) = access
                && let Some((var, off, wrap32)) = parse_anchor_addr(f, addr, cfg)
            {
                // Preserve pure constant `PROOF_READONLY_PAGE` `Plain` loads inside
                // loops so `select_hoist_ro_loads` can still hoist them to preheader.
                let skip_ro_const = var.is_none()
                    && is_load
                    && plain
                    && !f.provenance.is_empty()
                    && *has_backedge.get_or_insert_with(|| {
                        f.blocks.iter().any(|b| {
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
                    })
                    && f.provenance
                        .iter()
                        .any(|r| r.value == v && r.why == Provenance::Proof(PROOF_READONLY_PAGE));
                let needs_anchor = if var.is_none() {
                    !skip_ro_const && (off as u64) >= 256
                } else {
                    off.unsigned_abs() >= 256 && !anchor_off_fits(off, bytes, plain)
                };
                // Only rewrite when the original address costs >= 2 ALU/const insns
                // (32-bit wrapped base, pure constant, or 64-bit non-`imm12` disp);
                // still record single-`imm12` accesses as anchors so a nearby
                // non-`imm12` access (e.g. `0x2000` followed by `0x2004`) reuses them.
                let worth_rewrite = wrap32 || var.is_none() || !opt_imm12(off.unsigned_abs());
                if needs_anchor {
                    let mut matched: Option<(Value, i64)> = None;
                    if worth_rewrite {
                        for a in &anchors[..n_anchors] {
                            if a.var != var
                                || a.wrap32 != wrap32
                                || guest_idx.saturating_sub(a.guest_idx) > GVN_WINDOW
                            {
                                continue;
                            }
                            let delta = if wrap32 {
                                i64::from((off as u32).wrapping_sub(a.off as u32) as i32)
                            } else {
                                off.wrapping_sub(a.off)
                            };
                            if delta == 0 || !anchor_off_fits(delta, bytes, plain) {
                                continue;
                            }
                            if wrap32
                                && (delta < -256
                                    || delta + i64::from(bytes) > crate::WRAP_GUARD as i64)
                            {
                                continue;
                            }
                            matched = Some((a.addr, delta));
                            break;
                        }
                    }
                    if let Some((anchor_addr, delta)) = matched {
                        if !blk_changed {
                            blk_changed = true;
                            new_insts.extend_from_slice(&f.blocks[bi].insts[..pos]);
                        }
                        let (bin_op, mag) = if delta < 0 {
                            (BinOp::Sub, (-delta) as u64)
                        } else {
                            (BinOp::Add, delta as u64)
                        };
                        let k_val = Value(f.insts.len() as u32);
                        f.insts.push(crate::ir::InstData {
                            op: Op::Const(mag),
                            ty: Ty::I64,
                        });
                        let new_addr = Value(f.insts.len() as u32);
                        f.insts.push(crate::ir::InstData {
                            op: Op::Bin(bin_op, anchor_addr, k_val),
                            ty: Ty::I64,
                        });
                        match &mut f.insts[v.0 as usize].op {
                            Op::Load { addr: a, .. } | Op::Store { addr: a, .. } => {
                                *a = new_addr;
                            }
                            _ => unreachable!(),
                        }
                        new_insts.push(k_val);
                        new_insts.push(new_addr);
                        new_insts.push(v);
                        changed = true;
                        continue;
                    } else if n_anchors < anchors.len() {
                        anchors[n_anchors] = Anchor {
                            var,
                            off,
                            wrap32,
                            addr,
                            guest_idx,
                        };
                        n_anchors += 1;
                    }
                }
            }
            if blk_changed {
                new_insts.push(v);
            }
        }
        if blk_changed {
            core::mem::swap(&mut f.blocks[bi].insts, &mut new_insts);
        }
    }

    s.anchor_insts = new_insts;
    changed
}

/// SimplifyCFG for degenerate diamonds: when `BrIf { then, els }` has both
/// arms trivially jumping to the same target with identical arguments (for
/// instance after folding a no-op arm like `add rax, 0` once dead flags are
/// eliminated), replace `BrIf` with `Br`, prune unreachable blocks, and merge
/// single-predecessor `Br` continuations.
fn fold_trivial_brif(f: &mut Func, s: &mut Scratch) -> bool {
    let nb = f.blocks.len();
    if nb < 3 {
        return false;
    }
    let mut changed = false;
    for bi in 0..nb {
        let Some(Term::BrIf { then, els, .. }) = f.blocks[bi].term else {
            continue;
        };
        let (ti, ei) = (then.0 as usize, els.0 as usize);
        if ti == ei {
            f.blocks[bi].term = Some(Term::Br(then, Vec::new()));
            changed = true;
            continue;
        }
        let trivial_br = |idx: usize| -> Option<(crate::ir::Block, &[Value])> {
            let blk = &f.blocks[idx];
            if !blk.params.is_empty()
                || !blk
                    .insts
                    .iter()
                    .all(|&v| matches!(f.insts[v.0 as usize].op, Op::GuestPc(_)))
                || f.x87_exit(crate::ir::Block(idx as u32)).is_some()
            {
                return None;
            }
            match &blk.term {
                Some(Term::Br(t, args)) => Some((*t, args.as_slice())),
                _ => None,
            }
        };
        let trivial_exit = |idx: usize| -> Option<&Term> {
            let blk = &f.blocks[idx];
            if !blk.params.is_empty()
                || !blk
                    .insts
                    .iter()
                    .all(|&v| matches!(f.insts[v.0 as usize].op, Op::GuestPc(_)))
                || f.x87_exit(crate::ir::Block(idx as u32)).is_some()
            {
                return None;
            }
            match &blk.term {
                Some(
                    t @ Term::Exit {
                        kind: ExitKind::Direct { .. },
                        ..
                    },
                ) => Some(t),
                _ => None,
            }
        };
        if let (Some(t1), Some(t2)) = (trivial_exit(ti), trivial_exit(ei))
            && t1 == t2
        {
            f.blocks[bi].term = Some(Term::Br(then, Vec::new()));
            changed = true;
            continue;
        }
        let replacement = match (trivial_br(ti), trivial_br(ei)) {
            (Some((t1, a1)), Some((t2, a2))) if t1 == t2 && a1 == a2 => Some((t1, a1.to_vec())),
            (Some((t1, a1)), None) if t1 == els && a1.is_empty() => Some((els, Vec::new())),
            (None, Some((t2, a2))) if t2 == then && a2.is_empty() => Some((then, Vec::new())),
            _ => None,
        };
        if let Some((target, args)) = replacement {
            f.blocks[bi].term = Some(Term::Br(target, args));
            changed = true;
        }
    }
    if !changed {
        return false;
    }

    // Merge single-predecessor unconditional `Br(succ, args)` continuations
    // (preserving forward numbering and eliminating redundant join params).
    loop {
        let nb = f.blocks.len();
        s.brif_pred_cnt.clear();
        s.brif_pred_cnt.resize(nb, 0);
        s.brif_reach.clear();
        s.brif_reach.resize(nb, false);
        s.brif_stack.clear();
        s.brif_stack.push(0);
        s.brif_reach[0] = true;
        while let Some(bi) = s.brif_stack.pop() {
            if let Some(t) = &f.blocks[bi].term {
                for succ in t.succs() {
                    let si = succ.0 as usize;
                    s.brif_pred_cnt[si] += 1;
                    if !s.brif_reach[si] {
                        s.brif_reach[si] = true;
                        s.brif_stack.push(si);
                    }
                }
            }
        }
        let mut merged = false;
        for bi in 0..nb {
            if !s.brif_reach[bi] {
                continue;
            }
            let Some((target, args_len)) = (match &f.blocks[bi].term {
                Some(Term::Br(target, args)) => Some((*target, args.len())),
                _ => None,
            }) else {
                continue;
            };
            let ti = target.0 as usize;
            if ti == 0
                || ti == bi
                || s.brif_pred_cnt[ti] != 1
                || f.blocks[ti].params.len() != args_len
                || f.x87_exit(crate::ir::Block(bi as u32)).is_some()
                || f.x87_exit(target).is_some()
            {
                continue;
            }
            let Some(Term::Br(_, args)) = f.blocks[bi].term.take() else {
                unreachable!();
            };
            let params = core::mem::take(&mut f.blocks[ti].params);
            if !params.is_empty() {
                let subst = |v: Value| -> Value {
                    params.iter().position(|&p| p == v).map_or(v, |k| args[k])
                };
                for inst in &mut f.insts {
                    map_op_args(&mut inst.op, subst);
                }
                for blk in &mut f.blocks {
                    if let Some(t) = &mut blk.term {
                        map_term_uses(t, subst);
                    }
                }
                for (_, st) in &mut f.snapshots {
                    map_exit_state(st, subst);
                }
                for (_, xs) in &mut f.x87_exits {
                    map_x87_snapshot(xs, subst);
                }
            }
            let mut insts = core::mem::take(&mut f.blocks[ti].insts);
            let term = f.blocks[ti].term.take();
            f.blocks[bi].insts.append(&mut insts);
            f.blocks[bi].term = term;
            merged = true;
            break;
        }
        if !merged {
            break;
        }
    }

    // Compact reachable blocks in place and remap `Block` indices everywhere.
    let nb = f.blocks.len();
    s.brif_reach.clear();
    s.brif_reach.resize(nb, false);
    s.brif_stack.clear();
    s.brif_stack.push(0);
    s.brif_reach[0] = true;
    while let Some(bi) = s.brif_stack.pop() {
        if let Some(t) = &f.blocks[bi].term {
            for succ in t.succs() {
                let si = succ.0 as usize;
                if !s.brif_reach[si] {
                    s.brif_reach[si] = true;
                    s.brif_stack.push(si);
                }
            }
        }
    }
    s.brif_remap.clear();
    s.brif_remap.resize(nb, u32::MAX);
    let mut write_idx = 0usize;
    for bi in 0..nb {
        if s.brif_reach[bi] {
            s.brif_remap[bi] = write_idx as u32;
            if write_idx != bi {
                f.blocks.swap(write_idx, bi);
            }
            write_idx += 1;
        }
    }
    f.blocks.truncate(write_idx);
    let remap = &s.brif_remap;
    for blk in &mut f.blocks {
        match &mut blk.term {
            Some(Term::Br(t, _)) => *t = crate::ir::Block(remap[t.0 as usize]),
            Some(Term::BrIf { then, els, .. }) => {
                *then = crate::ir::Block(remap[then.0 as usize]);
                *els = crate::ir::Block(remap[els.0 as usize]);
            }
            _ => {}
        }
    }
    for inst in &mut f.insts {
        if let Op::Param(b, i) = inst.op {
            let nb_id = remap[b.0 as usize];
            if nb_id != u32::MAX {
                inst.op = Op::Param(crate::ir::Block(nb_id), i);
            }
        }
    }
    f.x87_exits.retain_mut(|(b, _)| {
        let nb_id = remap[b.0 as usize];
        if nb_id != u32::MAX {
            *b = crate::ir::Block(nb_id);
            true
        } else {
            false
        }
    });
    true
}

/// True when `v` (`Ty::Flags`) is guaranteed to have `CF == 0`:
/// - `FlagOp::Logic` (`AND`/`OR`/`XOR`/`TEST`) always clears `CF`.
/// - `FlagOp::Add` with either operand `0` never carries.
/// - `FlagOp::Sub` with RHS `0` never borrows.
/// - `FlagsMerge` / `FlagsSel` / `Param` whose relevant incoming sources all have `CF == 0`.
fn flags_cf_is_zero(f: &Func, v: Value, depth: u32) -> bool {
    match f.insts[v.0 as usize].op {
        Op::Flags {
            op: FlagOp::Logic, ..
        } => true,
        Op::Flags {
            op: FlagOp::Add,
            a,
            b,
            ..
        } => konst(f, a) == Some(0) || konst(f, b) == Some(0),
        Op::Flags {
            op: FlagOp::Sub, b, ..
        } => konst(f, b) == Some(0),
        Op::FlagsMerge { mask, new, old } if depth > 0 => {
            if mask.has(crate::ir::Flag::Cf) {
                flags_cf_is_zero(f, new, depth - 1)
            } else {
                flags_cf_is_zero(f, old, depth - 1)
            }
        }
        Op::FlagsSel { new, old, .. } if depth > 0 => {
            flags_cf_is_zero(f, new, depth - 1) && flags_cf_is_zero(f, old, depth - 1)
        }
        Op::Param(b, i) if depth > 0 => {
            let mut any = false;
            for blk in &f.blocks {
                let Some(t) = &blk.term else { continue };
                let arg = match t {
                    Term::Br(to, args) if *to == b => args.get(i as usize).copied(),
                    _ if t.succs().any(|s| s == b) => return false,
                    _ => continue,
                };
                match arg {
                    Some(a) if a == v => {}
                    Some(a) if flags_cf_is_zero(f, a, depth - 1) => any = true,
                    _ => return false,
                }
            }
            any
        }
        _ => false,
    }
}

/// Decouple `FlagsMerge { mask: !CF, new, old }` (e.g. `inc`/`dec` preserving
/// `CF`) from dead flag producers and `Ty::Flags` join parameters whenever
/// `old` provably produces `CF == 0`. Replacing `old` with a zero-dependency
/// `FlagOp::Logic` lets DCE remove dead `Ty::Flags` block params, unlock
/// `cbz`/`tbz` branch fusion, and keep in-region loops on the backward-`cbnz`
/// yield path.
fn fold_const_cf_merges(f: &mut Func) {
    let not_cf = crate::ir::FlagSet(crate::ir::FlagSet::ALL.0 & !crate::ir::FlagSet::CF.0);
    let mut zero_cf: Option<Value> = None;
    let n = f.insts.len();
    for vi in 0..n {
        let Op::FlagsMerge { mask, new, old } = f.insts[vi].op else {
            continue;
        };
        if mask != not_cf {
            continue;
        }
        // Only rewrite when `old` is a Param, merge/select, or non-Logic op;
        // a direct `FlagOp::Logic` (like `test; dec`) is already decoupled.
        if matches!(
            f.insts[old.0 as usize].op,
            Op::Flags {
                op: FlagOp::Logic,
                ..
            }
        ) {
            continue;
        }
        if !flags_cf_is_zero(f, old, 4) {
            continue;
        }
        let zfl = *zero_cf.get_or_insert_with(|| {
            let z = f.make(Op::Const(0), Ty::I64);
            let fl = f.make(
                Op::Flags {
                    op: FlagOp::Logic,
                    a: z,
                    b: z,
                    r: z,
                },
                Ty::Flags,
            );
            // Insert right after Block(0)'s prologue entry reads so `z`/`fl`
            // dominate every instruction in every block (including Block(0)).
            let pos = f.blocks[0]
                .insts
                .iter()
                .position(|&v| {
                    !matches!(
                        f.insts[v.0 as usize].op,
                        Op::GetReg(_)
                            | Op::GetXmm(_)
                            | Op::GetYmmHi(_)
                            | Op::GetFlags
                            | Op::GetX87Home(_)
                    )
                })
                .unwrap_or(f.blocks[0].insts.len());
            f.blocks[0].insts.insert(pos, fl);
            f.blocks[0].insts.insert(pos, z);
            fl
        });
        f.insts[vi].op = Op::FlagsMerge {
            mask,
            new,
            old: zfl,
        };
    }
}

/// Incoming flags DAGs a join may clone (all joins together).
const DEFER_CLONES: usize = 16;
/// Joins with more predecessors keep their flags param.
const DEFER_PREDS: usize = 4;
/// Values a join's incoming flags need that it can't rebuild (an arm's
/// load, a param of a block that doesn't dominate it), passed as params.
const DEFER_LEAVES: usize = 2;
/// Joins whose params plus leaves would pass more values keep their flags
/// param (the selector and leaves stay live to the last snapshot): i386
/// keeps 8 guest GPRs in host registers, x64 all 16.
const DEFER_PARAMS: [usize; 2] = [4, 6];
/// Recovery stubs that may rebuild one deferred join's flags (cold code).
const DEFER_STUBS: usize = 3;
/// Instructions a deferral must save beyond its moves (RA reshuffles at the join).
const DEFER_MARGIN: u32 = 0;

/// Join flags only fault snapshots read: the exact EFLAGS a fault in the
/// join block reports before the next flag write. Instead of materialising
/// them (NZCV + PF/AF bytes) on every incoming edge, each edge passes a
/// selector (`mov w, #k`) and the snapshot reads
/// `FlagsSel(sel, A', FlagsSel(sel ^ 1, B', ...))`, where `A'`, `B'` are the
/// incoming flags rebuilt in the join from values that dominate it, plus at
/// most [`DEFER_LEAVES`] integer values passed as params (`0` on edges where
/// they don't exist: those edges never select flags that read them). Only a
/// recovery stub computes them. Flags any hot code reads (a `Cond`, an exit,
/// `FlagsBits`, a later join's demand) keep the param.
fn defer_join_flags(f: &mut Func, s: &mut Scratch) -> bool {
    let nb = f.blocks.len();
    let n = f.insts.len();
    if nb < 3
        || !f
            .blocks
            .iter()
            .any(|b| b.params.iter().any(|&p| f.ty(p) == Ty::Flags))
    {
        return false;
    }
    // Predecessors; the frontend numbers blocks so every edge goes forward.
    let mut preds = core::mem::take(&mut s.df_preds);
    preds.resize_with(nb, Vec::new);
    for p in &mut preds[..nb] {
        p.clear();
    }
    for (bi, b) in f.blocks.iter().enumerate() {
        let mut ok = true;
        let mut add = |t: crate::ir::Block, preds: &mut Vec<Vec<usize>>| {
            if (t.0 as usize) <= bi || t.0 as usize >= nb {
                ok = false;
            } else {
                preds[t.0 as usize].push(bi);
            }
        };
        match &b.term {
            Some(Term::Br(t, _)) => add(*t, &mut preds),
            Some(Term::BrIf { then, els, .. }) => {
                add(*then, &mut preds);
                add(*els, &mut preds);
            }
            Some(Term::Exit { .. }) => {}
            None => {
                s.df_preds = preds;
                return false;
            }
        }
        if !ok {
            s.df_preds = preds;
            return false;
        }
    }
    let mut idom = filled(&mut s.df_idom, nb, 0usize);
    for b in 1..nb {
        let Some((&p0, rest)) = preds[b].split_first() else {
            s.df_preds = preds;
            s.df_idom = idom;
            return false;
        };
        let mut d = p0;
        for &p in rest {
            let mut x = p;
            while x != d {
                if x > d {
                    x = idom[x];
                } else {
                    d = idom[d];
                }
            }
        }
        idom[b] = d;
    }
    let dominates = |a: usize, mut b: usize| {
        while b > a {
            b = idom[b];
        }
        b == a
    };
    let mut def_block = filled(&mut s.df_def_block, n, u32::MAX);
    for (bi, b) in f.blocks.iter().enumerate() {
        for &v in b.params.iter().chain(&b.insts) {
            def_block[v.0 as usize] = bi as u32;
        }
    }

    // Flags values anything but a snapshot or cold trap-only block reads.
    // Respects `state.flags_live` so dead exit flags do not pin join flags hot.
    fn is_cold_trap(f: &Func, bi: usize) -> bool {
        bi > 0
            && f.blocks[bi].insts.is_empty()
            && f.blocks[bi].params.is_empty()
            && matches!(
                f.blocks[bi].term,
                Some(Term::Exit {
                    kind: ExitKind::Trap { .. },
                    ..
                })
            )
    }
    let mut hot = filled(&mut s.df_hot, n, false);
    for bi in (0..nb).rev() {
        if is_cold_trap(f, bi) {
            continue;
        }
        let b = &f.blocks[bi];
        if let Some(Term::Exit { state, .. }) = &b.term
            && state.flags_live.0 != 0
            && let Some(fl) = state.flags
        {
            hot[fl.0 as usize] = true;
        }
        for &v in b.insts.iter().rev() {
            match f.op(v) {
                Op::FlagsMerge { new, old, .. } | Op::FlagsSel { new, old, .. } => {
                    if hot[v.0 as usize] {
                        hot[new.0 as usize] = true;
                        hot[old.0 as usize] = true;
                    }
                }
                op => op.for_each_arg(|a| {
                    if f.ty(a) == Ty::Flags {
                        hot[a.0 as usize] = true;
                    }
                }),
            }
        }
        for (pi, &p) in b.params.iter().enumerate() {
            if !hot[p.0 as usize] {
                continue;
            }
            for &pred in &preds[bi] {
                if let Some(Term::Br(_, args)) = &f.blocks[pred].term {
                    hot[args[pi].0 as usize] = true;
                }
            }
        }
    }

    // Flags that reach another join's param: deferring them would make that
    // edge materialise the whole select chain.
    let mut to_join = filled(&mut s.df_to_join, n, false);
    for bi in (0..nb).rev() {
        let b = &f.blocks[bi];
        if let Some(Term::Br(_, args)) = &b.term {
            for &a in args {
                to_join[a.0 as usize] = true;
            }
        }
        for &v in b.insts.iter().rev() {
            if let Op::FlagsMerge { new, old, .. } | Op::FlagsSel { new, old, .. } = f.op(v)
                && to_join[v.0 as usize]
            {
                to_join[new.0 as usize] = true;
                to_join[old.0 as usize] = true;
            }
        }
    }

    let has_set_mxcsr = f
        .blocks
        .iter()
        .any(|b| b.insts.iter().any(|&v| matches!(f.op(v), Op::SetMxcsr(_))));
    let mut changed = false;
    for (j, pj) in preds[..nb].iter().enumerate().skip(1) {
        let Some(pi) = f.blocks[j]
            .params
            .iter()
            .position(|&p| f.ty(p) == Ty::Flags && !hot[p.0 as usize] && !to_join[p.0 as usize])
        else {
            continue;
        };
        let p = f.blocks[j].params[pi];
        let np = pj.len();
        let max_params = DEFER_PARAMS[usize::from(f.x86)];
        if !(2..=DEFER_PREDS).contains(&np) || f.blocks[j].params.len() > max_params {
            continue;
        }
        // Every recovery stub (or cold trap block) that reads them rebuilds them.
        let trap_stubs = (1..nb)
            .filter(|&bi| {
                is_cold_trap(f, bi)
                    && matches!(
                        &f.blocks[bi].term,
                        Some(Term::Exit { state, .. })
                            if state.flags_live.0 != 0
                                && state.flags.is_some_and(|fl| reads_flags(f, fl, p))
                    )
            })
            .count();
        let stubs = f
            .snapshots
            .iter()
            .filter(|(_, st)| st.flags.is_some_and(|fl| reads_flags(f, fl, p)))
            .count()
            + trap_stubs;
        if stubs > DEFER_STUBS {
            continue;
        }
        s.df_args.clear();
        for &pred in pj {
            match &f.blocks[pred].term {
                Some(Term::Br(_, a)) => s.df_args.push(a[pi]),
                _ => break,
            }
        }
        if s.df_args.len() != np {
            continue;
        }
        // Dry run: every arg rebuilds from dominating values within budget.
        let def = |v: Value| def_block.get(v.0 as usize).copied().unwrap_or(u32::MAX) as usize;
        let avail = |v: Value| def(v) < nb && dominates(def(v), j);
        s.df_seen.clear();
        s.df_leaves.clear();
        if !s.df_args.iter().all(|&a| {
            clonable(
                f,
                a,
                !has_set_mxcsr,
                &avail,
                &mut s.df_seen,
                &mut s.df_leaves,
            ) && s.df_seen.len() <= DEFER_CLONES
        }) || s.df_leaves.iter().any(|&l| def(l) >= nb)
            || f.blocks[j].params.len() + s.df_leaves.len() > max_params
        {
            continue;
        }
        // Worth it: the flags the edges would build cost more than the moves.
        let build: u32 = s.df_args.iter().map(|&a| edge_flag_cost(f, a)).sum();
        let moves = (np * (1 + 2 * s.df_leaves.len())) as u32;
        if build < moves + DEFER_MARGIN {
            continue;
        }
        // Leaves arrive as params: the value where it dominates the edge, else 0.
        let block = crate::ir::Block(j as u32);
        s.df_memo.clear();
        s.df_zeros.clear();
        for li in 0..s.df_leaves.len() {
            let l = s.df_leaves[li];
            let ty = f.ty(l);
            let lp = f.add_param(block, ty);
            s.df_memo.push((l, lp));
            for &pred in pj {
                let a = if dominates(def(l), pred) {
                    l
                } else if ty == Ty::V128 {
                    let z0 = f.push(crate::ir::Block(0), Op::Const(0), Ty::I64);
                    s.df_zeros.push(z0);
                    let z = f.push(crate::ir::Block(0), Op::VFromInt(z0), Ty::V128);
                    s.df_zeros.push(z);
                    z
                } else {
                    let z = f.push(crate::ir::Block(0), Op::Const(0), ty);
                    s.df_zeros.push(z);
                    z
                };
                if let Some(Term::Br(_, args)) = &mut f.blocks[pred].term {
                    args.push(a);
                }
            }
        }
        // Rebuild, then chain the distinct incoming flags behind the selector.
        s.df_new_insts.clear();
        s.df_groups.clear();
        s.df_sel_of.clear();
        for ai in 0..s.df_args.len() {
            let a = s.df_args[ai];
            let c = rebuild(f, a, &avail, &mut s.df_memo, &mut s.df_new_insts);
            let k = s.df_groups.iter().position(|&g| g == c).unwrap_or_else(|| {
                s.df_groups.push(c);
                s.df_groups.len() - 1
            });
            s.df_sel_of.push(k as u64);
        }
        s.df_consts.clear();
        let fs = if s.df_groups.len() == 1 {
            s.df_groups[0]
        } else {
            let sel = f.add_param(block, Ty::I32);
            for k in 0..s.df_groups.len() as u64 {
                s.df_consts
                    .push(f.push(crate::ir::Block(0), Op::Const(k), Ty::I32));
            }
            for (&pred, &k) in pj.iter().zip(&s.df_sel_of) {
                if let Some(Term::Br(_, a)) = &mut f.blocks[pred].term {
                    a.push(s.df_consts[k as usize]);
                }
            }
            let mut v = *s.df_groups.last().unwrap_or(&p);
            for k in (0..s.df_groups.len() - 1).rev() {
                let count = if k == 0 {
                    sel
                } else {
                    let x = f.make(Op::Bin(BinOp::Xor, sel, s.df_consts[k]), Ty::I32);
                    s.df_new_insts.push(x);
                    x
                };
                v = f.make(
                    Op::FlagsSel {
                        count,
                        new: v,
                        old: s.df_groups[k],
                    },
                    Ty::Flags,
                );
                s.df_new_insts.push(v);
            }
            v
        };
        let orig_len = f.blocks[j].insts.len();
        let add_len = s.df_new_insts.len();
        f.blocks[j].insts.extend_from_slice(&s.df_new_insts);
        f.blocks[j].insts.rotate_right(add_len);
        debug_assert_eq!(f.blocks[j].insts.len(), orig_len + add_len);
        let sub = |a: Value| if a == p { fs } else { a };
        for b in &mut f.blocks {
            for &v in &b.insts {
                map_op_args(&mut f.insts[v.0 as usize].op, sub);
            }
            if let Some(t) = &mut b.term {
                map_term_uses(t, sub);
            }
        }
        for (_, snap) in &mut f.snapshots {
            map_exit_state(snap, sub);
        }
        // New values live in `j`, the constants in the entry block.
        def_block.resize(f.insts.len(), j as u32);
        for &c in s.df_consts.iter().chain(&s.df_zeros) {
            def_block[c.0 as usize] = 0;
        }
        hot.resize(f.insts.len(), false);
        changed = true;
    }
    s.df_preds = preds;
    s.df_idom = idom;
    s.df_def_block = def_block;
    s.df_hot = hot;
    s.df_to_join = to_join;
    changed
}

/// The flags value supplying `flag` for `f`, through merges (as `Lower::src`).
fn flag_src(f: &Func, mut v: Value, flag: crate::ir::Flag) -> Value {
    while let Op::FlagsMerge { mask, new, old } = f.op(v) {
        v = if mask.has(flag) { new } else { old };
    }
    v
}

/// Roughly how many instructions an edge spends writing flags `v` in the exit
/// format (PF and AF bytes, NZCV) — what [`defer_join_flags`] saves per edge.
fn edge_flag_cost(f: &Func, v: Value) -> u32 {
    use crate::ir::Flag;
    let kind = |s: Value| match f.op(s) {
        Op::Flags { op, .. } => Some(op),
        _ => None,
    };
    if matches!(f.op(v), Op::FlagsSel { .. }) {
        return 8;
    }
    let pf = match kind(flag_src(f, v, Flag::Pf)) {
        Some(FlagOp::Mul) | None => 0,
        Some(FlagOp::FCmp { .. } | FlagOp::FCmpCold { .. }) => 5,
        Some(_) => 1,
    };
    let af = match kind(flag_src(f, v, Flag::Af)) {
        Some(FlagOp::Add | FlagOp::Sub | FlagOp::Adc | FlagOp::Sbb) => 3,
        Some(FlagOp::Raw) => 1,
        _ => 0,
    };
    let mut srcs = [Value(0); 4];
    let mut n_srcs = 0usize;
    for fl in [Flag::Zf, Flag::Sf, Flag::Cf, Flag::Of] {
        let s = flag_src(f, v, fl);
        if !srcs[..n_srcs].contains(&s) {
            srcs[n_srcs] = s;
            n_srcs += 1;
        }
    }
    // One producer is usually still in NZCV at the edge: free in the exit
    // format (C = CF) for add/logic, a `cfinv` otherwise. Each other source
    // is a recompute + `cset` + `rmif`.
    let nzcv = match kind(srcs[0]) {
        Some(FlagOp::Add | FlagOp::Logic) => 0,
        _ => 1,
    };
    pf + af + nzcv + 3 * (n_srcs as u32 - 1)
}

/// Flags value `v` takes some of its flags from `p` (through merges and selects).
fn reads_flags(f: &Func, v: Value, p: Value) -> bool {
    let mut work = [Value(0); 64];
    let mut sp = 1usize;
    work[0] = v;
    let mut steps = 0;
    while sp > 0 {
        sp -= 1;
        let x = work[sp];
        steps += 1;
        if x == p || steps > 64 {
            return true;
        }
        if let Op::FlagsMerge { new, old, .. } | Op::FlagsSel { new, old, .. } = f.op(x) {
            if sp + 2 > work.len() {
                return true;
            }
            work[sp] = new;
            work[sp + 1] = old;
            sp += 2;
        }
    }
    false
}

/// Integer ops a recovery stub can recompute without touching NZCV or memory.
fn pure_int(op: Op) -> bool {
    match op {
        Op::Const(_) | Op::Cast(..) | Op::Extract(..) | Op::Extr { .. } | Op::Insert { .. } => true,
        Op::Un(u, _) => !matches!(u, UnOp::Popcnt),
        Op::Bin(b, ..) => !matches!(b, BinOp::Udiv | BinOp::Sdiv | BinOp::Urem | BinOp::Srem),
        _ => false,
    }
}

/// Flags producers whose flags are a pure function of `(a, b, r)`.
fn pure_flags(op: FlagOp, allow_fcmp: bool) -> bool {
    match op {
        FlagOp::Adc | FlagOp::Sbb => false,
        FlagOp::FCmp { .. } | FlagOp::FCmpCold { .. } => allow_fcmp,
        _ => true,
    }
}

/// `v` can be rebuilt from values `avail` accepts and up to [`DEFER_LEAVES`]
/// integer/V128 `leaves`; `seen` collects the nodes to clone.
fn clonable(
    f: &Func,
    v: Value,
    allow_fcmp: bool,
    avail: &dyn Fn(Value) -> bool,
    seen: &mut Vec<Value>,
    leaves: &mut Vec<Value>,
) -> bool {
    if avail(v) || seen.contains(&v) || leaves.contains(&v) {
        return true;
    }
    let ty = f.ty(v);
    let op = f.op(v);
    let ok = match op {
        Op::Flags {
            op: op_f @ (FlagOp::FCmp { .. } | FlagOp::FCmpCold { .. } | FlagOp::PTest),
            ..
        } => pure_flags(op_f, allow_fcmp),
        Op::Flags { op, .. } => pure_flags(op, allow_fcmp),
        Op::FlagsMerge { .. } | Op::FlagsSel { .. } => true,
        _ => ty.is_int() && pure_int(op) && op.args().all(|a| f.ty(a).is_int()),
    };
    if !ok {
        if (ty.is_int() || ty == Ty::V128) && leaves.len() < DEFER_LEAVES {
            leaves.push(v);
            return true;
        }
        return false;
    }
    if seen.len() >= DEFER_CLONES {
        return false;
    }
    seen.push(v);
    op.args()
        .all(|a| clonable(f, a, allow_fcmp, avail, seen, leaves))
}

/// A copy of `v` built from available values (after [`clonable`] said yes).
fn rebuild(
    f: &mut Func,
    v: Value,
    avail: &dyn Fn(Value) -> bool,
    memo: &mut Vec<(Value, Value)>,
    out: &mut Vec<Value>,
) -> Value {
    if avail(v) {
        return v;
    }
    if let Some(&(_, c)) = memo.iter().find(|(o, _)| *o == v) {
        return c;
    }
    let mut op = f.op(v);
    let ty = f.ty(v);
    let args: Vec<Value> = op.args().collect();
    let new: Vec<Value> = args
        .iter()
        .map(|&a| rebuild(f, a, avail, memo, out))
        .collect();
    map_op_args(&mut op, |a| {
        let k = args.iter().position(|&x| x == a).unwrap_or(0);
        new.get(k).copied().unwrap_or(a)
    });
    // Cloned float compares are read ONLY by cold recovery stubs: emit `FCmpCold`
    // (`has_effect() == false`, quiet `fcmp`) so the hot join block never runs `fcmp(e)`.
    if let Op::Flags {
        op: FlagOp::FCmp { esz, .. },
        a,
        b,
        r,
    } = op
    {
        op = Op::Flags {
            op: FlagOp::FCmpCold { esz },
            a,
            b,
            r,
        };
    }
    let c = f.make(op, ty);
    out.push(c);
    memo.push((v, c));
    c
}

/// Sink cold-only x87 compare-and-branch (`fnstsw ax; test ah, k; jcc`) diamond
/// join parameters (`RAX`, `EFLAGS`, `FSW` condition bits) from predecessor edges
/// into the join block so `X87Cmp`, `GetX87Ioc`, `fnstsw ax`, and `test ah` stay
/// off the hot path and materialise only inside cold recovery stubs.
fn defer_cold_x87_joins(f: &mut Func, s: &mut Scratch) -> bool {
    let nb = f.blocks.len();
    let n = f.insts.len();
    if nb < 3
        || !f.blocks.iter().any(|b| !b.params.is_empty())
        || !f.insts.iter().any(|i| matches!(i.op, Op::X87Cmp { .. }))
        || f.insts.iter().any(|i| {
            matches!(
                i.op,
                Op::SetX87Ctrl(crate::ir::X87Ctrl::Fsw, _) | Op::X87LeaveFp
            )
        })
    {
        return false;
    }

    let mut preds = core::mem::take(&mut s.df_preds);
    preds.resize_with(nb, Vec::new);
    for p in &mut preds[..nb] {
        p.clear();
    }
    for (bi, b) in f.blocks.iter().enumerate() {
        let mut ok = true;
        let mut add = |t: crate::ir::Block, preds: &mut Vec<Vec<usize>>| {
            if (t.0 as usize) <= bi || t.0 as usize >= nb {
                ok = false;
            } else {
                preds[t.0 as usize].push(bi);
            }
        };
        match &b.term {
            Some(Term::Br(t, _)) => add(*t, &mut preds),
            Some(Term::BrIf { then, els, .. }) => {
                add(*then, &mut preds);
                add(*els, &mut preds);
            }
            Some(Term::Exit { .. }) => {}
            None => {
                s.df_preds = preds;
                return false;
            }
        }
        if !ok {
            s.df_preds = preds;
            return false;
        }
    }
    let mut idom = filled(&mut s.df_idom, nb, 0usize);
    for b in 1..nb {
        let Some((&p0, rest)) = preds[b].split_first() else {
            s.df_preds = preds;
            s.df_idom = idom;
            return false;
        };
        let mut d = p0;
        for &p in rest {
            let mut x = p;
            while x != d {
                if x > d {
                    x = idom[x];
                } else {
                    d = idom[d];
                }
            }
        }
        idom[b] = d;
    }
    let dominates = |a: usize, mut b: usize| {
        while b > a {
            b = idom[b];
        }
        b == a
    };
    let mut def_block = filled(&mut s.df_def_block, n, u32::MAX);
    for (bi, b) in f.blocks.iter().enumerate() {
        for &v in b.params.iter().chain(&b.insts) {
            def_block[v.0 as usize] = bi as u32;
        }
    }

    // Exact hot liveness across all SSA values (excluding `f.snapshots` and
    // `f.x87_snapshots`; conservatively keeping all `Term::Exit` & `f.x87_exits` hot).
    let mut hot = filled(&mut s.df_hot, n, false);
    let mut work = core::mem::take(&mut s.work);
    work.clear();
    let mark = |v: Value, hot: &mut [bool], work: &mut Vec<u32>| {
        let idx = v.0 as usize;
        if idx < hot.len() && !hot[idx] {
            hot[idx] = true;
            work.push(v.0);
        }
    };
    for b in &f.blocks {
        for &v in &b.insts {
            if f.insts[v.0 as usize].op.has_effect() {
                mark(v, &mut hot, &mut work);
            }
        }
        if let Some(t) = &b.term {
            match t {
                Term::BrIf { cond, .. } => mark(*cond, &mut hot, &mut work),
                Term::Exit { kind, state } => {
                    match *kind {
                        ExitKind::Indirect(v)
                        | ExitKind::CallIndirect { target: v, .. }
                        | ExitKind::Ret(v) => mark(v, &mut hot, &mut work),
                        ExitKind::CallDirect { ret, .. } => mark(ret, &mut hot, &mut work),
                        _ => {}
                    }
                    if let ExitKind::CallIndirect { ret, .. } = *kind {
                        mark(ret, &mut hot, &mut work);
                    }
                    for v in state.gpr.iter().flatten() {
                        mark(*v, &mut hot, &mut work);
                    }
                    for v in state.xmm.iter().flatten() {
                        mark(*v, &mut hot, &mut work);
                    }
                    for v in state.ymm_hi.iter().flatten() {
                        mark(*v, &mut hot, &mut work);
                    }
                    if state.flags_live.0 != 0
                        && let Some(fl) = state.flags
                    {
                        mark(fl, &mut hot, &mut work);
                    }
                    for v in state.x87.iter().flatten() {
                        mark(*v, &mut hot, &mut work);
                    }
                }
                Term::Br(..) => {}
            }
        }
    }
    for (_, xs) in &f.x87_exits {
        if let Some(v) = xs.fsw {
            mark(v, &mut hot, &mut work);
        }
        if let Some(v) = xs.ftw {
            mark(v, &mut hot, &mut work);
        }
        if let Some(v) = xs.fip {
            mark(v, &mut hot, &mut work);
        }
        if let Some(v) = xs.mmx_mask {
            mark(v, &mut hot, &mut work);
        }
        for &(_, v) in &xs.st {
            mark(v, &mut hot, &mut work);
        }
    }
    while let Some(vi) = work.pop() {
        if let Op::Param(b, idx) = f.insts[vi as usize].op {
            for &pred in &preds[b.0 as usize] {
                if let Some(Term::Br(_, args)) = &f.blocks[pred].term
                    && let Some(&a) = args.get(idx as usize)
                {
                    mark(a, &mut hot, &mut work);
                }
            }
        } else {
            f.insts[vi as usize]
                .op
                .for_each_arg(|a| mark(a, &mut hot, &mut work));
        }
    }

    fn uses_x87_ioc(f: &Func, v: Value, depth: u32) -> bool {
        match f.insts[v.0 as usize].op {
            Op::GetX87Ioc => true,
            op if depth > 0 => op.args().any(|a| uses_x87_ioc(f, a, depth - 1)),
            _ => false,
        }
    }
    fn from_x87_cmp_any(f: &Func, v: Value, depth: u32) -> bool {
        match f.insts[v.0 as usize].op {
            Op::X87Cmp { .. } => true,
            op if depth > 0 => op.args().any(|a| from_x87_cmp_any(f, a, depth - 1)),
            _ => false,
        }
    }
    fn same_unifiable_op(o0: Op, o1: Op) -> bool {
        match (o0, o1) {
            (Op::Const(a), Op::Const(b)) => a == b,
            (Op::Bin(a, ..), Op::Bin(b, ..)) => a == b && pure_int(o0),
            (Op::Un(a, _), Op::Un(b, _)) => a == b && pure_int(o0),
            (Op::Cast(a, _), Op::Cast(b, _)) => a == b,
            (Op::Extract(_, l0), Op::Extract(_, l1)) => l0 == l1,
            (Op::Extr { lsb: l0, .. }, Op::Extr { lsb: l1, .. }) => l0 == l1,
            (Op::Insert { lsb: l0, .. }, Op::Insert { lsb: l1, .. }) => l0 == l1,
            (Op::Flags { op: a, .. }, Op::Flags { op: b, .. }) => a == b && pure_flags(a, false),
            (Op::X87Cmp { signal: s0, .. }, Op::X87Cmp { signal: s1, .. }) => s0 == s1,
            (Op::GetX87Ioc, Op::GetX87Ioc) => true,
            _ => false,
        }
    }
    fn unify_check(
        f: &Func,
        a0: Value,
        a1: Value,
        avail: &dyn Fn(Value) -> bool,
        visited: &mut Vec<(Value, Value)>,
        leaves: &mut Vec<(Value, Value)>,
    ) -> bool {
        if a0 == a1 && avail(a0) {
            return true;
        }
        if visited.contains(&(a0, a1)) || leaves.contains(&(a0, a1)) {
            return true;
        }
        if f.ty(a0) != f.ty(a1) {
            return false;
        }
        let (o0, o1) = (f.op(a0), f.op(a1));
        if same_unifiable_op(o0, o1) {
            if visited.len() >= 32 {
                return false;
            }
            visited.push((a0, a1));
            let args0: Vec<Value> = o0.args().collect();
            let args1: Vec<Value> = o1.args().collect();
            if args0.len() != args1.len() {
                return false;
            }
            for (x0, x1) in args0.into_iter().zip(args1) {
                if !unify_check(f, x0, x1, avail, visited, leaves) {
                    return false;
                }
            }
            true
        } else if f.ty(a0).is_int() && leaves.len() < 4 {
            leaves.push((a0, a1));
            true
        } else {
            false
        }
    }
    fn unify_build(
        f: &mut Func,
        a0: Value,
        a1: Value,
        avail: &dyn Fn(Value) -> bool,
        memo: &mut Vec<((Value, Value), Value)>,
        out: &mut Vec<Value>,
    ) -> Value {
        if a0 == a1 && avail(a0) {
            return a0;
        }
        if let Some(&(_, r)) = memo.iter().find(|&&(k, _)| k == (a0, a1)) {
            return r;
        }
        let mut op = f.op(a0);
        let ty = f.ty(a0);
        let args0: Vec<Value> = f.op(a0).args().collect();
        let args1: Vec<Value> = f.op(a1).args().collect();
        let mut built = Vec::with_capacity(args0.len());
        for (x0, x1) in args0.iter().copied().zip(args1.iter().copied()) {
            built.push(unify_build(f, x0, x1, avail, memo, out));
        }
        let mut ai = 0usize;
        map_op_args(&mut op, |_| {
            let v = built[ai];
            ai += 1;
            v
        });
        let r = f.make(op, ty);
        out.push(r);
        memo.push(((a0, a1), r));
        r
    }

    let mut changed = false;
    for (j, pj) in preds[..nb].iter().enumerate().skip(1) {
        if pj.len() != 2 {
            continue;
        }
        let (p0, p1) = (pj[0], pj[1]);
        let (Some(Term::Br(t0, a0_vec)), Some(Term::Br(t1, a1_vec))) =
            (&f.blocks[p0].term, &f.blocks[p1].term)
        else {
            continue;
        };
        if t0.0 as usize != j || t1.0 as usize != j {
            continue;
        }
        let cold_idx: Vec<usize> = f.blocks[j]
            .params
            .iter()
            .enumerate()
            .filter_map(|(pi, &p)| {
                if hot[p.0 as usize] {
                    return None;
                }
                let (x0, x1) = (a0_vec[pi], a1_vec[pi]);
                (from_x87_cmp_any(f, x0, 12) || from_x87_cmp_any(f, x1, 12)).then_some(pi)
            })
            .collect();
        if cold_idx.is_empty() {
            continue;
        }

        // If any cold param depends on `Op::GetX87Ioc`, verify every snapshot
        // that reads it (directly or transitively) lies inside block `j` before
        // block `j`'s first x87 FP op so deferred `FPSR.IOC` reads stay bit-exact.
        let ioc_params: Vec<Value> = cold_idx
            .iter()
            .filter_map(|&pi| {
                let (x0, x1) = (a0_vec[pi], a1_vec[pi]);
                (uses_x87_ioc(f, x0, 12) || uses_x87_ioc(f, x1, 12))
                    .then_some(f.blocks[j].params[pi])
            })
            .collect();
        if !ioc_params.is_empty() {
            // Compute transitive closure of values derived from `ioc_params`.
            let mut tainted = alloc::vec![false; f.insts.len()];
            for &p in &ioc_params {
                tainted[p.0 as usize] = true;
            }
            for b in &f.blocks {
                for &v in &b.insts {
                    if f.insts[v.0 as usize]
                        .op
                        .args()
                        .any(|a| tainted[a.0 as usize])
                    {
                        tainted[v.0 as usize] = true;
                    }
                }
            }
            // Collect all `GuestPc`s in block `j` strictly before the first x87 FP op.
            let mut safe_pcs: Vec<u64> = Vec::new();
            let mut cur_pc: Option<u64> = None;
            let mut hit_fp = false;
            for &v in &f.blocks[j].insts {
                match f.insts[v.0 as usize].op {
                    Op::GuestPc(pc) => {
                        cur_pc = Some(pc);
                        if !hit_fp {
                            safe_pcs.push(pc);
                        }
                    }
                    Op::X87Bin { .. }
                    | Op::X87Cmp { .. }
                    | Op::X87CmpCond { .. }
                    | Op::X87Un { .. } => {
                        if let Some(pc) = cur_pc
                            && !hit_fp
                        {
                            // A fault on this instruction happens BEFORE its x87 FP op runs.
                            let _ = pc;
                        }
                        hit_fp = true;
                    }
                    _ => {}
                }
            }
            let snap_uses_tainted = |st: &crate::ir::ExitState| {
                st.gpr.iter().flatten().any(|v| tainted[v.0 as usize])
                    || st.xmm.iter().flatten().any(|v| tainted[v.0 as usize])
                    || st.ymm_hi.iter().flatten().any(|v| tainted[v.0 as usize])
                    || st.flags.is_some_and(|v| tainted[v.0 as usize])
            };
            let x87_snap_uses_tainted = |xs: &X87Snapshot| {
                xs.fsw.is_some_and(|v| tainted[v.0 as usize])
                    || xs.ftw.is_some_and(|v| tainted[v.0 as usize])
                    || xs.fip.is_some_and(|v| tainted[v.0 as usize])
                    || xs.mmx_mask.is_some_and(|v| tainted[v.0 as usize])
                    || xs.st.iter().any(|&(_, v)| tainted[v.0 as usize])
            };
            let ok_snaps = f
                .snapshots
                .iter()
                .all(|(pc, st)| !snap_uses_tainted(st) || safe_pcs.contains(pc))
                && f.x87_snapshots
                    .iter()
                    .all(|(pc, xs)| !x87_snap_uses_tainted(xs) || safe_pcs.contains(pc));
            if !ok_snaps {
                continue;
            }
        }

        let def = |v: Value| def_block.get(v.0 as usize).copied().unwrap_or(u32::MAX) as usize;
        // Every `Op::X87Cmp` being sunk off a predecessor's hot path can set
        // `FSW.IE` (via `FPSR.IOC`) on NaN operands even when `AX` is overwritten.
        // Only allow sinking it if the same predecessor still executes an
        // equivalent hot `X87CmpCond` or hot `X87Cmp` on the exact same operands
        // (e.g. `fcomp; fnstsw ax; test ah, 0x44; jp`).
        fn all_x87_cmps_shadowed(
            f: &Func,
            v: Value,
            pred: usize,
            hot: &[bool],
            def_block: &[u32],
            depth: u32,
        ) -> bool {
            match f.insts[v.0 as usize].op {
                Op::X87Cmp { a, b, signal } => {
                    if hot[v.0 as usize] || def_block[v.0 as usize] as usize != pred {
                        return true;
                    }
                    f.blocks[pred].insts.iter().any(|&iv| {
                        hot[iv.0 as usize]
                            && match f.insts[iv.0 as usize].op {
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
                                    ((ha == a && hb == b) || (ha == b && hb == a))
                                        && (!signal || hsig)
                                }
                                _ => false,
                            }
                    })
                }
                op if depth > 0 => op
                    .args()
                    .all(|arg| all_x87_cmps_shadowed(f, arg, pred, hot, def_block, depth - 1)),
                _ => true,
            }
        }
        if cold_idx.iter().any(|&pi| {
            !all_x87_cmps_shadowed(f, a0_vec[pi], p0, &hot, &def_block, 12)
                || !all_x87_cmps_shadowed(f, a1_vec[pi], p1, &hot, &def_block, 12)
        }) {
            continue;
        }
        let avail = |v: Value| def(v) < nb && dominates(def(v), j);
        let mut visited: Vec<(Value, Value)> = Vec::new();
        let mut leaves: Vec<(Value, Value)> = Vec::new();
        let mut ok = true;
        for &pi in &cold_idx {
            if !unify_check(f, a0_vec[pi], a1_vec[pi], &avail, &mut visited, &mut leaves) {
                ok = false;
                break;
            }
        }
        let max_params = DEFER_PARAMS[usize::from(f.x86)];
        let final_params = f.blocks[j].params.len() - cold_idx.len() + leaves.len();
        if !ok || final_params > max_params {
            continue;
        }

        // Materialise leaf params and rebuild the cold x87 expressions at the top of `j`.
        let block = crate::ir::Block(j as u32);
        let mut memo: Vec<((Value, Value), Value)> =
            Vec::with_capacity(visited.len() + leaves.len());
        for &(l0, l1) in &leaves {
            let lp = f.add_param(block, f.ty(l0));
            memo.push(((l0, l1), lp));
            if let Some(Term::Br(_, args)) = &mut f.blocks[p0].term {
                args.push(l0);
            }
            if let Some(Term::Br(_, args)) = &mut f.blocks[p1].term {
                args.push(l1);
            }
        }
        let old_pairs: Vec<(Value, Value, Value)> = cold_idx
            .iter()
            .map(|&pi| {
                let p = f.blocks[j].params[pi];
                let x0 = match &f.blocks[p0].term {
                    Some(Term::Br(_, a)) => a[pi],
                    _ => unreachable!(),
                };
                let x1 = match &f.blocks[p1].term {
                    Some(Term::Br(_, a)) => a[pi],
                    _ => unreachable!(),
                };
                (p, x0, x1)
            })
            .collect();
        let mut new_insts: Vec<Value> = Vec::new();
        let mut remap: Vec<(Value, Value)> = Vec::with_capacity(old_pairs.len());
        for &(old_p, x0, x1) in &old_pairs {
            let rebuilt = unify_build(f, x0, x1, &avail, &mut memo, &mut new_insts);
            remap.push((old_p, rebuilt));
        }
        let add_len = new_insts.len();
        f.blocks[j].insts.extend_from_slice(&new_insts);
        f.blocks[j].insts.rotate_right(add_len);

        let sub = |a: Value| remap.iter().find(|&&(o, _)| o == a).map_or(a, |&(_, r)| r);
        for b in &mut f.blocks {
            for &v in &b.insts {
                map_op_args(&mut f.insts[v.0 as usize].op, sub);
            }
            if let Some(t) = &mut b.term {
                map_term_uses(t, sub);
            }
        }
        for (_, st) in &mut f.snapshots {
            map_exit_state(st, sub);
        }
        for (_, xs) in &mut f.x87_snapshots {
            map_x87_snapshot(xs, sub);
        }
        for (_, xs) in &mut f.x87_exits {
            map_x87_snapshot(xs, sub);
        }

        // Drop replaced cold params from `j` and both predecessors, renumbering remaining `Op::Param`.
        let keep: Vec<bool> = (0..f.blocks[j].params.len())
            .map(|pi| !cold_idx.contains(&pi))
            .collect();
        let mut k = 0usize;
        f.blocks[j].params.retain(|_| {
            let r = keep[k];
            k += 1;
            r
        });
        for (new_idx, &pv) in f.blocks[j].params.iter().enumerate() {
            f.insts[pv.0 as usize].op = Op::Param(block, new_idx as u32);
        }
        for &pred in &[p0, p1] {
            if let Some(Term::Br(_, args)) = &mut f.blocks[pred].term {
                let mut k = 0usize;
                args.retain(|_| {
                    let r = keep[k];
                    k += 1;
                    r
                });
            }
        }
        // Grow `hot` and `def_block` so subsequent joins in the same pass see valid indices.
        hot.resize(f.insts.len(), false);
        def_block.resize(f.insts.len(), j as u32);
        changed = true;
    }

    s.df_preds = preds;
    s.df_idom = idom;
    s.df_def_block = def_block;
    s.df_hot = hot;
    s.work = work;
    changed
}

/// Remove dead instructions and dead/trivial block parameters across the DAG.
pub fn dce(f: &mut Func) {
    dce_with(f, &mut Scratch::default());
}

fn dce_with(f: &mut Func, s: &mut Scratch) {
    let nb = f.blocks.len();
    let n = f.insts.len();
    if nb == 0 || n == 0 {
        return;
    }

    // Precompute incoming `Term::Br` predecessors for every block (without
    // truncating outer rows so inner `Vec` capacities stay warm across compiles).
    let mut br_preds: Vec<Vec<usize>> = core::mem::take(&mut s.br_preds);
    if br_preds.len() < nb {
        br_preds.resize_with(nb, Vec::new);
    }
    for row in &mut br_preds[..nb] {
        row.clear();
    }
    for (bi, b) in f.blocks.iter().enumerate() {
        if let Some(Term::Br(t, _)) = &b.term
            && (t.0 as usize) < nb
        {
            br_preds[t.0 as usize].push(bi);
        }
    }

    // 1. Collapse trivial block params (all incoming `Br` edges pass the same
    //    value) in topological order so cascading diamonds simplify completely.
    let mut subst: Vec<Value> = identity(&mut s.subst, n);
    let mut any_trivial = false;
    for (bi, preds) in br_preds[..nb].iter().enumerate() {
        if f.blocks[bi].params.is_empty() || preds.is_empty() {
            continue;
        }
        for (pi, &p) in f.blocks[bi].params.iter().enumerate() {
            let mut same: Option<Value> = None;
            let mut ok = true;
            for &pred in preds {
                let Some(Term::Br(_, args)) = &f.blocks[pred].term else {
                    ok = false;
                    break;
                };
                let a = subst[args[pi].0 as usize];
                if a == p {
                    continue;
                }
                match same {
                    None => same = Some(a),
                    Some(prev) if prev == a => {}
                    Some(_) => {
                        ok = false;
                        break;
                    }
                }
            }
            if ok && let Some(target) = same {
                subst[p.0 as usize] = target;
                any_trivial = true;
            }
        }
    }
    if any_trivial {
        for b in &mut f.blocks {
            for &v in &b.insts {
                map_op_args(&mut f.insts[v.0 as usize].op, |a| subst[a.0 as usize]);
            }
            if let Some(t) = &mut b.term {
                map_term_uses(t, |a| subst[a.0 as usize]);
            }
        }
        for (_, snap) in &mut f.snapshots {
            map_exit_state(snap, |a| subst[a.0 as usize]);
        }
        for (_, xs) in &mut f.x87_snapshots {
            map_x87_snapshot(xs, |a| subst[a.0 as usize]);
        }
        for (_, xs) in &mut f.x87_exits {
            map_x87_snapshot(xs, |a| subst[a.0 as usize]);
        }
    }

    // 2. Cross-block liveness worklist: block params and `Term::Br` args are
    //    only live when the param itself is used (kills dead flags across merges).
    let mut live = filled(&mut s.live, n, false);
    let mut work: Vec<u32> = empty(&mut s.work);
    for b in &f.blocks {
        for &v in &b.insts {
            if f.op(v).has_effect() {
                work.push(v.0);
            }
        }
        match &b.term {
            Some(Term::Br(..)) | None => {}
            Some(t) => t.for_each_use(|a| work.push(a.0)),
        }
    }
    // A fault writes the guest state before its instruction back.
    for (_, s) in &f.snapshots {
        s.for_each(|a| work.push(a.0));
    }
    for (_, xs) in &f.x87_snapshots {
        xs.for_each(|a| work.push(a.0));
    }
    for (_, xs) in &f.x87_exits {
        xs.for_each(|a| work.push(a.0));
    }
    while let Some(v) = work.pop() {
        if core::mem::replace(&mut live[v as usize], true) {
            continue;
        }
        match f.insts[v as usize].op {
            Op::Param(b, pi) => {
                for &pred in &br_preds[b.0 as usize] {
                    if let Some(Term::Br(_, args)) = &f.blocks[pred].term
                        && let Some(&a) = args.get(pi as usize)
                    {
                        work.push(a.0);
                    }
                }
            }
            op => op.for_each_arg(|a| work.push(a.0)),
        }
    }
    // Keep any `Op::X87Cmp` whose sticky `FPSR.IOC` (`FSW.IE`) side effect on NaN
    // is not already covered by an equivalent live `X87Cmp` / `X87CmpCond` in the
    // same block (with matching operands and at least as strong `signal`).
    for b in &f.blocks {
        for (idx, &v) in b.insts.iter().enumerate() {
            if live[v.0 as usize] {
                continue;
            }
            let Op::X87Cmp { a, b: rhs, signal } = f.insts[v.0 as usize].op else {
                continue;
            };
            let limit = b.insts[idx + 1..]
                .iter()
                .position(|&iv| matches!(f.insts[iv.0 as usize].op, Op::GetX87Ioc))
                .map_or(b.insts.len(), |off| idx + 1 + off);
            let shadowed = b.insts[..limit].iter().any(|&iv| {
                live[iv.0 as usize]
                    && match f.insts[iv.0 as usize].op {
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
                            ((ha == a && hb == rhs) || (ha == rhs && hb == a)) && (!signal || hsig)
                        }
                        _ => false,
                    }
            });
            if !shadowed {
                work.push(v.0);
                while let Some(w) = work.pop() {
                    if core::mem::replace(&mut live[w as usize], true) {
                        continue;
                    }
                    match f.insts[w as usize].op {
                        Op::Param(pb, pi) => {
                            for &pred in &br_preds[pb.0 as usize] {
                                if let Some(Term::Br(_, args)) = &f.blocks[pred].term
                                    && let Some(&arg) = args.get(pi as usize)
                                {
                                    work.push(arg.0);
                                }
                            }
                        }
                        op => op.for_each_arg(|arg| work.push(arg.0)),
                    }
                }
            }
        }
    }

    // 3. Prune dead params and their incoming `Term::Br` args in place,
    //    renumbering surviving `Op::Param(b, idx)` slots (0 fresh Vec allocs).
    let mut keep = empty(&mut s.dce_keep);
    for (bi, preds) in br_preds[..nb].iter().enumerate() {
        if f.blocks[bi].params.is_empty() {
            continue;
        }
        keep.clear();
        keep.extend(f.blocks[bi].params.iter().map(|p| live[p.0 as usize]));
        if keep.iter().all(|&k| k) {
            continue;
        }
        let mut w = 0usize;
        for (i, &k) in keep.iter().enumerate() {
            if k {
                let p = f.blocks[bi].params[i];
                f.insts[p.0 as usize].op = Op::Param(crate::ir::Block(bi as u32), w as u32);
                f.blocks[bi].params[w] = p;
                w += 1;
            }
        }
        f.blocks[bi].params.truncate(w);
        for &pred in preds {
            if let Some(Term::Br(_, args)) = &mut f.blocks[pred].term {
                let mut aw = 0usize;
                for (i, &k) in keep.iter().enumerate().take(args.len()) {
                    if k {
                        args[aw] = args[i];
                        aw += 1;
                    }
                }
                args.truncate(aw);
            }
        }
    }
    for b in &mut f.blocks {
        b.insts.retain(|v| live[v.0 as usize]);
    }
    s.br_preds = br_preds;
    s.subst = subst;
    s.live = live;
    s.work = work;
    s.dce_keep = keep;
}

/// Drop `f.snapshots` entries for guest instructions whose accesses were all
/// eliminated (e.g. forwarded `Plain` loads), so DCE can free their inputs.
fn prune_snapshots(f: &mut Func, s: &mut Scratch) -> bool {
    if f.snapshots.is_empty() && f.x87_snapshots.is_empty() {
        return false;
    }
    let before = f.snapshots.len() + f.x87_snapshots.len();
    let mut active = empty(&mut s.active);
    let mut pc = f.pc;
    for b in &f.blocks {
        for &v in &b.insts {
            match f.insts[v.0 as usize].op {
                Op::GuestPc(p) => pc = p,
                op if op.is_access() => active.push(pc),
                _ => {}
            }
        }
    }
    active.sort_unstable();
    active.dedup();
    f.snapshots.retain(|(p, _)| active.binary_search(p).is_ok());
    f.x87_snapshots
        .retain(|(p, _)| active.binary_search(p).is_ok());
    s.active = active;
    f.snapshots.len() + f.x87_snapshots.len() != before
}

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
enum KeyArg {
    Val(u32),
    Const(u64),
}

#[derive(Clone, Copy, PartialEq, Eq, Hash)]
enum GvnKey {
    ReadHost(u8),
    Const(u8, u64),
    Bin(u8, u8, KeyArg, KeyArg),
    Un(u8, u8, KeyArg),
    Cast(u8, u8, KeyArg),
    Extract(u8, KeyArg, u8),
    Extr(u8, KeyArg, KeyArg, u8),
    /// The inserted value's width too: `insert x, 0:i8` != `insert x, 0:i16`.
    Insert(u8, KeyArg, KeyArg, u8, u8),
    Icmp(u8, u8, KeyArg, KeyArg),
    Select(u8, KeyArg, KeyArg, KeyArg),
    VBin(u16, KeyArg, KeyArg),
    VFromInt(KeyArg),
    VToInt(u8, KeyArg),
    VZext64(KeyArg),
    VLaneToInt(KeyArg, u8),
    VGetLane(KeyArg, u8, u8),
    VShiftImm(u8, u8, KeyArg, u8),
    VByteShift(bool, KeyArg, u8),
    VMovMask(u8, KeyArg),
    VBroadcast(u8, KeyArg),
    VShuffle(u8, KeyArg, KeyArg, [u8; 8]),
    VSha256Rnds2(KeyArg, KeyArg, KeyArg),
}

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum MemAddr {
    Const(u64),
    BaseOff(u32, i64),
    /// i386 `zext32(base + inner) + outer` (`outer`: `guest_base`); `inner`
    /// is the signed 32-bit displacement ([`Cfg::tso_forward`] only).
    Wrap32(u32, i64, i64),
}

#[derive(Clone, Copy)]
struct MemEntry {
    val: Value,
    size: i64,
    /// True iff provenance proved this slot cannot be modified by another thread
    /// (`PROOF_LOCAL_STACK` or `PROOF_READONLY_PAGE`; with [`Cfg::tso_forward`]
    /// also `PROOF_FRAME_SLOT`/`PROOF_FRAME_DERIVED`).
    proven_private: bool,
    /// True iff `PROOF_READONLY_PAGE`: immutable across stores, atomics, and fences.
    readonly: bool,
    /// A `Tso` load may reuse it: it comes from a `Tso` access or a proven-private
    /// one. A relaxed (unproven `Plain`) access may have read or written out of
    /// order, so a `Tso` load can't take its value.
    tso_ok: bool,
    /// True iff this entry came from a byte-split `Ordering::TsoSplit` load
    /// (never cross-width forwarded into an atomic `Ordering::Tso` narrow load).
    split_load: bool,
    /// Ordered loads seen before it was recorded ([`Cfg::tso_forward`]): a
    /// `Tso` load reuses it only if no ordered load ran since.
    epoch: u32,
    guest_idx: u32,
}

enum Simp {
    Keep,
    Replace(Value),
    SetOp(Op),
    /// Rewrite `v` to `Op::Bin(bin, x, Const(k))` (reassociating chained constant `Add`/`Sub`).
    BinConst(BinOp, Value, u64),
}

fn ty_id(ty: Ty) -> u8 {
    match ty {
        Ty::Unit => 0,
        Ty::B1 => 1,
        Ty::I8 => 2,
        Ty::I16 => 3,
        Ty::I32 => 4,
        Ty::I64 => 5,
        Ty::Flags => 6,
        Ty::V128 => 7,
    }
}

fn vop_id(op: VOp) -> u16 {
    match op {
        VOp::And => 0,
        VOp::AndNot => 1,
        VOp::Or => 2,
        VOp::Xor => 3,
        VOp::Add(e) => 0x0100 | e as u16,
        VOp::Sub(e) => 0x0200 | e as u16,
        VOp::AddSat { signed, esz } => 0x0300 | (u16::from(signed) << 4) | esz as u16,
        VOp::SubSat { signed, esz } => 0x0400 | (u16::from(signed) << 4) | esz as u16,
        VOp::CmpEq(e) => 0x0500 | e as u16,
        VOp::CmpGt(e) => 0x0600 | e as u16,
        VOp::MulLo(e) => 0x0700 | e as u16,
        VOp::MulHi { signed } => 0x0800 | u16::from(signed),
        VOp::MulUDq => 0x0900,
        VOp::MAddWd => 0x0a00,
        VOp::SadBw => 0x0b00,
        VOp::Avg(e) => 0x0c00 | e as u16,
        VOp::Min { signed, esz } => 0x0d00 | (u16::from(signed) << 4) | esz as u16,
        VOp::Max { signed, esz } => 0x0e00 | (u16::from(signed) << 4) | esz as u16,
        VOp::UnpackLo(e) => 0x0f00 | e as u16,
        VOp::UnpackHi(e) => 0x1000 | e as u16,
        VOp::PackSs(e) => 0x1100 | e as u16,
        VOp::PackUs(e) => 0x1200 | e as u16,
        VOp::Shift(s, e) => 0x1300 | ((s as u16) << 4) | e as u16,
        VOp::Shufb => 0x1400,
        VOp::HAdd(e) => 0x1500 | e as u16,
        VOp::HSub(e) => 0x1600 | e as u16,
        VOp::HAddSw => 0x1700,
        VOp::HSubSw => 0x1800,
        VOp::Abs(e) => 0x1900 | e as u16,
        VOp::Sign(e) => 0x1a00 | e as u16,
        VOp::MulHrsw => 0x1b00,
        VOp::MulSDq => 0x1c00,
        VOp::MAddUbsw => 0x1d00,
        VOp::ShiftVar(s, e) => 0x1e00 | ((s as u16) << 4) | e as u16,
        VOp::PermilPs => 0x1f00,
        VOp::PermilPd => 0x2000,
        VOp::AesEnc => 0x2100,
        VOp::AesEncLast => 0x2200,
        VOp::AesDec => 0x2300,
        VOp::AesDecLast => 0x2400,
        VOp::AesImc => 0x2500,
        VOp::AesKeyGenAssist(imm) => 0x2600 | imm as u16,
        VOp::Pclmul(sel) => 0x2700 | sel as u16,
        VOp::Sha1Rnds4(func) => 0x2800 | func as u16,
        VOp::Sha1NextE => 0x2900,
        VOp::Sha1Msg1 => 0x2a00,
        VOp::Sha1Msg2 => 0x2b00,
        VOp::Sha256Msg1 => 0x2c00,
        VOp::Sha256Msg2 => 0x2d00,
    }
}

/// True if `c` fits in a single `movz`/`movn` ARM64 instruction (cheap to
/// rematerialise, so we avoid extending its register live range via GVN).
fn fits_one_mov(c: u64, ty: Ty) -> bool {
    let w = if ty == Ty::I64 { 64 } else { 32 };
    let v = if w == 32 { c & 0xffff_ffff } else { c };
    let inv = if w == 32 { (!v) & 0xffff_ffff } else { !v };
    let single_chunk = |x: u64| {
        if x == 0 {
            return true;
        }
        for shift in [0u32, 16, 32, 48] {
            if shift < w && (x & !(0xffffu64 << shift)) == 0 {
                return true;
            }
        }
        false
    };
    single_chunk(v) || single_chunk(inv)
}

fn sext(c: u64, ty: Ty) -> i64 {
    let sh = 64 - ty.bits();
    ((c << sh) as i64) >> sh
}

fn eval_bin(op: BinOp, x: u64, y: u64, ty: Ty) -> Option<u64> {
    let bits = ty.bits();
    let mask = ty.mask();
    let x = x & mask;
    let y = y & mask;
    let res = match op {
        BinOp::Add => x.wrapping_add(y),
        BinOp::Sub => x.wrapping_sub(y),
        BinOp::And => x & y,
        BinOp::Or => x | y,
        BinOp::Xor => x ^ y,
        BinOp::Mul => x.wrapping_mul(y),
        BinOp::Umulh => (((x as u128) * (y as u128)) >> 64) as u64,
        BinOp::Smulh => (((x as i64 as i128) * (y as i64 as i128)) >> 64) as u64,
        BinOp::Shl => {
            if y >= bits as u64 {
                0
            } else {
                x.wrapping_shl(y as u32)
            }
        }
        BinOp::Lshr => {
            if y >= bits as u64 {
                0
            } else {
                x.wrapping_shr(y as u32)
            }
        }
        BinOp::Ashr => {
            let k = (y.min((bits - 1) as u64)) as u32;
            (sext(x, ty) >> k) as u64
        }
        BinOp::Rotl => {
            let r = (y % bits as u64) as u32;
            if r == 0 {
                x
            } else {
                (x << r) | (x >> (bits - r))
            }
        }
        BinOp::Rotr => {
            let r = (y % bits as u64) as u32;
            if r == 0 {
                x
            } else {
                (x >> r) | (x << (bits - r))
            }
        }
        BinOp::Udiv => {
            if y == 0 {
                return None;
            }
            x / y
        }
        BinOp::Urem => {
            if y == 0 {
                return None;
            }
            x % y
        }
        BinOp::Sdiv => {
            let sx = sext(x, ty);
            let sy = sext(y, ty);
            let min_s = -1i64 << (bits - 1);
            if sy == 0 || (sx == min_s && sy == -1) {
                return None;
            }
            (sx / sy) as u64
        }
        BinOp::Srem => {
            let sx = sext(x, ty);
            let sy = sext(y, ty);
            let min_s = -1i64 << (bits - 1);
            if sy == 0 || (sx == min_s && sy == -1) {
                return None;
            }
            (sx % sy) as u64
        }
    };
    Some(res & mask)
}

fn eval_un(op: UnOp, x: u64, ty: Ty) -> u64 {
    let mask = ty.mask();
    let x = x & mask;
    let res = match op {
        UnOp::Neg => x.wrapping_neg(),
        UnOp::Not => !x,
        UnOp::Bswap => match ty {
            Ty::I32 => (x as u32).swap_bytes() as u64,
            _ => x.swap_bytes(),
        },
        UnOp::Clz => match ty {
            Ty::I32 => (x as u32).leading_zeros() as u64,
            _ => x.leading_zeros() as u64,
        },
        UnOp::Rbit => match ty {
            Ty::I32 => (x as u32).reverse_bits() as u64,
            _ => x.reverse_bits(),
        },
        UnOp::Popcnt => match ty {
            Ty::I32 => (x as u32).count_ones() as u64,
            _ => x.count_ones() as u64,
        },
    };
    res & mask
}

fn eval_icmp(cc: IntCc, x: u64, y: u64, ty: Ty) -> bool {
    let m = ty.mask();
    let (ux, uy) = (x & m, y & m);
    let (sx, sy) = (sext(ux, ty), sext(uy, ty));
    match cc {
        IntCc::Eq => ux == uy,
        IntCc::Ne => ux != uy,
        IntCc::Ult => ux < uy,
        IntCc::Ule => ux <= uy,
        IntCc::Ugt => ux > uy,
        IntCc::Uge => ux >= uy,
        IntCc::Slt => sx < sy,
        IntCc::Sle => sx <= sy,
        IntCc::Sgt => sx > sy,
        IntCc::Sge => sx >= sy,
    }
}

fn konst(f: &Func, v: Value) -> Option<u64> {
    match f.insts[v.0 as usize].op {
        Op::Const(c) => Some(c),
        _ => None,
    }
}

/// `v` is computed from an `X87Cmp` result through at most `depth` pure
/// integer ops (the `fnstsw ax` status word).
fn from_x87_cmp(f: &Func, v: Value, depth: u32) -> bool {
    match f.insts[v.0 as usize].op {
        Op::X87Cmp { .. } => true,
        Op::Bin(_, a, b) if depth > 0 => {
            from_x87_cmp(f, a, depth - 1) || from_x87_cmp(f, b, depth - 1)
        }
        Op::Cast(_, a) if depth > 0 => from_x87_cmp(f, a, depth - 1),
        _ => false,
    }
}

/// `v` (an `I64`) has bits `[63:32]` zero: a zero extension from at most 32
/// bits, a constant or mask that fits, or a join parameter every edge passes
/// such a value to (`depth` bounds the walk through joins).
fn hi32_zero(f: &Func, v: Value, depth: u32) -> bool {
    if f.insts[v.0 as usize].ty != Ty::I64 {
        return false;
    }
    match f.insts[v.0 as usize].op {
        Op::Const(c) => c <= u64::from(u32::MAX),
        Op::GetReg(Gpr(r)) if f.x86 && r != 4 => true,
        Op::Cast(Cast::Zext, x) => f.insts[x.0 as usize].ty.bits() <= 32,
        Op::Insert { base, v: x, lsb } if depth > 0 => {
            f.insts[x.0 as usize].ty.bits() + u32::from(lsb) <= 32 && hi32_zero(f, base, depth - 1)
        }
        Op::Bin(BinOp::And, x, y) => {
            konst(f, y).is_some_and(|c| c <= u64::from(u32::MAX))
                || konst(f, x).is_some_and(|c| c <= u64::from(u32::MAX))
        }
        Op::Param(b, i) if depth > 0 => {
            let mut any = false;
            for blk in &f.blocks {
                let Some(t) = &blk.term else { continue };
                let arg = match t {
                    Term::Br(to, args) if *to == b => args.get(i as usize).copied(),
                    _ if t.succs().any(|s| s == b) => return false,
                    _ => continue,
                };
                match arg {
                    Some(a) if a != v && hi32_zero(f, a, depth - 1) => any = true,
                    _ => return false,
                }
            }
            any
        }
        _ => false,
    }
}

fn simplify_inst(f: &Func, vi: usize, fused_flag: bool) -> Simp {
    let op = f.insts[vi].op;
    let ty = f.insts[vi].ty;
    match op {
        Op::Bin(bin, a, b) if !fused_flag => {
            let ka = konst(f, a);
            let kb = konst(f, b);
            if let (Some(x), Some(y)) = (ka, kb)
                && let Some(res) = eval_bin(bin, x, y, ty)
            {
                return Simp::SetOp(Op::Const(res));
            }
            let mask = ty.mask();
            match bin {
                BinOp::Add => {
                    if kb == Some(0) {
                        return Simp::Replace(a);
                    }
                    if ka == Some(0) {
                        return Simp::Replace(b);
                    }
                    // `(x - y) + y -> x` and `y + (x - y) -> x`.
                    if let Op::Bin(BinOp::Sub, x, y) = f.insts[a.0 as usize].op
                        && y == b
                    {
                        return Simp::Replace(x);
                    }
                    if let Op::Bin(BinOp::Sub, x, y) = f.insts[b.0 as usize].op
                        && y == a
                    {
                        return Simp::Replace(x);
                    }
                    if let Some((other, c2)) = kb.map(|c| (a, c)).or_else(|| ka.map(|c| (b, c))) {
                        let re_ok = matches!(ty, Ty::I32 | Ty::I64);
                        let imm12_reassoc = |x: Value, delta: u64| -> Option<Simp> {
                            let d = delta & mask;
                            if d == 0 {
                                return Some(Simp::Replace(x));
                            }
                            if !re_ok {
                                return None;
                            }
                            if d < 4096 {
                                Some(Simp::BinConst(BinOp::Add, x, d))
                            } else {
                                let neg = d.wrapping_neg() & mask;
                                (neg < 4096).then_some(Simp::BinConst(BinOp::Sub, x, neg))
                            }
                        };
                        match f.insts[other.0 as usize].op {
                            Op::Bin(BinOp::Sub, x, c1) if let Some(k1) = konst(f, c1) => {
                                if let Some(s) = imm12_reassoc(x, c2.wrapping_sub(k1)) {
                                    return s;
                                }
                            }
                            Op::Bin(BinOp::Add, x, c1) | Op::Bin(BinOp::Add, c1, x)
                                if let Some(k1) = konst(f, c1) =>
                            {
                                if let Some(s) = imm12_reassoc(x, k1.wrapping_add(c2)) {
                                    return s;
                                }
                            }
                            Op::Cast(Cast::Trunc, inner) => match f.insts[inner.0 as usize].op {
                                Op::Bin(BinOp::Sub, w, c1)
                                    if let Some(k1) = konst(f, c1)
                                        && c2.wrapping_sub(k1) & mask == 0 =>
                                {
                                    return Simp::SetOp(Op::Cast(Cast::Trunc, w));
                                }
                                Op::Bin(BinOp::Add, w, c1) | Op::Bin(BinOp::Add, c1, w)
                                    if let Some(k1) = konst(f, c1)
                                        && k1.wrapping_add(c2) & mask == 0 =>
                                {
                                    return Simp::SetOp(Op::Cast(Cast::Trunc, w));
                                }
                                _ => {}
                            },
                            _ => {}
                        }
                    }
                }
                BinOp::Sub => {
                    if kb == Some(0) {
                        return Simp::Replace(a);
                    }
                    if a == b {
                        return Simp::SetOp(Op::Const(0));
                    }
                    // `(x + y) - y -> x` and `(y + x) - y -> x`.
                    if let Op::Bin(BinOp::Add, x, y) = f.insts[a.0 as usize].op {
                        if y == b {
                            return Simp::Replace(x);
                        }
                        if x == b {
                            return Simp::Replace(y);
                        }
                    }
                    if let Some(c2) = kb {
                        let re_ok = matches!(ty, Ty::I32 | Ty::I64);
                        let imm12_reassoc = |x: Value, delta: u64| -> Option<Simp> {
                            let d = delta & mask;
                            if d == 0 {
                                return Some(Simp::Replace(x));
                            }
                            if !re_ok {
                                return None;
                            }
                            if d < 4096 {
                                Some(Simp::BinConst(BinOp::Add, x, d))
                            } else {
                                let neg = d.wrapping_neg() & mask;
                                (neg < 4096).then_some(Simp::BinConst(BinOp::Sub, x, neg))
                            }
                        };
                        match f.insts[a.0 as usize].op {
                            Op::Bin(BinOp::Add, x, c1) | Op::Bin(BinOp::Add, c1, x)
                                if let Some(k1) = konst(f, c1) =>
                            {
                                if let Some(s) = imm12_reassoc(x, k1.wrapping_sub(c2)) {
                                    return s;
                                }
                            }
                            Op::Bin(BinOp::Sub, x, c1) if let Some(k1) = konst(f, c1) => {
                                if let Some(s) =
                                    imm12_reassoc(x, k1.wrapping_add(c2).wrapping_neg())
                                {
                                    return s;
                                }
                            }
                            Op::Cast(Cast::Trunc, inner) => match f.insts[inner.0 as usize].op {
                                Op::Bin(BinOp::Add, w, c1) | Op::Bin(BinOp::Add, c1, w)
                                    if let Some(k1) = konst(f, c1)
                                        && k1.wrapping_sub(c2) & mask == 0 =>
                                {
                                    return Simp::SetOp(Op::Cast(Cast::Trunc, w));
                                }
                                Op::Bin(BinOp::Sub, w, c1)
                                    if let Some(k1) = konst(f, c1)
                                        && k1.wrapping_add(c2) & mask == 0 =>
                                {
                                    return Simp::SetOp(Op::Cast(Cast::Trunc, w));
                                }
                                _ => {}
                            },
                            _ => {}
                        }
                    }
                }
                BinOp::Xor => {
                    if kb == Some(0) {
                        return Simp::Replace(a);
                    }
                    if ka == Some(0) {
                        return Simp::Replace(b);
                    }
                    // `(x ^ y) ^ y -> x`, `(y ^ x) ^ y -> x`, and commuted forms.
                    if let Op::Bin(BinOp::Xor, x, y) = f.insts[a.0 as usize].op {
                        if y == b {
                            return Simp::Replace(x);
                        }
                        if x == b {
                            return Simp::Replace(y);
                        }
                    }
                    if let Op::Bin(BinOp::Xor, x, y) = f.insts[b.0 as usize].op {
                        if y == a {
                            return Simp::Replace(x);
                        }
                        if x == a {
                            return Simp::Replace(y);
                        }
                    }
                    if a == b {
                        return Simp::SetOp(Op::Const(0));
                    }
                    // `(x ^ c) ^ c -> x`.
                    if let Some(c2) = kb
                        && let Op::Bin(BinOp::Xor, x, c1) = f.insts[a.0 as usize].op
                        && konst(f, c1) == Some(c2)
                    {
                        return Simp::Replace(x);
                    }
                }
                BinOp::Or => {
                    if kb == Some(0) || a == b {
                        return Simp::Replace(a);
                    }
                    if ka == Some(0) {
                        return Simp::Replace(b);
                    }
                    if kb == Some(mask) || ka == Some(mask) {
                        return Simp::SetOp(Op::Const(mask));
                    }
                    if let Some(m2) = kb
                        && let Op::Bin(BinOp::Or, _, c1) = f.insts[a.0 as usize].op
                        && let Some(m1) = konst(f, c1)
                    {
                        let comb = (m1 | m2) & mask;
                        if comb == (m1 & mask) {
                            return Simp::Replace(a);
                        }
                        if comb == mask {
                            return Simp::SetOp(Op::Const(mask));
                        }
                    }
                }
                BinOp::And => {
                    if kb == Some(mask) || a == b {
                        return Simp::Replace(a);
                    }
                    if ka == Some(mask) {
                        return Simp::Replace(b);
                    }
                    if kb == Some(0) || ka == Some(0) {
                        return Simp::SetOp(Op::Const(0));
                    }
                    if let Some(m2) = kb {
                        match f.insts[a.0 as usize].op {
                            Op::Bin(BinOp::And, _, c1) if let Some(m1) = konst(f, c1) => {
                                let comb = (m1 & m2) & mask;
                                if comb == (m1 & mask) {
                                    return Simp::Replace(a);
                                }
                                if comb == 0 {
                                    return Simp::SetOp(Op::Const(0));
                                }
                            }
                            // `and (zext x), m` where `m` preserves all bits of `x`.
                            Op::Cast(Cast::Zext, x)
                                if f.insts[x.0 as usize].ty.is_int()
                                    && (m2 & f.insts[x.0 as usize].ty.mask())
                                        == f.insts[x.0 as usize].ty.mask() =>
                            {
                                return Simp::Replace(a);
                            }
                            _ => {}
                        }
                    }
                }
                BinOp::Mul => {
                    if kb == Some(1) {
                        return Simp::Replace(a);
                    }
                    if ka == Some(1) {
                        return Simp::Replace(b);
                    }
                    if kb == Some(0) || ka == Some(0) {
                        return Simp::SetOp(Op::Const(0));
                    }
                }
                BinOp::Shl | BinOp::Lshr => {
                    if kb == Some(0) {
                        return Simp::Replace(a);
                    }
                    if ka == Some(0) || kb.is_some_and(|k| k >= ty.bits() as u64) {
                        return Simp::SetOp(Op::Const(0));
                    }
                }
                BinOp::Ashr | BinOp::Rotl | BinOp::Rotr => {
                    if kb == Some(0) {
                        return Simp::Replace(a);
                    }
                    if ka == Some(0) {
                        return Simp::SetOp(Op::Const(0));
                    }
                }
                BinOp::Udiv | BinOp::Sdiv => {
                    if kb == Some(1) {
                        return Simp::Replace(a);
                    }
                }
                BinOp::Urem | BinOp::Srem => {
                    if kb == Some(1) {
                        return Simp::SetOp(Op::Const(0));
                    }
                }
                BinOp::Umulh | BinOp::Smulh => {
                    if ka == Some(0) || kb == Some(0) {
                        return Simp::SetOp(Op::Const(0));
                    }
                }
            }
            Simp::Keep
        }
        Op::Un(un, a) => {
            if let Some(x) = konst(f, a) {
                return Simp::SetOp(Op::Const(eval_un(un, x, ty)));
            }
            match (un, f.insts[a.0 as usize].op) {
                (UnOp::Not, Op::Un(UnOp::Not, x)) | (UnOp::Neg, Op::Un(UnOp::Neg, x)) => {
                    Simp::Replace(x)
                }
                _ => Simp::Keep,
            }
        }
        Op::Cast(c, a) => {
            let from = f.insts[a.0 as usize].ty;
            if let Some(x) = konst(f, a) {
                let res = match c {
                    Cast::Zext => x & from.mask(),
                    Cast::Sext => (sext(x, from) as u64) & ty.mask(),
                    Cast::Trunc => x & ty.mask(),
                };
                return Simp::SetOp(Op::Const(res));
            }
            match (c, f.insts[a.0 as usize].op) {
                // `zext.i64 (trunc.i32 x)` of an `x` whose upper half is already
                // zero (an i386 address or GPR merged at a join): just `x`.
                (Cast::Zext, Op::Cast(Cast::Trunc, x))
                    if ty == Ty::I64 && from == Ty::I32 && hi32_zero(f, x, 4) =>
                {
                    Simp::Replace(x)
                }
                (Cast::Trunc, Op::Cast(Cast::Trunc, x)) => Simp::SetOp(Op::Cast(Cast::Trunc, x)),
                // `trunc (and x, m)` where `m` keeps every low bit of `ty`.
                (Cast::Trunc, Op::Bin(BinOp::And, x, m))
                    if konst(f, m).is_some_and(|c| (c & ty.mask()) == ty.mask()) =>
                {
                    Simp::SetOp(Op::Cast(Cast::Trunc, x))
                }
                (Cast::Zext, Op::Cast(Cast::Zext, x)) => Simp::SetOp(Op::Cast(Cast::Zext, x)),
                (Cast::Sext, Op::Cast(Cast::Sext, x)) => Simp::SetOp(Op::Cast(Cast::Sext, x)),
                (Cast::Trunc, Op::Cast(inner @ (Cast::Zext | Cast::Sext), x)) => {
                    let xt = f.insts[x.0 as usize].ty;
                    if xt == ty {
                        Simp::Replace(x)
                    } else if xt.is_int() && ty.bits() < xt.bits() {
                        Simp::SetOp(Op::Cast(Cast::Trunc, x))
                    } else if (xt.is_int() || xt == Ty::B1) && ty.bits() > xt.bits() {
                        Simp::SetOp(Op::Cast(inner, x))
                    } else {
                        Simp::Keep
                    }
                }
                _ => Simp::Keep,
            }
        }
        Op::Extract(a, lsb) => {
            if let Some(x) = konst(f, a) {
                return Simp::SetOp(Op::Const((x >> lsb) & ty.mask()));
            }
            if let Op::Insert {
                v: inner,
                lsb: ilsb,
                ..
            } = f.insts[a.0 as usize].op
                && lsb >= ilsb
                && u32::from(lsb - ilsb) + ty.bits() <= f.insts[inner.0 as usize].ty.bits()
            {
                let nl = lsb - ilsb;
                if nl == 0 && f.insts[inner.0 as usize].ty == ty {
                    return Simp::Replace(inner);
                }
                return Simp::SetOp(Op::Extract(inner, nl));
            }
            if lsb >= 1
                && let Op::Bin(BinOp::Or, x, y) = f.insts[a.0 as usize].op
            {
                // `Op::GetX87Ioc` only affects bit 0, so extracting bits `>= 1`
                // (e.g. `fnstsw ax; test ah, 0x44`) does not depend on `FPSR.IOC`.
                if f.insts[y.0 as usize].op == Op::GetX87Ioc {
                    return Simp::SetOp(Op::Extract(x, lsb));
                }
                if f.insts[x.0 as usize].op == Op::GetX87Ioc {
                    return Simp::SetOp(Op::Extract(y, lsb));
                }
            }
            if lsb == 0 {
                let from = f.insts[a.0 as usize].ty;
                if from == ty {
                    return Simp::Replace(a);
                }
                if from.is_int() && ty.bits() < from.bits() {
                    return Simp::SetOp(Op::Cast(Cast::Trunc, a));
                }
            }
            Simp::Keep
        }
        Op::Extr { hi, lo, lsb } => {
            if lsb == 0 {
                return Simp::Replace(lo);
            }
            if let (Some(ch), Some(cl)) = (konst(f, hi), konst(f, lo)) {
                let m = ty.mask();
                let bits = ty.bits();
                let r = (((cl & m) >> lsb) | ((ch & m) << (bits - lsb as u32))) & m;
                return Simp::SetOp(Op::Const(r));
            }
            Simp::Keep
        }
        Op::Insert { base, v: val, lsb } => {
            if let (Some(b), Some(x)) = (konst(f, base), konst(f, val)) {
                let vt = f.insts[val.0 as usize].ty;
                let vm = vt.mask() << lsb;
                return Simp::SetOp(Op::Const(
                    ((b & !vm) | ((x & vt.mask()) << lsb)) & ty.mask(),
                ));
            }
            let vt = f.insts[val.0 as usize].ty;
            if lsb == 0 && vt == ty {
                return Simp::Replace(val);
            }
            // `fnstsw ax` twice: the later write replaces exactly the bits the
            // earlier one set, so it inserts into the original base, and the
            // earlier status word (a compare result) is only computed where a
            // side exit reads it. Only for x87 compare results: elsewhere the
            // original register would stay live next to the earlier insert and
            // cost a copy where the chain was updated in place.
            if let Op::Insert {
                base: inner,
                v: x0,
                lsb: lsb0,
            } = f.insts[base.0 as usize].op
                && f.insts[inner.0 as usize].ty == ty
                && lsb == lsb0
                && f.insts[x0.0 as usize].ty == vt
                && from_x87_cmp(f, x0, 4)
                && from_x87_cmp(f, val, 4)
            {
                return Simp::SetOp(Op::Insert {
                    base: inner,
                    v: val,
                    lsb,
                });
            }
            // `xor ecx, ecx; setcc cl`: a narrow value into a base that is zero outside
            // it is just the zero-extended value (one `cset`, no `mov` + `bfxil`).
            if lsb == 0
                && vt.is_int()
                && ty.is_int()
                && vt.bits() < ty.bits()
                && konst(f, base).is_some_and(|b| b & ty.mask() & !vt.mask() == 0)
            {
                return Simp::SetOp(Op::Cast(Cast::Zext, val));
            }
            Simp::Keep
        }
        Op::Icmp(cc, a, b) => {
            let at = f.insts[a.0 as usize].ty;
            if let (Some(x), Some(y)) = (konst(f, a), konst(f, b)) {
                return Simp::SetOp(Op::Const(u64::from(eval_icmp(cc, x, y, at))));
            }
            if a == b {
                let res = matches!(
                    cc,
                    IntCc::Eq | IntCc::Ule | IntCc::Uge | IntCc::Sle | IntCc::Sge
                );
                return Simp::SetOp(Op::Const(u64::from(res)));
            }
            Simp::Keep
        }
        Op::Select(c, a, b) => {
            if a == b {
                return Simp::Replace(a);
            }
            match konst(f, c) {
                Some(0) => Simp::Replace(b),
                Some(1) => Simp::Replace(a),
                _ => Simp::Keep,
            }
        }
        Op::VBin(VOp::And | VOp::Or, a, b) if a == b => Simp::Replace(a),
        Op::VBin(VOp::UnpackLo(e) | VOp::UnpackHi(e), a, b) if (1..=3).contains(&e) => {
            // Compose `punpck{l,h}*(pshuf*(x), pshuf*(y))` into a single `VShuffle`
            // (e.g. `punpckldq(pshufd $0x08(a), pshufd $0x08(b))` -> `trn1.4s`).
            let n = 16u8 >> e;
            let half = n / 2;
            let hi = matches!(op, Op::VBin(VOp::UnpackHi(_), ..));
            let single = |v: Value| match f.insts[v.0 as usize].op {
                Op::VShuffle {
                    esz,
                    a: x,
                    b: y,
                    sel,
                } if esz == e && x == y => Some((x, sel)),
                _ => None,
            };
            let sa = single(a);
            let sb = single(b);
            if sa.is_some() || sb.is_some() {
                let (xa, sela) = sa.unwrap_or((a, [0, 1, 2, 3, 4, 5, 6, 7]));
                let (xb, selb) = sb.unwrap_or((b, [0, 1, 2, 3, 4, 5, 6, 7]));
                let mut sel = [0u8; 8];
                let base = if hi { half } else { 0 };
                for i in 0..half as usize {
                    sel[2 * i] = sela[base as usize + i] % n;
                    sel[2 * i + 1] = n + (selb[base as usize + i] % n);
                }
                // Only rewrite if both sides were shuffles or the composed form is a
                // 1-instruction NEON permute (never turn a 1-insn zip into multi-ins).
                if (sa.is_some() && sb.is_some()) || is_fast_vshuffle(e, xa == xb, &sel) {
                    return Simp::SetOp(Op::VShuffle {
                        esz: e,
                        a: xa,
                        b: xb,
                        sel,
                    });
                }
            }
            Simp::Keep
        }
        Op::VShuffle { esz, a, b, sel } => {
            let n = 16u8 >> esz;
            if (0..n as usize).all(|i| sel[i] == i as u8 || (a == b && sel[i] == n + i as u8)) {
                return Simp::Replace(a);
            }
            if (0..n as usize).all(|i| sel[i] == n + i as u8) {
                return Simp::Replace(b);
            }
            // Fuse SSE2 4×i32 multiply idiom (`pmuludq` even + `pmuludq` odd + shuffle merge)
            // into a single native NEON `VOp::MulLo(2)` (`mul v.4s`).
            if esz == 2
                && let Some((lhs, rhs)) = match_sse2_pmulld(f, a, b, &sel)
            {
                return Simp::SetOp(Op::VBin(VOp::MulLo(2), lhs, rhs));
            }
            let single = |v: Value| match f.insts[v.0 as usize].op {
                Op::VShuffle {
                    esz: e2,
                    a: x,
                    b: y,
                    sel: s2,
                } if e2 == esz && x == y => Some((x, s2)),
                _ => None,
            };
            let sa = single(a);
            let sb = if a == b { sa } else { single(b) };
            if sa.is_some() || sb.is_some() {
                let (xa, sela) = sa.unwrap_or((a, [0, 1, 2, 3, 4, 5, 6, 7]));
                let (xb, selb) = sb.unwrap_or((b, [0, 1, 2, 3, 4, 5, 6, 7]));
                let mut out = [0u8; 8];
                for i in 0..n as usize {
                    let s = sel[i];
                    out[i] = if s < n {
                        sela[s as usize] % n
                    } else {
                        n + (selb[(s - n) as usize] % n)
                    };
                }
                if a == b || (sa.is_some() && sb.is_some()) || is_fast_vshuffle(esz, xa == xb, &out)
                {
                    return Simp::SetOp(Op::VShuffle {
                        esz,
                        a: xa,
                        b: xb,
                        sel: out,
                    });
                }
            }
            Simp::Keep
        }
        Op::VToInt(a) => match f.insts[a.0 as usize].op {
            Op::VFromInt(x) => {
                let xt = f.insts[x.0 as usize].ty;
                if xt == ty {
                    Simp::Replace(x)
                } else if xt == Ty::I32 && ty == Ty::I64 {
                    Simp::SetOp(Op::Cast(Cast::Zext, x))
                } else if xt == Ty::I64 && ty == Ty::I32 {
                    Simp::SetOp(Op::Cast(Cast::Trunc, x))
                } else {
                    Simp::Keep
                }
            }
            _ => Simp::Keep,
        },
        Op::VByteShift { a, amt: 0, .. }
        | Op::VShiftImm { a, amt: 0, .. }
        | Op::VAlign { lo: a, amt: 0, .. }
        | Op::VAlign { hi: a, amt: 16, .. } => Simp::Replace(a),
        _ => Simp::Keep,
    }
}

/// True if `VShuffle` lowers to a single NEON permute (`DUP`/`EXT`/`ZIP`/`UZP`/`TRN`).
/// Recognize the SSE2 4×32-bit vector multiply idiom (`pmuludq` on even lanes +
/// `pmuludq` on odd lanes + shuffle interleave `[0, 4, 2, 6]` or `pshufd 0xD8` over
/// `shufps 0x88`) and return `(lhs, rhs)` for a single native `VOp::MulLo(2)`.
fn match_sse2_pmulld(f: &Func, a: Value, b: Value, sel: &[u8; 8]) -> Option<(Value, Value)> {
    let odd32_src = |v: Value| -> Option<Value> {
        match f.insts[v.0 as usize].op {
            Op::VShuffle {
                esz: 2,
                a: x,
                b: y,
                sel: s,
            } if x == y && (s[0] & 3) == 1 && (s[2] & 3) == 3 => Some(x),
            Op::VShiftImm {
                kind: crate::ir::VShift::Lshr,
                esz: 3,
                a: x,
                amt: 32,
            } => Some(x),
            Op::VByteShift {
                left: false,
                a: x,
                amt: 4,
            } => Some(x),
            _ => None,
        }
    };
    let is_uniform_i32 = |v: Value| -> bool {
        match f.insts[v.0 as usize].op {
            Op::VBroadcast { esz: 2, .. } => true,
            Op::VShuffle {
                esz: 2,
                a: x,
                b: y,
                sel: s,
            } if x == y => {
                let l0 = s[0] & 3;
                (1..4).all(|i| (s[i] & 3) == l0)
            }
            _ => false,
        }
    };
    let pair_matches = |ev: Value, ov: Value| -> Option<(Value, Value)> {
        let (Op::VBin(VOp::MulUDq, ea, eb), Op::VBin(VOp::MulUDq, oa, ob)) =
            (f.insts[ev.0 as usize].op, f.insts[ov.0 as usize].op)
        else {
            return None;
        };
        let match_side =
            |o: Value, e: Value| odd32_src(o) == Some(e) || (o == e && is_uniform_i32(e));
        if (match_side(oa, ea) && match_side(ob, eb)) || (match_side(oa, eb) && match_side(ob, ea))
        {
            return Some((ea, eb));
        }
        None
    };

    // Form A (already composed by `UnpackLo(2)` rewrite): `VShuffle(m_e, m_o, [0, 4, 2, 6])`
    // or commuted `VShuffle(m_o, m_e, [4, 0, 6, 2])`.
    if sel[0..4] == [0, 4, 2, 6] {
        return pair_matches(a, b);
    }
    if sel[0..4] == [4, 0, 6, 2] {
        return pair_matches(b, a);
    }
    // Form B (`pshufd 0xD8` over `shufps 0x88`): `VShuffle(sh, sh, [0, 2, 1, 3])` where
    // `sh = VShuffle(m_e, m_o, [0, 2, 4, 6])`.
    if a == b
        && (sel[0..4] == [0, 2, 1, 3] || sel[0..4] == [0, 2, 5, 7])
        && let Op::VShuffle {
            esz: 2,
            a: m_e,
            b: m_o,
            sel: sh_sel,
        } = f.insts[a.0 as usize].op
        && sh_sel[0..4] == [0, 2, 4, 6]
    {
        return pair_matches(m_e, m_o);
    }
    None
}

fn is_fast_vshuffle(esz: u8, same: bool, sel: &[u8; 8]) -> bool {
    let n = 16u8 >> esz;
    let mut s = [0u8; 8];
    for i in 0..n as usize {
        s[i] = if same { sel[i] % n } else { sel[i] };
    }
    if (0..n).all(|i| s[i as usize] == i)
        || (0..n).all(|i| s[i as usize] == n + i)
        || (0..n).all(|i| s[i as usize] == s[0])
    {
        return true;
    }
    let half = n / 2;
    let pairs: &[(u8, u8)] = if same {
        &[(0, 0)]
    } else {
        &[(0, 0), (n, n), (0, n), (n, 0)]
    };
    for &(x, y) in pairs {
        if (1..n).any(|j| {
            (0..n).all(|i| {
                let want = if j + i < n { x + j + i } else { y + j + i - n };
                s[i as usize] == want
            })
        }) {
            return true;
        }
        if (0..n).all(|i| s[i as usize] == if i & 1 == 0 { x + i / 2 } else { y + i / 2 })
            || (0..n).all(|i| {
                s[i as usize]
                    == if i & 1 == 0 {
                        x + half + i / 2
                    } else {
                        y + half + i / 2
                    }
            })
            || (0..n).all(|i| {
                s[i as usize]
                    == if i < half {
                        x + 2 * i
                    } else {
                        y + 2 * (i - half)
                    }
            })
            || (0..n).all(|i| {
                s[i as usize]
                    == if i < half {
                        x + 2 * i + 1
                    } else {
                        y + 2 * (i - half) + 1
                    }
            })
            || (0..n).all(|i| s[i as usize] == if i & 1 == 0 { x + i } else { y + i - 1 })
            || (0..n).all(|i| s[i as usize] == if i & 1 == 0 { x + i + 1 } else { y + i })
        {
            return true;
        }
    }
    false
}

fn karg(f: &Func, v: Value) -> KeyArg {
    match f.insts[v.0 as usize].op {
        Op::Const(c) => KeyArg::Const(c),
        _ => KeyArg::Val(v.0),
    }
}

fn gvn_key(f: &Func, vi: usize, fused_flag: bool) -> Option<(GvnKey, u32)> {
    let op = f.insts[vi].op;
    let ty = f.insts[vi].ty;
    let tid = ty_id(ty);
    match op {
        Op::ReadHost(HostReg::FsBase) => Some((GvnKey::ReadHost(0), u32::MAX)),
        Op::ReadHost(HostReg::GsBase) => Some((GvnKey::ReadHost(1), u32::MAX)),
        Op::ReadHost(HostReg::CounterFreq) => Some((GvnKey::ReadHost(2), u32::MAX)),
        Op::Const(0) => Some((GvnKey::Const(tid, 0), u32::MAX)),
        Op::Const(c) if !fits_one_mov(c, ty) => Some((GvnKey::Const(tid, c), GVN_WINDOW)),
        Op::Cast(c, a) => {
            let win = if c == Cast::Trunc {
                u32::MAX
            } else {
                GVN_WINDOW
            };
            Some((GvnKey::Cast(c as u8, tid, karg(f, a)), win))
        }
        Op::Bin(bin, a, b) if !fused_flag => {
            let (mut ka, mut kb) = (karg(f, a), karg(f, b));
            if matches!(
                bin,
                BinOp::Add | BinOp::And | BinOp::Or | BinOp::Xor | BinOp::Mul
            ) && ka > kb
            {
                core::mem::swap(&mut ka, &mut kb);
            }
            Some((GvnKey::Bin(bin as u8, tid, ka, kb), GVN_WINDOW))
        }
        Op::Un(un, a) => Some((GvnKey::Un(un as u8, tid, karg(f, a)), GVN_WINDOW)),
        Op::Extract(a, lsb) => Some((GvnKey::Extract(tid, karg(f, a), lsb), GVN_WINDOW)),
        Op::Extr { hi, lo, lsb } => {
            Some((GvnKey::Extr(tid, karg(f, hi), karg(f, lo), lsb), GVN_WINDOW))
        }
        Op::Insert { base, v, lsb } => Some((
            GvnKey::Insert(
                tid,
                karg(f, base),
                karg(f, v),
                lsb,
                ty_id(f.insts[v.0 as usize].ty),
            ),
            GVN_WINDOW,
        )),
        Op::Icmp(cc, a, b) => {
            let at = ty_id(f.insts[a.0 as usize].ty);
            let (mut ka, mut kb) = (karg(f, a), karg(f, b));
            if matches!(cc, IntCc::Eq | IntCc::Ne) && ka > kb {
                core::mem::swap(&mut ka, &mut kb);
            }
            Some((GvnKey::Icmp(cc as u8, at, ka, kb), GVN_WINDOW))
        }
        Op::Select(c, a, b) => Some((
            GvnKey::Select(tid, karg(f, c), karg(f, a), karg(f, b)),
            GVN_WINDOW,
        )),
        Op::VBin(vop, a, b) => {
            let (mut ka, mut kb) = (karg(f, a), karg(f, b));
            if matches!(
                vop,
                VOp::And
                    | VOp::Or
                    | VOp::Xor
                    | VOp::Add(_)
                    | VOp::AddSat { .. }
                    | VOp::CmpEq(_)
                    | VOp::MulLo(_)
                    | VOp::MulHi { .. }
                    | VOp::MulUDq
                    | VOp::MulSDq
                    | VOp::MAddWd
                    | VOp::Avg(_)
                    | VOp::Min { .. }
                    | VOp::Max { .. }
                    | VOp::MulHrsw
            ) && ka > kb
            {
                core::mem::swap(&mut ka, &mut kb);
            }
            Some((GvnKey::VBin(vop_id(vop), ka, kb), VEC_GVN_WINDOW))
        }
        Op::VFromInt(a) => Some((GvnKey::VFromInt(karg(f, a)), VEC_GVN_WINDOW)),
        Op::VToInt(a) => Some((GvnKey::VToInt(tid, karg(f, a)), GVN_WINDOW)),
        Op::VZext64(a) => Some((GvnKey::VZext64(karg(f, a)), VEC_GVN_WINDOW)),
        Op::VLaneToInt(a, lane) => Some((GvnKey::VLaneToInt(karg(f, a), lane), GVN_WINDOW)),
        Op::VGetLane { a, esz, lane } => {
            Some((GvnKey::VGetLane(karg(f, a), esz, lane), GVN_WINDOW))
        }
        Op::VShiftImm { kind, esz, a, amt } => {
            let k = match kind {
                VShift::Shl => 0,
                VShift::Lshr => 1,
                VShift::Ashr => 2,
            };
            Some((GvnKey::VShiftImm(k, esz, karg(f, a), amt), VEC_GVN_WINDOW))
        }
        Op::VByteShift { left, a, amt } => {
            Some((GvnKey::VByteShift(left, karg(f, a), amt), VEC_GVN_WINDOW))
        }
        Op::VMovMask { esz, a } => Some((GvnKey::VMovMask(esz, karg(f, a)), GVN_WINDOW)),
        Op::VBroadcast { esz, a } => Some((GvnKey::VBroadcast(esz, karg(f, a)), VEC_GVN_WINDOW)),
        // `dpps xmm4, xmm5` after `movaps xmm4, xmm5`: one masked copy, not two.
        Op::VShuffle { esz, a, b, sel } => Some((
            GvnKey::VShuffle(esz, karg(f, a), karg(f, b), sel),
            VEC_GVN_WINDOW,
        )),
        Op::VSha256Rnds2 { dst, src, wk } => Some((
            GvnKey::VSha256Rnds2(karg(f, dst), karg(f, src), karg(f, wk)),
            VEC_GVN_WINDOW,
        )),
        _ => None,
    }
}

/// `v` as `base + off`, following constant adds and subs.
fn base_off(f: &Func, mut v: Value) -> (Value, i64) {
    let mut off = 0i64;
    for _ in 0..8 {
        match f.insts[v.0 as usize].op {
            Op::Bin(BinOp::Add, x, c) if let Some(k) = konst(f, c) => {
                off = off.wrapping_add(k as i64);
                v = x;
            }
            Op::Bin(BinOp::Add, c, x) if let Some(k) = konst(f, c) => {
                off = off.wrapping_add(k as i64);
                v = x;
            }
            Op::Bin(BinOp::Sub, x, c) if let Some(k) = konst(f, c) => {
                off = off.wrapping_sub(k as i64);
                v = x;
            }
            _ => break,
        }
    }
    (v, off)
}

/// [`canon_addr`], with `wrap32` (i386, [`Cfg::tso_forward`]) reading every
/// non-constant guest address as [`MemAddr::Wrap32`]`(x, d, k)` =
/// `zext32(x + d) + k`: `zext32(trunc32(x + d)) + k` directly, and any other
/// `z + k` as `(z, 0, k)`, because the i386 frontend only skips the wrap for
/// a value it proved below 4 GiB (`Tr::upper_zero`), where `zext32(z) = z`.
/// So `[ecx]` and `[ecx+8]` share `x`. The same `(x, d, k)` is the same
/// address; two `d`s on one `(x, k)` that don't overlap as integers don't
/// overlap in memory (offsets stay below [`MAX_DISJOINT_OFF`], so the 32-bit
/// wrap moves an access by 4 GiB, far from the other); nor do two `k`s on one
/// `(x, d)`.
fn canon_addr_in(f: &Func, v: Value, wrap32: bool) -> MemAddr {
    if wrap32 {
        let (z, outer) = base_off(f, v);
        if f.insts[z.0 as usize].ty == Ty::I64 && konst(f, z).is_none() {
            if let Op::Cast(Cast::Zext, t) = f.insts[z.0 as usize].op
                && f.insts[t.0 as usize].ty == Ty::I32
                && let Op::Cast(Cast::Trunc, a) = f.insts[t.0 as usize].op
                && f.insts[a.0 as usize].ty == Ty::I64
                && konst(f, a).is_none()
            {
                let (x, inner) = base_off(f, a);
                return MemAddr::Wrap32(x.0, i64::from(inner as i32), outer);
            }
            return MemAddr::Wrap32(z.0, 0, outer);
        }
    }
    canon_addr(f, v)
}

fn canon_addr(f: &Func, mut v: Value) -> MemAddr {
    let mut off = 0i64;
    for _ in 0..8 {
        match f.insts[v.0 as usize].op {
            Op::Const(k) => return MemAddr::Const(k.wrapping_add(off as u64)),
            Op::Bin(BinOp::Add, x, c) => {
                if let Some(k) = konst(f, c) {
                    off = off.wrapping_add(k as i64);
                    v = x;
                } else if let Some(k) = konst(f, x) {
                    off = off.wrapping_add(k as i64);
                    v = c;
                } else {
                    break;
                }
            }
            Op::Bin(BinOp::Sub, x, c) => {
                if let Some(k) = konst(f, c) {
                    off = off.wrapping_sub(k as i64);
                    v = x;
                } else {
                    break;
                }
            }
            _ => break,
        }
    }
    MemAddr::BaseOff(v.0, off)
}

/// True when two accesses are provably disjoint (same base with non-overlapping
/// bounded offsets, or disjoint constant spans).
fn proven_disjoint(a: MemAddr, sz_a: i64, b: MemAddr, sz_b: i64) -> bool {
    match (a, b) {
        (MemAddr::BaseOff(ba, oa), MemAddr::BaseOff(bb, ob))
            if ba == bb && oa.abs() <= MAX_DISJOINT_OFF && ob.abs() <= MAX_DISJOINT_OFF =>
        {
            oa + sz_a <= ob || ob + sz_b <= oa
        }
        (MemAddr::Wrap32(ba, ia, ka), MemAddr::Wrap32(bb, ib, kb))
            if ba == bb
                && ka == kb
                && ia.abs() <= MAX_DISJOINT_OFF
                && ib.abs() <= MAX_DISJOINT_OFF =>
        {
            ia + sz_a <= ib || ib + sz_b <= ia
        }
        (MemAddr::Wrap32(ba, ia, ka), MemAddr::Wrap32(bb, ib, kb)) if ba == bb && ia == ib => {
            match (ka.checked_add(sz_a), kb.checked_add(sz_b)) {
                (Some(ea), Some(eb)) => ea <= kb || eb <= ka,
                _ => false,
            }
        }
        (MemAddr::Const(ca), MemAddr::Const(cb)) => {
            let (Some(ea), Some(eb)) = (ca.checked_add(sz_a as u64), cb.checked_add(sz_b as u64))
            else {
                return false;
            };
            ea <= cb || eb <= ca
        }
        _ => false,
    }
}

fn map_op_args(op: &mut Op, mut f: impl FnMut(Value) -> Value) {
    match op {
        Op::Const(_)
        | Op::Param(..)
        | Op::GetReg(_)
        | Op::GetFlags
        | Op::GetXmm(_)
        | Op::GetX87Home(_)
        | Op::GetYmmHi(_)
        | Op::GuestPc(_)
        | Op::ReadHost(_)
        | Op::GetDf
        | Op::GetEflagsSys
        | Op::GetMxcsr
        | Op::GetX87Ctrl(_)
        | Op::GetX87Ioc
        | Op::X87LeaveFp
        | Op::Fence(_) => {}
        Op::SetDf(a)
        | Op::SetEflagsSys(a)
        | Op::SetSegBase(_, a)
        | Op::SetMxcsr(a)
        | Op::SyncSp(a)
        | Op::SetYmmHi(_, a)
        | Op::SetX87Ctrl(_, a)
        | Op::GetX87St(a)
        | Op::X87Un { a, .. }
        | Op::VFromInt(a)
        | Op::VBroadcast { a, .. }
        | Op::VToInt(a)
        | Op::VZext64(a)
        | Op::VLaneToInt(a, _)
        | Op::VGetLane { a, .. }
        | Op::VExtend { a, .. }
        | Op::VShiftImm { a, .. }
        | Op::VByteShift { a, .. }
        | Op::VMovMask { a, .. }
        | Op::FCvtV { a, .. }
        | Op::Un(_, a)
        | Op::Cast(_, a)
        | Op::Extract(a, _)
        | Op::Cond(a, _)
        | Op::FlagsBits(a)
        | Op::Load { addr: a, .. }
        | Op::FToInt { v: a, .. } => *a = f(*a),
        Op::SetX87St { idx: a, v: b }
        | Op::SetX87Assist {
            arg1: a, arg2: b, ..
        }
        | Op::X87Bin { a, b, .. }
        | Op::X87Cmp { a, b, .. }
        | Op::X87CmpCond { a, b, .. }
        | Op::ScaleTsc { cnt: a, freq: b }
        | Op::VShuffle { a, b, .. }
        | Op::VLane { base: a, v: b, .. }
        | Op::VSetLane { base: a, v: b, .. }
        | Op::VAlign { hi: a, lo: b, .. }
        | Op::Crc32 { acc: a, src: b }
        | Op::VBin(_, a, b)
        | Op::VInsLow { base: a, v: b, .. }
        | Op::Bin(_, a, b)
        | Op::Icmp(_, a, b)
        | Op::Extr { hi: a, lo: b, .. }
        | Op::Insert { base: a, v: b, .. }
        | Op::Store { addr: a, v: b, .. }
        | Op::Rmw { addr: a, v: b, .. }
        | Op::VMaskProbe {
            addr: a, mask: b, ..
        }
        | Op::FBin { a, b, .. }
        | Op::FCmpMask { a, b, .. }
        | Op::FDenorm { a, b, .. }
        | Op::FSqrt {
            base: a, src: b, ..
        }
        | Op::FCvt {
            base: a, src: b, ..
        }
        | Op::FRecip {
            base: a, src: b, ..
        }
        | Op::FRound {
            base: a, src: b, ..
        }
        | Op::FFromInt { base: a, v: b, .. }
        | Op::FlagsMerge { new: a, old: b, .. } => {
            *a = f(*a);
            *b = f(*b);
        }
        Op::MaskMovQ {
            addr: a,
            data: b,
            mask: c,
            ..
        }
        | Op::Store256 {
            addr: a,
            lo: b,
            hi: c,
            ..
        }
        | Op::CondLoad {
            cond: a,
            addr: b,
            fallback: c,
            ..
        }
        | Op::VMaskStore {
            addr: a,
            data: b,
            mask: c,
            ..
        }
        | Op::VPerm256D {
            lo: a,
            hi: b,
            idx: c,
        }
        | Op::VSha256Rnds2 {
            dst: a,
            src: b,
            wk: c,
        }
        | Op::FDenorm3 { a, b, c, .. }
        | Op::Cas {
            addr: a,
            expected: b,
            new: c,
        }
        | Op::Cas128 {
            addr: a,
            expected: b,
            new: c,
        }
        | Op::Select(a, b, c)
        | Op::Flags { a, b, r: c, .. }
        | Op::FlagsSel {
            count: a,
            new: b,
            old: c,
        } => {
            *a = f(*a);
            *b = f(*b);
            *c = f(*c);
        }
        Op::FCheckXm { de, .. } => {
            if let Some(d) = de {
                *d = f(*d);
            }
        }
        Op::FFma { base, x, y, z, .. } => {
            *base = f(*base);
            *x = f(*x);
            *y = f(*y);
            *z = f(*z);
        }
        Op::FCvtPsToPh { lo, hi, .. } => {
            *lo = f(*lo);
            if let Some(h) = hi {
                *h = f(*h);
            }
        }
    }
}

fn map_exit_state(s: &mut ExitState, mut f: impl FnMut(Value) -> Value) {
    for v in s.gpr.iter_mut().flatten() {
        *v = f(*v);
    }
    for v in s.xmm.iter_mut().flatten() {
        *v = f(*v);
    }
    for v in s.ymm_hi.iter_mut().flatten() {
        *v = f(*v);
    }
    if let Some(fl) = &mut s.flags {
        *fl = f(*fl);
    }
    for v in s.x87.iter_mut().flatten() {
        *v = f(*v);
    }
}

fn map_term_uses(t: &mut Term, mut f: impl FnMut(Value) -> Value) {
    match t {
        Term::Br(_, args) => {
            for a in args {
                *a = f(*a);
            }
        }
        Term::BrIf { cond, .. } => *cond = f(*cond),
        Term::Exit { kind, state } => {
            match kind {
                ExitKind::Indirect(v) | ExitKind::Ret(v) => *v = f(*v),
                ExitKind::CallDirect { ret, .. } => *ret = f(*ret),
                ExitKind::CallIndirect { target, ret, .. } => {
                    *target = f(*target);
                    *ret = f(*ret);
                }
                ExitKind::Direct { .. } | ExitKind::Trap { .. } | ExitKind::RepString { .. } => {}
            }
            map_exit_state(state, f);
        }
    }
}

fn optimize(f: &mut Func, s: &mut Scratch, cfg: Cfg) -> (bool, bool) {
    let fwd = cfg.tso_forward;
    let wrap32 = fwd && f.x86;
    let n = f.insts.len();
    let nb = f.blocks.len();
    if n == 0 || nb == 0 {
        return (false, false);
    }
    let [
        cold_trap,
        hot_live,
        fused_flag,
        proven_private,
        proven_readonly,
        eliminated,
        hw_tso_access,
    ] = &mut s.flags;

    // Compute hot liveness (excluding cold fault snapshots and cold trap side exits)
    // so cold-only `Op::Flags` never block constant folding / simplification of hot ops.
    let mut cold_trap = filled(cold_trap, nb, false);
    if nb > 1 {
        for b in &f.blocks {
            if let Some(Term::BrIf { then, .. }) = &b.term {
                let td = &f.blocks[then.0 as usize];
                if td.insts.is_empty()
                    && matches!(
                        td.term,
                        Some(Term::Exit {
                            kind: ExitKind::Trap { .. },
                            ..
                        })
                    )
                {
                    cold_trap[then.0 as usize] = true;
                }
            }
        }
    }
    let mut hot_live = filled(hot_live, n, false);
    let mut work: Vec<u32> = empty(&mut s.work);
    for (bi, b) in f.blocks.iter().enumerate() {
        for &v in &b.insts {
            if f.insts[v.0 as usize].op.has_effect() {
                work.push(v.0);
            }
        }
        if !cold_trap[bi]
            && let Some(t) = &b.term
        {
            t.for_each_use(|a| work.push(a.0));
        }
        work.extend(b.params.iter().map(|p| p.0));
    }
    while let Some(v) = work.pop() {
        if core::mem::replace(&mut hot_live[v as usize], true) {
            continue;
        }
        f.insts[v as usize].op.for_each_arg(|a| work.push(a.0));
    }

    // Mark hot live flag-fused arithmetic and ADC/SBB carry-chain producers so we
    // never disrupt `lower.rs`'s `ADDS`/`SUBS`/`ANDS`/`ADCS`/`SBCS` fusion.
    let mut fused_flag = filled(fused_flag, n, false);
    let same_val = |x: Value, y: Value| -> bool {
        x == y
            || match (f.insts[x.0 as usize].op, f.insts[y.0 as usize].op) {
                (Op::Cast(Cast::Trunc, ax), Op::Cast(Cast::Trunc, ay)) => ax == ay,
                (Op::Extract(ax, lx), Op::Extract(ay, ly)) => ax == ay && lx == ly,
                _ => false,
            }
    };
    for b in &f.blocks {
        for &v in &b.insts {
            if !hot_live[v.0 as usize] {
                continue;
            }
            match f.insts[v.0 as usize].op {
                Op::Flags { op, a, b, r } => {
                    let feeds = match (op, f.insts[r.0 as usize].op) {
                        (FlagOp::Add, Op::Bin(BinOp::Add, x, y))
                        | (FlagOp::Sub, Op::Bin(BinOp::Sub, x, y)) => x == a && y == b,
                        (FlagOp::Logic, Op::Bin(BinOp::And, _, _)) => true,
                        (FlagOp::Logic, Op::Bin(BinOp::Xor | BinOp::Or, x, y)) => same_val(x, y),
                        _ => false,
                    };
                    if feeds && f.insts[r.0 as usize].ty.bits() >= 32 {
                        fused_flag[r.0 as usize] = true;
                    }
                    if matches!(op, FlagOp::Adc | FlagOp::Sbb)
                        && matches!(f.insts[r.0 as usize].ty, Ty::I32 | Ty::I64)
                        && let Op::Bin(bo, t, _) = f.insts[r.0 as usize].op
                        && matches!(bo, BinOp::Add | BinOp::Sub)
                    {
                        fused_flag[r.0 as usize] = true;
                        fused_flag[t.0 as usize] = true;
                    }
                }
                Op::Bin(op @ (BinOp::Add | BinOp::Sub), t, z)
                    if matches!(f.insts[v.0 as usize].ty, Ty::I32 | Ty::I64)
                        && let Op::Bin(o, tx, ty) = f.insts[t.0 as usize].op
                        && o == op
                        && let Op::Cast(Cast::Zext, c) = f.insts[z.0 as usize].op
                        && matches!(f.insts[c.0 as usize].op, Op::Cond(_, Cc::B)) =>
                {
                    // Let dead-flag `sbb r, r` (`Sub(Sub(x,x), zext(CF))`) simplify to `Sub(0, zext(CF))`
                    // -> `csetm` and dead-flag `adc r, 0` (`Add(Add(x,0), zext(CF))`) simplify to
                    // `Add(x, zext(CF))` -> `cinc` (zero `cfinv`, zero false dependency on `r`).
                    let simplifies_to_csel = match op {
                        BinOp::Sub => same_val(tx, ty),
                        BinOp::Add => konst(f, tx) == Some(0) || konst(f, ty) == Some(0),
                        _ => false,
                    };
                    if !simplifies_to_csel {
                        fused_flag[v.0 as usize] = true;
                        fused_flag[t.0 as usize] = true;
                    }
                }
                _ => {}
            }
        }
    }

    // Provenance lookup for `PROOF_LOCAL_STACK` / `PROOF_READONLY_PAGE` accesses
    // (and, with `tso_forward`, the frame proofs: slots no other thread sees).
    // `PROOF_SINGLE_THREAD` is thread-private while active; `PROOF_HW_TSO` uses
    // hardware TSO on plain instructions and MUST still respect x86-TSO load
    // ordering (e.g. never fold `Load [x]` across a disjoint `Load [y]`).
    let mut proven_private = filled(proven_private, n, false);
    let mut proven_readonly = filled(proven_readonly, n, false);
    let mut hw_tso_access = filled(hw_tso_access, n, false);
    for r in &f.provenance {
        if (r.value.0 as usize) >= n {
            continue;
        }
        match r.why {
            Provenance::Proof(PROOF_READONLY_PAGE | crate::policy::PROOF_IMMUTABLE_TEB) => {
                proven_private[r.value.0 as usize] = true;
                proven_readonly[r.value.0 as usize] = true;
            }
            Provenance::Proof(PROOF_LOCAL_STACK | crate::policy::PROOF_SINGLE_THREAD) => {
                proven_private[r.value.0 as usize] = true;
            }
            Provenance::Proof(PROOF_FRAME_SLOT | PROOF_FRAME_DERIVED) if fwd => {
                proven_private[r.value.0 as usize] = true;
            }
            Provenance::Proof(crate::policy::PROOF_HW_TSO) => {
                hw_tso_access[r.value.0 as usize] = true;
            }
            _ => {}
        }
    }

    // Track dominator tree so GVN (and readonly `mem` entries) persist across
    // strictly dominating continuations, diamond arms, AND diamond merge blocks.
    let mut preds = empty(&mut s.preds);
    let mut unique_pred: Vec<Option<usize>> = empty(&mut s.unique_pred);
    let mut gvn_preds = core::mem::take(&mut s.df_preds);
    let mut idom = empty(&mut s.df_idom);
    let mut dom_children = empty(&mut s.dom_children);
    let mut dom_snaps = core::mem::take(&mut s.dom_snaps);
    let mut dom_snap_pool = core::mem::take(&mut s.dom_snap_pool);
    if nb > 1 {
        preds.resize(nb, 0u32);
        unique_pred.resize(nb, None);
        if gvn_preds.len() < nb {
            gvn_preds.resize_with(nb, Vec::new);
        }
        for row in &mut gvn_preds[..nb] {
            row.clear();
        }
        for (bi, b) in f.blocks.iter().enumerate() {
            if let Some(t) = &b.term {
                for su in t.succs() {
                    let si = su.0 as usize;
                    if si < nb {
                        preds[si] += 1;
                        unique_pred[si] = Some(bi);
                        if bi < si {
                            gvn_preds[si].push(bi);
                        }
                    }
                }
            }
        }
        idom.resize(nb, usize::MAX);
        idom[0] = 0;
        for bi in 1..nb {
            let Some((&p0, rest)) = gvn_preds[bi].split_first() else {
                continue;
            };
            if gvn_preds[bi].len() as u32 != preds[bi] || idom[p0] == usize::MAX {
                continue;
            }
            let mut d = p0;
            let mut ok = true;
            for &p in rest {
                if idom[p] == usize::MAX {
                    ok = false;
                    break;
                }
                let mut x = p;
                while x != d {
                    if x > d {
                        x = idom[x];
                    } else {
                        d = idom[d];
                    }
                }
            }
            if ok {
                idom[bi] = d;
            }
        }
        dom_children.resize(nb, 0u32);
        for &d in &idom[1..nb] {
            if d < nb {
                dom_children[d] += 1;
            }
        }
        for (_, sg, sm, _) in dom_snaps.drain(..) {
            dom_snap_pool.push((sg, sm));
        }
    }

    let mut subst: Vec<Value> = identity(&mut s.subst, n);
    let mut eliminated = filled(eliminated, n, false);
    let mut any_changed = false;
    let mut maybe_anchor = false;
    let mut gvn: FxMap<GvnKey, (Value, u32)> = s.gvn.take().unwrap_or_else(FxMap::new);
    gvn.clear();
    let mut mem: VecMap<(MemAddr, u8), MemEntry> = s.mem.take().unwrap_or_else(VecMap::new);
    mem.clear();
    let mut guest_idx: u32 = 0;
    // Ordered loads so far (`MemEntry::epoch`).
    let mut epoch: u32 = 0;
    let mut last_state_block: Option<usize> = None;

    for bi in 0..nb {
        if bi == 0 {
            last_state_block = Some(0);
        } else {
            let single_dom = preds[bi] == 1 && f.blocks[bi].params.is_empty();
            let inherits =
                single_dom && unique_pred[bi].is_some() && unique_pred[bi] == last_state_block;
            let d = idom[bi];
            if !inherits {
                if d < nb
                    && let Some(pos) = dom_snaps.iter().position(|e| e.0 == d)
                {
                    dom_children[d] = dom_children[d].saturating_sub(1);
                    let se = if dom_children[d] == 0 {
                        let (_, sg, sm, se) = dom_snaps.swap_remove(pos);
                        let old_g = core::mem::replace(&mut gvn, sg);
                        let old_m = core::mem::replace(&mut mem, sm);
                        dom_snap_pool.push((old_g, old_m));
                        se
                    } else {
                        let (_, ref sg, ref sm, se) = dom_snaps[pos];
                        gvn.copy_from(sg);
                        mem.copy_from(sm);
                        se
                    };
                    if single_dom {
                        epoch = se;
                    } else {
                        // Diamond merge: keep pure GVN + readonly loads from `idom[bi]`,
                        // dropping mutable memory entries that an arm may have overwritten.
                        mem.retain(|_, e| e.readonly);
                        epoch = epoch.max(se).wrapping_add(1);
                    }
                } else {
                    gvn.clear();
                    mem.clear();
                }
            } else if d < nb {
                dom_children[d] = dom_children[d].saturating_sub(1);
            }
        }

        let block_had_insts = !f.blocks[bi].insts.is_empty();
        let mut blk_mem_ops = 0u32;
        let mut blk_inserts: Vec<(usize, Value)> = Vec::new();
        for k in 0..f.blocks[bi].insts.len() {
            let v = f.blocks[bi].insts[k];
            let vi = v.0 as usize;

            // 1. Rewrite operands to canonical representatives.
            let mut op = f.insts[vi].op;
            map_op_args(&mut op, |a| subst[a.0 as usize]);
            f.insts[vi].op = op;

            if matches!(op, Op::GuestPc(_)) {
                guest_idx = guest_idx.saturating_add(1);
                continue;
            }
            if matches!(op, Op::Load { .. } | Op::Store { .. }) {
                blk_mem_ops += 1;
                if blk_mem_ops >= 2 {
                    maybe_anchor = true;
                }
            }

            // 2. Constant folding & algebraic simplification (iterate up to 2 steps).
            let mut replaced = false;
            for _ in 0..2 {
                match simplify_inst(f, vi, fused_flag[vi]) {
                    Simp::Keep => break,
                    Simp::Replace(target) => {
                        subst[vi] = subst[target.0 as usize];
                        replaced = true;
                        break;
                    }
                    Simp::SetOp(new_op) => {
                        f.insts[vi].op = new_op;
                        any_changed = true;
                    }
                    Simp::BinConst(new_bin, x, k_new) => {
                        let kv = Value(f.insts.len() as u32);
                        let ty = f.insts[vi].ty;
                        f.insts.push(crate::ir::InstData {
                            op: Op::Const(k_new),
                            ty,
                        });
                        subst.push(kv);
                        eliminated.push(false);
                        hot_live.push(hot_live[vi]);
                        fused_flag.push(false);
                        proven_private.push(false);
                        proven_readonly.push(false);
                        hw_tso_access.push(false);
                        f.insts[vi].op = Op::Bin(new_bin, x, kv);
                        blk_inserts.push((k, kv));
                        any_changed = true;
                    }
                }
            }
            if replaced {
                continue;
            }

            // 3. Store-to-load forwarding & redundant load elimination: `Plain`
            //    accesses always, `Tso` ones with `tso_forward` (`Cfg::tso_forward`).
            let op = f.insts[vi].op;
            let ty = f.insts[vi].ty;
            let window = |e: &MemEntry| guest_idx.saturating_sub(e.guest_idx) <= GVN_WINDOW;
            match op {
                Op::Store {
                    addr, v: val, ord, ..
                } => {
                    let s_addr = canon_addr_in(f, addr, wrap32);
                    let s_ty = f.insts[val.0 as usize].ty;
                    let s_sz = (s_ty.bits() / 8) as i64;
                    let eff_ord = if ord == Ordering::Plain && hw_tso_access[vi] {
                        Ordering::Tso
                    } else {
                        ord
                    };
                    mem.retain(|&(k_addr, _), e| {
                        e.readonly || proven_disjoint(s_addr, s_sz, k_addr, e.size)
                    });
                    if fwd && eff_ord == Ordering::TsoChecked {
                        // Checked store may branch to a full barrier; end non-private reuse.
                        epoch = epoch.wrapping_add(1);
                        mem.retain(|_, e| e.proven_private);
                    }
                    if eff_ord == Ordering::Plain
                        || (fwd && matches!(eff_ord, Ordering::Tso | Ordering::TsoSplit))
                    {
                        let tso = matches!(eff_ord, Ordering::Tso | Ordering::TsoSplit);
                        mem.insert(
                            (s_addr, ty_id(s_ty)),
                            MemEntry {
                                val,
                                size: s_sz,
                                proven_private: proven_private[vi],
                                readonly: false,
                                tso_ok: tso || proven_private[vi],
                                split_load: false,
                                epoch,
                                guest_idx,
                            },
                        );
                    }
                    continue;
                }
                Op::Load { addr, ord, .. } => {
                    let l_addr = canon_addr_in(f, addr, wrap32);
                    let l_tid = ty_id(ty);
                    let l_sz = (ty.bits() / 8) as i64;
                    let eff_ord = if ord == Ordering::Plain && hw_tso_access[vi] {
                        Ordering::Tso
                    } else {
                        ord
                    };
                    if eff_ord == Ordering::Plain {
                        if let Some(&e) = mem.get(&(l_addr, l_tid))
                            && window(&e)
                        {
                            subst[vi] = subst[e.val.0 as usize];
                            eliminated[vi] = true;
                            continue;
                        }
                        // Cross-width little-endian forwarding (`St/Ld(64)->Ld(32/16/8)`, etc.)
                        // at the exact same address: rewrite load in-place to `Cast::Trunc`.
                        if ty.is_int()
                            && let Some(wider) = mem.iter().find_map(|&((k_addr, _), e)| {
                                (k_addr == l_addr
                                    && e.size > l_sz
                                    && f.insts[e.val.0 as usize].ty.is_int()
                                    && window(&e))
                                .then_some(e.val)
                            })
                        {
                            let src = subst[wider.0 as usize];
                            f.insts[vi].op = match konst(f, src) {
                                Some(c) => Op::Const(c & ty.mask()),
                                None => Op::Cast(Cast::Trunc, src),
                            };
                            any_changed = true;
                            continue;
                        }
                        if fwd && !proven_private[vi] {
                            // A relaxed load may read `[p]` itself and see a newer
                            // write than an entry for `[p]` holds; a later load of
                            // `[p]` must not see an older one (CoRR).
                            mem.retain(|&(k_addr, _), e| {
                                e.proven_private || proven_disjoint(l_addr, l_sz, k_addr, e.size)
                            });
                        }
                        mem.insert(
                            (l_addr, l_tid),
                            MemEntry {
                                val: v,
                                size: l_sz,
                                proven_private: proven_private[vi],
                                readonly: proven_readonly[vi],
                                tso_ok: proven_private[vi],
                                split_load: false,
                                epoch,
                                guest_idx,
                            },
                        );
                    } else if fwd && matches!(eff_ord, Ordering::Tso | Ordering::TsoSplit) {
                        // No ordered load since the entry: this load may run right
                        // after the access that made it and see the same value.
                        if let Some(&e) = mem.get(&(l_addr, l_tid))
                            && e.tso_ok
                            && e.epoch == epoch
                            && !(eff_ord == Ordering::Tso && e.split_load)
                            && window(&e)
                        {
                            subst[vi] = subst[e.val.0 as usize];
                            eliminated[vi] = true;
                            continue;
                        }
                        if ty.is_int()
                            && let Some(wider) = mem.iter().find_map(|&((k_addr, _), e)| {
                                (k_addr == l_addr
                                    && e.size > l_sz
                                    && e.tso_ok
                                    && e.epoch == epoch
                                    && !(eff_ord == Ordering::Tso && e.split_load)
                                    && f.insts[e.val.0 as usize].ty.is_int()
                                    && window(&e))
                                .then_some(e.val)
                            })
                        {
                            let src = subst[wider.0 as usize];
                            f.insts[vi].op = match konst(f, src) {
                                Some(c) => Op::Const(c & ty.mask()),
                                None => Op::Cast(Cast::Trunc, src),
                            };
                            any_changed = true;
                            continue;
                        }
                        epoch = epoch.wrapping_add(1);
                        mem.retain(|_, e| e.proven_private);
                        mem.insert(
                            (l_addr, l_tid),
                            MemEntry {
                                val: v,
                                size: l_sz,
                                proven_private: false,
                                readonly: false,
                                tso_ok: true,
                                split_load: eff_ord == Ordering::TsoSplit,
                                epoch,
                                guest_idx,
                            },
                        );
                    } else {
                        // An ordered load may observe another thread's release store:
                        // drop non-private entries (`MetadataRange`/`UserRange`).
                        epoch = epoch.wrapping_add(1);
                        mem.retain(|_, e| e.proven_private);
                    }
                    continue;
                }
                Op::Store256 { addr, lo, hi, ord } => {
                    let s_addr = canon_addr_in(f, addr, wrap32);
                    let eff_ord = if ord == Ordering::Plain && hw_tso_access[vi] {
                        Ordering::Tso
                    } else {
                        ord
                    };
                    mem.retain(|&(k_addr, _), e| {
                        e.readonly || proven_disjoint(s_addr, 32, k_addr, e.size)
                    });
                    if fwd && eff_ord == Ordering::TsoChecked {
                        epoch = epoch.wrapping_add(1);
                        mem.retain(|_, e| e.proven_private);
                    }
                    if eff_ord == Ordering::Plain
                        || (fwd && matches!(eff_ord, Ordering::Tso | Ordering::TsoSplit))
                    {
                        let v128_tid = ty_id(Ty::V128);
                        let tso = matches!(eff_ord, Ordering::Tso | Ordering::TsoSplit);
                        let entry = |val| MemEntry {
                            val,
                            size: 16,
                            proven_private: proven_private[vi],
                            readonly: false,
                            tso_ok: tso || proven_private[vi],
                            split_load: false,
                            epoch,
                            guest_idx,
                        };
                        mem.insert((s_addr, v128_tid), entry(lo));
                        let hi_addr = match s_addr {
                            MemAddr::Const(c) => MemAddr::Const(c.wrapping_add(16)),
                            MemAddr::BaseOff(b, o) => MemAddr::BaseOff(b, o.wrapping_add(16)),
                            MemAddr::Wrap32(b, d, k) => MemAddr::Wrap32(b, d, k.wrapping_add(16)),
                        };
                        mem.insert((hi_addr, v128_tid), entry(hi));
                    }
                    continue;
                }
                Op::CondLoad { ord, .. } => {
                    let eff_ord = if ord == Ordering::Plain && hw_tso_access[vi] {
                        Ordering::Tso
                    } else {
                        ord
                    };
                    if eff_ord != Ordering::Plain {
                        epoch = epoch.wrapping_add(1);
                        mem.retain(|_, e| e.proven_private);
                    } else if fwd && !proven_private[vi] {
                        // A relaxed conditional load (address unknown here): CoRR as above.
                        mem.retain(|_, e| e.proven_private);
                    }
                    continue;
                }
                Op::MaskMovQ { .. }
                | Op::VMaskStore { .. }
                | Op::Rmw { .. }
                | Op::Cas { .. }
                | Op::Cas128 { .. }
                | Op::Fence(_) => {
                    epoch = epoch.wrapping_add(1);
                    mem.retain(|_, e| e.readonly);
                    continue;
                }
                _ => {}
            }

            // 4. Bounded local GVN / CSE for pure operations. Refresh `prev_guest`
            //    on hits so actively-reused address expressions (e.g. `base + idx << s`
            //    across an unrolled loop body) stay CSE'd without stretching dead ranges.
            if let Some((key, max_win)) = gvn_key(f, vi, fused_flag[vi]) {
                if let Some(&(prev, prev_guest)) = gvn.get(&key)
                    && guest_idx.saturating_sub(prev_guest) <= max_win
                {
                    if hot_live[vi] {
                        gvn.insert(key, (prev, guest_idx));
                    }
                    subst[vi] = subst[prev.0 as usize];
                    continue;
                }
                // Never insert cold-only values into GVN, or a later hot op
                // would pull a cold-snapshot calculation onto the hot path.
                if hot_live[vi] {
                    gvn.insert(key, (v, guest_idx));
                }
            }
        }

        if !blk_inserts.is_empty() {
            let old = core::mem::take(&mut f.blocks[bi].insts);
            let mut rebuilt = Vec::with_capacity(old.len() + blk_inserts.len());
            let mut ins_i = 0usize;
            for (idx, iv) in old.into_iter().enumerate() {
                while ins_i < blk_inserts.len() && blk_inserts[ins_i].0 == idx {
                    rebuilt.push(blk_inserts[ins_i].1);
                    ins_i += 1;
                }
                rebuilt.push(iv);
            }
            f.blocks[bi].insts = rebuilt;
        }
        if let Some(term) = &mut f.blocks[bi].term {
            map_term_uses(term, |a| subst[a.0 as usize]);
        }
        if nb > 1 && dom_children[bi] > 1 {
            let (mut sg, mut sm) = dom_snap_pool
                .pop()
                .unwrap_or_else(|| (FxMap::new(), VecMap::new()));
            sg.copy_from(&gvn);
            sm.copy_from(&mem);
            dom_snaps.push((bi, sg, sm, epoch));
        }

        // Only advance `last_state_block` for blocks that carry control forward
        // (empty side-exit blocks leave `last_state_block` at their predecessor
        // so the continuation block inherits its GVN/memory state).
        if block_had_insts || !matches!(f.blocks[bi].term, Some(Term::Exit { .. })) {
            last_state_block = Some(bi);
        }
    }

    for (vi, &sv) in subst.iter().enumerate() {
        if sv.0 as usize != vi || eliminated[vi] {
            any_changed = true;
            break;
        }
    }
    if any_changed {
        for (_, snap) in &mut f.snapshots {
            map_exit_state(snap, |a| subst[a.0 as usize]);
        }
        for (_, xs) in &mut f.x87_snapshots {
            map_x87_snapshot(xs, |a| subst[a.0 as usize]);
        }
        for (_, xs) in &mut f.x87_exits {
            map_x87_snapshot(xs, |a| subst[a.0 as usize]);
        }
        for b in &mut f.blocks {
            b.insts.retain(|v| !eliminated[v.0 as usize]);
        }
    }
    for (_, sg, sm, _) in dom_snaps.drain(..) {
        dom_snap_pool.push((sg, sm));
    }
    s.flags = [
        cold_trap,
        hot_live,
        fused_flag,
        proven_private,
        proven_readonly,
        eliminated,
        hw_tso_access,
    ];
    s.work = work;
    s.preds = preds;
    s.dom_children = dom_children;
    s.unique_pred = unique_pred;
    s.df_preds = gvn_preds;
    s.df_idom = idom;
    s.subst = subst;
    s.gvn = Some(gvn);
    s.mem = Some(mem);
    s.dom_snaps = dom_snaps;
    s.dom_snap_pool = dom_snap_pool;
    (any_changed, maybe_anchor)
}

fn map_x87_snapshot(xs: &mut X87Snapshot, mut f: impl FnMut(Value) -> Value) {
    if let Some(v) = &mut xs.fsw {
        *v = f(*v);
    }
    if let Some(v) = &mut xs.ftw {
        *v = f(*v);
    }
    for (idx, v) in &mut xs.st {
        *idx = f(*idx);
        *v = f(*v);
    }
    if let Some(v) = &mut xs.fip {
        *v = f(*v);
    }
    if let Some(v) = &mut xs.mmx_mask {
        *v = f(*v);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::frontend::build;
    use crate::ir::Op;
    use crate::policy::{AddrRange, Policy, PolicyHints, apply_with_hints};

    #[test]
    fn dead_flags_and_values_vanish() {
        // add eax, ebx; sub eax, ecx: the add's flags are dead.
        let mut f = build(&[0x01, 0xd8, 0x29, 0xc8], 0x1000, 16).unwrap();
        dce(&mut f);
        let flags: Vec<_> = f.blocks[0]
            .insts
            .iter()
            .filter(|&&v| matches!(f.op(v), Op::Flags { .. }))
            .collect();
        assert_eq!(flags.len(), 1);
        crate::ir::verify::verify(&f).unwrap();
    }

    #[test]
    fn constant_folding_and_identities_simplify_and_verify() {
        // mov rax, 3; add rax, 4; xor rbx, rbx; add rcx, 0; mov edx, edx; test eax, eax
        // (test overwrites earlier flags so add/xor/add fold completely!)
        #[rustfmt::skip]
        let code = [
            0x48, 0xc7, 0xc0, 0x03, 0x00, 0x00, 0x00, // mov rax, 3
            0x48, 0x83, 0xc0, 0x04,                   // add rax, 4 -> 7
            0x48, 0x31, 0xdb,                         // xor rbx, rbx -> 0
            0x48, 0x83, 0xc1, 0x00,                   // add rcx, 0 -> rcx
            0x85, 0xc0,                               // test eax, eax (kills prior flags)
        ];
        let mut f = build(&code, 0x1000, 16).unwrap();
        run(&mut f);
        crate::ir::verify::verify(&f).unwrap();
        let Some(Term::Exit { state, .. }) = &f.blocks[0].term else {
            panic!("expected exit");
        };
        assert_eq!(f.op(state.gpr[0].unwrap()), Op::Const(7));
        assert_eq!(f.op(state.gpr[3].unwrap()), Op::Const(0));
        assert_eq!(f.op(state.gpr[1].unwrap()), Op::GetReg(crate::ir::Gpr(1)));
    }

    #[test]
    fn gvn_deduplicates_tls_base_and_shared_address_calculations() {
        // mov rax, gs:[0x30]; mov rbx, gs:[0x58];
        // mov rcx, [rdi+r10*4]; mov rdx, [rdi+r10*4+0x10]
        #[rustfmt::skip]
        let code = [
            0x65, 0x48, 0x8b, 0x04, 0x25, 0x30, 0x00, 0x00, 0x00, // mov rax, gs:[0x30]
            0x65, 0x48, 0x8b, 0x1c, 0x25, 0x58, 0x00, 0x00, 0x00, // mov rbx, gs:[0x58]
            0x4a, 0x8b, 0x0c, 0x97,                               // mov rcx, [rdi+r10*4]
            0x4a, 0x8b, 0x54, 0x97, 0x10,                         // mov rdx, [rdi+r10*4+0x10]
        ];
        let mut f = build(&code, 0x1000, 16).unwrap();
        run(&mut f);
        crate::ir::verify::verify(&f).unwrap();
        let gs_reads = f.blocks[0]
            .insts
            .iter()
            .filter(|&&v| f.op(v) == Op::ReadHost(HostReg::GsBase))
            .count();
        assert_eq!(gs_reads, 1, "two gs: reads must share one ReadHost(GsBase)");
        // `rdi + (r10 << 2)` must be computed once (the +0x10 load reuses it).
        let shls = f.blocks[0]
            .insts
            .iter()
            .filter(|&&v| matches!(f.op(v), Op::Bin(BinOp::Shl, ..)))
            .count();
        assert_eq!(shls, 1, "r10 << 2 must be deduplicated");
    }

    #[test]
    fn plain_store_to_load_forwarding_and_readonly_load_cse() {
        // 1. Local stack store-to-load forwarding under Policy::Proven:
        //    sub rsp, 0x20; mov [rsp+8], rax; mov [rsp+0x10], rbx; mov rcx, [rsp+8]; mov rdx, [rsp+0x10]
        #[rustfmt::skip]
        let stack_code = [
            0x48, 0x83, 0xec, 0x20,       // sub rsp, 0x20
            0x48, 0x89, 0x44, 0x24, 0x08, // mov [rsp+8], rax
            0x48, 0x89, 0x5c, 0x24, 0x10, // mov [rsp+0x10], rbx (disjoint!)
            0x48, 0x8b, 0x4c, 0x24, 0x08, // mov rcx, [rsp+8]    -> forwarded rax!
            0x48, 0x8b, 0x54, 0x24, 0x10, // mov rdx, [rsp+0x10] -> forwarded rbx!
        ];
        let mut f = build(&stack_code, 0x1000, 16).unwrap();
        apply_with_hints(&mut f, Policy::Proven, &PolicyHints::EMPTY);
        run(&mut f);
        crate::ir::verify::verify(&f).unwrap();
        let loads = f.blocks[0]
            .insts
            .iter()
            .filter(|&&v| matches!(f.op(v), Op::Load { .. }))
            .count();
        assert_eq!(loads, 0, "both local-stack reloads must be forwarded");
        let Some(Term::Exit { state, .. }) = &f.blocks[0].term else {
            panic!("expected exit");
        };
        assert_eq!(f.op(state.gpr[1].unwrap()), Op::GetReg(crate::ir::Gpr(0))); // rcx = rax
        assert_eq!(f.op(state.gpr[2].unwrap()), Op::GetReg(crate::ir::Gpr(3))); // rdx = rbx

        // Under Policy::Strict, neither load may be forwarded!
        let mut f_strict = build(&stack_code, 0x1000, 16).unwrap();
        apply_with_hints(&mut f_strict, Policy::Strict, &PolicyHints::EMPTY);
        run(&mut f_strict);
        crate::ir::verify::verify(&f_strict).unwrap();
        let strict_loads = f_strict.blocks[0]
            .insts
            .iter()
            .filter(|&&v| matches!(f_strict.op(v), Op::Load { .. }))
            .count();
        assert_eq!(strict_loads, 2, "Strict TSO loads must never be forwarded");

        // 2. Intervening unknown store or fence must block forwarding.
        #[rustfmt::skip]
        let blocked = [
            0x48, 0x83, 0xec, 0x10,       // sub rsp, 0x10
            0x48, 0x89, 0x04, 0x24,       // mov [rsp], rax
            0x48, 0x89, 0x33,             // mov [rbx], rsi (unknown addr: may alias!)
            0x48, 0x8b, 0x0c, 0x24,       // mov rcx, [rsp] (must NOT forward!)
        ];
        let mut fb = build(&blocked, 0x1000, 16).unwrap();
        apply_with_hints(&mut fb, Policy::Proven, &PolicyHints::EMPTY);
        run(&mut fb);
        crate::ir::verify::verify(&fb).unwrap();
        let blocked_loads = fb.blocks[0]
            .insts
            .iter()
            .filter(|&&v| matches!(fb.op(v), Op::Load { .. }))
            .count();
        assert_eq!(
            blocked_loads, 1,
            "unknown intervening store must prevent forwarding"
        );

        // 3. Repeated PROOF_READONLY_PAGE load eliminates the second load.
        #[rustfmt::skip]
        let ro_code = [
            0x48, 0x8b, 0x05, 0xf9, 0x0f, 0x00, 0x00, // 0x1000: mov rax, [0x2000]
            0x48, 0x8b, 0x0d, 0xf2, 0x0f, 0x00, 0x00, // 0x1007: mov rcx, [0x2000]
        ];
        let ro = [AddrRange::new(0x2000, 0x2010)];
        let mut fro = build(&ro_code, 0x1000, 16).unwrap();
        apply_with_hints(
            &mut fro,
            Policy::Proven,
            &PolicyHints {
                readonly_ranges: &ro,
                ..PolicyHints::EMPTY
            },
        );
        run(&mut fro);
        crate::ir::verify::verify(&fro).unwrap();
        let ro_loads = fro.blocks[0]
            .insts
            .iter()
            .filter(|&&v| matches!(fro.op(v), Op::Load { .. }))
            .count();
        assert_eq!(ro_loads, 1, "second readonly load must be eliminated");
    }

    /// i386 IR after the optimiser.
    fn x86_ir(code: &[u8]) -> Func {
        let cfg = crate::frontend::Cfg {
            x86: true,
            ..crate::frontend::Cfg::default()
        };
        let mut f = crate::frontend::build_cfg(code, 0x40_1000, 64, cfg).unwrap();
        run(&mut f);
        crate::ir::verify::verify(&f).unwrap();
        f
    }

    /// Flags block params left, and `FlagsSel` values.
    fn flag_params_and_sels(f: &Func) -> (usize, usize) {
        let params = f
            .blocks
            .iter()
            .flat_map(|b| &b.params)
            .filter(|&&p| f.ty(p) == Ty::Flags)
            .count();
        let sels = f
            .blocks
            .iter()
            .flat_map(|b| &b.insts)
            .filter(|&&v| matches!(f.op(v), Op::FlagsSel { .. }))
            .count();
        (params, sels)
    }

    #[test]
    fn join_flags_only_a_fault_reads_become_a_selected_rebuild() {
        // cmp ebx, edx; jge L; inc ebx; L: mov cl, [ebx+esi]; cmp cl, 0x80
        let two = [
            0x39, 0xd3, 0x7d, 0x01, 0x43, 0x8a, 0x0c, 0x33, 0x80, 0xf9, 0x80,
        ];
        let f = x86_ir(&two);
        assert_eq!(flag_params_and_sels(&f), (0, 1), "{f}");
        // The snapshot of the load reads the select; the selector is an i32 param.
        let snap = f.snapshots.iter().find(|s| s.0 == 0x40_1005).unwrap();
        let fl = snap.1.flags.unwrap();
        let Op::FlagsSel { count, .. } = f.op(fl) else {
            panic!("{f}")
        };
        assert!(matches!(f.op(count), Op::Param(..)) && f.ty(count) == Ty::I32);

        // Three ways in; one arm's flags read memory: the loaded value is a param.
        #[rustfmt::skip]
        let three = [
            0x83, 0xf8, 0x01, 0x74, 0x09, 0x83, 0xf8, 0x02, 0x74, 0x08,
            0x2b, 0x1f, 0xeb, 0x05, 0x01, 0xcb, 0xeb, 0x01, 0x43,
            0x8a, 0x16, 0x80, 0xfa, 0x01,
        ];
        let f = x86_ir(&three);
        assert_eq!(flag_params_and_sels(&f), (0, 2), "{f}");
        let i32_params = f
            .blocks
            .iter()
            .flat_map(|b| &b.params)
            .filter(|&&p| f.ty(p) == Ty::I32)
            .count();
        assert_eq!(i32_params, 2, "selector + the loaded value: {f}");
    }

    #[test]
    fn join_flags_stay_a_param_when_anything_else_reads_them() {
        // A hot reader: `jc` after the load reads CF from the join.
        // cmp ebx, edx; jge L; inc ebx; L: mov cl, [ebx+esi]; jc out; cmp cl, 0x80; out:
        let hot = [
            0x39, 0xd3, 0x7d, 0x01, 0x43, 0x8a, 0x0c, 0x33, 0x72, 0x03, 0x80, 0xf9, 0x80,
        ];
        assert_eq!(flag_params_and_sels(&x86_ir(&hot)).1, 0);
        // An exit reads them: nothing overwrites the flags before the region ends.
        let exit = [0x39, 0xd3, 0x7d, 0x01, 0x43, 0x8a, 0x0c, 0x33];
        assert_eq!(flag_params_and_sels(&x86_ir(&exit)).1, 0);
        // Logic flags (one PF byte per edge) over a loaded value: cheaper than
        // a selector plus the value as a param.
        // test eax, eax; jz L; and ecx, [edi]; L: mov dl, [esi]; cmp dl, 1
        let cheap = [
            0x85, 0xc0, 0x74, 0x02, 0x23, 0x0f, 0x8a, 0x16, 0x80, 0xfa, 0x01,
        ];
        let f = x86_ir(&cheap);
        assert_eq!(flag_params_and_sels(&f), (1, 0), "{f}");
        // Without the load the second `test` only feeds the join: it goes too.
        let tie = [
            0x85, 0xc0, 0x74, 0x02, 0x85, 0xc9, 0x8a, 0x16, 0x80, 0xfa, 0x01,
        ];
        assert_eq!(flag_params_and_sels(&x86_ir(&tie)), (0, 1));
    }

    /// Guest loads left after `Policy::Proven` and the optimiser, with
    /// `tso_forward` on or off (`vec`: `relax_vector_tso`).
    fn loads_left(code: &[u8], x86: bool, vec: bool, hints: &PolicyHints<'_>, fwd: bool) -> usize {
        let cfg = crate::frontend::Cfg {
            x86,
            ..crate::frontend::Cfg::default()
        };
        let mut f = crate::frontend::build_cfg(code, 0x1000, 64, cfg).unwrap();
        let relax = crate::policy::Relax {
            vector_tso: vec,
            ..crate::policy::Relax::NONE
        };
        crate::policy::apply_with_relax(&mut f, Policy::Proven, hints, relax);
        run_cfg(
            &mut f,
            &mut Scratch::default(),
            Cfg {
                tso_forward: fwd,
                ..Cfg::default()
            },
        );
        crate::ir::verify::verify(&f).unwrap();
        f.blocks
            .iter()
            .flat_map(|b| &b.insts)
            .filter(|&&v| matches!(f.op(v), Op::Load { .. }))
            .count()
    }

    /// `(loads with tso_forward, loads without)` for x64 code, no hints.
    fn fwd64(code: &[u8]) -> (usize, usize) {
        let h = PolicyHints::EMPTY;
        (
            loads_left(code, false, false, &h, true),
            loads_left(code, false, false, &h, false),
        )
    }

    #[test]
    fn tso_forward_reuses_values_only_without_an_ordered_load_between() {
        // Reload of the same field, nothing between: one load.
        // mov eax, [rcx+8]; mov edx, [rcx+8]
        assert_eq!(fwd64(&[0x8b, 0x41, 0x08, 0x8b, 0x51, 0x08]), (1, 2));
        // An ordered load between may see a newer write the reload must see
        // too (MP: writer `[p]=1; [q]=1`, reader `[p]; [q]; [p]` can't read
        // 0, 1, 0): both loads stay.
        // mov eax, [rcx+8]; mov ebx, [rdx]; mov esi, [rcx+8]
        assert_eq!(
            fwd64(&[0x8b, 0x41, 0x08, 0x8b, 0x1a, 0x8b, 0x71, 0x08]),
            (3, 3)
        );
        // A store between only enters the store buffer: reuse across a
        // disjoint one, not across one that may alias.
        // mov eax, [rcx+8]; mov [rcx+0x10], ebx; mov esi, [rcx+8]
        assert_eq!(
            fwd64(&[0x8b, 0x41, 0x08, 0x89, 0x59, 0x10, 0x8b, 0x71, 0x08]),
            (1, 2)
        );
        // mov eax, [rcx+8]; mov [rdx], ebx; mov esi, [rcx+8]
        assert_eq!(
            fwd64(&[0x8b, 0x41, 0x08, 0x89, 0x1a, 0x8b, 0x71, 0x08]),
            (2, 2)
        );
        // Store forwarding: inc [rcx+0x10]; mov eax, [rcx+0x10]
        assert_eq!(fwd64(&[0xff, 0x41, 0x10, 0x8b, 0x41, 0x10]), (1, 2));
        // ... but not across an ordered load (another thread's later store
        // to `[p]` can be what that load's write followed).
        // mov [rcx+8], eax; mov ebx, [rdx]; mov esi, [rcx+8]
        assert_eq!(
            fwd64(&[0x89, 0x41, 0x08, 0x8b, 0x1a, 0x8b, 0x71, 0x08]),
            (2, 2)
        );
        // Fences and atomics end every reuse.
        // mov eax, [rcx]; mfence; mov edx, [rcx]
        assert_eq!(fwd64(&[0x8b, 0x01, 0x0f, 0xae, 0xf0, 0x8b, 0x11]), (2, 2));
        // mov eax, [rcx]; lock add [rdx], eax; mov esi, [rcx]
        assert_eq!(fwd64(&[0x8b, 0x01, 0xf0, 0x01, 0x02, 0x8b, 0x31]), (2, 2));
        // Test, branch, reload (`if (p->f) use(p->f)`): across the side exit.
        // cmp qword [rcx+8], 0; je +4; mov rax, [rcx+8]
        assert_eq!(
            fwd64(&[
                0x48, 0x83, 0x79, 0x08, 0x00, 0x74, 0x04, 0x48, 0x8b, 0x41, 0x08
            ]),
            (1, 2)
        );
        // Narrow-from-wide at the same address forwards via `Cast::Trunc`:
        // mov eax, [rcx+8]; mov dl, [rcx+8] -> 1 load; narrow-to-wide never shares:
        // mov al, [rcx+8]; mov edx, [rcx+8] -> 2 loads.
        assert_eq!(fwd64(&[0x8b, 0x41, 0x08, 0x8a, 0x51, 0x08]), (1, 2));
        assert_eq!(fwd64(&[0x8a, 0x41, 0x08, 0x8b, 0x51, 0x08]), (2, 2));
    }

    #[test]
    fn tso_forward_keeps_relaxed_values_out_of_ordered_loads() {
        let h = PolicyHints::EMPTY;
        // With `relax_vector_tso`, `movd` loads are plain (unproven).
        // movd xmm0, [rcx+8]; mov eax, [rcx+8]: the plain load may have run
        // late (after a later `ldapur`), so the TSO load can't take its value.
        let plain_first = [0x66, 0x0f, 0x6e, 0x41, 0x08, 0x8b, 0x41, 0x08];
        assert_eq!(loads_left(&plain_first, false, true, &h, true), 2);
        // The other way round is fine: a plain load needs no order.
        // mov eax, [rcx+8]; movd xmm0, [rcx+8]
        let tso_first = [0x8b, 0x41, 0x08, 0x66, 0x0f, 0x6e, 0x41, 0x08];
        assert_eq!(loads_left(&tso_first, false, true, &h, true), 1);
        // A relaxed load between that may read `[p]` ends the reuse (it could
        // see a newer `[p]` than the reload would: CoRR).
        // mov eax, [rcx+8]; movd xmm0, [rdx]; mov esi, [rcx+8]
        let alias = [0x8b, 0x41, 0x08, 0x66, 0x0f, 0x6e, 0x02, 0x8b, 0x71, 0x08];
        assert_eq!(loads_left(&alias, false, true, &h, true), 3);
        // ... a disjoint one doesn't (plain loads don't order later `ldapur`s).
        // mov eax, [rcx+8]; movd xmm0, [rcx+0x10]; mov esi, [rcx+8]
        let disjoint = [
            0x8b, 0x41, 0x08, 0x66, 0x0f, 0x6e, 0x41, 0x10, 0x8b, 0x71, 0x08,
        ];
        assert_eq!(loads_left(&disjoint, false, true, &h, true), 2);
    }

    #[test]
    fn tso_forward_never_hands_a_private_value_past_an_escape_and_a_load() {
        // `local = rax; publish(&local); wait (load); reload local`: once the
        // slot escaped and an ordered load ran, another thread's store may be
        // what the reload must see. (The pointer goes to a disjoint slot, so
        // the store itself doesn't drop the private value.)
        #[rustfmt::skip]
        let spin = [
            0x48, 0x83, 0xec, 0x20,       // sub rsp, 0x20
            0x48, 0x89, 0x44, 0x24, 0x08, // mov [rsp+8], rax    (private: plain)
            0x48, 0x8d, 0x54, 0x24, 0x08, // lea rdx, [rsp+8]
            0x48, 0x89, 0x54, 0x24, 0x10, // mov [rsp+0x10], rdx (escapes)
            0x8b, 0x0e,                   // mov ecx, [rsi]      (ordered load)
            0x48, 0x8b, 0x44, 0x24, 0x08, // mov rax, [rsp+8]    (must stay)
        ];
        let h = PolicyHints::EMPTY;
        assert_eq!(loads_left(&spin, false, false, &h, true), 2);
        // Without the ordered load the reload runs right after the store:
        // store forwarding.
        let mut no_wait = spin.to_vec();
        no_wait.drain(19..21);
        assert_eq!(loads_left(&no_wait, false, false, &h, true), 0);
        // A store that may alias the slot drops it either way.
        let mut alias = no_wait.clone();
        alias.splice(14..19, [0x48, 0x89, 0x13]); // mov [rbx], rdx
        assert_eq!(loads_left(&alias, false, false, &h, true), 1);
    }

    #[test]
    fn tso_forward_frame_values_outlive_ordered_loads() {
        // mov [rbp-8], eax; mov ecx, [rsi]; mov edx, [rbp-8], the frame
        // accesses proven private (`PROOF_FRAME_SLOT`).
        let code = [0x89, 0x45, 0xf8, 0x8b, 0x0e, 0x8b, 0x55, 0xf8];
        let fr = [
            AddrRange::new(0x1000, 0x1003),
            AddrRange::new(0x1005, 0x1008),
        ];
        let h = PolicyHints {
            frame_ranges: &fr,
            ..PolicyHints::EMPTY
        };
        assert_eq!(loads_left(&code, false, false, &h, true), 1);
        assert_eq!(loads_left(&code, false, false, &h, false), 2);
    }

    #[test]
    fn tso_forward_i386_sibling_fields_are_disjoint() {
        let h = PolicyHints::EMPTY;
        // mov eax, [ecx+8]; mov [ecx+0xc], edx; mov esi, [ecx+8]
        let code = [0x8b, 0x41, 0x08, 0x89, 0x51, 0x0c, 0x8b, 0x71, 0x08];
        assert_eq!(loads_left(&code, true, false, &h, true), 1);
        assert_eq!(loads_left(&code, true, false, &h, false), 2);
        // Overlapping store: mov eax, [ecx+8]; mov [ecx+0xa], dx; mov esi, [ecx+8]
        let overlap = [0x8b, 0x41, 0x08, 0x66, 0x89, 0x51, 0x0a, 0x8b, 0x71, 0x08];
        assert_eq!(loads_left(&overlap, true, false, &h, true), 2);
        // Same displacement off a different register may alias.
        // mov eax, [ecx+8]; mov [edx+0xc], ebx; mov esi, [ecx+8]
        let other = [0x8b, 0x41, 0x08, 0x89, 0x5a, 0x0c, 0x8b, 0x71, 0x08];
        assert_eq!(loads_left(&other, true, false, &h, true), 2);
        // `[ecx]` (no wrap: ecx is below 4 GiB) and `[ecx+4]` share a base.
        // mov eax, [ecx]; mov [ecx+4], edx; mov esi, [ecx]
        let zero = [0x8b, 0x01, 0x89, 0x51, 0x04, 0x8b, 0x31];
        assert_eq!(loads_left(&zero, true, false, &h, true), 1);
        // ... and `[ecx-4]`'s 4 bytes end where `[ecx]` starts.
        // mov eax, [ecx]; mov [ecx-4], edx; mov esi, [ecx]
        let below = [0x8b, 0x01, 0x89, 0x51, 0xfc, 0x8b, 0x31];
        assert_eq!(loads_left(&below, true, false, &h, true), 1);
        // mov eax, [ecx]; mov [ecx-2], edx (overlaps); mov esi, [ecx]
        let straddle = [0x8b, 0x01, 0x89, 0x51, 0xfe, 0x8b, 0x31];
        assert_eq!(loads_left(&straddle, true, false, &h, true), 2);
    }

    #[test]
    fn fold_const_cf_and_trivial_diamond() {
        // Real diamond where both arms have CF = 0 before `dec ecx; jnz 1b`:
        // 1: add rax, rcx; test cl, 1; jz 2f; add rax, 1; 2: dec ecx; jnz 1b; ret
        // `add rax, 1` can carry, so the `Ty::Flags` param must stay.
        let real_carry = [
            0x48, 0x01, 0xc8, 0xf6, 0xc1, 0x01, 0x74, 0x04, 0x48, 0x83, 0xc0, 0x01, 0xff, 0xc9,
            0x75, 0xf0, 0xc3,
        ];
        let mut f_carry = crate::frontend::build(&real_carry, 0x1000, 64).unwrap();
        run(&mut f_carry);
        assert!(
            f_carry
                .blocks
                .iter()
                .any(|b| b.params.iter().any(|&p| f_carry.ty(p) == Ty::Flags)),
            "add rax, 1 may set CF: join flags param must stay"
        );

        // Real diamond where both arms guarantee CF = 0 (`test` + `or rax, 1`):
        // join `Ty::Flags` param is eliminated while keeping the diamond blocks.
        let real_zero_cf = [
            0x48, 0x01, 0xc8, 0xf6, 0xc1, 0x01, 0x74, 0x04, 0x48, 0x83, 0xc8, 0x01, 0xff, 0xc9,
            0x75, 0xf0, 0xc3,
        ];
        let mut f_zcf = crate::frontend::build(&real_zero_cf, 0x1000, 64).unwrap();
        run(&mut f_zcf);
        assert!(
            f_zcf
                .blocks
                .iter()
                .all(|b| b.params.iter().all(|&p| f_zcf.ty(p) != Ty::Flags)),
            "test + or both clear CF: join flags param must be eliminated"
        );

        // Checked-loop split diamond (`add rax, 0` arm): constant CF=0 + empty arm
        // collapses to a single-block loop.
        let split = [
            0x48, 0x01, 0xc8, 0xf6, 0xc1, 0x01, 0x74, 0x04, 0x48, 0x83, 0xc0, 0x00, 0xff, 0xc9,
            0x75, 0xf0, 0xc3,
        ];
        let mut f_split = crate::frontend::build(&split, 0x1000, 64).unwrap();
        run(&mut f_split);
        // Only the loop's `jnz` back-edge + `ret` remain (3 blocks, 0 join params).
        assert_eq!(
            f_split.blocks.len(),
            3,
            "degenerate diamond collapses out of the loop body"
        );
        assert!(
            f_split.blocks.iter().all(|b| b.params.is_empty()),
            "collapsed loop has no join params"
        );
    }

    /// Under multi-threaded `PROOF_HW_TSO`, `Load [x]; Load [y]; Load [x]`
    /// MUST keep both loads of `[x]` (MP+reload x86-TSO rule), whereas under
    /// `PROOF_SINGLE_THREAD` the second load of `[x]` folds cleanly.
    #[test]
    fn hw_tso_preserves_mp_reload_while_single_thread_folds() {
        // mov eax, [rbx]; mov ecx, [rbx+8]; mov edx, [rbx]
        #[rustfmt::skip]
        let code = [
            0x8b, 0x03,       // mov eax, [rbx]
            0x8b, 0x4b, 0x08, // mov ecx, [rbx+8]
            0x8b, 0x13,       // mov edx, [rbx]
        ];
        let count_loads = |f: &Func| -> usize {
            f.blocks
                .iter()
                .flat_map(|b| b.insts.iter())
                .filter(|&&v| matches!(f.op(v), Op::Load { .. }))
                .count()
        };

        let mut f_hw = build(&code, 0x1000, 64).unwrap();
        crate::policy::apply_with_relax(
            &mut f_hw,
            Policy::Proven,
            &PolicyHints::EMPTY,
            crate::policy::Relax {
                hw_tso: true,
                ..crate::policy::Relax::NONE
            },
        );
        run_cfg(
            &mut f_hw,
            &mut Scratch::default(),
            Cfg {
                tso_forward: true,
                ..Cfg::default()
            },
        );
        assert_eq!(
            count_loads(&f_hw),
            3,
            "PROOF_HW_TSO must not fold across Load [y]"
        );

        let mut f_st = build(&code, 0x1000, 64).unwrap();
        crate::policy::apply_with_relax(
            &mut f_st,
            Policy::Proven,
            &PolicyHints::EMPTY,
            crate::policy::Relax {
                single_thread: true,
                ..crate::policy::Relax::NONE
            },
        );
        run_cfg(
            &mut f_st,
            &mut Scratch::default(),
            Cfg {
                tso_forward: true,
                ..Cfg::default()
            },
        );
        assert_eq!(
            count_loads(&f_st),
            2,
            "PROOF_SINGLE_THREAD may fold redundant Load [x]"
        );
    }

    #[test]
    fn diamond_merge_inherits_idom_gvn_and_fcmp_defer_uses_cold_op() {
        // 1. Dominator-tree GVN across a diamond merge deduplicates `gs:[0x30]`
        //    computed in Block(0) and repeated in the merge block.
        #[rustfmt::skip]
        let diamond_tls = [
            0x65, 0x48, 0x8b, 0x04, 0x25, 0x30, 0x00, 0x00, 0x00, // mov rax, gs:[0x30]
            0x85, 0xc9,                                           // test ecx, ecx
            0x74, 0x03,                                           // je merge
            0x48, 0xff, 0xc0,                                     // inc rax
            // merge:
            0x65, 0x48, 0x8b, 0x14, 0x25, 0x30, 0x00, 0x00, 0x00, // mov rdx, gs:[0x30]
            0x48, 0x01, 0xd0,                                     // add rax, rdx
            0xc3,                                                 // ret
        ];
        let mut f =
            crate::frontend::build_cfg(&diamond_tls, 0x1000, 64, crate::frontend::Cfg::default())
                .unwrap();
        run_cfg(&mut f, &mut Scratch::default(), Cfg::default());
        let gs_reads = f
            .blocks
            .iter()
            .flat_map(|b| b.insts.iter())
            .filter(|&&v| matches!(f.op(v), Op::ReadHost(HostReg::GsBase)))
            .count();
        assert_eq!(gs_reads, 1, "diamond merge must reuse idom GsBase:\n{f}");

        // 2. Join flags deferred from `ucomiss` clone as `FlagOp::FCmpCold` (`has_effect() == false`).
        #[rustfmt::skip]
        let fcmp_join = [
            0x85, 0xc9,                   // test ecx, ecx
            0x74, 0x05,                   // je else_arm
            0x0f, 0x2e, 0xc1,             // ucomiss xmm0, xmm1
            0xeb, 0x03,                   // jmp merge
            // else_arm:
            0x0f, 0x2e, 0xc2,             // ucomiss xmm0, xmm2
            // merge: fault reads flags, then flags are overwritten before ret
            0x8b, 0x03,                   // mov eax, [rbx]
            0x31, 0xd2,                   // xor edx, edx
            0xc3,                         // ret
        ];
        let mut f2 =
            crate::frontend::build_cfg(&fcmp_join, 0x2000, 64, crate::frontend::Cfg::default())
                .unwrap();
        run_cfg(&mut f2, &mut Scratch::default(), Cfg::default());
        let has_cold = f2.blocks.iter().skip(1).any(|b| {
            b.insts.iter().any(|&v| {
                matches!(
                    f2.op(v),
                    Op::Flags {
                        op: FlagOp::FCmpCold { .. },
                        ..
                    }
                )
            })
        });
        assert!(
            has_cold,
            "deferred ucomiss in join must use FCmpCold:\n{f2}"
        );
    }

    #[test]
    fn xor_simplification_cancels_xor_not_sub() {
        // `(rax - rcx) ^ rcx` must NOT collapse to `rax`; flags overwritten before ret.
        #[rustfmt::skip]
        let sub_then_xor = [
            0x48, 0x29, 0xc8, // sub rax, rcx
            0x48, 0x31, 0xc8, // xor rax, rcx
            0x31, 0xd2,       // xor edx, edx
            0xc3,             // ret
        ];
        let mut f1 =
            crate::frontend::build_cfg(&sub_then_xor, 0x1000, 64, crate::frontend::Cfg::default())
                .unwrap();
        run_cfg(&mut f1, &mut Scratch::default(), Cfg::default());
        let has_xor = f1
            .blocks
            .iter()
            .flat_map(|b| b.insts.iter())
            .any(|&v| matches!(f1.op(v), Op::Bin(BinOp::Xor, ..)));
        assert!(has_xor, "(x - y) ^ y must not fold to x:\n{f1}");

        // `(rax ^ rcx) ^ rcx` MUST collapse to `rax` when flags are dead.
        #[rustfmt::skip]
        let xor_then_xor = [
            0x48, 0x31, 0xc8, // xor rax, rcx
            0x48, 0x31, 0xc8, // xor rax, rcx
            0x31, 0xd2,       // xor edx, edx
            0xc3,             // ret
        ];
        let mut f2 =
            crate::frontend::build_cfg(&xor_then_xor, 0x2000, 64, crate::frontend::Cfg::default())
                .unwrap();
        run_cfg(&mut f2, &mut Scratch::default(), Cfg::default());
        let has_xor2 = f2
            .blocks
            .iter()
            .flat_map(|b| b.insts.iter())
            .any(|&v| f2.ty(v) == Ty::I64 && matches!(f2.op(v), Op::Bin(BinOp::Xor, ..)));
        assert!(!has_xor2, "(x ^ y) ^ y must fold to x:\n{f2}");
    }

    #[test]
    fn vtoint_vfromint_folds_and_emits_zero_fmov_for_movss_copy() {
        use crate::policy::Policy;
        use crate::{Mode, Options, translate};

        // 32-bit DXVK-style float copy (`movss xmm0, [eax]; movss [edx], xmm0`
        // followed by overwriting `xmm0` before `ret`): must emit zero `fmov`
        // (GPR <-> FP transfer) instructions under both `Strict` and `Proven`.
        #[rustfmt::skip]
        let movss_copy = [
            0xf3, 0x0f, 0x10, 0x00,       // movss xmm0, [eax]
            0xf3, 0x0f, 0x11, 0x02,       // movss [edx], xmm0
            0xf3, 0x0f, 0x10, 0x40, 0x04, // movss xmm0, [eax+4]
            0xf3, 0x0f, 0x11, 0x42, 0x04, // movss [edx+4], xmm0
            0x0f, 0x28, 0xc1,             // movaps xmm0, xmm1
            0xc3,                         // ret
        ];
        // AArch64 `FMOV` between GPR and S/D registers:
        //   0x1e260000 = fmov w_d, s_n / 0x1e270000 = fmov s_d, w_n
        //   0x9e660000 = fmov x_d, d_n / 0x9e670000 = fmov d_d, x_n
        let is_gpr_fp_fmov = |w: u32| -> bool {
            matches!(
                w & 0xffff_fc00,
                0x1e26_0000 | 0x1e27_0000 | 0x9e66_0000 | 0x9e67_0000
            )
        };
        for policy in [Policy::Strict, Policy::Proven] {
            let opts = Options {
                mode: Mode::X86,
                policy,
                ..Options::default()
            };
            let out = translate(&movss_copy, 0x1000, &opts).unwrap();
            let hot_bytes = if out.hot_len == 0 {
                out.code.len()
            } else {
                out.hot_len as usize
            };
            let hot_words = hot_bytes / 4;
            let fmovs = (0..hot_words)
                .filter(|&i| {
                    let w = u32::from_le_bytes(out.code[i * 4..(i + 1) * 4].try_into().unwrap());
                    is_gpr_fp_fmov(w)
                })
                .count();
            assert_eq!(
                fmovs, 0,
                "movss copy under {policy:?} should emit zero GPR<->FP fmovs, got {fmovs}"
            );
        }

        // Mixed-width `VToInt(VFromInt(x))`: `movd xmm0, eax; movq rax, xmm0`
        // must fold to `zext.i64(eax)` (and `movq xmm0, rcx; movd ecx, xmm0` to `trunc.i32(rcx)`).
        #[rustfmt::skip]
        let mixed = [
            0x66, 0x0f, 0x6e, 0xc0,       // movd xmm0, eax
            0x66, 0x48, 0x0f, 0x7e, 0xc0, // movq rax, xmm0
            0x66, 0x48, 0x0f, 0x6e, 0xc1, // movq xmm0, rcx
            0x66, 0x0f, 0x7e, 0xc1,       // movd ecx, xmm0
            0x0f, 0x28, 0xc1,             // movaps xmm0, xmm1
            0xc3,                         // ret
        ];
        let mut f = crate::frontend::build_cfg(&mixed, 0x2000, 64, crate::frontend::Cfg::default())
            .unwrap();
        run_cfg(&mut f, &mut Scratch::default(), Cfg::default());
        crate::ir::verify::verify(&f).unwrap();
        let any_vroundtrip = f.blocks.iter().flat_map(|b| b.insts.iter()).any(|&v| {
            matches!(f.op(v), Op::VToInt(_) | Op::VFromInt(_))
                && !matches!(f.op(v), Op::VFromInt(z) if konst(&f, z) == Some(0))
        });
        assert!(
            !any_vroundtrip,
            "mixed-width VToInt(VFromInt) must fold without round-tripping through V128:\n{f}"
        );
    }

    #[test]
    fn trunc_add_sub_constant_cancels_and_epilogue_esp_fault_adds_sink() {
        use crate::policy::Policy;
        use crate::{Mode, Options, translate};

        // 32-bit `lea ecx, [eax + 0x10]; sub ecx, 0x10; xor edx, edx; ret`:
        // `sub.i32(trunc.i32(add.i64(eax, 0x10)), 0x10)` must cancel cleanly to `eax`.
        #[rustfmt::skip]
        let lea_sub = [
            0x8d, 0x48, 0x10, // lea ecx, [eax + 0x10]
            0x83, 0xe9, 0x10, // sub ecx, 0x10
            0x31, 0xd2,       // xor edx, edx (kills flags)
            0xc3,             // ret
        ];
        let mut f = crate::frontend::build_cfg(
            &lea_sub,
            0x1000,
            64,
            crate::frontend::Cfg {
                x86: true,
                ..Default::default()
            },
        )
        .unwrap();
        run_cfg(&mut f, &mut Scratch::default(), Cfg::default());
        crate::ir::verify::verify(&f).unwrap();
        let any_add_sub_16 = f.blocks.iter().flat_map(|b| b.insts.iter()).any(|&v| {
            matches!(f.op(v), Op::Bin(BinOp::Add | BinOp::Sub, _, c) if konst(&f, c) == Some(0x10))
        });
        assert!(
            !any_add_sub_16,
            "trunc(w + 0x10) - 0x10 must cancel cleanly:\n{f}"
        );

        // 32-bit epilogue `pop ebx; pop esi; pop edi; pop ebp; ret` under
        // `wrap_guard_ends`: intermediate `ESP + 4/8/12/16` are only needed by
        // cold fault snapshots and must NOT emit hot `add` instructions on `w19/x19`.
        #[rustfmt::skip]
        let epilogue = [
            0x5b, // pop ebx
            0x5e, // pop esi
            0x5f, // pop edi
            0x5d, // pop ebp
            0xc3, // ret
        ];
        let opts = Options {
            mode: Mode::X86,
            policy: Policy::Proven,
            wrap_guard_ends: true,
            tso_forward: true,
            ..Options::default()
        };
        let c = translate(&epilogue, 0x2000, &opts).unwrap();
        let hot = c.hot();
        // AArch64 `ADD (immediate)` (32b: 0x1100_0000, 64b: 0x9100_0000) with Rn = 19 (X86_ESP).
        let esp_adds = c.code[..hot]
            .as_chunks::<4>()
            .0
            .iter()
            .map(|w| u32::from_le_bytes(*w))
            .filter(|&w| {
                let op = w & 0x7f80_0000;
                let rn = (w >> 5) & 0x1f;
                op == 0x1100_0000 && rn == 19
            })
            .count();
        assert_eq!(
            esp_adds, 1,
            "32-bit 4-pop epilogue should emit only 1 hot ESP add (+20), got {esp_adds} (hot={hot} B)"
        );
    }
}
