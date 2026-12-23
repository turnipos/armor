//! Share equivalent fault-recovery stubs (allocated code, before encoding).
//!
//! Every faulting guest access has its own cold stub: write the exact guest
//! state of that instruction back, then `x16 = pc; x17 = reason; br glue`
//! (`lower::push_trap`). Neighbouring accesses usually write the same state
//! back (same registers, same x87 slots), so their stubs differ only in the
//! `pc` and in which scratch registers the allocator picked. One copy of each
//! such body is kept: the first stub sets the pc register *before* its body,
//! then falls into it; every equivalent stub becomes `xK = pc; b body` (`xK`
//! is `x16` itself, or a scratch register the body never touches, copied to
//! `x16` after the body).
//!
//! Two bodies are equivalent when they are the same instructions after
//! renaming the registers each writes before reading (dead after the stub,
//! which never returns) and every register read before written is the same
//! physical register. Then running one body's code at the other's fault point
//! computes exactly what the other would: same inputs, same effects. Bodies
//! that load PC-relative data or branch out are left alone.
use super::a64::{AluOp, Shift, Sz};
use super::a64::{Inst, Kind, Label, PReg};
use super::ra::AInst;
use super::{SCRATCH0, SCRATCH1};
use alloc::vec::Vec;

/// A register in a canonical body: an input (by physical register) or the
/// `n`th value the body itself wrote.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Tok {
    In(PReg),
    Tmp(u32),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum CInst {
    I(Inst<Tok>),
    /// A label bound in the body (by first-seen index).
    L(u32),
}

/// One fault stub in the allocated stream.
struct Stub {
    /// Index of its entry `Label`.
    start: usize,
    /// First instruction of the `x16 = pc` sequence.
    pc_seq: usize,
    /// Index of the final `br x30` (inclusive end).
    end: usize,
    /// Its canonical body: `StubBufs::canon[canon.0..canon.1]`.
    canon: (usize, usize),
    /// Physical registers the body names (bit per `PReg`).
    used: u128,
}

/// Buffers [`share_fault_stubs`] reuses across compiles (part of the
/// backend `Scratch`).
#[derive(Default)]
pub(super) struct StubBufs {
    is_stub_label: Vec<bool>,
    refs: Vec<u32>,
    stubs: Vec<Stub>,
    /// Every stub's canonical body, back to back.
    canon: Vec<CInst>,
    labels: Vec<(Label, u32)>,
    bound: Vec<Label>,
    inner_refs: Vec<(Label, u32)>,
    rep: Vec<usize>,
    shared: Vec<Option<(Label, PReg)>>,
    /// The rewritten code after [`share_fault_stubs`] returned `true`.
    pub(super) out: Vec<AInst>,
}

/// [`canon`]'s per-body lists.
struct CanonBufs<'a> {
    labels: &'a mut Vec<(Label, u32)>,
    bound: &'a mut Vec<Label>,
    inner_refs: &'a mut Vec<(Label, u32)>,
}

fn target_label<T>(i: &Inst<T>) -> Option<Label> {
    match i {
        Inst::B(l) | Inst::Bcond(_, l) => Some(*l),
        Inst::Cbz { target, .. } | Inst::Tbz { target, .. } => Some(*target),
        _ => None,
    }
}

fn with_label<T: Copy>(i: Inst<T>, l: Label) -> Inst<T> {
    match i {
        Inst::B(_) => Inst::B(l),
        Inst::Bcond(c, _) => Inst::Bcond(c, l),
        Inst::Cbz { nz, sz, rt, .. } => Inst::Cbz {
            nz,
            sz,
            rt,
            target: l,
        },
        Inst::Tbz { nz, rt, bit, .. } => Inst::Tbz {
            nz,
            rt,
            bit,
            target: l,
        },
        i => i,
    }
}

/// Writes only `x16` (an immediate move: `movz`/`movk`/`movn`/`orr`).
fn sets_pc_reg(i: &Inst<PReg>) -> bool {
    let mut only = true;
    let mut def = false;
    i.map(&mut |r, k| {
        match (r, k) {
            (SCRATCH0, Kind::Def | Kind::UseDef) => def = true,
            (PReg::ZR, Kind::Use) => {}
            _ => only = false,
        }
        r
    });
    only && def && target_label(i).is_none()
}

/// Registers no glue reads after a stub: `x6`, `x7`, `x9`–`x17`, `x24`, `x30`,
/// `v16`–`v31` (`x23` = pinned `RAS_SP` saved by `glue::save`); in
/// [`crate::Mode::X86`] also the homes of the dead guest registers that mode
/// lacks (`x2`–`x5`, `x21`–`x22`; `x20` is pinned `FS_BASE_REG`, and `v8`–`v15`
/// hold the x87 slots there).
fn scratch(r: PReg, x86: bool) -> bool {
    matches!(r.0, 6 | 7 | 9..=17 | 24 | 30 | 80..=95) || x86 && matches!(r.0, 2..=5 | 21..=22)
}

/// Append the canonical body `code[from..to]` to `out`; `None` (and `out`
/// unchanged) if it can't be shared.
fn canon(
    code: &[AInst],
    from: usize,
    to: usize,
    refs: &[u32],
    x86: bool,
    out: &mut Vec<CInst>,
    b: CanonBufs<'_>,
) -> Option<u128> {
    let base = out.len();
    let r = canon_into(code, from, to, refs, x86, out, b);
    if r.is_none() {
        out.truncate(base);
    }
    r
}

fn canon_into(
    code: &[AInst],
    from: usize,
    to: usize,
    refs: &[u32],
    x86: bool,
    out: &mut Vec<CInst>,
    b: CanonBufs<'_>,
) -> Option<u128> {
    let CanonBufs {
        labels,
        bound,
        inner_refs,
    } = b;
    labels.clear();
    bound.clear();
    inner_refs.clear();
    let mut used = 0u128;
    // The temp each scratch register holds (`u32::MAX`: none yet).
    let mut regs = [u32::MAX; 128];
    let mut ntmp = 0u32;
    let lref = |l: Label, labels: &mut Vec<(Label, u32)>| -> u32 {
        if let Some(&(_, k)) = labels.iter().find(|e| e.0 == l) {
            return k;
        }
        let k = labels.len() as u32;
        labels.push((l, k));
        k
    };
    for a in &code[from..to] {
        match a {
            AInst::Label(l) => {
                bound.push(*l);
                out.push(CInst::L(lref(*l, labels)));
            }
            AInst::I(i) => {
                if matches!(
                    i,
                    Inst::Adr { .. }
                        | Inst::LdrLit { .. }
                        | Inst::Bl(_)
                        | Inst::Br(_)
                        | Inst::Blr(_)
                        | Inst::Ret(_)
                ) {
                    return None;
                }
                let mut ok = true;
                let mut ci = i.map(&mut |r, k| {
                    used |= 1u128 << r.0;
                    // Guest homes, x28, SP: what the glue reads after the
                    // stub. Never renamed, whatever the body does to them.
                    if !scratch(r, x86) {
                        return Tok::In(r);
                    }
                    let slot = &mut regs[r.0 as usize];
                    let cur = (*slot != u32::MAX).then_some(*slot);
                    match k {
                        Kind::Use => cur.map_or(Tok::In(r), Tok::Tmp),
                        // A read-modify-write of an input stays an input.
                        Kind::UseDef => match cur {
                            Some(t) => Tok::Tmp(t),
                            None => {
                                ok = false;
                                Tok::In(r)
                            }
                        },
                        Kind::Def => {
                            let t = ntmp;
                            ntmp += 1;
                            *slot = t;
                            Tok::Tmp(t)
                        }
                    }
                });
                if !ok {
                    return None;
                }
                if let Some(l) = target_label(i) {
                    match inner_refs.iter_mut().find(|e| e.0 == l) {
                        Some(e) => e.1 += 1,
                        None => inner_refs.push((l, 1)),
                    }
                    ci = with_label(ci, Label(lref(l, labels)));
                }
                out.push(CInst::I(ci));
            }
            AInst::GuestPc(_) | AInst::Fault(_) => return None,
        }
    }
    // Branches stay inside the body, and nothing outside branches in.
    for &(l, n) in inner_refs.iter() {
        if !bound.contains(&l) || refs.get(l.0 as usize).copied().unwrap_or(0) != n {
            return None;
        }
    }
    for l in bound.iter() {
        if refs.get(l.0 as usize).copied().unwrap_or(0)
            != inner_refs.iter().find(|e| e.0 == *l).map_or(0, |e| e.1)
        {
            return None;
        }
    }
    Some(used)
}

/// Rewrite `code`, sharing equivalent fault stubs; `next_label` is the first
/// unused label id (new labels are taken from it), `pinned` the labels side
/// tables name (exit and inline-cache sites): a body binding one is kept.
/// `true`: the rewritten code is in `b.out`; `false`: nothing shared.
/// Only stubs at or after `from` (the cold part) are considered, so
/// `code[..from]` comes back unchanged.
pub(super) fn share_fault_stubs(
    code: &[AInst],
    from: usize,
    next_label: &mut u32,
    x86: bool,
    pinned: &[Label],
    b: &mut StubBufs,
) -> bool {
    let StubBufs {
        is_stub_label,
        refs,
        stubs,
        canon: canons,
        labels,
        bound,
        inner_refs,
        rep,
        shared,
        out,
    } = b;
    is_stub_label.clear();
    refs.clear();
    stubs.clear();
    canons.clear();
    let grow = |v: &mut Vec<u32>, l: Label| {
        if v.len() <= l.0 as usize {
            v.resize(l.0 as usize + 1, 0);
        }
    };
    for &l in pinned {
        grow(refs, l);
        refs[l.0 as usize] += 1;
    }
    for a in code {
        match a {
            AInst::Fault(l) => {
                if is_stub_label.len() <= l.0 as usize {
                    is_stub_label.resize(l.0 as usize + 1, false);
                }
                is_stub_label[l.0 as usize] = true;
            }
            AInst::I(i) => {
                let t = match i {
                    Inst::Adr { target, .. } | Inst::LdrLit { target, .. } => Some(*target),
                    Inst::Bl(l) => Some(*l),
                    i => target_label(i),
                };
                if let Some(l) = t {
                    grow(refs, l);
                    refs[l.0 as usize] += 1;
                }
            }
            _ => {}
        }
    }
    if is_stub_label.iter().filter(|&&b| b).count() < 2 {
        return false;
    }
    // Find the stubs: `Label(fault) .. x16 = pc; x17 = reason; ldr x30; br x30`.
    let mut i = from;
    while i < code.len() {
        let AInst::Label(l) = code[i] else {
            i += 1;
            continue;
        };
        if !is_stub_label.get(l.0 as usize).copied().unwrap_or(false)
            || refs.get(l.0 as usize).copied().unwrap_or(0) != 0
        {
            i += 1;
            continue;
        }
        let Some(end) = (i + 1..code.len())
            .find(|&j| matches!(code[j], AInst::I(Inst::Br(_)) | AInst::Fault(_)))
        else {
            break;
        };
        let tail_ok = end >= i + 4
            && code[end] == AInst::I(Inst::Br(PReg::LR))
            && matches!(code[end - 1], AInst::I(Inst::Ld { rt: PReg::LR, .. }))
            && matches!(code[end - 2], AInst::I(Inst::MovWide { rd: SCRATCH1, .. }));
        if !tail_ok {
            i = end;
            continue;
        }
        let mut pc_seq = end - 2;
        while pc_seq > i + 1 && matches!(&code[pc_seq - 1], AInst::I(x) if sets_pc_reg(x)) {
            pc_seq -= 1;
        }
        if pc_seq == end - 2 {
            i = end;
            continue;
        }
        let cb = CanonBufs {
            labels,
            bound,
            inner_refs,
        };
        let c0 = canons.len();
        if let Some(used) = canon(code, i + 1, pc_seq, refs, x86, canons, cb) {
            // The reason/glue tail is part of what must match.
            for a in &code[end - 2..=end] {
                if let AInst::I(x) = a {
                    canons.push(CInst::I(x.map(&mut |r, _| Tok::In(r))));
                }
            }
            stubs.push(Stub {
                start: i,
                pc_seq,
                end,
                canon: (c0, canons.len()),
                used,
            });
        }
        i = end + 1;
    }
    // Each stub's representative (the first equivalent one).
    rep.clear();
    rep.extend(0..stubs.len());
    let body = |s: &Stub| &canons[s.canon.0..s.canon.1];
    let mut any = false;
    for k in 1..stubs.len() {
        if let Some(r) = (0..k).find(|&r| rep[r] == r && body(&stubs[r]) == body(&stubs[k])) {
            rep[k] = r;
            any = true;
        }
    }
    if !any {
        return false;
    }
    // Per representative: the shared body's label and the pc register.
    shared.clear();
    shared.resize(stubs.len(), None);
    for (k, &r) in rep.iter().enumerate() {
        if r == k || shared[r].is_some() {
            continue;
        }
        let used = stubs[r].used;
        let free = |p: PReg| used & (1u128 << p.0) == 0;
        if let Some(pc_reg) = [SCRATCH0, PReg(15), PReg(14), PReg(13), PReg(12), PReg(11)]
            .into_iter()
            .find(|&p| free(p))
        {
            shared[r] = Some((Label(*next_label), pc_reg));
            *next_label += 1;
        }
    }
    // No free pc register: those stay as they are.
    for (k, r) in rep.iter_mut().enumerate() {
        if shared[*r].is_none() {
            *r = k;
        }
    }
    let pc_seq = |s: &Stub, pc_reg: PReg, out: &mut Vec<AInst>| {
        for a in &code[s.pc_seq..s.end - 2] {
            if let AInst::I(i) = a {
                out.push(AInst::I(
                    i.map(&mut |r, _| if r == SCRATCH0 { pc_reg } else { r }),
                ));
            }
        }
    };
    out.clear();
    out.reserve(code.len());
    let mut at = 0;
    for (k, s) in stubs.iter().enumerate() {
        out.extend_from_slice(&code[at..s.start + 1]);
        match shared[rep[k]] {
            // `xK = pc; b body`.
            Some((l, pc_reg)) if rep[k] != k => {
                pc_seq(s, pc_reg, out);
                out.push(AInst::I(Inst::B(l)));
            }
            // `xK = pc`, then the shared body, `x16 = xK` and the tail.
            Some((l, pc_reg)) => {
                pc_seq(s, pc_reg, out);
                out.push(AInst::Label(l));
                out.extend_from_slice(&code[s.start + 1..s.pc_seq]);
                if pc_reg != SCRATCH0 {
                    out.push(AInst::I(Inst::Alu {
                        op: AluOp::Orr,
                        sz: Sz::X,
                        rd: SCRATCH0,
                        rn: PReg::ZR,
                        rm: pc_reg,
                        shift: Shift::Lsl,
                        amt: 0,
                    }));
                }
                out.extend_from_slice(&code[s.end - 2..=s.end]);
            }
            None => out.extend_from_slice(&code[s.start + 1..=s.end]),
        }
        at = s.end + 1;
    }
    out.extend_from_slice(&code[at..]);
    true
}
