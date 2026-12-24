//! IR verifier: placement, types, terminators and dominance. Runs in tests
//! and debug builds after every pass that builds or rewrites a [`Func`].

use super::{BinOp, Block, Cast, ExitKind, FlagOp, Func, Op, Term, Ty, UnOp, Value};
use alloc::format;
use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;

/// Check `f`; the error names the first broken rule.
pub fn verify(f: &Func) -> Result<(), String> {
    let n = f.insts.len();
    let nb = f.blocks.len();
    // Placement: every value lives in exactly one block (as param or inst).
    let mut place: Vec<Option<(u32, usize)>> = vec![None; n];
    for (bi, b) in f.blocks.iter().enumerate() {
        for (pi, &p) in b.params.iter().enumerate() {
            check_place(&mut place, p, bi as u32, 0)?;
            if f.op(p) != Op::Param(Block(bi as u32), pi as u32) {
                return Err(format!("{p}: param slot mismatch"));
            }
        }
        for (ii, &v) in b.insts.iter().enumerate() {
            check_place(&mut place, v, bi as u32, ii + 1)?;
        }
    }
    // CFG: terminators, targets, predecessors.
    let mut preds: Vec<Vec<usize>> = vec![Vec::new(); nb];
    for (bi, b) in f.blocks.iter().enumerate() {
        let t = b
            .term
            .as_ref()
            .ok_or_else(|| format!("b{bi}: no terminator"))?;
        for s in t.succs() {
            if s.0 as usize >= nb {
                return Err(format!("b{bi}: target {s} out of range"));
            }
            if s.0 == 0 {
                return Err(format!("b{bi}: branches to the entry block"));
            }
            preds[s.0 as usize].push(bi);
        }
        match t {
            Term::Br(s, args) => {
                let params = &f.block(*s).params;
                if params.len() != args.len() {
                    return Err(format!("b{bi}: {} args for {s}", args.len()));
                }
                for (a, p) in args.iter().zip(params) {
                    if f.ty(*a) != f.ty(*p) {
                        return Err(format!("b{bi}: arg {a} type differs from {p}"));
                    }
                }
            }
            Term::BrIf { cond, then, els } => {
                expect(f, *cond, Ty::B1)?;
                for s in [then, els] {
                    if !f.block(*s).params.is_empty() {
                        return Err(format!("b{bi}: brif to {s} with params"));
                    }
                }
            }
            Term::Exit { kind, state } => {
                match kind {
                    ExitKind::Indirect(t) | ExitKind::Ret(t) => expect(f, *t, Ty::I64)?,
                    ExitKind::CallDirect { ret, .. } => expect(f, *ret, Ty::I64)?,
                    ExitKind::CallIndirect { target, ret, .. } => {
                        expect(f, *target, Ty::I64)?;
                        expect(f, *ret, Ty::I64)?;
                    }
                    ExitKind::Direct { .. } | ExitKind::Trap { .. } => {}
                    ExitKind::RepString { ty, .. } => {
                        if !ty.is_int() {
                            return Err("rep_string needs an integer element type".into());
                        }
                    }
                }
                for &g in state.gpr.iter().flatten() {
                    expect(f, g, Ty::I64)?;
                }
                for &x in state.xmm.iter().flatten() {
                    expect(f, x, Ty::V128)?;
                }
                for &y in state.ymm_hi.iter().flatten() {
                    expect(f, y, Ty::V128)?;
                }
                for &x in state.x87.iter().flatten() {
                    expect(f, x, Ty::I64)?;
                }
                if state.x87.iter().any(Option::is_some) && !f.x87_pinned() {
                    return Err("x87 homes written in an unpinned region".into());
                }
                if let Some(fl) = state.flags {
                    expect(f, fl, Ty::Flags)?;
                }
            }
        }
    }
    let dom = dominators(&preds)?;
    let dominates = |def: Value, user_block: usize, user_pos: usize| -> Result<(), String> {
        let (db, dp) = place[def.0 as usize].ok_or_else(|| format!("{def} is not placed"))?;
        let ok = if db as usize == user_block {
            dp < user_pos
        } else {
            dom[user_block][db as usize]
        };
        if ok {
            Ok(())
        } else {
            Err(format!("{def} does not dominate its use in b{user_block}"))
        }
    };
    let mut pc_place: Vec<(u64, usize, usize)> = Vec::new();
    for (bi, b) in f.blocks.iter().enumerate() {
        for (ii, &v) in b.insts.iter().enumerate() {
            let op = f.op(v);
            if let Op::GuestPc(p) = op {
                pc_place.push((p, bi, ii + 1));
            }
            if matches!(
                op,
                Op::GetReg(_) | Op::GetFlags | Op::GetXmm(_) | Op::GetYmmHi(_) | Op::GetX87Home(_)
            ) && bi != 0
            {
                return Err(format!("{v}: entry read outside the entry block"));
            }
            if matches!(op, Op::Param(..)) {
                return Err(format!("{v}: param placed as an instruction"));
            }
            for a in op.args() {
                dominates(a, bi, ii + 1)?;
            }
            check_types(f, v).map_err(|e| format!("{v}: {e}"))?;
        }
        let mut err = Ok(());
        if let Some(t) = &b.term {
            t.for_each_use(|a| {
                if err.is_ok() {
                    err = dominates(a, bi, usize::MAX);
                }
            });
        }
        err?;
    }
    let find_pc = |pc: u64| pc_place.iter().find(|&&(p, _, _)| p == pc).copied();
    for (pc, snap) in &f.snapshots {
        let loc = find_pc(*pc);
        for &g in snap.gpr.iter().flatten() {
            expect(f, g, Ty::I64)?;
            if let Some((_, bi, pos)) = loc {
                dominates(g, bi, pos)?;
            } else if place[g.0 as usize].is_none() {
                return Err(format!("{g} is not placed"));
            }
        }
        for &x in snap.xmm.iter().flatten() {
            expect(f, x, Ty::V128)?;
            if let Some((_, bi, pos)) = loc {
                dominates(x, bi, pos)?;
            } else if place[x.0 as usize].is_none() {
                return Err(format!("{x} is not placed"));
            }
        }
        for &y in snap.ymm_hi.iter().flatten() {
            expect(f, y, Ty::V128)?;
            if let Some((_, bi, pos)) = loc {
                dominates(y, bi, pos)?;
            } else if place[y.0 as usize].is_none() {
                return Err(format!("{y} is not placed"));
            }
        }
        for &x in snap.x87.iter().flatten() {
            expect(f, x, Ty::I64)?;
            if let Some((_, bi, pos)) = loc {
                dominates(x, bi, pos)?;
            } else if place[x.0 as usize].is_none() {
                return Err(format!("{x} is not placed"));
            }
        }
        if let Some(fl) = snap.flags {
            expect(f, fl, Ty::Flags)?;
            if let Some((_, bi, pos)) = loc {
                dominates(fl, bi, pos)?;
            } else if place[fl.0 as usize].is_none() {
                return Err(format!("{fl} is not placed"));
            }
        }
    }
    for (pc, xs) in &f.x87_snapshots {
        let loc = find_pc(*pc);
        let check_x87 = |v: Value, ty: Ty| -> Result<(), String> {
            expect(f, v, ty)?;
            if let Some((_, bi, pos)) = loc {
                dominates(v, bi, pos)
            } else if place[v.0 as usize].is_none() {
                Err(format!("{v} is not placed"))
            } else {
                Ok(())
            }
        };
        if let Some(v) = xs.fsw {
            check_x87(v, Ty::I16)?;
        }
        if let Some(v) = xs.ftw {
            check_x87(v, Ty::I16)?;
        }
        for &(idx, v) in &xs.st {
            check_x87(idx, Ty::I64)?;
            check_x87(v, Ty::I64)?;
        }
        if let Some(v) = xs.fip {
            check_x87(v, Ty::I64)?;
        }
        if let Some(v) = xs.mmx_mask {
            check_x87(v, Ty::I16)?;
        }
    }
    for (b, xs) in &f.x87_exits {
        let bi = b.0 as usize;
        let Some(bd) = f.blocks.get(bi) else {
            return Err(format!("x87 exit names missing {b}"));
        };
        if !matches!(bd.term, Some(Term::Exit { .. })) {
            return Err(format!("x87 exit {b} is not an exit block"));
        }
        let end = bd.insts.len() + 1;
        let check = |v: Value, ty: Ty| -> Result<(), String> {
            expect(f, v, ty)?;
            dominates(v, bi, end)
        };
        if let Some(v) = xs.fsw {
            check(v, Ty::I16)?;
        }
        if let Some(v) = xs.ftw {
            check(v, Ty::I16)?;
        }
        for &(idx, v) in &xs.st {
            check(idx, Ty::I64)?;
            check(v, Ty::I64)?;
        }
        if let Some(v) = xs.fip {
            check(v, Ty::I64)?;
        }
        if let Some(v) = xs.mmx_mask {
            check(v, Ty::I16)?;
        }
    }
    Ok(())
}

fn check_place(
    place: &mut [Option<(u32, usize)>],
    v: Value,
    b: u32,
    pos: usize,
) -> Result<(), String> {
    let slot = place
        .get_mut(v.0 as usize)
        .ok_or_else(|| format!("{v} out of range"))?;
    if slot.is_some() {
        return Err(format!("{v} placed twice"));
    }
    *slot = Some((b, pos));
    Ok(())
}

fn expect(f: &Func, v: Value, ty: Ty) -> Result<(), String> {
    if f.ty(v) == ty {
        Ok(())
    } else {
        Err(format!("{v} is {}, expected {ty}", f.ty(v)))
    }
}

fn check_types(f: &Func, v: Value) -> Result<(), String> {
    let ty = f.ty(v);
    let int = |x: Value| -> Result<Ty, String> {
        let t = f.ty(x);
        if t.is_int() {
            Ok(t)
        } else {
            Err(format!("{x} is {t}, expected an integer"))
        }
    };
    let same = |x: Value, t: Ty| expect(f, x, t);
    match f.op(v) {
        Op::Const(c) => {
            if !(ty.is_int() || ty == Ty::B1) || c & !ty.mask() != 0 {
                return Err(format!("bad constant {c:#x} for {ty}"));
            }
        }
        Op::Param(..) => {}
        Op::GetReg(r) => {
            if r.0 >= 16 || ty != Ty::I64 {
                return Err("get_reg must be i64 of rax..r15".into());
            }
        }
        Op::GetFlags => same_ty(ty, Ty::Flags)?,
        Op::GetXmm(n) => {
            if n >= 16 || ty != Ty::V128 {
                return Err("get_xmm must be v128 of xmm0..15".into());
            }
        }
        Op::GetX87Home(p) => {
            if p >= 8 || ty != Ty::I64 || !f.x87_pinned() {
                return Err("x87.get_home must be i64 of a pinned slot 0..7".into());
            }
        }
        Op::GetYmmHi(n) => {
            if n >= 16 || ty != Ty::V128 {
                return Err("get_ymm_hi must be v128 of ymm0..15".into());
            }
        }
        Op::SetYmmHi(n, a) => {
            if n >= 16 {
                return Err("set_ymm_hi register out of range".into());
            }
            same_ty(ty, Ty::Unit)?;
            same(a, Ty::V128)?;
        }
        Op::VBroadcast { esz, a } => {
            same_ty(ty, Ty::V128)?;
            same(a, Ty::V128)?;
            if esz > 3 {
                return Err("v.broadcast lane size".into());
            }
        }
        Op::VPerm256D { lo, hi, idx } => {
            same_ty(ty, Ty::V128)?;
            same(lo, Ty::V128)?;
            same(hi, Ty::V128)?;
            same(idx, Ty::V128)?;
        }
        Op::VSha256Rnds2 { dst, src, wk } => {
            same_ty(ty, Ty::V128)?;
            same(dst, Ty::V128)?;
            same(src, Ty::V128)?;
            same(wk, Ty::V128)?;
        }
        Op::VBin(op, a, b) => {
            same_ty(ty, Ty::V128)?;
            same(a, Ty::V128)?;
            same(b, Ty::V128)?;
            use crate::ir::VOp;
            let ok = match op {
                VOp::And | VOp::AndNot | VOp::Or | VOp::Xor => true,
                VOp::MulHi { .. } | VOp::MulUDq | VOp::MAddWd | VOp::SadBw => true,
                VOp::Shufb
                | VOp::MulSDq
                | VOp::MAddUbsw
                | VOp::HAddSw
                | VOp::HSubSw
                | VOp::MulHrsw => true,
                VOp::HAdd(e) | VOp::HSub(e) => (1..=2).contains(&e),
                VOp::Abs(e) | VOp::Sign(e) => e <= 2,
                VOp::Add(e)
                | VOp::Sub(e)
                | VOp::CmpEq(e)
                | VOp::UnpackLo(e)
                | VOp::UnpackHi(e)
                | VOp::Shift(_, e) => e <= 3,
                VOp::CmpGt(e) => e <= 3,
                VOp::MulLo(e) | VOp::Avg(e) => e <= 2,
                VOp::AddSat { esz, .. }
                | VOp::SubSat { esz, .. }
                | VOp::Min { esz, .. }
                | VOp::Max { esz, .. } => esz <= 2,
                VOp::PackSs(e) | VOp::PackUs(e) => (1..=2).contains(&e),
                VOp::ShiftVar(k, e) => e == 2 || (e == 3 && k != crate::ir::VShift::Ashr),
                VOp::PermilPs
                | VOp::PermilPd
                | VOp::AesEnc
                | VOp::AesEncLast
                | VOp::AesDec
                | VOp::AesDecLast
                | VOp::AesImc
                | VOp::AesKeyGenAssist(_)
                | VOp::Sha1NextE
                | VOp::Sha1Msg1
                | VOp::Sha1Msg2
                | VOp::Sha256Msg1
                | VOp::Sha256Msg2 => true,
                VOp::Pclmul(sel) => sel & !0x11 == 0,
                VOp::Sha1Rnds4(func) => func < 4,
            };
            if !ok {
                return Err("lane size".into());
            }
        }
        Op::VLane {
            base,
            v: x,
            esz,
            di,
            si,
        } => {
            same_ty(ty, Ty::V128)?;
            same(base, Ty::V128)?;
            same(x, Ty::V128)?;
            if esz > 3 || di as u32 >= 16 >> esz || si as u32 >= 16 >> esz {
                return Err("v.lane index".into());
            }
        }
        Op::VGetLane { a, esz, lane } => {
            same(a, Ty::V128)?;
            same_ty(ty, if esz == 3 { Ty::I64 } else { Ty::I32 })?;
            if esz > 3 || lane as u32 >= 16 >> esz {
                return Err("v.get_lane index".into());
            }
        }
        Op::VSetLane {
            base,
            v: x,
            esz,
            lane,
        } => {
            same_ty(ty, Ty::V128)?;
            same(base, Ty::V128)?;
            same(x, if esz == 3 { Ty::I64 } else { Ty::I32 })?;
            if esz > 3 || lane as u32 >= 16 >> esz {
                return Err("v.set_lane index".into());
            }
        }
        Op::VExtend { from, to, a, .. } => {
            same_ty(ty, Ty::V128)?;
            same(a, Ty::V128)?;
            if from >= to || to > 3 {
                return Err("v.ext sizes".into());
            }
        }
        Op::Crc32 { acc, src } => {
            same_ty(ty, Ty::I32)?;
            same(acc, Ty::I32)?;
            if !f.ty(src).is_int() {
                return Err("crc32c source must be an integer".into());
            }
        }
        Op::VAlign { hi, lo, .. } => {
            same_ty(ty, Ty::V128)?;
            same(hi, Ty::V128)?;
            same(lo, Ty::V128)?;
        }
        Op::VLaneToInt(x, lane) => {
            same(x, Ty::V128)?;
            same_ty(ty, Ty::I64)?;
            if lane > 1 {
                return Err("v.lane_to_int lane".into());
            }
        }
        Op::VShiftImm { esz, a, .. } => {
            same_ty(ty, Ty::V128)?;
            same(a, Ty::V128)?;
            if esz > 3 {
                return Err("lane size".into());
            }
        }
        Op::VByteShift { a, .. } | Op::FCvtV { a, .. } => {
            same_ty(ty, Ty::V128)?;
            same(a, Ty::V128)?;
        }
        Op::VShuffle { esz, a, b, sel } => {
            same_ty(ty, Ty::V128)?;
            same(a, Ty::V128)?;
            same(b, Ty::V128)?;
            let n = 16usize >> esz;
            if !(1..=3).contains(&esz) || sel[..n].iter().any(|&s| s as usize >= 2 * n) {
                return Err("v.shuffle lanes".into());
            }
        }
        Op::VMovMask { esz, a } => {
            same(a, Ty::V128)?;
            same_ty(ty, Ty::I32)?;
            if !matches!(esz, 0 | 2 | 3) {
                return Err("v.movmask lane".into());
            }
        }
        Op::VFromInt(a) => {
            same_ty(ty, Ty::V128)?;
            if !matches!(f.ty(a), Ty::I32 | Ty::I64) {
                return Err("v.from_int takes i32/i64".into());
            }
        }
        Op::VToInt(a) => {
            same(a, Ty::V128)?;
            if !matches!(ty, Ty::I32 | Ty::I64) {
                return Err("v.to_int gives i32/i64".into());
            }
        }
        Op::VZext64(a) => {
            same_ty(ty, Ty::V128)?;
            same(a, Ty::V128)?;
        }
        Op::VInsLow { base, v: x, esz } => {
            same_ty(ty, Ty::V128)?;
            same(base, Ty::V128)?;
            same(x, Ty::V128)?;
            if !matches!(esz, 2 | 3) {
                return Err("v.ins_low lane".into());
            }
        }
        Op::GuestPc(_) | Op::Fence(_) => same_ty(ty, Ty::Unit)?,
        Op::ReadHost(_) | Op::GetDf | Op::GetEflagsSys => same_ty(ty, Ty::I64)?,
        Op::ScaleTsc { cnt, freq } => {
            same_ty(ty, Ty::I64)?;
            same(cnt, Ty::I64)?;
            same(freq, Ty::I64)?;
        }
        Op::SetDf(a) | Op::SetEflagsSys(a) | Op::SyncSp(a) => {
            same_ty(ty, Ty::Unit)?;
            same(a, Ty::I64)?;
        }
        Op::SetSegBase(s, a) => {
            if s > 1 {
                return Err("seg_base index out of range".into());
            }
            same_ty(ty, Ty::Unit)?;
            same(a, Ty::I64)?;
        }
        Op::GetMxcsr => same_ty(ty, Ty::I32)?,
        Op::SetMxcsr(a) => {
            same_ty(ty, Ty::Unit)?;
            same(a, Ty::I32)?;
        }
        Op::Store { addr, v: x, .. } => {
            same_ty(ty, Ty::Unit)?;
            same(addr, Ty::I64)?;
            if !f.ty(x).is_int() && f.ty(x) != Ty::V128 {
                return Err("store of a non-integer".into());
            }
        }
        Op::MaskMovQ {
            addr, data, mask, ..
        } => {
            same_ty(ty, Ty::Unit)?;
            same(addr, Ty::I64)?;
            same(data, Ty::I64)?;
            same(mask, Ty::I64)?;
        }
        Op::Store256 { addr, lo, hi, .. } => {
            same_ty(ty, Ty::Unit)?;
            same(addr, Ty::I64)?;
            same(lo, Ty::V128)?;
            same(hi, Ty::V128)?;
        }
        Op::CondLoad {
            cond,
            addr,
            fallback,
            ..
        } => {
            if !matches!(ty, Ty::I32 | Ty::I64) {
                return Err("cond_load gives i32/i64".into());
            }
            same(cond, Ty::B1)?;
            same(addr, Ty::I64)?;
            same(fallback, ty)?;
        }
        Op::VMaskProbe { addr, mask, esz } => {
            same_ty(ty, Ty::Unit)?;
            same(addr, Ty::I64)?;
            same(mask, Ty::V128)?;
            lane(esz)?;
        }
        Op::VMaskStore {
            addr,
            mask,
            data,
            esz,
            ..
        } => {
            same_ty(ty, Ty::Unit)?;
            same(addr, Ty::I64)?;
            same(mask, Ty::V128)?;
            same(data, Ty::V128)?;
            // `esz` 0 is MASKMOVDQU's byte mask; 2/3 are the float/dword/qword lanes.
            if esz != 0 {
                lane(esz)?;
            }
        }
        Op::Bin(op, a, b) => {
            same(a, ty)?;
            same(b, ty)?;
            int(a)?;
            if matches!(op, BinOp::Umulh | BinOp::Smulh) && ty != Ty::I64 {
                return Err("mulh is i64 only".into());
            }
        }
        Op::Un(op, a) => {
            same(a, ty)?;
            int(a)?;
            if matches!(op, UnOp::Bswap | UnOp::Clz | UnOp::Rbit | UnOp::Popcnt)
                && !matches!(ty, Ty::I32 | Ty::I64)
            {
                return Err("bswap/clz/rbit/popcnt are i32/i64 only".into());
            }
        }
        Op::Cast(c, a) => {
            let from = f.ty(a);
            let ok = match c {
                Cast::Zext | Cast::Sext => {
                    (from.is_int() || from == Ty::B1) && ty.is_int() && from.bits() < ty.bits()
                }
                Cast::Trunc => from.is_int() && ty.is_int() && from.bits() > ty.bits(),
            };
            if !ok {
                return Err(format!("bad cast {from} -> {ty}"));
            }
        }
        Op::Extract(a, lsb) => {
            let from = int(a)?;
            if !ty.is_int() || lsb as u32 + ty.bits() > from.bits() {
                return Err("extract out of range".into());
            }
        }
        Op::Extr { hi, lo, lsb } => {
            if !matches!(ty, Ty::I32 | Ty::I64) || lsb as u32 >= ty.bits() {
                return Err("extr width/lsb out of range".into());
            }
            same(hi, ty)?;
            same(lo, ty)?;
        }
        Op::Insert { base, v: x, lsb } => {
            same(base, ty)?;
            let w = int(x)?;
            if lsb as u32 + w.bits() > ty.bits() {
                return Err("insert out of range".into());
            }
        }
        Op::Icmp(_, a, b) => {
            same_ty(ty, Ty::B1)?;
            let t = int(a)?;
            same(b, t)?;
        }
        Op::Select(c, a, b) => {
            same(c, Ty::B1)?;
            same(a, ty)?;
            same(b, ty)?;
        }
        Op::Flags {
            op: FlagOp::FCmp { esz, .. } | FlagOp::FCmpCold { esz },
            a,
            b,
            r,
        } => {
            same_ty(ty, Ty::Flags)?;
            for x in [a, b, r] {
                same(x, Ty::V128)?;
            }
            lane(esz)?;
        }
        Op::Flags {
            op: FlagOp::PTest,
            a,
            b,
            r,
        } => {
            same_ty(ty, Ty::Flags)?;
            for x in [a, b, r] {
                same(x, Ty::V128)?;
            }
        }
        Op::Flags { op, a, b, r } => {
            same_ty(ty, Ty::Flags)?;
            let t = int(a)?;
            same(r, t)?;
            if op != FlagOp::Raw {
                same(b, t)?;
            }
        }
        Op::FlagsMerge { new, old, .. } => {
            same_ty(ty, Ty::Flags)?;
            same(new, Ty::Flags)?;
            same(old, Ty::Flags)?;
        }
        Op::FlagsSel { count, new, old } => {
            same_ty(ty, Ty::Flags)?;
            int(count)?;
            same(new, Ty::Flags)?;
            same(old, Ty::Flags)?;
        }
        Op::Cond(fl, _) => {
            same_ty(ty, Ty::B1)?;
            same(fl, Ty::Flags)?;
        }
        Op::FlagsBits(fl) => {
            same_ty(ty, Ty::I64)?;
            same(fl, Ty::Flags)?;
        }
        Op::Load { addr, .. } => {
            same(addr, Ty::I64)?;
            if !ty.is_int() && ty != Ty::V128 {
                return Err("load of a non-integer".into());
            }
        }
        Op::Rmw { addr, v: x, .. } => {
            same(addr, Ty::I64)?;
            same(x, ty)?;
            int(x)?;
        }
        Op::Cas {
            addr,
            expected,
            new,
        } => {
            same(addr, Ty::I64)?;
            same(expected, ty)?;
            same(new, ty)?;
            int(new)?;
        }
        Op::FRound { esz, base, src, .. } => {
            same_ty(ty, Ty::V128)?;
            same(base, Ty::V128)?;
            same(src, Ty::V128)?;
            lane(esz)?;
        }
        Op::FRecip { base, src, .. } => {
            same_ty(ty, Ty::V128)?;
            same(base, Ty::V128)?;
            same(src, Ty::V128)?;
        }
        Op::Cas128 {
            addr,
            expected,
            new,
        } => {
            same_ty(ty, Ty::V128)?;
            same(addr, Ty::I64)?;
            same(expected, Ty::V128)?;
            same(new, Ty::V128)?;
        }
        Op::FBin { esz, a, b, .. } | Op::FCmpMask { esz, a, b, .. } => {
            same_ty(ty, Ty::V128)?;
            same(a, Ty::V128)?;
            same(b, Ty::V128)?;
            lane(esz)?;
            if let Op::FCmpMask { pred, .. } = f.op(v)
                && pred > 31
            {
                return Err("compare predicate".into());
            }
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
            same_ty(ty, Ty::V128)?;
            same(base, Ty::V128)?;
            same(x, Ty::V128)?;
            same(y, Ty::V128)?;
            same(z, Ty::V128)?;
            lane(esz)?;
            if scalar && matches!(op, crate::ir::FmaOp::MaddSub | crate::ir::FmaOp::MsubAdd) {
                return Err("scalar fma cannot be addsub/subadd".into());
            }
        }
        Op::FCvtPsToPh { lo, hi, .. } => {
            same_ty(ty, Ty::V128)?;
            same(lo, Ty::V128)?;
            if let Some(h) = hi {
                same(h, Ty::V128)?;
            }
        }
        Op::FDenorm3 {
            esz,
            a,
            b,
            c,
            store,
            ..
        } => {
            same_ty(ty, if store { Ty::Unit } else { Ty::I32 })?;
            same(a, Ty::V128)?;
            same(b, Ty::V128)?;
            same(c, Ty::V128)?;
            lane(esz)?;
        }
        Op::FDenorm {
            esz, a, b, store, ..
        } => {
            same_ty(ty, if store { Ty::Unit } else { Ty::I32 })?;
            same(a, Ty::V128)?;
            same(b, Ty::V128)?;
            lane(esz)?;
        }
        Op::FCheckXm { unmasked, de, .. } => {
            same_ty(ty, Ty::I32)?;
            if unmasked == 0 || unmasked > 0x3f {
                return Err("f.check_xm unmasked mask".into());
            }
            if let Some(d) = de {
                same(d, Ty::I32)?;
            }
        }
        Op::FSqrt { esz, base, src, .. }
        | Op::FCvt {
            to: esz, base, src, ..
        } => {
            same_ty(ty, Ty::V128)?;
            same(base, Ty::V128)?;
            same(src, Ty::V128)?;
            lane(esz)?;
        }
        Op::FFromInt { esz, base, v: x } => {
            same_ty(ty, Ty::V128)?;
            same(base, Ty::V128)?;
            if !matches!(f.ty(x), Ty::I32 | Ty::I64) {
                return Err("f.from_int takes i32/i64".into());
            }
            lane(esz)?;
        }
        Op::FToInt { esz, v: x, .. } => {
            same(x, Ty::V128)?;
            if !matches!(ty, Ty::I32 | Ty::I64) {
                return Err("f.to_int gives i32/i64".into());
            }
            lane(esz)?;
        }
        Op::GetX87Ctrl(c) => same_ty(ty, c.ty())?,
        Op::SetX87Ctrl(c, a) => {
            same_ty(ty, Ty::Unit)?;
            same(a, c.ty())?;
        }
        Op::GetX87St(idx) => {
            same_ty(ty, Ty::I64)?;
            same(idx, Ty::I64)?;
        }
        Op::SetX87St { idx, v: x } => {
            same_ty(ty, Ty::Unit)?;
            same(idx, Ty::I64)?;
            same(x, Ty::I64)?;
        }
        Op::SetX87Assist { arg1, arg2, .. } => {
            same_ty(ty, Ty::Unit)?;
            same(arg1, Ty::I64)?;
            same(arg2, Ty::I64)?;
        }
        Op::X87Bin { op, a, b } => {
            use crate::ir::FOp;
            if !matches!(op, FOp::Add | FOp::Sub | FOp::Mul | FOp::Div) {
                return Err("x87 binary op".into());
            }
            same_ty(ty, Ty::I64)?;
            same(a, Ty::I64)?;
            same(b, Ty::I64)?;
        }
        Op::X87Un { a, .. } => {
            same_ty(ty, Ty::I64)?;
            same(a, Ty::I64)?;
        }
        Op::X87Cmp { a, b, .. } => {
            same_ty(ty, Ty::I64)?;
            same(a, Ty::I64)?;
            same(b, Ty::I64)?;
        }
        Op::X87CmpCond { a, b, set, .. } => {
            same_ty(ty, Ty::B1)?;
            same(a, Ty::I64)?;
            same(b, Ty::I64)?;
            if set == 0 || set > 0xe {
                return Err(format!("x87.cmp.cond set {set:#x}"));
            }
        }
        Op::GetX87Ioc => same_ty(ty, Ty::I16)?,
        Op::X87LeaveFp => same_ty(ty, Ty::Unit)?,
    }
    Ok(())
}

/// Float lane size: 2 (f32) or 3 (f64).
fn lane(esz: u8) -> Result<(), String> {
    if matches!(esz, 2 | 3) {
        Ok(())
    } else {
        Err(format!("float lane size {esz}"))
    }
}

fn same_ty(a: Ty, b: Ty) -> Result<(), String> {
    if a == b {
        Ok(())
    } else {
        Err(format!("type {a}, expected {b}"))
    }
}

/// `dom[b][d]`: block `d` dominates block `b`. Errors on unreachable blocks.
fn dominators(preds: &[Vec<usize>]) -> Result<Vec<Vec<bool>>, String> {
    let n = preds.len();
    let mut dom = vec![vec![true; n]; n];
    dom[0] = vec![false; n];
    dom[0][0] = true;
    let mut changed = true;
    while changed {
        changed = false;
        for b in 1..n {
            let mut new = vec![true; n];
            if preds[b].is_empty() {
                return Err(format!("b{b} is unreachable"));
            }
            for &p in &preds[b] {
                for d in 0..n {
                    new[d] &= dom[p][d];
                }
            }
            new[b] = true;
            if new != dom[b] {
                dom[b] = new;
                changed = true;
            }
        }
    }
    Ok(dom)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ir::{ExitState, FlagSet, Gpr};

    fn exit_all(f: &mut Func, b: Block) {
        let gpr: [Option<Value>; 16] =
            core::array::from_fn(|i| Some(f.push(Block(0), Op::GetReg(Gpr(i as u8)), Ty::I64)));
        let xmm: [Option<Value>; 16] =
            core::array::from_fn(|i| Some(f.push(Block(0), Op::GetXmm(i as u8), Ty::V128)));
        let flags = f.push(Block(0), Op::GetFlags, Ty::Flags);
        f.blocks[b.0 as usize].term = Some(Term::Exit {
            kind: ExitKind::Direct {
                target: 0,
                backedge: false,
            },
            state: ExitState {
                gpr,
                xmm,
                ymm_hi: [None; 16],
                flags: Some(flags),
                flags_live: FlagSet::ALL,
                x87: [None; 8],
            },
        });
    }

    #[test]
    fn accepts_a_simple_exit() {
        let mut f = Func::new(0);
        exit_all(&mut f, Block(0));
        verify(&f).unwrap();
    }

    #[test]
    fn rejects_type_errors() {
        let mut f = Func::new(0);
        let a = f.push(Block(0), Op::Const(1), Ty::I32);
        let b = f.push(Block(0), Op::Const(1), Ty::I64);
        f.push(Block(0), Op::Bin(BinOp::Add, a, b), Ty::I64);
        exit_all(&mut f, Block(0));
        assert!(verify(&f).unwrap_err().contains("expected i64"));
    }

    #[test]
    fn rejects_use_without_dominating_def() {
        let mut f = Func::new(0);
        let c = f.push(Block(0), Op::Const(1), Ty::B1);
        let t = f.new_block();
        let e = f.new_block();
        f.blocks[0].term = Some(Term::BrIf {
            cond: c,
            then: t,
            els: e,
        });
        let x = f.push(t, Op::Const(5), Ty::I64);
        exit_all(&mut f, t);
        exit_all(&mut f, e);
        // Use `x` (defined in `t`) in `e`.
        if let Some(Term::Exit { state, .. }) = &mut f.blocks[e.0 as usize].term {
            state.gpr[0] = Some(x);
        }
        assert!(verify(&f).unwrap_err().contains("does not dominate"));
    }

    #[test]
    fn rejects_bad_constant_and_missing_terminator() {
        let mut f = Func::new(0);
        f.push(Block(0), Op::Const(0x100), Ty::I8);
        assert!(verify(&f).is_err());
        let mut g = Func::new(0);
        g.new_block();
        exit_all(&mut g, Block(0));
        assert!(verify(&g).unwrap_err().contains("no terminator"));
    }

    #[test]
    fn verifies_diamond_with_block_params_and_dead_exit_flags() {
        let mut f = Func::new(0x1000);
        let c = f.push(Block(0), Op::Const(1), Ty::B1);
        let t = f.new_block();
        let e = f.new_block();
        let m = f.new_block();
        f.blocks[0].term = Some(Term::BrIf {
            cond: c,
            then: t,
            els: e,
        });
        let p_val = f.add_param(m, Ty::I64);
        let p_fl = f.add_param(m, Ty::Flags);
        let a = f.push(t, Op::Const(10), Ty::I64);
        let f0 = f.push(Block(0), Op::GetFlags, Ty::Flags);
        f.blocks[t.0 as usize].term = Some(Term::Br(m, vec![a, f0]));
        let b = f.push(e, Op::Const(20), Ty::I64);
        f.blocks[e.0 as usize].term = Some(Term::Br(m, vec![b, f0]));
        let mut gpr = [None; 16];
        gpr[0] = Some(p_val);
        f.blocks[m.0 as usize].term = Some(Term::Exit {
            kind: ExitKind::Direct {
                target: 0x1000,
                backedge: true,
            },
            state: ExitState {
                gpr,
                xmm: [None; 16],
                ymm_hi: [None; 16],
                flags: None,
                flags_live: FlagSet(0),
                x87: [None; 8],
            },
        });
        let _ = p_fl;
        verify(&f).unwrap();

        // Wrong arg count is rejected.
        f.blocks[e.0 as usize].term = Some(Term::Br(m, vec![b]));
        assert!(verify(&f).unwrap_err().contains("1 args"));

        // Wrong arg type is rejected.
        let b32 = f.push(e, Op::Const(20), Ty::I32);
        f.blocks[e.0 as usize].term = Some(Term::Br(m, vec![b32, f0]));
        assert!(verify(&f).unwrap_err().contains("type differs"));
    }
}
