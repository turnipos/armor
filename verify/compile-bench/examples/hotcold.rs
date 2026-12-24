//! Hot/cold code split density.
//!
//! `cargo run --release -p armor-compile-bench --example hotcold -- [PE ...]`
//!
//! Translates the golden corpus (production options) and, for each PE given,
//! every loop head (target of a backward conditional branch) and every other
//! direct branch target in its executable sections (PE32 in `Mode::X86` with
//! Snapdragon 8 Gen 2 (`BASELINE`) WoW64 options, PE32+ in `Mode::X64`). Reports per set:
//!
//! - code bytes, the hot part (`Compiled::hot`) and the cold part;
//! - the arena's hot stream per region before the split (16-byte header,
//!   56-byte prologue, all code and IC-miss stubs, contiguous) and after
//!   (header, the runtime's prologue: 40 bytes with FP, 24 without
//!   (`HOTCOLD_PROLOGUE=40`: 40 for all, as before 2026-12-12), hot code;
//!   the prologue's 24-byte slow path moved to the cold part);
//! - an FNV-1a hash of every region's code bytes, to show the split moves
//!   code without changing it.
//!
//! `HOTCOLD_PDATA=whole|flow|flow-noslots` adds each PE's own frame proofs as policy hints
//! (`armor-pdata`: `.pdata` for PE32+, the i386 analysis for PE32) under the
//! whole-frame or the flow-sensitive + save-slot escape model, and counts the
//! ordered memory instructions (`ldar`/`ldapr`/`ldapur`, `stlr`/`stlur`) and
//! `dmb`s left in hot and cold code.
//!
//! Memory-ordering A/Bs: `HOTCOLD_RO=1` passes each PE's read-only sections
//! (`armor_runtime::hints::parse_pe_hints`, as the runtime registers them),
//! `HOTCOLD_STACK_TSO=0` relaxes stack accesses (`relax_stack_tso`) and
//! `HOTCOLD_TSO_FORWARD=0` turns `Options::tso_forward` off.

use armor_compile_bench::{
    MAX_GUEST, PC, Pe, corpus, hints, load_pe as load, pe_starts as starts, production,
};
use armor_core::backend::Compiled;
use armor_core::policy::{AddrRange, Policy, PolicyHints};
use armor_core::{Features, Mode, Options};
use iced_x86::{Decoder, DecoderOptions, FlowControl};

/// Header + prologue in front of every region's code before the split.
const BLOCK_BEFORE: u64 = 16 + 56;
/// Header bytes after the split (the prologue comes from the runtime).
const HEADER: u64 = 16;
/// The prologue's slow path, in the cold part after the split.
const SLOW_STUB: u64 = 24;
/// Bytes of one runtime IC-miss stub.
const IC_MISS_STUB: u64 = 32;

#[derive(Default)]
struct Sums {
    regions: u64,
    /// Header + prologue bytes after the split, and regions with FP.
    block_after: u64,
    fp_regions: u64,
    code: u64,
    hot: u64,
    ic_stubs: u64,
    relocs: u64,
    errors: u64,
    hash: u64,
    /// Hot / cold instructions by kind: accesses of `x87_st` and of
    /// `FCW`/`FSW`/`FTW`, and `mrs`/`msr` of `FPCR`/`FPSR`.
    x87_st: [u64; 2],
    x87_ctl: [u64; 2],
    fp_sys: [u64; 2],
    /// Ordered loads/stores and `dmb`s, hot / cold.
    ordered: [u64; 2],
    dmb: [u64; 2],
    /// Flag-materialisation instructions, hot / cold: `cset`, `rmif`,
    /// `cfinv`/`axflag`/`xaflag`, `setf8`/`setf16`, `mrs`/`msr nzcv`, and
    /// byte stores to `CpuState.pf`/`.af`.
    flag_ops: [[u64; 2]; 6],
    /// Spill-slot loads/stores (`CpuState.spill`/`.vspill` off x28), hot / cold.
    spill_mem: [u64; 2],
    /// Guest `fnstsw ax` instructions: translated, with hot host code of
    /// their own (not fused into the compare or branch), and those words.
    fnstsw: [u64; 3],
    /// `HOTCOLD_ADDR=1` census, hot code only (see [`Mem`]).
    addr: Addr,
}

/// Which [`Sums::flag_ops`] row a word counts in.
fn flag_op(w: u32) -> Option<usize> {
    let st = armor_core::state::PF..=armor_core::state::AF;
    if w & 0x7fff_0fe0 == 0x1a9f_07e0 {
        Some(0) // cset
    } else if w & 0xffe0_7c10 == 0xba00_0400 {
        Some(1) // rmif
    } else if matches!(w, 0xd500_401f | 0xd500_403f | 0xd500_405f) {
        Some(2) // cfinv, xaflag, axflag
    } else if w & 0xffff_bc1f == 0x3a00_080d {
        Some(3) // setf8, setf16
    } else if w & 0xffdf_ffe0 == 0xd51b_4200 {
        Some(4) // mrs/msr nzcv
    } else if w & 0xffc0_03e0 == 0x3900_0380 && st.contains(&((w >> 10) & 0xfff)) {
        Some(5) // strb wN, [x28, #pf|af]
    } else {
        None
    }
}

/// Hot-code addressing census: an `add` whose result is the base of the
/// next instruction's access at offset 0 (an add the access could absorb),
/// and adjacent same-base plain accesses an `ldp`/`stp` could pair.
#[derive(Default)]
struct Addr {
    /// Memory accesses: plain, ordered.
    acc: [u64; 2],
    /// `add w, w, #imm` → access (i386 wrap math): plain, ordered; and
    /// those with `-256 ≤ disp < 256` (plain, ordered).
    w_imm: [u64; 2],
    w_imm_small: [u64; 2],
    /// `add w, w, w, lsl #k` → access (i386 index, wraps): plain, ordered.
    w_reg: [u64; 2],
    /// `add x, x, #imm` → access (x64 offset ≥ 256 or negative ≤ -257): plain, ordered.
    x_imm: [u64; 2],
    /// `add x, x, x, lsl #k` → access: plain with `k` 0 or the access size, other plain, ordered.
    x_reg: [u64; 3],
    /// Adjacent plain GPR / SIMD&FP accesses, same base, same size, both loads
    /// or both stores, offsets `k` and `k ± size` (an `ldp`/`stp` candidate):
    /// guest GPR, guest SIMD&FP, `CpuState` (base x28, never faults).
    pairs: [u64; 3],
    /// Ordered (`ldapur`/`stlur`) neighbours of the same shape: no pair form.
    ordered_pairs: u64,
}

/// A load or store: base register, offset, access bytes, ordered, load,
/// SIMD&FP, transfer register. `None` for anything else.
struct Mem {
    rn: u32,
    off: i64,
    bytes: u32,
    ordered: bool,
    load: bool,
    simd: bool,
    rt: u32,
}

fn mem(w: u32) -> Option<Mem> {
    let (rn, rt) = ((w >> 5) & 31, w & 31);
    // ldr/str (unsigned offset), GPR and SIMD&FP.
    if w & 0x3b00_0000 == 0x3900_0000 {
        let (size, v, opc) = (w >> 30, (w >> 26) & 1, (w >> 22) & 3);
        let scale = if v == 1 && opc >= 2 { 4 } else { size };
        let load = if v == 1 { opc & 1 == 1 } else { opc != 0 };
        return Some(Mem {
            rn,
            off: (((w >> 10) & 0xfff) << scale) as i64,
            bytes: 1 << scale,
            ordered: false,
            load,
            simd: v == 1,
            rt,
        });
    }
    let simm9 = || (((w >> 12) & 0x1ff) as i64) << 55 >> 55;
    // ldur/stur.
    if w & 0x3b20_0c00 == 0x3800_0000 {
        let (size, v, opc) = (w >> 30, (w >> 26) & 1, (w >> 22) & 3);
        let scale = if v == 1 && opc >= 2 { 4 } else { size };
        return Some(Mem {
            rn,
            off: simm9(),
            bytes: 1 << scale,
            ordered: false,
            load: if v == 1 { opc & 1 == 1 } else { opc != 0 },
            simd: v == 1,
            rt,
        });
    }
    // ldapur/stlur (GPR).
    if w & 0x3f20_0c00 == 0x1900_0000 {
        return Some(Mem {
            rn,
            off: simm9(),
            bytes: 1 << (w >> 30),
            ordered: true,
            load: (w >> 22) & 3 != 0,
            simd: false,
            rt,
        });
    }
    // ldar/ldapr/stlr.
    if w & 0x3fff_fc00 == 0x08df_fc00
        || w & 0x3fff_fc00 == 0x089f_fc00
        || w & 0x3fff_fc00 == 0x38bf_c000
    {
        return Some(Mem {
            rn,
            off: 0,
            bytes: 1 << (w >> 30),
            ordered: true,
            load: w & 0x3fff_fc00 != 0x089f_fc00,
            simd: false,
            rt,
        });
    }
    None
}

impl Addr {
    fn add(&mut self, hot: &[[u8; 4]]) {
        let w = |k: usize| u32::from_le_bytes(hot[k]);
        for k in 0..hot.len() {
            let Some(m) = mem(w(k)) else { continue };
            let o = usize::from(m.ordered);
            self.acc[o] += 1;
            if k + 1 < hot.len()
                && let Some(n) = mem(w(k + 1))
                && n.ordered == m.ordered
                && n.rn == m.rn
                && n.bytes == m.bytes
                && n.load == m.load
                && n.simd == m.simd
                && m.bytes >= 4
                && (n.off - m.off).abs() == m.bytes as i64
                && !(m.load && m.rt == m.rn)
            {
                if m.ordered {
                    self.ordered_pairs += 1;
                } else {
                    self.pairs[if m.rn == 28 { 2 } else { usize::from(m.simd) }] += 1;
                }
            }
            if k == 0 || m.off != 0 {
                continue;
            }
            let a = w(k - 1);
            let (rd, sf) = (a & 31, a >> 31);
            if rd != m.rn {
                continue;
            }
            // add/sub (immediate), no flags.
            if a & 0x3f80_0000 == 0x1100_0000 {
                if sf == 0 {
                    self.w_imm[o] += 1;
                    let imm = ((a >> 10) & 0xfff) << (12 * ((a >> 22) & 1));
                    // A register update (`sub w19, w19, #4` before a push's store) is no address temp.
                    if ((a >> 5) & 31) != rd && (imm < 256 || (a >> 30 & 1 == 1 && imm == 256)) {
                        self.w_imm_small[o] += 1;
                    }
                } else {
                    self.x_imm[o] += 1;
                }
            }
            // add (shifted register, lsl).
            if a & 0x7fe0_0000 == 0x0b00_0000 {
                let amt = (a >> 10) & 63;
                if sf == 0 {
                    self.w_reg[o] += 1;
                } else if m.ordered {
                    self.x_reg[2] += 1;
                } else if amt == 0 || 1u32 << amt == m.bytes {
                    self.x_reg[0] += 1;
                } else {
                    self.x_reg[1] += 1;
                }
            }
        }
    }

    fn row(&self, name: &str) {
        println!(
            "<!-- {name}: addr: accesses plain {} ordered {}; add w,#imm→acc plain {} ordered {} (temp |d|<256: {} {}); add w,w,lsl→acc plain {} ordered {}; add x,#imm→acc plain {} ordered {}; add x,x,lsl→acc plain-foldable {} plain-other {} ordered {}; ldp/stp candidates guest gpr {} guest simd {} CpuState {}; ordered neighbours {} -->",
            self.acc[0],
            self.acc[1],
            self.w_imm[0],
            self.w_imm[1],
            self.w_imm_small[0],
            self.w_imm_small[1],
            self.w_reg[0],
            self.w_reg[1],
            self.x_imm[0],
            self.x_imm[1],
            self.x_reg[0],
            self.x_reg[1],
            self.x_reg[2],
            self.pairs[0],
            self.pairs[1],
            self.pairs[2],
            self.ordered_pairs,
        );
    }
}

/// `ldar`/`stlr`/`ldapr` and `ldapur`/`stlur` (GPR and SIMD).
fn is_ordered(w: u32) -> bool {
    w & 0x3fff_fc00 == 0x08df_fc00
        || w & 0x3fff_fc00 == 0x089f_fc00
        || w & 0x3fff_fc00 == 0x38bf_c000
        || w & 0x3f20_0c00 == 0x1900_0000
        || w & 0x3f20_0c00 == 0x1d00_0800
}

/// `ldr`/`str` (unsigned offset): base register and byte offset.
fn base_offset(w: u32) -> Option<(u32, u32)> {
    if w & 0x3b00_0000 != 0x3900_0000 {
        return None;
    }
    let (size, v, opc) = (w >> 30, (w >> 26) & 1, (w >> 22) & 3);
    let scale = if v == 1 && opc >= 2 { 4 } else { size };
    Some(((w >> 5) & 31, ((w >> 10) & 0xfff) << scale))
}

impl Sums {
    /// Count hot host words attributed to each guest `fnstsw ax`.
    fn fnstsw(&mut self, pe: &Pe, c: &Compiled) {
        let hot = c.hot() as u32;
        for (k, &(off, pc)) in c.pcs.iter().enumerate() {
            let o = (pc - pe.base) as usize;
            let Some(b) = pe.image.get(o..o + 2) else {
                continue;
            };
            if b != [0xdf, 0xe0] {
                continue;
            }
            let next = c.pcs.get(k + 1).map_or(hot, |n| n.0).min(hot);
            let words = u64::from(next.saturating_sub(off) / 4);
            self.fnstsw[0] += 1;
            self.fnstsw[1] += u64::from(words > 0);
            self.fnstsw[2] += words;
            if words > 0 && std::env::var_os("HOTCOLD_FNSTSW_SAMPLE").is_some() {
                // What reads AX next: `test ah, k` / `sahf` then a jcc into
                // the region (a join) or out of it (a side exit), or other.
                let mut d = Decoder::with_ip(32, &pe.image[o + 2..], pc + 2, DecoderOptions::NONE);
                let (a, b) = (d.decode(), d.decode());
                let start = c.pcs[0].1;
                let kind = match (a.mnemonic(), b.flow_control()) {
                    (
                        iced_x86::Mnemonic::Test | iced_x86::Mnemonic::Sahf,
                        FlowControl::ConditionalBranch,
                    ) => {
                        let t = b.near_branch_target();
                        if t >= start && t < start + c.guest_len {
                            "join"
                        } else {
                            "exit"
                        }
                    }
                    (m, _) => {
                        if m == iced_x86::Mnemonic::Test || m == iced_x86::Mnemonic::Sahf {
                            "test-other"
                        } else {
                            "other"
                        }
                    }
                };
                println!(
                    "FNSTSW {start:#x} {pc:#x} {words} {kind} {:?}",
                    a.mnemonic()
                );
            }
        }
    }

    fn add(&mut self, c: &Compiled) {
        self.regions += 1;
        let fp = armor_runtime::cache::uses_fp_code(&c.code);
        self.fp_regions += u64::from(fp);
        let full = std::env::var("HOTCOLD_PROLOGUE").is_ok_and(|v| v == "40");
        self.block_after += HEADER + armor_runtime::glue::prologue_len_for(fp || full, true) as u64;
        self.code += c.code.len() as u64;
        self.hot += c.hot() as u64;
        self.relocs += c.relocs.len() as u64;
        if !c.ic_sites.is_empty() {
            let len = c.code.len() as u64;
            self.ic_stubs += len.next_multiple_of(8) - len + IC_MISS_STUB * c.ic_sites.len() as u64;
        }
        for &b in &c.code {
            self.hash ^= b as u64;
            self.hash = self.hash.wrapping_mul(0x100_0000_01b3);
        }
        let hot = c.hot() / 4;
        for (k, w) in c.code.as_chunks::<4>().0.iter().enumerate() {
            let w = u32::from_le_bytes(*w);
            let part = usize::from(k >= hot);
            // `x87_st[TOP + i]` goes through `add xN, x28, idx, lsl #3` first.
            match base_offset(w) {
                Some((_, 1648..=1711)) if w >> 30 == 3 => self.x87_st[part] += 1,
                Some((28, 1712..=1717)) => self.x87_ctl[part] += 1,
                _ => {}
            }
            let sys = w & 0xffdf_ffe0;
            if sys == 0xd51b_4400 || sys == 0xd51b_4420 {
                self.fp_sys[part] += 1;
            }
            self.ordered[part] += u64::from(is_ordered(w));
            self.dmb[part] += u64::from(w & 0xffff_f0ff == 0xd503_30bf);
            if let Some(k) = flag_op(w) {
                self.flag_ops[k][part] += 1;
            }
            let spill = armor_core::state::SPILL..armor_core::state::VSPILL + 16 * 32;
            if let Some((28, off)) = base_offset(w)
                && spill.contains(&off)
            {
                self.spill_mem[part] += 1;
            }
        }
        self.addr.add(c.code[..c.hot()].as_chunks::<4>().0);
    }

    fn row(&self, name: &str) {
        let before = self.regions * BLOCK_BEFORE + self.code + self.ic_stubs;
        let after = self.block_after + self.hot;
        let cold = self.code - self.hot + self.ic_stubs + self.regions * SLOW_STUB;
        println!(
            "| {name} | {} | {} | {} ({:.1}%) | {} ({:.1}%) | {} | {} | **{:.2}×** | {:.1}% → {:.1}% | {} | `{:016x}` |",
            self.regions,
            self.code,
            self.hot,
            pct(self.hot, self.code),
            cold,
            pct(cold, self.code + self.ic_stubs + self.regions * SLOW_STUB),
            before,
            after,
            before as f64 / after.max(1) as f64,
            pct(self.hot, before),
            pct(self.hot, after),
            self.relocs,
            self.hash,
        );
        if self.errors > 0 {
            println!(
                "<!-- {name}: {} untranslatable starts skipped -->",
                self.errors
            );
        }
        println!(
            "<!-- {name}: insts hot {} cold {}; x87_st mem hot {} cold {}; FCW/FSW/FTW mem hot {} cold {}; mrs/msr FPCR/FPSR hot {} cold {} -->",
            self.hot / 4,
            (self.code - self.hot) / 4,
            self.x87_st[0],
            self.x87_st[1],
            self.x87_ctl[0],
            self.x87_ctl[1],
            self.fp_sys[0],
            self.fp_sys[1],
        );
        println!(
            "<!-- {name}: regions with FP {} of {}; header + prologue bytes {} -->",
            self.fp_regions, self.regions, self.block_after,
        );
        println!(
            "<!-- {name}: ordered ld/st hot {} cold {}; dmb hot {} cold {} -->",
            self.ordered[0], self.ordered[1], self.dmb[0], self.dmb[1],
        );
        println!(
            "<!-- {name}: spill-slot ld/st hot {} cold {} -->",
            self.spill_mem[0], self.spill_mem[1],
        );
        println!(
            "<!-- {name}: fnstsw ax {} unfused {} hot words {} -->",
            self.fnstsw[0], self.fnstsw[1], self.fnstsw[2],
        );
        let fo = &self.flag_ops;
        println!(
            "<!-- {name}: flag ops hot {} cold {}: cset {}/{} rmif {}/{} cfinv/axflag {}/{} setf {}/{} nzcv mrs/msr {}/{} pf/af strb {}/{} -->",
            fo.iter().map(|r| r[0]).sum::<u64>(),
            fo.iter().map(|r| r[1]).sum::<u64>(),
            fo[0][0],
            fo[0][1],
            fo[1][0],
            fo[1][1],
            fo[2][0],
            fo[2][1],
            fo[3][0],
            fo[3][1],
            fo[4][0],
            fo[4][1],
            fo[5][0],
            fo[5][1],
        );
        if std::env::var("HOTCOLD_ADDR").is_ok_and(|v| v == "1") {
            self.addr.row(name);
        }
    }
}

/// `HOTCOLD_PDATA`: the PE's frame-proof PC ranges (exact, derived).
fn frame_hints(pe: &Pe, model: &str) -> (Vec<AddrRange>, Vec<AddrRange>) {
    let mut cfg = if model == "whole" {
        armor_pdata::Config::WHOLE_FRAME
    } else {
        armor_pdata::Config::default()
    };
    // `HOTCOLD_PDATA=flow-noslots`: flow-sensitive without callee-save slots.
    cfg.save_slots &= model != "flow-noslots";
    if pe.pe64 {
        // `HOTCOLD_PDATA_MAX=n`: the runtime's per-function cap (ARM64EC: 2,048).
        if let Some(n) = std::env::var("HOTCOLD_PDATA_MAX")
            .ok()
            .and_then(|v| v.parse().ok())
        {
            cfg.max_insts = n;
        }
        let Some(img) = armor_pdata::Image::parse(pe.base, &pe.image) else {
            return (Vec::new(), Vec::new());
        };
        let m = armor_pdata::analyze_image(&img, &cfg);
        return (m.frame_ranges, m.frame_derived_ranges);
    }
    // The WoW64 DLL's per-function cap; every root and every direct call
    // target of analysed code (the runtime's verified set, done eagerly).
    let cfg = armor_pdata::Config {
        max_insts: 8_192,
        ..cfg
    };
    let Some(ix) = armor_pdata::i386::Index::parse(pe.base, &pe.image) else {
        return (Vec::new(), Vec::new());
    };
    let (mut ex, mut de) = (Vec::new(), Vec::new());
    let mut seen = std::collections::BTreeSet::new();
    let mut queue = ix.roots.clone();
    while let Some(e) = queue.pop() {
        if !seen.insert(e) {
            continue;
        }
        let r = armor_pdata::i386::analyze_fn(&ix, &pe.image, e, None, &cfg);
        queue.extend(r.calls.iter().copied());
        let (a, b) = r.ranges(pe.base);
        ex.extend(a);
        de.extend(b);
    }
    for v in [&mut ex, &mut de] {
        v.sort_unstable_by_key(|r| r.start);
        v.dedup_by_key(|r| r.start);
    }
    (ex, de)
}

fn pct(a: u64, b: u64) -> f64 {
    100.0 * a as f64 / b.max(1) as f64
}

fn header() {
    println!(
        "| set | regions | code B | hot code B | cold B (stubs, traps, fault recovery, IC, slow path) | hot stream before B | hot stream after B | shrink | hot-code density before → after | relocs | code hash |"
    );
    println!("|---|---:|---:|---:|---:|---:|---:|---:|---|---:|---|");
}

fn sweep(pe: &Pe, starts: &[usize], opts: &Options, h: &PolicyHints, cap: usize) -> Sums {
    let mut s = Sums::default();
    let mut scratch = armor_core::Scratch::new();
    let step = starts.len().div_ceil(cap).max(1);
    for &o in starts.iter().step_by(step) {
        let end = (o + MAX_GUEST).min(pe.image.len());
        match armor_core::translate_with_scratch(
            &mut scratch,
            &pe.image[o..end],
            pe.base + o as u64,
            opts,
            &|_| false,
            h,
        ) {
            Ok(c) => {
                s.add(&c);
                s.fnstsw(pe, &c);
                // `HOTCOLD_DUMP=1`: one line per region (start, hot bytes, total
                // bytes, spills, hot spill-slot accesses).
                if std::env::var_os("HOTCOLD_DUMP").is_some() {
                    let spill = armor_core::state::SPILL..armor_core::state::VSPILL + 16 * 32;
                    let hot_spills = c.code[..c.hot()]
                        .as_chunks::<4>()
                        .0
                        .iter()
                        .filter(|w| {
                            matches!(base_offset(u32::from_le_bytes(**w)), Some((28, off)) if spill.contains(&off))
                        })
                        .count();
                    println!(
                        "REGION {:#x} {} {} {} {hot_spills}",
                        pe.base + o as u64,
                        c.hot(),
                        c.code.len(),
                        c.spills
                    );
                }
            }
            Err(_) => s.errors += 1,
        }
    }
    s
}

fn main() {
    header();
    // `HOTCOLD_RAS=1`: inline return-stack push/pop (`Options::inline_ras`,
    // the runtime's 64-bit default; 32-bit's is off since Bet #8) instead of
    // the glue calls.
    let env_is = |k: &str, v: &str| std::env::var(k).is_ok_and(|x| x == v);
    let prod = Options {
        inline_ras: env_is("HOTCOLD_RAS", "1"),
        relax_stack_tso: env_is("HOTCOLD_STACK_TSO", "0"),
        tso_forward: !env_is("HOTCOLD_TSO_FORWARD", "0"),
        ..production()
    };
    let h = hints();
    let mut all = Sums::default();
    let mut scratch = armor_core::Scratch::new();
    for i in corpus() {
        if let Ok(c) =
            armor_core::translate_with_scratch(&mut scratch, &i.code, PC, &prod, &|_| false, &h)
        {
            all.add(&c);
        }
    }
    all.row("golden corpus (production)");
    let cap: usize = std::env::var("HOTCOLD_CAP")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(20_000);
    for path in std::env::args().skip(1) {
        let pe = load(&path);
        let opts = if pe.pe64 {
            Options {
                policy: Policy::Proven,
                ..prod
            }
        } else {
            // Baseline-host WoW64 options (`baseline_wow64`);
            // `HOTCOLD_TOP=n`: regions entered with x87 `TOP` n (pinned slots).
            Options {
                mode: Mode::X86,
                features: Features::BASELINE,
                policy: Policy::Proven,
                relax_vector_tso: true,
                // The WoW64 DLL's 4 GiB guard (`HOTCOLD_GUARD=0`: none).
                wrap_guard: std::env::var("HOTCOLD_GUARD").is_ok_and(|v| v != "0"),
                x87_top: std::env::var("HOTCOLD_TOP")
                    .ok()
                    .and_then(|t| t.parse().ok()),
                ..prod
            }
        };
        let name = path.rsplit('/').take(2).collect::<Vec<_>>();
        let name = format!("{}/{}", name[1], name[0]);
        let (loops, other) = starts(&pe);
        let model = std::env::var("HOTCOLD_PDATA").unwrap_or_default();
        let (fr, fd) = if model.is_empty() {
            (Vec::new(), Vec::new())
        } else {
            let t = std::time::Instant::now();
            let h = frame_hints(&pe, &model);
            println!(
                "<!-- {name}: HOTCOLD_PDATA={model}: {} exact + {} derived ranges ({:.2} s) -->",
                h.0.len(),
                h.1.len(),
                t.elapsed().as_secs_f64()
            );
            h
        };
        let ro = if env_is("HOTCOLD_RO", "1") {
            let read = |addr: u64, dst: &mut [u8]| {
                let off = addr.checked_sub(pe.base).map(|o| o as usize);
                match off.and_then(|o| pe.image.get(o..o.checked_add(dst.len())?)) {
                    Some(src) => {
                        dst.copy_from_slice(src);
                        true
                    }
                    None => false,
                }
            };
            let ro = armor_runtime::hints::parse_pe_hints(pe.base, read)
                .map(|m| m.readonly_ranges)
                .unwrap_or_default();
            let bytes: u64 = ro.iter().map(|r| r.end - r.start).sum();
            println!(
                "<!-- {name}: HOTCOLD_RO=1: {} read-only ranges, {bytes} bytes -->",
                ro.len()
            );
            ro
        } else {
            Vec::new()
        };
        let hints = PolicyHints {
            readonly_ranges: &ro,
            frame_ranges: &fr,
            frame_derived_ranges: &fd,
            ..PolicyHints::EMPTY
        };
        sweep(&pe, &loops, &opts, &hints, cap).row(&format!("{name} loop heads"));
        sweep(&pe, &other, &opts, &hints, cap).row(&format!("{name} other branch targets"));
    }
}
