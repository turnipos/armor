//! Static x86-64 instruction census of PE modules.
//!
//! Decodes code reachable from `.pdata` function starts, exports, the entry
//! point and direct call/jump targets (recursive descent; MSVC and Clang
//! jump tables resolved), counts mnemonics weighted per module, and asks
//! Armor's frontend which instruction shapes it rejects.
//!
//! PE32+ (`Mode::X64`) and PE32 (`Mode::X86`) modules are both read; the
//! mode follows the file's machine type. AVX/AVX2/FMA/F16C/BMI translation is
//! asked for like production (`ARMOR_AVX` defaults to on in the ARM64EC DLL;
//! the WoW64 CPU hides AVX from 32-bit guests, so PE32 defaults to off).
//!
//! ```sh
//! isa-census [--avx | --no-avx] [--raw] LIST > census.md
//! # LIST: one `group<TAB>path` per line
//! ```
//!
//! `--avx` / `--no-avx` force AVX translation on / off for both modes.
//! `--raw` prints one tab-separated record per module instead of the report.

mod pe;

use iced_x86::{
    Code, Decoder, DecoderOptions, EncodingKind, FlowControl, Instruction, Mnemonic, OpKind,
    Register,
};
use pe::Pe;
use std::collections::HashMap;
use std::fmt::Write as _;
use std::sync::Mutex;

/// Translation knobs for one module.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Opts {
    /// Ask the frontend for AVX/AVX2/FMA3/F16C/BMI1/BMI2.
    avx: bool,
    /// `Mode::X86` (PE32) instead of `Mode::X64`.
    x86: bool,
}

/// `--avx` (Some(true)), `--no-avx` (Some(false)) or production default per mode.
fn opts_for(pe: &Pe, avx: Option<bool>) -> Opts {
    Opts {
        avx: avx.unwrap_or(pe.is64),
        x86: !pe.is64,
    }
}

/// Counts for one module.
#[derive(Default)]
struct Stats {
    insts: u64,
    bytes: u64,
    pdata_bytes: u64,
    pdata_seen: u64,
    labels: HashMap<String, u64>,
    features: HashMap<String, u64>,
    /// User-mode (label, Armor's reason) → count.
    unhandled: HashMap<(String, String), u64>,
    /// Privileged / system-probe instructions Armor rejects (see [`is_system`]).
    system: HashMap<(String, String), u64>,
    /// Rejected, but needs a CPUID feature Armor never advertises (see
    /// [`is_gated`]): guarded games take their fallback and never execute it.
    gated: HashMap<(String, String), u64>,
    /// Label → ISA extension (the first one seen).
    ext: HashMap<String, String>,
    /// Memory operands with an FS/GS segment.
    seg: u64,
}

/// Privileged, ring-0 or hardware-probe instructions: anti-cheat, packer and
/// dead code, never gameplay. Ordinary user-mode ISA is everything else.
fn is_system(i: &Instruction) -> bool {
    use Mnemonic as M;
    let cr_dr = |n| {
        let r = i.op_register(n);
        i.op_kind(n) == OpKind::Register && (r.is_cr() || r.is_dr() || r.is_tr())
    };
    match i.mnemonic() {
        M::Mov => (0..i.op_count()).any(cr_dr),
        // Far transfers only; near jmp/call are ordinary.
        M::Jmp | M::Call => {
            let c = format!("{:?}", i.code());
            c.contains("ptr16")
                || c.contains("_m1616")
                || c.contains("_m1632")
                || c.contains("_m1664")
        }
        M::In
        | M::Insb
        | M::Insw
        | M::Insd
        | M::Out
        | M::Outsb
        | M::Outsw
        | M::Outsd
        | M::Cli
        | M::Sti
        | M::Hlt
        | M::Rdmsr
        | M::Wrmsr
        | M::Rdpmc
        | M::Lgdt
        | M::Lidt
        | M::Lldt
        | M::Ltr
        | M::Sgdt
        | M::Sidt
        | M::Sldt
        | M::Str
        | M::Lmsw
        | M::Smsw
        | M::Clts
        | M::Invd
        | M::Wbinvd
        | M::Invlpg
        | M::Invpcid
        | M::Iret
        | M::Iretd
        | M::Iretq
        | M::Retf
        | M::Swapgs
        | M::Sysret
        | M::Sysexit
        | M::Vmcall
        | M::Vmlaunch
        | M::Vmresume
        | M::Vmxoff
        | M::Vmxon
        | M::Vmclear
        | M::Vmptrld
        | M::Vmptrst
        | M::Vmread
        | M::Vmwrite
        | M::Vmmcall
        | M::Rsm
        | M::Arpl
        | M::Wrfsbase
        | M::Wrgsbase => true,
        _ => false,
    }
}

/// CPUID features Armor advertises (`armor_core::cpuid`): Westmere-class
/// SSE4.2 + POPCNT/CMPXCHG16B/MOVBE, plus AVX/AVX2/FMA/F16C/BMI1/BMI2 when `avx`.
fn advertised(f: &str, avx: bool) -> bool {
    f.starts_with("INTEL")
        || f.starts_with("FPU")
        || matches!(
            f,
            "X64"
                | "MMX"
                | "SSE"
                | "SSE2"
                | "SSE3"
                | "SSSE3"
                | "SSE4_1"
                | "SSE4_2"
                | "POPCNT"
                | "CMPXCHG16B"
                | "MOVBE"
                | "XSAVE"
                | "FXSR"
                | "CMOV"
                | "CX8"
                | "CLFSH"
                | "CPUID"
                | "PAUSE"
                | "MULTIBYTENOP"
                | "TSC"
                | "MSR"
                | "RDTSCP"
                | "SYSCALL"
                | "SEP"
                | "PREFETCHW"
                | "UMOV"
        )
        || (avx && matches!(f, "AVX" | "AVX2" | "FMA" | "F16C" | "BMI1" | "BMI2"))
}

/// Needs a CPUID feature that is not advertised (AES-NI, PCLMULQDQ, SHA, ADX,
/// RDRAND/RDSEED, LZCNT, XOP, AVX-512, RTM, ... and AVX with `--no-avx`).
fn is_gated(i: &Instruction, avx: bool) -> bool {
    i.encoding() == EncodingKind::EVEX
        || i.cpuid_features()
            .iter()
            .any(|f| !advertised(&format!("{f:?}"), avx))
}

/// Instruction shape for caching Armor's verdict: everything but
/// displacements and wide immediates.
#[derive(Clone, PartialEq, Eq, Hash)]
struct Shape {
    code: Code,
    kinds: [OpKind; 5],
    regs: [Register; 5],
    mem: (Register, Register, u32, Register),
    pfx: u8,
    imm8: u8,
}

fn shape(i: &Instruction) -> Shape {
    let mut kinds = [OpKind::Register; 5];
    let mut regs = [Register::None; 5];
    let mut imm8 = 0;
    for n in 0..i.op_count().min(5) {
        kinds[n as usize] = i.op_kind(n);
        regs[n as usize] = i.op_register(n);
        if i.op_kind(n) == OpKind::Immediate8 {
            imm8 = i.immediate8();
        }
    }
    Shape {
        code: i.code(),
        kinds,
        regs,
        mem: (
            i.memory_base(),
            i.memory_index(),
            i.memory_index_scale(),
            i.memory_segment(),
        ),
        pfx: u8::from(i.has_lock_prefix())
            | u8::from(i.has_rep_prefix()) << 1
            | u8::from(i.has_repne_prefix()) << 2,
        imm8,
    }
}

/// Census label: mnemonic plus the prefix/form that changes its semantics.
fn label(i: &Instruction) -> String {
    let mut s = String::new();
    if i.has_lock_prefix() {
        s.push_str("lock ");
    }
    if i.is_string_instruction() {
        if i.has_rep_prefix() {
            s.push_str("rep ");
        } else if i.has_repne_prefix() {
            s.push_str("repne ");
        }
    }
    let _ = write!(s, "{:?}", i.mnemonic());
    s.make_ascii_lowercase();
    if i.is_string_instruction() && matches!(s.rsplit(' ').next(), Some("movsd" | "cmpsd")) {
        s.push_str(" (string)");
    }
    match i.flow_control() {
        FlowControl::IndirectCall | FlowControl::IndirectBranch => s.push_str(" r/m"),
        _ => {}
    }
    s
}

fn feature(i: &Instruction) -> String {
    let enc = i.encoding();
    if enc == EncodingKind::EVEX {
        return "AVX-512 (EVEX)".into();
    }
    if !matches!(enc, EncodingKind::Legacy | EncodingKind::VEX) {
        return format!("{enc:?}");
    }
    let f: Vec<String> = i
        .cpuid_features()
        .iter()
        .map(|f| format!("{f:?}"))
        .filter(|f| !f.starts_with("INTEL") && f != "X64")
        .collect();
    match (enc, f.is_empty()) {
        (EncodingKind::VEX, true) => "AVX (VEX)".into(),
        (EncodingKind::VEX, false) => format!("{} (VEX)", f.join("+")),
        (_, true) => "base".into(),
        (_, false) => f.join("+"),
    }
}

/// Armor's verdict for one instruction: `None` = translated.
fn armor_verdict(code: &[u8], ip: u64, o: Opts) -> Option<String> {
    let cfg = armor_core::frontend::Cfg {
        mxcsr_masks: armor_core::MXCSR_ALL_MASKED,
        avx: o.avx,
        x86: o.x86,
        ..Default::default()
    };
    let r = std::panic::catch_unwind(|| armor_core::frontend::build_cfg(code, ip, 1, cfg));
    match r {
        Ok(Ok(_)) => None,
        Ok(Err(armor_core::Error::Unsupported { what, .. })) => Some(
            what.split_once(": ")
                .map_or(what.clone(), |(_, w)| w.to_string()),
        ),
        Ok(Err(e)) => Some(format!("{e:?}")),
        Err(_) => Some("PANIC".into()),
    }
}

struct Walker<'a> {
    pe: &'a Pe,
    opts: Opts,
    seen: Vec<Vec<u64>>,
    work: Vec<u32>,
    st: Stats,
    cache: HashMap<Shape, Option<String>>,
}

impl Walker<'_> {
    fn seen(&self, s: usize, o: usize) -> bool {
        self.seen[s][o / 64] >> (o % 64) & 1 != 0
    }

    fn mark(&mut self, s: usize, o: usize, len: usize) {
        for k in o..o + len {
            self.seen[s][k / 64] |= 1 << (k % 64);
        }
    }

    fn func_of(&self, rva: u32) -> Option<(u32, u32)> {
        let f = &self.pe.functions;
        let k = f.partition_point(|&(b, _)| b <= rva);
        let (b, e) = *f.get(k.checked_sub(1)?)?;
        (rva < e).then_some((b, e))
    }

    fn rva(&self, va: u64) -> Option<u32> {
        u32::try_from(va.checked_sub(self.pe.image_base)?).ok()
    }

    /// Jump-table targets for `jmp reg` from the instructions before it.
    fn jump_table(&self, recent: &[Instruction], at: u32) -> Vec<u32> {
        let Some((fb, fe)) = self.func_of(at) else {
            return Vec::new();
        };
        let mut out = Vec::new();
        for (k, i) in recent.iter().enumerate().rev() {
            if i.op_count() < 2 || i.op1_kind() != OpKind::Memory || i.memory_index_scale() != 4 {
                continue;
            }
            let disp = i.memory_displacement64();
            // MSVC: `mov r32, [base + idx*4 + table_rva]`, entries are RVAs.
            // Clang: `lea base, [rip + T]; movsxd r, [base + idx*4]`, entries are T-relative.
            let (table, relative) = if disp != 0 && disp < 0x8000_0000 {
                (disp as u32, false)
            } else if disp == 0 {
                let base = i.memory_base();
                let lea = recent[..k].iter().rev().find(|p| {
                    p.mnemonic() == iced_x86::Mnemonic::Lea
                        && p.op0_register().full_register() == base.full_register()
                        && p.is_ip_rel_memory_operand()
                });
                match lea.and_then(|p| self.rva(p.ip_rel_memory_address())) {
                    Some(t) => (t, true),
                    None => return out,
                }
            } else {
                return out;
            };
            for n in 0..4096u32 {
                let Some(e) = self.pe.u32(table.wrapping_add(4 * n)) else {
                    break;
                };
                let t = if relative { table.wrapping_add(e) } else { e };
                if t < fb || t >= fe {
                    break;
                }
                out.push(t);
            }
            return out;
        }
        out
    }

    /// PE32 jump tables: `jmp [idx*4 + table]` or `mov r, [idx*4 + table]; jmp r`,
    /// entries are absolute addresses of code in the image.
    fn jump_table_x86(&self, cur: &Instruction, recent: &[Instruction]) -> Vec<u32> {
        let mut out = Vec::new();
        for i in std::iter::once(cur).chain(recent.iter().rev()) {
            let mem = (0..i.op_count()).any(|n| i.op_kind(n) == OpKind::Memory);
            if !mem || i.memory_index_scale() != 4 || i.memory_index() == Register::None {
                continue;
            }
            let Some(table) = self.rva(i.memory_displacement64()) else {
                return out;
            };
            for n in 0..4096u32 {
                let Some(v) = self.pe.u32(table.wrapping_add(4 * n)) else {
                    break;
                };
                match self.rva(u64::from(v)) {
                    Some(t) if self.pe.is_code(t) => out.push(t),
                    _ => break,
                }
            }
            return out;
        }
        out
    }

    fn walk(&mut self, start: u32) {
        let mut pending = vec![start];
        let mut ins = Instruction::default();
        while let Some(mut pc) = pending.pop() {
            let mut recent: Vec<Instruction> = Vec::new();
            while let Some((s, off)) = self.pe.at(pc) {
                if !self.pe.sections[s].exec || self.seen(s, off) {
                    break;
                }
                let data = &self.pe.sections[s].data[off..];
                let ip = self.pe.image_base + pc as u64;
                let bits = if self.opts.x86 { 32 } else { 64 };
                let mut dec = Decoder::with_ip(bits, data, ip, DecoderOptions::NONE);
                dec.decode_out(&mut ins);
                if ins.is_invalid() {
                    break;
                }
                let len = ins.len();
                self.mark(s, off, len);
                self.tally(&ins, data);
                let local = self.func_of(pc);
                let mut go = |w: &mut Walker<'_>, t: u64| {
                    let Some(t) = w.rva(t) else { return };
                    if local.is_some_and(|(b, e)| t >= b && t < e) {
                        pending.push(t);
                    } else {
                        w.work.push(t);
                    }
                };
                match ins.flow_control() {
                    FlowControl::Next
                    | FlowControl::IndirectCall
                    | FlowControl::XbeginXabortXend => {}
                    FlowControl::ConditionalBranch | FlowControl::Call => {
                        go(self, ins.near_branch_target())
                    }
                    FlowControl::UnconditionalBranch => {
                        go(self, ins.near_branch_target());
                        break;
                    }
                    FlowControl::IndirectBranch => {
                        if self.opts.x86 {
                            pending.extend(self.jump_table_x86(&ins, &recent));
                        } else if ins.op0_kind() == OpKind::Register {
                            pending.extend(self.jump_table(&recent, pc));
                        }
                        break;
                    }
                    FlowControl::Return | FlowControl::Interrupt | FlowControl::Exception => break,
                }
                if recent.len() == 12 {
                    recent.remove(0);
                }
                recent.push(ins);
                pc += len as u32;
            }
        }
    }

    fn tally(&mut self, i: &Instruction, data: &[u8]) {
        let st = &mut self.st;
        st.insts += 1;
        st.bytes += i.len() as u64;
        let l = label(i);
        *st.features.entry(feature(i)).or_default() += 1;
        if (0..i.op_count()).any(|n| i.op_kind(n) == OpKind::Memory)
            && matches!(i.memory_segment(), Register::FS | Register::GS)
        {
            st.seg += 1;
        }
        let opts = self.opts;
        let v = self
            .cache
            .entry(shape(i))
            .or_insert_with(|| armor_verdict(data, i.ip(), opts))
            .clone();
        if let Some(mut why) = v {
            let f = feature(i);
            st.ext.entry(l.clone()).or_insert(f);
            let bucket = if is_system(i) {
                &mut st.system
            } else if is_gated(i, opts.avx) {
                why = AVX.to_string();
                &mut st.gated
            } else {
                &mut st.unhandled
            };
            *bucket.entry((l.clone(), why)).or_default() += 1;
        }
        *st.labels.entry(l).or_default() += 1;
    }
}

fn census(pe: &Pe, opts: Opts) -> Stats {
    let mut w = Walker {
        pe,
        opts,
        seen: pe
            .sections
            .iter()
            .map(|s| vec![0; s.data.len() / 64 + 1])
            .collect(),
        work: Vec::new(),
        st: Stats::default(),
        cache: HashMap::new(),
    };
    let mut seeds: Vec<u32> = pe.functions.iter().map(|f| f.0).collect();
    seeds.extend(&pe.exports);
    seeds.extend(&pe.reloc_code);
    if !pe.is64 {
        seeds.extend(pe.prologues());
    }
    seeds.push(pe.entry);
    for s in seeds.into_iter().rev() {
        w.work.push(s);
    }
    while let Some(s) = w.work.pop() {
        w.walk(s);
    }
    for &(b, e) in &pe.functions {
        w.st.pdata_bytes += (e - b) as u64;
        for r in b..e {
            if let Some((s, o)) = pe.at(r) {
                w.st.pdata_seen += u64::from(w.seen(s, o));
            }
        }
    }
    w.st
}

/// Reason shown for rejected instructions whose CPUID feature is never advertised.
const AVX: &str = "feature hidden by CPUID";

struct Module {
    group: String,
    name: String,
    path: String,
    opts: Opts,
    st: Stats,
}

/// One tab-separated record set per module (the sweep script's input):
/// `M` module line, `F` feature counts, `U` user-mode, `G` CPUID-gated and `S` system rejects.
fn raw(mods: &[Module]) -> String {
    let mut out = String::new();
    for m in mods {
        let sum = |h: &HashMap<(String, String), u64>| h.values().sum::<u64>();
        let _ = writeln!(
            out,
            "M\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}",
            m.group,
            m.path,
            if m.opts.x86 { "x86" } else { "x64" },
            if m.opts.avx { "avx" } else { "noavx" },
            m.st.insts,
            sum(&m.st.unhandled),
            sum(&m.st.system),
            sum(&m.st.gated),
        );
        for (f, c) in &m.st.features {
            let _ = writeln!(out, "F\t{}\t{f}\t{c}", m.path);
        }
        for (tag, h) in [
            ("U", &m.st.unhandled),
            ("G", &m.st.gated),
            ("S", &m.st.system),
        ] {
            for ((l, why), c) in h {
                let ext = m.st.ext.get(l).map_or("", String::as_str);
                let _ = writeln!(out, "{tag}\t{}\t{l}\t{ext}\t{why}\t{c}", m.path);
            }
        }
    }
    out
}

fn pct(x: f64) -> String {
    if x >= 0.1 {
        format!("{:.2}", x * 100.0)
    } else {
        format!("{:.3}", x * 100.0)
    }
}

fn report(mods: &[Module], top: usize) -> String {
    let n = mods.len() as f64;
    let mut out = String::new();
    let _ = writeln!(out, "## Modules\n");
    let _ = writeln!(
        out,
        "| Group | Module | Mode | Instructions | Code bytes | `.pdata` bytes decoded | Unhandled by Armor (user-mode) | Privileged / system | FS/GS operands |"
    );
    let _ = writeln!(out, "|---|---|---|---:|---:|---:|---:|---:|---:|");
    for m in mods {
        let un: u64 = m.st.unhandled.values().sum();
        let sys: u64 = m.st.system.values().sum();
        let _ = writeln!(
            out,
            "| {} | {} | {}{} | {} | {} | {} % | {} % | {} | {} |",
            m.group,
            m.name,
            if m.opts.x86 { "x86" } else { "x64" },
            if m.opts.avx { "+AVX" } else { "" },
            m.st.insts,
            m.st.bytes,
            pct(m.st.pdata_seen as f64 / m.st.pdata_bytes.max(1) as f64),
            pct(un as f64 / m.st.insts.max(1) as f64),
            sys,
            m.st.seg
        );
    }

    // Weighted share: mean over modules of count / module instructions.
    let weigh = |get: &dyn Fn(&Stats) -> Vec<(String, u64)>| {
        let mut agg: HashMap<String, (f64, u64, u32)> = HashMap::new();
        for m in mods {
            for (k, c) in get(&m.st) {
                let e = agg.entry(k).or_default();
                e.0 += c as f64 / m.st.insts.max(1) as f64 / n;
                e.1 += c;
                e.2 += 1;
            }
        }
        let mut v: Vec<_> = agg.into_iter().collect();
        v.sort_by(|a, b| b.1.0.total_cmp(&a.1.0).then(a.0.cmp(&b.0)));
        v
    };

    let feats = weigh(&|s| s.features.iter().map(|(k, v)| (k.clone(), *v)).collect());
    let _ = writeln!(out, "\n## CPUID features (weighted % of instructions)\n");
    let _ = writeln!(out, "| Feature | Weighted % | Static count | Modules |");
    let _ = writeln!(out, "|---|---:|---:|---:|");
    for (k, (w, c, m)) in feats.iter().take(40) {
        let _ = writeln!(out, "| {k} | {} | {c} | {m} |", pct(*w));
    }

    let mut unh_by_label: HashMap<String, u64> = HashMap::new();
    for m in mods {
        for ((l, _), c) in m.st.unhandled.iter().chain(&m.st.gated) {
            *unh_by_label.entry(l.clone()).or_default() += c;
        }
    }
    let labels = weigh(&|s| s.labels.iter().map(|(k, v)| (k.clone(), *v)).collect());
    let _ = writeln!(out, "\n## Top {top} mnemonics\n");
    let _ = writeln!(
        out,
        "Weighted % = mean over modules of the mnemonic's share. Armor = share of its static count the frontend translates today.\n"
    );
    let _ = writeln!(
        out,
        "| # | Mnemonic | Weighted % | Cumulative % | Static count | Modules | Armor |"
    );
    let _ = writeln!(out, "|---:|---|---:|---:|---:|---:|---:|");
    let mut cum = 0.0;
    for (r, (k, (w, c, m))) in labels.iter().take(top).enumerate() {
        cum += w;
        let u = unh_by_label.get(k).copied().unwrap_or(0);
        let ok = if u == 0 {
            "✅".to_string()
        } else if u == *c {
            "❌".to_string()
        } else {
            format!("{:.0} %", 100.0 * (1.0 - u as f64 / *c as f64))
        };
        let _ = writeln!(
            out,
            "| {} | `{k}` | {} | {:.2} | {c} | {m} | {ok} |",
            r + 1,
            pct(*w),
            cum * 100.0
        );
    }

    let unh = weigh(&|s| {
        s.unhandled
            .iter()
            .chain(&s.gated)
            .map(|((l, why), v)| (format!("{l}\u{1}{why}"), *v))
            .collect()
    });
    for (title, avx) in [
        (
            "Not translated by Armor, ranked (user-mode, CPUID-advertised)",
            false,
        ),
        (
            "Not translated, but CPUID hides the feature (AES, SHA, AVX-512, ...)",
            true,
        ),
    ] {
        let rows: Vec<_> = unh
            .iter()
            .filter(|(k, _)| k.ends_with(AVX) == avx)
            .collect();
        let total: f64 = rows.iter().map(|x| x.1.0).sum();
        let _ = writeln!(out, "\n## {title}\n");
        let _ = writeln!(out, "{} % of all instructions (weighted).\n", pct(total));
        let _ = writeln!(
            out,
            "| # | Mnemonic | Frontend reason | Weighted % | Static count | Modules |"
        );
        let _ = writeln!(out, "|---:|---|---|---:|---:|---:|");
        for (r, (k, (w, c, m))) in rows.iter().take(if avx { 40 } else { 150 }).enumerate() {
            let (l, why) = k.split_once('\u{1}').unwrap_or((k, ""));
            let _ = writeln!(
                out,
                "| {} | `{l}` | {why} | {} | {c} | {m} |",
                r + 1,
                pct(*w)
            );
        }
    }
    out
}

/// A LIST path with a leading `~/` or `$VAR/` (e.g. `$ARMOR_GAME_CACHE/steam/...`) expanded from the environment.
fn expand(path: &str) -> String {
    let (var, rest) = match (path.strip_prefix("~/"), path.strip_prefix('$')) {
        (Some(rest), _) => ("HOME", rest),
        (None, Some(p)) => p.split_once('/').unwrap_or((p, "")),
        (None, None) => return path.to_string(),
    };
    format!("{}/{rest}", std::env::var(var).unwrap_or_default())
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let mut top = 300;
    let mut list = None;
    let mut avx = None;
    let mut raw_out = false;
    let mut it = args.iter();
    while let Some(a) = it.next() {
        match a.as_str() {
            "--top" => top = it.next().and_then(|x| x.parse().ok()).unwrap_or(300),
            "--avx" => avx = Some(true),
            "--no-avx" => avx = Some(false),
            "--raw" => raw_out = true,
            _ => list = Some(a.clone()),
        }
    }
    let Some(list) = list else {
        eprintln!(
            "usage: isa-census [--top N] [--avx|--no-avx] [--raw] LIST   (LIST: group<TAB>path per line; leading ~/ or $VAR/ expanded)"
        );
        std::process::exit(2);
    };
    let text = std::fs::read_to_string(&list).expect("read list");
    let jobs: Vec<(String, String)> = text
        .lines()
        .filter(|l| !l.trim().is_empty() && !l.starts_with('#'))
        .filter_map(|l| l.split_once('\t'))
        .map(|(g, p)| (g.to_string(), p.to_string()))
        .collect();
    let next = Mutex::new(0usize);
    let done = Mutex::new(Vec::new());
    let threads = std::thread::available_parallelism()
        .map_or(2, |n| n.get())
        .min(4);
    std::thread::scope(|sc| {
        for _ in 0..threads {
            sc.spawn(|| {
                loop {
                    let k = {
                        let mut g = next.lock().unwrap();
                        *g += 1;
                        *g - 1
                    };
                    let Some((group, path)) = jobs.get(k) else {
                        break;
                    };
                    let name = std::path::Path::new(path.as_str())
                        .file_name()
                        .map_or(path.clone(), |f| f.to_string_lossy().into_owned());
                    let path = expand(path);
                    let bytes = match std::fs::read(&path) {
                        Ok(b) => b,
                        Err(e) => {
                            eprintln!("{path}: {e}");
                            continue;
                        }
                    };
                    let pe = match Pe::parse(&bytes) {
                        Ok(p) => p,
                        Err(e) => {
                            eprintln!("{path}: {e}");
                            continue;
                        }
                    };
                    if pe.managed {
                        eprintln!("{path}: pure .NET (IL only), skipped");
                        continue;
                    }
                    let t = std::time::Instant::now();
                    let opts = opts_for(&pe, avx);
                    let st = census(&pe, opts);
                    eprintln!(
                        "{group}/{name}: {} insts, {:.1} s",
                        st.insts,
                        t.elapsed().as_secs_f64()
                    );
                    done.lock().unwrap().push((
                        k,
                        Module {
                            group: group.clone(),
                            name,
                            path,
                            opts,
                            st,
                        },
                    ));
                }
            });
        }
    });
    let mut mods = done.into_inner().unwrap();
    mods.sort_by_key(|m| m.0);
    let mods: Vec<Module> = mods.into_iter().map(|m| m.1).collect();
    if raw_out {
        print!("{}", raw(&mods));
    } else {
        print!("{}", report(&mods, top));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A minimal one-section (`.text` at RVA 0x1000, entry 0x1000) PE.
    fn image(is64: bool, code: &[u8]) -> Vec<u8> {
        let put = |b: &mut Vec<u8>, o: usize, v: &[u8]| b[o..o + v.len()].copy_from_slice(v);
        let mut b = vec![0u8; 0x200 + code.len()];
        put(&mut b, 0, b"MZ");
        put(&mut b, 0x3c, &0x40u32.to_le_bytes());
        put(&mut b, 0x40, b"PE\0\0");
        let machine: u16 = if is64 { 0x8664 } else { 0x014c };
        let opt_size: u16 = if is64 { 0xf0 } else { 0xe0 };
        put(&mut b, 0x44, &machine.to_le_bytes());
        put(&mut b, 0x46, &1u16.to_le_bytes());
        put(&mut b, 0x54, &opt_size.to_le_bytes());
        let opt = 0x58;
        put(
            &mut b,
            opt,
            &(if is64 { 0x20bu16 } else { 0x10b }).to_le_bytes(),
        );
        put(&mut b, opt + 16, &0x1000u32.to_le_bytes());
        if is64 {
            put(&mut b, opt + 24, &0x1_4000_0000u64.to_le_bytes());
        } else {
            put(&mut b, opt + 28, &0x40_0000u32.to_le_bytes());
        }
        let sec = opt + opt_size as usize;
        put(&mut b, sec, b".text\0\0\0");
        put(&mut b, sec + 8, &(code.len() as u32).to_le_bytes());
        put(&mut b, sec + 12, &0x1000u32.to_le_bytes());
        put(&mut b, sec + 16, &(code.len() as u32).to_le_bytes());
        put(&mut b, sec + 20, &0x200u32.to_le_bytes());
        put(&mut b, sec + 36, &0x6000_0020u32.to_le_bytes());
        put(&mut b, 0x200, code);
        b
    }

    fn run(is64: bool, code: &[u8], avx: Option<bool>) -> (Opts, Stats) {
        let pe = Pe::parse(&image(is64, code)).expect("parse");
        let o = opts_for(&pe, avx);
        let st = census(&pe, o);
        (o, st)
    }

    fn decode(bits: u32, code: &[u8]) -> Instruction {
        Decoder::new(bits, code, DecoderOptions::NONE).decode()
    }

    #[test]
    fn parses_pe64_and_pe32() {
        let p64 = Pe::parse(&image(true, &[0xc3])).unwrap();
        assert!(p64.is64);
        assert_eq!((p64.image_base, p64.entry), (0x1_4000_0000, 0x1000));
        let p32 = Pe::parse(&image(false, &[0xc3])).unwrap();
        assert!(!p32.is64);
        assert_eq!((p32.image_base, p32.entry), (0x40_0000, 0x1000));
        assert!(p32.functions.is_empty());
    }

    #[test]
    fn rejects_other_machines() {
        let mut b = image(false, &[0xc3]);
        b[0x44..0x46].copy_from_slice(&0xaa64u16.to_le_bytes());
        assert!(Pe::parse(&b).is_err());
        b[0x44..0x46].copy_from_slice(&0x01c4u16.to_le_bytes());
        assert!(Pe::parse(&b).is_err());
    }

    #[test]
    fn mode_follows_machine_type() {
        // 0x40 is `inc eax` in 32-bit code and a REX prefix in 64-bit code.
        let code = [0x40, 0xc3];
        let (o32, s32) = run(false, &code, None);
        assert!(o32.x86);
        assert_eq!(s32.insts, 2);
        let (o64, s64) = run(true, &code, None);
        assert!(!o64.x86);
        assert_eq!(s64.insts, 1);
        assert!(s32.unhandled.is_empty() && s64.unhandled.is_empty());
    }

    #[test]
    fn avx_defaults_follow_production() {
        let pe64 = Pe::parse(&image(true, &[0xc3])).unwrap();
        let pe32 = Pe::parse(&image(false, &[0xc3])).unwrap();
        assert!(
            opts_for(&pe64, None).avx,
            "ARM64EC DLL: ARMOR_AVX defaults on"
        );
        assert!(!opts_for(&pe32, None).avx, "WoW64 CPU hides AVX");
        for pe in [&pe64, &pe32] {
            assert!(opts_for(pe, Some(true)).avx);
            assert!(!opts_for(pe, Some(false)).avx);
        }
    }

    #[test]
    fn avx_flag_controls_vex_verdicts() {
        // vzeroupper; vpshufb xmm0, xmm1, xmm2; ret
        let code = [0xc5, 0xf8, 0x77, 0xc4, 0xe2, 0x71, 0x00, 0xc2, 0xc3];
        let (_, on) = run(true, &code, Some(true));
        assert_eq!(on.insts, 3);
        assert!(on.unhandled.is_empty(), "{:?}", on.unhandled);
        assert!(on.features.keys().any(|f| f.contains("VEX")));
        let (_, off) = run(true, &code, Some(false));
        assert!(off.unhandled.is_empty(), "{:?}", off.unhandled);
        assert_eq!(off.gated.values().sum::<u64>(), 2);
        assert!(off.gated.keys().all(|(_, why)| why == AVX));
        // Production default for PE64 is AVX on.
        let (_, dflt) = run(true, &code, None);
        assert!(dflt.unhandled.is_empty());
    }

    #[test]
    fn pe32_avx_hidden_by_default_translated_with_flag() {
        let code = [0xc5, 0xf8, 0x77, 0xc3]; // vzeroupper; ret
        let (o, st) = run(false, &code, None);
        assert!(o.x86 && !o.avx);
        assert!(st.unhandled.is_empty());
        assert_eq!(st.gated.values().sum::<u64>(), 1);
        let (o, st) = run(false, &code, Some(true));
        assert!(o.x86 && o.avx);
        assert!(
            st.unhandled.is_empty() && st.gated.is_empty(),
            "{:?}",
            st.gated
        );
    }

    #[test]
    fn unadvertised_cpuid_features_are_gated_not_unhandled() {
        // aesenc xmm0, xmm1; ret: AES-NI is never advertised, so games take a fallback.
        let code = [0x66, 0x0f, 0x38, 0xdc, 0xc1, 0xc3];
        for is64 in [true, false] {
            let (_, st) = run(is64, &code, None);
            assert!(st.unhandled.is_empty(), "{:?}", st.unhandled);
            assert_eq!(st.gated.values().sum::<u64>(), 1, "is64={is64}");
        }
        let i = decode(64, &[0x66, 0x0f, 0x38, 0xdc, 0xc1]);
        assert!(is_gated(&i, true) && is_gated(&i, false));
        // popcnt (advertised) and vpshufb (AVX2: only with avx).
        assert!(!is_gated(&decode(64, &[0xf3, 0x0f, 0xb8, 0xc1]), false));
        let v = decode(64, &[0xc4, 0xe2, 0x71, 0x00, 0xc2]);
        assert!(is_gated(&v, false) && !is_gated(&v, true));
    }

    #[test]
    fn system_instructions_are_separated() {
        for (bits, code) in [
            (32, &[0xfa][..]),               // cli
            (32, &[0xfb]),                   // sti
            (32, &[0xec]),                   // in al, dx
            (32, &[0xee]),                   // out dx, al
            (64, &[0x0f, 0x32]),             // rdmsr
            (64, &[0x0f, 0x30]),             // wrmsr
            (64, &[0x0f, 0x20, 0xc0]),       // mov rax, cr0
            (64, &[0x0f, 0x01, 0x08]),       // sidt [rax]
            (32, &[0xcf]),                   // iretd
            (32, &[0xcb]),                   // retf
            (32, &[0xea, 0, 0, 0, 0, 8, 0]), // jmp far 0x8:0
        ] {
            let i = decode(bits, code);
            assert!(!i.is_invalid(), "{code:02x?}");
            assert!(is_system(&i), "{:?} should be system", i.mnemonic());
        }
        for (bits, code) in [
            (32, &[0xc3][..]),               // ret
            (64, &[0x0f, 0x01, 0xd0]),       // xgetbv
            (64, &[0x66, 0x0f, 0x7c, 0xc1]), // haddpd
            (32, &[0xe8, 0, 0, 0, 0]),       // call near
            (32, &[0xff, 0xe0]),             // jmp eax
            (64, &[0x0f, 0x31]),             // rdtsc
        ] {
            let i = decode(bits, code);
            assert!(!is_system(&i), "{:?} is user-mode", i.mnemonic());
        }
    }

    #[test]
    fn system_rejects_do_not_count_as_user_unhandled() {
        // Whatever Armor says about `in`/`out`, they never land in `unhandled`.
        let (_, st) = run(false, &[0xec, 0xee, 0xc3], None);
        assert!(st.unhandled.is_empty(), "{:?}", st.unhandled);
        assert_eq!(st.insts, 3);
    }

    #[test]
    fn pe32_prologue_scan_finds_unreferenced_functions() {
        // Entry is just `ret`; the 4-instruction function at 0x1010 is never called.
        let mut code = vec![0xc3];
        code.resize(0x10, 0xcc);
        code.extend([0x55, 0x8b, 0xec, 0x5d, 0xc3]);
        let (_, st) = run(false, &code, None);
        assert_eq!(st.insts, 1 + 4);
    }

    #[test]
    fn pe32_jump_table_targets_are_followed() {
        // 0x1000: jmp dword [eax*4 + 0x401100]; targets at 0x1020 / 0x1030 are `ret`s.
        let mut code = vec![0xcc; 0x108];
        code[..7].copy_from_slice(&[0xff, 0x24, 0x85, 0x00, 0x11, 0x40, 0x00]);
        code[0x20] = 0xc3;
        code[0x30] = 0xc3;
        code[0x100..0x104].copy_from_slice(&0x40_1020u32.to_le_bytes());
        code[0x104..0x108].copy_from_slice(&0x40_1030u32.to_le_bytes());
        let (_, st) = run(false, &code, None);
        assert_eq!(st.insts, 3);
    }

    #[test]
    fn raw_output_has_one_module_line() {
        let pe = Pe::parse(&image(false, &[0xc3])).unwrap();
        let opts = opts_for(&pe, None);
        let st = census(&pe, opts);
        let m = Module {
            group: "g".into(),
            name: "a.exe".into(),
            path: "/x/a.exe".into(),
            opts,
            st,
        };
        let out = raw(&[m]);
        assert_eq!(
            out.lines().next(),
            Some("M\tg\t/x/a.exe\tx86\tnoavx\t1\t0\t0\t0")
        );
    }
}
