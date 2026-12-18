//! Translate the loops of a 32-bit PE function under the WoW64 options and
//! print what the code costs.
//!
//! `cargo run -p armor-codegen --example i386probe -- tb.exe 0x4117b0 [0x...] [--dis] [--strict] [--baseline] [--gb] [--x87] [--top N] [--ras]`
//! (a PE32+ image translates as `Mode::X64`)
//! translates one region per address; `--fn START END` adds every
//! backward-branch target in `[START, END)` (the loop heads).
use armor_core::policy::Policy;
use armor_core::{Features, Mode, Options};
use iced_x86::{Decoder, DecoderOptions, FlowControl};
use std::collections::BTreeSet;

struct Pe {
    image: Vec<u8>,
    base: u64,
    bits: u32,
}

fn u16_at(b: &[u8], o: usize) -> usize {
    u16::from_le_bytes([b[o], b[o + 1]]) as usize
}

fn u32_at(b: &[u8], o: usize) -> u32 {
    u32::from_le_bytes(b[o..o + 4].try_into().unwrap())
}

/// Map the PE's sections at their RVAs (enough for code reads).
fn load(path: &str) -> Pe {
    let f = std::fs::read(path).expect("read PE");
    let pe = u32_at(&f, 0x3c) as usize;
    let nsec = u16_at(&f, pe + 6);
    let opt = pe + 24;
    let pe64 = u16_at(&f, opt) == 0x20b;
    let base = if pe64 {
        u64::from_le_bytes(f[opt + 24..opt + 32].try_into().unwrap())
    } else {
        u64::from(u32_at(&f, opt + 28))
    };
    let size = u32_at(&f, opt + 56) as usize;
    let mut image = vec![0u8; size];
    let sec = opt + u16_at(&f, pe + 20);
    for k in 0..nsec {
        let s = sec + 40 * k;
        let rva = u32_at(&f, s + 12) as usize;
        let raw_len = u32_at(&f, s + 16) as usize;
        let raw = u32_at(&f, s + 20) as usize;
        let n = raw_len.min(size.saturating_sub(rva)).min(f.len() - raw);
        image[rva..rva + n].copy_from_slice(&f[raw..raw + n]);
    }
    Pe {
        image,
        base,
        bits: if pe64 { 64 } else { 32 },
    }
}

impl Pe {
    fn at(&self, va: u64) -> &[u8] {
        &self.image[(va - self.base) as usize..]
    }
}

fn loop_heads(pe: &Pe, start: u64, end: u64) -> BTreeSet<u64> {
    let code = &pe.at(start)[..(end - start) as usize];
    let mut heads = BTreeSet::new();
    for i in Decoder::with_ip(pe.bits, code, start, DecoderOptions::NONE) {
        if matches!(
            i.flow_control(),
            FlowControl::ConditionalBranch | FlowControl::UnconditionalBranch
        ) && i.near_branch_target() <= i.ip()
            && i.near_branch_target() >= start
        {
            heads.insert(i.near_branch_target());
        }
    }
    heads
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    // `--raw BASE`: the file is bare 32-bit code mapped at BASE (no PE).
    let pe = match args.iter().position(|a| a == "--raw") {
        Some(k) => Pe {
            image: std::fs::read(&args[0]).expect("read code"),
            base: u64::from_str_radix(args[k + 1].trim_start_matches("0x"), 16).expect("hex base"),
            bits: 32,
        },
        None => load(&args[0]),
    };
    let dis = args.iter().any(|a| a == "--dis");
    let strict = args.iter().any(|a| a == "--strict");
    let baseline = args.iter().any(|a| a == "--baseline");
    // `--x87`: a second table with x87 attribution and `FPCR`/`FPSR` traffic.
    let x87 = args.iter().any(|a| a == "--x87");
    let mut x87_rows = Vec::new();
    let hex = |s: &str| u64::from_str_radix(s.trim_start_matches("0x"), 16).expect("hex address");
    let mut pcs = BTreeSet::new();
    let mut k = 1;
    while k < args.len() {
        match args[k].as_str() {
            "--fn" => {
                pcs.extend(loop_heads(&pe, hex(&args[k + 1]), hex(&args[k + 2])));
                k += 3;
            }
            // `--fnauto START`: the function ends at the first `int3` pair after it.
            "--fnauto" => {
                let start = hex(&args[k + 1]);
                let code = pe.at(start);
                let len = (0..code.len().saturating_sub(1))
                    .find(|&o| code[o] == 0xcc && code[o + 1] == 0xcc)
                    .unwrap_or(0x1000) as u64;
                pcs.insert(start);
                pcs.extend(loop_heads(&pe, start, start + len));
                k += 2;
            }
            "--raw" | "--max" | "--top" => k += 2,
            a if a.starts_with("--") => k += 1,
            a => {
                pcs.insert(hex(a));
                k += 1;
            }
        }
    }
    let is32 = pe.bits == 32;
    let x86_mode = is32;
    // `--gb`: the macOS harness's guest base (0x90_0000_0000) instead of WoW64's 0.
    let gb = args.iter().any(|a| a == "--gb");
    let opts = Options {
        mode: if is32 { Mode::X86 } else { Mode::X64 },
        guest_base: if is32 && gb { 0x90_0000_0000 } else { 0 },
        policy: if strict {
            Policy::Strict
        } else {
            Policy::Proven
        },
        fuel_poll: false,
        in_region_loops: true,
        indirect_ic: true,
        inline_l1_indirect: true,
        // `--ras`: inline return stack (`Options::inline_ras`).
        inline_ras: args.iter().any(|a| a == "--ras"),
        features: if baseline {
            Features::BASELINE
        } else {
            Features::MODERN
        },
        // `--vtso0`: `FEX_VECTORTSOENABLED=0` (the live WoW64 A/B setting).
        relax_vector_tso: !strict && args.iter().any(|a| a == "--vtso0"),
        // `--max N`: region cap (default 64).
        max_insts: args
            .iter()
            .position(|a| a == "--max")
            .map_or(64, |k| args[k + 1].parse().expect("--max N")),
        // `--top N`: the x87 `TOP` regions are entered with (as the runtime
        // compiles them: slots pinned in `d8..d15`); default dynamic.
        x87_top: args
            .iter()
            .position(|a| a == "--top")
            .map(|k| args[k + 1].parse().expect("--top N")),
        ..Options::default()
    };
    println!(
        "| pc | guest | host | host/guest | loop | spills | dmb | acq/rel | uxtw/mov w | align | exits |"
    );
    println!("|---|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|");
    for pc in pcs {
        // `--ir`: the optimised IR the backend sees (frontend + opt, no policy).
        if args.iter().any(|a| a == "--ir") {
            let cfg = armor_core::frontend::Cfg {
                x86: x86_mode,
                guest_base: opts.guest_base,
                ..armor_core::frontend::Cfg::default()
            };
            if let Ok(mut f) = armor_core::frontend::build_cfg(pe.at(pc), pc, opts.max_insts, cfg) {
                armor_core::opt::run(&mut f);
                println!("{f}");
            }
        }
        let c = match armor_core::translate(pe.at(pc), pc, &opts) {
            Ok(c) => c,
            Err(e) => {
                println!("| {pc:#x} | error: {e:?} |");
                continue;
            }
        };
        let words: Vec<u32> = c
            .code
            .chunks(4)
            .map(|w| u32::from_le_bytes([w[0], w[1], w[2], w[3]]))
            .collect();
        let text = armor_codegen::disassemble(&words).unwrap_or_default();
        let count = |f: &dyn Fn(&str) -> bool| text.iter().filter(|t| f(t)).count();
        // A backward in-region branch: the loop stayed in the region.
        let looped = text.iter().any(|t| {
            let t = t.trim_start();
            (t.starts_with("b") || t.starts_with("cb") || t.starts_with("tb")) && t.contains("#-")
        });
        let dmb = count(&|t| t.contains("dmb"));
        let ordered = count(&|t| {
            let m = t.split_whitespace().next().unwrap_or("");
            m.starts_with("ldar")
                || m.starts_with("ldapr")
                || m.starts_with("ldapur")
                || m.starts_with("stlr")
                || m.starts_with("stlur")
        });
        let wrap = count(&|t| {
            t.contains("uxtw") || {
                let mut w = t.split_whitespace();
                w.next() == Some("mov")
                    && w.next().is_some_and(|d| d.starts_with('w'))
                    && w.next().is_some_and(|s| s.starts_with('w'))
            }
        });
        let align = count(&|t| t.contains("tst") && t.contains("#0xf"));
        let host = words.len();
        println!(
            "| {pc:#x} | {} | {host} | {:.2} | {} | {} | {dmb} | {ordered} | {wrap} | {align} | {} |",
            c.guest_insts,
            host as f64 / c.guest_insts.max(1) as f64,
            if looped { "✅" } else { "❌" },
            c.spills,
            c.exits.len(),
        );
        if x87 {
            // Host instructions per guest instruction (`pcs` ranges; the last one
            // runs to the end, stubs included), split x87 (`f*` mnemonics) / other.
            let fpu = |t: &str| {
                let t = t.trim_start();
                (t.starts_with("mrs") || t.starts_with("msr"))
                    && (t.contains("FPCR") || t.contains("FPSR"))
            };
            // Main body = up to the first fault stub (collected stubs follow it).
            let main_end = c
                .faults
                .iter()
                .map(|&(_, s)| s as usize / 4)
                .min()
                .unwrap_or(host);
            let mut fam = [(0usize, 0usize, 0usize); 2];
            for (k, &(o, g)) in c.pcs.iter().enumerate() {
                let next = c.pcs.get(k + 1).map_or(host, |n| n.0 as usize / 4);
                let n = next.min(main_end).saturating_sub(o as usize / 4);
                // `lego-i386-analysis.md`'s metric: the last guest instruction keeps the stubs.
                let all = next.saturating_sub(o as usize / 4);
                let is_x87 = Decoder::with_ip(pe.bits, pe.at(g), g, DecoderOptions::NONE)
                    .iter()
                    .next()
                    .is_some_and(|i| format!("{:?}", i.mnemonic()).starts_with('F'));
                let e = &mut fam[usize::from(!is_x87)];
                e.0 += 1;
                e.1 += n;
                e.2 += all;
            }
            x87_rows.push(format!(
                "| {pc:#x} | {} | {host} | {main_end} | {} / {} | {} | {} | {:.1} | {} | {} | {} |",
                c.guest_insts,
                text[..main_end].iter().filter(|t| fpu(t)).count(),
                text.iter().filter(|t| fpu(t)).count(),
                fam[0].0,
                fam[0].1,
                fam[0].1 as f64 / fam[0].0.max(1) as f64,
                fam[1].0,
                fam[1].1,
                fam[0].2,
            ));
        }
        if dis {
            let mut guest = c.pcs.iter().peekable();
            for (n, t) in text.iter().enumerate() {
                let off = 4 * n as u32;
                while let Some(&&(o, g)) = guest.peek() {
                    if o > off {
                        break;
                    }
                    let mut s = String::new();
                    let mut f = iced_x86::IntelFormatter::new();
                    if let Some(i) = Decoder::with_ip(pe.bits, pe.at(g), g, DecoderOptions::NONE)
                        .iter()
                        .next()
                    {
                        use iced_x86::Formatter;
                        f.format(&i, &mut s);
                    }
                    println!("            ; {g:#x}: {s}");
                    guest.next();
                }
                println!("    {off:5x}: {t}");
            }
        }
    }
    if x87 {
        println!();
        println!(
            "| pc | guest | host | main | mrs+msr FP (main / all) | x87 guest | x87 main host | x87 host/guest | other guest | other main host | x87 host incl. stubs |"
        );
        println!("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|");
        for r in x87_rows {
            println!("{r}");
        }
    }
}
