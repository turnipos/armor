//! Real-PE census and lazy-startup benchmark for the `.pdata` escape analysis.
//!
//! ```sh
//! cargo run --release -p armor-pdata --example census -- [--fn 0xVA] [--lazy [N]] FILE...
//! ```
//!
//! Prints one Markdown row per module (functions analysed cleanly, stack
//! instructions proven private, analysis time) and audits every proven
//! instruction (plain, non-atomic, non-branch, no FS/GS, no RIP-relative).
//! With `--lazy [N]` (default 1000), benchmarks cold [`LazyModule`] index build,
//! cold lazy queries for `N` deterministic random functions (slice + reader),
//! and warm cache-hit latency, verifying exact parity with eager analysis.

use armor_pdata::{
    Config, Image, LazyModule, ModuleReport, Status, analyze_function, analyze_image, image_base,
    map_file, to_ranges,
};
use iced_x86::{Decoder, DecoderOptions, FlowControl, Mnemonic, OpKind, Register};
use std::time::Instant;

fn audit(img: &Image<'_>, m: &ModuleReport) -> usize {
    let mut n = 0;
    for r in m.frame_ranges.iter().chain(&m.frame_derived_ranges) {
        let lo = (r.start - img.base) as usize;
        let hi = (r.end - img.base) as usize;
        for i in Decoder::with_ip(64, &img.bytes[lo..hi], r.start, DecoderOptions::NONE) {
            let mem = (0..i.op_count()).any(|k| i.op_kind(k) == OpKind::Memory)
                || matches!(
                    i.mnemonic(),
                    Mnemonic::Push
                        | Mnemonic::Pop
                        | Mnemonic::Pushfq
                        | Mnemonic::Popfq
                        | Mnemonic::Leave
                );
            assert!(!i.is_invalid(), "{:#x}: invalid", i.ip());
            assert_eq!(
                i.flow_control(),
                FlowControl::Next,
                "{:#x}: {:?}",
                i.ip(),
                i.code()
            );
            assert!(
                !i.has_lock_prefix() && !i.is_string_instruction(),
                "{:#x}",
                i.ip()
            );
            assert!(mem, "{:#x}: {:?} has no memory access", i.ip(), i.code());
            if (0..i.op_count()).any(|k| i.op_kind(k) == OpKind::Memory) {
                assert!(!i.is_ip_rel_memory_operand(), "{:#x}: rip-relative", i.ip());
                assert!(
                    !matches!(i.memory_segment(), Register::FS | Register::GS),
                    "{:#x}: fs/gs",
                    i.ip()
                );
                assert!(i.memory_base() != Register::None, "{:#x}: absolute", i.ip());
            }
            n += 1;
        }
    }
    n
}

fn bench_lazy(name: &str, base: u64, bytes: &[u8], img: &Image<'_>, cfg: &Config, count: usize) {
    let n = img.funcs.len().min(count);
    if n == 0 {
        return;
    }
    // Deterministic LCG sample of `n` distinct functions (mix of entry and mid-fn PCs).
    let mut picks = Vec::with_capacity(n);
    let mut seen = std::collections::HashSet::with_capacity(n);
    let mut rng = 0x9e37_79b9_7f4a_7c15u64;
    while picks.len() < n {
        rng = rng
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        let idx = ((rng >> 16) as usize) % img.funcs.len();
        if seen.insert(idx) {
            let f = &img.funcs[idx];
            let span = (f.end - f.begin).max(1);
            let off = ((rng >> 48) as u32) % span;
            picks.push((idx, base + (f.begin + off) as u64));
        }
    }

    // 1. Cold LazyModule::from_bytes index build.
    let t_idx = Instant::now();
    let mut lazy = LazyModule::from_bytes(base, bytes, *cfg).expect("LazyModule::from_bytes");
    let idx_ms = t_idx.elapsed().as_secs_f64() * 1e3;

    // 2. Cold lazy lookup of `n` random functions (slice fast path).
    let t_cold = Instant::now();
    for &(_, pc) in &picks {
        let _ = std::hint::black_box(lazy.analyze_pc_slice(pc, bytes));
    }
    let cold_ms = t_cold.elapsed().as_secs_f64() * 1e3;

    // 3. Warm cache-hit latency (10 rounds over the same `n` functions).
    let rounds = 10usize;
    let t_warm = Instant::now();
    for _ in 0..rounds {
        for &(_, pc) in &picks {
            let _ = std::hint::black_box(lazy.analyze_pc_slice(pc, bytes));
        }
    }
    let warm_ns = t_warm.elapsed().as_secs_f64() * 1e9 / (n * rounds) as f64;

    // 4. Cold lazy lookup via `read_mem` callback + exact parity check vs eager!
    let read_mem = |addr: u64, dst: &mut [u8]| {
        let Some(off) = addr.checked_sub(base).map(|o| o as usize) else {
            return false;
        };
        let Some(src) = bytes.get(off..off + dst.len()) else {
            return false;
        };
        dst.copy_from_slice(src);
        true
    };
    let t_ridx = Instant::now();
    let mut lazy_r = LazyModule::from_reader(base, read_mem, *cfg).expect("from_reader");
    let ridx_ms = t_ridx.elapsed().as_secs_f64() * 1e3;
    let t_rcold = Instant::now();
    for &(_, pc) in &picks {
        let _ = std::hint::black_box(lazy_r.analyze_pc(pc, read_mem));
    }
    let rcold_ms = t_rcold.elapsed().as_secs_f64() * 1e3;

    // Verify exact parity with eager `analyze_function` for all `n` sampled functions!
    for &(idx, pc) in &picks {
        let f = &img.funcs[idx];
        let eager = analyze_function(img, f, cfg);
        let hs = lazy.get_cached(pc).expect("slice cached");
        let hr = lazy_r.get_cached(pc).expect("reader cached");
        assert_eq!(hs, hr, "{name} {pc:#x}: slice vs reader mismatch");
        assert_eq!(hs.status, eager.status, "{name} {pc:#x}: status mismatch");
        assert_eq!(
            hs.frame_ranges,
            to_ranges(&eager.exact),
            "{name} {pc:#x}: exact ranges mismatch"
        );
        assert_eq!(
            hs.frame_derived_ranges,
            to_ranges(&eager.derived),
            "{name} {pc:#x}: derived ranges mismatch"
        );
    }

    println!(
        "| {name} | {} | {:.3} ms | {:.2} ms ({:.1} µs/fn) | {:.3} ms | {:.2} ms ({:.1} µs/fn) | {:.1} ns | {n}/{n} exact |",
        lazy.index().pdata_count,
        idx_ms,
        cold_ms,
        cold_ms * 1e3 / n as f64,
        ridx_ms,
        rcold_ms,
        rcold_ms * 1e3 / n as f64,
        warm_ns,
    );
}

/// `CENSUS_COMPARE=1`: whole-frame vs flow-sensitive vs + save slots, per
/// function; asserts each model's proofs contain the previous one's.
fn compare(path: &str, img: &Image<'_>) {
    let models = [
        ("whole-frame", Config::WHOLE_FRAME),
        (
            "flow-sensitive",
            Config {
                save_slots: false,
                ..Config::default()
            },
        ),
        ("+ save slots", Config::default()),
    ];
    // (fns with proofs, escaped fns with proofs, exact, derived, escaped-fn proofs)
    let mut sums = [(0usize, 0usize, 0u64, 0u64, 0u64); 3];
    let mut frame_insts = 0u64;
    for f in &img.funcs {
        let rs: Vec<_> = models
            .iter()
            .map(|(_, c)| analyze_function(img, f, c))
            .collect();
        frame_insts += rs[0].frame_insts as u64;
        for w in rs.windows(2) {
            for e in w[0].exact.iter().chain(&w[0].derived) {
                assert!(
                    w[1].exact.contains(e) || w[1].derived.contains(e),
                    "{path} fn {:#x}: proof {:#x} lost",
                    img.base + f.begin as u64,
                    e.0
                );
            }
        }
        for (k, r) in rs.iter().enumerate() {
            let n = (r.exact.len() + r.derived.len()) as u64;
            let esc = matches!(r.status, Status::Escaped(_));
            sums[k].0 += usize::from(n > 0);
            sums[k].1 += usize::from(n > 0 && esc);
            sums[k].2 += r.exact.len() as u64;
            sums[k].3 += r.derived.len() as u64;
            sums[k].4 += if esc { n } else { 0 };
        }
    }
    let name = std::path::Path::new(path)
        .file_name()
        .map_or(path.to_string(), |s| s.to_string_lossy().into_owned());
    println!(
        "| {name} model | fns with proofs | escaped fns with proofs | proven exact | proven derived | in escaped fns | % of frame insts |"
    );
    println!("|---|---:|---:|---:|---:|---:|---:|");
    for (k, (label, _)) in models.iter().enumerate() {
        let (a, b, c, d, e) = sums[k];
        println!(
            "| {label} | {a} | {b} | {c} | {d} | {e} | {:.1} % |",
            100.0 * (c + d) as f64 / frame_insts.max(1) as f64
        );
    }
}

fn main() {
    let mut args: Vec<String> = std::env::args().skip(1).collect();
    let mut dump: Option<u64> = None;
    let mut lazy_n: Option<usize> = None;
    while let Some(first) = args.first().map(|s| s.as_str()) {
        match first {
            "--fn" => {
                dump = u64::from_str_radix(args[1].trim_start_matches("0x"), 16).ok();
                args.drain(..2);
            }
            "--lazy" => {
                if args.get(1).and_then(|s| s.parse::<usize>().ok()).is_some() {
                    lazy_n = args[1].parse::<usize>().ok();
                    args.drain(..2);
                } else {
                    lazy_n = Some(1000);
                    args.drain(..1);
                }
            }
            _ => break,
        }
    }
    if let Some(n) = lazy_n {
        println!(
            "| Module | .pdata | Index build (slice) | {n} cold fns (slice) | Index build (reader) | {n} cold fns (reader) | Warm hit | Parity |"
        );
        println!("|---|---:|---:|---:|---:|---:|---:|---:|");
        let cfg = Config::default();
        for path in &args {
            let Ok(file) = std::fs::read(path) else {
                eprintln!("{path}: unreadable");
                continue;
            };
            let (Some(base), Some(bytes)) = (image_base(&file), map_file(&file)) else {
                eprintln!("{path}: not PE32+");
                continue;
            };
            let Some(img) = Image::parse(base, &bytes) else {
                eprintln!("{path}: parse failed");
                continue;
            };
            let name = std::path::Path::new(path)
                .file_name()
                .map_or(path.clone(), |s| s.to_string_lossy().into_owned());
            bench_lazy(&name, base, &bytes, &img, &cfg, n);
        }
        return;
    }
    println!(
        "| Module | .pdata | Functions | Clean (private) | Escaped | Bailed | Stack insts | Proven exact | Proven derived | % proven (exact / all) | µs/fn | ms/module |"
    );
    println!("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|");
    for path in &args {
        let Ok(file) = std::fs::read(path) else {
            eprintln!("{path}: unreadable");
            continue;
        };
        let (Some(base), Some(bytes)) = (image_base(&file), map_file(&file)) else {
            eprintln!("{path}: not PE32+");
            continue;
        };
        let Some(img) = Image::parse(base, &bytes) else {
            eprintln!("{path}: parse failed");
            continue;
        };
        let cfg = Config::default();
        if std::env::var("CENSUS_COMPARE").is_ok() {
            compare(path, &img);
        }
        let t0 = Instant::now();
        let m = analyze_image(&img, &cfg);
        let dt = t0.elapsed();
        let audited = audit(&img, &m);
        assert_eq!(
            audited as u64,
            m.exact_insts + m.derived_insts,
            "{path}: audit count"
        );
        let name = std::path::Path::new(path)
            .file_name()
            .map_or(path.clone(), |s| s.to_string_lossy().into_owned());
        let pct = |x: u64| 100.0 * x as f64 / m.frame_insts.max(1) as f64;
        let escaped: usize = m.escaped.values().sum();
        let bailed: usize = m.bailed.values().sum();
        println!(
            "| {name} | {} | {} | {} ({:.1} %) | {escaped} | {bailed} | {} | {} | {} | {:.1} % / {:.1} % | {:.1} | {:.1} |",
            m.pdata_entries,
            m.funcs,
            m.private,
            100.0 * m.private as f64 / m.funcs.max(1) as f64,
            m.frame_insts,
            m.exact_insts,
            m.derived_insts,
            pct(m.exact_insts),
            pct(m.exact_insts + m.derived_insts),
            dt.as_secs_f64() * 1e6 / m.funcs.max(1) as f64,
            dt.as_secs_f64() * 1e3,
        );
        eprintln!(
            "{name}: insts {} escaped {:?} bailed {:?} ranges {}+{}",
            m.insts,
            m.escaped,
            m.bailed,
            m.frame_ranges.len(),
            m.frame_derived_ranges.len()
        );
        if let Ok(want) = std::env::var("CENSUS_LIST") {
            let mut shown = 0;
            for f in &img.funcs {
                let r = analyze_function(&img, f, &cfg);
                if format!("{:?}", r.status).contains(&want) && shown < 8 {
                    eprintln!(
                        "  {want}: {:#x}..{:#x}",
                        base + f.begin as u64,
                        base + f.end as u64
                    );
                    shown += 1;
                }
            }
        }
        if let Some(va) = dump
            && let Some(f) = img.function_at(va)
        {
            let t = Instant::now();
            let r = analyze_function(&img, f, &cfg);
            let us = t.elapsed().as_secs_f64() * 1e6;
            eprintln!(
                "fn {:#x}..{:#x}: {:?} insts {} stack {} frame {} exact {} derived {} frame_lo {:#x} ({us:.1} µs)",
                base + f.begin as u64,
                base + f.end as u64,
                r.status,
                r.insts,
                r.stack_insts,
                r.frame_insts,
                r.exact.len(),
                r.derived.len(),
                -r.frame_lo
            );
            if r.status == Status::Private {
                let pcs: Vec<String> = r.derived.iter().map(|e| format!("{:#x}", e.0)).collect();
                eprintln!("  derived: {}", pcs.join(" "));
            }
        }
    }
}
