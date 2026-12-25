//! i386 analyzer tests: synthetic PE32 images (positive + negative controls)
//! and an `#[ignore]` census of the real transbench `win-i686/tb.exe`.

extern crate std;

use super::*;
use std::format;
use std::println;
use std::string::String;
use std::vec::Vec;

/// Map a PE32 file's sections at their RVAs.
fn map_file(f: &[u8]) -> Option<(u64, Vec<u8>)> {
    let pe = rd32(f, 0x3c)? as usize;
    let nsec = rd16(f, pe + 6)? as usize;
    let opt = pe + 24;
    let base = rd32(f, opt + 28)? as u64;
    let size = rd32(f, opt + 56)? as usize;
    let hdr = rd32(f, opt + 60)? as usize;
    let mut img = vec![0u8; size];
    img[..hdr.min(f.len())].copy_from_slice(&f[..hdr.min(f.len())]);
    let sec = opt + rd16(f, pe + 20)? as usize;
    for k in 0..nsec {
        let s = sec + 40 * k;
        let va = rd32(f, s + 12)? as usize;
        let raw_len = rd32(f, s + 16)? as usize;
        let raw = rd32(f, s + 20)? as usize;
        let n = raw_len
            .min(size.saturating_sub(va))
            .min(f.len().saturating_sub(raw));
        img[va..va + n].copy_from_slice(&f[raw..raw + n]);
    }
    Some((base, img))
}

/// The transbench win-i686 `tb.exe`: `TB_I686`, else `$ARMOR_TB_DIR/win-i686/tb.exe`.
fn tb() -> String {
    std::env::var("TB_I686").unwrap_or_else(|_| {
        let dir = std::env::var("ARMOR_TB_DIR")
            .expect("set TB_I686 or ARMOR_TB_DIR (transbench bin dir)");
        format!("{dir}/win-i686/tb.exe")
    })
}

/// A game binary under `$ARMOR_GAME_CACHE` (a missing root reads as a missing file).
fn game(rel: &str) -> String {
    let root = std::env::var("ARMOR_GAME_CACHE").unwrap_or_default();
    format!("{root}/{rel}")
}

#[test]
#[ignore = "needs the transbench win-i686 tb.exe"]
fn census_tb_exe() {
    let path = tb();
    let f = std::fs::read(&path).expect("read tb.exe");
    let (base, img) = map_file(&f).unwrap();
    let t0 = std::time::Instant::now();
    let ix = Index::parse(base, &img).expect("index");
    println!(
        "index: {:?} roots={} ext={} rel32={} eh={} relocs={} slots={:?}",
        t0.elapsed(),
        ix.roots.len(),
        ix.ext.len(),
        ix.rel32.len(),
        ix.eh.len(),
        ix.relocs,
        ix.slots
    );
    let cfg = Config {
        derived: true,
        temporal: true,
        save_slots: true,
        max_insts: 8192,
    };
    let syms: &[(&str, u32)] = &[
        ("w_fp64", 0x10e70),
        ("w_fp32", 0x11490),
        ("w_vec", 0x12190),
        ("w_int", 0x12ce0),
        ("w_lz4", 0x10a40),
        ("w_stores", 0x15bf0),
        ("w_sse", 0x17a70),
    ];
    for &(n, rva) in syms {
        let t = std::time::Instant::now();
        let r = analyze_fn(&ix, &img, rva, None, &cfg);
        println!(
            "{n:9} {:?} [{:#x},{:#x}) insts={} stack={} exact={} derived={} calls={} root={} {:?}",
            r.status,
            r.entry,
            r.end,
            r.insts,
            r.stack_insts,
            r.exact.len(),
            r.derived.len(),
            r.calls.len(),
            ix.roots.binary_search(&rva).is_ok(),
            t.elapsed()
        );
    }
    // Whole-module census from the verified roots, growing anchors.
    let mut m = Module::new(ix.clone(), cfg);
    let t = std::time::Instant::now();
    let mut seen = BTreeSet::new();
    let mut queue: Vec<u32> = ix.roots.clone();
    let mut stat: BTreeMap<String, usize> = BTreeMap::new();
    let (mut ex, mut de, mut st, mut insts) = (0usize, 0usize, 0usize, 0usize);
    while let Some(e) = queue.pop() {
        if !seen.insert(e) {
            continue;
        }
        let r = analyze_fn(&ix, &img, e, None, &cfg);
        *stat.entry(std::format!("{:?}", r.status)).or_default() += 1;
        ex += r.exact.len();
        de += r.derived.len();
        st += r.stack_insts as usize;
        insts += r.insts as usize;
        queue.extend(r.calls.iter().copied());
        m.verified.extend(r.calls.iter().copied());
    }
    println!(
        "functions={} insts={insts} stack={st} exact={ex} derived={de} in {:?}",
        seen.len(),
        t.elapsed()
    );
    for (k, v) in stat {
        println!("  {k}: {v}");
    }
}

#[test]
#[ignore = "needs the transbench win-i686 tb.exe"]
fn why_interior() {
    let f = std::fs::read(tb()).unwrap();
    let (base, img) = map_file(&f).unwrap();
    let ix = Index::parse(base, &img).unwrap();
    for (rva, end) in [
        (0x12190u32, 0x12cdcu32),
        (0x17a70, 0x186fd),
        (0x10a40, 0x10e64),
    ] {
        let inside = |t: u32| t > rva && t < end;
        let ext: Vec<_> = ix
            .ext
            .iter()
            .filter(|&&t| inside(t))
            .map(|t| std::format!("{:#x}", t + base as u32))
            .collect();
        let r32: Vec<_> = ix
            .rel32
            .iter()
            .filter(|h| inside(h.0) && !(h.1 & !CALL_BIT >= rva && h.1 & !CALL_BIT < end))
            .map(|h| {
                std::format!(
                    "{:#x}<-{:#x}",
                    h.0 + base as u32,
                    (h.1 & !CALL_BIT) + base as u32
                )
            })
            .collect();
        let ctx = Ctx::new(&ix, &img, rva);
        println!(
            "{:#x}: ext={ext:?} rel32={r32:?} rel8={}",
            rva + base as u32,
            rel8_into(&ctx, rva, end, &[])
        );
    }
}

#[test]
#[ignore = "needs the transbench win-i686 tb.exe"]
fn gap_samples() {
    let f = std::fs::read(tb()).unwrap();
    let (base, img) = map_file(&f).unwrap();
    let ix = Index::parse(base, &img).unwrap();
    let cfg = Config {
        derived: true,
        temporal: true,
        save_slots: true,
        max_insts: 8192,
    };
    let want = std::env::var("WANT").unwrap_or("Gap".into());
    let mut n = 0;
    for &e in &ix.roots {
        let r = analyze_fn(&ix, &img, e, None, &cfg);
        if std::format!("{:?}", r.status).contains(&want) {
            n += 1;
            if n <= 12 {
                println!(
                    "{:#x} [{:#x},{:#x}) {:?}",
                    e + base as u32,
                    r.entry + base as u32,
                    r.end + base as u32,
                    r.status
                );
            }
        }
    }
    println!("{want}: {n} of {} roots", ix.roots.len());
}

// ------------------------------------------------------------ LEGOCloneWars.exe

/// LEGO Star Wars III (GOG): a fixed-base (`RELOCS_STRIPPED`) MSVC 2008 PE32.
const LEGO: &str = "gog/2119193622/files/LEGOCloneWars.exe";

fn lego() -> (u64, Vec<u8>) {
    let path = std::env::var("LEGO_EXE").unwrap_or_else(|_| game(LEGO));
    map_file(&std::fs::read(&path).expect("read LEGOCloneWars.exe")).unwrap()
}

const CFG: Config = Config {
    derived: true,
    temporal: true,
    save_slots: true,
    max_insts: 8192,
};

/// One census record per analysed anchor.
struct Rec {
    r: Box<FnResult>,
}

/// Analyse every root plus every direct call target of analysed code
/// (the runtime's growing verified set, done eagerly).
fn census(ix: &Index, img: &[u8]) -> (Vec<Rec>, std::time::Duration) {
    census_cfg(ix, img, &CFG)
}

fn census_cfg(ix: &Index, img: &[u8], cfg: &Config) -> (Vec<Rec>, std::time::Duration) {
    let t = std::time::Instant::now();
    let mut seen = BTreeSet::new();
    let mut queue: Vec<u32> = ix.roots.clone();
    let mut out = Vec::new();
    while let Some(e) = queue.pop() {
        if !seen.insert(e) {
            continue;
        }
        let r = analyze_fn(ix, img, e, None, cfg);
        queue.extend(r.calls.iter().copied());
        out.push(Rec { r });
    }
    (out, t.elapsed())
}

fn summary(name: &str, recs: &[Rec], dt: std::time::Duration) {
    let n = recs.len();
    let private = recs
        .iter()
        .filter(|x| x.r.status == Status::Private)
        .count();
    let with_proofs = recs
        .iter()
        .filter(|x| !x.r.exact.is_empty() || !x.r.derived.is_empty())
        .count();
    let interior = recs
        .iter()
        .filter(|x| x.r.status == Status::Bailed(Bail::InteriorEntry))
        .count();
    let st: usize = recs.iter().map(|x| x.r.stack_insts as usize).sum();
    let st_priv: usize = recs
        .iter()
        .filter(|x| x.r.status == Status::Private)
        .map(|x| x.r.stack_insts as usize)
        .sum();
    let ex: usize = recs.iter().map(|x| x.r.exact.len()).sum();
    let de: usize = recs.iter().map(|x| x.r.derived.len()).sum();
    println!(
        "| {name} | {n} | {private} ({:.1}%) | {with_proofs} | {interior} ({:.1}%) | {st} | {st_priv} | {ex} + {de} | {:.2} s |",
        100.0 * private as f64 / n.max(1) as f64,
        100.0 * interior as f64 / n.max(1) as f64,
        dt.as_secs_f64()
    );
}

/// Whole-frame vs flow-sensitive escape over the whole module; every
/// function's whole-frame proofs must survive.
#[test]
#[ignore = "needs LEGOCloneWars.exe"]
fn census_lego_escape_models() {
    let (base, img) = lego();
    let ix = Index::parse(base, &img).unwrap();
    println!(
        "| model | functions | private | with proofs | InteriorEntry | stack insts | stack insts in private fns | proven exact + derived | census |"
    );
    println!("|---|---:|---:|---:|---:|---:|---:|---:|---:|");
    let whole_cfg = Config {
        max_insts: 8192,
        ..Config::WHOLE_FRAME
    };
    let (whole, dt) = census_cfg(&ix, &img, &whole_cfg);
    summary("whole-frame", &whole, dt);
    let (flow, dt) = census_cfg(&ix, &img, &CFG);
    summary("flow-sensitive", &flow, dt);
    let by_entry: BTreeMap<u32, &FnResult> = flow.iter().map(|x| (x.r.entry, &*x.r)).collect();
    let (mut kept, mut esc_with) = (0usize, 0usize);
    for w in &whole {
        let f = by_entry[&w.r.entry];
        for p in w.r.exact.iter().chain(&w.r.derived) {
            assert!(
                f.exact.contains(p) || f.derived.contains(p),
                "{:#x}: proof {:#x} lost",
                base + w.r.entry as u64,
                base + *p as u64
            );
            kept += 1;
        }
    }
    for x in &flow {
        if matches!(x.r.status, Status::Escaped(_))
            && !(x.r.exact.is_empty() && x.r.derived.is_empty())
        {
            esc_with += 1;
        }
    }
    let mut stat: BTreeMap<String, usize> = BTreeMap::new();
    for x in &flow {
        *stat.entry(std::format!("{:?}", x.r.status)).or_default() += 1;
    }
    println!(
        "<!-- {kept} whole-frame proofs kept; {esc_with} escaped functions with proofs; flow statuses {stat:?} -->"
    );
}

#[test]
#[ignore = "needs LEGOCloneWars.exe"]
fn lego_index() {
    let (base, img) = lego();
    let mut best = std::time::Duration::MAX;
    let mut ix = None;
    for _ in 0..7 {
        let t = std::time::Instant::now();
        let x = Index::parse(base, &img).expect("index");
        best = best.min(t.elapsed());
        ix = Some(x);
    }
    let ix = ix.unwrap();
    let aligned = ix.ptrs.iter().filter(|p| p.1 % 4 == 0).count();
    let mut tg: Vec<u32> = ix.ptrs.iter().map(|p| p.0).collect();
    tg.dedup();
    println!(
        "Index::parse best of 7: {best:?}; fixed={} roots={} rel32={} ptr hits={} (aligned {aligned}) distinct targets={} slots={}",
        ix.fixed,
        ix.roots.len(),
        ix.rel32.len(),
        ix.ptrs.len(),
        tg.len(),
        ix.slots.len()
    );
    assert!(ix.fixed && ix.relocs == 0);
}

/// Whole-module census under the index variants (`LEGO_VARIANTS=all` adds
/// the unsound / reduced references).
#[test]
#[ignore = "needs LEGOCloneWars.exe"]
fn census_lego() {
    let (base, img) = lego();
    let ix = Index::parse(base, &img).unwrap();
    println!(
        "| variant | functions | private | with proofs | InteriorEntry | stack insts | stack insts in private fns | proven exact + derived | census |"
    );
    println!("|---|---:|---:|---:|---:|---:|---:|---:|---:|");
    let (recs, dt) = census(&ix, &img);
    summary("shipped: 1-byte stride, validated roots", &recs, dt);
    let mut stat: BTreeMap<String, usize> = BTreeMap::new();
    for x in &recs {
        *stat.entry(std::format!("{:?}", x.r.status)).or_default() += 1;
    }
    for (k, v) in &stat {
        println!("  {k}: {v}");
    }
    if std::env::var("LEGO_VARIANTS").is_ok() {
        let mut four = ix.clone();
        four.ptrs.retain(|p| p.1 % 4 == 0);
        let (r, dt) = census(&four, &img);
        summary("4-byte stride (unsound: misses imm32)", &r, dt);
        let mut data4 = ix.clone();
        data4.ptrs.retain(|p| ix.in_exec(p.1) || p.1 % 4 == 0);
        let (r, dt) = census(&data4, &img);
        summary(
            "1-byte code, 4-byte data (unsound for packed structs)",
            &r,
            dt,
        );
        let mut none = ix.clone();
        none.ptrs.clear();
        let (r, dt) = census(&none, &img);
        summary("no pointer scan (unsound bound)", &r, dt);
        let mut ep = ix.clone();
        ep.roots = vec![rd32(&img, rd32(&img, 0x3c).unwrap() as usize + 40).unwrap()];
        ep.ext = ep.roots.clone();
        let (r, dt) = census(&ep, &img);
        summary("entry point root only", &r, dt);
        // Which pointer-scan sources reject functions that pass without the scan.
        let (r_none, _) = census(&none, &img);
        let ok: BTreeSet<u32> = r_none
            .iter()
            .filter(|x| x.r.status != Status::Bailed(Bail::InteriorEntry))
            .map(|x| x.r.entry)
            .collect();
        let mut why: BTreeMap<String, usize> = BTreeMap::new();
        for x in &recs {
            if x.r.status != Status::Bailed(Bail::InteriorEntry) || !ok.contains(&x.r.entry) {
                continue;
            }
            // Re-run the no-scan analysis to get the decoded body, then the hits.
            let rn = analyze_fn(&none, &img, x.r.entry, None, &CFG);
            let (e, end) = (rn.entry, rn.end);
            let k = ix.ptrs.partition_point(|p| p.0 <= e);
            let mut kinds = BTreeSet::new();
            let ctx = Ctx::new(&ix, &img, e);
            let mut cache = Vec::new();
            for &(t, s) in ix.ptrs[k..].iter().take_while(|p| p.0 < end) {
                if s >= e && s < end {
                    continue;
                }
                let sec = if ix.in_exec(s) {
                    if (s % 4 != 0 && !any_field_at(&ctx, s)) || code_not_ptr(&ctx, s, &mut cache) {
                        continue;
                    }
                    "text"
                } else if s < 0x8e_2000 {
                    "rdata"
                } else {
                    "data"
                };
                if std::env::var("LEGO_SHOW").is_ok() && kinds.is_empty() {
                    println!(
                        "    fn {:#x}..{:#x} <- {sec} {:#x} -> {:#x}: {:02x?}",
                        e + base as u32,
                        end + base as u32,
                        s + base as u32,
                        t + base as u32,
                        &img[s as usize - 8..s as usize + 8]
                    );
                }
                kinds.insert(std::format!(
                    "{sec}{}",
                    if s % 4 == 0 { "/aligned" } else { "/unaligned" }
                ));
            }
            let key = kinds.into_iter().collect::<Vec<_>>().join("+");
            *why.entry(key).or_default() += 1;
        }
        let mut v: Vec<_> = why.into_iter().collect();
        v.sort_by_key(|x| std::cmp::Reverse(x.1));
        for (k, n) in v.iter().take(20) {
            println!("  rejected by {k}: {n}");
        }
    }
}

/// Where `Escaped(Store|Call)` functions escape, weighted by their loop
/// stack-slot instructions: the escaping instruction, the call it feeds,
/// and the hottest local callees (`LEGO_DIS=n` disassembles the top `n`).
#[test]
#[ignore = "needs LEGOCloneWars.exe"]
fn lego_escapes() {
    use core::sync::atomic::Ordering;
    let (base, img) = lego();
    let ix = Index::parse(base, &img).unwrap();
    let (recs, _) = census(&ix, &img);
    let ctx = Ctx::new(&ix, &img, 0);
    let mut kinds: BTreeMap<String, (usize, usize)> = BTreeMap::new();
    let mut targets: BTreeMap<u32, (usize, usize)> = BTreeMap::new();
    let mut ncfail: BTreeMap<String, (usize, usize, Vec<String>)> = BTreeMap::new();
    let mut seqs = 0;
    let mut why: BTreeMap<u32, usize> = BTreeMap::new();
    let mut allat: BTreeMap<String, (usize, Vec<String>)> = BTreeMap::new();
    NC_WHY.store(9, Ordering::Relaxed);
    for x in &recs {
        let r = &x.r;
        if !matches!(
            r.status,
            Status::Escaped(Escape::Store | Escape::Call | Escape::Return)
                | Status::Bailed(Bail::IndirectJump)
        ) {
            continue;
        }
        NC_FAIL.store(0, Ordering::Relaxed);
        let _ = analyze_fn(&ix, &img, r.entry, None, &CFG);
        let site = HALT_PC.load(Ordering::Relaxed);
        let nc = NC_FAIL.load(Ordering::Relaxed);
        if r.status == Status::Escaped(Escape::Call) {
            let wy = NC_WHY.load(Ordering::Relaxed);
            *why.entry(wy).or_default() += 1;
            if wy == 1 {
                let a = ALL_AT.load(Ordering::Relaxed);
                if let Some(j) = ctx.decode(a) {
                    let e = allat.entry(std::format!("{:?}", j.mnemonic())).or_default();
                    e.0 += 1;
                    if e.0 <= 4 {
                        e.1.push(std::format!("{:#x}: {}", a as u64 + base, fmt_ins(&j)));
                    }
                }
            }
        }
        if nc != 0
            && r.status == Status::Escaped(Escape::Call)
            && let Some(j) = ctx.decode(nc)
        {
            let e = ncfail
                .entry(std::format!("{:?} {:?}", j.flow_control(), j.mnemonic()))
                .or_default();
            e.0 += 1;
            e.1 += 1;
            if e.0 <= 3 {
                e.2.push(std::format!("{:#x}: {}", nc as u64 + base, fmt_ins(&j)));
            }
        }
        let (_, body) = loops(&img, base, r.entry, r.end);
        let w = body
            .iter()
            .filter(|i| {
                matches!(i.memory_base(), Register::ESP | Register::EBP)
                    && (0..i.op_count()).any(|n| i.op_kind(n) == OpKind::Memory)
            })
            .count();
        let Some(i) = ctx.decode(site) else { continue };
        let mut call = None;
        if i.mnemonic() == Mnemonic::Call {
            call = Some(i);
        } else {
            let mut p = site;
            for _ in 0..12 {
                let Some(j) = ctx.decode(p) else { break };
                if j.mnemonic() == Mnemonic::Call {
                    call = Some(j);
                    break;
                }
                if j.flow_control() != FlowControl::Next {
                    break;
                }
                p += j.len() as u32;
            }
        }
        let how = if i.mnemonic() == Mnemonic::Call {
            "call"
        } else if i.mnemonic() == Mnemonic::Push {
            "push"
        } else {
            "store"
        };
        if how == "push"
            && std::env::var("LEGO_SEQ").is_ok()
            && seqs < 40
            && call.is_some_and(|c| matches!(ctx.callee(&c), Callee::Local(_)))
        {
            seqs += 1;
            let mut p = site;
            let mut line = std::format!("{:?} w={w} ", r.status);
            for _ in 0..12 {
                let Some(j) = ctx.decode(p) else { break };
                line += &std::format!("| {} ", fmt_ins(&j));
                if j.mnemonic() == Mnemonic::Call {
                    if let Some(k) = ctx.decode(p + j.len() as u32) {
                        line += &std::format!("| {} ", fmt_ins(&k));
                    }
                    break;
                }
                p += j.len() as u32;
            }
            println!("{:#x}: {line}", site as u64 + base);
        }
        let what = match call.map(|c| (c, ctx.callee(&c))) {
            Some((_, Callee::Local(t))) => {
                let e = targets.entry(t).or_default();
                e.0 += 1;
                e.1 += w;
                "local"
            }
            Some((_, Callee::Import(..))) => "import",
            Some((c, Callee::Unknown)) if c.op0_kind() == OpKind::Memory => "indirect/import",
            Some(_) => "indirect reg",
            None => "no call",
        };
        let e = kinds
            .entry(std::format!("{:?} {how} -> {what}", r.status))
            .or_default();
        e.0 += 1;
        e.1 += w;
    }
    println!("| status, site -> callee | functions | loop stack insts |");
    println!("|---|---:|---:|");
    let mut v: Vec<_> = kinds.into_iter().collect();
    v.sort_by_key(|x| std::cmp::Reverse(x.1.1));
    for (k, (n, w)) in v {
        println!("| {k} | {n} | {w} |");
    }
    println!("last key clean=0 / ALL=1 / lo unknown=2 / esp unknown=3 / below window=4: {why:?}");
    println!("ALL from: {allat:?}");
    let mut f: Vec<_> = ncfail.into_iter().collect();
    f.sort_by_key(|x| std::cmp::Reverse(x.1.0));
    for (k, (n, _, ex)) in f.iter().take(30) {
        println!("summary stops at {k}: {n} {ex:?}");
    }
    let mut t: Vec<_> = targets.into_iter().collect();
    t.sort_by_key(|x| std::cmp::Reverse(x.1.1));
    let dis: usize = std::env::var("LEGO_DIS")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(0);
    println!("local callees: {}", t.len());
    for (k, (tg, (n, w))) in t.iter().take(40).enumerate() {
        let r = analyze_fn(&ix, &img, *tg, None, &CFG);
        println!(
            "{:#x}: callers {n}, loop stack insts {w}, insts {}, {:?}",
            *tg as u64 + base,
            r.insts,
            r.status
        );
        if k < dis {
            let mut p = *tg;
            for _ in 0..40 {
                let Some(i) = ctx.decode(p) else { break };
                println!("    {:#x}: {}", p as u64 + base, fmt_ins(&i));
                p += i.len() as u32;
                if i.flow_control() == FlowControl::Return || i.mnemonic() == Mnemonic::Int3 {
                    break;
                }
            }
        }
    }
}

/// Crude one-line rendering (no iced formatter in this crate's features).
fn fmt_ins(i: &Instruction) -> String {
    let mut s = std::format!("{:?}", i.mnemonic()).to_lowercase();
    for n in 0..i.op_count() {
        s += if n == 0 { " " } else { ", " };
        s += &match i.op_kind(n) {
            OpKind::Register => std::format!("{:?}", i.op_register(n)).to_lowercase(),
            OpKind::Memory => {
                let mut m = std::format!("{}[", i.memory_size().size());
                if matches!(i.memory_segment(), Register::FS | Register::GS) {
                    m += &std::format!("{:?}:", i.memory_segment()).to_lowercase();
                }
                if i.memory_base() != Register::None {
                    m += &std::format!("{:?}", i.memory_base()).to_lowercase();
                }
                if i.memory_index() != Register::None {
                    m += &std::format!("+{:?}*{}", i.memory_index(), i.memory_index_scale())
                        .to_lowercase();
                }
                m += &std::format!("+{:#x}]", i.memory_displacement32());
                m
            }
            OpKind::NearBranch32 | OpKind::NearBranch16 => {
                std::format!("{:#x}", i.near_branch_target())
            }
            _ => std::format!("{:#x}", i.immediate(n)),
        };
    }
    s
}

/// Linear disassembly of `LEGO_DIS_AT=0xva,count`.
#[test]
#[ignore = "needs LEGOCloneWars.exe"]
fn lego_dis() {
    let (base, img) = lego();
    let ix = Index::parse(base, &img).unwrap();
    let arg = std::env::var("LEGO_DIS_AT").unwrap_or_default();
    let mut it = arg.split(',');
    let va = u64::from_str_radix(it.next().unwrap_or("0").trim_start_matches("0x"), 16).unwrap();
    let n: usize = it.next().and_then(|s| s.parse().ok()).unwrap_or(60);
    let mut p = (va - base) as u32;
    for _ in 0..n {
        let i = Decoder::with_ip(
            32,
            &img[p as usize..],
            base + p as u64,
            DecoderOptions::NONE,
        )
        .decode();
        println!(
            "{:#x}: {:30} {}",
            p as u64 + base,
            fmt_ins(&i),
            if ix.roots.binary_search(&p).is_ok() {
                "<root>"
            } else {
                ""
            }
        );
        p += i.len().max(1) as u32;
    }
}

/// Which interior-entry check rejects each function in `LEGO_FNS` (VAs).
#[test]
#[ignore = "needs LEGOCloneWars.exe"]
fn lego_why_interior() {
    let (base, img) = lego();
    let ix = Index::parse(base, &img).unwrap();
    let mut none = ix.clone();
    none.ptrs.clear();
    for v in std::env::var("LEGO_FNS").unwrap_or_default().split(',') {
        let Ok(va) = u64::from_str_radix(v.trim().trim_start_matches("0x"), 16) else {
            continue;
        };
        let rva = (va - base) as u32;
        let r = analyze_fn(&ix, &img, rva, None, &CFG);
        let rn = analyze_fn(&none, &img, rva, None, &CFG);
        let (e, end) = (rn.entry, rn.end);
        let inside = |t: u32| t > e && t < end;
        let roots: Vec<_> = ix
            .roots
            .iter()
            .filter(|&&t| inside(t))
            .map(|t| std::format!("{:#x}", t + base as u32))
            .collect();
        let r32: Vec<_> = ix
            .rel32
            .iter()
            .filter(|h| inside(h.0) && !(h.1 & !CALL_BIT >= e && h.1 & !CALL_BIT < end))
            .map(|h| {
                std::format!(
                    "{:#x}<-{:#x}",
                    h.0 + base as u32,
                    (h.1 & !CALL_BIT) + base as u32
                )
            })
            .collect();
        let calls: Vec<_> = rn
            .calls
            .iter()
            .filter(|&&t| inside(t))
            .map(|t| std::format!("{:#x}", t + base as u32))
            .collect();
        let ctx = Ctx::new(&ix, &img, e);
        println!(
            "{va:#x} [{:#x},{:#x}) {:?} / no scan {:?}: roots-inside={roots:?} rel32={r32:?} own-calls={calls:?} rel8={}",
            e + base as u32,
            end + base as u32,
            r.status,
            rn.status,
            rel8_into(&ctx, e, end, &[])
        );
    }
}

/// Direct-call graph from `LEGO_FNS` (VAs) to depth `LEGO_DEPTH` (default 4):
/// every reached function with its loop mix and status, sorted by loop size.
#[test]
#[ignore = "needs LEGOCloneWars.exe"]
fn lego_callgraph() {
    let (base, img) = lego();
    let ix = Index::parse(base, &img).unwrap();
    let depth: usize = std::env::var("LEGO_DEPTH")
        .ok()
        .and_then(|d| d.parse().ok())
        .unwrap_or(4);
    let ctx = Ctx::new(&ix, &img, 0);
    let mut level: Vec<u32> = std::env::var("LEGO_FNS")
        .unwrap_or_default()
        .split(',')
        .filter_map(|s| u64::from_str_radix(s.trim().trim_start_matches("0x"), 16).ok())
        .map(|v| (v - base) as u32)
        .collect();
    let mut seen = BTreeSet::new();
    let mut fac = InstructionInfoFactory::new();
    let mut rows = Vec::new();
    for d in 0..=depth {
        let mut next = Vec::new();
        for &f in &level {
            if !seen.insert(f) {
                continue;
            }
            let m = descend(&ctx, f);
            let end = m.iter().last().map_or(f + 1, |(&p, &l)| p + l as u32);
            let mut calls = Vec::new();
            for &p in m.keys() {
                if let Some(i) = ctx.decode(p)
                    && i.flow_control() == FlowControl::Call
                    && let Some(t) = ctx.rva(i.near_branch_target())
                    && ix.in_exec(t)
                {
                    calls.push(t);
                }
            }
            next.extend(calls);
            let r = analyze_fn(&ix, &img, f, None, &CFG);
            let (heads, body) = loops(&img, base, f, end);
            let mut mix = Mix::default();
            for i in &body {
                mix.add(i, &mut fac);
            }
            rows.push((
                f,
                d,
                end - f,
                heads.len(),
                mix,
                r.status,
                r.exact.len() + r.derived.len(),
            ));
        }
        level = next;
    }
    rows.sort_by_key(|r| std::cmp::Reverse(r.4.insts));
    println!(
        "| function | depth | bytes | loop heads | loop insts | `[esp]`/`[ebp]` | x87 | MMX | SSE | SSE2 | status | proven |"
    );
    println!("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|");
    for (f, d, b, h, m, s, p) in rows.iter().take(25) {
        println!(
            "| `{:#x}` | {d} | {b} | {h} | {} | {} | {} | {} | {} | {} | {s:?} | {p} |",
            *f as u64 + base,
            m.insts,
            m.stack_esp + m.stack_ebp,
            m.x87,
            m.mmx,
            m.sse,
            m.sse2
        );
    }
    println!("reached {} functions", rows.len());
}

#[derive(Default, Clone, Copy)]
struct Mix {
    insts: usize,
    mem: usize,
    stack_esp: usize,
    stack_ebp: usize,
    x87: usize,
    mmx: usize,
    sse: usize,
    sse2: usize,
    sse3p: usize,
    unaligned_vec: usize,
    call_direct: usize,
    call_indirect: usize,
    jmp_indirect: usize,
    div: usize,
    fdiv_sqrt: usize,
    mul64: usize,
    lock: usize,
    string: usize,
    fs: usize,
}

impl Mix {
    fn add(&mut self, i: &Instruction, fac: &mut InstructionInfoFactory) {
        use iced_x86::CpuidFeature as C;
        self.insts += 1;
        let info = fac.info(i);
        let mems = info.used_memory();
        let real = mems
            .iter()
            .filter(|m| !matches!(m.access(), OpAccess::NoMemAccess | OpAccess::None))
            .count();
        if real > 0 && i.op_count() > 0 {
            self.mem += 1;
        }
        if i.op_count() > 0 && (0..i.op_count()).any(|n| i.op_kind(n) == OpKind::Memory) {
            match i.memory_base() {
                Register::ESP => self.stack_esp += 1,
                Register::EBP => self.stack_ebp += 1,
                _ => {}
            }
        }
        let f = i.cpuid_features();
        let mm =
            (0..i.op_count()).any(|n| i.op_kind(n) == OpKind::Register && i.op_register(n).is_mm());
        if f.iter().any(|c| std::format!("{c:?}").starts_with("FPU")) {
            self.x87 += 1;
        } else if mm || f.contains(&C::MMX) {
            self.mmx += 1;
        } else if f.contains(&C::SSE) {
            self.sse += 1;
        } else if f.contains(&C::SSE2) {
            self.sse2 += 1;
        } else if f
            .iter()
            .any(|c| matches!(c, C::SSE3 | C::SSSE3 | C::SSE4_1 | C::SSE4_2))
        {
            self.sse3p += 1;
        }
        let m = i.mnemonic();
        if matches!(
            m,
            Mnemonic::Movups | Mnemonic::Movupd | Mnemonic::Movdqu | Mnemonic::Lddqu
        ) && real > 0
        {
            self.unaligned_vec += 1;
        }
        match i.flow_control() {
            FlowControl::Call => self.call_direct += 1,
            FlowControl::IndirectCall => self.call_indirect += 1,
            FlowControl::IndirectBranch => self.jmp_indirect += 1,
            _ => {}
        }
        if matches!(m, Mnemonic::Div | Mnemonic::Idiv) {
            self.div += 1;
        }
        if matches!(
            m,
            Mnemonic::Fdiv
                | Mnemonic::Fdivp
                | Mnemonic::Fdivr
                | Mnemonic::Fdivrp
                | Mnemonic::Fidiv
                | Mnemonic::Fsqrt
                | Mnemonic::Divss
                | Mnemonic::Divps
                | Mnemonic::Divsd
                | Mnemonic::Sqrtss
                | Mnemonic::Sqrtps
                | Mnemonic::Sqrtsd
                | Mnemonic::Rsqrtss
                | Mnemonic::Rsqrtps
        ) {
            self.fdiv_sqrt += 1;
        }
        if matches!(m, Mnemonic::Mul | Mnemonic::Imul) && i.op_count() == 1 {
            self.mul64 += 1;
        }
        if i.has_lock_prefix() || (m == Mnemonic::Xchg && real > 0) {
            self.lock += 1;
        }
        if i.is_string_instruction() {
            self.string += 1;
        }
        if i.segment_prefix() == Register::FS || i.memory_segment() == Register::FS && real > 0 {
            self.fs += 1;
        }
    }

    fn row(&self, name: &str) {
        let p = |v: usize| 100.0 * v as f64 / self.insts.max(1) as f64;
        println!(
            "| {name} | {} | {:.1}% | {:.1}% / {:.1}% | {:.1}% | {:.2}% | {:.1}% | {:.1}% | {:.2}% | {:.2}% | {:.2}% | {:.2}% / {:.2}% | {:.2}% | {:.2}% | {:.3}% | {:.2}% |",
            self.insts,
            p(self.mem),
            p(self.stack_esp),
            p(self.stack_ebp),
            p(self.x87),
            p(self.mmx),
            p(self.sse),
            p(self.sse2),
            p(self.sse3p),
            p(self.unaligned_vec),
            p(self.call_indirect),
            p(self.div),
            p(self.fdiv_sqrt),
            p(self.mul64),
            p(self.lock),
            p(self.jmp_indirect),
            p(self.string)
        );
    }
}

fn mix_header() {
    println!(
        "| scope | insts | mem | `[esp+k]` / `[ebp±k]` | x87 | MMX | SSE | SSE2 | SSE3+ | `movups`/`movdqu` | indirect call | `div` / fdiv+sqrt | widening `mul` | lock/xchg | indirect jmp | string |"
    );
    println!("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|");
}

/// Loop heads (backward-branch targets) of `[entry, end)` and the
/// instructions inside `[head, branch]` bodies.
fn loops(img: &[u8], base: u64, entry: u32, end: u32) -> (BTreeSet<u64>, Vec<Instruction>) {
    let code = &img[entry as usize..end as usize];
    let all: Vec<Instruction> =
        Decoder::with_ip(32, code, base + entry as u64, DecoderOptions::NONE)
            .into_iter()
            .collect();
    let mut heads = BTreeSet::new();
    let mut spans = Vec::new();
    for i in &all {
        if matches!(
            i.flow_control(),
            FlowControl::ConditionalBranch | FlowControl::UnconditionalBranch
        ) && i.near_branch_target() <= i.ip()
            && i.near_branch_target() >= base + entry as u64
        {
            heads.insert(i.near_branch_target());
            spans.push((i.near_branch_target(), i.ip()));
        }
    }
    let body = all
        .into_iter()
        .filter(|i| spans.iter().any(|&(a, b)| i.ip() >= a && i.ip() <= b))
        .collect();
    (heads, body)
}

/// Static profile: instruction mix of the whole `.text` (linear sweep), of
/// the census functions, and of their loop bodies; the most loop-dense
/// functions by family.
#[test]
#[ignore = "needs LEGOCloneWars.exe"]
fn lego_profile() {
    let (base, img) = lego();
    let mut ix = Index::parse(base, &img).unwrap();
    if std::env::var("LEGO_NOSCAN").is_ok() {
        ix.ptrs.clear(); // unsound bound: no pointer scan
    }
    let mut fac = InstructionInfoFactory::new();
    mix_header();
    let mut all = Mix::default();
    for &(a, b) in &ix.exec {
        for i in Decoder::with_ip(
            32,
            &img[a as usize..b as usize],
            base + a as u64,
            DecoderOptions::NONE,
        ) {
            if !i.is_invalid() {
                all.add(&i, &mut fac);
            }
        }
    }
    all.row("`.text` linear sweep");
    let (recs, _) = census(&ix, &img);
    let mut fns = Mix::default();
    let mut lp = Mix::default();
    #[derive(Clone, Copy)]
    struct Hot {
        entry: u32,
        end: u32,
        status: Status,
        heads: usize,
        body: Mix,
        exact: usize,
        derived: usize,
    }
    let mut hot = Vec::new();
    // Loop-body stack-slot accesses (`[esp+k]`/`[ebp±k]`), and how many are proven.
    let (mut lst, mut lpr) = (0usize, 0usize);
    let mut by_status: BTreeMap<String, (usize, usize)> = BTreeMap::new();
    for x in &recs {
        let r = &x.r;
        if matches!(
            r.status,
            Status::Bailed(Bail::Gap | Bail::Overlap | Bail::Decode | Bail::TooBig)
        ) {
            // Bodies not validated: count their loop stack slots by a linear decode.
            let (_, body) = loops(&img, base, r.entry, r.end.max(r.entry + 1));
            let n = body
                .iter()
                .filter(|i| {
                    matches!(i.memory_base(), Register::ESP | Register::EBP)
                        && (0..i.op_count()).any(|n| i.op_kind(n) == OpKind::Memory)
                })
                .count();
            by_status
                .entry(std::format!("{:?}", r.status))
                .or_default()
                .0 += n;
            continue;
        }
        // Only bodies whose `[entry, end)` passed the contiguity check.
        if r.insts == 0
            || matches!(
                r.status,
                Status::Bailed(Bail::Gap | Bail::Overlap | Bail::Decode | Bail::TooBig)
            )
        {
            continue;
        }
        for i in Decoder::with_ip(
            32,
            &img[r.entry as usize..r.end as usize],
            base + r.entry as u64,
            DecoderOptions::NONE,
        ) {
            fns.add(&i, &mut fac);
        }
        let (heads, body) = loops(&img, base, r.entry, r.end);
        let mut m = Mix::default();
        for i in &body {
            m.add(i, &mut fac);
            lp.add(i, &mut fac);
            if matches!(i.memory_base(), Register::ESP | Register::EBP)
                && (0..i.op_count()).any(|n| i.op_kind(n) == OpKind::Memory)
            {
                lst += 1;
                let rva = (i.ip() - base) as u32;
                let e = by_status.entry(std::format!("{:?}", r.status)).or_default();
                e.0 += 1;
                if r.exact.binary_search(&rva).is_ok() || r.derived.binary_search(&rva).is_ok() {
                    lpr += 1;
                    e.1 += 1;
                }
            }
        }
        if !heads.is_empty() {
            hot.push(Hot {
                entry: r.entry,
                end: r.end,
                status: r.status,
                heads: heads.len(),
                body: m,
                exact: r.exact.len(),
                derived: r.derived.len(),
            });
        }
    }
    fns.row("analysed functions (contiguous bodies)");
    lp.row("their loop bodies");
    println!(
        "functions={} with loops={} loop stack-slot insts={lst} proven={lpr}",
        recs.len(),
        hot.len()
    );
    println!("| status | loop `[esp+k]`/`[ebp±k]` insts | proven |");
    println!("|---|---:|---:|");
    let mut v: Vec<_> = by_status.into_iter().collect();
    v.sort_by_key(|x| std::cmp::Reverse(x.1.0));
    for (k, (n, p)) in v {
        println!("| {k} | {n} | {p} |");
    }
    let show = |title: &str, key: &dyn Fn(&Mix) -> usize, hot: &mut Vec<Hot>| {
        hot.sort_by_key(|h| std::cmp::Reverse(key(&h.body)));
        println!("\n{title}");
        println!(
            "| function | bytes | loop heads | loop insts | `[esp]`/`[ebp]` | x87 | MMX | SSE | SSE2 | status | proven |"
        );
        println!("|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|");
        for h in hot.iter().take(8) {
            let b = &h.body;
            println!(
                "| `{:#x}` | {} | {} | {} | {} | {} | {} | {} | {} | {:?} | {} + {} |",
                h.entry as u64 + base,
                h.end - h.entry,
                h.heads,
                b.insts,
                b.stack_esp + b.stack_ebp,
                b.x87,
                b.mmx,
                b.sse,
                b.sse2,
                h.status,
                h.exact,
                h.derived
            );
        }
    };
    show(
        "top stack traffic in loops",
        &|m| m.stack_esp + m.stack_ebp,
        &mut hot,
    );
    let mut private: Vec<Hot> = hot
        .iter()
        .filter(|h| h.status == Status::Private)
        .map(|h| Hot { ..*h })
        .collect();
    show(
        "top stack traffic in loops, private functions",
        &|m| m.stack_esp + m.stack_ebp,
        &mut private,
    );
    show("top x87 in loops", &|m| m.x87, &mut hot);
    show("top SSE (ps/ss) in loops", &|m| m.sse, &mut hot);
    show(
        "top MMX/SSE2 integer in loops (video/audio decode)",
        &|m| m.mmx + m.sse2,
        &mut hot,
    );
}

/// Barrier census (`dmb`, acquire/release words) of every loop head of the
/// functions in `LEGO_FNS` (comma-separated VAs) with and without proofs.
#[test]
#[ignore = "needs LEGOCloneWars.exe"]
fn probe_lego() {
    let (base, img) = lego();
    let ix = Index::parse(base, &img).unwrap();
    let fns: Vec<u32> = std::env::var("LEGO_FNS")
        .unwrap_or_default()
        .split(',')
        .filter_map(|s| u64::from_str_radix(s.trim().trim_start_matches("0x"), 16).ok())
        .map(|v| (v - base) as u32)
        .collect();
    let named: Vec<(String, u32)> = fns
        .iter()
        .map(|&r| (std::format!("{:#x}", r as u64 + base), r))
        .collect();
    probe(&img, base, &ix, &named);
}

/// Barrier census (`i386probe` counts) of every loop head of each function,
/// before and after its proofs, without and with `.rdata` read-only hints.
fn probe(img: &[u8], base: u64, ix: &Index, fns: &[(String, u32)]) {
    use armor_core::policy::{Policy, PolicyHints};
    use armor_core::{Features, Mode, Options};
    let opts = Options {
        mode: Mode::X86,
        guest_base: 0,
        policy: Policy::Proven,
        fuel_poll: false,
        in_region_loops: true,
        indirect_ic: true,
        inline_l1_indirect: true,
        avx: false,
        features: Features::MODERN,
        ..Options::default()
    };
    // Read-only data sections (`.rdata`), as the WoW64 DLL registers them.
    let pe = rd32(img, 0x3c).unwrap() as usize;
    let nsec = rd16(img, pe + 6).unwrap() as usize;
    let sec = pe + 24 + rd16(img, pe + 20).unwrap() as usize;
    let mut ro = Vec::new();
    for k in 0..nsec {
        let s = sec + 40 * k;
        let chr = rd32(img, s + 36).unwrap();
        let (va, vs) = (
            rd32(img, s + 12).unwrap() as u64,
            rd32(img, s + 8).unwrap() as u64,
        );
        if chr & 0xa200_0000 == 0 && chr & 0x4000_0000 != 0 {
            ro.push(AddrRange::new(base + va, base + va + vs));
        }
    }
    let is_dmb = |w: u32| w & 0xffff_f0ff == 0xd503_30bf;
    let is_ord = |w: u32| {
        w & 0x3fff_fc00 == 0x08df_fc00 // ldar
            || w & 0x3fff_fc00 == 0x089f_fc00 // stlr
            || w & 0x3fff_fc00 == 0x38bf_c000 // ldapr
            || w & 0x3f20_0c00 == 0x1900_0000 // ldapur / stlur
            || w & 0x3f20_0c00 == 0x1d00_0800 // ldapur / stlur (SIMD)
    };
    println!(
        "| function | status | loop heads | guest | dmb before → after | acq/rel before → after | host before → after | + `.rdata`: dmb, acq/rel before → after |"
    );
    println!("|---|---|---:|---:|---|---|---|---|");
    for (n, rva) in fns {
        let r = analyze_fn(ix, img, *rva, None, &CFG);
        let (fr, fd) = r.ranges(base);
        let (heads, _) = loops(img, base, r.entry, r.end.max(r.entry + 1));
        let mut tot = [[0usize; 4]; 4]; // [variant][guest, dmb, ord, host]
        for &pc in &heads {
            let empty: [AddrRange; 0] = [];
            for (v, (fr, fd, ro)) in [
                (&empty[..], &empty[..], &empty[..]),
                (&fr[..], &fd[..], &empty[..]),
                (&empty[..], &empty[..], &ro[..]),
                (&fr[..], &fd[..], &ro[..]),
            ]
            .into_iter()
            .enumerate()
            {
                let h = PolicyHints {
                    readonly_ranges: ro,
                    frame_ranges: fr,
                    frame_derived_ranges: fd,
                    ..PolicyHints::EMPTY
                };
                let Ok(c) = armor_core::translate_with_hints(
                    &img[(pc - base) as usize..],
                    pc,
                    &opts,
                    &|_| false,
                    &h,
                ) else {
                    continue;
                };
                let words: Vec<u32> = c
                    .code
                    .chunks(4)
                    .map(|w| u32::from_le_bytes([w[0], w[1], w[2], w[3]]))
                    .collect();
                tot[v][0] += c.guest_insts;
                tot[v][1] += words.iter().filter(|&&w| is_dmb(w)).count();
                tot[v][2] += words.iter().filter(|&&w| is_ord(w)).count();
                tot[v][3] += words.len();
            }
        }
        println!(
            "| `{n}` | {:?} | {} | {} | {} → {} | {} → {} | {} → {} | {}, {} → {}, {} |",
            r.status,
            heads.len(),
            tot[0][0],
            tot[0][1],
            tot[1][1],
            tot[0][2],
            tot[1][2],
            tot[0][3],
            tot[1][3],
            tot[2][1],
            tot[2][2],
            tot[3][1],
            tot[3][2]
        );
    }
}

// ------------------------------------------------------------ synthetic PE32

use iced_x86::code_asm::*;

const BASE: u64 = 0x40_0000;
const TEXT: u32 = 0x1000;
/// `jmp [memcpy slot]` (NoCapture).
const T_MEMCPY: u64 = BASE + 0x1f00;
/// `jmp [malloc slot]` (Cdecl).
const T_MALLOC: u64 = BASE + 0x1f08;
/// Local stdcall helper: `ret 4`.
const F_STD4: u64 = BASE + 0x1f10;
/// Local function that keeps its argument: `mov eax,[esp+4]; mov [G],eax; ret`.
const F_KEEP: u64 = BASE + 0x1f20;
const SLOT_MEMCPY: u32 = 0x40_2000;
const SLOT_MALLOC: u32 = 0x40_2004;
/// `KERNEL32!Sleep` (stdcall, unknown).
const SLOT_SLEEP: u32 = 0x40_2040;
/// A writable global.
const G: u32 = 0x40_2600;

fn put(img: &mut [u8], o: usize, b: &[u8]) {
    img[o..o + b.len()].copy_from_slice(b);
}

fn p32(img: &mut [u8], o: usize, v: u32) {
    put(img, o, &v.to_le_bytes());
}

/// A mapped PE32 image: `code` at `.text+0`, `roots` (RVAs) in a pointer
/// table with relocations, CRT + KERNEL32 imports. `tweak` edits headers.
fn image(code: &[u8], roots: &[u32], tweak: impl FnOnce(&mut Vec<u8>)) -> Vec<u8> {
    let mut img = vec![0u8; 0x4000];
    put(&mut img, 0, b"MZ");
    p32(&mut img, 0x3c, 0x80);
    put(&mut img, 0x80, b"PE\0\0");
    put(&mut img, 0x84, &0x014cu16.to_le_bytes());
    put(&mut img, 0x86, &3u16.to_le_bytes()); // sections
    put(&mut img, 0x94, &224u16.to_le_bytes()); // opt size
    put(&mut img, 0x96, &0x0102u16.to_le_bytes()); // EXECUTABLE | 32BIT
    let opt = 0x98;
    put(&mut img, opt, &0x010bu16.to_le_bytes());
    p32(&mut img, opt + 16, 0); // no entry point
    p32(&mut img, opt + 28, BASE as u32);
    p32(&mut img, opt + 32, 0x1000);
    p32(&mut img, opt + 56, 0x4000);
    p32(&mut img, opt + 60, 0x400);
    p32(&mut img, opt + 92, 16);
    let dd = opt + 96;
    p32(&mut img, dd + 8, 0x2100); // import dir
    p32(&mut img, dd + 12, 60);
    p32(&mut img, dd + 40, 0x3000); // base reloc
    let sec = opt + 224;
    let secs: [(&[u8], u32, u32); 3] = [
        (b".text\0\0\0", 0x1000, 0x6000_0020),
        (b".rdata\0\0", 0x2000, 0xc000_0040),
        (b".reloc\0\0", 0x3000, 0x4200_0040),
    ];
    for (k, (n, va, chr)) in secs.iter().enumerate() {
        let s = sec + 40 * k;
        put(&mut img, s, n);
        p32(&mut img, s + 8, 0x1000);
        p32(&mut img, s + 12, *va);
        p32(&mut img, s + 16, 0x1000);
        p32(&mut img, s + 20, *va);
        p32(&mut img, s + 36, *chr);
    }
    // Imports: CRT (memcpy, malloc) and KERNEL32 (Sleep).
    put(&mut img, 0x2300, b"\0\0memcpy\0");
    put(&mut img, 0x2310, b"\0\0malloc\0");
    put(&mut img, 0x2320, b"\0\0Sleep\0");
    put(&mut img, 0x2200, b"api-ms-win-crt-string-l1-1-0.dll\0");
    put(&mut img, 0x2240, b"KERNEL32.dll\0");
    for (o, v) in [
        (0x2000, 0x2300),
        (0x2004, 0x2310),
        (0x2010, 0x2300),
        (0x2014, 0x2310),
        (0x2040, 0x2320),
        (0x2050, 0x2320),
    ] {
        p32(&mut img, o, v);
    }
    let d = 0x2100;
    p32(&mut img, d, 0x2010);
    p32(&mut img, d + 12, 0x2200);
    p32(&mut img, d + 16, 0x2000);
    p32(&mut img, d + 20, 0x2050);
    p32(&mut img, d + 32, 0x2240);
    p32(&mut img, d + 36, 0x2040);
    // Code and helpers.
    put(&mut img, TEXT as usize, code);
    put(&mut img, 0x1f00, &[0xff, 0x25]);
    p32(&mut img, 0x1f02, SLOT_MEMCPY);
    put(&mut img, 0x1f08, &[0xff, 0x25]);
    p32(&mut img, 0x1f0a, SLOT_MALLOC);
    put(&mut img, 0x1f10, &[0xc2, 0x04, 0x00]);
    put(&mut img, 0x1f20, &[0x8b, 0x44, 0x24, 0x04, 0xa3]);
    p32(&mut img, 0x1f25, G);
    put(&mut img, 0x1f29, &[0xc3]);
    // Pointer table at .rdata+0x400 with one HIGHLOW relocation per root.
    let mut ents = Vec::new();
    for (k, &r) in roots.iter().enumerate() {
        p32(&mut img, 0x2400 + 4 * k, BASE as u32 + r);
        ents.push(0x3000u16 | (0x400 + 4 * k as u16));
    }
    if ents.len() % 2 == 1 {
        ents.push(0);
    }
    p32(&mut img, 0x3000, 0x2000);
    p32(&mut img, 0x3004, 8 + 2 * ents.len() as u32);
    p32(&mut img, 0x98 + 96 + 44, 8 + 2 * ents.len() as u32);
    for (k, e) in ents.iter().enumerate() {
        put(&mut img, 0x3008 + 2 * k, &e.to_le_bytes());
    }
    tweak(&mut img);
    img
}

fn asm(f: impl FnOnce(&mut CodeAssembler)) -> Vec<u8> {
    let mut a = CodeAssembler::new(32).unwrap();
    f(&mut a);
    a.assemble(BASE + TEXT as u64).unwrap()
}

/// Analyse the function at `.text+0` (a root) and return (status, exact, derived) as VAs.
fn run(code: &[u8]) -> (Status, Vec<u64>, Vec<u64>) {
    run_with(code, &[TEXT], |_| {})
}

fn run_cfg(code: &[u8], cfg: &Config) -> (Status, Vec<u64>, Vec<u64>) {
    let img = image(code, &[TEXT], |_| {});
    let ix = Index::parse(BASE, &img).expect("index");
    let r = analyze_fn(&ix, &img, TEXT, None, cfg);
    let va = |v: &[u32]| v.iter().map(|&p| BASE + p as u64).collect();
    (r.status, va(&r.exact), va(&r.derived))
}

fn run_with(
    code: &[u8],
    roots: &[u32],
    tweak: impl FnOnce(&mut Vec<u8>),
) -> (Status, Vec<u64>, Vec<u64>) {
    let img = image(code, roots, tweak);
    let ix = Index::parse(BASE, &img).expect("index");
    let r = analyze_fn(
        &ix,
        &img,
        TEXT,
        None,
        &Config {
            derived: true,
            temporal: true,
            save_slots: true,
            max_insts: 8192,
        },
    );
    let va = |v: &[u32]| v.iter().map(|&p| BASE + p as u64).collect();
    (r.status, va(&r.exact), va(&r.derived))
}

/// PCs of each instruction of `code` (assembled at `.text+0`).
fn pcs(code: &[u8]) -> Vec<u64> {
    Decoder::with_ip(32, code, BASE + TEXT as u64, DecoderOptions::NONE)
        .into_iter()
        .map(|i| i.ip())
        .collect()
}

fn proven(code: &[u8], exact: &[u64], derived: &[u64]) -> Vec<usize> {
    pcs(code)
        .iter()
        .enumerate()
        .filter(|(_, p)| exact.contains(p) || derived.contains(p))
        .map(|(k, _)| k)
        .collect()
}

#[test]
fn standard_ebp_frame_slots_proven_caller_args_never() {
    let code = asm(|a| {
        a.push(ebp).unwrap(); // 0 writes Base-4
        a.mov(ebp, esp).unwrap(); // 1
        a.sub(esp, 0x10).unwrap(); // 2
        a.mov(dword_ptr(ebp - 4), eax).unwrap(); // 3 local
        a.mov(eax, dword_ptr(ebp - 8)).unwrap(); // 4 local
        a.mov(ecx, dword_ptr(ebp + 8)).unwrap(); // 5 caller arg: never
        a.mov(edx, dword_ptr(ebp + 4)).unwrap(); // 6 return address: never
        a.mov(dword_ptr(esp - 4), eax).unwrap(); // 7 below esp: never
        a.mov(esp, ebp).unwrap(); // 8
        a.pop(ebp).unwrap(); // 9 reads Base-4
        a.ret().unwrap(); // 10
    });
    let (s, e, d) = run(&code);
    assert_eq!(s, Status::Private);
    assert_eq!(proven(&code, &e, &d), vec![0, 3, 4, 9]);
    assert!(d.is_empty());
}

#[test]
fn frameless_esp_slots_proven() {
    let code = asm(|a| {
        a.push(esi).unwrap(); // 0
        a.sub(esp, 0x20).unwrap(); // 1  esp = -0x24
        a.mov(dword_ptr(esp + 4), eax).unwrap(); // 2
        a.movsd_2(qword_ptr(esp + 0x10), xmm0).unwrap(); // 3 (8 bytes)
        a.mov(eax, dword_ptr(esp + 0x24)).unwrap(); // 4 return address
        a.mov(eax, dword_ptr(esp + 0x28)).unwrap(); // 5 argument
        a.mov(eax, dword_ptr(esp + 0x20)).unwrap(); // 6 saved esi (own frame)
        a.add(esp, 0x20).unwrap(); // 7
        a.pop(esi).unwrap(); // 8
        a.ret().unwrap(); // 9
    });
    let (s, e, d) = run(&code);
    assert_eq!(s, Status::Private);
    assert_eq!(proven(&code, &e, &d), vec![0, 2, 3, 6, 8]);
}

#[test]
fn realigned_frame_like_w_fp64() {
    let code = asm(|a| {
        a.push(ebp).unwrap(); // 0
        a.mov(ebp, esp).unwrap(); // 1
        a.push(ebx).unwrap(); // 2
        a.push(esi).unwrap(); // 3
        a.and(esp, -16).unwrap(); // 4
        a.sub(esp, 0x40).unwrap(); // 5  esp = Al(-0x40)
        a.movaps(xmmword_ptr(esp + 0x10), xmm0).unwrap(); // 6
        a.mov(dword_ptr(esp + 0x3c), eax).unwrap(); // 7 last aligned slot
        a.mov(eax, dword_ptr(esp + 0x40)).unwrap(); // 8 Al(0): alignment gap, unproven
        a.mov(eax, dword_ptr(ebp + 8)).unwrap(); // 9 caller arg: never
        a.mov(eax, dword_ptr(ebp - 8)).unwrap(); // 10 saved ebx: Base-8 >= esp ub
        a.lea(esp, ptr(ebp - 8)).unwrap(); // 11
        a.pop(esi).unwrap(); // 12
        a.pop(ebx).unwrap(); // 13
        a.pop(ebp).unwrap(); // 14
        a.ret().unwrap(); // 15
    });
    let (s, e, d) = run(&code);
    assert_eq!(s, Status::Private);
    assert_eq!(proven(&code, &e, &d), vec![0, 2, 3, 6, 7, 10, 12, 13, 14]);
}

/// `lea eax,[ebp-0x20]; push 0x10; push src; push eax; call memcpy; add esp,0xc`.
fn memcpy_call(a: &mut CodeAssembler, thunk: u64, add: bool) {
    a.lea(eax, ptr(ebp - 0x20)).unwrap();
    a.push(0x10).unwrap();
    a.push(0x40_2500).unwrap();
    a.push(eax).unwrap();
    a.call(thunk).unwrap();
    if add {
        a.add(esp, 0xc).unwrap();
    }
}

#[test]
fn cdecl_nocapture_memcpy_keeps_frame_private() {
    let code = asm(|a| {
        a.push(ebp).unwrap();
        a.mov(ebp, esp).unwrap();
        a.sub(esp, 0x20).unwrap();
        memcpy_call(a, T_MEMCPY, true);
        a.mov(ecx, dword_ptr(ebp - 0x10)).unwrap(); // proven after the call
        a.xor(eax, eax).unwrap(); // memcpy returned the frame pointer
        a.leave().unwrap();
        a.ret().unwrap();
    });
    let (s, e, d) = run(&code);
    assert_eq!(s, Status::Private);
    let p = pcs(&code);
    assert!(e.contains(&p[9]), "slot read after memcpy is proven");
    // Same through `call [slot]`.
    let code = asm(|a| {
        a.push(ebp).unwrap();
        a.mov(ebp, esp).unwrap();
        a.sub(esp, 0x20).unwrap();
        a.lea(eax, ptr(ebp - 0x20)).unwrap();
        a.push(0x10).unwrap();
        a.push(eax).unwrap();
        a.call(dword_ptr(SLOT_MEMCPY)).unwrap();
        a.add(esp, 8).unwrap();
        a.mov(ecx, dword_ptr(ebp - 0x10)).unwrap();
        a.xor(eax, eax).unwrap();
        a.leave().unwrap();
        a.ret().unwrap();
    });
    assert_eq!(run(&code).0, Status::Private);
    let _ = d;
}

#[test]
fn frame_pointer_to_unknown_or_uncleaned_call_escapes() {
    // Pushed frame pointers are tracked: a CRT `Cdecl` import (malloc) or a
    // local callee that keeps its argument escapes at the call; memcpy with
    // the cleanup deferred to `leave` is fine once `eax` (which holds
    // memcpy's returned frame destination) is cleared before `ret`.
    for (thunk, add, clear_eax, want) in [
        (T_MALLOC, true, true, Status::Escaped(Escape::Call)),
        (F_KEEP, true, true, Status::Escaped(Escape::Call)),
        (T_MEMCPY, false, false, Status::Escaped(Escape::Return)),
        (T_MEMCPY, false, true, Status::Private),
    ] {
        let code = asm(|a| {
            a.push(ebp).unwrap();
            a.mov(ebp, esp).unwrap();
            a.sub(esp, 0x20).unwrap();
            memcpy_call(a, thunk, add);
            a.mov(ecx, dword_ptr(ebp - 0x10)).unwrap();
            if clear_eax {
                a.xor(eax, eax).unwrap();
            }
            a.leave().unwrap();
            a.ret().unwrap();
        });
        let (s, e, d) = run(&code);
        assert_eq!(s, want, "callee {thunk:#x} add {add} clear_eax {clear_eax}");
        if let Status::Escaped(k) = want {
            // Whole-frame: nothing. Flow-sensitive: the slot read after an
            // escaping call is not proven; before an escaping `ret` it is.
            let (_, we, wd) = run_cfg(&code, &Config::WHOLE_FRAME);
            assert!(we.is_empty() && wd.is_empty());
            let read = pcs(&code)[if add { 9 } else { 8 }];
            assert_eq!(e.contains(&read) || d.contains(&read), k == Escape::Return);
            assert!(e.contains(&pcs(&code)[0]), "push ebp before any escape");
        }
    }
    // Frame pointer in a register at an unknown call (fastcall / thiscall).
    let code = asm(|a| {
        a.sub(esp, 0x10).unwrap();
        a.lea(ecx, ptr(esp + 4)).unwrap();
        a.call(dword_ptr(SLOT_SLEEP)).unwrap();
        a.add(esp, 0x10).unwrap();
        a.ret().unwrap();
    });
    assert_eq!(run(&code).0, Status::Escaped(Escape::Call));
}

#[test]
fn memcpy_result_stays_tainted() {
    let code = asm(|a| {
        a.push(ebp).unwrap();
        a.mov(ebp, esp).unwrap();
        a.sub(esp, 0x20).unwrap();
        memcpy_call(a, T_MEMCPY, true);
        a.mov(dword_ptr(G), eax).unwrap(); // memcpy returns its frame dest
        a.leave().unwrap();
        a.ret().unwrap();
    });
    assert_eq!(run(&code).0, Status::Escaped(Escape::Store));
}

#[test]
fn seh_install_through_fs_is_a_handler() {
    // push ebp; mov ebp,esp; push -1; mov eax,fs:[0]; push eax; mov fs:[0],esp; ...
    let mut code = asm(|a| {
        a.push(ebp).unwrap();
        a.mov(ebp, esp).unwrap();
        a.push(-1).unwrap();
    });
    code.extend_from_slice(&[0x64, 0xa1, 0, 0, 0, 0, 0x50, 0x64, 0x89, 0x25, 0, 0, 0, 0]);
    code.extend_from_slice(&[0x8b, 0x45, 0xf8, 0xc9, 0xc3]); // mov eax,[ebp-8]; leave; ret
    assert_eq!(run(&code).0, Status::Escaped(Escape::Handler));
    // `push fs` / `mov fs, ax` too; reading fs:[0x18] alone is fine.
    for bytes in [&[0x0f, 0xa0, 0x58, 0xc3][..], &[0x8e, 0xe0, 0xc3]] {
        assert_eq!(run(bytes).0, Status::Escaped(Escape::Handler));
    }
    let code = [
        0x64, 0xa1, 0x18, 0, 0, 0, 0x83, 0xec, 4, 0x89, 0x04, 0x24, 0x83, 0xc4, 4, 0xc3,
    ];
    let (s, e, _) = run(&code);
    assert_eq!(s, Status::Private);
    assert_eq!(e, vec![BASE + 0x1009]);
}

#[test]
fn frame_pointer_to_heap_returned_or_pushed_escapes() {
    let heap = asm(|a| {
        a.sub(esp, 0x10).unwrap();
        a.lea(eax, ptr(esp + 4)).unwrap();
        a.mov(dword_ptr(G), eax).unwrap();
        a.add(esp, 0x10).unwrap();
        a.ret().unwrap();
    });
    assert_eq!(run(&heap).0, Status::Escaped(Escape::Store));
    let ret = asm(|a| {
        a.sub(esp, 0x10).unwrap();
        a.lea(eax, ptr(esp + 4)).unwrap();
        a.add(esp, 0x10).unwrap();
        a.ret().unwrap();
    });
    assert_eq!(run(&ret).0, Status::Escaped(Escape::Return));
    // `push esp; pop eax`: the pushed frame address is tracked and comes
    // back tainted.
    let push_esp = asm(|a| {
        a.push(esp).unwrap();
        a.pop(eax).unwrap();
        a.mov(dword_ptr(G), eax).unwrap();
        a.ret().unwrap();
    });
    assert_eq!(run(&push_esp).0, Status::Escaped(Escape::Store));
    let push_esp = asm(|a| {
        a.push(esp).unwrap();
        a.pop(eax).unwrap();
        a.xor(eax, eax).unwrap();
        a.ret().unwrap();
    });
    assert_eq!(run(&push_esp).0, Status::Private);
    // Read back through memory while still pushed.
    let reload = asm(|a| {
        a.push(esp).unwrap();
        a.mov(ecx, dword_ptr(esp)).unwrap();
        a.mov(dword_ptr(G), ecx).unwrap();
        a.pop(eax).unwrap();
        a.xor(eax, eax).unwrap();
        a.ret().unwrap();
    });
    assert_eq!(run(&reload).0, Status::Escaped(Escape::Store));
    // Still pushed at `ret`: lands in the caller's frame.
    let left = asm(|a| {
        a.lea(eax, ptr(esp - 8)).unwrap();
        a.push(eax).unwrap();
        a.add(esp, 4).unwrap();
        a.xor(eax, eax).unwrap();
        a.ret().unwrap();
    });
    assert_eq!(run(&left).0, Status::Private);
    let xmm = asm(|a| {
        a.lea(eax, ptr(esp - 4)).unwrap();
        a.movd(xmm0, eax).unwrap();
        a.xor(eax, eax).unwrap();
        a.ret().unwrap();
    });
    assert_eq!(run(&xmm).0, Status::Escaped(Escape::NonGpr));
}

/// Victim at `.text+0`: a loop body we want proven.
fn victim(a: &mut CodeAssembler) {
    let mut top = a.create_label();
    a.sub(esp, 0x10).unwrap(); // 0
    a.set_label(&mut top).unwrap();
    a.mov(dword_ptr(esp + 4), eax).unwrap(); // 3: the interior target
    a.dec(ecx).unwrap();
    a.jne(top).unwrap();
    a.add(esp, 0x10).unwrap();
    a.ret().unwrap();
}

#[test]
fn interior_entries_bail() {
    let code = asm(victim);
    assert_eq!(run(&code).0, Status::Private, "control");
    // A relocated pointer to the interior.
    assert_eq!(
        run_with(&code, &[TEXT, TEXT + 3], |_| {}).0,
        Status::Bailed(Bail::InteriorEntry)
    );
    // rel32 jmp / call into the interior from another function far away.
    for op in [0xe9u8, 0xe8] {
        let r = run_with(&code, &[TEXT], |img| {
            let src = 0x1800usize;
            img[src] = op;
            let d = (TEXT + 3).wrapping_sub(src as u32 + 5);
            img[src + 1..src + 5].copy_from_slice(&d.to_le_bytes());
        });
        assert_eq!(r.0, Status::Bailed(Bail::InteriorEntry), "rel32 {op:#x}");
    }
    // rel8 from a preceding function (root at .text+0, victim at +0x10).
    let mut code2 = vec![0xc3u8];
    code2.extend_from_slice(&[0xcc; 15]);
    code2.extend_from_slice(&asm(victim)[..]);
    let img = image(&code2, &[TEXT, TEXT + 0x10], |img| {
        // root: `jmp short victim+3` instead of `ret`.
        img[TEXT as usize] = 0xeb;
        img[TEXT as usize + 1] = (0x10 + 3 - 2) as u8;
    });
    let ix = Index::parse(BASE, &img).unwrap();
    let cfg = Config {
        derived: true,
        temporal: true,
        save_slots: true,
        max_insts: 8192,
    };
    let r = analyze_fn(&ix, &img, TEXT + 0x10, None, &cfg);
    assert_eq!(r.status, Status::Bailed(Bail::InteriorEntry));
    // Control: the same layout without the jump stays private.
    let img = image(&code2, &[TEXT, TEXT + 0x10], |_| {});
    let ix = Index::parse(BASE, &img).unwrap();
    assert_eq!(
        analyze_fn(&ix, &img, TEXT + 0x10, None, &cfg).status,
        Status::Private
    );
    // A call from inside the function to its own interior.
    let code = asm(|a| {
        let mut l = a.create_label();
        let mut out = a.create_label();
        a.sub(esp, 0x10).unwrap();
        a.set_label(&mut l).unwrap();
        a.mov(dword_ptr(esp + 4), eax).unwrap();
        a.test(eax, eax).unwrap();
        a.je(out).unwrap();
        a.call(l).unwrap();
        a.set_label(&mut out).unwrap();
        a.add(esp, 0x10).unwrap();
        a.ret().unwrap();
    });
    assert_eq!(run(&code).0, Status::Bailed(Bail::InteriorEntry));
}

#[test]
fn unbalanced_dynamic_and_atomic_frames() {
    // ret with a known, wrong esp.
    assert_eq!(
        run(&asm(|a| {
            a.push(eax).unwrap();
            a.ret().unwrap();
        }))
        .0,
        Status::Bailed(Bail::UnbalancedRet)
    );
    // alloca: esp unknown afterwards; ebp slots still proven, esp slots not.
    let code = asm(|a| {
        a.push(ebp).unwrap(); // 0
        a.mov(ebp, esp).unwrap(); // 1
        a.sub(esp, 8).unwrap(); // 2
        a.sub(esp, eax).unwrap(); // 3 alloca
        a.mov(dword_ptr(esp), ecx).unwrap(); // 4 esp unknown: no
        a.mov(dword_ptr(ebp - 8), ecx).unwrap(); // 5 needs esp: no
        a.leave().unwrap(); // 6
        a.ret().unwrap(); // 7
    });
    let (s, e, d) = run(&code);
    assert_eq!(s, Status::Private);
    assert_eq!(proven(&code, &e, &d), vec![0]);
    // lock on the frame escapes; MSVC's `lock or [esp], 0` fence does not (and is never proven).
    let locked = asm(|a| {
        a.sub(esp, 8).unwrap();
        a.lock().add(dword_ptr(esp), eax).unwrap();
        a.add(esp, 8).unwrap();
        a.ret().unwrap();
    });
    assert_eq!(run(&locked).0, Status::Escaped(Escape::Atomic));
    let xchg = asm(|a| {
        a.sub(esp, 8).unwrap();
        a.xchg(dword_ptr(esp), eax).unwrap();
        a.add(esp, 8).unwrap();
        a.ret().unwrap();
    });
    assert_eq!(run(&xchg).0, Status::Escaped(Escape::Atomic));
    let fence = asm(|a| {
        a.sub(esp, 8).unwrap(); // 0
        a.lock().or(dword_ptr(esp), 0).unwrap(); // 1
        a.mov(dword_ptr(esp + 4), eax).unwrap(); // 2
        a.bt(dword_ptr(esp), eax).unwrap(); // 3 bit offset can leave the slot
        a.bts(dword_ptr(esp), 3).unwrap(); // 4 immediate form is fine
        a.add(esp, 8).unwrap(); // 5
        a.ret().unwrap(); // 6
    });
    let (s, e, d) = run(&fence);
    assert_eq!(s, Status::Private);
    assert_eq!(proven(&fence, &e, &d), vec![2, 4]);
}

#[test]
fn callee_esp_effects_tracked() {
    // stdcall local `ret 4`: esp is restored and later slots stay exact;
    // the pushed argument (callee-owned) is not relaxed.
    let code = asm(|a| {
        a.sub(esp, 0x10).unwrap(); // 0
        a.push(1).unwrap(); // 1
        a.call(F_STD4).unwrap(); // 2
        a.mov(dword_ptr(esp + 8), eax).unwrap(); // 3
        a.add(esp, 0x10).unwrap(); // 4
        a.ret().unwrap(); // 5
    });
    let (s, e, d) = run(&code);
    assert_eq!(s, Status::Private);
    assert_eq!(proven(&code, &e, &d), vec![3]);
    // Unknown stdcall import: esp unknown after it; the pushed argument slot is excluded.
    let code = asm(|a| {
        a.sub(esp, 0x10).unwrap(); // 0
        a.mov(dword_ptr(esp + 8), eax).unwrap(); // 1
        a.push(1).unwrap(); // 2 Sleep's argument: excluded
        a.call(dword_ptr(SLOT_SLEEP)).unwrap(); // 3
        a.mov(dword_ptr(esp + 8), eax).unwrap(); // 4 esp unknown
        a.add(esp, 0x10).unwrap(); // 5
        a.ret().unwrap(); // 6
    });
    let (s, e, d) = run(&code);
    assert_eq!(s, Status::Private);
    assert_eq!(proven(&code, &e, &d), vec![1]);
}

#[test]
fn derived_pointer_into_frame() {
    let code = asm(|a| {
        a.sub(esp, 0x40).unwrap(); // 0
        a.lea(esi, ptr(esp + 0x10)).unwrap(); // 1
        a.mov(eax, dword_ptr(esi + edx * 4)).unwrap(); // 2 derived
        a.mov(dword_ptr(esi + 4), eax).unwrap(); // 3 exact
        a.add(esp, 0x40).unwrap(); // 4
        a.xor(esi, esi).unwrap(); // 5
        a.ret().unwrap(); // 6
    });
    let (s, e, d) = run(&code);
    assert_eq!(s, Status::Private);
    let p = pcs(&code);
    assert_eq!(d, vec![p[2]]);
    assert_eq!(e, vec![p[3]]);
    let img = image(&code, &[TEXT], |_| {});
    let ix = Index::parse(BASE, &img).unwrap();
    let r = analyze_fn(
        &ix,
        &img,
        TEXT,
        Some(TEXT + 4),
        &Config {
            derived: false,
            temporal: true,
            save_slots: true,
            max_insts: 100,
        },
    );
    assert!(r.derived.is_empty() && r.exact.len() == 1);
    // One-byte ranges: a decode starting inside a proven instruction is never relaxed.
    let (fr, _) = r.ranges(BASE);
    assert_eq!(fr, vec![AddrRange::new(p[3], p[3] + 1)]);
}

#[test]
fn gaps_and_noreturn_padding() {
    // Data between blocks: not explained -> Gap.
    let code = asm(|a| {
        let mut l = a.create_label();
        a.sub(esp, 8).unwrap();
        a.jmp(l).unwrap();
        a.db(&[0x12, 0x34, 0x56]).unwrap();
        a.set_label(&mut l).unwrap();
        a.add(esp, 8).unwrap();
        a.ret().unwrap();
    });
    assert_eq!(run(&code).0, Status::Bailed(Bail::Gap));
    // Same gap as int3/nop padding is fine.
    let code = asm(|a| {
        let mut l = a.create_label();
        a.sub(esp, 8).unwrap();
        a.jmp(l).unwrap();
        a.db(&[0xcc, 0x90, 0x8b, 0xff, 0x8d, 0x76, 0x00]).unwrap();
        a.set_label(&mut l).unwrap();
        a.mov(dword_ptr(esp), eax).unwrap();
        a.add(esp, 8).unwrap();
        a.ret().unwrap();
    });
    let (s, e, _) = run(&code);
    assert_eq!(s, Status::Private);
    assert_eq!(e.len(), 1);
}

#[test]
fn index_gating() {
    let code = asm(victim);
    let ok = image(&code, &[TEXT], |_| {});
    assert!(Index::parse(BASE, &ok).is_some());
    // Writable code section.
    let w = image(&code, &[TEXT], |img| p32(img, 0x98 + 224 + 36, 0xe000_0020));
    assert!(Index::parse(BASE, &w).is_none());
    // Relocations stripped / absent: indexed only at the fixed `ImageBase`.
    let s = image(&code, &[TEXT], |img| img[0x96] |= 1);
    let ix = Index::parse(BASE, &s).unwrap();
    assert!(ix.fixed && ix.relocs == 0);
    assert!(Index::parse(BASE + 0x1_0000, &s).is_none());
    let n = image(&code, &[TEXT], |img| p32(img, 0x98 + 96 + 40, 0));
    assert!(Index::parse(BASE, &n).is_some_and(|ix| ix.fixed));
    assert!(Index::parse(BASE + 0x1_0000, &n).is_none());
    // Relocatable images keep `.reloc` and never scan.
    let ix = Index::parse(BASE, &ok).unwrap();
    assert!(!ix.fixed && ix.ptrs.is_empty());
    // PE32+ / AMD64.
    let x = image(&code, &[TEXT], |img| {
        img[0x84..0x86].copy_from_slice(&0x8664u16.to_le_bytes())
    });
    assert!(Index::parse(BASE, &x).is_none());
    // Imports classified by DLL: CRT memcpy/malloc yes, KERNEL32 no.
    let ix = Index::parse(BASE, &ok).unwrap();
    assert_eq!(ix.import(SLOT_MEMCPY), Import::NoCapture);
    assert_eq!(ix.import(SLOT_MALLOC), Import::Cdecl);
    assert_eq!(ix.import(SLOT_SLEEP), Import::Other);
}

#[test]
fn eh_frame_lsda_marks_handler() {
    // CIE "zPLR" (personality absptr, LSDA absptr, FDE pcrel|sdata4) + one FDE with LSDA.
    let mut img = vec![0u8; 0x200];
    let cie: &[u8] = &[
        1, b'z', b'P', b'L', b'R', 0, 1, 0x7c, 8, 7, 0x00, 0, 0, 0, 0, 0x00, 0x1b, 0, 0, 0,
    ];
    p32(&mut img, 0x100, cie.len() as u32 + 4);
    p32(&mut img, 0x104, 0);
    put(&mut img, 0x108, cie);
    let f = 0x108 + cie.len();
    // FDE: length, CIE pointer, pc_begin (pcrel), range, aug len, lsda.
    p32(&mut img, f, 4 + 4 + 4 + 1 + 4);
    p32(&mut img, f + 4, (f + 4 - 0x100) as u32);
    let pc_begin_field = (BASE as u32) + f as u32 + 8;
    p32(
        &mut img,
        f + 8,
        (BASE as u32 + 0x40).wrapping_sub(pc_begin_field),
    );
    p32(&mut img, f + 12, 0x20);
    img[f + 16] = 4;
    p32(&mut img, f + 17, 0x0040_9000);
    let end = f + 21;
    let r = parse_eh_frame(&img, BASE, 0x100, end as u32).unwrap();
    assert_eq!(r, vec![(0x40, 0x60)]);
    // No LSDA -> nothing.
    p32(&mut img, f + 17, 0);
    assert!(
        parse_eh_frame(&img, BASE, 0x100, end as u32)
            .unwrap()
            .is_empty()
    );
}

#[test]
fn analyze_pc_finds_anchor_and_grows_verified_set() {
    // root at +0 calls a non-root function at +0x20 whose frame is private.
    let mut code = asm(|a| {
        a.call(BASE + TEXT as u64 + 0x20).unwrap();
        a.ret().unwrap();
    });
    code.resize(0x20, 0xcc);
    code.extend(
        CodeAssembler::new(32)
            .map(|mut a| {
                a.sub(esp, 8).unwrap();
                a.mov(dword_ptr(esp), eax).unwrap();
                a.add(esp, 8).unwrap();
                a.ret().unwrap();
                a.assemble(BASE + TEXT as u64 + 0x20).unwrap()
            })
            .unwrap(),
    );
    let img = image(&code, &[TEXT], |_| {});
    let ix = Index::parse(BASE, &img).unwrap();
    let mut m = Module::new(
        ix,
        Config {
            derived: true,
            temporal: true,
            save_slots: true,
            max_insts: 1000,
        },
    );
    let inner = BASE + TEXT as u64 + 0x23;
    // Not reachable from a verified anchor yet.
    assert!(m.analyze_pc(&img, inner).is_none_or(|r| r.exact.is_empty()));
    let _ = m.analyze_pc(&img, BASE + TEXT as u64);
    assert!(m.verified.contains(&(TEXT + 0x20)));
    let r = m.analyze_pc(&img, inner).unwrap();
    assert_eq!(r.status, Status::Private);
    assert_eq!(r.exact, vec![TEXT + 0x23]);
}

/// Barrier census of every loop head of the hot `tb.exe` workloads under the
/// WoW64 options, with and without i386 frame proofs (the `i386probe` counts:
/// `dmb` and acquire/release accesses, decoded from the AArch64 words).
#[test]
#[ignore = "needs the transbench win-i686 tb.exe"]
fn probe_tb_exe() {
    let f = std::fs::read(tb()).unwrap();
    let (base, img) = map_file(&f).unwrap();
    let ix = Index::parse(base, &img).unwrap();
    let fns: Vec<(String, u32)> = [
        ("w_fp64", 0x10e70u32),
        ("w_vec", 0x12190),
        ("w_sse", 0x17a70),
        ("w_fp32", 0x11490),
        ("w_int", 0x12ce0),
        ("w_lz4", 0x10a40),
        ("w_stores", 0x15bf0),
    ]
    .iter()
    .map(|&(n, r)| (String::from(n), r))
    .collect();
    probe(&img, base, &ix, &fns);
}

#[test]
fn sixteen_bit_addressing_is_never_a_frame_slot() {
    // push ebp; mov ebp,esp; sub esp,8; mov ax,[bp-4] (67 66 8b 46 fc); mov [ebp-4],eax; leave; ret
    let code = [
        0x55, 0x89, 0xe5, 0x83, 0xec, 0x08, 0x67, 0x66, 0x8b, 0x46, 0xfc, 0x89, 0x45, 0xfc, 0xc9,
        0xc3,
    ];
    let (s, e, d) = run(&code);
    assert_eq!(s, Status::Private);
    let p = pcs(&code);
    assert!(
        !e.contains(&p[3]) && !d.contains(&p[3]),
        "[bp-4] is not [ebp-4]"
    );
    assert!(e.contains(&p[4]));
}

// ------------------------------------------------------------ fixed-base PE32

/// A fixed-base image (`RELOCS_STRIPPED`, no `.reloc`) with `code` at
/// `.text+0`, which is also the entry point.
fn fixed(code: &[u8], tweak: impl FnOnce(&mut Vec<u8>)) -> Vec<u8> {
    image(code, &[], |img| {
        img[0x96] |= 1;
        p32(img, 0x98 + 96 + 40, 0);
        p32(img, 0x98 + 96 + 44, 0);
        p32(img, 0x98 + 16, TEXT);
        tweak(img);
    })
}

fn status_at(img: &[u8], rva: u32) -> Status {
    let ix = Index::parse(BASE, img).expect("fixed index");
    assert!(ix.fixed);
    analyze_fn(&ix, img, rva, None, &CFG).status
}

/// Neighbour function at `.text+0x100`, a root through an aligned `.rdata`
/// pointer and `int3` padding before it.
const NB: u32 = TEXT + 0x100;

fn neighbour(img: &mut [u8], code: &[u8]) {
    img[NB as usize - 16..NB as usize].fill(0xcc);
    put(img, NB as usize, code);
    p32(img, 0x2400, BASE as u32 + NB);
}

/// Victim interior target `.text+3` as a little-endian VA.
const INNER: u32 = BASE as u32 + TEXT + 3;

#[test]
fn fixed_base_victim_proven_from_entry_point() {
    let code = asm(victim);
    let img = fixed(&code, |_| {});
    let ix = Index::parse(BASE, &img).unwrap();
    assert!(ix.roots.contains(&TEXT));
    let r = analyze_fn(&ix, &img, TEXT, None, &CFG);
    assert_eq!(r.status, Status::Private);
    assert_eq!(r.exact, vec![TEXT + 3]);
}

#[test]
fn fixed_base_data_pointers_into_interior_bail() {
    let code = asm(victim);
    // vtable / callback table entry (aligned) and packed-struct field (unaligned).
    for at in [0x2800usize, 0x2801, 0x2802, 0x2803] {
        let img = fixed(&code, |img| p32(img, at, INNER));
        assert_eq!(
            status_at(&img, TEXT),
            Status::Bailed(Bail::InteriorEntry),
            "pointer at .rdata+{:#x}",
            at - 0x2000
        );
    }
    // Pointer to the entry itself is fine.
    let img = fixed(&code, |img| p32(img, 0x2800, BASE as u32 + TEXT));
    assert_eq!(status_at(&img, TEXT), Status::Private);
}

#[test]
fn fixed_base_code_pointers_into_interior_bail() {
    let code = asm(victim);
    // `push offset victim+3` in a neighbour root, and in code no root reaches.
    let push = |a: &mut CodeAssembler| {
        a.push(INNER as i32).unwrap();
        a.call(dword_ptr(SLOT_SLEEP)).unwrap();
        a.ret().unwrap();
    };
    let nb = CodeAssembler::new(32)
        .and_then(|mut a| {
            push(&mut a);
            a.assemble(BASE + NB as u64)
        })
        .unwrap();
    let img = fixed(&code, |img| neighbour(img, &nb));
    assert!(Index::parse(BASE, &img).unwrap().roots.contains(&NB));
    assert_eq!(status_at(&img, TEXT), Status::Bailed(Bail::InteriorEntry));
    let img = fixed(&code, |img| put(img, 0x1301, &nb));
    assert_eq!(status_at(&img, TEXT), Status::Bailed(Bail::InteriorEntry));
    // The function's own `mov eax, offset victim+3` / `mov eax, [victim+3]`.
    for own in [0xb8u8, 0xa1] {
        let mut code = asm(victim);
        let ret = code.len() - 1;
        code.splice(ret..ret, [own].into_iter().chain(INNER.to_le_bytes()));
        let img = fixed(&code, |_| {});
        assert_eq!(status_at(&img, TEXT), Status::Bailed(Bail::InteriorEntry));
    }
    // A switch table in `.text` after the neighbour's `ret` (aligned data).
    let nb = [0x31, 0xc0, 0xc3]; // xor eax,eax; ret
    let img = fixed(&code, |img| {
        neighbour(img, &nb);
        p32(img, NB as usize + 4, INNER);
    });
    assert_eq!(status_at(&img, TEXT), Status::Bailed(Bail::InteriorEntry));
}

#[test]
fn fixed_base_false_hits_inside_neighbour_code_are_dropped() {
    let code = asm(victim);
    // `add edx,[eax]; inc eax; add al,al` = 03 10 40 00 c0: the bytes of
    // `victim+3` across three instructions, not an operand field.
    let nb = [0x55, 0x03, 0x10, 0x40, 0x00, 0xc0, 0x5d, 0xc3];
    let img = fixed(&code, |img| neighbour(img, &nb));
    assert_eq!(status_at(&img, TEXT), Status::Private);
    // `push 0xfffe..e8; call eax`: an `E8` byte whose rel32 reaches
    // `victim+7` (`dec ecx`), inside a `push imm32` the neighbour's descent
    // decodes. (A byte-scan call target also counts as a function entry for
    // `is_entry`, so a hit on the loop head `victim+3` would still cut the
    // back edge: conservative.)
    let s = NB + 1;
    let bytes = |s: u32| {
        let rel = (TEXT + 7).wrapping_sub(s + 5).to_le_bytes();
        assert_eq!(rel[3], 0xff);
        [
            0x68, 0xe8, rel[0], rel[1], rel[2], 0xff, 0xd0, 0x83, 0xc4, 0x04, 0xc3,
        ]
    };
    let img = fixed(&code, |img| neighbour(img, &bytes(s)));
    let ix = Index::parse(BASE, &img).unwrap();
    assert!(
        ix.rel32
            .iter()
            .any(|h| h.0 == TEXT + 7 && h.1 & !CALL_BIT == s)
    );
    assert_eq!(status_at(&img, TEXT), Status::Private);
    // Control: the same bytes where no root reaches them still bail.
    let img = fixed(&code, |img| put(img, 0x1301, &bytes(0x1302)));
    assert_eq!(status_at(&img, TEXT), Status::Bailed(Bail::InteriorEntry));
}

#[test]
fn fixed_base_escapes_and_bails_unchanged() {
    // SEH through fs:[0], frame pointer to a global, `push eax; ret`.
    let mut seh = asm(|a| {
        a.push(ebp).unwrap();
        a.mov(ebp, esp).unwrap();
        a.push(-1).unwrap();
    });
    seh.extend_from_slice(&[0x64, 0xa1, 0, 0, 0, 0, 0x50, 0x64, 0x89, 0x25, 0, 0, 0, 0]);
    seh.extend_from_slice(&[0x8b, 0x45, 0xf8, 0xc9, 0xc3]);
    assert_eq!(
        status_at(&fixed(&seh, |_| {}), TEXT),
        Status::Escaped(Escape::Handler)
    );
    let store = asm(|a| {
        a.sub(esp, 0x10).unwrap();
        a.lea(eax, ptr(esp + 4)).unwrap();
        a.mov(dword_ptr(G), eax).unwrap();
        a.add(esp, 0x10).unwrap();
        a.ret().unwrap();
    });
    assert_eq!(
        status_at(&fixed(&store, |_| {}), TEXT),
        Status::Escaped(Escape::Store)
    );
    let unbalanced = asm(|a| {
        a.push(eax).unwrap();
        a.ret().unwrap();
    });
    assert_eq!(
        status_at(&fixed(&unbalanced, |_| {}), TEXT),
        Status::Bailed(Bail::UnbalancedRet)
    );
}

#[test]
fn fixed_base_roots_need_a_function_boundary() {
    let code = asm(victim);
    let nb = [0x31, 0xc0, 0xc3];
    // Aligned `.rdata` pointer after `int3` padding: a root.
    let img = fixed(&code, |img| neighbour(img, &nb));
    assert!(Index::parse(BASE, &img).unwrap().roots.contains(&NB));
    // No boundary before it (`mov eax, ...` tail), or an unaligned pointer: not a root.
    let img = fixed(&code, |img| {
        neighbour(img, &nb);
        img[NB as usize - 1] = 0x8b;
    });
    assert!(!Index::parse(BASE, &img).unwrap().roots.contains(&NB));
    let img = fixed(&code, |img| {
        neighbour(img, &nb);
        p32(img, 0x2400, 0);
        p32(img, 0x2405, BASE as u32 + NB);
    });
    assert!(!Index::parse(BASE, &img).unwrap().roots.contains(&NB));
    // `call rel32` target right after `ret`: a root.
    let mut code = asm(victim);
    let call_at = code.len();
    code.push(0xe8);
    code.extend_from_slice(&(NB - (TEXT + call_at as u32 + 5)).to_le_bytes());
    let img = fixed(&code, |img| {
        put(img, NB as usize, &nb);
        img[NB as usize - 1] = 0xc3;
    });
    assert!(Index::parse(BASE, &img).unwrap().roots.contains(&NB));
}

#[test]
fn npad_jump_over_padding_is_not_a_gap() {
    // jmp l; jmp short l; lea esp,[esp+0]; l: ... (MSVC `npad 9`)
    let body = |a: &mut CodeAssembler, short_ok: bool| {
        let mut l = a.create_label();
        a.sub(esp, 8).unwrap();
        a.jmp(l).unwrap();
        a.db(&[0xeb, if short_ok { 0x07 } else { 0x05 }]).unwrap();
        a.db(&[0x8d, 0xa4, 0x24, 0, 0, 0, 0]).unwrap();
        a.set_label(&mut l).unwrap();
        a.mov(dword_ptr(esp), eax).unwrap();
        a.add(esp, 8).unwrap();
        a.ret().unwrap();
    };
    let code = asm(|a| body(a, true));
    assert_eq!(run(&code).0, Status::Private);
    // A short jump that does not land on the next instruction stays a gap.
    let code = asm(|a| body(a, false));
    assert_eq!(run(&code).0, Status::Bailed(Bail::Gap));
}

// ------------------------------------------------ local nocapture & switches

fn asm_at(rva: u32, f: impl FnOnce(&mut CodeAssembler)) -> Vec<u8> {
    let mut a = CodeAssembler::new(32).unwrap();
    f(&mut a);
    a.assemble(BASE + rva as u64).unwrap()
}

/// Put helper `helper` at RVA `at`, run `caller` at `TEXT`, return its status and proofs.
fn run_with_helpers(caller: &[u8], helpers: &[(u32, Vec<u8>)]) -> (Status, Vec<u64>, Vec<u64>) {
    let mut roots = vec![TEXT];
    for &(r, _) in helpers {
        roots.push(r);
    }
    run_with(caller, &roots, |img| {
        for (r, bytes) in helpers {
            put(img, *r as usize, bytes);
        }
    })
}

#[test]
fn local_nocap_leaf_and_nested_helpers_keep_frame_private() {
    const H_MEMCPY: u32 = 0x1800;
    const H_MEMSET: u32 = 0x1840;
    const H_MATH: u32 = 0x1880;
    const H_NEST1: u32 = 0x18c0;
    const H_NEST2: u32 = 0x1900;

    // Local leaf memcpy (cdecl, returns dst in eax).
    let h_memcpy = asm_at(H_MEMCPY, |a| {
        a.push(esi).unwrap();
        a.push(edi).unwrap();
        a.mov(edi, dword_ptr(esp + 12)).unwrap();
        a.mov(esi, dword_ptr(esp + 16)).unwrap();
        a.mov(ecx, dword_ptr(esp + 20)).unwrap();
        a.mov(eax, edi).unwrap();
        a.rep().movsb().unwrap();
        a.pop(edi).unwrap();
        a.pop(esi).unwrap();
        a.ret().unwrap();
    });
    // Local leaf memset (cdecl, returns dst in eax).
    let h_memset = asm_at(H_MEMSET, |a| {
        a.push(edi).unwrap();
        a.mov(edi, dword_ptr(esp + 8)).unwrap();
        a.mov(eax, dword_ptr(esp + 12)).unwrap();
        a.mov(ecx, dword_ptr(esp + 16)).unwrap();
        a.push(edi).unwrap();
        a.rep().stosb().unwrap();
        a.pop(eax).unwrap();
        a.pop(edi).unwrap();
        a.ret().unwrap();
    });
    // Local thiscall x87 math helper (`ecx` = this, `[esp+4]` = src, `ret 4`).
    let h_math = asm_at(H_MATH, |a| {
        a.mov(eax, dword_ptr(esp + 4)).unwrap();
        a.fld(dword_ptr(eax)).unwrap();
        a.fmul(dword_ptr(ecx)).unwrap();
        a.fstp(dword_ptr(ecx)).unwrap();
        a.ret_1(4).unwrap();
    });
    // Depth-2 nested nocap helper: H_NEST1 forwards its thiscall ptr to H_NEST2.
    let h_nest2 = asm_at(H_NEST2, |a| {
        a.mov(eax, dword_ptr(ecx)).unwrap();
        a.add(eax, 1).unwrap();
        a.mov(dword_ptr(ecx), eax).unwrap();
        a.ret().unwrap();
    });
    let h_nest1 = asm_at(H_NEST1, |a| {
        a.call(BASE + H_NEST2 as u64).unwrap();
        a.ret().unwrap();
    });

    // Caller exercises all four helpers, including calling H_MATH while EAX still
    // holds a dead `V::Maybe` returned by H_MEMCPY (tests per-register clean tracking).
    let caller = asm(|a| {
        a.push(ebp).unwrap();
        a.mov(ebp, esp).unwrap();
        a.sub(esp, 0x20).unwrap();
        // Local memset(&local, 0, 16)
        a.push(16).unwrap();
        a.push(0).unwrap();
        a.lea(eax, ptr(ebp - 0x10)).unwrap();
        a.push(eax).unwrap();
        a.call(BASE + H_MEMSET as u64).unwrap();
        a.add(esp, 12).unwrap();
        // Local memcpy(&local2, &local, 16) -> leaves EAX = V::Maybe
        a.push(16).unwrap();
        a.lea(eax, ptr(ebp - 0x10)).unwrap();
        a.push(eax).unwrap();
        a.lea(ecx, ptr(ebp - 0x20)).unwrap();
        a.push(ecx).unwrap();
        a.call(BASE + H_MEMCPY as u64).unwrap();
        a.add(esp, 12).unwrap();
        // Local thiscall x87 math helper (EAX is still V::Maybe, stack arg is clean!)
        a.lea(edx, ptr(ebp - 0x10)).unwrap();
        a.push(edx).unwrap();
        a.lea(ecx, ptr(ebp - 0x20)).unwrap();
        a.call(BASE + H_MATH as u64).unwrap(); // stdcall ret 4 cleans stack arg
        // Depth-2 nested helper
        a.lea(ecx, ptr(ebp - 0x20)).unwrap();
        a.call(BASE + H_NEST1 as u64).unwrap();
        // Proven frame-slot read after all calls; clear frame pointers before `ret`.
        a.mov(eax, dword_ptr(ebp - 0x20)).unwrap();
        a.xor(ecx, ecx).unwrap();
        a.xor(edx, edx).unwrap();
        a.leave().unwrap();
        a.ret().unwrap();
    });
    let (s, exact, _) = run_with_helpers(
        &caller,
        &[
            (H_MEMCPY, h_memcpy),
            (H_MEMSET, h_memset),
            (H_MATH, h_math),
            (H_NEST1, h_nest1),
            (H_NEST2, h_nest2),
        ],
    );
    assert_eq!(s, Status::Private);
    assert!(!exact.is_empty());
}

#[test]
fn local_nocap_adversarial_escapes() {
    const H: u32 = 0x1800;
    const H2: u32 = 0x1880;

    let call_ecx = asm(|a| {
        a.sub(esp, 0x10).unwrap();
        a.lea(ecx, ptr(esp + 4)).unwrap();
        a.call(BASE + H as u64).unwrap();
        a.xor(eax, eax).unwrap();
        a.xor(ecx, ecx).unwrap();
        a.add(esp, 0x10).unwrap();
        a.ret().unwrap();
    });

    // 1. Callee stores arg to global.
    let to_global = asm_at(H, |a| {
        a.mov(dword_ptr(G), ecx).unwrap();
        a.ret().unwrap();
    });
    assert_eq!(
        run_with_helpers(&call_ecx, &[(H, to_global)]).0,
        Status::Escaped(Escape::Call)
    );

    // 2. Callee stores arg to heap (`[ebx]`).
    let to_heap = asm_at(H, |a| {
        a.mov(dword_ptr(ebx), ecx).unwrap();
        a.ret().unwrap();
    });
    assert_eq!(
        run_with_helpers(&call_ecx, &[(H, to_heap)]).0,
        Status::Escaped(Escape::Call)
    );

    // 3. Callee stores arg to `*out` (another pointer arg).
    let to_out = asm_at(H, |a| {
        a.mov(eax, dword_ptr(esp + 4)).unwrap();
        a.mov(edx, dword_ptr(esp + 8)).unwrap();
        a.mov(dword_ptr(eax), edx).unwrap();
        a.ret().unwrap();
    });
    let call_out = asm(|a| {
        a.sub(esp, 0x10).unwrap();
        a.lea(eax, ptr(esp + 4)).unwrap();
        a.push(eax).unwrap();
        a.push(ebx).unwrap();
        a.call(BASE + H as u64).unwrap();
        a.add(esp, 8).unwrap();
        a.xor(eax, eax).unwrap();
        a.add(esp, 0x10).unwrap();
        a.ret().unwrap();
    });
    assert_eq!(
        run_with_helpers(&call_out, &[(H, to_out)]).0,
        Status::Escaped(Escape::Call)
    );

    // 4. Callee returns arg in `eax`: caller must track `eax` as tainted.
    let ret_arg = asm_at(H, |a| {
        a.mov(eax, ecx).unwrap();
        a.ret().unwrap();
    });
    let caller_ret_escape = asm(|a| {
        a.sub(esp, 0x10).unwrap();
        a.lea(ecx, ptr(esp + 4)).unwrap();
        a.call(BASE + H as u64).unwrap();
        a.add(esp, 0x10).unwrap();
        a.ret().unwrap();
    });
    assert_eq!(
        run_with_helpers(&caller_ret_escape, &[(H, ret_arg.clone())]).0,
        Status::Escaped(Escape::Return)
    );
    let caller_store_escape = asm(|a| {
        a.sub(esp, 0x10).unwrap();
        a.lea(ecx, ptr(esp + 4)).unwrap();
        a.call(BASE + H as u64).unwrap();
        a.mov(dword_ptr(G), eax).unwrap();
        a.xor(eax, eax).unwrap();
        a.add(esp, 0x10).unwrap();
        a.ret().unwrap();
    });
    assert_eq!(
        run_with_helpers(&caller_store_escape, &[(H, ret_arg.clone())]).0,
        Status::Escaped(Escape::Store)
    );
    // Clearing `eax` before `ret` keeps it private.
    assert_eq!(
        run_with_helpers(&call_ecx, &[(H, ret_arg)]).0,
        Status::Private
    );

    // 5. Direct self-recursion (benign proves inductively; escaping/own-ptr/
    //    infinite/recursive-return-taint/mutual recursion must still escape).
    let self_rec = asm_at(H, |a| {
        let mut done = a.create_label();
        a.test(eax, eax).unwrap();
        a.jz(done).unwrap();
        a.dec(eax).unwrap();
        a.call(BASE + H as u64).unwrap();
        a.set_label(&mut done).unwrap();
        a.ret().unwrap();
    });
    assert_eq!(
        run_with_helpers(&call_ecx, &[(H, self_rec)]).0,
        Status::Private
    );
    let self_rec_escape = asm_at(H, |a| {
        let mut done = a.create_label();
        a.test(eax, eax).unwrap();
        a.jz(done).unwrap();
        a.dec(eax).unwrap();
        a.call(BASE + H as u64).unwrap();
        a.mov(dword_ptr(G), ecx).unwrap();
        a.set_label(&mut done).unwrap();
        a.ret().unwrap();
    });
    assert_eq!(
        run_with_helpers(&call_ecx, &[(H, self_rec_escape)]).0,
        Status::Escaped(Escape::Call)
    );
    let self_rec_own = asm_at(H, |a| {
        let mut done = a.create_label();
        a.sub(esp, 4).unwrap();
        a.test(eax, eax).unwrap();
        a.jz(done).unwrap();
        a.dec(eax).unwrap();
        a.lea(edx, ptr(esp)).unwrap();
        a.call(BASE + H as u64).unwrap();
        a.set_label(&mut done).unwrap();
        a.add(esp, 4).unwrap();
        a.ret().unwrap();
    });
    assert_eq!(
        run_with_helpers(&call_ecx, &[(H, self_rec_own)]).0,
        Status::Escaped(Escape::Call)
    );
    let self_rec_inf = asm_at(H, |a| {
        a.call(BASE + H as u64).unwrap();
        a.ret().unwrap();
    });
    assert_eq!(
        run_with_helpers(&call_ecx, &[(H, self_rec_inf)]).0,
        Status::Escaped(Escape::Call)
    );
    let self_rec_ret_taint = asm_at(H, |a| {
        let mut base = a.create_label();
        a.test(eax, eax).unwrap();
        a.jz(base).unwrap();
        a.dec(eax).unwrap();
        a.call(BASE + H as u64).unwrap();
        a.mov(eax, ecx).unwrap();
        a.ret().unwrap();
        a.set_label(&mut base).unwrap();
        a.xor(eax, eax).unwrap();
        a.ret().unwrap();
    });
    assert_eq!(
        run_with_helpers(&caller_store_escape, &[(H, self_rec_ret_taint)]).0,
        Status::Escaped(Escape::Store)
    );
    let mut_a = asm_at(H, |a| {
        a.call(BASE + H2 as u64).unwrap();
        a.ret().unwrap();
    });
    let mut_b = asm_at(H2, |a| {
        a.call(BASE + H as u64).unwrap();
        a.ret().unwrap();
    });
    assert_eq!(
        run_with_helpers(&call_ecx, &[(H, mut_a), (H2, mut_b)]).0,
        Status::Escaped(Escape::Call)
    );

    // 6. Indirect call, SEH install, unknown stack delta, unknown import call.
    let indir_call = asm_at(H, |a| {
        a.call(eax).unwrap();
        a.ret().unwrap();
    });
    assert_eq!(
        run_with_helpers(&call_ecx, &[(H, indir_call)]).0,
        Status::Escaped(Escape::Call)
    );
    let mut seh_callee = asm_at(H, |a| {
        a.push(-1).unwrap();
    });
    seh_callee.extend_from_slice(&[0x64, 0x89, 0x25, 0, 0, 0, 0, 0x58, 0xc3]);
    assert_eq!(
        run_with_helpers(&call_ecx, &[(H, seh_callee)]).0,
        Status::Escaped(Escape::Call)
    );
    let dyn_esp = asm_at(H, |a| {
        a.sub(esp, eax).unwrap();
        a.add(esp, eax).unwrap();
        a.ret().unwrap();
    });
    assert_eq!(
        run_with_helpers(&call_ecx, &[(H, dyn_esp)]).0,
        Status::Escaped(Escape::Call)
    );
    let unk_imp = asm_at(H, |a| {
        a.push(0).unwrap();
        a.call(dword_ptr(SLOT_SLEEP)).unwrap();
        a.ret().unwrap();
    });
    assert_eq!(
        run_with_helpers(&call_ecx, &[(H, unk_imp)]).0,
        Status::Escaped(Escape::Call)
    );

    // 7. Adversarial `sub` trick: `xor eax, ecx` produces tainted 0, then `sub ecx, eax`
    // is STILL `ecx` (&local)! Must NOT wash taint to Top.
    let sub_wash = asm_at(H, |a| {
        a.mov(eax, ecx).unwrap();
        a.xor(eax, ecx).unwrap();
        a.sub(ecx, eax).unwrap();
        a.mov(dword_ptr(G), ecx).unwrap();
        a.ret().unwrap();
    });
    assert_eq!(
        run_with_helpers(&call_ecx, &[(H, sub_wash)]).0,
        Status::Escaped(Escape::Call)
    );

    // 8. Adversarial `rep movsd` reading past 4 bytes from callee's own frame to global.
    let rep_callee = asm_at(H, |a| {
        a.push(esi).unwrap();
        a.push(edi).unwrap();
        a.push(ecx).unwrap(); // own slot -12 holds tainted ecx
        a.push(0).unwrap(); // own slot -16 holds 0
        a.mov(esi, esp).unwrap();
        a.mov(edi, G).unwrap();
        a.mov(ecx, 2).unwrap();
        a.rep().movsd().unwrap();
        a.add(esp, 8).unwrap();
        a.pop(edi).unwrap();
        a.pop(esi).unwrap();
        a.ret().unwrap();
    });
    assert_eq!(
        run_with_helpers(&call_ecx, &[(H, rep_callee)]).0,
        Status::Escaped(Escape::Call)
    );

    // 9. Adversarial `rep movsd` in caller reading past 4 bytes from `arg_mask` to global.
    let rep_caller = asm(|a| {
        a.sub(esp, 0x10).unwrap();
        a.lea(eax, ptr(esp + 4)).unwrap();
        a.push(eax).unwrap();
        a.push(0).unwrap();
        a.mov(esi, esp).unwrap();
        a.mov(edi, G).unwrap();
        a.mov(ecx, 2).unwrap();
        a.rep().movsd().unwrap();
        a.add(esp, 0x18).unwrap();
        a.xor(eax, eax).unwrap();
        a.ret().unwrap();
    });
    assert_eq!(run(&rep_caller).0, Status::Escaped(Escape::Store));

    // 10. Adversarial frameless caller with `ebp = &local` calling callee that
    // pushes `ebp` as an argument to `F_KEEP`.
    let push_ebp_capture = asm_at(H, |a| {
        a.push(ebp).unwrap();
        a.xor(ebp, ebp).unwrap();
        a.call(F_KEEP).unwrap();
        a.pop(ebp).unwrap();
        a.ret().unwrap();
    });
    let frameless_ebp = asm(|a| {
        a.sub(esp, 0x10).unwrap();
        a.lea(ebp, ptr(esp + 4)).unwrap();
        a.call(BASE + H as u64).unwrap();
        a.xor(ebp, ebp).unwrap();
        a.add(esp, 0x10).unwrap();
        a.ret().unwrap();
    });
    assert_eq!(
        run_with_helpers(&frameless_ebp, &[(H, push_ebp_capture)]).0,
        Status::Escaped(Escape::Call)
    );

    // 11. Adversarial `memcpy(G, &pushed_arg, 4)` copying a frame pointer out via Import::NoCapture.
    let memcpy_dirty_caller = asm(|a| {
        a.sub(esp, 0x10).unwrap();
        a.lea(eax, ptr(esp + 4)).unwrap();
        a.push(eax).unwrap(); // [esp] = &local
        a.mov(ecx, esp).unwrap(); // ecx = &pushed_arg (dirty!)
        a.push(4).unwrap();
        a.push(ecx).unwrap();
        a.push(G as i32).unwrap();
        a.call(T_MEMCPY).unwrap();
        a.add(esp, 16).unwrap();
        a.xor(eax, eax).unwrap();
        a.add(esp, 0x10).unwrap();
        a.ret().unwrap();
    });
    assert_eq!(run(&memcpy_dirty_caller).0, Status::Escaped(Escape::Call));

    let memcpy_dirty_callee = asm_at(H, |a| {
        a.push(ecx).unwrap(); // own slot holds &local
        a.mov(eax, esp).unwrap();
        a.push(4).unwrap();
        a.push(eax).unwrap();
        a.push(G as i32).unwrap();
        a.call(T_MEMCPY).unwrap();
        a.add(esp, 16).unwrap();
        a.ret().unwrap();
    });
    assert_eq!(
        run_with_helpers(&call_ecx, &[(H, memcpy_dirty_callee)]).0,
        Status::Escaped(Escape::Call)
    );

    // 12. Adversarial `int 0x80` while a frame pointer is live in `arg_mask`.
    let int_with_arg = asm(|a| {
        a.sub(esp, 0x10).unwrap();
        a.lea(eax, ptr(esp + 4)).unwrap();
        a.push(eax).unwrap();
        a.xor(eax, eax).unwrap();
        a.int(0x80).unwrap();
        a.add(esp, 0x14).unwrap();
        a.ret().unwrap();
    });
    assert_eq!(run(&int_with_arg).0, Status::Escaped(Escape::Syscall));
}

/// Build a relocatable PE32 with `.text` (RX), `.rdata` (R, RO), `.data` (RW),
/// and `.reloc` listing `reloc_sites` (RVAs of 4-byte VAs in the image).
fn switch_image(
    text: &[u8],
    reloc_sites: &[u32],
    fixed_mode: bool,
    tweak: impl FnOnce(&mut Vec<u8>),
) -> Vec<u8> {
    let mut img = vec![0u8; 0x5000];
    put(&mut img, 0, b"MZ");
    p32(&mut img, 0x3c, 0x80);
    put(&mut img, 0x80, b"PE\0\0");
    put(&mut img, 0x84, &0x014cu16.to_le_bytes());
    put(&mut img, 0x86, &4u16.to_le_bytes());
    put(&mut img, 0x94, &224u16.to_le_bytes());
    let chars: u16 = if fixed_mode { 0x0103 } else { 0x0102 };
    put(&mut img, 0x96, &chars.to_le_bytes());
    let opt = 0x98;
    put(&mut img, opt, &0x010bu16.to_le_bytes());
    p32(&mut img, opt + 16, TEXT); // AddressOfEntryPoint = TEXT
    p32(&mut img, opt + 28, BASE as u32);
    p32(&mut img, opt + 32, 0x1000);
    p32(&mut img, opt + 56, 0x5000);
    p32(&mut img, opt + 60, 0x400);
    p32(&mut img, opt + 92, 16);
    let sec = opt + 224;
    let secs: [(&[u8], u32, u32); 4] = [
        (b".text\0\0\0", 0x1000, 0x6000_0020), // RX
        (b".rdata\0\0", 0x2000, 0x4000_0040),  // R (read-only)
        (b".data\0\0\0", 0x3000, 0xc000_0040), // RW (writable)
        (b".reloc\0\0", 0x4000, 0x4200_0040),
    ];
    for (k, (n, va, chr)) in secs.iter().enumerate() {
        let s = sec + 40 * k;
        put(&mut img, s, n);
        p32(&mut img, s + 8, 0x1000);
        p32(&mut img, s + 12, *va);
        p32(&mut img, s + 16, 0x1000);
        p32(&mut img, s + 20, *va);
        p32(&mut img, s + 36, *chr);
    }
    img[0x1000..0x2000].fill(0xcc);
    put(&mut img, TEXT as usize, text);
    tweak(&mut img);
    if !fixed_mode {
        // Group reloc_sites by 4 KiB page.
        let mut by_page: BTreeMap<u32, Vec<u16>> = BTreeMap::new();
        for &s in reloc_sites {
            by_page
                .entry(s & !0xfff)
                .or_default()
                .push(0x3000u16 | (s & 0xfff) as u16);
        }
        let mut off = 0x4000usize;
        for (page, mut ents) in by_page {
            if ents.len() % 2 == 1 {
                ents.push(0);
            }
            let bsz = 8 + 2 * ents.len() as u32;
            p32(&mut img, off, page);
            p32(&mut img, off + 4, bsz);
            for (k, e) in ents.iter().enumerate() {
                put(&mut img, off + 8 + 2 * k, &e.to_le_bytes());
            }
            off += bsz as usize;
        }
        let dd = opt + 96;
        p32(&mut img, dd + 40, 0x4000);
        p32(&mut img, dd + 44, (off - 0x4000) as u32);
    }
    img
}

/// Assemble a 3-case switch function with jump table at `tab_rva` (and optional
/// byte index table at `idx_rva`). Returns `(bytes, disp_sites, [c0, c1, c2])`.
#[derive(Clone, Copy)]
enum SwKind {
    CmpJa,
    CmpJae,
    AndMask,
    ByteIdx(u32),
    NarrowDl,
    Unbounded,
    SignedJg,
    JumpIntoPath,
}

fn make_switch(tab_rva: u32, kind: SwKind) -> (Vec<u8>, Vec<u32>, [u32; 3]) {
    let tab_va = BASE as u32 + tab_rva;
    let mut a = CodeAssembler::new(32).unwrap();
    let mut c0 = a.create_label();
    let mut c1 = a.create_label();
    let mut c2 = a.create_label();
    let mut def = a.create_label();
    let mut path_mid = a.create_label();
    a.sub(esp, 0x10).unwrap();
    a.mov(dword_ptr(esp + 4), 1).unwrap();
    match kind {
        SwKind::CmpJa => {
            a.cmp(eax, 2).unwrap();
            a.ja(def).unwrap();
            a.jmp(dword_ptr(eax * 4 + tab_va)).unwrap();
        }
        SwKind::CmpJae => {
            a.cmp(eax, 3).unwrap();
            a.jae(def).unwrap();
            a.jmp(dword_ptr(eax * 4 + tab_va)).unwrap();
        }
        SwKind::AndMask => {
            a.and(eax, 2).unwrap();
            a.jmp(dword_ptr(eax * 4 + tab_va)).unwrap();
        }
        SwKind::ByteIdx(idx_rva) => {
            a.cmp(eax, 4).unwrap();
            a.ja(def).unwrap();
            a.movzx(eax, byte_ptr(eax + (BASE as u32 + idx_rva)))
                .unwrap();
            a.jmp(dword_ptr(eax * 4 + tab_va)).unwrap();
        }
        SwKind::NarrowDl => {
            a.cmp(dl, 2).unwrap();
            a.ja(def).unwrap();
            a.movzx(edx, dl).unwrap();
            a.jmp(dword_ptr(edx * 4 + tab_va)).unwrap();
        }
        SwKind::Unbounded => {
            a.jmp(dword_ptr(eax * 4 + tab_va)).unwrap();
        }
        SwKind::SignedJg => {
            a.cmp(eax, 2).unwrap();
            a.jg(def).unwrap();
            a.jmp(dword_ptr(eax * 4 + tab_va)).unwrap();
        }
        SwKind::JumpIntoPath => {
            // Jump directly onto `ja`, bypassing `cmp eax, 2`.
            a.test(ecx, ecx).unwrap();
            a.jz(path_mid).unwrap();
            a.cmp(eax, 2).unwrap();
            a.set_label(&mut path_mid).unwrap();
            a.ja(def).unwrap();
            a.jmp(dword_ptr(eax * 4 + tab_va)).unwrap();
        }
    }
    a.set_label(&mut c0).unwrap();
    a.mov(dword_ptr(esp + 8), 10).unwrap();
    a.jmp(def).unwrap();
    a.set_label(&mut c1).unwrap();
    a.mov(dword_ptr(esp + 8), 20).unwrap();
    a.jmp(def).unwrap();
    a.set_label(&mut c2).unwrap();
    a.mov(dword_ptr(esp + 8), 30).unwrap();
    a.set_label(&mut def).unwrap();
    a.mov(eax, dword_ptr(esp + 8)).unwrap();
    a.add(esp, 0x10).unwrap();
    a.ret().unwrap();
    let bytes = a.assemble(BASE + TEXT as u64).unwrap();
    // Locate exact RVAs of the three case labels by finding `mov dword ptr [esp+8], 10/20/30`.
    let mut dec = Decoder::with_ip(32, &bytes, BASE + TEXT as u64, DecoderOptions::NONE);
    let mut disps = Vec::new();
    let mut cases = [0u32; 3];
    while dec.can_decode() {
        let i = dec.decode();
        let rva = (i.ip() - BASE) as u32;
        if i.memory_displ_size() == 4 {
            let co = dec.get_constant_offsets(&i);
            let dv = i.memory_displacement32();
            if dv == tab_va || matches!(kind, SwKind::ByteIdx(ir) if dv == BASE as u32 + ir) {
                disps.push(rva + co.displacement_offset() as u32);
            }
        }
        if i.mnemonic() == Mnemonic::Mov && i.op1_kind() == OpKind::Immediate32 {
            match i.immediate32() {
                10 => cases[0] = rva,
                20 => cases[1] = rva,
                30 => cases[2] = rva,
                _ => {}
            }
        }
    }
    assert!(cases.iter().all(|&c| c > TEXT));
    (bytes, disps, cases)
}

#[test]
fn bounded_switch_tables_resolved_and_exempted() {
    // Relocatable image: .text table, .rdata table, jae, and, byte-index, narrow dl.
    for (tab_rva, kind) in [
        (0x1200u32, SwKind::CmpJa),
        (0x2100u32, SwKind::CmpJa),
        (0x2100u32, SwKind::CmpJae),
        (0x2100u32, SwKind::AndMask),
        (0x2100u32, SwKind::ByteIdx(0x2200)),
        (0x2100u32, SwKind::NarrowDl),
    ] {
        let (code, disps, cases) = make_switch(tab_rva, kind);
        let mut relocs = disps.clone();
        for k in 0..3u32 {
            relocs.push(tab_rva + 4 * k);
        }
        for fixed_mode in [false, true] {
            let img = switch_image(&code, &relocs, fixed_mode, |img| {
                for (k, &c) in cases.iter().enumerate() {
                    p32(img, tab_rva as usize + 4 * k, BASE as u32 + c);
                }
                if let SwKind::ByteIdx(idx_rva) = kind {
                    put(img, idx_rva as usize, &[0, 1, 2, 0, 2]);
                }
            });
            let ix = Index::parse(BASE, &img).unwrap();
            let r = analyze_fn(&ix, &img, TEXT, None, &CFG);
            assert_eq!(
                r.status,
                Status::Private,
                "tab={tab_rva:#x} fixed={fixed_mode}"
            );
            // All three case labels' stack-slot stores + prologue/epilogue are proven.
            assert!(r.exact.len() >= 5, "tab={tab_rva:#x} fixed={fixed_mode}");
        }
    }
}

#[test]
fn bounded_switch_tables_adversarial_rejections() {
    let status =
        |img: &[u8]| analyze_fn(&Index::parse(BASE, img).unwrap(), img, TEXT, None, &CFG).status;
    // 1. Unbounded, signed `jg`, and jump-into-path must all bail (IndirectJump or Gap).
    for (kind, exact_ij) in [
        (SwKind::Unbounded, true),
        (SwKind::SignedJg, false),
        (SwKind::JumpIntoPath, true),
    ] {
        let tab_rva = 0x2100u32;
        let (code, disps, cases) = make_switch(tab_rva, kind);
        let mut relocs = disps;
        for k in 0..3u32 {
            relocs.push(tab_rva + 4 * k);
        }
        let img = switch_image(&code, &relocs, false, |img| {
            for (k, &c) in cases.iter().enumerate() {
                p32(img, tab_rva as usize + 4 * k, BASE as u32 + c);
            }
        });
        let s = status(&img);
        if exact_ij {
            assert_eq!(s, Status::Bailed(Bail::IndirectJump));
        } else {
            assert!(matches!(s, Status::Bailed(Bail::IndirectJump | Bail::Gap)));
        }
    }

    // 2. Writable jump table (in `.data`) or writable byte-index table must bail.
    {
        let tab_rva = 0x3100u32; // .data (RW)
        let (code, disps, cases) = make_switch(tab_rva, SwKind::CmpJa);
        let mut relocs = disps;
        for k in 0..3u32 {
            relocs.push(tab_rva + 4 * k);
        }
        let img = switch_image(&code, &relocs, false, |img| {
            for (k, &c) in cases.iter().enumerate() {
                p32(img, tab_rva as usize + 4 * k, BASE as u32 + c);
            }
        });
        assert!(matches!(
            status(&img),
            Status::Bailed(Bail::IndirectJump | Bail::Gap)
        ));
    }
    {
        let tab_rva = 0x2100u32; // .rdata (RO)
        let idx_rva = 0x3100u32; // .data (RW)
        let (code, disps, cases) = make_switch(tab_rva, SwKind::ByteIdx(idx_rva));
        let mut relocs = disps;
        for k in 0..3u32 {
            relocs.push(tab_rva + 4 * k);
        }
        let img = switch_image(&code, &relocs, false, |img| {
            for (k, &c) in cases.iter().enumerate() {
                p32(img, tab_rva as usize + 4 * k, BASE as u32 + c);
            }
            put(img, idx_rva as usize, &[0, 1, 2, 0, 2]);
        });
        assert!(matches!(
            status(&img),
            Status::Bailed(Bail::IndirectJump | Bail::Gap)
        ));
    }

    // 3. Shared switch table referenced by another function (in `.text` or `.rdata`,
    // relocatable or fixed-base) must bail InteriorEntry.
    for tab_rva in [0x1200u32, 0x2100u32] {
        for fixed_mode in [false, true] {
            let (code, disps, cases) = make_switch(tab_rva, SwKind::CmpJa);
            let mut relocs = disps;
            for k in 0..3u32 {
                relocs.push(tab_rva + 4 * k);
            }
            // Another function at 0x1400 references the same table via `jmp [eax*4 + tab]`.
            let other = asm_at(0x1400, |a| {
                a.jmp(dword_ptr(eax * 4 + (BASE as u32 + tab_rva))).unwrap();
            });
            relocs.push(0x1400 + 3); // disp32 inside `other`
            let img = switch_image(&code, &relocs, fixed_mode, |img| {
                for (k, &c) in cases.iter().enumerate() {
                    p32(img, tab_rva as usize + 4 * k, BASE as u32 + c);
                }
                put(img, 0x1400, &other);
            });
            assert_eq!(
                status(&img),
                Status::Bailed(Bail::InteriorEntry),
                "shared tab={tab_rva:#x} fixed={fixed_mode}"
            );
        }
    }

    // 4. External pointer targeting a switch case label from outside the table
    // must bail InteriorEntry (even though the switch itself resolved).
    for fixed_mode in [false, true] {
        let tab_rva = 0x2100u32;
        let (code, disps, cases) = make_switch(tab_rva, SwKind::CmpJa);
        let mut relocs = disps;
        for k in 0..3u32 {
            relocs.push(tab_rva + 4 * k);
        }
        relocs.push(0x2400); // external pointer in .rdata pointing to case 1
        let img = switch_image(&code, &relocs, fixed_mode, |img| {
            for (k, &c) in cases.iter().enumerate() {
                p32(img, tab_rva as usize + 4 * k, BASE as u32 + c);
            }
            p32(img, 0x2400, BASE as u32 + cases[1]);
        });
        assert_eq!(
            status(&img),
            Status::Bailed(Bail::InteriorEntry),
            "ext case ref fixed={fixed_mode}"
        );
    }
}

#[test]
fn own_frame_mov_spill_and_sw_mov_copy_positive_and_negative() {
    // 1. Positive: `mov [esp], eax` passes `&local` to local nocap helper (without `push`).
    let caller_ok = asm_at(0x1000, |a| {
        a.sub(esp, 0x10).unwrap();
        a.lea(eax, ptr(esp + 8)).unwrap();
        a.mov(dword_ptr(esp), eax).unwrap();
        a.xor(eax, eax).unwrap();
        a.call(BASE + 0x1800).unwrap();
        a.mov(eax, dword_ptr(esp + 8)).unwrap();
        a.add(esp, 0x10).unwrap();
        a.ret().unwrap();
    });
    let helper_ok = asm_at(0x1800, |a| {
        a.mov(eax, dword_ptr(esp + 4)).unwrap();
        a.mov(dword_ptr(eax), 77).unwrap();
        a.xor(eax, eax).unwrap();
        a.ret().unwrap();
    });
    let run_pair = |caller: &[u8], helper: &[u8]| -> Status {
        let img = image(caller, &[0x1000], |img| put(img, 0x1800, helper));
        let ix = Index::parse(BASE, &img).unwrap();
        analyze_fn(&ix, &img, 0x1000, None, &Config::default()).status
    };
    assert_eq!(run_pair(&caller_ok, &helper_ok), Status::Private);

    // 2. Negative: `mov [esp], eax` to helper that stores `[esp+4]` to global MUST escape.
    let helper_leak = asm_at(0x1800, |a| {
        a.mov(ecx, dword_ptr(esp + 4)).unwrap();
        a.mov(dword_ptr(G), ecx).unwrap();
        a.xor(eax, eax).unwrap();
        a.ret().unwrap();
    });
    assert_eq!(
        run_pair(&caller_ok, &helper_leak),
        Status::Escaped(Escape::Call)
    );

    // 3. Positive: clean 4-byte overwrite clears `mov [esp], eax` before unknown call.
    let cleared = asm(|a| {
        a.sub(esp, 0x10).unwrap();
        a.lea(eax, ptr(esp + 8)).unwrap();
        a.mov(dword_ptr(esp), eax).unwrap();
        a.mov(dword_ptr(esp), 0).unwrap();
        a.xor(eax, eax).unwrap();
        a.call(T_MALLOC).unwrap();
        a.add(esp, 0x10).unwrap();
        a.ret().unwrap();
    });
    assert_eq!(run(&cleared).0, Status::Private);

    // 4. Negative: `mov [esp], eax` live at unknown call MUST escape Call.
    let live_unknown = asm(|a| {
        a.sub(esp, 0x10).unwrap();
        a.lea(eax, ptr(esp + 8)).unwrap();
        a.mov(dword_ptr(esp), eax).unwrap();
        a.xor(eax, eax).unwrap();
        a.call(T_MALLOC).unwrap();
        a.add(esp, 0x10).unwrap();
        a.ret().unwrap();
    });
    assert_eq!(run(&live_unknown).0, Status::Escaped(Escape::Call));

    // 5. Negative: `mov [esp], eax` reloaded into `eax` and returned MUST escape Return.
    let reload_ret = asm(|a| {
        a.sub(esp, 0x10).unwrap();
        a.lea(eax, ptr(esp + 8)).unwrap();
        a.mov(dword_ptr(esp), eax).unwrap();
        a.xor(eax, eax).unwrap();
        a.mov(eax, dword_ptr(esp)).unwrap();
        a.add(esp, 0x10).unwrap();
        a.ret().unwrap();
    });
    assert_eq!(run(&reload_ret).0, Status::Escaped(Escape::Return));

    // 6. Negative: `mov [esp], eax` loaded into XMM MUST escape NonGpr.
    let load_xmm = asm(|a| {
        a.sub(esp, 0x10).unwrap();
        a.lea(eax, ptr(esp + 8)).unwrap();
        a.mov(dword_ptr(esp), eax).unwrap();
        a.xor(eax, eax).unwrap();
        a.movd(xmm0, dword_ptr(esp)).unwrap();
        a.add(esp, 0x10).unwrap();
        a.ret().unwrap();
    });
    assert_eq!(run(&load_xmm).0, Status::Escaped(Escape::NonGpr));

    // 7. Negative: storing frame pointer into caller arg area (`[ebp+8]`, `o >= 0`) MUST escape Store.
    let store_caller = asm(|a| {
        a.push(ebp).unwrap();
        a.mov(ebp, esp).unwrap();
        a.sub(esp, 0x10).unwrap();
        a.lea(eax, ptr(ebp - 8)).unwrap();
        a.mov(dword_ptr(ebp + 8), eax).unwrap();
        a.xor(eax, eax).unwrap();
        a.leave().unwrap();
        a.ret().unwrap();
    });
    assert_eq!(run(&store_caller).0, Status::Escaped(Escape::Store));

    // 8. Positive: bounded switch table with `mov eax, edx` register copy after `cmp edx, 2; ja`.
    let tab_rva = 0x2100u32;
    let mut a = CodeAssembler::new(32).unwrap();
    let mut c0 = a.create_label();
    let mut c1 = a.create_label();
    let mut c2 = a.create_label();
    let mut def = a.create_label();
    a.sub(esp, 0x10).unwrap();
    a.mov(edx, dword_ptr(esp + 0x14)).unwrap();
    a.cmp(edx, 2).unwrap();
    a.ja(def).unwrap();
    a.mov(eax, edx).unwrap();
    let mut jmp_m = a.create_label();
    a.set_label(&mut jmp_m).unwrap();
    a.jmp(dword_ptr(eax * 4 + (BASE as u32 + tab_rva))).unwrap();
    a.set_label(&mut c0).unwrap();
    a.mov(dword_ptr(esp + 4), 1).unwrap();
    a.jmp(def).unwrap();
    a.set_label(&mut c1).unwrap();
    a.mov(dword_ptr(esp + 4), 2).unwrap();
    a.jmp(def).unwrap();
    a.set_label(&mut c2).unwrap();
    a.mov(dword_ptr(esp + 4), 3).unwrap();
    a.set_label(&mut def).unwrap();
    a.mov(eax, dword_ptr(esp + 4)).unwrap();
    a.add(esp, 0x10).unwrap();
    a.ret().unwrap();
    let res = a
        .assemble_options(
            BASE + 0x1000,
            iced_x86::BlockEncoderOptions::RETURN_NEW_INSTRUCTION_OFFSETS,
        )
        .unwrap();
    let sw_code = &res.inner.code_buffer;
    let jmp_rva = (res.label_ip(&jmp_m).unwrap() - BASE) as u32;
    let mut relocs = vec![jmp_rva + 3];
    for k in 0..3u32 {
        relocs.push(tab_rva + 4 * k);
    }
    let img = switch_image(sw_code, &relocs, false, |img| {
        for (k, lbl) in [c0, c1, c2].iter().enumerate() {
            let tva = res.label_ip(lbl).unwrap() as u32;
            p32(img, tab_rva as usize + 4 * k, tva);
        }
    });
    let ix = Index::parse(BASE, &img).unwrap();
    let rep = analyze_fn(&ix, &img, 0x1000, None, &Config::default());
    assert_eq!(rep.status, Status::Private, "{rep:?}");
    assert!(rep.exact.len() >= 4);

    // 9. Verify expanded `i386::NOCAPTURE` list.
    for name in [b"memcpy_s" as &[u8], b"strcpy_s", b"atoi", b"_wtoi"] {
        assert!(
            NOCAPTURE.iter().any(|&(nm, _)| nm == name),
            "missing {name:?}"
        );
    }
    for bad in [b"strtol" as &[u8], b"strtoul", b"strtod", b"strtok"] {
        assert!(
            !NOCAPTURE.iter().any(|&(nm, _)| nm == bad),
            "must exclude {bad:?}"
        );
    }
}

#[test]
fn aligned_callee_frame_al_hi_positive_and_negative() {
    // 1. Positive: `__ftol2_sse`-style aligned local callee (`sub esp, 8; and esp, -8;
    //    mov [esp], 0; mov eax, [esp]; leave; ret`) called while caller has a pushed
    //    frame pointer on the stack. `[AL, AL+8)` stays strictly below `al_hi = -4`,
    //    so `EAX` returns clean and caller stores `EAX` to memory without escaping.
    let helper_ok = asm(|a| {
        a.push(ebp).unwrap();
        a.mov(ebp, esp).unwrap();
        a.sub(esp, 8).unwrap();
        a.and(esp, -8).unwrap();
        a.mov(dword_ptr(esp), 7).unwrap();
        a.mov(eax, dword_ptr(esp)).unwrap();
        a.leave().unwrap();
        a.ret().unwrap();
    });
    let caller_with = |helper: &[u8]| {
        let caller = asm(|a| {
            a.sub(esp, 0x10).unwrap();
            a.lea(eax, ptr(esp + 8)).unwrap();
            a.push(eax).unwrap();
            a.xor(eax, eax).unwrap();
            a.call(BASE + 0x1800).unwrap();
            a.mov(dword_ptr(ebx), eax).unwrap();
            a.add(esp, 0x14).unwrap();
            a.xor(eax, eax).unwrap();
            a.ret().unwrap();
        });
        let img = image(&caller, &[0x1000, 0x1800], |img| put(img, 0x1800, helper));
        let ix = Index::parse(BASE, &img).unwrap();
        analyze_fn(&ix, &img, 0x1000, None, &Config::default())
    };
    let rep_ok = caller_with(&helper_ok);
    assert_eq!(rep_ok.status, Status::Private, "{rep_ok:?}");

    // 2. Negative: aligned read `[esp+8]` crosses `al_hi = -4` (`-12 + 8 + 4 = 0 > -4`),
    //    so when alignment padding is 0 it reads saved `EBP` / caller args. Must taint `EAX`
    //    and make caller escape at `mov [ebx], eax`.
    let helper_cross_hi = asm(|a| {
        a.push(ebp).unwrap();
        a.mov(ebp, esp).unwrap();
        a.sub(esp, 8).unwrap();
        a.and(esp, -8).unwrap();
        a.mov(eax, dword_ptr(esp + 8)).unwrap();
        a.leave().unwrap();
        a.ret().unwrap();
    });
    assert_eq!(
        caller_with(&helper_cross_hi).status,
        Status::Escaped(Escape::Store)
    );

    // 3. Negative: storing tainted `ecx` into aligned `[esp]` and reading back via
    //    entry-relative `[ebp-8]` (`o = -12 < al_hi = -4`) may alias when padding == 0.
    //    Must degrade `[ebp-8]` to `Na::OwnAny`, taint `EAX`, and escape at `mov [ebx], eax`.
    let helper_alias_ebp_read = asm(|a| {
        a.push(ebp).unwrap();
        a.mov(ebp, esp).unwrap();
        a.sub(esp, 8).unwrap();
        a.and(esp, -8).unwrap();
        a.mov(dword_ptr(esp), ecx).unwrap();
        a.mov(eax, dword_ptr(ebp - 8)).unwrap();
        a.leave().unwrap();
        a.ret().unwrap();
    });
    let caller_pass_ecx = |helper: &[u8]| {
        let caller = asm(|a| {
            a.sub(esp, 0x10).unwrap();
            a.lea(ecx, ptr(esp + 8)).unwrap();
            a.call(BASE + 0x1800).unwrap();
            a.mov(dword_ptr(ebx), eax).unwrap();
            a.xor(ecx, ecx).unwrap();
            a.add(esp, 0x10).unwrap();
            a.xor(eax, eax).unwrap();
            a.ret().unwrap();
        });
        let img = image(&caller, &[0x1000, 0x1800], |img| put(img, 0x1800, helper));
        let ix = Index::parse(BASE, &img).unwrap();
        analyze_fn(&ix, &img, 0x1000, None, &Config::default())
    };
    assert_eq!(
        caller_pass_ecx(&helper_alias_ebp_read).status,
        Status::Escaped(Escape::Store)
    );

    // 4. Negative: storing tainted `ecx` via entry-relative `[ebp-8]` (`< al_hi`) after
    //    `and esp, -8` hits `Na::OwnAny` and must fail the summary immediately (`Escape::Call`).
    let helper_alias_ebp_write = asm(|a| {
        a.push(ebp).unwrap();
        a.mov(ebp, esp).unwrap();
        a.sub(esp, 8).unwrap();
        a.and(esp, -8).unwrap();
        a.mov(dword_ptr(ebp - 8), ecx).unwrap();
        a.xor(eax, eax).unwrap();
        a.leave().unwrap();
        a.ret().unwrap();
    });
    assert_eq!(
        caller_pass_ecx(&helper_alias_ebp_write).status,
        Status::Escaped(Escape::Call)
    );
}

#[test]
fn aligned_arg_lo_and_64bit_arg_mask() {
    const H: u32 = 0x1800;

    // 1. Positive (same-anchor `Anc::Al`): `and esp, -16` caller passes a clean
    //    local pointer above its pushed args; helper loads through it and stores
    //    the loaded non-pointer value to `G`.
    let helper_read = asm_at(H, |a| {
        a.mov(eax, dword_ptr(esp + 4)).unwrap();
        a.mov(edx, dword_ptr(eax)).unwrap();
        a.mov(dword_ptr(G), edx).unwrap();
        a.xor(eax, eax).unwrap();
        a.ret().unwrap();
    });
    let caller_al_clean = asm(|a| {
        a.push(ebp).unwrap();
        a.mov(ebp, esp).unwrap();
        a.and(esp, -16).unwrap();
        a.sub(esp, 0x20).unwrap();
        a.mov(dword_ptr(esp + 0x10), 7).unwrap();
        a.lea(eax, ptr(esp + 0x10)).unwrap();
        a.push(eax).unwrap();
        a.call(BASE + H as u64).unwrap();
        a.add(esp, 4).unwrap();
        a.xor(eax, eax).unwrap();
        a.mov(esp, ebp).unwrap();
        a.pop(ebp).unwrap();
        a.ret().unwrap();
    });
    assert_eq!(
        run_with_helpers(&caller_al_clean, &[(H, helper_read.clone())]).0,
        Status::Private
    );

    // 2. Negative (`Anc::Al` dirty pointer): pointer points at a pushed-arg
    //    slot holding a frame pointer (`[esp]` after push), so the helper's
    //    dereference may read that frame pointer and store it to `G`.
    let caller_al_dirty = asm(|a| {
        a.push(ebp).unwrap();
        a.mov(ebp, esp).unwrap();
        a.and(esp, -16).unwrap();
        a.sub(esp, 0x20).unwrap();
        a.lea(ecx, ptr(esp + 0x10)).unwrap();
        a.push(ecx).unwrap();
        a.lea(eax, ptr(esp)).unwrap();
        a.push(eax).unwrap();
        a.call(BASE + H as u64).unwrap();
        a.add(esp, 8).unwrap();
        a.xor(eax, eax).unwrap();
        a.mov(esp, ebp).unwrap();
        a.pop(ebp).unwrap();
        a.ret().unwrap();
    });
    assert_eq!(
        run_with_helpers(&caller_al_dirty, &[(H, helper_read)]).0,
        Status::Escaped(Escape::Call)
    );

    // 3. Positive (64-bit `arg_mask`): own-frame pointer spill at `[esp + 0x88]`
    //    (dword 34, > 128 B and < 256 B) cleared before `ret`.
    let spill_200_ok = asm(|a| {
        a.sub(esp, 0xc0).unwrap();
        a.lea(eax, ptr(esp + 0x10)).unwrap();
        a.mov(dword_ptr(esp + 0x88), eax).unwrap();
        a.mov(dword_ptr(esp + 0x88), 0).unwrap();
        a.xor(eax, eax).unwrap();
        a.add(esp, 0xc0).unwrap();
        a.ret().unwrap();
    });
    assert_eq!(run(&spill_200_ok).0, Status::Private);

    // 4. Negative (64-bit `arg_mask`): reading back the spilled pointer at
    //    `[esp + 0x88]` and storing it to `G` must still escape.
    let spill_200_leak = asm(|a| {
        a.sub(esp, 0xc0).unwrap();
        a.lea(eax, ptr(esp + 0x10)).unwrap();
        a.mov(dword_ptr(esp + 0x88), eax).unwrap();
        a.xor(eax, eax).unwrap();
        a.mov(edx, dword_ptr(esp + 0x88)).unwrap();
        a.mov(dword_ptr(G), edx).unwrap();
        a.xor(edx, edx).unwrap();
        a.add(esp, 0xc0).unwrap();
        a.ret().unwrap();
    });
    assert_eq!(run(&spill_200_leak).0, Status::Escaped(Escape::Store));

    // 5. Negative (past 64-dword window): spill at `[esp + 0x104]` escapes.
    let spill_past_256 = asm(|a| {
        a.sub(esp, 0x140).unwrap();
        a.lea(eax, ptr(esp + 0x10)).unwrap();
        a.mov(dword_ptr(esp + 0x104), eax).unwrap();
        a.xor(eax, eax).unwrap();
        a.add(esp, 0x140).unwrap();
        a.ret().unwrap();
    });
    assert_eq!(run(&spill_past_256).0, Status::Escaped(Escape::Store));
}

#[test]
fn string_ops_arg_clean_and_widen_rec_in_nc() {
    const H: u32 = 0x1800;

    let caller_stack1 = asm(|a| {
        a.sub(esp, 0x20).unwrap();
        a.lea(eax, ptr(esp + 8)).unwrap();
        a.push(eax).unwrap();
        a.call(BASE + H as u64).unwrap();
        a.add(esp, 4).unwrap();
        a.xor(eax, eax).unwrap();
        a.xor(ecx, ecx).unwrap();
        a.xor(edx, edx).unwrap();
        a.add(esp, 0x20).unwrap();
        a.ret().unwrap();
    });

    // 1. Positive (`rep stosb`): tainted `edi` dst + tainted `ecx` count, clean `al = 0`.
    let stosb_clean = asm_at(H, |a| {
        a.push(edi).unwrap();
        a.mov(edi, dword_ptr(esp + 8)).unwrap();
        a.mov(ecx, edi).unwrap();
        a.and(ecx, 3).unwrap();
        a.xor(eax, eax).unwrap();
        a.rep().stosb().unwrap();
        a.pop(edi).unwrap();
        a.ret().unwrap();
    });
    assert_eq!(
        run_with_helpers(&caller_stack1, &[(H, stosb_clean)]).0,
        Status::Private
    );

    // 2. Negative (`rep stosb`): tainted `al` written to memory must escape.
    let stosb_tainted_al = asm_at(H, |a| {
        a.push(edi).unwrap();
        a.mov(edi, dword_ptr(esp + 8)).unwrap();
        a.mov(eax, edi).unwrap();
        a.mov(ecx, 4).unwrap();
        a.rep().stosb().unwrap();
        a.pop(edi).unwrap();
        a.ret().unwrap();
    });
    assert_eq!(
        run_with_helpers(&caller_stack1, &[(H, stosb_tainted_al)]).0,
        Status::Escaped(Escape::Call)
    );

    // 3. Negative (`movsd` copying from caller stack arg slot `[esp+4]` into `[edi]`):
    //    `esi` points at own frame (holding tainted arg), `movsd` reads it and stores to `G`.
    let movsd_leak = asm_at(H, |a| {
        a.push(esi).unwrap();
        a.push(edi).unwrap();
        a.lea(esi, ptr(esp + 12)).unwrap();
        a.mov(edi, G).unwrap();
        a.movsd().unwrap();
        a.pop(edi).unwrap();
        a.pop(esi).unwrap();
        a.ret().unwrap();
    });
    assert_eq!(
        run_with_helpers(&caller_stack1, &[(H, movsd_leak)]).0,
        Status::Escaped(Escape::Call)
    );

    // 4. Positive (`Ns::arg_clean`): callee cleanly overwrites dead stack-arg slot
    //    `[esp+4]` with a full 4-byte clean store, then reads it and stores to `G`.
    let arg_clean_ok = asm_at(H, |a| {
        a.mov(dword_ptr(esp + 4), 0x1234).unwrap();
        a.mov(eax, dword_ptr(esp + 4)).unwrap();
        a.mov(dword_ptr(G), eax).unwrap();
        a.xor(eax, eax).unwrap();
        a.ret().unwrap();
    });
    assert_eq!(
        run_with_helpers(&caller_stack1, &[(H, arg_clean_ok)]).0,
        Status::Private
    );

    // 5. Negative (`Ns::arg_clean` partial overwrite): writing only 2 bytes does NOT
    //    clear the tainted dword at `[esp+4]`.
    let arg_clean_partial = asm_at(H, |a| {
        a.mov(word_ptr(esp + 4), 0).unwrap();
        a.mov(eax, dword_ptr(esp + 4)).unwrap();
        a.mov(dword_ptr(G), eax).unwrap();
        a.xor(eax, eax).unwrap();
        a.ret().unwrap();
    });
    assert_eq!(
        run_with_helpers(&caller_stack1, &[(H, arg_clean_partial)]).0,
        Status::Escaped(Escape::Call)
    );

    // 6. Negative (`Ns::arg_clean` degraded by `Na::OwnAny` write): dynamic own-frame
    //    write must reset `arg_clean = 0`.
    let arg_clean_degrade = asm_at(H, |a| {
        a.mov(dword_ptr(esp + 4), 0).unwrap();
        a.mov(dword_ptr(esp + edx), 0).unwrap();
        a.mov(eax, dword_ptr(esp + 4)).unwrap();
        a.mov(dword_ptr(G), eax).unwrap();
        a.xor(eax, eax).unwrap();
        a.ret().unwrap();
    });
    assert_eq!(
        run_with_helpers(&caller_stack1, &[(H, arg_clean_degrade)]).0,
        Status::Escaped(Escape::Call)
    );

    // 7. Positive (stack-arg self-recursion widening, `_VEC_memzero` shape):
    //    pushes tainted arg and self-recurses, only writing clean `0` via `rep stosb`.
    let rec_stack_ok = asm_at(H, |a| {
        let mut done = a.create_label();
        a.push(ebp).unwrap();
        a.mov(ebp, esp).unwrap();
        a.push(edi).unwrap();
        a.mov(edi, dword_ptr(ebp + 8)).unwrap();
        a.test(edx, edx).unwrap();
        a.jz(done).unwrap();
        a.xor(eax, eax).unwrap();
        a.mov(ecx, 1).unwrap();
        a.rep().stosb().unwrap();
        a.dec(edx).unwrap();
        a.push(edi).unwrap();
        a.call(BASE + H as u64).unwrap();
        a.add(esp, 4).unwrap();
        a.set_label(&mut done).unwrap();
        a.pop(edi).unwrap();
        a.pop(ebp).unwrap();
        a.xor(eax, eax).unwrap();
        a.ret().unwrap();
    });
    assert_eq!(
        run_with_helpers(&caller_stack1, &[(H, rec_stack_ok)]).0,
        Status::Private
    );

    // 8. Negative (stack-arg self-recursion widening catches escape of shifted arg):
    //    reads `[ebp + 12]` (which at recursion depth >= 1 is a caller stack arg) and
    //    stores it to `G` -> widened `stack = ALL` must catch the escape!
    let rec_stack_leak = asm_at(H, |a| {
        let mut done = a.create_label();
        a.push(ebp).unwrap();
        a.mov(ebp, esp).unwrap();
        a.mov(eax, dword_ptr(ebp + 8)).unwrap();
        a.test(edx, edx).unwrap();
        a.jz(done).unwrap();
        a.dec(edx).unwrap();
        a.push(eax).unwrap();
        a.call(BASE + H as u64).unwrap();
        a.add(esp, 4).unwrap();
        a.set_label(&mut done).unwrap();
        a.mov(ecx, dword_ptr(ebp + 12)).unwrap();
        a.mov(dword_ptr(G), ecx).unwrap();
        a.pop(ebp).unwrap();
        a.xor(eax, eax).unwrap();
        a.ret().unwrap();
    });
    assert_eq!(
        run_with_helpers(&caller_stack1, &[(H, rec_stack_leak)]).0,
        Status::Escaped(Escape::Call)
    );
}

#[test]
fn callee_bounded_switch_in_nc_and_summary() {
    const H: u32 = 0x1800;
    const RO_TAB: u32 = 0x1900; // in `.text` (read-only)
    const RW_TAB: u32 = 0x2700; // in `.rdata` (writable in `image()`)

    let caller = asm(|a| {
        a.sub(esp, 0x10).unwrap();
        a.lea(ecx, ptr(esp + 4)).unwrap();
        a.call(BASE + H as u64).unwrap();
        a.xor(eax, eax).unwrap();
        a.xor(ecx, ecx).unwrap();
        a.add(esp, 0x10).unwrap();
        a.ret().unwrap();
    });

    let run_sw = |helper: &[u8], tab_rva: u32, entries: &[u32]| {
        run_with(&caller, &[TEXT, H], |img| {
            put(img, H as usize, helper);
            for (k, &tgt) in entries.iter().enumerate() {
                p32(img, tab_rva as usize + 4 * k, tgt);
            }
        })
        .0
    };

    // 1. Positive: `and eax, 1; jmp [eax*4 + RO_TAB]` with two clean cases.
    let sw_and = asm_at(H, |a| {
        let mut l0 = a.create_label();
        let mut l1 = a.create_label();
        a.and(eax, 1).unwrap();
        a.jmp(dword_ptr(eax * 4 + (BASE as u32 + RO_TAB))).unwrap();
        a.set_label(&mut l0).unwrap();
        a.mov(dword_ptr(ecx), 1).unwrap();
        a.xor(eax, eax).unwrap();
        a.ret().unwrap();
        a.set_label(&mut l1).unwrap();
        a.mov(dword_ptr(ecx), 2).unwrap();
        a.xor(eax, eax).unwrap();
        a.ret().unwrap();
        let _ = (l0, l1);
    });
    // Find the two `mov dword ptr [ecx], imm` (`c7 01`) sites inside `sw_and`.
    let hits: Vec<u32> = sw_and
        .windows(2)
        .enumerate()
        .filter_map(|(i, w)| (w == [0xc7, 0x01]).then_some(H + i as u32))
        .collect();
    assert_eq!(hits.len(), 2);
    let c0 = BASE as u32 + hits[0];
    let c1 = BASE as u32 + hits[1];
    assert_eq!(run_sw(&sw_and, RO_TAB, &[c0, c1]), Status::Private);

    // 2. Negative: same switch, but table is in writable `.rdata` -> `Escape::Call`.
    let sw_rw = asm_at(H, |a| {
        a.and(eax, 1).unwrap();
        a.jmp(dword_ptr(eax * 4 + (BASE as u32 + RW_TAB))).unwrap();
        a.mov(dword_ptr(ecx), 1).unwrap();
        a.xor(eax, eax).unwrap();
        a.ret().unwrap();
        a.mov(dword_ptr(ecx), 2).unwrap();
        a.xor(eax, eax).unwrap();
        a.ret().unwrap();
    });
    assert_eq!(
        run_sw(&sw_rw, RW_TAB, &[c0, c1]),
        Status::Escaped(Escape::Call)
    );

    // 3. Negative: one switch case leaks `ecx` to `G` -> `Escape::Call`.
    let sw_leak = asm_at(H, |a| {
        a.and(eax, 1).unwrap();
        a.jmp(dword_ptr(eax * 4 + (BASE as u32 + RO_TAB))).unwrap();
        a.mov(dword_ptr(ecx), 1).unwrap();
        a.xor(eax, eax).unwrap();
        a.ret().unwrap();
        a.mov(dword_ptr(G), ecx).unwrap();
        a.xor(eax, eax).unwrap();
        a.ret().unwrap();
    });
    let leak_pos = sw_leak
        .windows(2)
        .enumerate()
        .find_map(|(i, w)| (w == [0x89, 0x0d]).then_some(H + i as u32))
        .unwrap();
    assert_eq!(
        run_sw(&sw_leak, RO_TAB, &[c0, BASE as u32 + leak_pos]),
        Status::Escaped(Escape::Call)
    );

    // 4. Positive (`test; jne; ...; and` lower bound `[1, 3]` with garbage entry 0,
    //    MSVC `memcpy` shape).
    let sw_nz = asm_at(H, |a| {
        let mut nz = a.create_label();
        a.test(eax, 1).unwrap();
        a.jne(nz).unwrap();
        a.xor(eax, eax).unwrap();
        a.ret().unwrap();
        a.set_label(&mut nz).unwrap();
        a.and(eax, 1).unwrap();
        a.jmp(dword_ptr(eax * 4 + (BASE as u32 + RO_TAB))).unwrap();
        a.mov(dword_ptr(ecx), 9).unwrap();
        a.xor(eax, eax).unwrap();
        a.ret().unwrap();
    });
    let nz_case = sw_nz
        .windows(2)
        .enumerate()
        .find_map(|(i, w)| (w == [0xc7, 0x01]).then_some(BASE as u32 + H + i as u32))
        .unwrap();
    // Entry 0 is unmapped garbage (0xdeadbeef); only entry 1 is reachable!
    assert_eq!(
        run_sw(&sw_nz, RO_TAB, &[0xdead_beef, nz_case]),
        Status::Private
    );

    // 5. Negative: signed `jl` instead of unsigned `jb` does NOT bound negative values.
    let sw_signed = asm_at(H, |a| {
        let mut ok = a.create_label();
        a.cmp(eax, 2).unwrap();
        a.jl(ok).unwrap();
        a.xor(eax, eax).unwrap();
        a.ret().unwrap();
        a.set_label(&mut ok).unwrap();
        a.jmp(dword_ptr(eax * 4 + (BASE as u32 + RO_TAB))).unwrap();
        a.mov(dword_ptr(ecx), 1).unwrap();
        a.xor(eax, eax).unwrap();
        a.ret().unwrap();
    });
    let s_case = sw_signed
        .windows(2)
        .enumerate()
        .find_map(|(i, w)| (w == [0xc7, 0x01]).then_some(BASE as u32 + H + i as u32))
        .unwrap();
    assert_eq!(
        run_sw(&sw_signed, RO_TAB, &[s_case, s_case]),
        Status::Escaped(Escape::Call)
    );
}

#[test]
fn summary_max_arg_stdcall_and_self_recursion() {
    const H: u32 = 0x1800;

    // Caller pushes callee-save `ebx`, pushes 1 arg `42`, calls `H`, cleans up `42`,
    // then pops `ebx`. Track the exact VAs of `push ebx`, `push 42`, and `pop ebx`.
    let caller_1arg = asm(|a| {
        a.push(ebx).unwrap(); // offset 0: [Base-4]
        a.push(42).unwrap(); // offset 1: [Base-8]
        a.call(BASE + H as u64).unwrap();
        a.add(esp, 4).unwrap();
        a.pop(ebx).unwrap();
        a.ret().unwrap();
    });
    let push_ebx_va = BASE + TEXT as u64;
    let push_42_va = BASE + TEXT as u64 + 1;

    // 1. Positive (`max_arg = Some(0)`): 0-arg callee lets BOTH `push ebx` and
    //    `push 42` prove (0-byte `ctx.excl` window).
    let h_0arg = asm_at(H, |a| {
        a.xor(eax, eax).unwrap();
        a.ret().unwrap();
    });
    let (s, ex, _) = run_with_helpers(&caller_1arg, &[(H, h_0arg)]);
    assert_eq!(s, Status::Private);
    assert!(ex.contains(&push_ebx_va), "push ebx must be proven");
    assert!(ex.contains(&push_42_va), "unused arg push must be proven");

    // 2. Positive + Negative (`max_arg = Some(4)`): 1-arg callee touches `[esp+4]`
    //    (`push 42`), so `push 42` MUST be excluded while `push ebx` (`[Base-4]`)
    //    IS proven!
    let h_1arg = asm_at(H, |a| {
        a.mov(eax, dword_ptr(esp + 4)).unwrap();
        a.ret().unwrap();
    });
    let (s, ex, _) = run_with_helpers(&caller_1arg, &[(H, h_1arg)]);
    assert_eq!(s, Status::Private);
    assert!(
        ex.contains(&push_ebx_va),
        "callee-save push ebx must be proven"
    );
    assert!(
        !ex.contains(&push_42_va),
        "callee's arg slot must stay excluded"
    );

    // 3. Negative: callee leaks `ESP` via `push esp; pop edx; mov eax, [edx+8]`,
    //    `xor edx, edx; xor edx, esp`, `pushad`, or `lea edx, [ebp+8]`:
    //    `max_arg` MUST be `None`, so BOTH `push 42` AND `push ebx` stay excluded!
    let adversarial_max_arg = [
        asm_at(H, |a| {
            a.push(esp).unwrap();
            a.pop(edx).unwrap();
            a.mov(eax, dword_ptr(edx + 8)).unwrap();
            a.ret().unwrap();
        }),
        asm_at(H, |a| {
            a.xor(edx, edx).unwrap();
            a.xor(edx, esp).unwrap();
            a.mov(eax, dword_ptr(edx + 8)).unwrap();
            a.ret().unwrap();
        }),
        asm_at(H, |a| {
            a.pushad().unwrap();
            a.popad().unwrap();
            a.ret().unwrap();
        }),
        asm_at(H, |a| {
            a.push(ebp).unwrap();
            a.mov(ebp, esp).unwrap();
            a.lea(edx, ptr(ebp + 8)).unwrap();
            a.mov(eax, dword_ptr(edx)).unwrap();
            a.pop(ebp).unwrap();
            a.ret().unwrap();
        }),
    ];
    for (idx, h) in adversarial_max_arg.iter().enumerate() {
        let (s, ex, _) = run_with_helpers(&caller_1arg, &[(H, h.clone())]);
        assert_eq!(s, Status::Private, "case {idx}");
        assert!(
            !ex.contains(&push_ebx_va),
            "case {idx}: push ebx must remain excluded when max_arg is None"
        );
        assert!(
            !ex.contains(&push_42_va),
            "case {idx}: push 42 must remain excluded when max_arg is None"
        );
    }

    // 4. Positive + Negative (`KERNEL32` `Import::Stdcall(4)` = `TlsGetValue`):
    //    Calling `TlsGetValue` preserves `ESP` (so post-call local `[esp]` proves),
    //    while passing a frame pointer to `TlsGetValue` STILL escapes (`Escape::Call`).
    const SLOT_TLS: u32 = 0x40_2044;
    let add_tls_import = |img: &mut Vec<u8>| {
        put(img, 0x2330, b"\0\0TlsGetValue\0");
        p32(img, 0x2044, 0x2330);
        p32(img, 0x2054, 0x2330);
    };
    let caller_tls_ok = asm(|a| {
        a.sub(esp, 4).unwrap();
        a.push(0).unwrap();
        a.call(dword_ptr(SLOT_TLS)).unwrap();
        a.mov(dword_ptr(esp), eax).unwrap();
        a.add(esp, 4).unwrap();
        a.ret().unwrap();
    });
    let (s, ex, _) = run_with(&caller_tls_ok, &[TEXT], add_tls_import);
    assert_eq!(s, Status::Private);
    assert!(
        !ex.is_empty(),
        "post-TlsGetValue local store must be proven"
    );
    let caller_tls_escape = asm(|a| {
        a.sub(esp, 4).unwrap();
        a.lea(eax, ptr(esp)).unwrap();
        a.push(eax).unwrap();
        a.call(dword_ptr(SLOT_TLS)).unwrap();
        a.xor(eax, eax).unwrap();
        a.add(esp, 4).unwrap();
        a.ret().unwrap();
    });
    let (s, _, _) = run_with(&caller_tls_escape, &[TEXT], add_tls_import);
    assert_eq!(
        s,
        Status::Escaped(Escape::Call),
        "Import::Stdcall is NOT NoCapture"
    );

    // 5. Positive + Negative (`summarize` inductive self-recursion):
    //    Benign self-recursive `stdcall 4` helper preserves caller `ESP` so post-call
    //    local store proves; infinite self-recursion has no base case so `ESP` becomes
    //    unknown and post-call local store is NOT proven.
    let caller_rec_std = asm(|a| {
        a.sub(esp, 4).unwrap();
        a.push(1).unwrap();
        a.call(BASE + H as u64).unwrap();
        a.mov(dword_ptr(esp), eax).unwrap();
        a.add(esp, 4).unwrap();
        a.ret().unwrap();
    });
    let rec_std_ok = asm_at(H, |a| {
        let mut done = a.create_label();
        a.test(eax, eax).unwrap();
        a.jz(done).unwrap();
        a.dec(eax).unwrap();
        a.push(0).unwrap();
        a.call(BASE + H as u64).unwrap();
        a.set_label(&mut done).unwrap();
        a.ret_1(4).unwrap();
    });
    let (s, ex, _) = run_with_helpers(&caller_rec_std, &[(H, rec_std_ok)]);
    assert_eq!(s, Status::Private);
    assert!(
        !ex.is_empty(),
        "post-call local after self-recursive stdcall must be proven"
    );
    let rec_std_inf = asm_at(H, |a| {
        a.push(0).unwrap();
        a.call(BASE + H as u64).unwrap();
        a.ret_1(4).unwrap();
    });
    let (s, ex, _) = run_with_helpers(&caller_rec_std, &[(H, rec_std_inf)]);
    assert_eq!(s, Status::Private);
    assert!(
        ex.is_empty(),
        "infinite self-recursion must leave ESP unknown (0 proofs)"
    );
}

#[test]
fn interior_entry_boost_soundness() {
    // 1. Positive + Negative (relocatable `in_reloc` for `rel32`):
    //    A `HIGHLOW` relocation inside another function contains byte `0xe9` whose
    //    trailing bytes happen to encode a false `rel32` into `(TEXT, end)`.
    let body = asm(|a| {
        a.sub(esp, 4).unwrap();
        a.mov(dword_ptr(esp), 1).unwrap();
        a.mov(eax, dword_ptr(esp)).unwrap();
        a.add(esp, 4).unwrap();
        a.ret().unwrap();
    });
    assert!(body.len() >= 10);
    let interior = TEXT + 4;
    let fake_s: u32 = 0x1600;
    let rel_disp = interior.wrapping_sub(fake_s + 5);
    // Construct a 4-byte HIGHLOW reloc at `fake_s` whose first byte is `0xe9`,
    // followed immediately by `rel_disp` at `fake_s + 1`.
    let make_reloc_img = |add_reloc: bool, real_jmp_at: Option<u32>| {
        image(&body, &[TEXT], |img| {
            img[fake_s as usize] = 0xe9;
            p32(img, (fake_s + 1) as usize, rel_disp);
            if let Some(j) = real_jmp_at {
                img[j as usize] = 0xe9;
                p32(img, (j + 1) as usize, interior.wrapping_sub(j + 5));
            }
            if add_reloc {
                // Append a 2nd relocation block for page `0x1000`, entry `HIGHLOW | 0x600`.
                let orig_sz = rd32(img, 0x3004).unwrap() as usize;
                let off = 0x3000 + orig_sz;
                p32(img, off, 0x1000);
                p32(img, off + 4, 12);
                put(img, off + 8, &(0x3000u16 | 0x600).to_le_bytes());
                put(img, off + 10, &0u16.to_le_bytes());
                p32(img, 0x98 + 96 + 44, (orig_sz + 12) as u32);
            }
        })
    };
    // Without the relocation, the byte scan bails `InteriorEntry`.
    let img_no_rel = make_reloc_img(false, None);
    let ix = Index::parse(BASE, &img_no_rel).unwrap();
    assert_eq!(
        analyze_fn(&ix, &img_no_rel, TEXT, None, &CFG).status,
        Status::Bailed(Bail::InteriorEntry)
    );
    // With the HIGHLOW relocation covering `fake_s`, `in_reloc` soundly drops it.
    let img_with_rel = make_reloc_img(true, None);
    let ix = Index::parse(BASE, &img_with_rel).unwrap();
    assert_eq!(
        analyze_fn(&ix, &img_with_rel, TEXT, None, &CFG).status,
        Status::Private
    );
    // Negative: a real `jmp rel32` adjacent to (not covered by) the relocation still bails!
    let img_real_jmp = make_reloc_img(true, Some(fake_s + 8));
    let ix = Index::parse(BASE, &img_real_jmp).unwrap();
    assert_eq!(
        analyze_fn(&ix, &img_real_jmp, TEXT, None, &CFG).status,
        Status::Bailed(Bail::InteriorEntry)
    );

    // 2. Positive + Negative (`rel8_into` closed-descent fallback with inline switch table):
    //    Preceding function `R` at `0x1000` has an inline RO switch table at `TAB = 0x1078`
    //    whose 2nd target is `0x1068` (low byte `0x68` = `push imm32`, 5 bytes at `0x107c`),
    //    so linear sweep overshoots `FN = 0x1080` and ONLY closed-descent fallback can accept `FN`.
    const R: u32 = 0x1000;
    const P1: u32 = 0x1068;
    const TAB: u32 = 0x1078;
    let build_rel8_case = |jump_into_fn: bool, trailing_junk: bool| {
        let fn_rva: u32 = if trailing_junk { 0x1084 } else { 0x1080 };
        let fn_code = asm_at(fn_rva, |a| {
            a.sub(esp, 4).unwrap();
            a.mov(dword_ptr(esp), 7).unwrap();
            a.add(esp, 4).unwrap();
            a.ret().unwrap();
        });
        let r_head = asm_at(R, |a| {
            a.and(eax, 1).unwrap();
            a.jmp(dword_ptr(eax * 4 + (BASE as u32 + TAB))).unwrap();
            a.xor(eax, eax).unwrap();
            a.ret().unwrap();
        });
        let p0 = r_head
            .windows(2)
            .enumerate()
            .find_map(|(i, w)| (w == [0x31, 0xc0]).then_some(R + i as u32))
            .unwrap();
        let r_case1 = asm_at(P1, |a| {
            if jump_into_fn {
                a.jmp(BASE + (fn_rva + 4) as u64).unwrap();
            } else {
                a.inc(eax).unwrap();
                a.ret().unwrap();
            }
        });
        let img = image(&[], &[R, fn_rva], |img| {
            for b in &mut img[R as usize..fn_rva as usize] {
                *b = 0xcc;
            }
            put(img, R as usize, &r_head);
            put(img, P1 as usize, &r_case1);
            p32(img, TAB as usize, BASE as u32 + p0);
            p32(img, (TAB + 4) as usize, BASE as u32 + P1);
            if trailing_junk {
                // `push imm32` (5 bytes) at `0x1081` overshoots `0x1084` (after `0x107c+5`)
                // and is an unreached non-padding byte between `TAB` and `fn_rva`.
                img[0x1081] = 0x68;
            }
            put(img, fn_rva as usize, &fn_code);
        });
        (img, fn_rva)
    };
    // Positive: closed-descent skips validated inline switch table + `0xcc` padding.
    let (img_rel8_ok, fn_rva) = build_rel8_case(false, false);
    let ix = Index::parse(BASE, &img_rel8_ok).unwrap();
    assert_eq!(
        analyze_fn(&ix, &img_rel8_ok, fn_rva, None, &CFG).status,
        Status::Private
    );
    // Negative: real branch from `R`'s switch case into `fn_rva + 4` must bail `InteriorEntry`!
    let (img_rel8_hit, fn_rva) = build_rel8_case(true, false);
    let ix = Index::parse(BASE, &img_rel8_hit).unwrap();
    assert_eq!(
        analyze_fn(&ix, &img_rel8_hit, fn_rva, None, &CFG).status,
        Status::Bailed(Bail::InteriorEntry)
    );
    // Negative: unreached non-padding code byte between `R`'s table and `fn_rva` must bail!
    let (img_rel8_junk, fn_rva) = build_rel8_case(false, true);
    let ix = Index::parse(BASE, &img_rel8_junk).unwrap();
    assert_eq!(
        analyze_fn(&ix, &img_rel8_junk, fn_rva, None, &CFG).status,
        Status::Bailed(Bail::InteriorEntry)
    );

    // 3. Positive + Negative (`descend_with_tables` on fixed-base PE32):
    //    Neighbour `R` has a bounded RO switch whose case contains a false-positive
    //    4-byte sequence matching `BASE + FN + 3` straddling two instructions.
    let make_fixed_sw = |real_imm_ptr: bool, bypass_root: bool| {
        const R2: u32 = 0x1200;
        const TAB2: u32 = 0x1280;
        const FN2: u32 = 0x1400;
        let fn2 = asm_at(FN2, |a| {
            a.sub(esp, 4).unwrap();
            a.mov(dword_ptr(esp), 5).unwrap();
            a.add(esp, 4).unwrap();
            a.ret().unwrap();
        });
        let target_va = (BASE as u32 + FN2 + 3).to_le_bytes(); // [0x03, 0x14, 0x40, 0x00]
        // Build neighbour `R2`: `cmp eax, 1; ja out; jmp [eax*4 + TAB2]; out: ret; case0: ...`
        let mut r2 = asm_at(R2, |a| {
            let mut out = a.create_label();
            a.cmp(eax, 1).unwrap();
            a.ja(out).unwrap();
            a.jmp(dword_ptr(eax * 4 + (BASE as u32 + TAB2))).unwrap();
            a.set_label(&mut out).unwrap();
            a.ret().unwrap();
        });
        let jmp_rva = R2
            + r2.windows(3)
                .enumerate()
                .find_map(|(i, w)| (w == [0xff, 0x24, 0x85]).then_some(i as u32))
                .unwrap();
        while r2.len() % 4 != 0 {
            r2.push(0x90);
        }
        let case0_rva = R2 + r2.len() as u32;
        if real_imm_ptr {
            // Real pointer in switch case: `mov eax, BASE + FN2 + 3; ret`
            r2.push(0xb8);
            r2.extend_from_slice(&target_va);
            r2.push(0xc3);
        } else {
            // False-positive 4-byte-aligned pointer straddling two instructions:
            // `mov eax, 0x03_11_22_33` at `case0_rva` (`b8 33 22 11 03`) followed by
            // `adc al, 0x40` (`14 40`) and `add [eax], al` (`00 00`): bytes `[03, 14, 40, 00]`
            // begin at `case0_rva + 4` (4-byte aligned), so ONLY `code_not_ptr` can drop it!
            r2.extend_from_slice(&[0xb8, 0x33, 0x22, 0x11, target_va[0]]);
            r2.extend_from_slice(&[target_va[1], target_va[2], target_va[3], 0x00, 0xc3]);
        }
        let img = image(&[], &[], |img| {
            // Mark image fixed-base (`RELOCS_STRIPPED`, clear reloc directory).
            put(img, 0x96, &0x0103u16.to_le_bytes());
            p32(img, 0x98 + 96 + 40, 0);
            p32(img, 0x98 + 96 + 44, 0);
            // Make `.rdata` read-only (`0x4000_0040`) and emit direct calls to `R2`, `FN2`
            // (and optionally `jmp_rva` to bypass `cmp; ja`) from an entry stub at `0x1000`.
            p32(img, 0x98 + 224 + 40 + 36, 0x4000_0040);
            p32(img, 0x98 + 16, TEXT); // AddressOfEntryPoint = 0x1000
            let entry_stub = asm_at(TEXT, |a| {
                a.call(BASE + R2 as u64).unwrap();
                a.call(BASE + FN2 as u64).unwrap();
                if bypass_root {
                    a.call(BASE + jmp_rva as u64).unwrap();
                }
                a.ret().unwrap();
            });
            for b in &mut img[TEXT as usize..0x1500] {
                *b = 0xcc;
            }
            put(img, TEXT as usize, &entry_stub);
            put(img, R2 as usize, &r2);
            p32(img, TAB2 as usize, BASE as u32 + case0_rva);
            p32(img, (TAB2 + 4) as usize, BASE as u32 + case0_rva);
            put(img, FN2 as usize, &fn2);
        });
        let ix = Index::parse(BASE, &img).unwrap();
        assert!(ix.fixed);
        analyze_fn(&ix, &img, FN2, None, &CFG).status
    };
    // Positive: `descend_with_tables` descends into `R2`'s switch case and drops the
    // straddling false-positive pointer.
    assert_eq!(make_fixed_sw(false, false), Status::Private);
    // Negative: real `imm32` pointer inside `R2`'s switch case STILL bails `InteriorEntry`!
    assert_eq!(
        make_fixed_sw(true, false),
        Status::Bailed(Bail::InteriorEntry)
    );
    // Negative: external call directly to `jmp [eax*4 + TAB2]` bypasses the bound check,
    // so `descend_with_tables` rejects `R2`'s switch and `FN2` bails `InteriorEntry`!
    assert_eq!(
        make_fixed_sw(false, true),
        Status::Bailed(Bail::InteriorEntry)
    );
}

#[test]
#[ignore = "benchmarks i386 frame proofs across cached PE32 game binaries"]
fn boost_bench() {
    let bins = [
        ("LEGOCloneWars.exe", LEGO),
        ("engine.dll", "steam/550/files/bin/engine.dll"),
        ("client.dll", "steam/550/files/left4dead2/bin/client.dll"),
        ("McEngine.exe", "steam/607260/files/McEngine.exe"),
    ];
    println!(
        "| binary | fns | priv | with_proofs | leaders_proven / total (%) | exact + derived | loop_proven / loop_stack (%) | InteriorEntry | Esc(Call) | Esc(Store) | parse_ms | census_ms |"
    );
    println!("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|");
    for (name, path) in bins {
        let Ok(f) = std::fs::read(game(path)) else {
            println!("| {name} | (missing) |");
            continue;
        };
        let (base, img) = map_file(&f).unwrap();
        let t0 = std::time::Instant::now();
        let ix = Index::parse(base, &img).unwrap();
        let parse_ms = t0.elapsed().as_millis();
        let (recs, dt) = census(&ix, &img);
        let census_ms = dt.as_millis();
        let mut priv_fns = 0usize;
        let mut with_proofs = 0usize;
        let mut total_exact = 0usize;
        let mut total_derived = 0usize;
        let mut total_leaders = 0usize;
        let mut proven_leaders = 0usize;
        let mut loop_stack = 0usize;
        let mut loop_proven = 0usize;
        let mut ie = 0usize;
        let mut ec = 0usize;
        let mut esc_store = 0usize;
        for x in &recs {
            let r = &x.r;
            match r.status {
                Status::Private => {
                    priv_fns += 1;
                    if !r.exact.is_empty() || !r.derived.is_empty() {
                        with_proofs += 1;
                    }
                    total_exact += r.exact.len();
                    total_derived += r.derived.len();
                }
                Status::Bailed(Bail::InteriorEntry) => ie += 1,
                Status::Escaped(Escape::Call) => ec += 1,
                Status::Escaped(Escape::Store) => esc_store += 1,
                _ => {}
            }
            if !matches!(
                r.status,
                Status::Bailed(Bail::Gap | Bail::Overlap | Bail::Decode | Bail::TooBig)
            ) && r.insts > 0
            {
                let mut lds = BTreeSet::new();
                lds.insert(r.entry);
                let mut d = Decoder::with_ip(
                    32,
                    &img[r.entry as usize..r.end as usize],
                    base + r.entry as u64,
                    DecoderOptions::NONE,
                );
                let mut i = Instruction::default();
                while d.can_decode() {
                    d.decode_out(&mut i);
                    if i.is_invalid() {
                        break;
                    }
                    let next = (i.next_ip() - base) as u32;
                    match i.flow_control() {
                        FlowControl::ConditionalBranch | FlowControl::UnconditionalBranch => {
                            let t = i.near_branch_target().wrapping_sub(base) as u32;
                            if t >= r.entry && t < r.end {
                                lds.insert(t);
                            }
                            if i.flow_control() == FlowControl::ConditionalBranch && next < r.end {
                                lds.insert(next);
                            }
                        }
                        FlowControl::Return | FlowControl::IndirectBranch if next < r.end => {
                            lds.insert(next);
                        }
                        _ => {}
                    }
                }
                total_leaders += lds.len();
                if r.status == Status::Private && (!r.exact.is_empty() || !r.derived.is_empty()) {
                    proven_leaders += lds.len();
                }
                let (_, body) = loops(&img, base, r.entry, r.end);
                for ins in &body {
                    if matches!(ins.memory_base(), Register::ESP | Register::EBP)
                        && (0..ins.op_count()).any(|n| ins.op_kind(n) == OpKind::Memory)
                    {
                        loop_stack += 1;
                        let rva = (ins.ip() - base) as u32;
                        if r.exact.binary_search(&rva).is_ok()
                            || r.derived.binary_search(&rva).is_ok()
                        {
                            loop_proven += 1;
                        }
                    }
                }
            }
        }
        let lp_pct = 100.0 * proven_leaders as f64 / total_leaders.max(1) as f64;
        let ls_pct = 100.0 * loop_proven as f64 / loop_stack.max(1) as f64;
        println!(
            "| {name} | {} | {priv_fns} | {with_proofs} | {proven_leaders} / {total_leaders} ({lp_pct:.1}%) | {} ({total_exact}+{total_derived}) | {loop_proven} / {loop_stack} ({ls_pct:.1}%) | {ie} | {ec} | {esc_store} | {parse_ms} | {census_ms} |",
            recs.len(),
            total_exact + total_derived,
        );
    }
}

#[test]
fn pic_getpc_call_next_keeps_frame_private() {
    // Classic i386 -fPIC prologue: push ebx; sub esp, 0x10; call $+5; pop ebx; mov [esp+4], eax; mov eax, [esp+4]; add esp, 0x10; pop ebx; ret
    let code: &[u8] = &[
        0x53, // push ebx
        0x83, 0xec, 0x10, // sub esp, 0x10
        0xe8, 0x00, 0x00, 0x00, 0x00, // call $+5
        0x5b, // pop ebx
        0x89, 0x44, 0x24, 0x04, // mov [esp+4], eax
        0x8b, 0x44, 0x24, 0x04, // mov eax, [esp+4]
        0x83, 0xc4, 0x10, // add esp, 0x10
        0x5b, // pop ebx
        0xc3, // ret
    ];
    for fixed_mode in [false, true] {
        let img = switch_image(code, &[], fixed_mode, |_| {});
        let ix = Index::parse(BASE, &img).unwrap();
        let r = analyze_fn(&ix, &img, TEXT, None, &CFG);
        assert_eq!(r.status, Status::Private, "fixed={fixed_mode}");
        assert!(r.exact.len() >= 2, "expected proven stack accesses");
    }
}

#[test]
fn fpo_ebp_slot_and_entry_ebp_guard_in_summarize() {
    const H: u32 = 0x1800;

    // 1. Positive: FPO `mov [esp+k], ebp` / `xor ebp, ebp` / `mov ebp, [esp+k]`
    //    recovers `ESP` across a stdcall 4 callee AND proves `max_arg = Some(4)`
    //    so a caller spill above `[esp+4]` survives!
    let h_fpo_ok = asm_at(H, |a| {
        a.sub(esp, 0x10).unwrap();
        a.mov(dword_ptr(esp + 0xc), ebp).unwrap();
        a.xor(ebp, ebp).unwrap();
        a.inc(ebp).unwrap();
        a.mov(eax, dword_ptr(esp + 0x14)).unwrap(); // arg0 at [entry_esp + 4]
        a.add(eax, ebp).unwrap();
        a.mov(ebp, dword_ptr(esp + 0xc)).unwrap();
        a.add(esp, 0x10).unwrap();
        a.ret_1(4).unwrap();
    });
    let caller_fpo_spill = asm(|a| {
        a.sub(esp, 0x10).unwrap(); // 0: Base -0x10
        a.lea(eax, ptr(esp + 0xc)).unwrap(); // 1: &local
        a.mov(dword_ptr(esp + 8), eax).unwrap(); // 2: spill at Base -8
        a.xor(eax, eax).unwrap(); // 3
        a.push(7).unwrap(); // 4: clean arg0 at Base -0x14 (spill now at [esp+0xc])
        a.call(BASE + H as u64).unwrap(); // 5: FPO stdcall 4 (pops 4, max_arg = Some(4))
        a.mov(dword_ptr(esp + 4), eax).unwrap(); // 6: post-call local store (needs ESP recovery!)
        a.mov(edx, dword_ptr(esp + 8)).unwrap(); // 7: reload surviving spill
        a.mov(dword_ptr(edx), eax).unwrap(); // 8: frame write via reloaded spill
        a.xor(edx, edx).unwrap(); // 9: clear tainted edx before ret
        a.add(esp, 0x10).unwrap(); // 10
        a.ret().unwrap();
    });
    let (s, ex, _) = run_with_helpers(&caller_fpo_spill, &[(H, h_fpo_ok)]);
    assert_eq!(s, Status::Private);
    let ps = pcs(&caller_fpo_spill);
    assert!(ex.contains(&ps[6]), "post-FPO-call local must be proven");
    assert!(ex.contains(&ps[7]), "surviving spill reload must be proven");

    // 2. Adversarial negatives: clobbering the FPO `s.slot` (direct overwrite, partial
    //    byte overwrite, indexed stack write, address-taken overwrite, or unknown call)
    //    MUST clear `s.slot = None` so `summarize()` returns `None` and post-call local
    //    stays unproven!
    let caller_esp_check = asm(|a| {
        a.sub(esp, 4).unwrap();
        a.push(1).unwrap();
        a.call(BASE + H as u64).unwrap();
        a.mov(dword_ptr(esp), eax).unwrap(); // post-call local: only proves if ESP recovered
        a.add(esp, 4).unwrap();
        a.ret().unwrap();
    });
    let post_va = pcs(&caller_esp_check)[3];
    let clobbered_fpo_cases = [
        // 2a: direct overwrite of `[esp+0xc]`
        asm_at(H, |a| {
            a.sub(esp, 0x10).unwrap();
            a.mov(dword_ptr(esp + 0xc), ebp).unwrap();
            a.mov(dword_ptr(esp + 0xc), 0).unwrap();
            a.mov(ebp, dword_ptr(esp + 0xc)).unwrap();
            a.add(esp, 0x10).unwrap();
            a.ret_1(4).unwrap();
        }),
        // 2b: partial byte overwrite `[esp+0xd]`
        asm_at(H, |a| {
            a.sub(esp, 0x10).unwrap();
            a.mov(dword_ptr(esp + 0xc), ebp).unwrap();
            a.mov(byte_ptr(esp + 0xd), 0).unwrap();
            a.mov(ebp, dword_ptr(esp + 0xc)).unwrap();
            a.add(esp, 0x10).unwrap();
            a.ret_1(4).unwrap();
        }),
        // 2c: indexed stack write `[esp+ecx*4]`
        asm_at(H, |a| {
            a.sub(esp, 0x10).unwrap();
            a.mov(dword_ptr(esp + 0xc), ebp).unwrap();
            a.mov(dword_ptr(esp + ecx * 4), eax).unwrap();
            a.mov(ebp, dword_ptr(esp + 0xc)).unwrap();
            a.add(esp, 0x10).unwrap();
            a.ret_1(4).unwrap();
        }),
        // 2d: address of slot taken via `lea eax, [esp+0xc]; mov [eax], 0`
        asm_at(H, |a| {
            a.sub(esp, 0x10).unwrap();
            a.mov(dword_ptr(esp + 0xc), ebp).unwrap();
            a.lea(eax, ptr(esp + 0xc)).unwrap();
            a.mov(dword_ptr(eax), 0).unwrap();
            a.mov(ebp, dword_ptr(esp + 0xc)).unwrap();
            a.add(esp, 0x10).unwrap();
            a.ret_1(4).unwrap();
        }),
        // 2e: unknown call (`SLOT_SLEEP`) before restore
        asm_at(H, |a| {
            a.sub(esp, 0x10).unwrap();
            a.mov(dword_ptr(esp + 0xc), ebp).unwrap();
            a.push(0).unwrap();
            a.call(dword_ptr(SLOT_SLEEP)).unwrap();
            a.mov(ebp, dword_ptr(esp + 0xc)).unwrap();
            a.add(esp, 0x10).unwrap();
            a.ret_1(4).unwrap();
        }),
    ];
    for (idx, h) in clobbered_fpo_cases.iter().enumerate() {
        let (s, ex, _) = run_with_helpers(&caller_esp_check, &[(H, h.clone())]);
        assert_eq!(s, Status::Private, "case {idx}");
        assert!(
            !ex.contains(&post_va),
            "case {idx}: clobbered FPO slot must NOT recover ESP"
        );
    }

    // 3. Adversarial negatives (`E::Entry` `ebp` guard in `summarize()`):
    //    Caller has a standard EBP frame (`ebp = Frame(Base, -4)`) with a spilled frame
    //    pointer at `[ebp - 4]` (`[esp + 8]`). Callee reads caller's `[ebp - 4]` (or copies
    //    `E::Entry` `ebp` / walks saved frame chain) and leaks it: `summarize()` MUST drop
    //    `max_arg = None` so the caller escapes `Escape::Call`!
    let caller_ebp_spill = asm(|a| {
        a.push(ebp).unwrap(); // Base -4
        a.mov(ebp, esp).unwrap(); // ebp = Base -4
        a.sub(esp, 0x10).unwrap(); // esp = Base -0x14
        a.lea(eax, ptr(ebp - 0x10)).unwrap(); // &local
        a.mov(dword_ptr(ebp - 4), eax).unwrap(); // spill at [esp + 0xc] (bit 3)
        a.xor(eax, eax).unwrap();
        a.call(BASE + H as u64).unwrap();
        a.leave().unwrap();
        a.ret().unwrap();
    });
    let ebp_reader_cases = [
        // 3a: direct read of caller's `[ebp - 4]`
        asm_at(H, |a| {
            a.mov(eax, dword_ptr(ebp - 4)).unwrap();
            a.mov(dword_ptr(0x40_3800u32), eax).unwrap();
            a.ret().unwrap();
        }),
        // 3b: `lea eax, [ebp - 4]; mov edx, [eax]`
        asm_at(H, |a| {
            a.lea(eax, ptr(ebp - 4)).unwrap();
            a.mov(edx, dword_ptr(eax)).unwrap();
            a.mov(dword_ptr(0x40_3800u32), edx).unwrap();
            a.ret().unwrap();
        }),
        // 3c: `mov eax, ebp; mov edx, [eax - 4]`
        asm_at(H, |a| {
            a.mov(eax, ebp).unwrap();
            a.mov(edx, dword_ptr(eax - 4)).unwrap();
            a.mov(dword_ptr(0x40_3800u32), edx).unwrap();
            a.ret().unwrap();
        }),
        // 3d: `push ebp; mov ebp, esp; mov eax, [ebp]; mov edx, [eax - 4]; pop ebp; ret`
        asm_at(H, |a| {
            a.push(ebp).unwrap();
            a.mov(ebp, esp).unwrap();
            a.mov(eax, dword_ptr(ebp)).unwrap();
            a.mov(edx, dword_ptr(eax - 4)).unwrap();
            a.mov(dword_ptr(0x40_3800u32), edx).unwrap();
            a.pop(ebp).unwrap();
            a.ret().unwrap();
        }),
    ];
    for (idx, h) in ebp_reader_cases.iter().enumerate() {
        let (s, _, _) = run_with_helpers(&caller_ebp_spill, &[(H, h.clone())]);
        assert_eq!(
            s,
            Status::Escaped(Escape::Call),
            "case {idx}: callee reading E::Entry ebp must drop max_arg and escape Call"
        );
    }
}

#[test]
fn expanded_win32_stdcall_tables_and_spill_survival() {
    // 1. Verify expanded Win32 __stdcall tables across DLLs and confirm `KERNEL32!Sleep`
    //    and variadic `USER32!wsprintfA` stay `Import::Other`.
    let code = asm(|a| a.ret().unwrap());
    type DllImports<'a> = (&'a [u8], &'a [(&'a [u8], Import)]);
    let dll_imports: &[DllImports<'_>] = &[
        (
            b"KERNEL32.dll",
            &[
                (b"GetTickCount64", Import::Stdcall(0)),
                (b"AcquireSRWLockExclusive", Import::Stdcall(4)),
                (b"CreateFileW", Import::Stdcall(28)),
                (b"Sleep", Import::Other),
            ],
        ),
        (
            b"USER32.dll",
            &[
                (b"GetSystemMetrics", Import::Stdcall(4)),
                (b"PeekMessageA", Import::Stdcall(20)),
                (b"wsprintfA", Import::Other),
            ],
        ),
        (
            b"GDI32.dll",
            &[
                (b"SelectObject", Import::Stdcall(8)),
                (b"BitBlt", Import::Stdcall(36)),
            ],
        ),
        (
            b"WINMM.dll",
            &[
                (b"timeGetTime", Import::Stdcall(0)),
                (b"timeBeginPeriod", Import::Stdcall(4)),
            ],
        ),
        (
            b"ADVAPI32.dll",
            &[
                (b"RegCloseKey", Import::Stdcall(4)),
                (b"RegOpenKeyExA", Import::Stdcall(20)),
            ],
        ),
        (
            b"WS2_32.dll",
            &[
                (b"closesocket", Import::Stdcall(4)),
                (b"recv", Import::Stdcall(16)),
            ],
        ),
        (
            b"NTDLL.dll",
            &[
                (b"RtlEnterCriticalSection", Import::Stdcall(4)),
                (b"RtlAllocateHeap", Import::Stdcall(12)),
            ],
        ),
        (
            b"OLE32.dll",
            &[
                (b"CoTaskMemFree", Import::Stdcall(4)),
                (b"CoCreateInstance", Import::Stdcall(20)),
            ],
        ),
        (b"XINPUT1_3.dll", &[(b"XInputGetState", Import::Stdcall(8))]),
    ];
    let mut expected_slots: Vec<(u32, Import)> = Vec::new();
    let img = image(&code, &[TEXT], |img| {
        // Place import descriptors at 0x2400, names/thunks at 0x2600..0x2f00.
        let idt_base = 0x2400usize;
        let mut cursor = 0x2600usize;
        p32(img, 0x98 + 96 + 8, idt_base as u32);
        p32(img, 0x98 + 96 + 12, ((dll_imports.len() + 1) * 20) as u32);
        for (dll_idx, &(dll, syms)) in dll_imports.iter().enumerate() {
            let desc = idt_base + dll_idx * 20;
            let name_rva = cursor;
            put(img, name_rva, dll);
            img[name_rva + dll.len()] = 0;
            cursor = (cursor + dll.len() + 4) & !3;
            let oft_rva = cursor;
            cursor += (syms.len() + 1) * 4;
            let ft_rva = cursor;
            cursor += (syms.len() + 1) * 4;
            p32(img, desc, oft_rva as u32);
            p32(img, desc + 12, name_rva as u32);
            p32(img, desc + 16, ft_rva as u32);
            for (sym_idx, &(sym, want)) in syms.iter().enumerate() {
                let ibn = cursor;
                put(img, ibn, &[0, 0]);
                put(img, ibn + 2, sym);
                img[ibn + 2 + sym.len()] = 0;
                cursor = (cursor + 2 + sym.len() + 4) & !3;
                p32(img, oft_rva + sym_idx * 4, ibn as u32);
                p32(img, ft_rva + sym_idx * 4, ibn as u32);
                expected_slots.push(((BASE as u32) + (ft_rva + sym_idx * 4) as u32, want));
            }
            p32(img, oft_rva + syms.len() * 4, 0);
            p32(img, ft_rva + syms.len() * 4, 0);
        }
        // Zero terminator descriptor.
        put(img, idt_base + dll_imports.len() * 20, &[0u8; 20]);
    });
    let ix = Index::parse(BASE, &img).unwrap();
    for (slot_va, want) in expected_slots {
        assert_eq!(ix.import(slot_va), want, "slot {slot_va:#x}");
    }

    // 2. Positive + Negative (`Stdcall(4)` spill survival vs tainted `[esp+0]` / `ecx`):
    const SLOT_TLS: u32 = 0x40_2044;
    const SLOT_WFSO: u32 = 0x40_2048;
    const SLOT_STRLEN: u32 = 0x40_2008;
    let add_imports = |img: &mut Vec<u8>| {
        // Append `TlsGetValue` (Stdcall(4)) and `WaitForSingleObject` (Stdcall(8)) to KERNEL32.
        put(img, 0x2330, b"\0\0TlsGetValue\0");
        put(img, 0x2348, b"\0\0WaitForSingleObject\0");
        p32(img, 0x2044, 0x2330);
        p32(img, 0x2054, 0x2330);
        p32(img, 0x2048, 0x2348);
        p32(img, 0x2058, 0x2348);
        // Append `strlen` (NoCapture, 4 bytes) to CRT (`0x2000..0x2008` are memcpy/malloc).
        put(img, 0x2370, b"\0\0strlen\0");
        p32(img, 0x2008, 0x2370);
        p32(img, 0x2018, 0x2370);
    };

    // 2a. Positive: spill `&local` at `[esp+8]`, push clean `0` (`[esp+0]`, spill at `[esp+0xc]`),
    //     call `TlsGetValue` (`Stdcall(4)`): spill survives shifted to `[esp+8]`, post-call local
    //     proves, and reloading the spill stays exact.
    let tls_spill_ok = asm(|a| {
        a.sub(esp, 0x10).unwrap(); // 0
        a.lea(eax, ptr(esp + 0xc)).unwrap(); // 1
        a.mov(dword_ptr(esp + 8), eax).unwrap(); // 2: spill at Base -8
        a.xor(eax, eax).unwrap(); // 3
        a.push(0).unwrap(); // 4: clean arg0 (spill at [esp+0xc], bit 3)
        a.call(dword_ptr(SLOT_TLS)).unwrap(); // 5: Stdcall(4) -> pops 4
        a.mov(dword_ptr(esp + 4), eax).unwrap(); // 6: post-call local
        a.mov(edx, dword_ptr(esp + 8)).unwrap(); // 7: reload surviving spill
        a.mov(dword_ptr(edx), eax).unwrap(); // 8: write through spill
        a.xor(edx, edx).unwrap(); // 9: clear tainted edx before ret
        a.add(esp, 0x10).unwrap();
        a.ret().unwrap();
    });
    let (s, ex, _) = run_with(&tls_spill_ok, &[TEXT], add_imports);
    assert_eq!(s, Status::Private);
    let ps = pcs(&tls_spill_ok);
    assert!(ex.contains(&ps[6]), "post-TlsGetValue local must prove");

    // 2b. Negative: surviving spill reloaded and stored to global MUST still escape `Store`!
    let tls_spill_leak = asm(|a| {
        a.sub(esp, 0x10).unwrap();
        a.lea(eax, ptr(esp + 0xc)).unwrap();
        a.mov(dword_ptr(esp + 8), eax).unwrap();
        a.xor(eax, eax).unwrap();
        a.push(0).unwrap();
        a.call(dword_ptr(SLOT_TLS)).unwrap();
        a.mov(edx, dword_ptr(esp + 8)).unwrap();
        a.mov(dword_ptr(0x40_3800u32), edx).unwrap();
        a.add(esp, 0x10).unwrap();
        a.ret().unwrap();
    });
    let (s, _, _) = run_with(&tls_spill_leak, &[TEXT], add_imports);
    assert_eq!(s, Status::Escaped(Escape::Store));

    // 2c. Negative: tainted `[esp+0]` passed to `TlsGetValue` (`Stdcall(4)`) MUST escape `Call`!
    let tls_bad_arg0 = asm(|a| {
        a.sub(esp, 0x10).unwrap();
        a.lea(eax, ptr(esp + 0xc)).unwrap();
        a.push(eax).unwrap();
        a.xor(eax, eax).unwrap();
        a.call(dword_ptr(SLOT_TLS)).unwrap();
        a.add(esp, 0x10).unwrap();
        a.ret().unwrap();
    });
    let (s, _, _) = run_with(&tls_bad_arg0, &[TEXT], add_imports);
    assert_eq!(s, Status::Escaped(Escape::Call));

    // 2d. Negative: clean `[esp+0]` + tainted `[esp+4]` passed to `WaitForSingleObject`
    //     (`Stdcall(8)`) MUST escape `Call`!
    let wfso_bad_arg1 = asm(|a| {
        a.sub(esp, 0x10).unwrap();
        a.lea(eax, ptr(esp + 0xc)).unwrap();
        a.push(eax).unwrap(); // arg1 at [esp+4]
        a.push(0).unwrap(); // arg0 at [esp+0]
        a.xor(eax, eax).unwrap();
        a.call(dword_ptr(SLOT_WFSO)).unwrap();
        a.add(esp, 0x10).unwrap();
        a.ret().unwrap();
    });
    let (s, _, _) = run_with(&wfso_bad_arg1, &[TEXT], add_imports);
    assert_eq!(s, Status::Escaped(Escape::Call));

    // 2e. Negative: tainted register `ecx` across `Stdcall(4)` MUST escape `Call`!
    let tls_bad_reg = asm(|a| {
        a.sub(esp, 0x10).unwrap();
        a.lea(ecx, ptr(esp + 0xc)).unwrap();
        a.push(0).unwrap();
        a.call(dword_ptr(SLOT_TLS)).unwrap();
        a.xor(ecx, ecx).unwrap();
        a.add(esp, 0x10).unwrap();
        a.ret().unwrap();
    });
    let (s, _, _) = run_with(&tls_bad_reg, &[TEXT], add_imports);
    assert_eq!(s, Status::Escaped(Escape::Call));

    // 3. Exact `NOCAPTURE` cdecl arg width (`strlen: 4` vs `memcpy: 12`):
    //    Spill `&local` (`esp + 4`, BELOW the spill slot `[esp + 8]`) at `[esp + 8]` (bit 2).
    //    Calling `strlen(global)` (4B arg `[esp+0]` clean!) does NOT pass any frame pointer,
    //    so `eax` is untainted (`mov [global], eax` stays Private!).
    let strlen_clean = asm(|a| {
        a.sub(esp, 0x10).unwrap();
        a.lea(eax, ptr(esp + 4)).unwrap();
        a.mov(dword_ptr(esp + 8), eax).unwrap(); // bit 2 tainted, arg_lo = esp + 4
        a.mov(dword_ptr(esp), 0x40_3800u32).unwrap(); // bit 0 clean
        a.xor(eax, eax).unwrap();
        a.call(dword_ptr(SLOT_STRLEN)).unwrap(); // 4B arg window -> bit 0 clean!
        a.mov(dword_ptr(0x40_3800u32), eax).unwrap(); // eax must be Top!
        a.add(esp, 0x10).unwrap();
        a.ret().unwrap();
    });
    let (s, _, _) = run_with(&strlen_clean, &[TEXT], add_imports);
    assert_eq!(
        s,
        Status::Private,
        "strlen(global) with spill at [esp+8] must stay Private"
    );

    //    Same spill at `[esp + 8]` (bit 2, pointing to `esp + 4`), now calling `memcpy` (12B arg
    //    window `0..12`, overlaps bit 2!): `arg_lo = esp + 4 < top = 12` MUST escape `Call`!
    let memcpy_overlap = asm(|a| {
        a.sub(esp, 0x10).unwrap();
        a.lea(eax, ptr(esp + 4)).unwrap();
        a.mov(dword_ptr(esp + 8), eax).unwrap(); // bit 2 inside memcpy's 12B arg window!
        a.mov(dword_ptr(esp), 0x40_3800u32).unwrap();
        a.mov(dword_ptr(esp + 4), 0x40_3800u32).unwrap();
        a.xor(eax, eax).unwrap();
        a.call(dword_ptr(SLOT_MEMCPY)).unwrap();
        a.add(esp, 0x10).unwrap();
        a.ret().unwrap();
    });
    let (s, _, _) = run_with(&memcpy_overlap, &[TEXT], add_imports);
    assert_eq!(
        s,
        Status::Escaped(Escape::Call),
        "memcpy seeing spilled ptr with arg_lo < top must escape Call"
    );
}

#[test]
fn index_parse_shrinks_all_tables_to_fit() {
    let mut code = Vec::new();
    for _ in 0..40 {
        code.extend_from_slice(&asm(|a| {
            a.push(ebp).unwrap();
            a.mov(ebp, esp).unwrap();
            a.call(0x40_1000u64).unwrap();
            a.pop(ebp).unwrap();
            a.ret().unwrap();
        }));
    }
    let img = image(&code, &[TEXT], |_| {});
    let ix = Index::parse(BASE, &img).expect("Index::parse");
    assert_eq!(ix.exec.capacity(), ix.exec.len());
    assert_eq!(ix.slots.capacity(), ix.slots.len());
    assert_eq!(ix.roots.capacity(), ix.roots.len());
    assert_eq!(ix.ext.capacity(), ix.ext.len());
    assert_eq!(ix.rel32.capacity(), ix.rel32.len());
    assert_eq!(ix.eh.capacity(), ix.eh.len());
    assert_eq!(ix.ptrs.capacity(), ix.ptrs.len());
    assert_eq!(ix.ro.capacity(), ix.ro.len());
    assert_eq!(ix.rel_src.capacity(), ix.rel_src.len());
    assert_eq!(ix.ro_rel_src.capacity(), ix.ro_rel_src.len());
    assert_eq!(ix.rel_sites.capacity(), ix.rel_sites.len());
    assert_eq!(ix.anch.capacity(), ix.anch.len());
    assert!(ix.heap_bytes() > core::mem::size_of::<Index>());
}

#[test]
fn callee_reading_parent_ebp_escapes() {
    const H: u32 = TEXT + 0x200;
    let caller = asm(|a| {
        a.push(ebp).unwrap();
        a.mov(ebp, esp).unwrap();
        a.sub(esp, 0x10).unwrap();
        a.mov(dword_ptr(ebp - 4), 7u32).unwrap(); // 3: pre-call (temporal may prove)
        a.call(BASE + H as u64).unwrap(); // 4
        a.mov(dword_ptr(ebp - 8), 1u32).unwrap(); // 5: post-call
        a.mov(eax, dword_ptr(ebp - 8)).unwrap(); // 6: post-call
        a.mov(esp, ebp).unwrap();
        a.pop(ebp).unwrap();
        a.ret().unwrap();
    });

    let to_va = |v: &[u32]| -> Vec<u64> { v.iter().map(|&r| BASE + r as u64).collect() };

    // 1. Funclet reading parent's EBP and publishing `&[ebp - 8]` must escape
    // under both WHOLE_FRAME and temporal default (post-call slots never proven).
    let funclet_escape = asm_at(H, |a| {
        a.lea(eax, ptr(ebp - 8)).unwrap();
        a.mov(dword_ptr(G), eax).unwrap();
        a.ret().unwrap();
    });
    let mut img = image(&caller, &[TEXT, H], |im| {
        put(im, H as usize, &funclet_escape);
    });
    let ix = Index::parse(BASE, &img).unwrap();
    let r_whole = analyze_fn(&ix, &img, TEXT, None, &Config::WHOLE_FRAME);
    assert_eq!(r_whole.status, Status::Escaped(Escape::Call));
    assert!(r_whole.exact.is_empty());
    let r_temp = analyze_fn(&ix, &img, TEXT, None, &Config::default());
    assert_eq!(r_temp.status, Status::Escaped(Escape::Call));
    let pr = proven(&caller, &to_va(&r_temp.exact), &to_va(&r_temp.derived));
    assert!(pr.contains(&3), "pre-call slot stays proven: {pr:?}");
    assert!(
        !pr.contains(&5) && !pr.contains(&6),
        "post-call slots must NOT be proven after EBP-reading funclet: {pr:?}"
    );

    // 2. Callee saving EBP then reading its own `[ebp]` chain slot to publish
    // caller's EBP must also escape.
    let chain_walk = asm_at(H, |a| {
        a.push(ebp).unwrap();
        a.mov(ebp, esp).unwrap();
        a.mov(eax, dword_ptr(ebp)).unwrap();
        a.mov(dword_ptr(G), eax).unwrap();
        a.pop(ebp).unwrap();
        a.ret().unwrap();
    });
    img = image(&caller, &[TEXT, H], |im| {
        put(im, H as usize, &chain_walk);
    });
    let ix = Index::parse(BASE, &img).unwrap();
    assert_eq!(
        analyze_fn(&ix, &img, TEXT, None, &Config::WHOLE_FRAME).status,
        Status::Escaped(Escape::Call)
    );

    // 3. Unknown indirect call with live EBP frame must escape post-call slots.
    let indir_caller = asm(|a| {
        a.push(ebp).unwrap();
        a.mov(ebp, esp).unwrap();
        a.sub(esp, 0x10).unwrap();
        a.mov(dword_ptr(ebp - 4), 7u32).unwrap(); // 3
        a.call(eax).unwrap(); // 4
        a.mov(dword_ptr(ebp - 8), 1u32).unwrap(); // 5
        a.mov(esp, ebp).unwrap();
        a.pop(ebp).unwrap();
        a.ret().unwrap();
    });
    let img_indir = image(&indir_caller, &[TEXT], |_| {});
    let ix_indir = Index::parse(BASE, &img_indir).unwrap();
    let r_indir = analyze_fn(&ix_indir, &img_indir, TEXT, None, &Config::default());
    assert_eq!(r_indir.status, Status::Escaped(Escape::Call));
    let pr_indir = proven(
        &indir_caller,
        &to_va(&r_indir.exact),
        &to_va(&r_indir.derived),
    );
    assert!(!pr_indir.contains(&5), "post-indirect-call must not prove");

    // 4. Standard EBP-clean local callee (`push ebp; mov ebp, esp; ...; pop ebp; ret`)
    // still keeps the caller fully `Private`.
    let clean_callee = asm_at(H, |a| {
        a.push(ebp).unwrap();
        a.mov(ebp, esp).unwrap();
        a.mov(eax, 42u32).unwrap();
        a.pop(ebp).unwrap();
        a.ret().unwrap();
    });
    img = image(&caller, &[TEXT, H], |im| {
        put(im, H as usize, &clean_callee);
    });
    let ix = Index::parse(BASE, &img).unwrap();
    let r_clean = analyze_fn(&ix, &img, TEXT, None, &Config::WHOLE_FRAME);
    assert_eq!(r_clean.status, Status::Private);
    let pr_clean = proven(&caller, &to_va(&r_clean.exact), &to_va(&r_clean.derived));
    assert!(pr_clean.contains(&5) && pr_clean.contains(&6));

    // 5. Local helper that reads `[ebp - 8]` without capturing it is still proven
    // safe via `local_nocap`.
    let nocap_reader = asm_at(H, |a| {
        a.mov(eax, dword_ptr(ebp - 8)).unwrap();
        a.add(eax, 1u32).unwrap();
        a.ret().unwrap();
    });
    img = image(&caller, &[TEXT, H], |im| {
        put(im, H as usize, &nocap_reader);
    });
    let ix = Index::parse(BASE, &img).unwrap();
    let r_nocap = analyze_fn(&ix, &img, TEXT, None, &Config::WHOLE_FRAME);
    assert_eq!(r_nocap.status, Status::Private);
}

#[test]
fn ebp_clean_adversarial_callees_and_nested_nocap_escape() {
    const H: u32 = 0x1200;
    const K: u32 = 0x1300;
    let to_va = |v: &[u32]| -> Vec<u64> { v.iter().map(|&r| BASE + r as u64).collect() };

    let caller = asm(|a| {
        a.push(ebp).unwrap();
        a.mov(ebp, esp).unwrap();
        a.sub(esp, 0x10).unwrap();
        a.mov(dword_ptr(ebp - 4), 7u32).unwrap(); // 3
        a.call(BASE + H as u64).unwrap(); // 4
        a.mov(dword_ptr(ebp - 8), 1u32).unwrap(); // 5
        a.mov(eax, dword_ptr(ebp - 8)).unwrap(); // 6
        a.mov(esp, ebp).unwrap();
        a.pop(ebp).unwrap();
        a.ret().unwrap();
    });

    let assert_escapes = |name: &str, helpers: &[(u32, Vec<u8>)]| {
        let mut roots = vec![TEXT];
        roots.extend(helpers.iter().map(|h| h.0));
        let img = image(&caller, &roots, |im| {
            for (r, c) in helpers {
                put(im, *r as usize, c);
            }
        });
        let ix = Index::parse(BASE, &img).unwrap();
        let r = analyze_fn(&ix, &img, TEXT, None, &Config::default());
        let pr = proven(&caller, &to_va(&r.exact), &to_va(&r.derived));
        assert!(
            !pr.contains(&5) && !pr.contains(&6),
            "{name}: post-call slots must NOT be proven (status={:?}, proven={pr:?})",
            r.status
        );
    };

    // 1. Alias `ESP` before `push ebp`, then read saved `EBP` through alias.
    assert_escapes(
        "sp_alias_before_save",
        &[(
            H,
            asm_at(H, |a| {
                a.mov(eax, esp).unwrap();
                a.push(ebp).unwrap();
                a.mov(ecx, dword_ptr(eax - 4)).unwrap();
                a.mov(dword_ptr(G), ecx).unwrap();
                a.pop(ebp).unwrap();
                a.ret().unwrap();
            }),
        )],
    );
    // 2. `lea eax, [esp - 4]` before `push ebp`, then read saved `EBP` through alias.
    assert_escapes(
        "lea_alias_before_save",
        &[(
            H,
            asm_at(H, |a| {
                a.lea(eax, ptr(esp - 4)).unwrap();
                a.push(ebp).unwrap();
                a.mov(ecx, dword_ptr(eax)).unwrap();
                a.mov(dword_ptr(G), ecx).unwrap();
                a.pop(ebp).unwrap();
                a.ret().unwrap();
            }),
        )],
    );
    // 3. Double `push ebp` leaves first saved slot untracked.
    assert_escapes(
        "double_save",
        &[(
            H,
            asm_at(H, |a| {
                a.push(ebp).unwrap();
                a.push(ebp).unwrap();
                a.mov(eax, dword_ptr(esp + 4)).unwrap();
                a.mov(dword_ptr(G), eax).unwrap();
                a.pop(ebp).unwrap();
                a.pop(ecx).unwrap();
                a.ret().unwrap();
            }),
        )],
    );
    // 4. Control-flow merge drops `s.slot` (`push ebp` vs `push 0`), then `pop eax`.
    assert_escapes(
        "merge_drops_slot",
        &[(
            H,
            asm_at(H, |a| {
                let mut l = a.create_label();
                let mut j = a.create_label();
                a.test(eax, eax).unwrap();
                a.je(l).unwrap();
                a.push(ebp).unwrap();
                a.jmp(j).unwrap();
                a.set_label(&mut l).unwrap();
                a.push(0i32).unwrap();
                a.set_label(&mut j).unwrap();
                a.pop(eax).unwrap();
                a.mov(dword_ptr(G), eax).unwrap();
                a.ret().unwrap();
            }),
        )],
    );
    assert_escapes(
        "merge_drops_slot_swapped",
        &[(
            H,
            asm_at(H, |a| {
                let mut l = a.create_label();
                let mut j = a.create_label();
                a.test(eax, eax).unwrap();
                a.je(l).unwrap();
                a.push(0i32).unwrap();
                a.jmp(j).unwrap();
                a.set_label(&mut l).unwrap();
                a.push(ebp).unwrap();
                a.set_label(&mut j).unwrap();
                a.pop(eax).unwrap();
                a.mov(dword_ptr(G), eax).unwrap();
                a.ret().unwrap();
            }),
        )],
    );
    // 5. Merge drops `E::Entry` on one arm while keeping `s.slot`, then leaks `ebp`.
    assert_escapes(
        "merge_drops_entry_ebp",
        &[(
            H,
            asm_at(H, |a| {
                let mut l = a.create_label();
                a.push(ebp).unwrap();
                a.test(eax, eax).unwrap();
                a.je(l).unwrap();
                a.xor(ebp, ebp).unwrap();
                a.set_label(&mut l).unwrap();
                a.mov(dword_ptr(G), ebp).unwrap();
                a.pop(ebp).unwrap();
                a.ret().unwrap();
            }),
        )],
    );
    // 6. Indexed stack write clears `s.slot` conservatively without proving overwrite.
    assert_escapes(
        "inexact_write_drops_slot",
        &[(
            H,
            asm_at(H, |a| {
                a.push(ebp).unwrap();
                a.mov(dword_ptr(esp + ecx * 4 - 0x40), 0u32).unwrap();
                a.pop(eax).unwrap();
                a.mov(dword_ptr(G), eax).unwrap();
                a.ret().unwrap();
            }),
        )],
    );
    // 7. Passing `EBP` as an argument to cdecl/stdcall imports (`malloc` / `CloseHandle`).
    assert_escapes(
        "push_ebp_cdecl_import_arg",
        &[(
            H,
            asm_at(H, |a| {
                a.push(ebp).unwrap();
                a.call(dword_ptr(SLOT_MALLOC)).unwrap();
                a.pop(ecx).unwrap();
                a.ret().unwrap();
            }),
        )],
    );
    {
        let h = asm_at(H, |a| {
            a.push(ebp).unwrap();
            a.call(dword_ptr(SLOT_SLEEP)).unwrap();
            a.ret().unwrap();
        });
        let img = image(&caller, &[TEXT, H], |im| {
            put(im, H as usize, &h);
            put(im, 0x2320, b"\0\0CloseHandle\0");
        });
        let ix = Index::parse(BASE, &img).unwrap();
        assert_eq!(ix.import(SLOT_SLEEP), Import::Stdcall(4));
        let r = analyze_fn(&ix, &img, TEXT, None, &Config::default());
        let pr = proven(&caller, &to_va(&r.exact), &to_va(&r.derived));
        assert!(
            !pr.contains(&5) && !pr.contains(&6),
            "push_ebp_stdcall4_import_arg must escape: {pr:?}"
        );
    }
    // 8. Nested `local_nocap`: `H` calls or tail-jumps `K`, which leaks `[ebp - 8]`.
    assert_escapes(
        "nested_direct_k_leaks",
        &[
            (
                H,
                asm_at(H, |a| {
                    a.call(BASE + K as u64).unwrap();
                    a.ret().unwrap();
                }),
            ),
            (
                K,
                asm_at(K, |a| {
                    a.lea(eax, ptr(ebp - 8)).unwrap();
                    a.mov(dword_ptr(G), eax).unwrap();
                    a.ret().unwrap();
                }),
            ),
        ],
    );
    assert_escapes(
        "nested_tail_k_leaks",
        &[
            (
                H,
                asm_at(H, |a| {
                    a.jmp(BASE + K as u64).unwrap();
                }),
            ),
            (
                K,
                asm_at(K, |a| {
                    a.lea(eax, ptr(ebp - 8)).unwrap();
                    a.mov(dword_ptr(G), eax).unwrap();
                    a.ret().unwrap();
                }),
            ),
        ],
    );
    // 9. Nested `local_nocap` WITH a tainted register (`ecx = &local`): both direct
    // call (`call K`) and tail call (`jmp K`) must escape when `K` leaks `[ebp - 8]`.
    let tainted_caller = asm(|a| {
        a.push(ebp).unwrap();
        a.mov(ebp, esp).unwrap();
        a.sub(esp, 0x10).unwrap();
        a.lea(ecx, ptr(ebp - 4)).unwrap(); // 3
        a.call(BASE + H as u64).unwrap(); // 4
        a.mov(dword_ptr(ebp - 8), 1u32).unwrap(); // 5
        a.mov(esp, ebp).unwrap();
        a.pop(ebp).unwrap();
        a.ret().unwrap();
    });
    let k_tainted_leak = asm_at(K, |a| {
        a.mov(edx, dword_ptr(ecx)).unwrap();
        a.lea(eax, ptr(ebp - 8)).unwrap();
        a.mov(dword_ptr(G), eax).unwrap();
        a.ret().unwrap();
    });
    for (name, h_code) in [
        (
            "nested_tainted_call_k_leaks",
            asm_at(H, |a| {
                a.call(BASE + K as u64).unwrap();
                a.ret().unwrap();
            }),
        ),
        (
            "nested_tainted_tail_k_leaks",
            asm_at(H, |a| {
                a.jmp(BASE + K as u64).unwrap();
            }),
        ),
    ] {
        let img = image(&tainted_caller, &[TEXT, H, K], |im| {
            put(im, H as usize, &h_code);
            put(im, K as usize, &k_tainted_leak);
        });
        let ix = Index::parse(BASE, &img).unwrap();
        let r = analyze_fn(&ix, &img, TEXT, None, &Config::default());
        let pr = proven(&tainted_caller, &to_va(&r.exact), &to_va(&r.derived));
        assert!(
            !pr.contains(&5),
            "{name}: post-call slot must NOT be proven (status={:?}, proven={pr:?})",
            r.status
        );
    }

    // 10. `NoCapture` import (`memcpy`) passed `EBP`: return value in `EAX` or
    // re-reading the pushed argument slot after the call must escape.
    assert_escapes(
        "nocap_returns_ebp",
        &[(
            H,
            asm_at(H, |a| {
                a.push(4i32).unwrap();
                a.push(G as i32).unwrap();
                a.push(ebp).unwrap();
                a.call(dword_ptr(SLOT_MEMCPY)).unwrap();
                a.add(esp, 12).unwrap();
                a.mov(dword_ptr(G), eax).unwrap();
                a.ret().unwrap();
            }),
        )],
    );
    assert_escapes(
        "nocap_arg_slot_reread",
        &[(
            H,
            asm_at(H, |a| {
                a.push(4i32).unwrap();
                a.push(G as i32).unwrap();
                a.push(ebp).unwrap();
                a.call(dword_ptr(SLOT_MEMCPY)).unwrap();
                a.pop(ecx).unwrap();
                a.add(esp, 8).unwrap();
                a.mov(dword_ptr(G), ecx).unwrap();
                a.ret().unwrap();
            }),
        )],
    );
    // 11. Partial 16-bit push overwriting only the top half of a discarded saved `EBP` slot.
    assert_escapes(
        "push16_partial",
        &[(
            H,
            asm_at(H, |a| {
                a.push(ebp).unwrap();
                a.add(esp, 4).unwrap();
                a.push(ax).unwrap();
                a.mov(cx, word_ptr(esp - 2)).unwrap();
                a.mov(word_ptr(G), cx).unwrap();
                a.add(esp, 2).unwrap();
                a.ret().unwrap();
            }),
        )],
    );
    // 12. FPO caller passes `&local` in `ecx` (or on stack); `H` builds its own
    // `EBP` frame and spills/leaves it there; funclet `K` reads `[ebp - 4]` / `[ebp + 8]`
    // and publishes it to `G` (must escape in both default and WHOLE_FRAME configs).
    let fpo_ecx_caller = asm(|a| {
        a.sub(esp, 0x10).unwrap(); // 0
        a.lea(ecx, ptr(esp + 4)).unwrap(); // 1
        a.call(BASE + H as u64).unwrap(); // 2
        a.mov(dword_ptr(esp + 4), 1u32).unwrap(); // 3
        a.mov(eax, dword_ptr(esp + 4)).unwrap(); // 4
        a.add(esp, 0x10).unwrap();
        a.ret().unwrap();
    });
    let fpo_arg_caller = asm(|a| {
        a.sub(esp, 0x10).unwrap(); // 0
        a.lea(ecx, ptr(esp + 4)).unwrap(); // 1
        a.push(ecx).unwrap(); // 2
        a.call(BASE + H as u64).unwrap(); // 3
        a.add(esp, 4).unwrap(); // 4
        a.mov(dword_ptr(esp + 4), 1u32).unwrap(); // 5
        a.mov(eax, dword_ptr(esp + 4)).unwrap(); // 6
        a.add(esp, 0x10).unwrap();
        a.ret().unwrap();
    });
    let assert_fpo_escapes = |name: &str,
                              fpo_caller: &[u8],
                              posts: &[usize],
                              helpers: &[(u32, Vec<u8>)]| {
        let mut roots = vec![TEXT];
        roots.extend(helpers.iter().map(|h| h.0));
        let img = image(fpo_caller, &roots, |im| {
            for (r, c) in helpers {
                put(im, *r as usize, c);
            }
        });
        let ix = Index::parse(BASE, &img).unwrap();
        for cfg in [Config::default(), Config::WHOLE_FRAME] {
            let r = analyze_fn(&ix, &img, TEXT, None, &cfg);
            let pr = proven(fpo_caller, &to_va(&r.exact), &to_va(&r.derived));
            assert!(
                posts.iter().all(|p| !pr.contains(p)),
                "{name}: post-call slots {posts:?} must NOT be proven (status={:?}, proven={pr:?})",
                r.status
            );
        }
    };
    assert_fpo_escapes(
        "ownframe_funclet_ecx",
        &fpo_ecx_caller,
        &[3, 4],
        &[
            (
                H,
                asm_at(H, |a| {
                    a.push(ebp).unwrap();
                    a.mov(ebp, esp).unwrap();
                    a.push(ecx).unwrap();
                    a.xor(ecx, ecx).unwrap();
                    a.call(BASE + K as u64).unwrap();
                    a.mov(esp, ebp).unwrap();
                    a.pop(ebp).unwrap();
                    a.ret().unwrap();
                }),
            ),
            (
                K,
                asm_at(K, |a| {
                    a.mov(eax, dword_ptr(ebp - 4)).unwrap();
                    a.mov(dword_ptr(G), eax).unwrap();
                    a.ret().unwrap();
                }),
            ),
        ],
    );
    assert_fpo_escapes(
        "ownframe_funclet_arg",
        &fpo_arg_caller,
        &[5, 6],
        &[
            (
                H,
                asm_at(H, |a| {
                    a.push(ebp).unwrap();
                    a.mov(ebp, esp).unwrap();
                    a.call(BASE + K as u64).unwrap();
                    a.mov(esp, ebp).unwrap();
                    a.pop(ebp).unwrap();
                    a.ret().unwrap();
                }),
            ),
            (
                K,
                asm_at(K, |a| {
                    a.mov(eax, dword_ptr(ebp + 8)).unwrap();
                    a.mov(dword_ptr(G), eax).unwrap();
                    a.ret().unwrap();
                }),
            ),
        ],
    );
    // 13. Self-recursive helper with own EBP frame that leaks parent's `[ebp - 4]` on base case.
    assert_fpo_escapes(
        "ownframe_self_rec_leaks_ebp",
        &fpo_ecx_caller,
        &[3, 4],
        &[(
            H,
            asm_at(H, |a| {
                let mut leak = a.create_label();
                a.test(edx, edx).unwrap();
                a.jz(leak).unwrap();
                a.push(ebp).unwrap();
                a.mov(ebp, esp).unwrap();
                a.push(ecx).unwrap();
                a.xor(ecx, ecx).unwrap();
                a.dec(edx).unwrap();
                a.call(BASE + H as u64).unwrap();
                a.mov(esp, ebp).unwrap();
                a.pop(ebp).unwrap();
                a.ret().unwrap();
                a.set_label(&mut leak).unwrap();
                a.mov(eax, dword_ptr(ebp - 4)).unwrap();
                a.mov(dword_ptr(G), eax).unwrap();
                a.ret().unwrap();
            }),
        )],
    );
    // 14. Self-recursive helper returning `&parent[ebp - 4]` in `EAX`, which the
    // parent dereferences to return `&local` and caller publishes to `G`.
    let pub_eax_caller = asm(|a| {
        a.sub(esp, 0x10).unwrap(); // 0
        a.lea(ecx, ptr(esp + 4)).unwrap(); // 1
        a.call(BASE + H as u64).unwrap(); // 2
        a.mov(dword_ptr(G), eax).unwrap(); // 3
        a.mov(dword_ptr(esp + 4), 1u32).unwrap(); // 4
        a.mov(eax, dword_ptr(esp + 4)).unwrap(); // 5
        a.add(esp, 0x10).unwrap();
        a.ret().unwrap();
    });
    assert_fpo_escapes(
        "selfrec_ret_ptr_deref",
        &pub_eax_caller,
        &[4, 5],
        &[(
            H,
            asm_at(H, |a| {
                let mut base = a.create_label();
                a.test(edx, edx).unwrap();
                a.jz(base).unwrap();
                a.push(ebp).unwrap();
                a.mov(ebp, esp).unwrap();
                a.push(ecx).unwrap();
                a.dec(edx).unwrap();
                a.call(BASE + H as u64).unwrap();
                a.mov(eax, dword_ptr(eax)).unwrap();
                a.mov(esp, ebp).unwrap();
                a.pop(ebp).unwrap();
                a.ret().unwrap();
                a.set_label(&mut base).unwrap();
                a.lea(eax, ptr(ebp - 4)).unwrap();
                a.ret().unwrap();
            }),
        )],
    );
    // 15. `K` captures `H`'s own `EBP` globally BEFORE `H` spills `&local` into
    // `[ebp - 4]`, then `L` reads `[captured_ebp - 4]` and publishes it.
    const L: u32 = 0x1400;
    assert_fpo_escapes(
        "own_ebp_captured_then_spill",
        &fpo_ecx_caller,
        &[3, 4],
        &[
            (
                H,
                asm_at(H, |a| {
                    a.push(ebp).unwrap();
                    a.mov(ebp, esp).unwrap();
                    a.sub(esp, 8).unwrap();
                    a.push(ebx).unwrap();
                    a.mov(ebx, ecx).unwrap();
                    a.xor(ecx, ecx).unwrap();
                    a.call(BASE + K as u64).unwrap();
                    a.mov(dword_ptr(ebp - 4), ebx).unwrap();
                    a.xor(ebx, ebx).unwrap();
                    a.call(BASE + L as u64).unwrap();
                    a.pop(ebx).unwrap();
                    a.mov(esp, ebp).unwrap();
                    a.pop(ebp).unwrap();
                    a.ret().unwrap();
                }),
            ),
            (
                K,
                asm_at(K, |a| {
                    a.mov(dword_ptr(G), ebp).unwrap();
                    a.ret().unwrap();
                }),
            ),
            (
                L,
                asm_at(L, |a| {
                    a.mov(eax, dword_ptr(G)).unwrap();
                    a.mov(eax, dword_ptr(eax - 4)).unwrap();
                    a.mov(dword_ptr(G + 4), eax).unwrap();
                    a.ret().unwrap();
                }),
            ),
        ],
    );
}
