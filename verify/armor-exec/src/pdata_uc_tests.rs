//! `.pdata` frame proofs against real execution: every function of a real
//! PE with a proof runs from its entry in Unicorn (an independent x86
//! emulator), following local calls, and every access of a proven
//! instruction must land in its own activation's frame (or, for an exact
//! callee-save slot, the caller's home area). Exact proofs depend on no
//! input, so any miss is an analysis bug; derived ones rely on in-bounds
//! indexing, which random registers can break, so they are only printed.
//! Count sites when a memory hook checks them, including calls outside
//! the selected shard. Only runs returning to the sentinel are complete.
//! Save the input version, hash and raw summary together when reporting.
//!
//! ```sh
//! export PDATA_UC_PE=/path/to/program.exe
//! shasum -a 256 "$PDATA_UC_PE"
//! # Optional: export PDATA_UC_SHARD=0/8 PDATA_UC_MAX=100 PDATA_UC_MAXI=2048
//! cargo test --release -p armor-exec --features unicorn pdata_unicorn_frame_proofs -- --ignored --nocapture
//! ```
//! The historical Paradox Launcher run selected 259,106 functions;
//! it did not establish coverage or completion with these checks.

use armor_pdata::{Config, Image, analyze_function, image_base, map_file};
use iced_x86::{Decoder, DecoderOptions, FlowControl};
use std::cell::RefCell;
use std::collections::{BTreeMap, HashMap};
use std::rc::Rc;
use unicorn_engine::unicorn_const::{Arch, HookType, Mode as UcMode, Prot};
use unicorn_engine::{RegisterX86, Unicorn};

const STACK: u64 = 0x7000_0000;
const STACK_LEN: u64 = 0x20_0000;
const HEAP: u64 = 0x6000_0000;
const HEAP_LEN: u64 = 0x100_0000;
const SENTINEL: u64 = 0x5000_0000;
const STEP_LIMIT: usize = 20_000;
const SAMPLE_LIMIT: usize = 4;

struct Site {
    function: u64,
    derived: bool,
    reached: bool,
}

impl Site {
    fn new(function: u64, derived: bool) -> Self {
        Self {
            function,
            derived,
            reached: false,
        }
    }
}

#[derive(Default)]
struct Counts {
    sites: usize,
    accesses: u64,
    misses: u64,
}

#[derive(Default)]
struct St {
    pc: u64,
    rsp_at: u64,
    prev_call_or_jmp: bool,
    /// Live activations: (function begin, entry RSP).
    acts: Vec<(u64, u64)>,
    steps: usize,
    samples: Vec<String>,
    // Cumulative across runs. No verdict depends on saved diagnostics.
    exact: Counts,
    derived: Counts,
    attempted: usize,
    returned: usize,
    limited: usize,
    stopped: usize,
    errors: BTreeMap<String, usize>,
}

impl St {
    fn observe(&mut self, site: &mut Site, ok: bool, report: impl FnOnce(&Self) -> String) {
        let counts = if site.derived {
            &mut self.derived
        } else {
            &mut self.exact
        };
        if !site.reached {
            counts.sites += 1;
            site.reached = true;
        }
        counts.accesses += 1;
        if !ok {
            counts.misses += 1;
            if self.samples.len() < SAMPLE_LIMIT {
                self.samples.push(report(self));
            }
        }
    }

    fn finish(&mut self, end: Result<u64, String>) {
        self.attempted += 1;
        match end {
            Ok(SENTINEL) => self.returned += 1,
            Ok(_) if self.steps >= STEP_LIMIT => self.limited += 1,
            Ok(_) => self.stopped += 1,
            Err(reason) => *self.errors.entry(reason).or_default() += 1,
        }
    }

    fn verdict(&self) -> Result<(), &'static str> {
        if self.exact.misses != 0 {
            return Err("exact frame proofs outside their frame");
        }
        if self.attempted == 0 || self.returned != self.attempted {
            return Err("incomplete verification: not all runs returned to the sentinel");
        }
        if self.exact.accesses == 0 && self.derived.accesses == 0 {
            return Err("no proven accesses checked");
        }
        Ok(())
    }
}

#[test]
#[ignore]
fn pdata_unicorn_frame_proofs() {
    let Ok(path) = std::env::var("PDATA_UC_PE") else {
        eprintln!("skip: PDATA_UC_PE unset");
        return;
    };
    let file = std::fs::read(&path).unwrap();
    let base = image_base(&file).unwrap();
    let image = map_file(&file).unwrap();
    let img = Image::parse(base, &image).unwrap();
    let cfg = Config {
        max_insts: std::env::var("PDATA_UC_MAXI")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(2048),
        ..Config::default()
    };
    let mut proven = HashMap::new();
    let mut begins: std::collections::HashSet<u64> = Default::default();
    let mut funcs: Vec<u64> = Vec::new();
    for f in &img.funcs {
        let b = base + f.begin as u64;
        begins.insert(b);
        let r = analyze_function(&img, f, &cfg);
        if r.exact.is_empty() && r.derived.is_empty() {
            continue;
        }
        funcs.push(b);
        for (sites, derived) in [(&r.exact, false), (&r.derived, true)] {
            for &(pc, _) in sites {
                proven.insert(pc, Site::new(b, derived));
            }
        }
    }
    let shard = std::env::var("PDATA_UC_SHARD").ok();
    let max = std::env::var("PDATA_UC_MAX").ok();
    if let Some(sh) = &shard {
        let (i, n) = sh.split_once('/').unwrap();
        let (i, n): (usize, usize) = (i.parse().unwrap(), n.parse().unwrap());
        funcs = funcs
            .into_iter()
            .enumerate()
            .filter(|(k, _)| k % n == i)
            .map(|(_, f)| f)
            .collect();
    }
    if let Some(m) = &max {
        funcs.truncate(m.parse().unwrap());
    }
    let derived_sites = proven.values().filter(|site| site.derived).count();
    let exact_sites = proven.len() - derived_sites;
    eprintln!(
        "input={path:?}, selected={}, shard={}, max={}, max_insts={}, step_limit={STEP_LIMIT}",
        funcs.len(),
        shard.as_deref().unwrap_or("all"),
        max.as_deref().unwrap_or("all"),
        cfg.max_insts
    );

    // Sections: exec ones RX, others RW; writable ones restored per run.
    let img_len = (image.len() as u64).div_ceil(0x1000) * 0x1000;
    let mut wr: Vec<(u64, u64)> = Vec::new();
    let mut exec: Vec<(u64, u64)> = Vec::new();
    {
        let pe = u32::from_le_bytes(image[0x3c..0x40].try_into().unwrap()) as usize;
        let n = u16::from_le_bytes(image[pe + 6..pe + 8].try_into().unwrap()) as usize;
        let so = u16::from_le_bytes(image[pe + 20..pe + 22].try_into().unwrap()) as usize;
        let t = pe + 24 + so;
        for i in 0..n {
            let h = &image[t + 40 * i..t + 40 * i + 40];
            let vs = u32::from_le_bytes(h[8..12].try_into().unwrap()) as u64;
            let va = u32::from_le_bytes(h[12..16].try_into().unwrap()) as u64;
            let ch = u32::from_le_bytes(h[36..40].try_into().unwrap());
            let r = (va, (va + vs).div_ceil(0x1000) * 0x1000);
            if ch & 0x8000_0000 != 0 {
                wr.push(r);
            }
            if ch & 0x2000_0000 != 0 {
                exec.push(r);
            }
        }
    }
    let st = Rc::new(RefCell::new(St::default()));
    let mut uc = Unicorn::new(Arch::X86, UcMode::MODE_64).unwrap();
    uc.mem_map(base, img_len, Prot::READ | Prot::WRITE).unwrap();
    uc.mem_write(base, &image).unwrap();
    for &(a, b) in &exec {
        uc.mem_protect(base + a, b - a, Prot::READ | Prot::EXEC)
            .unwrap();
    }
    uc.mem_map(STACK, STACK_LEN, Prot::READ | Prot::WRITE)
        .unwrap();
    uc.mem_map(HEAP, HEAP_LEN, Prot::READ | Prot::WRITE)
        .unwrap();
    let mut heap = vec![0u8; HEAP_LEN as usize];
    for (i, c) in heap.chunks_mut(8).enumerate() {
        let v = HEAP + ((i as u64 * 0x48 + 0x100) % (HEAP_LEN - 0x1000));
        c.copy_from_slice(&v.to_le_bytes());
    }
    {
        let st = st.clone();
        let image = image.clone();
        let begins = begins.clone();
        uc.add_code_hook(1, 0, move |uc, pc, size| {
            let rsp = uc.reg_read(RegisterX86::RSP).unwrap();
            let mut s = st.borrow_mut();
            s.steps += 1;
            while s.acts.last().is_some_and(|&(_, e)| e < rsp) {
                s.acts.pop();
            }
            if s.prev_call_or_jmp && begins.contains(&pc) {
                s.acts.push((pc, rsp));
            }
            s.pc = pc;
            s.rsp_at = rsp;
            let off = (pc - base) as usize;
            let fc = image.get(off..off + size as usize).map(|b| {
                Decoder::with_ip(64, b, pc, DecoderOptions::NONE)
                    .decode()
                    .flow_control()
            });
            s.prev_call_or_jmp = matches!(
                fc,
                Some(
                    FlowControl::Call
                        | FlowControl::IndirectCall
                        | FlowControl::UnconditionalBranch
                        | FlowControl::ConditionalBranch
                        | FlowControl::IndirectBranch
                )
            );
        })
        .unwrap();
    }
    {
        let st = st.clone();
        uc.add_mem_hook(
            HookType::MEM_READ | HookType::MEM_WRITE,
            1,
            0,
            move |_uc, ty, addr, size, _v| {
                let mut s = st.borrow_mut();
                let pc = s.pc;
                if let Some(site) = proven.get_mut(&pc) {
                    let (f, derived) = (site.function, site.derived);
                    let act = s.acts.iter().rev().find(|a| a.0 == f).copied();
                    let ok = match act {
                        Some((_, e)) => {
                            (addr >= s.rsp_at.saturating_sub(16) && addr + size as u64 <= e)
                                // Save slots in the caller's home area.
                                || (!derived && addr >= e + 8 && addr + size as u64 <= e + 0x28)
                        }
                        None => false,
                    };
                    s.observe(site, ok, |s| {
                        format!(
                            "MISPROOF {} pc {pc:#x} fn {f:#x} {:?} addr {addr:#x}+{size} rsp {:#x} act {:?} stack {:?}",
                            if derived { "D" } else { "E" },
                            ty,
                            s.rsp_at,
                            act.map(|a| format!("{:#x}", a.1)),
                            s.acts.iter().map(|a| format!("{:#x}@{:#x}", a.0, a.1)).collect::<Vec<_>>()
                        )
                    });
                }
                true
            },
        )
        .unwrap();
    }
    let mut reports_left = 200;
    for (n, &f) in funcs.iter().enumerate() {
        for &(a, b) in &wr {
            let lo = a as usize;
            let hi = (b as usize).min(image.len());
            uc.mem_write(base + a, &image[lo..hi]).unwrap();
        }
        uc.mem_write(HEAP, &heap).unwrap();
        let rsp = STACK + STACK_LEN / 2 - 8;
        uc.mem_write(rsp, &SENTINEL.to_le_bytes()).unwrap();
        let regs = [
            RegisterX86::RAX,
            RegisterX86::RBX,
            RegisterX86::RCX,
            RegisterX86::RDX,
            RegisterX86::RSI,
            RegisterX86::RDI,
            RegisterX86::RBP,
            RegisterX86::R8,
            RegisterX86::R9,
            RegisterX86::R10,
            RegisterX86::R11,
            RegisterX86::R12,
            RegisterX86::R13,
            RegisterX86::R14,
            RegisterX86::R15,
        ];
        for (i, r) in regs.iter().enumerate() {
            uc.reg_write(
                *r,
                HEAP + 0x1000 + (i as u64) * 0x10000 + (n as u64 % 64) * 8,
            )
            .unwrap();
        }
        uc.reg_write(RegisterX86::RSP, rsp).unwrap();
        uc.reg_write(RegisterX86::EFLAGS, 0x202).unwrap();
        {
            let mut s = st.borrow_mut();
            s.acts.clear();
            s.acts.push((f, rsp));
            s.prev_call_or_jmp = false;
            s.steps = 0;
            s.samples.clear();
        }
        let end = uc
            .emu_start(f, SENTINEL, 0, STEP_LIMIT)
            .and_then(|()| uc.reg_read(RegisterX86::RIP))
            .map_err(|err| format!("{err:?}"));
        let mut s = st.borrow_mut();
        s.finish(end);
        for sample in s.samples.iter().take(reports_left) {
            eprintln!("run {f:#x}: {sample}");
            reports_left -= 1;
        }
        if s.attempted % 20_000 == 0 {
            eprintln!(
                "  {}/{} attempted, {} exact misses",
                s.attempted,
                funcs.len(),
                s.exact.misses
            );
        }
    }
    let s = st.borrow();
    eprintln!(
        "attempted={}, returned={}, step_limit_stops={}, other_stops={}, errors={:?}",
        s.attempted, s.returned, s.limited, s.stopped, s.errors
    );
    for (kind, counts, eligible) in [
        ("exact", &s.exact, exact_sites),
        ("derived", &s.derived, derived_sites),
    ] {
        eprintln!(
            "{kind}: distinct sites checked={}/{eligible} (whole image), accesses={}, misses={}",
            counts.sites, counts.accesses, counts.misses
        );
    }
    s.verdict().expect("frame proof verification failed");
}

#[test]
fn misses_outlive_the_sample_limit() {
    let mut s = St::default();
    let mut derived = Site::new(1, true);
    let mut exact = Site::new(1, false);
    for _ in 0..SAMPLE_LIMIT {
        s.observe(&mut derived, false, |_| "derived".into());
    }
    s.observe(&mut exact, false, |_| {
        panic!("sample limit already reached")
    });
    s.finish(Ok(SENTINEL));
    assert_eq!(s.samples.len(), SAMPLE_LIMIT);
    assert_eq!(s.derived.sites, 1);
    assert_eq!(s.derived.misses, SAMPLE_LIMIT as u64);
    assert_eq!(s.exact.misses, 1);
    assert!(s.verdict().is_err());
}

#[test]
fn derived_misses_are_diagnostic_but_emulator_errors_invalidate_the_run() {
    let mut s = St::default();
    let mut site = Site::new(1, true);
    s.observe(&mut site, false, |_| "derived".into());
    s.finish(Ok(SENTINEL));
    assert_eq!(s.verdict(), Ok(()));
    s.observe(&mut site, true, |_| unreachable!());
    s.finish(Err("emulator error".into()));
    assert_eq!(s.attempted, 2);
    assert_eq!(s.returned, 1);
    assert_eq!(s.errors["emulator error"], 1);
    assert_eq!(s.derived.sites, 1);
    assert_eq!(s.derived.accesses, 2);
    assert!(s.verdict().is_err());
}

#[test]
fn empty_checks_and_early_stops_are_not_successes() {
    let mut s = St::default();
    s.finish(Ok(SENTINEL));
    assert!(s.verdict().is_err());
    let mut site = Site::new(1, false);
    s.observe(&mut site, true, |_| unreachable!());
    s.finish(Ok(SENTINEL));
    assert_eq!(s.verdict(), Ok(()));
    s.finish(Ok(1));
    s.steps = STEP_LIMIT;
    s.finish(Ok(1));
    assert_eq!((s.stopped, s.limited), (1, 1));
    assert!(s.verdict().is_err());
}
