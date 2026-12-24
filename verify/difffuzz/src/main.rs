//! `difffuzz`: run random x86-64 cases on two executors and report disagreements.
//!
//! ```text
//! difffuzz run    --a rosetta --b armor --n 10000 --seed 1 [--len 12] [--batch 500] [--out verify/corpus] [--keep 3] [--set all|int|core|sse-int|float-scalar|float-packed|sse2-int|avx|avx2|fma|bmi|x87-64|riprel] [--smoke] [--strict] [--max-insts N] [--fault-at-each] [--features modern|baseline|-flagm2,-lrcpc2,...]
//! difffuzz smoke  [--a rosetta --b armor --seed 1]
//! difffuzz replay --a rosetta --b armor FILE...
//! (`--b unicorn` / `unicorn-inproc` need `--features unicorn`: GPL-2.0 unicorn-engine, dev-only.)
//! difffuzz show   --seed 1 --index 42
//! difffuzz probe  --a rosetta --b armor CODEHEX [x0=HEX ...] [mxcsr=HEX] [rax=HEX ...]
//! ```

#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
mod counted_loops;
mod errata;
mod generate;
mod generate_ext;
#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
mod x86_exec;
// Used by the macOS i386 oracles; its unit tests run everywhere.
#[cfg_attr(
    not(all(target_os = "macos", target_arch = "aarch64")),
    allow(dead_code)
)]
mod x86_flags;
#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
mod x86_oracle;
#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
mod x86_rosetta;

use armor_oracle::{
    Case, Diff, Executor, FaultKind, Limits, Outcome, compare, compare_with, flags,
};
use generate::{Generated, Generator, assemble, disasm, valid};
use std::collections::BTreeMap;
use std::path::PathBuf;
use std::time::Instant;

/// Armor's region limit for `run`/`replay` (`--max-insts`, 0 = default).
static MAX_INSTS: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
/// Host features Armor may use (`--features`); default: everything the M4 has.
static FEATURES: std::sync::Mutex<Option<armor_core::Features>> = std::sync::Mutex::new(None);

/// `modern`, `baseline`, then optional `,-name`/`,+name` edits (or edits alone, from `modern`).
fn parse_features(s: &str) -> Result<armor_core::Features, String> {
    use armor_core::Features;
    let mut f = Features::MODERN;
    for part in s.split(',').filter(|p| !p.is_empty()) {
        let (on, name) = match part.as_bytes()[0] {
            b'-' => (false, &part[1..]),
            b'+' => (true, &part[1..]),
            _ => {
                f = match part {
                    "modern" => Features::MODERN,
                    "modern-crypto" => Features::MODERN_CRYPTO,
                    "baseline" => Features::BASELINE,
                    "none" => Features::NONE,
                    _ => return Err(format!("unknown feature set {part}")),
                };
                continue;
            }
        };
        let slot = match name {
            "lse" => &mut f.lse,
            "lse2" => &mut f.lse2,
            "lrcpc" => &mut f.lrcpc,
            "lrcpc2" => &mut f.lrcpc2,
            "lrcpc3" => &mut f.lrcpc3,
            "flagm" => &mut f.flagm,
            "flagm2" => &mut f.flagm2,
            "afp" => &mut f.afp,
            "rpres" => &mut f.rpres,
            "aes" => &mut f.aes,
            "pmull" => &mut f.pmull,
            "sha" => &mut f.sha,
            _ => return Err(format!("unknown feature {name}")),
        };
        *slot = on;
    }
    Ok(f)
}

fn make(name: &str) -> Result<Box<dyn Executor>, String> {
    use armor_oracle::process::Process;
    match name {
        #[cfg(target_os = "macos")]
        "rosetta" => {
            let r = Process::rosetta().map_err(|e| format!("rosetta: {e}"))?;
            // The tie-breaker container starts only when a case needs it.
            Ok(
                Box::new(errata::Adjudicated::new(Box::new(r), || make("qemu")))
                    as Box<dyn Executor>,
            )
        }
        // SDM errata adjudication without the QEMU tie-breaker: cases that
        // need a tie are "no verdict" (while another run holds the container).
        #[cfg(target_os = "macos")]
        "rosetta-sdm" => {
            let r = Process::rosetta().map_err(|e| format!("rosetta: {e}"))?;
            Ok(Box::new(errata::Adjudicated::new(Box::new(r), || {
                Err("no tie-breaker (rosetta-sdm)".into())
            })) as Box<dyn Executor>)
        }
        #[cfg(target_os = "macos")]
        "rosetta-raw" => Process::rosetta()
            .map(|e| Box::new(e) as Box<dyn Executor>)
            .map_err(|e| format!("rosetta: {e}")),
        #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
        "armor" => {
            let mut opts = armor_exec::Options::default();
            let n = MAX_INSTS.load(std::sync::atomic::Ordering::Relaxed);
            if n > 0 {
                opts.max_insts = n;
            }
            if let Some(feat) = *FEATURES.lock().unwrap() {
                opts.features = feat;
            } else {
                opts.features = armor_core::Features::MODERN_CRYPTO;
            }
            // The references set MXCSR.DE; compare it too.
            opts.denormal_flag = true;
            // Enable AVX/AVX2/FMA3/F16C/BMI1/BMI2 translation unless disabled.
            opts.avx = std::env::var_os("DIFFFUZZ_NO_AVX").is_none();
            // `DIFFFUZZ_LOOPS=1`: the production region options (`fuel_poll = false`
            // so `CountedChunk` loops actually compile; chunk yields still bound fuel).
            if std::env::var_os("DIFFFUZZ_LOOPS").is_some() {
                opts.in_region_loops = true;
                opts.fuel_poll = false;
                opts.indirect_ic = true;
                opts.inline_l1_indirect = true;
                // `DIFFFUZZ_RAS=0`: the glue return stack instead.
                opts.inline_ras = std::env::var_os("DIFFFUZZ_RAS").is_none_or(|v| v != "0");
            }
            // `DIFFFUZZ_RELAX=1`: `Proven` with the FEX-style vector/FP and
            // `rep movs`/`stos` relaxations (direct `ldr s/d`/`str s/d` lowering).
            if std::env::var_os("DIFFFUZZ_RELAX").is_some() {
                opts.policy = armor_core::policy::Policy::Proven;
                opts.relax_vector_tso = true;
                opts.relax_memcpy_tso = true;
            }
            // `DIFFFUZZ_PROVEN=1`: the production policy alone (`Proven`, so
            // `tso_forward` load reuse; `DIFFFUZZ_FORWARD=0` turns it off).
            if std::env::var_os("DIFFFUZZ_PROVEN").is_some() {
                opts.policy = armor_core::policy::Policy::Proven;
            }
            opts.tso_forward = std::env::var_os("DIFFFUZZ_FORWARD").is_none_or(|v| v != "0");
            let f = armor_exec::Armor::with_options(opts).map_err(|e| format!("armor: {e}"))?;
            // `DIFFFUZZ_UNWINDLESS=1`: the cases' code is a module no `.pdata`
            // covers, so every access takes the fault-free forms (`TsoChecked`,
            // the SP gap; `armor_core::policy::fault_free_unwindless`).
            if std::env::var_os("DIFFFUZZ_UNWINDLESS").is_some() {
                f.cache().add_pe_hints(armor_runtime::hints::ModuleHints {
                    base: armor_oracle::CODE_BASE,
                    end: armor_oracle::CODE_BASE + (1 << 24),
                    unwind_ranges: Some(Vec::new().into()),
                    ..Default::default()
                });
            }
            Ok(Box::new(f) as Box<dyn Executor>)
        }
        // Armor with every feature the M4 has, out of process (one Armor per
        // process: the guest mapping is fixed). The reference for `--features` runs.
        #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
        "armor-modern" => {
            let me = std::env::current_exe().map_err(|e| e.to_string())?;
            let n = MAX_INSTS.load(std::sync::atomic::Ordering::Relaxed);
            Process::spawn(
                "armor-modern",
                me,
                [
                    "serve-armor".to_string(),
                    "--features".into(),
                    "modern".into(),
                    "--max-insts".into(),
                    n.to_string(),
                ],
                Limits::default(),
            )
            .map(|e| Box::new(e) as Box<dyn Executor>)
            .map_err(|e| format!("armor-modern: {e}"))
        }
        // Single-step BASELINE (`!afp`) reference for strict 0-mismatch region/loop fuzzing.
        #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
        "armor-baseline-1" => {
            let me = std::env::current_exe().map_err(|e| e.to_string())?;
            Process::spawn(
                "armor-baseline-1",
                me,
                [
                    "serve-armor".to_string(),
                    "--features".into(),
                    "baseline".into(),
                    "--max-insts".into(),
                    "1".into(),
                ],
                Limits::default(),
            )
            .map(|e| Box::new(e) as Box<dyn Executor>)
            .map_err(|e| format!("armor-baseline-1: {e}"))
        }
        // Out of process: Unicorn aborts the whole process on some inputs.
        #[cfg(feature = "unicorn")]
        "unicorn" => {
            let me = std::env::current_exe().map_err(|e| e.to_string())?;
            Process::spawn(
                "unicorn",
                me,
                ["serve-unicorn"],
                armor_oracle::unicorn::LIMITS,
            )
            .map(|e| Box::new(e) as Box<dyn Executor>)
            .map_err(|e| format!("unicorn: {e}"))
        }
        // QEMU user mode (Debian 13's QEMU) in an arm64 Linux container:
        // docker build -t armor-qemu-oracle -f verify/oracle/qemu.Dockerfile verify/oracle/helper
        "qemu" => Process::spawn(
            "qemu",
            "docker",
            // No core files: QEMU would dump the guest's 512 GiB-based mappings.
            // --init: the helper isn't PID 1, so the watchdog's TERM (forwarded
            // by `docker run`) ends a hung case and --rm removes the container.
            [
                "run",
                "--rm",
                "--init",
                "-i",
                "--ulimit",
                "core=0",
                "--memory",
                "4g",
                "armor-qemu-oracle",
            ],
            Limits::default(),
        )
        .map(|e| Box::new(e) as Box<dyn Executor>)
        .map_err(|e| format!("qemu: {e}")),
        #[cfg(feature = "unicorn")]
        "unicorn-inproc" => armor_oracle::unicorn::Unicorn::new()
            .map(|e| Box::new(e) as Box<dyn Executor>)
            .map_err(|e| format!("unicorn: {e:?}")),
        #[cfg(not(feature = "unicorn"))]
        "unicorn" | "unicorn-inproc" => {
            Err("the unicorn executors need `cargo run -p difffuzz --features unicorn`".into())
        }
        _ => Err(format!(
            "unknown executor {name:?} (have: rosetta, rosetta-raw, armor, unicorn, unicorn-inproc, qemu)"
        )),
    }
}

struct Opts {
    a: String,
    b: String,
    n: u64,
    start: u64,
    seed: u64,
    index: u64,
    len: usize,
    batch: usize,
    out: PathBuf,
    keep: usize,
    set: String,
    files: Vec<PathBuf>,
    /// Replace each case by its fault variants (generate::fault_variants).
    fault_at_each: bool,
    /// Run the fast deterministic multi-set `--smoke` preset (for `tools/gate.sh`).
    smoke: bool,
    /// Require a complete x64 run with no disagreements or missing verdicts. In smoke, reject xfails too.
    strict: bool,
    /// Fuzzing mode: `x64` (default), `x86-rosetta` (Track 1), or `x86-sdm` (Track 2).
    mode: String,
    /// Explicit `--out` flag passed by the caller (smoke skips disk writes unless set).
    out_explicit: bool,
}

fn parse(args: &[String]) -> Result<Opts, String> {
    let mut o = Opts {
        a: "rosetta".into(),
        b: "armor".into(),
        n: 1000,
        start: 0,
        seed: 1,
        index: 0,
        len: 12,
        batch: 500,
        out: PathBuf::from("verify/corpus"),
        keep: 3,
        set: "all".into(),
        files: Vec::new(),
        fault_at_each: false,
        smoke: false,
        strict: false,
        mode: "x64".into(),
        out_explicit: false,
    };
    let mut it = args.iter();
    let mut b_explicit = false;
    while let Some(a) = it.next() {
        let mut val = || it.next().cloned().ok_or(format!("{a} needs a value"));
        let num = |s: String| s.parse::<u64>().map_err(|e| format!("{s}: {e}"));
        match a.as_str() {
            "--a" => o.a = val()?,
            "--b" => {
                o.b = val()?;
                b_explicit = true;
            }
            "--n" => o.n = num(val()?)?,
            "--start" => o.start = num(val()?)?,
            "--seed" => o.seed = num(val()?)?,
            "--index" => o.index = num(val()?)?,
            "--len" => o.len = num(val()?)? as usize,
            "--batch" => o.batch = num(val()?)?.max(1) as usize,
            "--out" => {
                o.out = val()?.into();
                o.out_explicit = true;
            }
            "--keep" => o.keep = num(val()?)? as usize,
            "--set" => o.set = val()?,
            "--mode" => o.mode = val()?,
            "--features" => *FEATURES.lock().unwrap() = Some(parse_features(&val()?)?),
            "--fault-at-each" => o.fault_at_each = true,
            "--smoke" => o.smoke = true,
            "--strict" => o.strict = true,
            "--max-insts" => {
                MAX_INSTS.store(num(val()?)? as usize, std::sync::atomic::Ordering::Relaxed)
            }
            f if !f.starts_with("--") => o.files.push(f.into()),
            _ => return Err(format!("unknown flag {a}")),
        }
    }
    if o.smoke && !b_explicit {
        o.b = "armor".into();
    }
    Ok(o)
}

fn flag_names(bits: u64) -> String {
    let names = [
        (flags::CF, "CF"),
        (flags::PF, "PF"),
        (flags::AF, "AF"),
        (flags::ZF, "ZF"),
        (flags::SF, "SF"),
        (flags::DF, "DF"),
        (flags::OF, "OF"),
    ];
    names
        .iter()
        .filter(|(b, _)| bits & b != 0)
        .map(|(_, n)| *n)
        .collect::<Vec<_>>()
        .join("|")
}

fn mxcsr_names(bits: u32) -> String {
    let names = [
        "IE", "DE", "ZE", "OE", "UE", "PE", "DAZ", "IM", "DM", "ZM", "OM", "UM", "PM", "RC0",
        "RC1", "FZ",
    ];
    (0..16)
        .filter(|i| bits & (1 << i) != 0)
        .map(|i| names[i])
        .collect::<Vec<_>>()
        .join("|")
}

/// Body instruction slice (excluding fixed prologue/epilogue wrapper instructions).
fn body_instrs(g: &Generated) -> &[iced_x86::Instruction] {
    let end = g.instrs.len().saturating_sub(g.fixed_tail);
    let start = g.fixed_head.min(end);
    &g.instrs[start..end]
}

/// Category key: what differs, and which instructions are left after reduction.
fn category(diffs: &[Diff], g: &Generated) -> String {
    let what = match &diffs[0] {
        Diff::Fault { a, b } => format!("fault:{}/{}", fk(*a), fk(*b)),
        Diff::FaultRip { .. } => "fault-rip".into(),
        Diff::Rflags { a, b, mask } => format!("rflags[{}]", flag_names((a ^ b) & mask)),
        Diff::Mxcsr { a, b } => format!("mxcsr[{}]", mxcsr_names(a ^ b)),
        Diff::Xmm { a, b, .. } => format!("xmm{}", xmm_tags(g, *a, *b)),
        d => d.class().into(),
    };
    let body = body_instrs(g);
    let mut m: Vec<String> = Vec::new();
    for i in body {
        let s = format!("{:?}", i.mnemonic()).to_lowercase();
        if !m.contains(&s) {
            m.push(s);
        }
    }
    let ins = if body.len() <= 3 {
        m.join("+")
    } else {
        format!("multi({})", body.len())
    };
    format!("{what} {ins}")
}

/// Hints for an XMM diff: FTZ/DAZ in effect, or a NaN in a differing lane.
fn xmm_tags(g: &Generated, a: u128, b: u128) -> String {
    let mut t = Vec::new();
    if g.case.mxcsr & 0x8000 != 0 {
        t.push("ftz");
    }
    if g.case.mxcsr & 0x40 != 0 {
        t.push("daz");
    }
    let wide = g.instrs.last().is_some_and(|i| {
        let m = format!("{:?}", i.mnemonic()).to_lowercase();
        m.ends_with("pd") || m.ends_with("sd")
    });
    let nan = if wide {
        (0..2).any(|l| {
            let (x, y) = ((a >> (64 * l)) as u64, (b >> (64 * l)) as u64);
            x != y && (f64::from_bits(x).is_nan() || f64::from_bits(y).is_nan())
        })
    } else {
        (0..4).any(|l| {
            let (x, y) = ((a >> (32 * l)) as u32, (b >> (32 * l)) as u32);
            x != y && (f32::from_bits(x).is_nan() || f32::from_bits(y).is_nan())
        })
    };
    if nan {
        t.push("nan");
    }
    if t.is_empty() {
        String::new()
    } else {
        format!("({})", t.join(","))
    }
}

fn fk(k: Option<FaultKind>) -> String {
    k.map_or("none".into(), |k| format!("{k:?}").to_lowercase())
}

/// What the comparison of `c` skips: the executors' declared limits, plus
/// Rosetta errata whose MXCSR status bits cannot be verified (errata.rs).
fn limits(a: &dyn Executor, b: &dyn Executor, c: &Case) -> Limits {
    let mut l = a.limits().union(b.limits());
    if a.name() == "rosetta" || b.name() == "rosetta" {
        if errata::de_unverifiable(c) {
            l.no_mxcsr_de = true;
        }
        if errata::fma_addsub_mxcsr_unverifiable(c) {
            l.no_mxcsr_status = true;
        }
    }
    l
}

fn run_both(a: &mut dyn Executor, b: &mut dyn Executor, c: &Case) -> Vec<Diff> {
    let oa = a.run(c);
    let ob = b.run(c);
    compare_with(c, &oa, &ob, limits(a, b, c))
}

/// Greedy one-instruction-at-a-time reduction that keeps the first diff's class.
fn reduce(
    a: &mut dyn Executor,
    b: &mut dyn Executor,
    g: &Generated,
    diffs: Vec<Diff>,
) -> (Generated, Vec<Diff>) {
    let class = diffs[0].class();
    let mut best = g.clone();
    let mut best_diffs = diffs;
    let mut changed = true;
    while changed {
        changed = false;
        let lo = best.fixed_head;
        let hi = best.instrs.len().saturating_sub(best.fixed_tail);
        for i in (lo..hi).rev() {
            if best.instrs.len() <= best.fixed_head + best.fixed_tail + 1 {
                break;
            }
            let mut trial = best.clone();
            trial.instrs.remove(i);
            if !valid(&trial.instrs, &trial.protected) {
                continue;
            }
            let Some(code) = assemble(&trial.instrs) else {
                continue;
            };
            trial.case.code = code;
            let d = run_both(a, b, &trial.case);
            if d.first().is_some_and(|x| x.class() == class) {
                best = trial;
                best_diffs = d;
                changed = true;
            }
        }
    }
    // Zero the sandbox when the diff doesn't depend on it: smaller corpus files.
    let mut trial = best.clone();
    trial.case.mem.iter_mut().for_each(|b| *b = 0);
    let d = run_both(a, b, &trial.case);
    if d.first().is_some_and(|x| x.class() == class) {
        return (trial, d);
    }
    (best, best_diffs)
}

fn sanitize(s: &str) -> String {
    s.chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '+' || c == '-' {
                c
            } else {
                '_'
            }
        })
        .collect()
}

fn outcome_kind(o: &Outcome) -> String {
    match o {
        Ok(_) => "state".into(),
        Err(f) => format!("fault {}", fk(Some(f.kind))),
    }
}

#[derive(Default)]
struct Cat {
    count: u64,
    example_asm: String,
    example_diff: String,
}

fn run(o: &Opts) -> Result<(), String> {
    if o.strict && (o.mode != "x64" || o.fault_at_each) {
        return Err("--strict requires a regular x64 run or smoke".into());
    }
    match o.mode.as_str() {
        "x64" => {}
        #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
        "x86-rosetta" => {
            let feat = FEATURES
                .lock()
                .unwrap()
                .unwrap_or(armor_core::Features::MODERN);
            let max_insts = MAX_INSTS.load(std::sync::atomic::Ordering::Relaxed);
            x86_rosetta::run_x86_rosetta(
                o.n, o.start, o.seed, o.len, o.batch, &o.set, feat, max_insts, &o.out,
            )?;
            return Ok(());
        }
        #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
        "x86-sdm" => {
            let feat = FEATURES
                .lock()
                .unwrap()
                .unwrap_or(armor_core::Features::MODERN);
            let max_insts = MAX_INSTS.load(std::sync::atomic::Ordering::Relaxed);
            if o.fault_at_each {
                x86_oracle::run_x86_sdm_faults(
                    o.n, o.start, o.seed, &o.set, feat, max_insts, &o.out,
                )?;
            } else {
                x86_oracle::run_x86_sdm(o.n, o.start, o.seed, &o.set, feat, max_insts, &o.out)?;
            }
            return Ok(());
        }
        other => {
            return Err(format!(
                "unknown --mode {other:?} (have: x64, x86-rosetta, x86-sdm)"
            ));
        }
    }
    if o.smoke {
        return run_smoke(o);
    }
    if o.fault_at_each {
        return run_faults(o);
    }
    let mut a = make(&o.a)?;
    let mut b = make(&o.b)?;
    let mut generator = Generator::with_set(o.seed, &o.set)?;
    generator.max_len = o.len;
    let dis_dir = o.out.join("disagreements");
    let started = Instant::now();
    let mut agree_by: BTreeMap<String, u64> = BTreeMap::new();
    let mut cats: BTreeMap<String, Cat> = BTreeMap::new();
    let mut agree = 0u64;
    let mut strict_agree = 0u64;
    let mut instr_total = 0u64;
    let mut adjudicated = 0u64;
    let mut no_verdict = 0u64;
    let mut cases_run = 0u64;
    let rosetta = o.a == "rosetta" || o.b == "rosetta";
    let lim = a.limits().union(b.limits());
    let mut index = o.start;
    let stop = o.start + o.n;
    while index < stop {
        let m = (stop - index).min(o.batch as u64);
        let gens: Vec<Generated> = (index..index + m)
            .map(|i| {
                generator.reseed(o.seed, i);
                generator.case()
            })
            .collect();
        cases_run += gens.len() as u64;
        let cases: Vec<Case> = gens.iter().map(|g| g.case.clone()).collect();
        let oa = a.run_batch(&cases);
        let ob = b.run_batch(&cases);
        for (k, g) in gens.iter().enumerate() {
            instr_total += g.instrs.len() as u64;
            if rosetta
                && (errata::rewrite(&g.case).is_some()
                    || errata::needs_tie(&g.case)
                    || errata::de_unverifiable(&g.case)
                    || errata::fma_addsub_mxcsr_unverifiable(&g.case))
            {
                adjudicated += 1;
            }
            // Two harness failures (or two timeouts) are not a verified agreement.
            if both_unresolved(&oa[k], &ob[k]) {
                no_verdict += 1;
                continue;
            }
            if compare(&g.case, &oa[k], &ob[k]).is_empty() {
                strict_agree += 1;
            }
            let d = compare_with(
                &g.case,
                &oa[k],
                &ob[k],
                limits(a.as_ref(), b.as_ref(), &g.case),
            );
            if d.is_empty() {
                agree += 1;
                *agree_by.entry(outcome_kind(&oa[k])).or_default() += 1;
                continue;
            }
            // A tie-breaker harness failure (container, abort): no verdict, reported.
            if rosetta
                && errata::needs_tie(&g.case)
                && matches!(&oa[k], Err(f) if f.kind == FaultKind::Harness)
            {
                no_verdict += 1;
                continue;
            }
            let (red, rd) = reduce(a.as_mut(), b.as_mut(), g, d);
            let cat = category(&rd, &red);
            let e = cats.entry(cat.clone()).or_default();
            e.count += 1;
            if e.count == 1 {
                e.example_asm = disasm(body_instrs(&red));
                e.example_diff = rd
                    .iter()
                    .map(ToString::to_string)
                    .collect::<Vec<_>>()
                    .join("; ");
            }
            if (e.count as usize) <= o.keep {
                let dir = dis_dir.join(sanitize(&cat));
                std::fs::create_dir_all(&dir).map_err(|e| e.to_string())?;
                let note = format!(
                    "{} vs {}: seed {} index {}: {}",
                    o.a,
                    o.b,
                    o.seed,
                    index + k as u64,
                    rd.iter()
                        .map(ToString::to_string)
                        .collect::<Vec<_>>()
                        .join("; ")
                );
                let path = dir.join(format!("{}-{}.json", o.seed, index + k as u64));
                std::fs::write(&path, red.case.to_json(&note, &disasm(&red.instrs)))
                    .map_err(|e| e.to_string())?;
            }
        }
        index += m;
        eprintln!(
            "{}/{} generated, {cases_run} cases, {agree} agree, {:.1}s",
            index - o.start,
            o.n,
            started.elapsed().as_secs_f64()
        );
    }
    let total = cases_run;
    let report = summary(
        o,
        Counts {
            total,
            agree,
            strict_agree,
            instrs: instr_total,
            limits: lim,
            adjudicated,
            no_verdict,
        },
        &agree_by,
        &cats,
        started.elapsed().as_secs_f64(),
    );
    println!("{report}");
    write_run_report(o, &report, total, agree, no_verdict)
}

fn write_run_report(
    o: &Opts,
    report: &str,
    total: u64,
    agree: u64,
    no_verdict: u64,
) -> Result<(), String> {
    std::fs::create_dir_all(&o.out).map_err(|e| e.to_string())?;
    let path = o.out.join(format!(
        "summary-{}-{}-{}-seed{}.md",
        o.a, o.b, o.set, o.seed
    ));
    std::fs::write(&path, report).map_err(|e| e.to_string())?;
    if o.strict {
        let counts = serde_json::json!({
            "a": o.a, "b": o.b, "set": o.set, "seed": o.seed, "requested": o.n,
            "total": total, "agree": agree, "disagree": total - agree - no_verdict,
            "no_verdict": no_verdict,
        });
        std::fs::write(path.with_extension("json"), counts.to_string())
            .map_err(|e| e.to_string())?;
        strict_run_verdict(o.n, total, agree, no_verdict)?;
    }
    Ok(())
}

fn both_unresolved(a: &Outcome, b: &Outcome) -> bool {
    [a, b]
        .iter()
        .all(|r| matches!(r, Err(f) if matches!(f.kind, FaultKind::Harness | FaultKind::Timeout)))
}

fn strict_run_verdict(
    requested: u64,
    total: u64,
    agree: u64,
    no_verdict: u64,
) -> Result<(), String> {
    if total == 0 || total != requested || agree != total || no_verdict != 0 {
        return Err(format!(
            "strict run failed: {agree}/{total} agree, {no_verdict} no-verdict ({requested} requested)"
        ));
    }
    Ok(())
}

/// `--fault-at-each`: `--b` runs each fault variant; its state at the fault
/// must equal the state `--a` reaches running the variant's prefix alone.
fn run_faults(o: &Opts) -> Result<(), String> {
    let mut a = make(&o.a)?;
    let mut b = make(&o.b)?;
    let mut generator = Generator::with_set(o.seed, &o.set)?;
    generator.max_len = o.len;
    let dis_dir = o.out.join("disagreements");
    let started = Instant::now();
    let (mut cases, mut exact, mut early, mut unverifiable) = (0u64, 0u64, 0u64, 0u64);
    let mut untranslated = 0u64;
    let mut by_kind: BTreeMap<String, u64> = BTreeMap::new();
    let mut cats: BTreeMap<String, Cat> = BTreeMap::new();
    let mut index = o.start;
    let stop = o.start + o.n;
    while index < stop {
        let m = (stop - index).min(o.batch as u64);
        let vars: Vec<generate::FaultVariant> = (index..index + m)
            .flat_map(|i| {
                generator.reseed(o.seed, i);
                let g = generator.case();
                generate::fault_variants(&g, o.seed ^ i)
            })
            .collect();
        let pre: Vec<Case> = vars.iter().map(|v| v.prefix.clone()).collect();
        let full: Vec<Case> = vars.iter().map(|v| v.full.case.clone()).collect();
        let oa = a.run_batch(&pre);
        let ob = b.run_batch(&full);
        for (k, v) in vars.iter().enumerate() {
            cases += 1;
            // `--b` can't translate an instruction of the prefix: no verdict.
            if let Err(f) = &ob[k]
                && f.kind == FaultKind::Harness
                && f.detail.contains("can't translate")
            {
                untranslated += 1;
                continue;
            }
            let d = match &oa[k] {
                Ok(s) => {
                    let lim = limits(a.as_ref(), b.as_ref(), &v.prefix);
                    armor_oracle::compare_fault_state(&v.prefix, s, v.kind, v.rip, &ob[k], lim)
                }
                // The prefix faults first (its own fault-page access or
                // divide): an earlier boundary checks that state; here only
                // the class and RIP.
                Err(fa) => {
                    early += 1;
                    let strip = |o: &Outcome| -> Outcome {
                        o.clone().map_err(|mut f| {
                            f.state = None;
                            f
                        })
                    };
                    let full_a: Outcome = Err(armor_oracle::Fault {
                        state: None,
                        ..fa.clone()
                    });
                    compare(&v.full.case, &full_a, &strip(&ob[k]))
                }
            };
            if d.is_empty() {
                if oa[k].is_ok() {
                    exact += 1;
                    *by_kind
                        .entry(
                            v.full
                                .instrs
                                .last()
                                .map_or("?".into(), |i| format!("{:?}", i.mnemonic())),
                        )
                        .or_default() += 1;
                }
                continue;
            }
            if d[0] == Diff::Unverifiable {
                unverifiable += 1;
                continue;
            }
            let cat = category(&d, &v.full);
            let e = cats.entry(cat.clone()).or_default();
            e.count += 1;
            if e.count == 1 {
                e.example_asm = disasm(&v.full.instrs);
                e.example_diff = d
                    .iter()
                    .map(ToString::to_string)
                    .collect::<Vec<_>>()
                    .join("; ");
            }
            if (e.count as usize) <= o.keep {
                let dir = dis_dir.join(sanitize(&cat));
                std::fs::create_dir_all(&dir).map_err(|e| e.to_string())?;
                let note = format!(
                    "fault-at-each {} prefix vs {}: seed {} case {cases}: {}",
                    o.a, o.b, o.seed, e.example_diff
                );
                let path = dir.join(format!("{}-{}.json", o.seed, cases));
                std::fs::write(&path, v.full.case.to_json(&note, &disasm(&v.full.instrs)))
                    .map_err(|e| e.to_string())?;
            }
        }
        index += m;
        eprintln!(
            "{}/{} generated, {cases} fault cases, {exact} exact, {:.1}s",
            index - o.start,
            o.n,
            started.elapsed().as_secs_f64()
        );
    }
    let bad: u64 = cats.values().map(|c| c.count).sum();
    let mut s = format!(
        "# difffuzz fault-at-each: {} prefix state vs {} fault state, seed {}, set {}, {} generated\n\n\
         | Metric | Value |\n|---|---:|\n\
         | Fault cases | {cases} |\n\
         | Exact: full state at the fault equals the prefix's final state | {exact} |\n\
         | Prefix faulted first (class and RIP compared) | {early} |\n\
         | Unverifiable (prefix reads undefined flags) | {unverifiable} |\n\
         | No verdict: {} can't translate the prefix | {untranslated} |\n\
         | Mismatches | {bad} |\n\
         | Wall time | {:.1} s |\n\n## Exact cases by faulting instruction\n\n| Instruction | Cases |\n|---|---:|\n",
        o.a,
        o.b,
        o.seed,
        o.set,
        o.n,
        o.b,
        started.elapsed().as_secs_f64()
    );
    for (k, v) in &by_kind {
        s += &format!("| {k} | {v} |\n");
    }
    s += "\n## Mismatches\n\n| Category | Cases | Example | Diff |\n|---|---:|---|---|\n";
    for (k, c) in &cats {
        s += &format!(
            "| `{k}` | {} | `{}` | {} |\n",
            c.count, c.example_asm, c.example_diff
        );
    }
    println!("{s}");
    std::fs::create_dir_all(&o.out).map_err(|e| e.to_string())?;
    std::fs::write(
        o.out.join(format!(
            "summary-faults-{}-{}-{}-seed{}.md",
            o.a, o.b, o.set, o.seed
        )),
        s,
    )
    .map_err(|e| e.to_string())?;
    Ok(())
}

struct Counts {
    total: u64,
    agree: u64,
    strict_agree: u64,
    instrs: u64,
    limits: Limits,
    adjudicated: u64,
    no_verdict: u64,
}

fn summary(
    o: &Opts,
    c: Counts,
    agree_by: &BTreeMap<String, u64>,
    cats: &BTreeMap<String, Cat>,
    secs: f64,
) -> String {
    let Counts {
        total,
        agree,
        strict_agree,
        instrs,
        limits,
        adjudicated,
        no_verdict,
    } = c;
    let mut s = String::new();
    let pct = |x: u64| 100.0 * x as f64 / total.max(1) as f64;
    s += &format!(
        "# difffuzz {} vs {}, seed {}, set {}, {} cases{}\n\n| Metric | Value |\n|---|---:|\n",
        o.a,
        o.b,
        o.seed,
        o.set,
        total,
        if o.fault_at_each {
            format!(" (fault at each boundary of {} generated)", o.n)
        } else {
            String::new()
        }
    );
    s += &format!(
        "| Agree, strict | {strict_agree} ({:.2} %) |\n",
        pct(strict_agree)
    );
    s += &format!(
        "| Agree, minus declared limits {limits:?} | {agree} ({:.2} %) |\n",
        pct(agree)
    );
    let bad = total - agree - no_verdict;
    s += &format!("| Disagree | {bad} ({:.2} %) |\n", pct(bad));
    s += &format!("| No verdict (harness fault or timeout) | {no_verdict} |\n");
    s += &format!("| Instructions | {instrs} |\n| Wall time | {secs:.1} s |\n");
    s += &format!("| Rosetta errata adjudicated (SDM, see errata.rs) | {adjudicated} |\n");
    for (k, v) in agree_by {
        s += &format!("| Agree, both {k} | {v} |\n");
    }
    let mut coarse: BTreeMap<&str, u64> = BTreeMap::new();
    for (k, c) in cats {
        *coarse.entry(k.split(' ').next().unwrap_or("")).or_default() += c.count;
    }
    s += "\n## Disagreements by what differs\n\n| What | Cases |\n|---|---:|\n";
    for (k, v) in &coarse {
        s += &format!("| `{k}` | {v} |\n");
    }
    s += "\n## Disagreements by category (after reduction)\n\n| Category | Cases | Example | Diff |\n|---|---:|---|---|\n";
    let mut v: Vec<_> = cats.iter().collect();
    v.sort_by(|x, y| y.1.count.cmp(&x.1.count).then(x.0.cmp(y.0)));
    for (k, c) in v {
        s += &format!(
            "| `{k}` | {} | `{}` | {} |\n",
            c.count, c.example_asm, c.example_diff
        );
    }
    s
}

fn replay(o: &Opts) -> Result<(), String> {
    let mut a = make(&o.a)?;
    let mut b = make(&o.b)?;
    let mut bad = 0;
    for f in &o.files {
        let c = Case::from_json(
            &std::fs::read_to_string(f).map_err(|e| format!("{}: {e}", f.display()))?,
        )?;
        let oa = a.run(&c);
        let ob = b.run(&c);
        let d = compare(&c, &oa, &ob);
        println!(
            "{}: {}",
            f.display(),
            if d.is_empty() {
                "agree".into()
            } else {
                format!("{d:?}")
            }
        );
        if !d.is_empty() {
            bad += 1;
            for (name, x) in [(&o.a, &oa), (&o.b, &ob)] {
                match x {
                    Ok(s) => println!(
                        "  {name}: gpr {:x?} rflags {:#x} mxcsr {:#x} xmm0..3 {:x?}",
                        s.gpr,
                        s.rflags,
                        s.mxcsr,
                        &s.xmm[..4]
                    ),
                    Err(f) => println!("  {name}: {f}"),
                }
            }
        }
    }
    println!("{bad}/{} disagree", o.files.len());
    Ok(())
}

/// Run one hand-written case (code bytes in hex plus `name=hex` state) on
/// both executors and print the interesting state (MXCSR and flag probes).
fn probe(o: &Opts) -> Result<(), String> {
    let mut it = o.files.iter().map(|f| f.to_string_lossy().into_owned());
    let hex = it.next().ok_or("probe needs code bytes in hex")?;
    let code = (0..hex.len() / 2)
        .map(|i| u8::from_str_radix(&hex[2 * i..2 * i + 2], 16).map_err(|e| e.to_string()))
        .collect::<Result<Vec<u8>, _>>()?;
    let mut c = Case {
        code,
        code_base: armor_oracle::CODE_BASE,
        gpr: [0; 16],
        rflags: 2,
        xmm: [0; 16],
        mxcsr: 0x1f80,
        mem_base: armor_oracle::MEM_BASE,
        mem: vec![0; generate::MEM_LEN],
    };
    c.gpr[4] = armor_oracle::MEM_BASE + 0x1800;
    for kv in it {
        let (k, v) = kv.split_once('=').ok_or(format!("{kv}: want name=hex"))?;
        let v = u128::from_str_radix(v.trim_start_matches("0x"), 16).map_err(|e| e.to_string())?;
        match k {
            "mxcsr" => c.mxcsr = v as u32,
            "rflags" => c.rflags = v as u64,
            _ if k.starts_with('x') => {
                c.xmm[k[1..].parse::<usize>().map_err(|e| e.to_string())?] = v
            }
            _ => {
                let i = (0..16)
                    .find(|&i| GPRS[i] == k)
                    .ok_or(format!("unknown register {k}"))?;
                c.gpr[i] = v as u64;
            }
        }
    }
    for name in [&o.a, &o.b] {
        let r = make(name)?.run(&c);
        match r {
            Ok(s) => println!(
                "{name:>8}: mxcsr {:#06x} rflags {:#x} rax {:#x} xmm0 {:#034x} xmm1 {:#034x}",
                s.mxcsr, s.rflags, s.gpr[0], s.xmm[0], s.xmm[1]
            ),
            Err(f) => println!("{name:>8}: {f}"),
        }
    }
    Ok(())
}

const GPRS: [&str; 16] = [
    "rax", "rcx", "rdx", "rbx", "rsp", "rbp", "rsi", "rdi", "r8", "r9", "r10", "r11", "r12", "r13",
    "r14", "r15",
];

fn show(o: &Opts) {
    let Ok(mut g) = Generator::with_set(o.seed, &o.set) else {
        eprintln!("difffuzz: unknown --set {}", o.set);
        return;
    };
    g.max_len = o.len;
    g.reseed(o.seed, o.index);
    let c = g.case();
    println!("{}", c.case.to_json("", &disasm(&c.instrs)));
}

/// Print `--n` generated cases per `--set` (comma list) as `set index hex`
/// lines: the compile-bench golden corpus (verify/compile-bench).
fn corpus(o: &Opts) {
    for set in o.set.split(',') {
        let Ok(mut g) = Generator::with_set(o.seed, set) else {
            eprintln!("difffuzz: unknown --set {set}");
            return;
        };
        g.max_len = o.len;
        for i in o.start..o.start + o.n {
            g.reseed(o.seed, i);
            let c = g.case();
            let hex: String = c.case.code.iter().map(|b| format!("{b:02x}")).collect();
            println!("{set} {i} {hex}");
        }
    }
}

/// Fast deterministic multi-set preset for `tools/gate.sh`: 4,500 cases across
/// core + AVX/AVX2/FMA/BMI/x87-64/RIP-relative sets, completing in <5 seconds
/// and exiting non-zero on ANY unexpected mismatch.
const SMOKE_PLAN: &[(&str, u64)] = &[
    ("int", 400),
    ("sse-int", 250),
    ("float-scalar", 300),
    ("float-packed", 300),
    ("sse2-int", 300),
    ("sse4", 300),
    ("bits", 250),
    ("string", 200),
    ("avx", 450),
    ("avx2", 450),
    ("fma", 350),
    ("bmi", 350),
    ("x87-64", 300),
    ("riprel", 300),
];

/// Known genuine Armor bugs tolerated in `--smoke` (unless `--strict`).
/// Currently empty — all smoke sets pass strictly with 0 xfails.
fn is_known_smoke_xfail(_set: &str, _cat: &str, _body_asm: &str) -> Option<&'static str> {
    None
}

fn run_smoke(o: &Opts) -> Result<(), String> {
    let mut a = make(&o.a)?;
    let mut b = make(&o.b)?;
    let rosetta = o.a == "rosetta" || o.b == "rosetta";
    let started = Instant::now();
    let mut total_cases = 0u64;
    let mut total_agree = 0u64;
    let mut total_xfail = 0u64;
    let mut total_disagree = 0u64;
    let mut total_no_verdict = 0u64;
    let mut xfail_counts: BTreeMap<&'static str, u64> = BTreeMap::new();
    let mut failures: Vec<String> = Vec::new();

    for &(set, count) in SMOKE_PLAN {
        let set_started = Instant::now();
        let mut generator = Generator::with_set(o.seed, set)?;
        generator.max_len = o.len;
        let mut agree = 0u64;
        let mut xfail = 0u64;
        let mut disagree = 0u64;
        let mut no_verdict = 0u64;
        let mut index = o.start;
        let stop = o.start + count;
        while index < stop {
            let m = (stop - index).min(o.batch as u64);
            let gens: Vec<Generated> = (index..index + m)
                .map(|i| {
                    generator.reseed(o.seed, i);
                    generator.case()
                })
                .collect();
            let cases: Vec<Case> = gens.iter().map(|g| g.case.clone()).collect();
            let oa = a.run_batch(&cases);
            let ob = b.run_batch(&cases);
            for (k, g) in gens.iter().enumerate() {
                if both_unresolved(&oa[k], &ob[k]) {
                    no_verdict += 1;
                    continue;
                }
                let d = compare_with(
                    &g.case,
                    &oa[k],
                    &ob[k],
                    limits(a.as_ref(), b.as_ref(), &g.case),
                );
                if d.is_empty() {
                    agree += 1;
                    continue;
                }
                if rosetta
                    && errata::needs_tie(&g.case)
                    && matches!(&oa[k], Err(f) if f.kind == FaultKind::Harness)
                {
                    no_verdict += 1;
                    continue;
                }
                let (red, rd) = reduce(a.as_mut(), b.as_mut(), g, d);
                let cat = category(&rd, &red);
                let body_asm = disasm(body_instrs(&red));
                if !o.strict
                    && let Some(reason) = is_known_smoke_xfail(set, &cat, &body_asm)
                {
                    xfail += 1;
                    *xfail_counts.entry(reason).or_default() += 1;
                    continue;
                }
                disagree += 1;
                if failures.len() < 20 {
                    let diff_str = rd
                        .iter()
                        .map(ToString::to_string)
                        .collect::<Vec<_>>()
                        .join("; ");
                    failures.push(format!(
                        "  {set} seed={} index={}: [{cat}] `{body_asm}` -> {diff_str}",
                        o.seed,
                        index + k as u64,
                    ));
                    if o.out_explicit {
                        let dir = o.out.join("disagreements").join(sanitize(&cat));
                        std::fs::create_dir_all(&dir).map_err(|e| e.to_string())?;
                        let note = format!(
                            "smoke {} vs {}: set {set} seed {} index {}: {diff_str}",
                            o.a,
                            o.b,
                            o.seed,
                            index + k as u64,
                        );
                        let path = dir.join(format!("{set}-{}-{}.json", o.seed, index + k as u64));
                        std::fs::write(&path, red.case.to_json(&note, &disasm(&red.instrs)))
                            .map_err(|e| e.to_string())?;
                    }
                }
            }
            index += m;
        }
        total_cases += count;
        total_agree += agree;
        total_xfail += xfail;
        total_disagree += disagree;
        total_no_verdict += no_verdict;
        eprintln!(
            "smoke {set:<14} {agree}/{count} agree, {xfail} xfail, {disagree} unexpected ({:.2}s)",
            set_started.elapsed().as_secs_f64()
        );
    }

    let elapsed = started.elapsed().as_secs_f64();
    println!(
        "difffuzz smoke ({} vs {}, seed {}): {total_agree}/{total_cases} agree, {total_xfail} known-xfail, {total_disagree} unexpected, {total_no_verdict} no-verdict in {elapsed:.2}s",
        o.a, o.b, o.seed
    );
    for (reason, n) in &xfail_counts {
        eprintln!("  xfail ({n}): {reason}");
    }
    if total_disagree > 0 || total_no_verdict > 0 {
        for f in &failures {
            eprintln!("{f}");
        }
        return Err(format!(
            "smoke failed: {total_disagree} unexpected mismatches, {total_no_verdict} no-verdict"
        ));
    }
    Ok(())
}

/// Serve cases to Armor over stdin/stdout (the `armor-modern` executor).
fn serve_armor() -> Result<(), String> {
    use std::io::{BufReader, BufWriter, Write};
    let mut f = make("armor")?;
    let mut r = BufReader::with_capacity(1 << 20, std::io::stdin().lock());
    let mut w = BufWriter::with_capacity(1 << 20, std::io::stdout().lock());
    let io = |e: std::io::Error| e.to_string();
    while let Some((case, _timeout_ms)) = armor_oracle::wire::read_case(&mut r).map_err(io)? {
        let o = f.run(&case);
        armor_oracle::wire::write_outcome(&mut w, &o).map_err(io)?;
        if r.buffer().is_empty() {
            w.flush().map_err(io)?;
        }
    }
    w.flush().map_err(io)
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let cmd = args.get(1).map(String::as_str).unwrap_or("");
    let res = parse(args.get(2..).unwrap_or(&[])).and_then(|mut o| match cmd {
        "run" => run(&o),
        "smoke" => {
            o.smoke = true;
            if !args.iter().any(|a| a == "--b") {
                o.b = "armor".into();
            }
            run_smoke(&o)
        }
        #[cfg(feature = "unicorn")]
        "serve-unicorn" => armor_oracle::unicorn::serve().map_err(|e| e.to_string()),
        "serve-armor" => serve_armor(),
        #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
        "counted-loops" => counted_loops::run(&o, make),
        "replay" => replay(&o),
        "probe" => probe(&o),
        "show" => {
            show(&o);
            Ok(())
        }
        "corpus" => {
            corpus(&o);
            Ok(())
        }
        "templates" => {
            let t = generate::templates();
            let mut m: Vec<String> = t.iter().map(|c| format!("{:?}", c.mnemonic())).collect();
            m.sort();
            m.dedup();
            println!(
                "{} templates, {} mnemonics: {}",
                t.len(),
                m.len(),
                m.join(" ")
            );
            Ok(())
        }
        _ => {
            Err("usage: difffuzz run|replay|show|corpus|templates|serve-unicorn [--a X --b Y --n N --seed S ...]".into())
        }
    });
    if let Err(e) = res {
        eprintln!("difffuzz: {e}");
        std::process::exit(2);
    }
}

#[cfg(test)]
mod verdict_tests {
    use super::*;

    #[test]
    fn strict_run_requires_every_requested_verdict() {
        assert!(strict_run_verdict(2, 2, 2, 0).is_ok());
        assert!(strict_run_verdict(0, 0, 0, 0).is_err());
        assert!(strict_run_verdict(2, 1, 1, 0).is_err());
        assert!(strict_run_verdict(2, 2, 1, 0).is_err());
        assert!(strict_run_verdict(2, 2, 1, 1).is_err());
    }

    #[test]
    fn harness_failures_are_not_agreement() {
        let mut fault = armor_oracle::Fault::harness("fixture");
        let failure = Err(fault.clone());
        assert!(both_unresolved(&failure, &failure));
        fault.kind = FaultKind::Timeout;
        let timeout = Err(fault.clone());
        assert!(both_unresolved(&timeout, &timeout));
        fault.kind = FaultKind::Divide;
        let divide = Err(fault);
        assert!(!both_unresolved(&divide, &divide));
    }

    #[test]
    fn strict_failures_leave_counts_and_the_exploratory_report() {
        let mut o = parse(&["--n".into(), "3".into()]).unwrap();
        o.out = std::env::temp_dir().join(format!("difffuzz-report-{}", std::process::id()));
        std::fs::create_dir(&o.out).unwrap();
        write_run_report(&o, "exploratory", 3, 1, 1).unwrap();
        o.strict = true;
        assert!(write_run_report(&o, "strict", 3, 1, 1).is_err());
        let path = o.out.join("summary-rosetta-armor-all-seed1.md");
        assert_eq!(std::fs::read_to_string(&path).unwrap(), "strict");
        let data = std::fs::read(path.with_extension("json")).unwrap();
        let counts: serde_json::Value = serde_json::from_slice(&data).unwrap();
        assert_eq!(counts["total"], 3);
        assert_eq!(counts["agree"], 1);
        assert_eq!(counts["disagree"], 1);
        assert_eq!(counts["no_verdict"], 1);
        std::fs::remove_dir_all(&o.out).unwrap();
    }
}
