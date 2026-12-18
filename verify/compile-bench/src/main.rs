//! `cargo run --release -p armor-compile-bench -- [--rounds N] [--mix NAME] [--stages] [--pe PATH [--cap N]]...`
//!
//! Translates every input of each mix with the production options and
//! reports ns/compile (best round and median), regions/s and heap
//! allocations per compile (counting global allocator). Times are thread
//! CPU time at user-interactive QoS, so a loaded shared Mac skews them less.
//!
//! `--pe PATH` (repeatable) adds two sets per PE: its loop heads and its other
//! direct branch targets (`--cap N` of each, evenly spaced, default 4,000),
//! translated as a cold game run does: PE32 under the Snapdragon 8 Gen 2 (`BASELINE`) WoW64 options
//! ([`armor_compile_bench::baseline_wow64`]), PE32+ under the ARM64EC ones.
//! `--mix` then also matches `<file> loops` / `<file> targets` set names.

use armor_compile_bench::{
    MAX_GUEST, Mix, PC, arm64ec, baseline_wow64, corpus, hints, load_pe, pe_starts, production,
};
use armor_core::Stage;
use armor_core::policy::PolicyHints;
use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

/// Thread CPU time, ns.
#[derive(Clone, Copy)]
struct Instant(u64);

impl Instant {
    fn now() -> Instant {
        let mut ts = libc::timespec {
            tv_sec: 0,
            tv_nsec: 0,
        };
        // SAFETY: valid out-pointer.
        unsafe { libc::clock_gettime(libc::CLOCK_THREAD_CPUTIME_ID, &mut ts) };
        Instant(ts.tv_sec as u64 * 1_000_000_000 + ts.tv_nsec as u64)
    }

    fn elapsed(self) -> Ns {
        Ns(Instant::now().0 - self.0)
    }
}

impl std::ops::Sub for Instant {
    type Output = Ns;
    fn sub(self, o: Instant) -> Ns {
        Ns(self.0 - o.0)
    }
}

struct Ns(u64);

impl Ns {
    fn as_nanos(&self) -> u128 {
        self.0 as u128
    }
    fn as_secs_f64(&self) -> f64 {
        self.0 as f64 * 1e-9
    }
}

struct Counting;
static ALLOCS: AtomicU64 = AtomicU64::new(0);
static BYTES: AtomicU64 = AtomicU64::new(0);

// SAFETY: forwards to the system allocator; only counts.
unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, l: Layout) -> *mut u8 {
        ALLOCS.fetch_add(1, Relaxed);
        BYTES.fetch_add(l.size() as u64, Relaxed);
        // SAFETY: same contract as the caller's.
        unsafe { System.alloc(l) }
    }
    unsafe fn dealloc(&self, p: *mut u8, l: Layout) {
        // SAFETY: same contract as the caller's.
        unsafe { System.dealloc(p, l) }
    }
    unsafe fn realloc(&self, p: *mut u8, l: Layout, n: usize) -> *mut u8 {
        ALLOCS.fetch_add(1, Relaxed);
        BYTES.fetch_add(n as u64, Relaxed);
        // SAFETY: same contract as the caller's.
        unsafe { System.realloc(p, l, n) }
    }
}

#[global_allocator]
static GLOBAL: Counting = Counting;

/// One timed set: guest code slices with their pcs, all under one `Options`.
struct Set<'a> {
    name: String,
    inputs: Vec<(&'a [u8], u64)>,
    opts: armor_core::Options,
    hints: PolicyHints<'static>,
}

fn main() {
    #[cfg(target_os = "macos")]
    // SAFETY: plain FFI call on the current thread.
    unsafe {
        libc::pthread_set_qos_class_self_np(libc::qos_class_t::QOS_CLASS_USER_INTERACTIVE, 0);
    }
    let args: Vec<String> = std::env::args().collect();
    let arg = |k: &str| {
        args.iter()
            .position(|a| a == k)
            .and_then(|i| args.get(i + 1).cloned())
    };
    let rounds: usize = arg("--rounds").map_or(15, |s| s.parse().unwrap());
    let cap: usize = arg("--cap").map_or(4_000, |s| s.parse().unwrap());
    let only = arg("--mix");
    let scratch_only = args.iter().any(|a| a == "--scratch-only");
    let all = corpus();
    let pes: Vec<(String, armor_compile_bench::Pe)> = args
        .windows(2)
        .filter(|w| w[0] == "--pe")
        .map(|w| {
            let file = w[1].rsplit('/').next().unwrap_or(&w[1]).to_string();
            (file, load_pe(&w[1]))
        })
        .collect();
    let mut sets: Vec<Set> = Mix::ALL
        .iter()
        .map(|&mix| Set {
            name: mix.name().to_string(),
            inputs: all
                .iter()
                .filter(|i| i.mix == mix)
                .map(|i| (i.code.as_slice(), PC))
                .collect(),
            opts: production(),
            hints: hints(),
        })
        .collect();
    for (file, pe) in &pes {
        let (loops, other) = pe_starts(pe);
        for (kind, starts) in [("loops", loops), ("targets", other)] {
            let step = starts.len().div_ceil(cap).max(1);
            sets.push(Set {
                name: format!("{file} {kind}"),
                inputs: starts
                    .iter()
                    .step_by(step)
                    .map(|&o| {
                        let end = (o + MAX_GUEST).min(pe.image.len());
                        (&pe.image[o..end], pe.base + o as u64)
                    })
                    .collect(),
                opts: if pe.pe64 { arm64ec() } else { baseline_wow64() },
                hints: PolicyHints::EMPTY,
            });
        }
    }
    sets.retain(|s| only.as_deref().is_none_or(|m| m == s.name));
    if args.iter().any(|a| a == "--stages") {
        stages(&sets, rounds);
        return;
    }
    println!(
        "| set | inputs | host bytes/compile | ns/compile (best) | ns/compile (median) | regions/s | allocs/compile | alloc bytes/compile | scratch ns/compile (best) | scratch allocs/compile |"
    );
    println!("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|");
    for set in &sets {
        let inputs = &set.inputs;
        let (opts, h) = (&set.opts, &set.hints);
        let mut scratch = armor_core::Scratch::new();
        // One-shot `translate` (fresh buffers per compile) or reused `Scratch`.
        let mut run = |reuse: bool| {
            let mut bytes = 0usize;
            for &(c, pc) in inputs {
                let r = if reuse {
                    armor_core::translate_with_scratch(&mut scratch, c, pc, opts, &|_| false, h)
                } else {
                    armor_core::translate_with_hints(c, pc, opts, &|_| false, h)
                };
                if let Ok(r) = r {
                    bytes += r.code.len();
                }
            }
            bytes
        };
        // Enough repetitions per round for ~50 ms.
        let t = Instant::now();
        let code_bytes = run(false);
        let reps = ((0.05 / t.elapsed().as_secs_f64()).ceil() as usize).max(1);
        let n = inputs.len() as f64;
        let mut measure = |reuse: bool| {
            run(reuse);
            let (a0, b0) = (ALLOCS.load(Relaxed), BYTES.load(Relaxed));
            run(reuse);
            let allocs = (ALLOCS.load(Relaxed) - a0) as f64 / n;
            let abytes = (BYTES.load(Relaxed) - b0) as f64 / n;
            let mut ns: Vec<f64> = (0..rounds)
                .map(|_| {
                    let t = Instant::now();
                    for _ in 0..reps {
                        std::hint::black_box(run(reuse));
                    }
                    t.elapsed().as_nanos() as f64 / (reps as f64 * n)
                })
                .collect();
            ns.sort_by(f64::total_cmp);
            (ns, allocs, abytes)
        };
        // `--scratch-only`: skip the one-shot measurement (profiling).
        let (ns, allocs, abytes) = if scratch_only {
            (vec![0.0], 0.0, 0.0)
        } else {
            measure(false)
        };
        let (sns, sallocs, _) = measure(true);
        println!(
            "| {} | {} | {:.0} | {:.0} | {:.0} | {:.0} | {:.1} | {:.0} | {:.0} | {:.1} |",
            set.name,
            inputs.len(),
            code_bytes as f64 / n,
            ns[0],
            ns[ns.len() / 2],
            1e9 / ns[0],
            allocs,
            abytes,
            sns[0],
            sallocs
        );
    }
}

const STAGES: [Stage; 7] = [
    Stage::Frontend,
    Stage::Policy,
    Stage::Opt,
    Stage::Loops,
    Stage::Lower,
    Stage::Ra,
    Stage::Emit,
];

/// Per-stage ns and allocations per compile (best of `rounds` per stage).
fn stages(sets: &[Set], rounds: usize) {
    print!("| set |");
    for s in STAGES {
        print!(" {s:?} ns |");
    }
    print!(" total ns |");
    for s in STAGES {
        print!(" {s:?} allocs |");
    }
    println!();
    println!("|---|{}", "---:|".repeat(2 * STAGES.len() + 1));
    for set in sets {
        let inputs = &set.inputs;
        let idx = |s: Stage| STAGES.iter().position(|&x| x == s).unwrap();
        let mut best = [f64::MAX; 7];
        let mut scratch = armor_core::Scratch::new();
        let mut allocs = [0f64; 7];
        for _ in 0..rounds {
            let mut ns = [0u128; 7];
            let mut al = [0u64; 7];
            for &(c, pc) in inputs {
                let mut t = Instant::now();
                let mut a = ALLOCS.load(Relaxed);
                let _ = armor_core::translate_probed(
                    &mut scratch,
                    c,
                    pc,
                    &set.opts,
                    &|_| false,
                    &set.hints,
                    &mut |s| {
                        let (t2, a2) = (Instant::now(), ALLOCS.load(Relaxed));
                        ns[idx(s)] += (t2 - t).as_nanos();
                        al[idx(s)] += a2 - a;
                        (t, a) = (Instant::now(), ALLOCS.load(Relaxed));
                    },
                );
            }
            for k in 0..7 {
                best[k] = best[k].min(ns[k] as f64 / inputs.len() as f64);
                allocs[k] = al[k] as f64 / inputs.len() as f64;
            }
        }
        print!("| {} |", set.name);
        for b in best {
            print!(" {b:.0} |");
        }
        print!(" {:.0} |", best.iter().sum::<f64>());
        for a in allocs {
            print!(" {a:.1} |");
        }
        println!();
    }
}
