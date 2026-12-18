//! How often a mix re-runs stages (region halving, loop fallback).
//!
//! `cargo run --release -p armor-compile-bench --example retries -- [PE ...]`:
//! also each PE's loop heads and other branch targets (`RETRIES_CAP`, default
//! 4,000 each) under the options `compile-bench --pe` uses.
use armor_compile_bench::{
    MAX_GUEST, Mix, PC, arm64ec, baseline_wow64, corpus, hints, load_pe, pe_starts, production,
};
use armor_core::Stage;
use armor_core::policy::PolicyHints;

fn count<'a>(
    name: &str,
    inputs: impl Iterator<Item = (&'a [u8], u64)>,
    opts: &armor_core::Options,
    h: &PolicyHints,
    s: &mut armor_core::Scratch,
) {
    let (mut n, mut fe, mut ra, mut low, mut ok) = (0, 0, 0, 0, 0);
    for (code, pc) in inputs {
        n += 1;
        let r =
            armor_core::translate_probed(s, code, pc, opts, &|_| false, h, &mut |st| match st {
                Stage::Frontend => fe += 1,
                Stage::Ra => ra += 1,
                Stage::Loops => low += 1,
                _ => {}
            });
        ok += usize::from(r.is_ok());
    }
    println!(
        "{name}: {n} regions ({ok} ok), frontend runs {fe}, ra runs {ra}, loop lowerings {low}"
    );
}

fn main() {
    let opts = production();
    let h = hints();
    let mut s = armor_core::Scratch::new();
    let all = corpus();
    for mix in Mix::ALL {
        let inputs = all
            .iter()
            .filter(|i| i.mix == mix)
            .map(|i| (i.code.as_slice(), PC));
        count(mix.name(), inputs, &opts, &h, &mut s);
    }
    let cap: usize = std::env::var("RETRIES_CAP")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(4_000);
    for path in std::env::args().skip(1) {
        let pe = load_pe(&path);
        let opts = if pe.pe64 { arm64ec() } else { baseline_wow64() };
        let (loops, other) = pe_starts(&pe);
        for (kind, starts) in [("loops", loops), ("targets", other)] {
            let step = starts.len().div_ceil(cap).max(1);
            let inputs = starts.iter().step_by(step).map(|&o| {
                let end = (o + MAX_GUEST).min(pe.image.len());
                (&pe.image[o..end], pe.base + o as u64)
            });
            let file = path.rsplit('/').next().unwrap_or(&path);
            count(
                &format!("{file} {kind}"),
                inputs,
                &opts,
                &PolicyHints::EMPTY,
                &mut s,
            );
        }
    }
}
