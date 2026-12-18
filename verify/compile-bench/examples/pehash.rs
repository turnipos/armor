//! Fingerprint every translation of real game code, to prove a compile-speed
//! change emits bit-identical code beyond the golden corpus.
//!
//! `cargo run --release -p armor-compile-bench --example pehash -- PE...`
//!
//! For each PE: its loop heads and other direct branch targets (`PEHASH_CAP`
//! of each, evenly spaced, default 4,000) under the `compile-bench --pe`
//! options, plus PE32 again with a dynamic x87 `TOP` and PE32+ with the
//! golden `production` options. Prints one FNV-1a hash of the full `Debug`
//! text of every result (code, exits, IC sites, pcs, faults, relaxed,
//! spills, or the error) per set; `PEHASH_DUMP=1` also one line per region.
use armor_compile_bench::{
    MAX_GUEST, arm64ec, baseline_wow64, fingerprint, load_pe, pe_starts, production,
};
use armor_core::Options;
use armor_core::policy::PolicyHints;

fn main() {
    let cap: usize = std::env::var("PEHASH_CAP")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(4_000);
    let dump = std::env::var_os("PEHASH_DUMP").is_some();
    let mut s = armor_core::Scratch::new();
    for path in std::env::args().skip(1) {
        let pe = load_pe(&path);
        let file = path.rsplit('/').next().unwrap_or(&path);
        let configs: [(&str, Options); 2] = if pe.pe64 {
            [("arm64ec", arm64ec()), ("production", production())]
        } else {
            [
                ("baseline", baseline_wow64()),
                (
                    "baseline-dyntop",
                    Options {
                        x87_top: None,
                        ..baseline_wow64()
                    },
                ),
            ]
        };
        let (loops, other) = pe_starts(&pe);
        for (cname, opts) in &configs {
            for (kind, starts) in [("loops", &loops), ("targets", &other)] {
                let step = starts.len().div_ceil(cap).max(1);
                let (mut h, mut n, mut ok) = (0xcbf2_9ce4_8422_2325u64, 0, 0);
                for &o in starts.iter().step_by(step) {
                    let end = (o + MAX_GUEST).min(pe.image.len());
                    let pc = pe.base + o as u64;
                    let r = armor_core::translate_with_scratch(
                        &mut s,
                        &pe.image[o..end],
                        pc,
                        opts,
                        &|_| false,
                        &PolicyHints::EMPTY,
                    );
                    let f = fingerprint(&r);
                    if dump {
                        println!("REGION {file} {cname} {pc:#x} {f:016x}");
                    }
                    h = (h ^ f).wrapping_mul(0x100_0000_01b3);
                    n += 1;
                    ok += usize::from(r.is_ok());
                }
                println!("{file} {cname} {kind}: {n} regions ({ok} ok) hash {h:016x}");
            }
        }
    }
}
