//! Print the optimised IR and sizes of corpus inputs whose id contains an argument.
use armor_compile_bench::{PC, corpus, production};
fn main() {
    let opts = production();
    let want: Vec<String> = std::env::args().skip(1).collect();
    let stats = want.first().is_some_and(|w| w == "--stats");
    let mut tot = std::collections::BTreeMap::<String, [f64; 6]>::new();
    for i in corpus() {
        if !stats && !want.iter().any(|w| i.id.contains(w.as_str())) {
            continue;
        }
        let cfg = armor_core::frontend::Cfg {
            denormal_flag: false,
            mxcsr_masks: 0x3f,
            avx: true,
            aes: false,
            pmull: false,
            sha: false,
            x86: false,
            guest_base: 0,
            x87_top: None,
            cpu_count: 1,
            fuel_poll: opts.fuel_poll,
            x87_fp_armed: false,
        };
        let mut f = armor_core::frontend::build_cfg(&i.code, PC, opts.max_insts, cfg).unwrap();
        let n0 = f.insts.len();
        armor_core::policy::apply(&mut f, opts.policy);
        armor_core::opt::run(&mut f);
        let live: usize = f.blocks.iter().map(|b| b.insts.len()).sum();
        let Ok(c) = armor_core::translate(&i.code, PC, &opts) else {
            continue;
        };
        if stats {
            let t = tot.entry(format!("{:?}", i.mix)).or_default();
            for (k, x) in [
                1.0,
                n0 as f64,
                live as f64,
                f.snapshots.len() as f64,
                (c.code.len() / 4) as f64,
                c.guest_insts as f64,
            ]
            .into_iter()
            .enumerate()
            {
                t[k] += x;
            }
            continue;
        }
        println!(
            "{}: insts {} -> live {} blocks {} snaps {} host {} words",
            i.id,
            n0,
            live,
            f.blocks.len(),
            f.snapshots.len(),
            c.code.len() / 4
        );
        if want.len() == 1 {
            println!("{f}");
        }
    }
    for (m, t) in tot {
        println!(
            "{m}: {} regions, avg IR {:.1} -> live {:.1}, snapshots {:.1}, host words {:.1}, guest insts {:.1}",
            t[0],
            t[1] / t[0],
            t[2] / t[0],
            t[3] / t[0],
            t[4] / t[0],
            t[5] / t[0]
        );
    }
}
