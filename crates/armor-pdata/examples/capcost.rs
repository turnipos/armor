//! What raising the runtime's per-function cap (`Config::max_insts`, ARM64EC
//! 2,048) costs and buys: functions that bail at the low cap, how many of
//! them prove frame instructions at the higher one, and their analysis time.
//!
//! `cargo run --release -p armor-pdata --example capcost -- FILE [CAP...]`

use armor_pdata::{Config, Image, Status, analyze_function, map_file};
use std::time::Instant;

fn main() {
    let a: Vec<String> = std::env::args().skip(1).collect();
    let caps: Vec<usize> = a[1..].iter().filter_map(|c| c.parse().ok()).collect();
    let caps = if caps.is_empty() {
        vec![2_048, 4_096, 8_192]
    } else {
        caps
    };
    let file = std::fs::read(&a[0]).expect("read");
    let bytes = map_file(&file).expect("PE");
    let img = Image::parse(armor_pdata::image_base(&bytes).expect("PE"), &bytes).expect("PE");
    let low = Config {
        max_insts: caps[0],
        ..Config::default()
    };
    let t = Instant::now();
    let big: Vec<_> = img
        .funcs
        .iter()
        .filter(|f| {
            matches!(
                analyze_function(&img, f, &low).status,
                Status::Bailed(armor_pdata::Bail::TooBig)
            )
        })
        .collect();
    println!(
        "{}: {} functions, {} bail TooBig at {} (whole-module pass {:.2} s)",
        a[0].rsplit('/').next().unwrap_or(""),
        img.funcs.len(),
        big.len(),
        caps[0],
        t.elapsed().as_secs_f64()
    );
    println!("| cap | still TooBig | with proofs | proven insts | total ms | mean ms | max ms |");
    println!("|---:|---:|---:|---:|---:|---:|---:|");
    for &cap in &caps[1..] {
        let cfg = Config {
            max_insts: cap,
            ..Config::default()
        };
        let (mut too_big, mut with, mut proven, mut total, mut max) = (0, 0, 0, 0.0f64, 0.0f64);
        for f in &big {
            let t = Instant::now();
            let r = analyze_function(&img, f, &cfg);
            let ms = t.elapsed().as_secs_f64() * 1e3;
            total += ms;
            max = max.max(ms);
            if matches!(r.status, Status::Bailed(armor_pdata::Bail::TooBig)) {
                too_big += 1;
            }
            let n = r.exact.len() + r.derived.len();
            with += usize::from(n > 0);
            proven += n;
        }
        println!(
            "| {cap} | {too_big} | {with} | {proven} | {total:.1} | {:.3} | {max:.2} |",
            total / big.len().max(1) as f64
        );
    }
}
