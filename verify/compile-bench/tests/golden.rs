//! Bit-exactness gate for compile-speed work: every corpus input under every
//! golden config must translate to exactly the `Compiled` (or error) recorded
//! in `data/golden.txt` (one 32-bit hash per config), both one-shot and
//! through one `Scratch` reused for every compile. Pure compile-speed
//! changes must never touch this file; `ARMOR_BLESS=1` rewrites it.

use armor_compile_bench::{configs, corpus, fingerprint, translate};
use std::fmt::Write;

fn golden(reuse: bool) -> String {
    let cfgs = configs();
    let mut scratch = armor_core::Scratch::new();
    let mut s = String::from("# id");
    for c in &cfgs {
        s += &format!(" {}", c.name);
    }
    s += "\n";
    for i in corpus() {
        s += &i.id.replace(' ', "_");
        for c in &cfgs {
            write!(
                s,
                " {:08x}",
                fingerprint(&translate(&i.code, c, reuse.then_some(&mut scratch))) as u32
            )
            .unwrap();
        }
        s += "\n";
    }
    s
}

#[test]
fn translate_is_bit_exact() {
    check(false);
}

#[test]
fn translate_with_reused_scratch_is_bit_exact() {
    check(true);
}

fn check(reuse: bool) {
    let path = concat!(env!("CARGO_MANIFEST_DIR"), "/data/golden.txt");
    let got = golden(reuse);
    if std::env::var_os("ARMOR_BLESS").is_some() && !reuse {
        std::fs::write(path, &got).unwrap();
        return;
    }
    let want = std::fs::read_to_string(path).expect("data/golden.txt (ARMOR_BLESS=1)");
    let names: Vec<&str> = want.lines().next().unwrap().split(' ').skip(2).collect();
    let diffs: Vec<String> = want
        .lines()
        .zip(got.lines())
        .filter(|(a, b)| a != b)
        .map(|(a, b)| {
            let (a, b): (Vec<_>, Vec<_>) = (a.split(' ').collect(), b.split(' ').collect());
            let which: Vec<&str> = (1..a.len())
                .filter(|&k| a.get(k) != b.get(k))
                .map(|k| names.get(k - 1).copied().unwrap_or("?"))
                .collect();
            format!("{} [{}]", a[0], which.join(","))
        })
        .collect();
    assert_eq!(
        want.lines().count(),
        got.lines().count(),
        "corpus size changed"
    );
    assert!(
        diffs.is_empty(),
        "{} inputs translate differently:\n{}",
        diffs.len(),
        diffs[..diffs.len().min(30)].join("\n")
    );
}
