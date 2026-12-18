//! Code-size gate: fails when translation of a common instruction changes.

use armor_codegen::{CASES, llvm_mc, snapshot};

#[test]
fn code_size_snapshot() {
    let path = concat!(env!("CARGO_MANIFEST_DIR"), "/snapshots.txt");
    let got = snapshot(CASES);
    if std::env::var_os("ARMOR_BLESS").is_some() {
        std::fs::write(path, &got).unwrap();
        return;
    }
    let want = std::fs::read_to_string(path).expect("snapshots.txt (run with ARMOR_BLESS=1)");
    if llvm_mc().is_none() {
        // Without llvm-mc only the count lines can be compared.
        let heads = |s: &str| {
            s.lines()
                .filter(|l| !l.starts_with("    "))
                .map(String::from)
                .collect::<Vec<_>>()
        };
        assert_eq!(heads(&got), heads(&want), "code size changed");
        return;
    }
    if got != want {
        let diff: Vec<String> = want
            .lines()
            .zip(got.lines())
            .filter(|(a, b)| a != b)
            .take(20)
            .map(|(a, b)| format!("- {a}\n+ {b}"))
            .collect();
        panic!(
            "code size snapshot changed (ARMOR_BLESS=1 to accept):\n{}",
            diff.join("\n")
        );
    }
}
