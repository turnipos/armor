//! Realistic code-size gate: ~10 hot game-code shapes translated as whole
//! regions (stubs included). Their total host-instruction count is a budget
//! that may only go down: `budget.txt` holds it and the history of changes.
//!
//! - Total lower than the budget: `ARMOR_BLESS=1` lowers it (and rewrites `blocks.txt`).
//! - Total higher: `ARMOR_BLESS=1 ARMOR_BLESS_REASON="why"` raises it and logs why.

use armor_codegen::{BLOCKS, blocks_snapshot, blocks_snapshot_with_target_flags};
use armor_core::ir::FlagSet;

fn budget_of(s: &str) -> usize {
    s.lines()
        .find_map(|l| l.strip_prefix("budget "))
        .and_then(|n| n.trim().parse().ok())
        .expect("budget.txt: a `budget <n>` line")
}

#[test]
fn realistic_blocks_budget() {
    let dir = env!("CARGO_MANIFEST_DIR");
    let (snap_path, budget_path) = (format!("{dir}/blocks.txt"), format!("{dir}/budget.txt"));
    let (text, total) = blocks_snapshot(BLOCKS);
    let budget_txt = std::fs::read_to_string(&budget_path).expect("budget.txt");
    let budget = budget_of(&budget_txt);
    if std::env::var_os("ARMOR_BLESS").is_some() {
        if total != budget {
            let reason = std::env::var("ARMOR_BLESS_REASON").unwrap_or_default();
            assert!(
                total < budget || !reason.trim().is_empty(),
                "realistic blocks grew {budget} → {total}: set ARMOR_BLESS_REASON to say why"
            );
            let mut out = String::new();
            for l in budget_txt.lines() {
                if l.starts_with("budget ") {
                    out += &format!("budget {total}\n");
                } else {
                    out += &format!("{l}\n");
                }
            }
            let why = if reason.trim().is_empty() {
                "smaller".to_string()
            } else {
                reason.trim().to_string()
            };
            out += &format!("- {budget} → {total}: {why}\n");
            std::fs::write(&budget_path, out).unwrap();
        }
        std::fs::write(&snap_path, &text).unwrap();
        return;
    }
    assert!(
        total <= budget,
        "realistic blocks grew {budget} → {total} host instructions; \
         ARMOR_BLESS=1 ARMOR_BLESS_REASON=\"why\" to accept\n{text}"
    );
    assert!(
        total == budget,
        "realistic blocks shrank {budget} → {total}: ARMOR_BLESS=1 to lower the budget"
    );
    let want = std::fs::read_to_string(&snap_path).expect("blocks.txt (run with ARMOR_BLESS=1)");
    let heads = |s: &str| {
        s.lines()
            .filter(|l| !l.starts_with("    "))
            .map(String::from)
            .collect::<Vec<_>>()
    };
    assert_eq!(
        heads(&text),
        heads(&want),
        "per-block sizes moved (ARMOR_BLESS=1)"
    );
}

#[test]
fn cross_region_dead_flags_budget() {
    let (text, total) = blocks_snapshot_with_target_flags(BLOCKS, &|_| FlagSet(0));
    assert!(
        total <= 240,
        "cross-region dead-flag propagation should reach <= 240 host insts, got {total}\n{text}"
    );
}
