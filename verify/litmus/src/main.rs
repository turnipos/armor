//! `litmus [ITERATIONS] [rosetta|armor|armor-proven|armor-split|armor-proven-split|armor-frame|armor-frame-unsound|armor-plain]`:
//! run the litmus shapes and print outcomes. `armor-frame` keeps the locations
//! in an escaped stack frame with `armor-pdata` hints on. `armor-plain` and
//! `armor-frame-unsound` are negative controls: they must show forbidden
//! outcomes (exit 1 if they show none). `armor-vmeta` runs the seqlock shapes
//! under PE `/volatileMetadata` (listed accesses fenced); `armor-vmeta-unfenced`
//! is its negative control. Every Armor runner of the standard shapes also
//! runs [`armor_litmus::reuse_controls`] (load reuse done by hand in the guest
//! code) and fails unless they show forbidden outcomes: proof that the
//! `reuse_tests` shapes would catch an unsound `Options::tso_forward`.

#[cfg(target_os = "macos")]
fn main() {
    use armor_litmus::{
        RosettaRunner, Runner, check, reuse_controls, rosetta_can_run, tests, vmeta_tests,
    };
    let args: Vec<String> = std::env::args().collect();
    let iterations = args.get(1).and_then(|s| s.parse().ok()).unwrap_or(100_000);
    let which = args.get(2).map_or("rosetta", String::as_str);
    let mut r: Box<dyn Runner> = match which {
        "rosetta" => Box::new(RosettaRunner::new().expect("start the x86-64 helper")),
        #[cfg(target_arch = "aarch64")]
        "armor" => Box::new(armor_litmus::armor::ArmorRunner::new(
            armor_core::policy::Policy::Strict,
        )),
        #[cfg(target_arch = "aarch64")]
        "armor-proven" => Box::new(armor_litmus::armor::ArmorRunner::new(
            armor_core::policy::Policy::Proven,
        )),
        #[cfg(target_arch = "aarch64")]
        "armor-frame" => Box::new(armor_litmus::armor::ArmorRunner::frame(
            armor_litmus::armor::Frame::Escaped,
        )),
        #[cfg(target_arch = "aarch64")]
        "armor-frame-unsound" => Box::new(armor_litmus::armor::ArmorRunner::frame(
            armor_litmus::armor::Frame::Unsound,
        )),
        #[cfg(target_arch = "aarch64")]
        "armor-frame-aligned" => Box::new(armor_litmus::armor::ArmorRunner::aligned_frame(
            armor_litmus::armor::Frame::Escaped,
        )),
        #[cfg(target_arch = "aarch64")]
        "armor-frame-aligned-unsound" => Box::new(armor_litmus::armor::ArmorRunner::aligned_frame(
            armor_litmus::armor::Frame::Unsound,
        )),
        #[cfg(target_arch = "aarch64")]
        "armor-x86-frame" => Box::new(armor_litmus::armor::ArmorRunner::x86_frame(
            armor_litmus::armor::Frame::Escaped,
        )),
        #[cfg(target_arch = "aarch64")]
        "armor-x86-frame-unsound" => Box::new(armor_litmus::armor::ArmorRunner::x86_frame(
            armor_litmus::armor::Frame::Unsound,
        )),
        #[cfg(target_arch = "aarch64")]
        "armor-split" => Box::new(armor_litmus::armor::ArmorRunner::split(
            armor_core::policy::Policy::Strict,
        )),
        #[cfg(target_arch = "aarch64")]
        "armor-proven-split" => Box::new(armor_litmus::armor::ArmorRunner::split(
            armor_core::policy::Policy::Proven,
        )),
        #[cfg(target_arch = "aarch64")]
        "armor-plain" => Box::new(armor_litmus::armor::ArmorRunner::new(
            armor_core::policy::Policy::UnsoundPlain,
        )),
        #[cfg(target_arch = "aarch64")]
        "armor-x86-strict" => Box::new(armor_litmus::armor::ArmorRunner::x86(
            armor_core::policy::Policy::Strict,
            false,
        )),
        #[cfg(target_arch = "aarch64")]
        "armor-x86-proven" => Box::new(armor_litmus::armor::ArmorRunner::x86(
            armor_core::policy::Policy::Proven,
            true,
        )),
        #[cfg(target_arch = "aarch64")]
        "armor-x86-unsound" => Box::new(armor_litmus::armor::ArmorRunner::x86(
            armor_core::policy::Policy::UnsoundPlain,
            false,
        )),
        #[cfg(target_arch = "aarch64")]
        "armor-vmeta" => Box::new(armor_litmus::armor::ArmorRunner::vmeta(
            armor_litmus::armor::VMeta::Fenced,
        )),
        #[cfg(target_arch = "aarch64")]
        "armor-vmeta-unfenced" => Box::new(armor_litmus::armor::ArmorRunner::vmeta(
            armor_litmus::armor::VMeta::Unfenced,
        )),
        _ => {
            eprintln!(
                "litmus: unknown runner {which} (rosetta, armor, armor-proven, armor-split, armor-proven-split, armor-frame, armor-frame-unsound, armor-frame-aligned, armor-frame-aligned-unsound, armor-plain, armor-x86-strict, armor-x86-proven, armor-x86-frame, armor-x86-frame-unsound, armor-x86-unsound, armor-vmeta, armor-vmeta-unfenced)"
            );
            std::process::exit(2);
        }
    };
    println!("| Test | Iterations | Forbidden | TSO-only outcome | Outcomes |");
    println!("|---|---:|---:|---:|---|");
    let mut forbidden = 0;
    let shapes = if which.starts_with("armor-vmeta") {
        vmeta_tests()
    } else if which == "rosetta" {
        tests().into_iter().chain(vmeta_tests()).collect()
    } else {
        tests()
    };
    for t in shapes {
        if which == "rosetta" && !rosetta_can_run(&t) {
            continue;
        }
        let h = r.run(&t, iterations).expect("litmus run");
        let rep = check(&t, &h);
        forbidden += rep.forbidden;
        let mut outs: Vec<(u64, String)> =
            h.iter().map(|(o, n)| (*n, format!("{o:?}×{n}"))).collect();
        outs.sort_by_key(|o| std::cmp::Reverse(o.0));
        let relaxed = if t.relaxed.is_some() {
            rep.relaxed.to_string()
        } else {
            "–".into()
        };
        let shown: Vec<&str> = outs.iter().take(6).map(|x| x.1.as_str()).collect();
        println!(
            "| {} | {} | {} | {} | {} |",
            t.name,
            rep.iterations,
            rep.forbidden,
            relaxed,
            shown.join(" ")
        );
    }
    // Hand-reused controls: what an unsound reuse would emit must be visible.
    let mut control_seen = None;
    if which.starts_with("armor") && !which.starts_with("armor-vmeta") {
        println!("\n| Control (must show forbidden) | Iterations | Forbidden | Outcomes |");
        println!("|---|---:|---:|---|");
        let mut seen = 0;
        for t in reuse_controls() {
            let h = r.run(&t, iterations).expect("litmus run");
            let rep = check(&t, &h);
            seen += rep.forbidden;
            let mut outs: Vec<(u64, String)> =
                h.iter().map(|(o, n)| (*n, format!("{o:?}×{n}"))).collect();
            outs.sort_by_key(|o| std::cmp::Reverse(o.0));
            let shown: Vec<&str> = outs.iter().take(6).map(|x| x.1.as_str()).collect();
            println!(
                "| {} | {} | {} | {} |",
                t.name,
                rep.iterations,
                rep.forbidden,
                shown.join(" ")
            );
        }
        control_seen = Some(seen);
    }
    // 32-bit `lock cmpxchg8b` atomicity: 2 writers vs 1 reader, torn reads must be 0.
    #[cfg(target_arch = "aarch64")]
    let mut torn = 0;
    #[cfg(target_arch = "aarch64")]
    if which == "armor-x86-strict" || which == "armor-x86-proven" {
        let rep = armor_litmus::armor::cmpxchg8b_torn_reads(iterations).expect("cmpxchg8b run");
        println!(
            "\ncmpxchg8b: {} reads, {} torn (A=0x{:016x} B=0x{:016x})",
            rep.reads,
            rep.torn,
            armor_litmus::armor::CX8_A,
            armor_litmus::armor::CX8_B
        );
        torn = rep.torn;
    }
    // Strict runners must show none; the negative control must show some.
    let negative = matches!(
        which,
        "armor-plain"
            | "armor-frame-unsound"
            | "armor-frame-aligned-unsound"
            | "armor-x86-frame-unsound"
            | "armor-x86-unsound"
            | "armor-vmeta-unfenced"
    );
    let bad = if negative {
        forbidden == 0
    } else {
        forbidden > 0
    } || control_seen == Some(0);
    #[cfg(target_arch = "aarch64")]
    let bad = bad || torn > 0;
    std::process::exit(i32::from(bad));
}

#[cfg(not(target_os = "macos"))]
fn main() {
    eprintln!("litmus: runners need macOS (Rosetta, MAP_JIT)");
    std::process::exit(2);
}
