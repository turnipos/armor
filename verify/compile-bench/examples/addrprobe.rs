//! Print the host code Armor emits for one x86 snippet, as `llvm-mc` input.
//!
//! `cargo run --release -p armor-compile-bench --example addrprobe -- [x86|x64] [strict|proven] HEX`
//! `| llvm-mc --disassemble -triple=aarch64 -mattr=+v8.4a,+rcpc-immo,+lse`
//!
//! `x86` uses the Snapdragon 8 Gen 2 (`BASELINE`) WoW64 options of `hotcold` (`guest_base` 0).

use armor_compile_bench::{hints, production};
use armor_core::policy::Policy;
use armor_core::{Features, Mode, Options};

fn main() {
    let a: Vec<String> = std::env::args().skip(1).collect();
    let x86 = a[0] == "x86";
    let policy = if a[1] == "strict" {
        Policy::Strict
    } else {
        Policy::Proven
    };
    let code: Vec<u8> = (0..a[2].len() / 2)
        .map(|i| u8::from_str_radix(&a[2][2 * i..2 * i + 2], 16).unwrap())
        .collect();
    let prod = Options {
        inline_ras: true,
        policy,
        ..production()
    };
    let opts = if x86 {
        Options {
            mode: Mode::X86,
            features: Features::BASELINE,
            relax_vector_tso: true,
            wrap_guard: std::env::var("PROBE_GUARD").is_ok_and(|v| v == "1"),
            ..prod
        }
    } else {
        prod
    };
    let pc = if x86 {
        0x40_1000
    } else {
        armor_compile_bench::PC
    };
    let c = armor_core::translate_with_scratch(
        &mut armor_core::Scratch::new(),
        &code,
        pc,
        &opts,
        &|_| false,
        &hints(),
    )
    .unwrap();
    eprintln!("hot {} cold {}", c.hot() / 4, (c.code.len() - c.hot()) / 4);
    for w in c.code[..c.hot()].as_chunks::<4>().0 {
        println!("{:#04x} {:#04x} {:#04x} {:#04x}", w[0], w[1], w[2], w[3]);
    }
}
