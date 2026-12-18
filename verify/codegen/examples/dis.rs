//! Print a region's full translation: `cargo run -p armor-codegen --example dis -- 48 8b 03`.
//! `DIS_X86=1`: 32-bit code ([`armor_core::Mode::X86`]); `DIS_TOP=n`: its
//! entry x87 `TOP` (`Options::x87_top`, pinned x87 homes); `DIS_LOOPS=1`:
//! in-region loops.
fn main() {
    let bytes: Vec<u8> = std::env::args()
        .skip(1)
        .map(|a| u8::from_str_radix(&a, 16).expect("hex byte"))
        .collect();
    let x86 = std::env::var_os("DIS_X86").is_some();
    let opts = armor_core::Options {
        mode: if x86 {
            armor_core::Mode::X86
        } else {
            armor_core::Mode::X64
        },
        x87_top: std::env::var("DIS_TOP")
            .ok()
            .map(|t| t.parse().expect("DIS_TOP")),
        in_region_loops: std::env::var_os("DIS_LOOPS").is_some(),
        ..armor_core::Options::default()
    };
    let pc = if x86 { 0x40_1000 } else { 0x80_0000_0000 };
    let c = armor_core::translate(&bytes, pc, &opts).expect("translates");
    let words: Vec<u32> = c
        .code
        .chunks(4)
        .map(|w| u32::from_le_bytes([w[0], w[1], w[2], w[3]]))
        .collect();
    let text = armor_codegen::disassemble(&words).unwrap_or_default();
    for (i, t) in text.iter().enumerate() {
        let off = 4 * i as u32;
        let mark = if c.faults.iter().any(|f| f.0 == off) {
            " <- fault"
        } else if c.faults.iter().any(|f| f.1 == off) {
            " <- stub"
        } else {
            ""
        };
        println!("{off:4x}: {t}{mark}");
    }
    println!("faults: {:?}", c.faults);
}
