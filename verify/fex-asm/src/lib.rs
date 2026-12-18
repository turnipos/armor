//! Runner for FEX-Emu's public `.asm` unit-test corpus (`unittests/ASM` and
//! `unittests/32Bit_ASM`) on Armor (`armor-core` + `armor-runtime`).

pub mod config;
pub mod outcome;

#[cfg(all(target_os = "linux", target_arch = "aarch64"))]
pub mod runner;
