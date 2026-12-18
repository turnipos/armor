//! armor-wow64: Armor as Wine's WoW64 CPU DLL (`libwow64armor.dll`), a
//! native AArch64 (`aarch64-pc-windows-msvc`) `no_std` DLL that runs 32-bit
//! x86 Windows code. Design: docs/ARCHITECTURE.md (WoW64).
//!
//! The pure parts (context layout and marshalling, the two-tier bridge,
//! memory policy, CPU answers, the export list, the PE checker) build and
//! test on any host. The DLL itself (`dll/`, Windows on ARM64 only) adds
//! the exports, the FEX proxy, `Wow64Host` and the simulator.
#![cfg_attr(not(test), no_std)]
#![allow(clippy::missing_safety_doc)]

extern crate alloc;

pub mod bridge;
pub mod context;
pub mod cpu;
pub mod engine;
pub mod exports;
pub mod mem;
pub mod mode;
pub mod ntstr;
pub mod pe;

#[cfg(all(target_os = "windows", target_arch = "aarch64"))]
mod dll;
