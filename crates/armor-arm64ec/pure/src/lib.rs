//! Pure, OS-independent logic extracted from `armor-arm64ec` so it compiles
//! as `#![no_std]` inside `libarm64ecarmor.dll` and runs unit tests directly
//! under host `cargo test` without an `arm64ec-pc-windows-msvc` toolchain.
#![cfg_attr(not(test), no_std)]
#![allow(clippy::missing_safety_doc)]

extern crate alloc;

pub mod access;
pub mod context;
pub mod cpu;
pub mod path;
pub mod pdata;
pub mod stack;
pub mod vm_cache;
