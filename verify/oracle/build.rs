//! Builds the x86-64 oracle helper with the system `clang -arch x86_64` on macOS.
//! The helper is plain C + asm, so no `x86_64-apple-darwin` Rust target is needed
//! and the default host build stays untouched. Other hosts skip it.
use std::{env, path::PathBuf, process::Command};

fn main() {
    println!("cargo::rerun-if-changed=helper/helper.c");
    println!("cargo::rerun-if-changed=helper/enter.S");
    if env::var("CARGO_CFG_TARGET_OS").as_deref() != Ok("macos") {
        return;
    }
    let out = PathBuf::from(env::var("OUT_DIR").unwrap()).join("armor-oracle-helper");
    let status = Command::new("clang")
        .args([
            "-arch", "x86_64", "-O2", "-Wall", "-Wextra", "-Werror", "-o",
        ])
        .arg(&out)
        .args(["helper/helper.c", "helper/enter.S"])
        .status()
        .expect("run clang for the x86-64 oracle helper");
    assert!(status.success(), "building the x86-64 oracle helper failed");
    println!("cargo::rustc-env=ARMOR_ORACLE_HELPER={}", out.display());
}
