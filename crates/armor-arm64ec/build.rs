// Assembles the ARM64EC LoadConfig/CHPE metadata object and passes the DLL link options.
use std::{env, path::PathBuf, process::Command};

fn main() {
    let out = PathBuf::from(env::var("OUT_DIR").unwrap());
    let obj = out.join("loadcfg.obj");
    let cc = env::var("CLANG").unwrap_or_else(|_| "clang".into());
    let st = Command::new(&cc)
        .args([
            "--target=arm64ec-pc-windows-msvc",
            "-c",
            "asm/loadcfg.S",
            "-o",
        ])
        .arg(&obj)
        .status()
        .expect("clang");
    assert!(st.success(), "assembling asm/loadcfg.S failed");
    println!("cargo:rerun-if-changed=asm/loadcfg.S");
    println!("cargo:rerun-if-changed=build.rs");
    let arg = |a: &str| println!("cargo:rustc-cdylib-link-arg={a}");
    arg(obj.to_str().unwrap());
    arg("/NOENTRY");
    arg("/NODEFAULTLIB");
    // The emulator's DATA exports (code labels Wine reads directly, never calls through the redirection table).
    let data = [
        "BeginSimulation",
        "ExitToX64",
        "DispatchJump",
        "RetToEntryThunk",
    ];
    if env::var_os("CARGO_FEATURE_FORWARD_DATA").is_some() {
        for d in data {
            arg(&format!("/EXPORT:{d}=libarm64ecfex.{d}"));
        }
    } else {
        for d in data {
            arg(&format!("/EXPORT:{d},DATA"));
        }
    }
}
