//! `armor-linux [--rootfs DIR] [--strace] <elf> [args...]`: run an x86-64
//! Linux program on aarch64 Linux (`docs/linux-elf.md`).

#[cfg(all(target_os = "linux", target_arch = "aarch64"))]
fn main() {
    let opts = match armor_linux::cli::parse(std::env::args().skip(1)) {
        Ok(o) => o,
        Err(e) => {
            eprintln!("{e}");
            std::process::exit(2);
        }
    };
    std::process::exit(armor_linux::linux::run(&opts));
}

#[cfg(not(all(target_os = "linux", target_arch = "aarch64")))]
fn main() {
    // Parse anyway so `--help` and argument errors behave the same everywhere.
    if let Err(e) = armor_linux::cli::parse(std::env::args().skip(1)) {
        eprintln!("{e}");
        std::process::exit(2);
    }
    eprintln!("armor-linux: runs on aarch64 Linux only");
    std::process::exit(2);
}
