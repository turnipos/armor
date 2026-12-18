# Third-party code and licenses

ARMOR is released under the ARMOR Personal-Use License ([LICENSE](LICENSE)). This file lists everything it ships, links, vendors or runs that someone else wrote. `cargo deny check licenses` ([deny.toml](deny.toml)) enforces the permissive-only rule on the default dependency graph in CI.

## Linked into shipping artifacts

| Component | Used by | License | Notes |
|---|---|---|---|
| [`iced-x86`](https://github.com/icedland/iced) 1.22 | `armor-core`, `armor-pdata` | MIT | x86 decoder, `no_std` build (`decoder`, `instr_info`) |
| [`lazy_static`](https://github.com/rust-lang-nursery/lazy-static.rs) 1.5 | transitive (`iced-x86`, `no_std`) | MIT OR Apache-2.0 | |
| [`spin`](https://github.com/mvdnes/spin-rs) 0.9 | transitive (`lazy_static`, `no_std`) | MIT | |
| [`libc`](https://github.com/rust-lang/libc) 0.2 | `armor-linux` (aarch64 Linux only) | MIT OR Apache-2.0 | |
| Rust `core`/`alloc` | all crates | MIT OR Apache-2.0 | `armor-linux` also links `std` and musl (MIT) statically |

The two Windows DLLs link nothing else: no C runtime, no import besides `ntdll.dll` (`libwow64armor.dll` also imports `wow64.dll`).

## Vendored

| File | Origin | License |
|---|---|---|
| [`crates/armor-arm64ec/asm/loadcfg.S`](crates/armor-arm64ec/asm/loadcfg.S) | [mingw-w64](https://www.mingw-w64.org/) runtime (ARM64EC load configuration and CHPE metadata) | Public Domain (header kept in the file) |

## Development and test only (never shipped)

| Component | Used by | License | Notes |
|---|---|---|---|
| `serde`, `serde_json`, `rand`, `rand_chacha` and their dependencies | `verify/*` | MIT OR Apache-2.0 (some also BSD-2-Clause, Unicode-3.0, Unlicense; `r-efi` taken under MIT OR Apache-2.0) | Checked by `cargo deny` |
| [`unicorn-engine`](https://github.com/unicorn-engine/unicorn) 2.1 | `verify/oracle`, `verify/armor-exec`, `verify/difffuzz` behind the opt-in `unicorn` feature | GPL-2.0 | An independent x86 emulator used as a differential oracle. Not in the default dependency graph: `cargo build` and `cargo test` never fetch or link it. Enable with `--features unicorn` |
| [FEX-Emu](https://github.com/FEX-Emu/FEX) `unittests/ASM`, `unittests/32Bit_ASM` | `verify/fex-asm` | MIT | Test corpus, not vendored: CI shallow-clones it; locally set `FEX_UNITTESTS_DIR` |
| QEMU 10 user mode | `verify/oracle/qemu.Dockerfile` | GPL-2.0 | Runs in a separate container as a tie-breaker oracle; not linked or distributed |
| Rosetta 2 | `verify/oracle` `rosetta` executor | Apple | macOS's x86-64 translator runs the reference helper; nothing of it is included |
| [llvm-mingw](https://github.com/mstorsjo/llvm-mingw) | `verify/wine/build.sh` | Apache-2.0 WITH LLVM-exception and others | Builds the Windows test programs; not vendored |

## Studied, not copied

ARMOR is a clean-room implementation. Its design cites FEX-Emu, Wine, Box64 and published research by file and line where relevant (for example [docs/runtime.md](docs/runtime.md)); no code from those projects is included. See [CONTRIBUTING.md](CONTRIBUTING.md) for the rule contributors follow.
