# AGENTS.md

ARMOR translates x86-64 and i386 user-mode code to AArch64 at run time, in Rust. One `no_std` core and runtime serve three frontends: Wine ARM64EC, Wine WoW64 and a Linux ELF runner. Design: [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md); contributor rules: [CONTRIBUTING.md](CONTRIBUTING.md).

## Commands

Run on an AArch64 host (macOS arm64 or Linux arm64) with the toolchain from `rust-toolchain.toml`.

```sh
tools/gate.sh                     # before every push: cfg lint, fmt, clippy -D warnings, all tests, FEX corpus, difffuzz smoke, DLL checks
cargo test --workspace            # all workspace tests
cargo test -p armor-core          # one crate
cargo test --manifest-path crates/armor-arm64ec/pure/Cargo.toml --target-dir target   # ARM64EC host-independent logic
cargo run --release -q -p difffuzz -- smoke --strict   # vs Rosetta 2, macOS arm64 only
cargo test -p armor-codegen       # code-size budget
tools/gate-full.sh --skip-gate --require-docker        # armor-linux Docker smoke
```

`tools/gate.sh` skips what the host can't run and prints `gate: skipped …`. Say which parts were skipped. More suites: [docs/TESTING.md](docs/TESTING.md).

## Code rules

- **`no_std`:** `armor-core`, `armor-pdata` and `armor-runtime` are `no_std` + `alloc` and never call the OS. The runtime reaches the OS only through the `Host` trait. The Wine DLLs are `no_std`, link no CRT, and import only `ntdll.dll` (plus `wow64.dll` for WoW64), with no `__chkstk`. `armor-linux` and `verify/*` may use `std`. `tools/check-arm64ec-cfg.py` rejects host `cfg(...)` checks in `no_std` and ARM64EC code.
- **Layering:** dependencies point one way: frontends → runtime → core. Frontends hold no translation logic.
- **`unsafe`:** every `unsafe` block has a `// SAFETY:` comment saying why it is sound (`undocumented_unsafe_blocks = "deny"`, `unsafe_op_in_unsafe_fn = "deny"`). Keep `unsafe` in small modules at the edges.
- **Memory ordering:** only `armor-core::policy` changes an access's ordering class, and every relaxation records its provenance. Lowering never decides policy.
- **ntdll imports** in `armor-arm64ec` go through the `ntdll!` macro in `src/lib.rs`, never a new `#[link(name = "ntdll")]`.
- **ISA scope:** x86-64 and i386 user mode only. x87 uses a 64-bit `f64` model, not 80-bit. There is no AVX-512. x86 behaviour comes from the Intel SDM and AMD APM, checked against oracles in `verify/`.
- **Clean room:** never copy code, tables or comments from FEX-Emu, Box64, Wine, QEMU, Rosetta or Windows. Cite what you studied by project, file and line.

## Testing rules

- Tests run translated code and compare machine state. Don't compare stored instruction listings.
- Every fix ships with a regression test. For ISA bugs, add the reduced `difffuzz` case as a unit test in `verify/armor-exec` or `verify/difffuzz/tests`.
- Never weaken an oracle, a compare mask or an expected-failure list (`verify/fex-asm/xfail.txt`) to make a test pass.
- `verify/codegen/budget.txt` may only go down.
- Performance claims include the command, the hardware, and before and after numbers.

## Performance experiments

Before setting up or shipping any performance experiment or optimization:

1. **Check prior history first:** search git log, `CHANGELOG.md`, `docs/BENCHMARKS.md`, and `docs/ARCHITECTURE.md` to verify whether a similar approach was already tried, reverted, or known to regress L1i/1%-lows/compile time.
2. **Study competitors (clean-room):** check how FEX-Emu, Box64, QEMU, Rosetta 2, or Prism solve the same problem — read their docs, design notes, and behavior (cite by project, file, and line; never copy code, tables, or comments) — and run paired head-to-head measurements against pinned FEX (`docs/MATCHED-BENCHMARKS.md`) on the same hardware and settings.
3. **Gate experimental knobs cleanly:** put risky or L1i-sensitive experiments behind an opt-in `ARMOR_*` knob (`crates/armor-runtime/src/knobs.rs`, documented in `docs/ENVIRONMENT.md`) with clear hypothesis and revert criteria.
4. **Run the full multi-archetype suite (never judge from one game or one CPU):**
   - **Correctness & micro:** `tools/gate.sh --require-all`, `difffuzz smoke --strict`, `armor-litmus` soak (for TSO/stack/SMC/cache changes), `armor-codegen`, `armor-compile-bench`, `verify/wine` (ARM64EC + WoW64), and `armor-linux` Docker smoke.
   - **Diverse real workloads (paired AB/BA, cold + warm, FPS, 1% low, p99, watts, RAM, TTFF):** cover both **64-bit (`ARM64EC`)** and **32-bit (`WoW64`)** plus **Linux ELF**, across distinct engines (**native C++**, **Unity/Mono**, **.NET/CoreCLR**, **Unreal Engine 4/5**, **Source / legacy x87**), graphics APIs (**DX9**, **DX11**, **DX12**, **OpenGL**, **Vulkan**), and **DRM / anti-cheat / SMC** titles on target ARM64 hardware (including 64 KiB L1i `!afp` cores, not only Apple Silicon).
   - **Record the outcome:** update `README.md`, `docs/BENCHMARKS.md`, `docs/ENVIRONMENT.md`, and `CHANGELOG.md` for wins, or document why a rejected/reverted experiment failed.

## Ask first

- Adding or upgrading a dependency, or anything `cargo deny check licenses` would flag (no copyleft in the default build).
- Changing `LICENSE`, `THIRD_PARTY.md`, CI workflows or the gate scripts.
- Changing `CpuState` offsets, the private JIT ABI, the `.armorcache` format (`FORMAT_VERSION`) or exported DLL symbols.
- Changing the `Strict`/`Proven` policy defaults, or adding a relaxation.
- Raising the code-size budget, or adding an expected failure.

## Commits

Subject: `[TYPE] Imperative outcome`, under 72 characters, where TYPE is one of `BUG`, `FEATURE`, `PERF`, `REFACTOR`, `CLEAN`, `DOCS`, `TEST` or `CI`. Keep history linear and update `README.md`, `docs/BENCHMARKS.md`, `docs/ENVIRONMENT.md` and `CHANGELOG.md` in the same PR whenever benchmarks, performance, env knobs or verified results change.

Bugs and compatibility reports: GitHub issues.
