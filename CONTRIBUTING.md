# Contributing to ARMOR

Thanks for helping. Bug reports with a reproducer are as valuable as code.

## Clean-room rule

ARMOR is a clean-room implementation. Do not copy code, tables or comments from FEX-Emu, Box64, Wine, QEMU, Rosetta, Windows or any other translator or OS, even where the license would allow it. Read them to understand behaviour, then write your own; cite what you studied by project, file and line in the PR description or the relevant doc (as [docs/runtime.md](docs/runtime.md) does). The vendored mingw-w64 file in [THIRD_PARTY.md](THIRD_PARTY.md) is the only exception.

x86 behaviour comes from the Intel SDM and AMD APM, checked against hardware-backed oracles (`verify/`), never from another emulator's source.

## Before you open a pull request

```sh
tools/gate.sh            # fmt, clippy -D warnings, cfg lint, all tests, FEX corpus, difffuzz smoke, DLL checks
```

`tools/gate.sh` skips parts the host can't run (the FEX corpus without `FEX_UNITTESTS_DIR`, `difffuzz` off macOS arm64, the DLLs without the Windows targets) and says so. CI runs the rest on Linux arm64 and macOS arm64.

| Change | Also run |
|---|---|
| Translation of an instruction | `cargo run --release -p difffuzz -- run --a rosetta --b armor --set <set> --n 100000` (macOS arm64), the FEX corpus (`verify/fex-asm/run.sh`) |
| Memory ordering or policy | `cargo run --release -p armor-litmus -- 1000000 armor` and `armor-proven` |
| Runtime, SMC, faults | `verify/wine` (`./run-all.sh armor`) when you can; `tools/gate-full.sh` for `armor-linux` |
| Code size | `cargo test -p armor-codegen`; lower `verify/codegen/budget.txt` and add a history line when it drops |

## Rules the gate enforces

- **`unsafe`**: every `unsafe` block carries a `// SAFETY:` comment saying why it is sound (`clippy::undocumented_unsafe_blocks = "deny"`); `unsafe_op_in_unsafe_fn = "deny"`. Keep `unsafe` in small modules at the edges.
- **Layering**: `armor-core` and `armor-pdata` never call the OS; `armor-runtime` reaches the OS only through the `Host` trait; frontends hold no translation logic ([docs/ARCHITECTURE.md](docs/ARCHITECTURE.md#crates)).
- **Memory ordering**: only `armor-core::policy` changes an access's ordering class, and every relaxation records its provenance. Lowering never decides policy.
- **Oracles**: never weaken an oracle, a mask or an expected-failure list to make a test pass. A new expected failure needs a written reason that names the reference behaviour.
- **No new copyleft dependencies** in the default graph (`cargo deny check licenses`).

## Reducing an ISA bug

1. Reproduce with `difffuzz`: `cargo run --release -p difffuzz -- run --a rosetta --b armor --set <set> --seed <s> --n <n> --out /tmp/fuzz`. Disagreements are reduced automatically to the fewest instructions that still differ and written as JSON.
2. Replay one: `cargo run --release -p difffuzz -- replay /tmp/fuzz/disagreements/<category>/<file>.json`.
3. If Rosetta 2 is suspected wrong, check the SDM and run the case on QEMU (`--b qemu`); [docs/TESTING.md](docs/TESTING.md) lists the known Rosetta errata.
4. Add the reduced case as a unit test in `verify/armor-exec` (or `verify/difffuzz/tests`) next to the fix.

Without macOS: write the instruction bytes into an issue with the ISA bug template, or add a NASM test in FEX-Emu's `.asm` format and run `verify/fex-asm/run.sh`.

## Commits and pull requests

- Fork the repository, create a feature branch off `main`, and open a pull request.
- Keep diffs minimal and focused on one topic; include regression tests and docs in the same PR.
- Keep history linear (rebase onto `main`, no merge commits).
- Commit subjects: `[TYPE] Imperative outcome` under 72 characters, e.g. `[BUG] Keep AF across VEH resume` (`BUG`, `FEATURE`, `PERF`, `REFACTOR`, `CLEAN`, `DOCS`, `TEST`, `CI`).
- Understand and test every change you submit; run `tools/gate.sh` locally before requesting review.
- Performance PRs must include concrete before/after measurements, the command run, and the hardware.

By submitting a contribution to this repository, you confirm that you have the right to contribute it and grant Ignacio a perpetual, worldwide, non-exclusive, irrevocable, royalty-free license to use, reproduce, modify, distribute, sublicense, and relicense your contribution as part of ARMOR under both [LICENSE](LICENSE) and any separate distribution or commercial license.
