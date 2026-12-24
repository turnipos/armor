## What and why

<!-- One topic per PR. What changes, and the behaviour or measurement that motivates it. -->

## How it was tested

<!-- Commands you ran and on what hardware, e.g. tools/gate.sh on macOS arm64; difffuzz --set sse-int --n 100000; verify/wine run-all.sh armor. -->

## Checklist

- [ ] `tools/gate.sh` passes (or the parts this host can run; say which were skipped)
- [ ] New `unsafe` blocks have `// SAFETY:` comments
- [ ] Only `armor-core::policy` changes memory-ordering classes; relaxations carry provenance
- [ ] No oracle, mask or expected-failure list was weakened to make a test pass
- [ ] No code copied from FEX-Emu, Box64, Wine, QEMU or other projects (see CONTRIBUTING.md)
- [ ] Docs updated in the same PR (docs/, README tables, CHANGELOG.md)
- [ ] Speed claims state the hardware and how they were measured
- [ ] I agree to the contribution and relicensing terms in CONTRIBUTING.md
