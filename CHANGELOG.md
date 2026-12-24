# Changelog

All notable changes to this project are documented here. The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/); versions follow [Semantic Versioning](https://semver.org/).

## [0.2.0] - 2026-12-23

### Licensing

- Relicensed ARMOR from the Personal-Use License to **GNU General Public License v3.0 (`GPL-3.0-only`)** (commercial / non-GPL licensing available via `ignacio@post.com`).

### Performance & Codegen (`armor-core`, `armor-runtime`)

- Enabled PE `/volatileMetadata` (`ARMOR_VMETA=1`) by default under `Proven` policy, added `ARMOR_TSO=game` preset, and added sound `MOVNT*`, bounded `.rdata` LUT, and immutable TEB header provenance proofs.
- Added dynamic single-thread TSO bypass (`ARMOR_ST_TSO`, `armor-linux` only) and host hardware TSO support (`ARMOR_HW_TSO`).
- Improved inner-loop optimization and non-AFP (`!afp`) ARM64 lowering; reduced 32-bit WoW64 compile spikes (`compile_max_ms` down 4.3× in LEGO SW III; BO2 Zombies +23.4 1% low, −7.5 °C).
- Fixed `.armorcache` checkpoint draining (`ckpt_deferred=0`): DOGWALK cache completeness rose from 12.8% to 98.7%, cutting warm compiles by 99.9% and warm launch time 5.4× (28.2 s → 5.2 s).

### Compatibility & Bug Fixes (`armor-arm64ec`, `armor-wow64`, `armor-linux`)

- Replaced floored power-of-two `EcCodeBitMap` shift with exact `EC_BITMAP_VA_LIMIT` bounds checking so native ARM64EC DLLs at high 48-bit VAs are never misdecoded as x86-64.
- Fixed AArch64 SP-alignment fault on `ExitToX64` return-address-stack push (`SP = 8 mod 16`).
- Fixed Denuvo/protected-binary execution issues (`0xC000001D` in Jurassic World Evolution 2) and overlay hook glue stability (Far Cry 4).
- Added `mmap::PROT_NONE` ABI support in `armor-linux`.

## [0.1.0] - 2026-12-15

First public release.

### Translator (`armor-core`)

- x86-64 and i386 user-mode translation to AArch64: integer, SSE through SSE4.2, AVX, AVX2, FMA3, F16C, BMI1/2, AES-NI, PCLMULQDQ, SHA-NI (when the host has the ARMv8 crypto extensions), MMX, x87 (64-bit `f64` model), string instructions, `lock`ed atomics including `cmpxchg16b`.
- Typed SSA IR with lazy flags, Tier 0.5 optimisation (DCE, folding, GVN/CSE, TSO-safe store-to-load forwarding), multi-block regions with in-region loops, hot/cold code split.
- Memory-ordering policy with per-access provenance: `Strict`, or `Proven` (relax only with a proof: fresh stack, read-only image data, `.pdata` frame proofs, PE `/volatileMetadata`).
- Hardware floor ARMv8.4 (LSE, LSE2, LRCPC, LRCPC2, FlagM); uses FlagM2, AFP and crypto when present.

### Runtime (`armor-runtime`, `armor-pdata`)

- `no_std` code cache with lock-free lookup, linking, inline caches, return-address stack, epoch-based flushes.
- Self-modifying code: write-protected pages, byte-verified Checked pages with inline checks, patch stores finished in the fault handler, cross-process and I/O notifications.
- Exact guest state at every faulting memory access (per-access recovery stubs) for SEH, VEH, `GetThreadContext` and suspend.
- `.armorcache` persistent per-module disk cache with append-only checkpoints, tombstones and byte-verified records for writable code.
- Whole-function `.pdata` stack-escape analysis (x64) and anchor-verified function discovery for PE32.

### Frontends

- `libarm64ecarmor.dll`: Wine ARM64EC emulator, `ntdll.dll`-only, no CRT, reproducible.
- `libwow64armor.dll`: Wine WoW64 CPU for 32-bit x86 programs, reproducible, FEX-free standalone build.
- `armor-linux`: static-PIE x86-64/i386 Linux user-mode runner with RootFS overlay, signals, seccomp, `ptrace`, vDSO and an ELF disk cache.

### Verification

- Differential fuzzer against Rosetta 2 and QEMU 10 with automatic reduction and an errata adjudicator; TSO litmus suite with negative controls; FEX-Emu `.asm` corpus runner; 30 Wine test programs; `armor-linux` Docker smoke suite; code-size and compile-output golden gates; GitHub Actions CI.
