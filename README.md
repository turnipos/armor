<p align="center"><img src="assets/armor-icon.svg" width="72" alt="ARMOR" /></p>

<h1 align="center">ARMOR</h1>

<p align="center">
  <strong>x86-64 &amp; i386 → AArch64 binary translator in Rust.</strong><br />
  Standalone Wine ARM64EC / WoW64 DLLs &amp; Linux ELF runner.
</p>

<p align="center">
  <img alt="Rust 1.99.1" src="https://img.shields.io/badge/Rust-1.99.1-b7410e?style=flat-square&logo=rust&logoColor=white" />
  <a href="LICENSE"><img alt="License GPL-3.0-only" src="https://img.shields.io/badge/License-GPL--3.0--only-blue?style=flat-square" /></a>
  <a href="https://github.com/turnipos/armor/actions/workflows/ci.yml"><img alt="CI" src="https://github.com/turnipos/armor/actions/workflows/ci.yml/badge.svg?branch=main" /></a>
  <img alt="FEX Corpus 2,404 pass" src="https://img.shields.io/badge/FEX_.asm-2%2C404_pass-2da44e?style=flat-square" />
  <img alt="Rosetta 4,500/4,500" src="https://img.shields.io/badge/Rosetta-4%2C500%2F4%2C500-2da44e?style=flat-square" />
  <img alt="Warm cache 16.9x" src="https://img.shields.io/badge/warm_cache-16.9%C3%97-0969da?style=flat-square" />
</p>

<p align="center">
  <a href="https://turnipos.com"><img src="assets/turnipos-icon.svg" width="52" alt="TurnipOS" /></a>
</p>

<h3 align="center">Tested with <a href="https://turnipos.com">TurnipOS</a></h3>

<p align="center">
  <sub>Controller-first gaming OS for ARM handhelds · 48+ verified Steam games · <a href="https://turnipos.com">turnipos.com →</a></sub>
</p>

<table align="center">
  <tr>
    <td align="center" width="210">
      <img src="https://shared.fastly.steamstatic.com/store_item_assets/steam/apps/413150/library_600x900.jpg" width="76" alt="Stardew Valley" /><br />
      <strong>Stardew Valley</strong><br />
      <img alt="60 FPS · 2.09W" src="https://img.shields.io/badge/60_FPS-2.09W-2da44e?style=flat-square" /><br />
      <img alt="−48% power · +5.3h" src="https://img.shields.io/badge/%E2%88%9248%25_W-%2B5.3h-0969da?style=flat-square" />
    </td>
    <td align="center" width="210">
      <img src="https://shared.fastly.steamstatic.com/store_item_assets/steam/apps/202970/library_600x900.jpg" width="76" alt="Black Ops II Zombies" /><br />
      <strong>Black Ops II Zombies</strong><br />
      <img alt="60 FPS · 4.9W · 71°C" src="https://img.shields.io/badge/60_FPS-4.9W_%C2%B7_71%C2%B0C-2da44e?style=flat-square" /><br />
      <img alt="−46% power · 25°C cooler" src="https://img.shields.io/badge/%E2%88%9246%25_W-25%C2%B0C_cooler-0969da?style=flat-square" />
    </td>
    <td align="center" width="210">
      <img src="https://shared.fastly.steamstatic.com/store_item_assets/steam/apps/489830/library_600x900.jpg" width="76" alt="Skyrim SE" /><br />
      <strong>Skyrim SE</strong><br />
      <img alt="60 FPS · 6.9W · 77°C" src="https://img.shields.io/badge/60_FPS-6.9W_%C2%B7_77%C2%B0C-2da44e?style=flat-square" /><br />
      <img alt="−28% power · 18°C cooler" src="https://img.shields.io/badge/%E2%88%9228%25_W-18%C2%B0C_cooler-0969da?style=flat-square" />
    </td>
  </tr>
</table>

<p align="center">
  <sub>Full-stack on the same 8 GB Retroid Pocket 6 (720p, 60 FPS cap, Smart fan): <strong>TurnipOS + ARMOR</strong> vs. stock Android + DroidDeck 0.7.11 · <a href="https://turnipos.com/games">All games →</a></sub>
</p>

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/rp6-power-dark.svg" />
    <img src="assets/rp6-power-light.svg" width="100%" alt="RP6 power and thermal comparison: Stardew -48%, BO2 Zombies -46% and 25 C cooler, Skyrim SE -28% and 18 C cooler." />
  </picture>
</p>

## Translator benchmarks

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/benchmarks-dark.svg" />
    <img src="assets/benchmarks-light.svg" width="100%" alt="ARMOR vs FEX checked-page SMC, Linux compute vs native arm64 and QEMU, and .armorcache compile times." />
  </picture>
</p>

<p align="center">
  <img alt="SMC −24% vs FEX" src="https://img.shields.io/badge/SMC_(1_region)-%E2%88%9224%25_vs_FEX-2da44e?style=flat-square" />
  <img alt="Compute 97% native" src="https://img.shields.io/badge/compute-97%25_native_%C2%B7_4.8%C3%97_QEMU-0969da?style=flat-square" />
  <img alt="Warm compile 16 ms" src="https://img.shields.io/badge/20k_fns_warm-16_ms-0969da?style=flat-square" />
  <img alt="Zero FEX fallback" src="https://img.shields.io/badge/Wine_DLLs-standalone_%C2%B7_no__std-57606a?style=flat-square" />
</p>

<p align="center">
  <sub>Single-region SMC: 0.32 vs. 0.42 ns/pass (two-region: 0.57 vs. 0.50); passes cross-thread SMC checks missed by tested FEX. <a href="docs/BENCHMARKS.md">Methods &amp; limits</a> · <a href="docs/MATCHED-BENCHMARKS.md">Matched game protocol</a></sub>
</p>

### Recent handheld benchmarks (Retroid Pocket 6, 8 GB)

Measured on the same 8 GB RP6 (Snapdragon 8 Gen 2, 720p, Balanced, Smart fan, battery-fed, no mirror). Capped 60 FPS games holding 59–61 are shown as `60 FPS`.

| Game | Arch / API | ARMOR result | Comparison |
|---|---|---|---|
| **Terraria** (`v0.3.3`, 1080p) | x86-32 · Mono/XNA | **55.7 FPS** · **24.0 1% low** (Balanced 60) | **+2–4 FPS, +9–14 1% low** vs. `v0.3.2` (`51.5–53.7 FPS` / `9.7–14.9` 1% low) and **+69.3% FPS** vs. `v0.3.1` (`32.9 FPS`) on the same scene |
| **Black Ops II Zombies** (`v0.3.3`) | x86-32 · DX11 | **119.93 comp FPS** (`118.5 SF`) · **54.9 1% low** · 8.88 W · 90.0 °C · **381K dispatches/s** (Perf uncapped) | **4.5× fewer dispatches/s** (`1.7M → 381K/s`), **+4.93 comp FPS** (`115.0 → 119.93`), `p7` load `99% → 15%` vs. `v0.3.2`; matches/beats same-build FEX (`119.89 comp FPS` / `8.95 W`, `294%` vs. `348%` CPU) |
| **Skyrim SE** (`v0.3.2`) | x64 · DX11 | **59.9 FPS** · 42.6 1% low · 17 ms p99 · 6.65 W · 67.7 °C · 2,463 MB · 0 stalls | **−2.4 °C, −70 MB** vs. `v0.3.1` (`70.1 °C · 2,533 MB`) and **−9 ms p99, −7.6 °C, −418 MB** vs. `v0.3.0` (Snapdragon 8 Gen 2, 8 GB) |
| **Stardew Valley** (`v0.3.1`, 1080p) | x64 · .NET 6 | **56.5 FPS** · 8 stalls · 2.16 W · 2,535 MB | **−3 stalls, −0.12 W, −67 MB** vs. `v0.3.0` (paired Snapdragon 8 Gen 2, 8 GB) |
| **Muck** | x64 · Unity DX11 | **36 FPS** · 6.81 W | **−7.3% power** at identical FPS vs. same-build FEX (`7.35 W`) |
| **Fallout 3 GOTY** | x86-32 · DX9 | **60 FPS** · 53.3 1% low · 49 °C · 1.89 W | **+18% 1% low, −3.6 °C** vs. same-build FEX (`45.2` · `52 °C`) |
| **Tails Noir** | x64 · UE4 DX11 | **60 FPS** · 0 stalls · 1,448 MB RAM · 289 warm compiles | **−92.5% warm compiles, 4.6× lower max compile hitch, −23.6% hot code** vs. `v0.2.0` (`4737b95`) |
| **Hero's Hour** | x86-32 · CPU-bound | **106.2 FPS** · 41.1 1% low · 17 ms p99 | **+3.6% FPS, +2.9 1% low, −35% p99** (`26 → 17 ms`) vs. `v0.2.0` (`4737b95`) |
| **LEGO Star Wars III** (`v0.3.3`) | x86-32 · DX9 | **100.2 comp FPS** (`100.8 SF`) · **51.3 1% low** · 8.50 W · **89.6 °C** (Perf uncapped) | **+3.8% comp FPS, +1.7 1% low, −3.9 °C** vs. `v0.3.2` (`96.5 comp` / `49.6` 1% / `93.5 °C`) at matched clocks |
| **Aperture Desk Job** | x64 · Source 2 DX11 | **55 FPS** · 6.92 W · 73 °C | **+6 FPS, −0.58 W, −8.3 °C** vs. prior ARMOR |
| **DOGWALK** (`.armorcache`) | x64 · Godot Vulkan | **5.2 s warm start** · 98.7% cached | **5.4× faster warm start** (`28.2 s → 5.2 s`), −99.9% warm compiles |

<sub>Full tables, cold/warm cache counts, and methodology: <a href="docs/BENCHMARKS.md#handheld-hardware-benchmarks-retroid-pocket-6-8-gb">docs/BENCHMARKS.md</a></sub>

## Architecture

```text
ARM64EC · WoW64 · Linux  →  armor-runtime (no_std)  →  armor-core (no_std)  →  AArch64
```

| Crate | Role | Target / Verification |
|---|---|---|
| [`armor-core`](crates/armor-core) | Decode, SSA IR, TSO policy, ARM64 lowering | SSE–SSE4.2, AVX/AVX2, FMA3, BMI1/2 · **2,404** FEX `.asm` tests |
| [`armor-pdata`](crates/armor-pdata) | `.pdata` stack-escape analysis | **4,500 / 4,500** Rosetta 2 `difffuzz` smoke |
| [`armor-runtime`](crates/armor-runtime) | Code cache, SMC, exact faults, `.armorcache` | TSO litmus soak + negative controls |
| [`armor-arm64ec`](crates/armor-arm64ec) | Standalone Wine ARM64EC DLL (`ntdll.dll` only) | Reproducible builds · 30-program [Wine suite](verify/wine/README.md) |
| [`armor-wow64`](crates/armor-wow64) | Standalone Wine WoW64 32-bit DLL (`ntdll` + `wow64`) | Reproducible builds · Wine i686 suite |
| [`armor-linux`](crates/armor-linux) | Static-PIE x86-64 / i386 ELF runner | 48-bit VA (x64) / 39-bit (i386) · Linux ELF smoke |

<sub>Limits: 4 KiB pages, x87 as `f64`, no AVX-512, no kernel anti-cheat. Deep dives: <a href="docs/ARCHITECTURE.md">Architecture</a> · <a href="docs/runtime.md">Runtime</a> · <a href="docs/TESTING.md">Testing</a> · <a href="docs/linux-elf.md">Linux ELF</a></sub>

## Quick start

```sh
# Standalone Wine DLLs (zero FEX fallback)
tools/build-armor-dll.sh --standalone
crates/armor-wow64/build.sh --standalone

# Static-PIE Linux ELF runner
crates/armor-linux/build.sh /tmp/armor-linux
/tmp/armor-linux --rootfs /path/to/x86-64-rootfs /bin/echo hello
```

<details>
<summary>Run a Windows x64/x86 binary in a clean ARM64EC Wine prefix</summary>

```sh
(
  set -e
  WINEPREFIX=$(mktemp -d)
  export WINEPREFIX
  wine wineboot -u
  cp crates/armor-arm64ec/out/libarm64ecarmor.dll crates/armor-wow64/out/standalone/libwow64armor.dll \
     "$WINEPREFIX/drive_c/windows/system32/"
  wine reg add 'HKLM\Software\Microsoft\Wow64\amd64' /ve /t REG_SZ /d libarm64ecarmor.dll /f /reg:64
  wine reg add 'HKLM\Software\Microsoft\Wow64\x86'   /ve /t REG_SZ /d libwow64armor.dll   /f /reg:64
  ARMOR_SHIM_QUIET=0 ARMOR_WOW64_QUIET=0 ARMOR_STATS=1 wine /path/to/program.exe
)
```

See [docs/ENVIRONMENT.md](docs/ENVIRONMENT.md#diagnostics) and [verify/wine](verify/wine/README.md#setup).

</details>

---

<sub>Licensed under the <a href="LICENSE">GNU General Public License v3.0 (GPL-3.0-only)</a> · Commercial &amp; non-GPL licensing inquiries: <code>ignacio@post.com</code> · <a href="CONTRIBUTING.md">Contributing</a> · <a href="SECURITY.md">Security</a> · <a href="THIRD_PARTY.md">Third party</a> · <a href="CHANGELOG.md">Changelog</a></sub>
