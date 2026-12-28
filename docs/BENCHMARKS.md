# Benchmarks

These are historical project measurements, not release scores. They do not include raw samples, spread or hashes of the timed DLLs. The commands below run the fixtures; they cannot recreate an unidentified build. None measures game FPS.

## Self-modifying code: Checked pages

**Wine in an arm64 Linux VM on Apple M4.** [`checked_loop`](../verify/wine/src/checked_loop.c#L31-L62) rewrites a loop count before each call. The split variant adds a forward branch. The time includes the rewrite and sum check, divided by total inner-loop passes. The fixture attempts 40 warmup calls (return value ignored), then checks sums over 200 timed calls.

| Loop, ns/pass (lower is better) | ARMOR inline (default) | FEX build tested | ARMOR dispatcher |
|---|---:|---:|---:|
| One region (`self`) | **0.32** | 0.42 | 31.4 |
| Two regions (`split`) | 0.57 | **0.50** | 30.3 |

Compared with the tested FEX build, ARMOR inline took about **24% less time** on one region and **14% more** on two. Both improved over ARMOR with `ARMOR_CHECKED_INLINE=0` (dispatcher). The [CI revision of FEX](../.github/workflows/ci.yml) identifies assembly tests, not the Wine DLL.

**Correctness is separate.** In the same program, [cross-thread checks](../verify/wine/src/checked_loop.c#L68-L109) reported both rewrites seen with ARMOR inline and both missed with the dispatcher and the tested FEX build. The inline elapsed times (21–23 ms and 24–31 ms) include a deliberate 20 ms sleep. They are not patch latency. The timed rows above describe subcases; a missed rewrite fails the program.

**Spin stress test.** [`hooked_ntdll`](../verify/wine/src/hooked_ntdll.c#L70-L140) reported 10,397 runs for ARMOR inline, 475 for its dispatcher and 7,633 for the tested FEX build. **21.9× compares ARMOR with itself** (10,397 / 475); the count ratio to FEX is 1.36×. The original report does not say whether it used the main counter or a sum. The fixture logs separate 6.5 s and 2.5 s counters, varies loop length, sleeps periodically, requests ARMOR sampling and accepts 10 of 19 hooks by default. Treat these as stress-test counts, not a throughput ranking.

After [building standalone DLLs](../README.md#wine) and preparing the [Wine environment](../verify/wine/README.md#setup) with both FEX DLLs available:

```sh
export DLLDIR="$PWD/crates/armor-arm64ec/out"
export WOW64_DLLDIR="$PWD/crates/armor-wow64/out/standalone"
cd verify/wine
./run.sh up && ./run.sh init && ./build.sh checked_loop hooked_ntdll
./run-all.sh "fex armor" checked_loop hooked_ntdll

# Separate ARMOR dispatcher controls. Check each exit status and RESULT.
./run.sh sel armor && ./run.sh wine ARMOR_SHIM=armor ARMOR_CHECKED_INLINE=0 -- /w/checked_loop.exe
./run.sh sel armor && ./run.sh wine ARMOR_SHIM=armor ARMOR_CHECKED_INLINE=0 -- /w/hooked_ntdll.exe
```

For new comparisons, follow the [matched ARM64 protocol](MATCHED-BENCHMARKS.md). Pin the hardware, VM, Wine build, patches, DLL and guest hashes, effective options (including inherited [`FEX_*` settings](ENVIRONMENT.md)) and cache state. Verify the engine for each process. Interleave repeated trials and publish raw logs, spread, failures and skips. Exclude incomplete or incorrect runs from performance scores.

**macOS arm64 development runner, Apple M4.** [`checked_loop_bench`](../verify/armor-exec/tests/checked_loop.rs#L240-L273) compares ARMOR paths without Wine (best of five). Dispatcher → inline: 20.90 → 0.36 ns/pass for one region, 21.02 → 0.60 for two.

```sh
cargo test --release -p armor-exec --test checked_loop -- --ignored --nocapture
```

## Linux frontend (`armor-linux`)

Arm64 Linux container on Apple M4, 48-bit virtual addresses. ARMOR and QEMU used the same x86-64 binary; the native column is a separate arm64 build of [`t6_bench.c`](../crates/armor-linux/guest/t6_bench.c). No Linux FEX time was recorded.

| Sum of integer hash, float dot product and vector loop times | ARMOR | Native arm64 | qemu-x86_64 |
|---|---:|---:|---:|
| `t6_bench` | 0.143 s | **0.139 s** | 0.692 s |
| `ARMOR_TSO=strict` | 0.148 s | | |

The original report notes matching printed checksums. The float result prints only three decimal places. The [Docker smoke script](../crates/armor-linux/tools/docker-smoke.sh) runs ARMOR and QEMU. To include the native and strict controls, run from the repository root in the same arm64 Linux environment with `armor-linux` built and both compilers installed:

```sh
src=crates/armor-linux/guest/t6_bench.c
x86_64-linux-gnu-gcc -O2 -static -no-pie -o /tmp/t6-x64 "$src"
cc -O2 -o /tmp/t6-native "$src"
/tmp/armor-linux /tmp/t6-x64
ARMOR_TSO=strict /tmp/armor-linux /tmp/t6-x64
qemu-x86_64 /tmp/t6-x64
/tmp/t6-native
```

## `.armorcache` verified records

[`verified_record_cost_bench`](../verify/armor-exec/src/diskcache_tests.rs#L1454-L1496), macOS arm64, Apple M4, release: one call to each of 20,000 synthetic functions in a writable executable module. The benchmark asserts completion and reports compile time separately from run, load and save times.

| Launch | Compile ms | Translations | Hits | Misses | Load ms |
|---|---:|---:|---:|---:|---:|
| Cold (`v0.2.0` → `d081895`) | 280 → **270** | 20,000 | 0 | 0 | 0.0 |
| Warm (`v0.2.0` → `d081895`) | 20 → **16** | 0 | 20,000 | 0 | **1.6** |
| Every function changed (`d081895`) | **265** | 20,000 | 0 | **64** *(fail-fast)* | 1.5 |

The **16.9×** ratio compares cold to warm **compile time** (`270 / 16` ms on Apple M4, `d081895`; historical `0.1.0` was `339 / 29` ms = `11.7×`), not total startup time. `LAZY_FAIL_FAST_STREAK = 64` retires mismatched verified caches after 64 consecutive misses (0 hits), making all-changed relaunches slightly faster than cold (`265 ms` vs. `270 ms`). File size is `7,441 KiB` (~381 B/record). Mid-run `checkpoint_cost_bench` (`64 MiB` + 64 new regions): `32.5 ms` full merge vs. **`0.10 ms`** append (**341×** faster).

```sh
cargo test --release -p armor-exec verified_record_cost_bench -- --ignored --nocapture
```

The separate [Wine cache fixture](../verify/wine/src/rwx_armorcache.c) uses 3,000 functions and four child processes sharing one cache directory. The report lists 3,103 cold translations versus zero translations and 3,000 hits warm, with child time falling from 35 to 17 ms (`./run-all.sh armor rwx_armorcache` in `verify/wine`).

## Compile throughput (`armor-compile-bench`)

Historical Apple M4 Pro release results, best thread CPU time per input. **Base** predates the compile-speed work; its revision and command were not recorded here. **Scratch** reuses per-thread buffers. The ratios describe that historical comparison, not a speedup reproducible by toggling buffer reuse today.

| Mix | Inputs | Hot B/compile | Scratch ns/compile (`44e58b8` → `6847eb7`) | Delta | Scratch allocs/compile |
|---|---:|---:|---:|---:|---:|
| `tiny_jit` (1–4 instructions) | 535 | 104 → **101** | 8,202 → **7,698** | **−6.1%** | 7.1 → **4.8** (−32%) |
| `medium_branch` (10–40, branches, calls, memory) | 1,538 | 453 → **438** | 34,943 → **33,244** | **−4.9%** | 23.3 → **8.7** (−63%) |
| `inner_loop` (self-loops) | 309 | 311 → **299** | 23,215 → **21,071** | **−9.2%** | 56.9 → **14.9** (−74%) |
| `avx_fp` (SSE/AVX2/FMA/x87) | 1,088 | 260 → **251** | 21,431 → **19,045** | **−11.1%** | 29.9 → **9.5** (−68%) |

Matched quiescent Apple M4 release comparison (`cargo run --release -p armor-compile-bench -- --rounds 5`, `v0.2.0` `44e58b8` vs. `6847eb7`). On the 12-workload `tb_bench` suite (`TB_FEATURES=baseline TB_RELAX=ro`, Cortex-X3 `!afp`, `TB_N=1 TB_REPS=3`), the same commits shrank total hot-stream bytes by **−10.4% (i386: 286,124 → 256,384 B)** and **−9.2% (x86-64: 201,508 → 183,044 B)**, cut `virt` warm time **−11.7% (i386, 0.3633 → 0.3208 s)** and **−4.9% (x86-64, 0.3148 → 0.2995 s)**, cut `interp` i386 warm time **−5.0% (0.7344 → 0.6976 s)**, and lowered realistic-block `verify/codegen/budget.txt` from **262 → 249 (−5.0%)**.

The [current harness](../verify/compile-bench/src/main.rs#L158-L221) compares fresh and reused buffers **at one revision**. It divides time by all attempted inputs, counting emitted bytes only for successes. It reports best and median for fresh buffers, best only for reuse. The optional [WoW64 PE preset](../verify/compile-bench/src/lib.rs#L385-L400) relaxes vector but not stack accesses, the reverse of the [frontend defaults](../crates/armor-wow64/src/engine.rs#L372-L381). The [golden tests](../verify/compile-bench/tests/golden.rs) compare fingerprints of translation results, including errors.

```sh
cargo run --release -p armor-compile-bench -- --rounds 5
```

## Reciprocal estimates without `FEAT_RPRES`

40 million vec3 normalises (load, dot product, estimate, scale, store) in a static x86-64 program, arm64 Linux VM on Apple M4 Pro, `ARMOR_TSO=game ARMOR_ST_TSO=0 ARMOR_HW_TSO=0 ARMOR_NO_AFP=1`, user seconds, best of 7. `ARMOR_NO_AFP=1` selects the Snapdragon 8 Gen 2 lowering; the times are an M4's, not that chip's. FEX-2611.1 (a build with an anti-cheat patch series) ran with `FEX_HOSTFEATURES=disableafp,disablerpres`; it does not preserve the guest's inexact flag here, ARMOR does.

| Estimate | Before | After | FEX |
|---|---:|---:|---:|
| `rsqrtss` | 0.256 | **0.034** | 0.056 |
| `rcpss` | 0.250 | **0.030** | 0.050 |
| `rsqrtps`, upper lanes zero | 0.861 | 0.062 | **0.058** |
| `rsqrtps`, four live lanes | 0.245 | 0.063 | **0.046** |

## Code density (`armor-codegen`)

[`budget.txt`](../verify/codegen/budget.txt) tracks the number of ARM64 instructions emitted for a fixed corpus including MSVC prologues, vtable calls, loops and SSE math. The gate rejects unrecorded changes. Growth requires review and a recorded reason.

```sh
cargo test -p armor-codegen
```

## Handheld hardware benchmarks (Retroid Pocket 6, 8 GB)

Measured on a physical 8 GB Retroid Pocket 6 (Snapdragon 8 Gen 2 / Adreno 740, 720p, Balanced 60 FPS cap, Smart fan, Wi-Fi off, battery-fed measurement mode, no mirror). Capped 60 FPS games holding 59–61 are reported as `60 FPS`.

### Same-OS matched ARMOR vs. FEX (TurnipOS on RP6)

| Game | Arch / API | Same-build FEX | Same-build ARMOR | Delta |
|---|---|---|---|---|
| **Black Ops II Zombies** (Town) | x86-32 · DX11 | 60 FPS · 40.2 1% low · 5.23 W · 70.5 °C | **60 FPS** · 40.4 1% low · **4.93 W** · 71.3 °C | **−5.7% power** |
| **Muck** (creative lake) | x64 · Unity DX11 | 36 FPS · 7.35 W | **36 FPS** · **6.81 W** | **−7.3% power** |
| **Fallout 3 GOTY** (birth scene) | x86-32 · DX9 | 60 FPS · 45.2 1% low · 52.3 °C | **60 FPS** · **53.3 1% low** · **48.7 °C** · 1.89 W | **+18% 1% low, −3.6 °C** |

### Wave 2 (`4737b95`) vs. prior ARMOR (`3152985`) on RP6

| Game | Arch / API | Prior ARMOR (`3152985`) | ARMOR Wave 2 (`4737b95`) | Delta |
|---|---|---|---|---|
| **Tails Noir** | x64 · UE4 DX11 | 60 FPS · 50.4 1% low · 6.15 W · 64 °C | **60 FPS** · 59.3 1% low · 5.42 W · 59 °C | **+8.9 1% low, −0.73 W, −4.8 °C** |
| **Aperture Desk Job** | x64 · Source 2 DX11 | 49 FPS · 7.50 W · 81 °C | **55 FPS** · 6.92 W · 73 °C | **+6 FPS, −0.58 W, −8.3 °C** |
| **Prey** | x64 · CryEngine DX11 | 60 FPS · 21.2 1% low · 2,973 MB RAM | **60 FPS** · 58.7 1% low · 2,160 MB RAM | **+37.5 1% low, −813 MB RAM** |
| **McOsu** | x64 · OpenGL 4.5 | 60 FPS · 1.99 W · 2,585 MB RAM | **60 FPS** · 1.76 W · 1,967 MB RAM | **−0.23 W, −618 MB RAM** |
| **20 Small Mazes** | x64 · Godot Vulkan | 60 FPS · 3.96 W · 59 °C · 17.6 s start | **60 FPS** · 3.64 W · 51 °C · 6.2 s start | **2.8× faster start, −0.32 W, −8.3 °C** |
| **Skyrim SE** | x64 · DX11 | — | **60 FPS** · 7.07 W · 73 °C · 9.2 s warm start | Locked 60 FPS on Wave 2 |

### `.armorcache` real-game completeness (DOGWALK, Godot 4.4.1 Vulkan)

| Build / Run | Blocks compiled | Cached on disk | Deferred checkpoints | Warm TTFF |
|---|---:|---:|---:|---:|
| Prior ARMOR (cold → warm) | 440,739 → 383,095 | 56,322 (12.8%) | 11 | 28.2 s |
| **ARMOR Wave 2** (cold → warm) | 444,729 → **429** | **438,956 (98.7%)** | **0** | **5.2 s (5.4× faster)** |

### Paired RP6 A/B/A: Wave 3–5 (`6847eb7` / `d081895`) vs. `v0.2.0` (`4737b95`)

Measured on the same 8 GB RP6 (Snapdragon 8 Gen 2, Balanced / F60 / Smart fan, battery-fed measurement mode, no mirror). `Hero's Hour`, `LEGO SW III`, and `20 Small Mazes` measured in paired A1/B/A2 on `6847eb7`; `Tails Noir` and `Muck` verified with clean cgroup restart on `d081895`.

| Game (Arch / Scene) | `v0.2.0` (`4737b95`, A1 / A2) | Wave 3–5 (`6847eb7` / `d081895`) | Delta |
|---|---|---|---|
| **Hero's Hour** (x86-32, `main-menu`, CPU-bound `cpu7` 98%) | 103.0 / 102.0 FPS · 37.1 / 39.3 1% low · **26 / 26 ms p99** | **106.2 FPS** · **41.1 1% low** · **17 ms p99** | **+3.6% FPS · +2.9 1% low · −35% p99** |
| **LEGO Star Wars III** (x86-32, `attract`, rung 0) | 56.7 / 56.9 FPS · 28.3 / 28.4 1% low · 8.1 / 7.1 s warm start | **57.2 FPS** · **29.3 1% low** · **5.1 s warm start** | **+0.4 FPS · +1.0 1% low · −32.7% warm start** |
| **20 Small Mazes** (x64, `menu`, Godot Vulkan) | 105.5 FPS · 3.68 W · 56.6 °C · 5.1 s start | **106.1 FPS** · **3.57 W** · **52.3 °C** · **4.6 s start** | **−3.0% power · −4.3 °C · −10.5% start** |
| **Muck** (x64, `creative-12345`, 720p, GPU-bound) | 36.9 FPS · 29.8 1% low · 1,936 MB game RAM | 35.5–36.5 FPS · **30.0 1% low** · **1,705 MB game RAM** · 0 stalls | **−231 MB game RAM · 0 stalls** |
| **Tails Noir** (x64, `office`, 720p, UE4 DX11) | 60.0 FPS · 37.7 / 40.0 1% low · 174% game CPU · 1,453 / 1,981 MB RAM | **60.0 FPS** · 39.1 1% low · **170% game CPU** · **1,448 MB RAM** · 0 stalls | **−4% CPU · −24.9 MiB code arena · 0 stalls** |

On `Detective-Win64-Shipping.exe` (`Tails Noir`, warm `ARMOR_STATS=1` capture on RP6), `LazyExec` + per-module invalidation (`d081895`) reduced warm compiles from **3,878 → 289 (−92.5%)**, warm compile CPU from **2,408 → 1,670 ms (−30.6%)**, max single-compile hitch from **956 → 208 ms (4.6× lower)**, disk load time from **1,236 → 522 ms (2.37× faster)**, and hot/cold code arena from **65.7 / 98.9 MiB → 50.2 / 89.6 MiB (−23.6% hot, −24.9 MiB total)** while demand-loading 297,318 regions on miss.

### Paired Snapdragon 8 Gen 2 A/B: `v0.3.0` (`7494403`) vs. baseline (`5bb8473`)

Measured on a physical 8 GB Snapdragon 8 Gen 2 handheld (1280×720, 60 FPS cap, warm `.armorcache`, matched cool start temperatures, 2-minute steady-state windows). Zero crashes, zero GPU hangs, and zero stalls across every run.

| Game (Arch / Setup) | Baseline (`5bb8473`) | `v0.3.0` (`7494403`) | Delta |
|---|---|---|---|
| **Skyrim Special Edition** (ARM64EC 64-bit, matched 538 MHz GPU clocks) | 60.0 FPS · 93% on 16.7 ms grid · 6.01 W · 2,604 MB game cgroup · 3,615 MB peak | **60.0 FPS** · **37.8 1% low** · **96%** on 16.7 ms grid · **5.79 W** · **2,378 MB** game cgroup · **2,628 MB** peak · 0 stalls | **−0.22 W (−3.7%) · −226 MB game (−8.7%) · −987 MB peak (−27.3%)** |
| **Black Ops II Zombies** (WoW64 32-bit, two independent passes) | 60.0 FPS · 1,136 MiB `memory.stat anon` · 2,818 MB peak | **60.0 FPS** · **44.9 1% low** · **99%** on-time · **1,051–1,054 MiB** `memory.stat anon` · **2,305–2,601 MB** peak · 0 stalls | **−81 to −85 MiB anon RSS (−7.2% to −7.5%) · −217 to −513 MB peak (mean −365 MB) · +68 to +92 MB min `MemAvailable`** |

### Paired Snapdragon 8 Gen 2 A/B: `v0.3.1` vs. `v0.3.0`

Measured on a physical 8 GB Snapdragon 8 Gen 2 handheld (Balanced 60 FPS cap, warm `.armorcache`, zero regressions across all four titles).

| Game (Arch / Setup) | `v0.3.0` | `v0.3.1` | Delta |
|---|---|---|---|
| **Terraria** (`1080p`, 32-bit Mono/XNA) | 35.7 FPS · 4.14 W · 65.0 °C · 1,816 MB | **40.2 FPS** · **3.97 W** · **58.6 °C** · **1,581 MB** (`20,636` superblocks, `1` compaction) | **+4.5 FPS (+12.6%) · −0.17 W · −6.4 °C · −235 MB** |
| **Stardew Valley** (`1080p`, 64-bit .NET 6) | 57.1 FPS · 11 stalls · 2.28 W · 2,602 MB | 56.5 FPS · **8 stalls** · **2.16 W** · **2,535 MB** | **−3 stalls · −0.12 W · −67 MB** |
| **Skyrim Special Edition** (`720p`, 64-bit ARM64EC) | 60.0 FPS · 26 ms p99 · 75.3 °C · 2,881 MB | **59.7 FPS (100% @ 60)** · **17 ms p99** · **70.1 °C** · **2,533 MB** | **−9 ms p99 · −5.2 °C · −348 MB** |
| **Black Ops II Zombies** (`720p`, 32-bit WoW64) | 60.0 FPS · 52.1 1% low · 0 stalls · 4.45 W · 64.2 °C | **60.0 FPS** · **52.9 1% low** · **0 stalls** · **4.14 W** · **58.2 °C** | **+0.8 1% low · −0.31 W · −6.0 °C** |

### Paired Snapdragon 8 Gen 2 verification: `v0.3.2` vs. `v0.3.1`

Measured on a physical 8 GB Snapdragon 8 Gen 2 handheld (Balanced 60 FPS cap, zero crashes, zero stalls).

| Game (Arch / Setup) | `v0.3.1` | `v0.3.2` | Delta / Notes |
|---|---|---|---|
| **Terraria** (`1080p`, 32-bit Mono/XNA, *The Haven of the Picksaw*, cold) | 32.9 FPS · 11.4 1% low · 82 ms p99 · 3.95 W | **53.7 FPS** · **14.9 1% low** · **34 ms p99** · 4.39 W (`ebp_guarded=69,303`, `ebp_sp_relaxed=21,761`, `ebp_not_stack=717` [1.0%]) | **+20.8 FPS (+63.2%) · +3.5 1% low · −48 ms p99 (−58.5%)** |
| **Terraria** (`1080p`, 32-bit Mono/XNA, *The Haven of the Picksaw*, warm) | 32.9 FPS · 11.4 1% low · 82 ms p99 · 3.95 W | **51.5 FPS** · 9.7 1% low · **34 ms p99** · 4.46 W · **27.8 s TTFF** (vs. 43.6 s cold) | **+18.6 FPS (+56.5%) · −48 ms p99 (−58.5%) · −15.8 s warm TTFF** |
| **Skyrim Special Edition** (`720p`, 64-bit ARM64EC, Helgen courtyard) | 59.7 FPS · 17 ms p99 · 70.1 °C · 2,533 MB | **59.9 FPS** · **42.6 1% low** · **17 ms p99** · **0 stalls** · **6.65 W** · **67.7 °C** · **2,463 MB** | **−2.4 °C · −70 MB · 0 stalls** |
| **Black Ops II Zombies** (`720p`, 32-bit WoW64, regression check) | — | **55.8 FPS** · 29.8 1% low · 26 ms p99 · **0 stalls** · **2.97 W** · **53.5 °C** · 2,002 MB (`flushes=0`, `hot_kb=11.3 MB`, `ebp_guarded=668`, `ebp_sp_relaxed=207`, `ebp_not_stack=152`) | **0 stalls · 0 flushes · clean visuals** |

### Paired Snapdragon 8 Gen 2 verification: `v0.3.4` vs. `v0.3.3`

Measured on a physical 8 GB Retroid Pocket 6 (Snapdragon 8 Gen 2, 6 archetypes, zero crashes).

| Game (Arch / Setup) | `v0.3.4` | Delta vs. `v0.3.3` |
|---|---|---|
| **Black Ops II Zombies** (`720p`, Perf uncapped, 32-bit WoW64) | **119.95 comp FPS** (`119.0 SF`) · **65.7 1% low** · **9 ms p99** | **+10.8 1% low · p99 halved (`17 → 9 ms`)** |
| **Skyrim Special Edition** (`720p`, Balanced 60, 64-bit ARM64EC) | **60.0 FPS** · **39.0 1% low** · **6.32 W** | **+5.5 1% low · −0.69 W (−9.8%)** |
| **Left 4 Dead 2** (`720p`, Perf uncapped, 32-bit WoW64) | **106.51 comp FPS** · **50.0 1% low** · **8.94 W** · **90.3 °C** | **+1.5 comp FPS · +3.3 1% low · −0.24 W · −4.0 °C** |
| **Stardew Valley** (`1080p`, Balanced 60, 64-bit .NET 6) | **59.9 FPS** · **2.15 W** · **0 stalls** | **−0.15 W (−6.5%) · 0 stalls** |
| **LEGO Star Wars III** (`720p`, Perf uncapped, 32-bit WoW64) | **57.1 1% low** · **8.27 W** · **0 stalls** | **+1.2 1% low · −0.27 W · 0 stalls** |
| **Terraria** (`1080p`, Balanced 60, 32-bit Mono/XNA) | **57.2 FPS** · **4.70 W** · **3 stalls** | **−0.13 W · stalls `5–7 → 3` · `checked_dispatches` −51%** |

## In-register `live_fpsr` SSE ↔ x87 arming

100,000 tight `SSE → x87 → SSE` transitions (200,000 FP-mode boundary crossings) on Apple M4 Pro (`cargo test --release -p armor-exec --test live_fpsr_x87 -- --nocapture --test-threads=1`). Exact IEEE-754 sticky exception bits (`MXCSR[5:0]`, `x87_fsw.IE`, `IDC`), `FPCR` rounding/FTZ/DAZ, and `NZCV` are preserved across every crossing.

| Mode | Before (`arm_fp_slow` Rust dispatch) | After (in-register `arm_fp` / `arm_x87`) | Speedup | Rust dispatches | `fp_arm_slow` |
|---|---:|---:|---:|---:|---:|
| `+afp` (Apple M4 Pro) | 104.0 ns/iter | **37.3 ns/iter** | **2.79×** | 200,000 → **1** | 199,999 → **0** |
| `!afp` (Cortex-X3 lowering) | 104.0 ns/iter | **14.6 ns/iter** | **7.12×** | 200,000 → **1** | 199,999 → **0** |
